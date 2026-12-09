import Foundation
import AVFoundation
import Speech
import Combine

@MainActor
final class VoiceManager: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published var isListening = false
    @Published var liveTranscript = ""
    @Published var autoSpeakEnabled = false
    @Published var autoSendAfterDictation = false
    @Published var isSpeaking = false
    @Published var voiceError: String?

    private let audioEngine = AVAudioEngine()
    private let synthesizer = AVSpeechSynthesizer()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var speechRecognizer: SFSpeechRecognizer?

    private var streamBuffer = ""
    private var inToolCallMarkup = false
    private var onFinalCallback: ((String) -> Void)?

    override init() {
        super.init()
        synthesizer.delegate = self
        speechRecognizer = SFSpeechRecognizer(locale: Locale.current) ?? SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    }

    // MARK: - Speech-to-Text (Microphone Input)

    func toggleListening(onTranscript: @escaping (String) -> Void, onFinal: @escaping (String) -> Void) {
        if isListening {
            stopListening(triggerFinal: true)
        } else {
            startListening(onTranscript: onTranscript, onFinal: onFinal)
        }
    }

    func startListening(onTranscript: @escaping (String) -> Void, onFinal: @escaping (String) -> Void) {
        stopSpeaking()
        voiceError = nil
        onFinalCallback = onFinal

        SFSpeechRecognizer.requestAuthorization { [weak self] authStatus in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                guard authStatus == .authorized else {
                    self.voiceError = "Speech recognition permission denied. Enable it in Settings."
                    return
                }
                let granted = await AVAudioApplication.requestRecordPermission()
                guard granted else {
                    self.voiceError = "Microphone permission denied. Enable it in Settings."
                    return
                }
                self.beginAudioCapture(onTranscript: onTranscript)
            }
        }
    }

    private func beginAudioCapture(onTranscript: @escaping (String) -> Void) {
        stopListening(triggerFinal: false)
        guard let recognizer = speechRecognizer, recognizer.isAvailable else {
            voiceError = "Speech recognizer is currently unavailable on this device."
            return
        }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playAndRecord, mode: .measurement, options: [.duckOthers, .defaultToSpeaker, .allowBluetoothHFP])
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let req = SFSpeechAudioBufferRecognitionRequest()
            req.shouldReportPartialResults = true
            if recognizer.supportsOnDeviceRecognition {
                req.requiresOnDeviceRecognition = true
            }
            recognitionRequest = req
            liveTranscript = ""

            let inputNode = audioEngine.inputNode
            let fmt = inputNode.outputFormat(forBus: 0)
            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: fmt) { [weak req] buffer, _ in
                req?.append(buffer)
            }

            audioEngine.prepare()
            try audioEngine.start()
            isListening = true

            recognitionTask = recognizer.recognitionTask(with: req) { [weak self] result, error in
                Task { @MainActor [weak self] in
                    guard let self = self else { return }
                    if let res = result {
                        let text = res.bestTranscription.formattedString
                        self.liveTranscript = text
                        onTranscript(text)
                        if res.isFinal {
                            self.stopListening(triggerFinal: true)
                        }
                    } else if let err = error {
                        if self.isListening {
                            self.voiceError = err.localizedDescription
                            self.stopListening(triggerFinal: false)
                        }
                    }
                }
            }
        } catch {
            voiceError = "Audio capture failed: \(error.localizedDescription)"
            stopListening(triggerFinal: false)
        }
    }

    func stopListening(triggerFinal: Bool = false) {
        let captured = liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if audioEngine.isRunning {
            audioEngine.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
        }
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil
        isListening = false

        let cb = onFinalCallback
        onFinalCallback = nil
        if triggerFinal, !captured.isEmpty {
            cb?(captured)
        }
    }

    // MARK: - Streaming & On-Demand Voice Synthesis (TTS Output)

    func beginAssistantStream() {
        streamBuffer = ""
        inToolCallMarkup = false
        if autoSpeakEnabled {
            configurePlaybackSession()
        }
    }

    func feedStreamedText(_ chunk: String) {
        guard autoSpeakEnabled, !chunk.isEmpty else { return }
        streamBuffer += chunk

        // Suppress raw <tool_call>...</tool_call> blocks from being read aloud.
        while true {
            if inToolCallMarkup {
                if let endRange = streamBuffer.range(of: "</tool_call>") {
                    streamBuffer.removeSubrange(streamBuffer.startIndex..<endRange.upperBound)
                    inToolCallMarkup = false
                } else {
                    streamBuffer = ""
                    return
                }
            }
            if let startRange = streamBuffer.range(of: "<tool_call>") {
                let before = String(streamBuffer[..<startRange.lowerBound])
                if !before.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    enqueueSpeech(cleanForSpeech(before))
                }
                streamBuffer.removeSubrange(streamBuffer.startIndex..<startRange.upperBound)
                inToolCallMarkup = true
            } else {
                break
            }
        }

        // Flush completed sentences as soon as punctuation or paragraph break arrives.
        let terminators: [String] = [". ", "! ", "? ", "\n\n", ":\n"]
        while let splitIdx = earliestBoundary(in: streamBuffer, markers: terminators) {
            let sentence = String(streamBuffer[..<splitIdx])
            streamBuffer.removeSubrange(streamBuffer.startIndex..<splitIdx)
            let cleaned = cleanForSpeech(sentence)
            if !cleaned.isEmpty {
                enqueueSpeech(cleaned)
            }
        }
    }

    func flushStreamedSpeech() {
        guard autoSpeakEnabled else {
            streamBuffer = ""
            return
        }
        let tail = cleanForSpeech(streamBuffer)
        streamBuffer = ""
        if !tail.isEmpty {
            enqueueSpeech(tail)
        }
    }

    func speakFullMessage(_ text: String) {
        stopSpeaking()
        configurePlaybackSession()
        let cleaned = cleanForSpeech(text)
        guard !cleaned.isEmpty else { return }
        enqueueSpeech(cleaned)
    }

    func stopSpeaking() {
        streamBuffer = ""
        inToolCallMarkup = false
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
    }

    private func configurePlaybackSession() {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
            try session.setActive(true)
        } catch {
            // Non-fatal; synthesizer can still play via default route.
        }
    }

    private func preferredVoice() -> AVSpeechSynthesisVoice? {
        let lang = Locale.current.language.languageCode?.identifier ?? "en"
        let voices = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix(lang) }
        if let premium = voices.first(where: { $0.quality == .premium }) { return premium }
        if let enhanced = voices.first(where: { $0.quality == .enhanced }) { return enhanced }
        return AVSpeechSynthesisVoice(language: Locale.current.identifier) ?? AVSpeechSynthesisVoice(language: "en-US")
    }

    private func enqueueSpeech(_ text: String) {
        guard !text.isEmpty else { return }
        let utt = AVSpeechUtterance(string: text)
        utt.voice = preferredVoice()
        utt.rate = AVSpeechUtteranceDefaultSpeechRate * 1.04
        utt.preUtteranceDelay = 0.02
        synthesizer.speak(utt)
        isSpeaking = true
    }

    private func earliestBoundary(in text: String, markers: [String]) -> String.Index? {
        var best: String.Index?
        for m in markers {
            if let r = text.range(of: m) {
                if best == nil || r.upperBound < best! {
                    best = r.upperBound
                }
            }
        }
        return best
    }

    private func cleanForSpeech(_ raw: String) -> String {
        var s = raw
        // Strip <tool_call>...</tool_call> if present.
        while let r1 = s.range(of: "<tool_call>"), let r2 = s.range(of: "</tool_call>", range: r1.lowerBound..<s.endIndex) {
            s.removeSubrange(r1.lowerBound..<r2.upperBound)
        }
        // Strip markdown formatting noise for natural speech.
        s = s.replacingOccurrences(of: "```", with: " ")
        s = s.replacingOccurrences(of: "**", with: "")
        s = s.replacingOccurrences(of: "__", with: "")
        s = s.replacingOccurrences(of: "`", with: "")
        s = s.replacingOccurrences(of: "### ", with: "")
        s = s.replacingOccurrences(of: "## ", with: "")
        s = s.replacingOccurrences(of: "# ", with: "")
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - AVSpeechSynthesizerDelegate

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor [weak self] in
            guard let self = self else { return }
            if !self.synthesizer.isSpeaking {
                self.isSpeaking = false
            }
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor [weak self] in
            self?.isSpeaking = false
        }
    }
}
