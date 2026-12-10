import Foundation
import Combine
import SwiftUI
import UIKit
import os

struct DeviceProbeSummary: Codable {
    var deviceName: String
    var archName: String
    var gpuGeneration: UInt32
    var hasTensorUnits: Bool
    var hasMetal4: Bool
    var osVersion: String
    var recommendedMaxWorkingSetGiB: Double
    var maxBufferLengthGiB: Double
    var currentAllocatedGiB: Double
    var physicalMemoryGiB: Double
    var procAvailableMemoryGiB: Double
    var physFootprintGiB: Double
    var shadersPassed: UInt32
    var shadersTotal: UInt32
    var shaderCompileMs: Double
    var shaderReport: String
}

struct MemoryRampSummary: Codable {
    var targetMB: UInt64
    var allocatedMB: UInt64
    var metalAllocatedAtPeakGiB: Double
    var procAvailableBeforeGiB: Double
    var procAvailableAtPeakGiB: Double
    var procAvailableAfterGiB: Double
    var physFootprintAtPeakGiB: Double
    var stoppedByHeadroom: Bool
    var stoppedByAllocFail: Bool
}

struct NvmeBenchSummary: Codable {
    var fileSizeMB: Double
    var ple4kbAvgUs: Double
    var ple4kbIops: Double
    var expert768kbAvgMs: Double
    var expert768kbMBs: Double
    var status: Int32
    var errorMsg: String
}

struct FullProbeReceipt: Codable {
    var timestampUTC: String
    var device: DeviceProbeSummary?
    var memoryRamp: MemoryRampSummary?
    var nvme: NvmeBenchSummary?
}

struct ChatMessage: Identifiable {
    let id: UUID
    let role: String
    var image: UIImage? = nil
    var imageFilename: String? = nil
    var attachmentTitle: String? = nil
    var attachedText: String? = nil
    var thinking: String = ""
    var content: String = ""
    var toolRecords: [ToolExecutionRecord] = []
    var statsLine: String = ""
    var hitMaxOutput: Bool = false

    init(
        id: UUID = UUID(),
        role: String,
        image: UIImage? = nil,
        imageFilename: String? = nil,
        attachmentTitle: String? = nil,
        attachedText: String? = nil,
        thinking: String = "",
        content: String = "",
        toolRecords: [ToolExecutionRecord] = [],
        statsLine: String = "",
        hitMaxOutput: Bool = false
    ) {
        self.id = id
        self.role = role
        self.image = image
        self.imageFilename = imageFilename
        self.attachmentTitle = attachmentTitle
        self.attachedText = attachedText
        self.thinking = thinking
        self.content = content
        self.toolRecords = toolRecords
        self.statsLine = statsLine
        self.hitMaxOutput = hitMaxOutput
    }
}

struct LocalModelInfo: Identifiable {
    let id: String
    let name: String
    let path: URL
    let totalBytes: UInt64
    let fileCount: Int
    let hasVisionShard: Bool
}

private let logger = Logger(subsystem: "org.bobclawblaw.tensorfold-qwen4", category: "Engine")

private func cStringFromTuple<T>(_ tuple: T) -> String {
    var copy = tuple
    return withUnsafeBytes(of: &copy) { raw in
        let ptr = raw.bindMemory(to: CChar.self).baseAddress!
        return String(cString: ptr)
    }
}

private let giB: Double = 1024.0 * 1024.0 * 1024.0

/// Incremental UTF-8 decoder that buffers split 2/3/4-byte sequences (e.g., emojis split across BPE tokens).
/// Uses [UInt8] instead of Data so startIndex is always 0 after removeFirst().
private final class Utf8StreamDecoder {
    private var buffer: [UInt8] = []

    func push(_ ptr: UnsafePointer<CChar>, count: Int) -> String {
        guard count > 0 else { return "" }
        let raw = UnsafeBufferPointer(start: UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt8.self), count: count)
        buffer.append(contentsOf: raw)
        let split = completeUtf8PrefixLength(buffer)
        guard split > 0 else { return "" }
        let s = String(decoding: buffer[0..<split], as: UTF8.self)
        buffer.removeFirst(split)
        return s
    }

    func flush() -> String {
        guard !buffer.isEmpty else { return "" }
        let s = String(decoding: buffer, as: UTF8.self)
        buffer.removeAll(keepingCapacity: true)
        return s
    }

    private func completeUtf8PrefixLength(_ data: [UInt8]) -> Int {
        let n = data.count
        guard n > 0 else { return 0 }
        let scanStart = max(0, n - 4)
        var idx = n - 1
        while idx >= scanStart {
            let b = data[idx]
            if b < 0x80 {
                return n
            }
            if (b & 0xC0) != 0x80 {
                let expected: Int
                if (b & 0xE0) == 0xC0 { expected = 2 }
                else if (b & 0xF0) == 0xE0 { expected = 3 }
                else if (b & 0xF8) == 0xF0 { expected = 4 }
                else { expected = 1 }
                let avail = n - idx
                return avail < expected ? idx : n
            }
            if idx == 0 { break }
            idx -= 1
        }
        return n
    }
}

private final class TokenCallbackBox {
    var cancelled = false
    var rawAssistantText = ""
    private let thinkDecoder = Utf8StreamDecoder()
    private let contentDecoder = Utf8StreamDecoder()
    let onToken: (String, Bool) -> Void
    init(_ onToken: @escaping (String, Bool) -> Void) { self.onToken = onToken }

    func receive(_ bytes: UnsafePointer<CChar>, len: Int, isThink: Bool) {
        let decoded = isThink ? thinkDecoder.push(bytes, count: len) : contentDecoder.push(bytes, count: len)
        if !decoded.isEmpty {
            if !isThink { rawAssistantText += decoded }
            onToken(decoded, isThink)
        }
    }

    func finish() {
        let tTail = thinkDecoder.flush()
        if !tTail.isEmpty { onToken(tTail, true) }
        let cTail = contentDecoder.flush()
        if !cTail.isEmpty {
            rawAssistantText += cTail
            onToken(cTail, false)
        }
    }
}

private final class ProgressCallbackBox {
    let onProgress: (String, Float, String) -> Void
    init(_ onProgress: @escaping (String, Float, String) -> Void) { self.onProgress = onProgress }
}

private let cTokenCallback: TfTokenCallback = { bytes, len, _, isThinking, userCtx in
    guard let userCtx = userCtx else { return 0 }
    let box = Unmanaged<TokenCallbackBox>.fromOpaque(userCtx).takeUnretainedValue()
    if box.cancelled { return 1 }
    if let bytes = bytes, len > 0 {
        box.receive(bytes, len: len, isThink: isThinking != 0)
    }
    return box.cancelled ? 1 : 0
}

private let cProgressCallback: TfLoadProgressCallback = { stage, pct, detail, userCtx in
    guard let userCtx = userCtx else { return }
    let box = Unmanaged<ProgressCallbackBox>.fromOpaque(userCtx).takeUnretainedValue()
    let s = stage.map { String(cString: $0) } ?? ""
    let d = detail.map { String(cString: $0) } ?? ""
    box.onProgress(s, pct, d)
}

private final class BigStackExecutor {
    private let lock = NSCondition()
    private var queue: [() -> Void] = []
    private var thread: Thread!

    init(name: String, stackSize: Int = 8 * 1024 * 1024) {
        let t = Thread { [weak self] in
            self?.runLoop()
        }
        t.name = name
        t.stackSize = stackSize
        t.qualityOfService = .userInitiated
        self.thread = t
        t.start()
    }

    func async(_ work: @escaping () -> Void) {
        lock.lock()
        queue.append(work)
        lock.signal()
        lock.unlock()
    }

    func run<T>(_ work: @escaping () -> T) async -> T {
        await withCheckedContinuation { cont in
            self.async {
                cont.resume(returning: work())
            }
        }
    }

    private func runLoop() {
        while true {
            var next: (() -> Void)?
            lock.lock()
            while queue.isEmpty {
                lock.wait()
            }
            next = queue.removeFirst()
            lock.unlock()
            autoreleasepool {
                next?()
            }
        }
    }
}

@MainActor
final class EngineManager: ObservableObject {
    @Published var probe: DeviceProbeSummary?
    @Published var memoryRamp: MemoryRampSummary?
    @Published var nvmeBench: NvmeBenchSummary?
    @Published var probeRunning = false
    @Published var probeStatus = "Ready"

    @Published var localModels: [LocalModelInfo] = []
    @Published var loadedModelName: String?
    @Published var modelHasVision = false
    @Published var isLoadingModel = false
    @Published var loadStage = ""
    @Published var loadProgress: Float = 0
    @Published var loadDetail = ""
    @Published var lastError: String?

    @Published var selectedTab: Int = 2
    @Published var contextLength: UInt32 = 8192 { didSet { persistSettings() } }
    @Published var expertCacheMB: UInt32 = 0 { didSet { persistSettings() } } // 0 = auto
    @Published var useQ8Backbone: Bool = false { didSet { persistSettings() } }
    @Published var autoLoadLastModel: Bool = true { didSet { persistSettings() } }
    @Published var autoCompactEnabled: Bool = true { didSet { persistSettings() } }

    @Published var toolsEnabled: Bool = true { didSet { persistSettings() } }
    @Published var allowWebFetch: Bool = false { didSet { persistSettings() } }
    @Published var visionMaxTokens: UInt32 = 128 { didSet { persistSettings() } }

    @Published var threads: [ChatThread] = []
    @Published var activeThreadId: UUID = UUID()
    @Published var compactedSummary: String = ""
    @Published var messages: [ChatMessage] = []
    @Published var isGenerating = false
    @Published var statusBanner = ""
    @Published var enableThinking = false { didSet { persistSettings() } }
    @Published var temperature: Float = 0.7 { didSet { persistSettings() } }
    @Published var maxNewTokens: UInt32 = 4096 { didSet { persistSettings() } }
    @Published var liveHud = ""
    @Published var currentContextPos: UInt32 = 0
    @Published var currentContextCapacity: UInt32 = 0

    @Published var hfRepoId = "BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS"
    @Published var downloadURLText = ""
    @Published var isDownloading = false
    @Published var downloadProgress: Double = 0
    @Published var downloadStatus = ""

    private var handle: OpaquePointer?
    private var hasActiveConversation = false
    private var needsContextReplay = false
    private var compactedThroughCount = 0
    private var wasCacheSuspendedForBackground = false
    private var isRestoringSettings = false
    private var activeThreadCreatedAt = Date()
    private var lastLoadedModelName: String?
    private var memoryWarningObserver: NSObjectProtocol?
    private var activeTokenBox: TokenCallbackBox?
    private var activeDownloadTask: Task<Void, Never>?
    private let workQueue = BigStackExecutor(name: "org.bobclawblaw.tensorfold.engine", stackSize: 8 * 1024 * 1024)
    private lazy var chatStore = ChatStore(documentsURL: documentsURL)

    private enum PrefKey {
        static let contextLength = "tf.contextLength"
        static let maxNewTokens = "tf.maxNewTokens"
        static let expertCacheMB = "tf.expertCacheMB"
        static let useQ8Backbone = "tf.useQ8Backbone"
        static let visionMaxTokens = "tf.visionMaxTokens"
        static let toolsEnabled = "tf.toolsEnabled"
        static let allowWebFetch = "tf.allowWebFetch"
        static let enableThinking = "tf.enableThinking"
        static let temperature = "tf.temperature"
        static let autoLoadLastModel = "tf.autoLoadLastModel"
        static let autoCompactEnabled = "tf.autoCompactEnabled"
        static let lastLoadedModelName = "tf.lastLoadedModelName"
    }

    var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    var modelsRootURL: URL {
        let u = documentsURL.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    init() {
        restoreSettings()
        refreshLocalModels()
        loadSavedThreadsOnStartup()

        memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.handleMemoryWarning()
            }
        }

        if localModels.isEmpty {
            selectedTab = 1
        } else {
            selectedTab = 2
            if autoLoadLastModel {
                let target = localModels.first(where: { $0.name == lastLoadedModelName })
                    ?? (localModels.count == 1 ? localModels.first : nil)
                if let model = target {
                    loadModel(model)
                }
            }
        }
    }

    private func restoreSettings() {
        isRestoringSettings = true
        defer { isRestoringSettings = false }
        let d = UserDefaults.standard
        if d.object(forKey: PrefKey.contextLength) != nil {
            let v = UInt32(d.integer(forKey: PrefKey.contextLength))
            if v >= 2048 { contextLength = v }
        }
        if d.object(forKey: PrefKey.maxNewTokens) != nil {
            let v = UInt32(d.integer(forKey: PrefKey.maxNewTokens))
            if v >= 512 { maxNewTokens = v }
        }
        if d.object(forKey: PrefKey.expertCacheMB) != nil {
            expertCacheMB = UInt32(max(0, d.integer(forKey: PrefKey.expertCacheMB)))
        }
        if d.object(forKey: PrefKey.visionMaxTokens) != nil {
            let v = UInt32(d.integer(forKey: PrefKey.visionMaxTokens))
            if v >= 64 { visionMaxTokens = v }
        }
        if d.object(forKey: PrefKey.useQ8Backbone) != nil { useQ8Backbone = d.bool(forKey: PrefKey.useQ8Backbone) }
        if d.object(forKey: PrefKey.toolsEnabled) != nil { toolsEnabled = d.bool(forKey: PrefKey.toolsEnabled) }
        if d.object(forKey: PrefKey.allowWebFetch) != nil { allowWebFetch = d.bool(forKey: PrefKey.allowWebFetch) }
        if d.object(forKey: PrefKey.enableThinking) != nil { enableThinking = d.bool(forKey: PrefKey.enableThinking) }
        if d.object(forKey: PrefKey.temperature) != nil { temperature = d.float(forKey: PrefKey.temperature) }
        if d.object(forKey: PrefKey.autoLoadLastModel) != nil { autoLoadLastModel = d.bool(forKey: PrefKey.autoLoadLastModel) }
        if d.object(forKey: PrefKey.autoCompactEnabled) != nil { autoCompactEnabled = d.bool(forKey: PrefKey.autoCompactEnabled) }
        lastLoadedModelName = d.string(forKey: PrefKey.lastLoadedModelName)
    }

    private func persistSettings() {
        guard !isRestoringSettings else { return }
        let d = UserDefaults.standard
        d.set(Int(contextLength), forKey: PrefKey.contextLength)
        d.set(Int(maxNewTokens), forKey: PrefKey.maxNewTokens)
        d.set(Int(expertCacheMB), forKey: PrefKey.expertCacheMB)
        d.set(Int(visionMaxTokens), forKey: PrefKey.visionMaxTokens)
        d.set(useQ8Backbone, forKey: PrefKey.useQ8Backbone)
        d.set(toolsEnabled, forKey: PrefKey.toolsEnabled)
        d.set(allowWebFetch, forKey: PrefKey.allowWebFetch)
        d.set(enableThinking, forKey: PrefKey.enableThinking)
        d.set(temperature, forKey: PrefKey.temperature)
        d.set(autoLoadLastModel, forKey: PrefKey.autoLoadLastModel)
        d.set(autoCompactEnabled, forKey: PrefKey.autoCompactEnabled)
        if let name = lastLoadedModelName {
            d.set(name, forKey: PrefKey.lastLoadedModelName)
        }
    }

    private func loadSavedThreadsOnStartup() {
        threads = chatStore.loadAllThreads()
        if let latest = threads.first {
            applyLoadedThread(latest)
        } else {
            activeThreadId = UUID()
            activeThreadCreatedAt = Date()
            messages = []
            compactedSummary = ""
            compactedThroughCount = 0
            needsContextReplay = false
        }
    }

    private func applyLoadedThread(_ thread: ChatThread) {
        activeThreadId = thread.id
        activeThreadCreatedAt = thread.createdAt
        compactedSummary = thread.compactedSummary
        messages = thread.messages.map { pm in
            ChatMessage(
                id: pm.id,
                role: pm.role,
                image: chatStore.loadImage(named: pm.imageFilename),
                imageFilename: pm.imageFilename,
                attachmentTitle: pm.attachmentTitle,
                thinking: pm.thinking,
                content: pm.content,
                toolRecords: pm.toolRecords,
                statsLine: pm.statsLine,
                hitMaxOutput: pm.hitMaxOutput
            )
        }
        compactedThroughCount = compactedSummary.isEmpty ? 0 : max(0, messages.count - 4)
        hasActiveConversation = false
        needsContextReplay = !messages.isEmpty
    }

    func persistActiveThread() {
        guard !messages.isEmpty else { return }
        var persisted: [PersistedMessage] = []
        persisted.reserveCapacity(messages.count)
        for idx in messages.indices {
            if messages[idx].imageFilename == nil, let img = messages[idx].image {
                messages[idx].imageFilename = chatStore.saveImage(img, messageId: messages[idx].id)
            }
            let m = messages[idx]
            persisted.append(PersistedMessage(
                id: m.id,
                role: m.role,
                content: m.content,
                thinking: m.thinking,
                toolRecords: m.toolRecords,
                statsLine: m.statsLine,
                hitMaxOutput: m.hitMaxOutput,
                imageFilename: m.imageFilename,
                attachmentTitle: m.attachmentTitle
            ))
        }
        let thread = ChatThread(
            id: activeThreadId,
            title: ChatStore.deriveTitle(from: messages),
            createdAt: activeThreadCreatedAt,
            updatedAt: Date(),
            compactedSummary: compactedSummary,
            messages: persisted
        )
        chatStore.saveThread(thread)
        if let existingIdx = threads.firstIndex(where: { $0.id == thread.id }) {
            threads[existingIdx] = thread
        } else {
            threads.insert(thread, at: 0)
        }
        threads.sort { $0.updatedAt > $1.updatedAt }
    }

    func currentThreadMarkdown() -> String {
        let persisted = messages.map { m in
            PersistedMessage(
                id: m.id,
                role: m.role,
                content: m.content,
                thinking: m.thinking,
                toolRecords: m.toolRecords,
                statsLine: m.statsLine,
                hitMaxOutput: m.hitMaxOutput,
                imageFilename: m.imageFilename,
                attachmentTitle: m.attachmentTitle
            )
        }
        return ChatThread(
            id: activeThreadId,
            title: ChatStore.deriveTitle(from: messages),
            createdAt: activeThreadCreatedAt,
            updatedAt: Date(),
            compactedSummary: compactedSummary,
            messages: persisted
        ).toMarkdown()
    }

    func selectThread(_ thread: ChatThread) {
        guard !isGenerating else { return }
        if thread.id == activeThreadId { return }
        persistActiveThread()
        applyLoadedThread(thread)
        lastError = nil
        if let h = handle {
            workQueue.async {
                _ = tf_qwen4_reset(h)
            }
        }
        refreshStats()
    }

    func deleteThread(_ thread: ChatThread) {
        guard !isGenerating else { return }
        chatStore.deleteThread(thread)
        threads.removeAll { $0.id == thread.id }
        if thread.id == activeThreadId {
            startNewChat(saveCurrent: false)
        }
    }

    func startNewChat(saveCurrent: Bool = true) {
        guard !isGenerating else { return }
        if saveCurrent {
            persistActiveThread()
        }
        activeThreadId = UUID()
        activeThreadCreatedAt = Date()
        messages.removeAll()
        compactedSummary = ""
        compactedThroughCount = 0
        lastError = nil
        hasActiveConversation = false
        needsContextReplay = false
        if let h = handle {
            workQueue.async {
                _ = tf_qwen4_reset(h)
            }
        }
        refreshStats()
    }

    func handleScenePhaseChange(_ phase: ScenePhase) {
        switch phase {
        case .background:
            persistActiveThread()
            guard !isGenerating, let h = handle else { return }
            wasCacheSuspendedForBackground = true
            logBreadcrumb("bg_suspend_begin")
            workQueue.async {
                tf_qwen4_suspend_cache(h)
                DispatchQueue.main.async {
                    self.logBreadcrumb("bg_suspend_done")
                    self.refreshStats()
                }
            }
        case .active:
            guard wasCacheSuspendedForBackground, !isGenerating, let h = handle else { return }
            wasCacheSuspendedForBackground = false
            logBreadcrumb("fg_resume_begin")
            workQueue.async {
                _ = tf_qwen4_resume_cache(h)
                DispatchQueue.main.async {
                    self.logBreadcrumb("fg_resume_done")
                    self.refreshStats()
                }
            }
        default:
            break
        }
    }

    private func handleMemoryWarning() {
        persistActiveThread()
        guard !isGenerating, let h = handle else { return }
        wasCacheSuspendedForBackground = true
        logBreadcrumb("mem_warning_suspend")
        workQueue.async {
            tf_qwen4_suspend_cache(h)
            DispatchQueue.main.async {
                self.refreshStats()
            }
        }
    }

    func reloadCurrentModel() {
        guard !isGenerating, !isLoadingModel, let name = loadedModelName,
              let model = localModels.first(where: { $0.name == name }) else { return }
        loadModel(model)
    }

    func runFullAutoProbe() {
        guard !probeRunning else { return }
        probeRunning = true
        probeStatus = "Probing Metal 4 device & compiling Qwen4 shaders..."
        let docs = documentsURL
        workQueue.async {
            var info = TfIosDeviceInfo()
            let rc = tf_ios_probe_device(&info, 1)
            let devSummary: DeviceProbeSummary? = (rc == 0) ? DeviceProbeSummary(
                deviceName: cStringFromTuple(info.device_name),
                archName: cStringFromTuple(info.arch_name),
                gpuGeneration: info.gpu_generation,
                hasTensorUnits: info.has_tensor_units != 0,
                hasMetal4: info.has_metal4 != 0,
                osVersion: "\(info.os_major).\(info.os_minor).\(info.os_patch)",
                recommendedMaxWorkingSetGiB: Double(info.recommended_max_working_set) / giB,
                maxBufferLengthGiB: Double(info.max_buffer_length) / giB,
                currentAllocatedGiB: Double(info.current_allocated_size) / giB,
                physicalMemoryGiB: Double(info.physical_memory) / giB,
                procAvailableMemoryGiB: Double(info.proc_available_memory) / giB,
                physFootprintGiB: Double(info.phys_footprint) / giB,
                shadersPassed: info.shaders_passed,
                shadersTotal: info.shaders_total,
                shaderCompileMs: info.shader_compile_ms,
                shaderReport: cStringFromTuple(info.shader_report)
            ) : nil

            DispatchQueue.main.async {
                self.probe = devSummary
                self.probeStatus = "Running safe Metal memory ramp (leaving 768 MiB headroom)..."
            }

            var ramp = TfIosMemoryRampResult()
            _ = tf_ios_probe_memory_ramp(14336, 768, &ramp)
            let rampSummary = MemoryRampSummary(
                targetMB: ramp.target_mb,
                allocatedMB: ramp.allocated_mb,
                metalAllocatedAtPeakGiB: Double(ramp.metal_allocated_at_peak) / giB,
                procAvailableBeforeGiB: Double(ramp.proc_available_before) / giB,
                procAvailableAtPeakGiB: Double(ramp.proc_available_at_peak) / giB,
                procAvailableAfterGiB: Double(ramp.proc_available_after) / giB,
                physFootprintAtPeakGiB: Double(ramp.phys_footprint_at_peak) / giB,
                stoppedByHeadroom: ramp.stopped_by_headroom != 0,
                stoppedByAllocFail: ramp.stopped_by_alloc_fail != 0
            )

            DispatchQueue.main.async {
                self.memoryRamp = rampSummary
                self.probeStatus = "Benchmarking uncached NVMe pread() latency & bandwidth..."
            }

            var nv = TfIosNvmeBenchResult()
            let scratchPath = docs.path
            scratchPath.withCString { cpath in
                _ = tf_ios_probe_nvme_pread(cpath, 64, &nv)
            }
            let nvSummary = NvmeBenchSummary(
                fileSizeMB: Double(nv.file_size_bytes) / (1024.0 * 1024.0),
                ple4kbAvgUs: nv.ple_4kb_avg_us,
                ple4kbIops: nv.ple_4kb_iops,
                expert768kbAvgMs: nv.expert_768kb_avg_ms,
                expert768kbMBs: nv.expert_768kb_mb_s,
                status: nv.status,
                errorMsg: cStringFromTuple(nv.error_msg)
            )

            let receipt = FullProbeReceipt(
                timestampUTC: ISO8601DateFormatter().string(from: Date()),
                device: devSummary,
                memoryRamp: rampSummary,
                nvme: nvSummary
            )
            if let encoded = try? JSONEncoder().encode(receipt) {
                let outURL = docs.appendingPathComponent("probe_report.json")
                try? encoded.write(to: outURL, options: .atomic)
                if let jsonStr = String(data: encoded, encoding: .utf8) {
                    logger.notice("TF_IOS_PROBE_JSON \(jsonStr, privacy: .public)")
                }
            }

            DispatchQueue.main.async {
                self.nvmeBench = nvSummary
                self.probeRunning = false
                self.probeStatus = "Probe complete (saved Documents/probe_report.json)"
            }
        }
    }

    func refreshLocalModels() {
        let fm = FileManager.default
        let root = modelsRootURL
        guard let entries = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey]) else {
            localModels = []
            return
        }
        var found: [LocalModelInfo] = []
        for dir in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let cfg = dir.appendingPathComponent("config.json")
            guard fm.fileExists(atPath: cfg.path) else { continue }
            var total: UInt64 = 0
            var count = 0
            var hasVis = false
            if let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey]) {
                for f in files {
                    if f.lastPathComponent.hasPrefix("vision-") && f.pathExtension == "safetensors" {
                        hasVis = true
                    }
                    if let sz = try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                        total += UInt64(sz)
                        count += 1
                    }
                }
            }
            found.append(LocalModelInfo(
                id: dir.lastPathComponent,
                name: dir.lastPathComponent,
                path: dir,
                totalBytes: total,
                fileCount: count,
                hasVisionShard: hasVis
            ))
        }
        localModels = found
    }

    func unloadModel() {
        let old = handle
        handle = nil
        loadedModelName = nil
        modelHasVision = false
        hasActiveConversation = false
        if let old = old {
            workQueue.async {
                tf_qwen4_close(old)
            }
        }
    }

    func loadModel(_ model: LocalModelInfo) {
        guard !isLoadingModel else { return }
        unloadModel()
        isLoadingModel = true
        lastError = nil
        loadStage = "opening"
        loadProgress = 0
        loadDetail = model.name

        let ctx = contextLength
        let cacheMB = expertCacheMB
        let q8: UInt32 = useQ8Backbone ? 1 : 0
        let modelPath = model.path.path

        let pbox = ProgressCallbackBox { stage, pct, detail in
            DispatchQueue.main.async {
                self.loadStage = stage
                self.loadProgress = pct
                self.loadDetail = detail
            }
        }
        let pOpaque = Unmanaged.passRetained(pbox).toOpaque()

        workQueue.async {
            var newHandle: OpaquePointer?
            var errBuf = [CChar](repeating: 0, count: 512)
            let rc: Int32 = modelPath.withCString { cpath in
                var p = TfQwen4OpenParams(
                    model_dir: cpath,
                    context_len: ctx,
                    max_batch_rows: 0,
                    expert_cache_mb: cacheMB,
                    use_q8_backbone: q8,
                    pread_mode: 1
                )
                return tf_qwen4_open(&p, cProgressCallback, pOpaque, &newHandle, &errBuf, errBuf.count)
            }
            Unmanaged<ProgressCallbackBox>.fromOpaque(pOpaque).release()

            let hasVis = (rc == 0 && newHandle != nil) ? (tf_qwen4_has_vision(newHandle) != 0) : false
            let errStr = String(cString: errBuf)
            DispatchQueue.main.async {
                self.isLoadingModel = false
                if rc == 0, let h = newHandle {
                    self.handle = h
                    self.loadedModelName = model.name
                    self.lastLoadedModelName = model.name
                    self.persistSettings()
                    self.modelHasVision = hasVis
                    self.hasActiveConversation = false
                    self.needsContextReplay = !self.messages.isEmpty
                    self.wasCacheSuspendedForBackground = false
                    self.loadDetail = hasVis ? "Loaded (Vision Ready)" : "Loaded"
                    self.selectedTab = 2
                    self.refreshStats()
                } else {
                    self.lastError = "Load failed (\(rc)): \(errStr)"
                }
            }
        }
    }

    func refreshStats() {
        guard let h = handle else { return }
        workQueue.async {
            var st = TfQwen4MemoryStats()
            if tf_qwen4_stats(h, &st) == 0 {
                let metalGiB = Double(st.metal_allocated_bytes) / giB
                let availGiB = Double(st.proc_available_bytes) / giB
                let footGiB = Double(st.phys_footprint_bytes) / giB
                let cacheInfo: String
                if st.resident_all_experts != 0 {
                    cacheInfo = "Experts: 100% resident"
                } else if st.expert_cache_slots_total > 0 {
                    cacheInfo = "LRU \(st.expert_cache_slots_used)/\(st.expert_cache_slots_total)"
                } else {
                    cacheInfo = ""
                }
                let ctxInfo = "ctx \(st.current_pos)/\(st.context_capacity)"
                let curPos = st.current_pos
                let ctxCap = st.context_capacity
                DispatchQueue.main.async {
                    self.currentContextPos = curPos
                    self.currentContextCapacity = ctxCap
                    self.liveHud = String(format: "Metal %.2fG | Foot %.2fG | Avail %.2fG | %@ | %@", metalGiB, footGiB, availGiB, cacheInfo, ctxInfo)
                }
            }
        }
    }

    private func buildSystemPrompt(useTools: Bool, allowWeb: Bool, summary: String) -> String {
        var sys = ToolRuntime.systemPrompt(
            basePrompt: "You are Qwen4, a helpful local multimodal AI assistant running natively on Apple Silicon. Be accurate, clear, and natural.",
            toolsEnabled: useTools,
            allowWebFetch: allowWeb
        )
        let trimmedSummary = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedSummary.isEmpty {
            sys += "\n\nConversation summary so far:\n\(trimmedSummary)"
        }
        return sys
    }

    private func formatMessageForPrompt(_ msg: ChatMessage, maxChars: Int) -> String {
        var body = msg.content
        if let att = msg.attachedText, !att.isEmpty {
            let title = msg.attachmentTitle ?? "document"
            body = "[Attached file: \(title)]\n\(att)\n\n\(body)"
        }
        if body.count > maxChars {
            return String(body.prefix(maxChars)) + "\n...[truncated]"
        }
        return body
    }

    private func buildReplayPrompt(
        priorMessages: [ChatMessage],
        summary: String,
        sys: String,
        nextUserText: String,
        mediaTag: String,
        thinkOpen: String,
        contextCapacity: UInt32
    ) -> String {
        // Reserve room for system prompt, next user turn, and generation headroom.
        let budgetChars = max(2048, Int(contextCapacity) * 3 - sys.count - nextUserText.count - 2048)
        let startIdx = min(compactedThroughCount, priorMessages.count)
        let tailSlice = Array(priorMessages[startIdx...])

        var kept: [String] = []
        var usedChars = 0
        for msg in tailSlice.reversed() {
            let text = formatMessageForPrompt(msg, maxChars: max(1024, budgetChars / 2))
            let block: String
            if msg.role == "user" {
                block = "<|im_start|>user\n\(text)<|im_end|>\n"
            } else {
                block = "<|im_start|>assistant\n<think>\n\n</think>\n\n\(text)<|im_end|>\n"
            }
            if usedChars + block.count > budgetChars && !kept.isEmpty {
                break
            }
            kept.append(block)
            usedChars += block.count
        }
        let historyBlock = kept.reversed().joined()
        return "<|im_start|>system\n\(sys)<|im_end|>\n\(historyBlock)<|im_start|>user\n\(mediaTag)\(nextUserText)<|im_end|>\n<|im_start|>assistant\n\(thinkOpen)"
    }

    private func runCompaction(h: OpaquePointer, priorMessages: [ChatMessage], contextCapacity: UInt32, keepTail: Int) async -> Bool {
        let cutEnd = max(0, priorMessages.count - keepTail)
        guard cutEnd > compactedThroughCount || (cutEnd == 0 && priorMessages.count >= 2) else {
            return false
        }
        let actualEnd = cutEnd > compactedThroughCount ? cutEnd : max(1, priorMessages.count - 1)
        let slice = Array(priorMessages[min(compactedThroughCount, actualEnd)..<actualEnd])
        guard !slice.isEmpty else { return false }

        var transcriptParts: [String] = []
        if !compactedSummary.isEmpty {
            transcriptParts.append("Existing summary:\n\(compactedSummary)")
        }
        for m in slice {
            let label = m.role == "user" ? "User" : "Assistant"
            let body = formatMessageForPrompt(m, maxChars: 2400)
            transcriptParts.append("\(label): \(body)")
        }
        let maxTranscriptChars = min(14_000, max(2_000, Int(contextCapacity) * 2))
        var transcript = transcriptParts.joined(separator: "\n\n")
        if transcript.count > maxTranscriptChars {
            transcript = String(transcript.suffix(maxTranscriptChars))
        }

        let summarySys = "Summarize the following conversation factually and concisely as dense bullet points. Preserve key facts, decisions, names, numbers, file details, code, and open tasks."
        let summaryPrompt = "<|im_start|>system\n\(summarySys)<|im_end|>\n<|im_start|>user\n\(transcript)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        self.statusBanner = "Compacting earlier conversation..."
        self.logBreadcrumb("compact_begin msgs=\(slice.count) chars=\(transcript.count)")

        let sumResult: (rc: Int32, text: String) = await workQueue.run {
            let box = TokenCallbackBox { _, _ in }
            let opaque = Unmanaged.passRetained(box).toOpaque()
            var stats = TfQwen4GenStats()
            var errBuf = [CChar](repeating: 0, count: 512)
            let rc: Int32 = summaryPrompt.withCString { cprompt in
                var gp = TfQwen4GenParams(
                    prompt: cprompt,
                    system_prompt: nil,
                    max_new_tokens: 384,
                    temperature: 0.2,
                    top_p: 0.9,
                    top_k: 20,
                    presence_penalty: 0.0,
                    enable_thinking: 0,
                    raw_prompt: 1,
                    seed: 42
                )
                return tf_qwen4_generate_multimodal(h, &gp, nil, 0, 1, cTokenCallback, opaque, &stats, &errBuf, errBuf.count)
            }
            box.finish()
            let text = box.rawAssistantText.trimmingCharacters(in: .whitespacesAndNewlines)
            Unmanaged<TokenCallbackBox>.fromOpaque(opaque).release()
            _ = tf_qwen4_reset(h)
            return (rc, text)
        }

        guard sumResult.rc == 0, !sumResult.text.isEmpty else {
            self.logBreadcrumb("compact_failed rc=\(sumResult.rc)")
            return false
        }
        self.compactedSummary = sumResult.text
        self.compactedThroughCount = actualEnd
        self.hasActiveConversation = false
        self.needsContextReplay = true
        self.persistActiveThread()
        self.logBreadcrumb("compact_done summary_chars=\(sumResult.text.count) through=\(actualEnd)")
        return true
    }

    func compactHistoryNow() {
        guard !isGenerating, let h = handle, messages.count >= 2 else { return }
        isGenerating = true
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true
        let snapshot = messages
        Task {
            defer {
                UIApplication.shared.isIdleTimerDisabled = false
                self.isGenerating = false
                self.statusBanner = ""
                self.refreshStats()
            }
            let cap = max(self.currentContextCapacity, self.contextLength)
            let ok = await self.runCompaction(h: h, priorMessages: snapshot, contextCapacity: cap, keepTail: min(2, snapshot.count))
            if !ok {
                self.lastError = "Could not compact history right now."
            }
        }
    }

    func continueLastMessage(voice: VoiceManager? = nil) {
        guard !isGenerating, let lastIdx = messages.indices.last, messages[lastIdx].role == "assistant" else { return }
        messages[lastIdx].hitMaxOutput = false
        sendPrompt(
            "Continue seamlessly from exactly where you stopped without repeating anything you already wrote.",
            image: nil,
            document: nil,
            voice: voice,
            appendToAssistantIndex: lastIdx
        )
    }

    func regenerateLastMessage(voice: VoiceManager? = nil) {
        guard !isGenerating, messages.count >= 2 else { return }
        guard messages.last?.role == "assistant" else { return }
        let userIdx = messages.count - 2
        guard messages[userIdx].role == "user" else { return }
        let prevUser = messages[userIdx]
        let doc: AttachedDocument? = if let txt = prevUser.attachedText, !txt.isEmpty {
            AttachedDocument(filename: prevUser.attachmentTitle ?? "document", text: txt, pageCount: nil, wasTruncated: false)
        } else {
            nil
        }
        messages.removeLast(2)
        hasActiveConversation = false
        needsContextReplay = !messages.isEmpty
        compactedThroughCount = min(compactedThroughCount, messages.count)
        sendPrompt(prevUser.content, image: prevUser.image, document: doc, voice: voice)
    }

    func sendPrompt(
        _ text: String,
        image: UIImage? = nil,
        document: AttachedDocument? = nil,
        voice: VoiceManager? = nil,
        appendToAssistantIndex: Int? = nil
    ) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (!trimmed.isEmpty || image != nil || document != nil), !isGenerating, let h = handle else { return }

        let priorMessagesSnapshot = messages
        let defaultPrompt: String
        if image != nil {
            defaultPrompt = "Describe this image in detail."
        } else if let doc = document {
            defaultPrompt = "Summarize and analyze \(doc.filename)."
        } else {
            defaultPrompt = ""
        }
        let userPrompt = trimmed.isEmpty ? defaultPrompt : trimmed
        let effectiveUserPrompt: String
        if let doc = document {
            effectiveUserPrompt = "[Attached file: \(doc.filename)]\n\(doc.text)\n\n\(userPrompt)"
        } else {
            effectiveUserPrompt = userPrompt
        }

        let assistantIdx: Int
        let isContinuation = (appendToAssistantIndex != nil)
        if let existingIdx = appendToAssistantIndex, existingIdx < messages.count {
            assistantIdx = existingIdx
            if !messages[assistantIdx].content.isEmpty && !messages[assistantIdx].content.hasSuffix("\n") && !messages[assistantIdx].content.hasSuffix(" ") {
                messages[assistantIdx].content += " "
            }
        } else {
            messages.append(ChatMessage(
                role: "user",
                image: image,
                attachmentTitle: document?.filename,
                attachedText: document?.text,
                content: userPrompt
            ))
            assistantIdx = messages.count
            messages.append(ChatMessage(role: "assistant"))
        }

        isGenerating = true
        statusBanner = image != nil ? "Encoding photo on Metal vision tower..." : ""
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true
        voice?.beginAssistantStream()

        let thinking = enableThinking
        let temp = temperature
        let maxTok = maxNewTokens
        let useTools = toolsEnabled
        let allowWeb = allowWebFetch
        let imgMaxTok = visionMaxTokens
        let docsURL = documentsURL
        let allowAutoCompact = autoCompactEnabled

        // Convert UIImage to tight RGB bytes off the main thread inside our async Task.
        Task {
            self.logBreadcrumb("send_begin img=\(image != nil) doc=\(document != nil) cont=\(isContinuation)")
            defer {
                UIApplication.shared.isIdleTimerDisabled = false
                self.isGenerating = false
                self.statusBanner = ""
                self.activeTokenBox = nil
                self.persistActiveThread()
                self.refreshStats()
                self.logBreadcrumb("send_end")
            }

            var rgbPayload: (data: Data, width: UInt32, height: UInt32)? = nil
            if let uiImg = image {
                if !self.modelHasVision {
                    self.lastError = "Attached photo ignored: this model pack does not include vision-bf16.safetensors."
                    return
                }
                let targetSide = ImageRgbConverter.maxSideForTokens(imgMaxTok)
                rgbPayload = await Task.detached(priority: .userInitiated) {
                    ImageRgbConverter.toRgbBytes(uiImg, maxSide: targetSide)
                }.value
                guard rgbPayload != nil else {
                    self.lastError = "Failed to decode attached image."
                    return
                }
            }

            let preStats: TfQwen4MemoryStats? = await workQueue.run {
                var st = TfQwen4MemoryStats()
                return tf_qwen4_stats(h, &st) == 0 ? st : nil
            }
            let ctxCap: UInt32 = preStats?.context_capacity ?? self.contextLength
            let curPos: UInt32 = preStats?.current_pos ?? self.currentContextPos
            let estIncoming = UInt32(max(16, effectiveUserPrompt.count / 3)) + (image != nil ? imgMaxTok : 0) + 128

            if allowAutoCompact && priorMessagesSnapshot.count >= 2 && ctxCap > 0 {
                let threshold = UInt32(Double(ctxCap) * 0.85)
                let liveOverflow = self.hasActiveConversation && !self.needsContextReplay && (curPos + estIncoming >= threshold)
                let replayChars = self.compactedSummary.count + priorMessagesSnapshot[min(self.compactedThroughCount, priorMessagesSnapshot.count)...].reduce(0) { $0 + $1.content.count + ($1.attachedText?.count ?? 0) }
                let replayOverflow = self.needsContextReplay && (UInt32(replayChars / 3) + estIncoming + 256 >= UInt32(Double(ctxCap) * 0.78))
                if liveOverflow || replayOverflow {
                    _ = await self.runCompaction(h: h, priorMessages: priorMessagesSnapshot, contextCapacity: ctxCap, keepTail: 4)
                }
            }

            let thinkOpen = thinking ? "<think>\n" : "<think>\n\n</think>\n\n"
            let mediaTag = (rgbPayload != nil) ? "<|vision_start|><|image_pad|><|vision_end|>" : ""
            let needsFullReset = !self.hasActiveConversation || self.needsContextReplay

            var turnPrompt: String
            if needsFullReset {
                let sys = self.buildSystemPrompt(useTools: useTools, allowWeb: allowWeb, summary: self.compactedSummary)
                if self.needsContextReplay && !priorMessagesSnapshot.isEmpty {
                    self.statusBanner = "Restoring conversation context..."
                    turnPrompt = self.buildReplayPrompt(
                        priorMessages: priorMessagesSnapshot,
                        summary: self.compactedSummary,
                        sys: sys,
                        nextUserText: effectiveUserPrompt,
                        mediaTag: mediaTag,
                        thinkOpen: thinkOpen,
                        contextCapacity: ctxCap
                    )
                } else {
                    turnPrompt = "<|im_start|>system\n\(sys)<|im_end|>\n<|im_start|>user\n\(mediaTag)\(effectiveUserPrompt)<|im_end|>\n<|im_start|>assistant\n\(thinkOpen)"
                }
            } else {
                turnPrompt = "<|im_end|>\n<|im_start|>user\n\(mediaTag)\(effectiveUserPrompt)<|im_end|>\n<|im_start|>assistant\n\(thinkOpen)"
            }

            var currentReset: UInt32 = needsFullReset ? 1 : 0
            var currentImage = rgbPayload
            let maxToolRounds = 4

            var aggPromptTok: UInt32 = 0
            var aggGenTok: UInt32 = 0
            var aggPrefillMs: Double = 0
            var aggDecodeMs: Double = 0
            var aggHits: UInt64 = 0
            var aggMisses: UInt64 = 0
            var aggIoMs: Double = 0
            var finalMetalBytes: UInt64 = 0

            for round in 0...maxToolRounds {
                let isToolFollowup = (round > 0)
                if isToolFollowup {
                    self.statusBanner = "Continuing after tool result..."
                } else if currentImage == nil {
                    self.statusBanner = ""
                }

                let tbox = TokenCallbackBox { chunk, isThink in
                    DispatchQueue.main.async {
                        guard assistantIdx < self.messages.count else { return }
                        if !self.statusBanner.isEmpty {
                            self.statusBanner = ""
                        }
                        if isThink {
                            self.messages[assistantIdx].thinking += chunk
                        } else {
                            self.messages[assistantIdx].content += chunk
                            voice?.feedStreamedText(chunk)
                        }
                    }
                }
                self.activeTokenBox = tbox
                let tOpaque = Unmanaged.passRetained(tbox).toOpaque()

                let promptCopy = turnPrompt
                let imgCopy = currentImage
                let resetFlag = currentReset

                let statusBox = ProgressCallbackBox { _, _, detail in
                    DispatchQueue.main.async {
                        self.statusBanner = detail
                    }
                }
                let sOpaque = Unmanaged.passRetained(statusBox).toOpaque()

                let result: (rc: Int32, stats: TfQwen4GenStats, err: String, rawText: String, cancelled: Bool) = await workQueue.run {
                    tf_qwen4_set_status_cb(h, cProgressCallback, sOpaque)
                    defer {
                        tf_qwen4_set_status_cb(h, nil, nil)
                        Unmanaged<ProgressCallbackBox>.fromOpaque(sOpaque).release()
                    }
                    var stats = TfQwen4GenStats()
                    var errBuf = [CChar](repeating: 0, count: 512)
                    let rc: Int32 = promptCopy.withCString { cprompt in
                        var gp = TfQwen4GenParams(
                            prompt: cprompt,
                            system_prompt: nil,
                            max_new_tokens: maxTok,
                            temperature: temp,
                            top_p: 0.9,
                            top_k: 20,
                            presence_penalty: 0.0,
                            enable_thinking: thinking ? 1 : 0,
                            raw_prompt: 1,
                            seed: UInt64.random(in: 1...UInt64.max)
                        )
                        if let ic = imgCopy {
                            return ic.data.withUnsafeBytes { rawBuf in
                                let ptr = rawBuf.bindMemory(to: UInt8.self).baseAddress
                                var tfImg = TfQwen4Image(rgb: ptr, width: ic.width, height: ic.height, max_tokens: imgMaxTok)
                                return tf_qwen4_generate_multimodal(h, &gp, &tfImg, 1, resetFlag, cTokenCallback, tOpaque, &stats, &errBuf, errBuf.count)
                            }
                        } else {
                            return tf_qwen4_generate_multimodal(h, &gp, nil, 0, resetFlag, cTokenCallback, tOpaque, &stats, &errBuf, errBuf.count)
                        }
                    }
                    tbox.finish()
                    let raw = tbox.rawAssistantText
                    let cancelled = tbox.cancelled
                    Unmanaged<TokenCallbackBox>.fromOpaque(tOpaque).release()
                    return (rc, stats, String(cString: errBuf), raw, cancelled)
                }

                    self.logBreadcrumb(String(format: "send_done rc=%d prompt=%u (%.1f tok/s) gen=%u (%.1f tok/s) io=%.0fms misses=%llu",
                                              result.rc,
                                              result.stats.prompt_tokens, result.stats.prefill_tok_s,
                                              result.stats.generated_tokens, result.stats.decode_tok_s,
                                              result.stats.expert_io_ms, result.stats.expert_cache_misses))
                if result.rc != 0 {
                    self.lastError = "Generate failed (\(result.rc)): \(result.err)"
                    break
                }

                self.hasActiveConversation = true
                self.needsContextReplay = false
                self.wasCacheSuspendedForBackground = false
                currentReset = 0
                currentImage = nil

                aggPromptTok += result.stats.prompt_tokens
                aggGenTok += result.stats.generated_tokens
                aggPrefillMs += result.stats.prefill_ms
                aggDecodeMs += result.stats.decode_ms
                aggHits += result.stats.expert_cache_hits
                aggMisses += result.stats.expert_cache_misses
                aggIoMs += result.stats.expert_io_ms
                finalMetalBytes = result.stats.metal_allocated_bytes

                if result.cancelled || !useTools || round == maxToolRounds {
                    break
                }

                let parsed = ToolRuntime.parseToolCalls(from: result.rawText)
                if parsed.calls.isEmpty {
                    break
                }

                // Replace raw <tool_call> XML in UI bubble with clean visible text + Tool cards.
                if assistantIdx < self.messages.count {
                    let fullCleaned = ToolRuntime.parseToolCalls(from: self.messages[assistantIdx].content).cleanedText
                    self.messages[assistantIdx].content = fullCleaned
                }

                var toolResponseBlocks: [String] = []
                for call in parsed.calls {
                    self.statusBanner = "Running tool: \(call.name)..."
                    let rec = await ToolRuntime.execute(call, allowWebFetch: allowWeb, documentsURL: docsURL)
                    if assistantIdx < self.messages.count {
                        self.messages[assistantIdx].toolRecords.append(rec)
                    }
                    toolResponseBlocks.append("<tool_response>\n[\(rec.name)]\n\(rec.output)\n</tool_response>")
                }

                let toolPayload = toolResponseBlocks.joined(separator: "\n")
                turnPrompt = "<|im_end|>\n<|im_start|>tool\n\(toolPayload)\n<|im_end|>\n<|im_start|>assistant\n\(thinkOpen)"
            }

            voice?.flushStreamedSpeech()

            let finalMemStats: TfQwen4MemoryStats? = await workQueue.run {
                var st = TfQwen4MemoryStats()
                return tf_qwen4_stats(h, &st) == 0 ? st : nil
            }

            if assistantIdx < self.messages.count, aggGenTok > 0 {
                let prefillTokS = aggPrefillMs > 0 ? Double(aggPromptTok) / (aggPrefillMs / 1000.0) : 0
                let decodeTokS = aggDecodeMs > 0 ? Double(aggGenTok) / (aggDecodeMs / 1000.0) : 0
                let totalExp = aggHits + aggMisses
                let hitPct = totalExp > 0 ? (100.0 * Double(aggHits) / Double(totalExp)) : 100.0
                var stopSuffix = ""
                var reachedOutputCap = false
                if let mem = finalMemStats, mem.context_capacity > 0, mem.current_pos + 1 >= mem.context_capacity {
                    stopSuffix = " | Context full (\(mem.current_pos)/\(mem.context_capacity))"
                } else if aggGenTok >= maxTok {
                    stopSuffix = " | Hit max output (\(maxTok) tok)"
                    reachedOutputCap = true
                }
                self.messages[assistantIdx].hitMaxOutput = reachedOutputCap
                self.messages[assistantIdx].statsLine = String(
                    format: "Prefill %u tok (%.1f tok/s) | Decode %u tok (%.1f tok/s) | Cache %.1f%% hit (%.0f ms IO) | Metal %.2f GiB%@",
                    aggPromptTok, prefillTokS,
                    aggGenTok, decodeTokS,
                    hitPct, aggIoMs,
                    Double(finalMetalBytes) / giB,
                    stopSuffix
                )
            }
        }
    }

    func logBreadcrumb(_ tag: String) {
        let ts = ISO8601DateFormatter().string(from: Date())
        let line = "[\(ts)] \(tag) | \(liveHud)\n"
        let url = documentsURL.appendingPathComponent("last_trace.txt")
        if let data = line.data(using: .utf8) {
            if let fh = try? FileHandle(forWritingTo: url) {
                _ = try? fh.seekToEnd()
                try? fh.write(contentsOf: data)
                try? fh.close()
            } else {
                try? data.write(to: url, options: .atomic)
            }
        }
    }

    func suspendExpertCacheForUI() async {
        guard !isGenerating, let h = handle else { return }
        let shouldSuspend: Bool = await workQueue.run {
            var st = TfQwen4MemoryStats()
            if tf_qwen4_stats(h, &st) == 0 && st.proc_available_bytes >= 500 * 1024 * 1024 {
                return false
            }
            return true
        }
        guard shouldSuspend else {
            logBreadcrumb("suspend_skipped_headroom_ok")
            return
        }
        logBreadcrumb("suspend_begin")
        await workQueue.run {
            tf_qwen4_suspend_cache(h)
        }
        await refreshStatsAsync()
        logBreadcrumb("suspend_done")
    }

    func refreshStatsAsync() async {
        guard let h = handle else { return }
        let st: TfQwen4MemoryStats? = await workQueue.run {
            var s = TfQwen4MemoryStats()
            return tf_qwen4_stats(h, &s) == 0 ? s : nil
        }
        if let st = st {
            let metalGiB = Double(st.metal_allocated_bytes) / giB
            let availGiB = Double(st.proc_available_bytes) / giB
            let footGiB = Double(st.phys_footprint_bytes) / giB
            let cacheInfo = st.resident_all_experts != 0 ? "Experts: 100% resident" : "LRU \(st.expert_cache_slots_used)/\(st.expert_cache_slots_total)"
            let ctxInfo = "ctx \(st.current_pos)/\(st.context_capacity)"
            self.currentContextPos = st.current_pos
            self.currentContextCapacity = st.context_capacity
            self.liveHud = String(format: "Metal %.2fG | Foot %.2fG | Avail %.2fG | %@ | %@", metalGiB, footGiB, availGiB, cacheInfo, ctxInfo)
        }
    }

    func resumeExpertCacheAfterUI() {
        guard !isGenerating, let h = handle else { return }
        logBreadcrumb("resume_begin")
        workQueue.async {
            _ = tf_qwen4_resume_cache(h)
            DispatchQueue.main.async {
                self.refreshStats()
                self.logBreadcrumb("resume_done")
            }
        }
    }

    func cancelGeneration() {
        activeTokenBox?.cancelled = true
    }

    func resetConversation() {
        startNewChat(saveCurrent: true)
    }

    func cancelDownload() {
        activeDownloadTask?.cancel()
        activeDownloadTask = nil
        isDownloading = false
        downloadStatus = "Download cancelled (partial files kept for resume)"
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private final class StreamingFileDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let destPartURL: URL
        private let expectedSize: UInt64
        private let onProgress: (UInt64, Double) -> Void

        private var fileHandle: FileHandle?
        private var receivedBytes: UInt64 = 0
        private var startOffset: UInt64 = 0
        private var lastProgressEmit = Date.distantPast
        private var speedWindowStart = Date()
        private var speedWindowBytes: UInt64 = 0
        private var currentSpeedMBs: Double = 0
        private var lastDataTime = Date()
        private var stallTimer: DispatchSourceTimer?
        private var stalledOut = false
        private var httpError: Error?
        private var activeTask: URLSessionDataTask?
        private var continuation: CheckedContinuation<UInt64, Error>?
        private let stateLock = NSLock()
        private var finished = false

        init(partURL: URL, expectedSize: UInt64, onProgress: @escaping (UInt64, Double) -> Void) {
            self.destPartURL = partURL
            self.expectedSize = expectedSize
            self.onProgress = onProgress
            super.init()
        }

        func cancel() {
            stateLock.lock()
            let t = activeTask
            stateLock.unlock()
            t?.cancel()
        }

        func downloadOnce(from url: URL, resumeOffset: UInt64) async throws -> UInt64 {
            self.startOffset = resumeOffset
            self.receivedBytes = resumeOffset
            self.lastDataTime = Date()
            self.speedWindowStart = Date()
            self.speedWindowBytes = 0
            self.currentSpeedMBs = 0
            self.stalledOut = false
            self.httpError = nil
            self.finished = false

            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 45
            cfg.timeoutIntervalForResource = 14400
            cfg.waitsForConnectivity = true
            cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
            cfg.urlCache = nil

            let delegateQueue = OperationQueue()
            delegateQueue.maxConcurrentOperationCount = 1
            delegateQueue.qualityOfService = .utility
            let session = URLSession(configuration: cfg, delegate: self, delegateQueue: delegateQueue)

            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 45)
            if resumeOffset > 0 {
                req.setValue("bytes=\(resumeOffset)-", forHTTPHeaderField: "Range")
            }

            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (cont: CheckedContinuation<UInt64, Error>) in
                    self.stateLock.lock()
                    self.continuation = cont
                    let task = session.dataTask(with: req)
                    self.activeTask = task
                    self.startStallWatchdog(task: task)
                    self.stateLock.unlock()
                    task.resume()
                }
            } onCancel: {
                self.cancel()
            }
        }

        private func startStallWatchdog(task: URLSessionDataTask) {
            let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
            timer.schedule(deadline: .now() + 5, repeating: 5)
            timer.setEventHandler { [weak self] in
                guard let self = self else { return }
                self.stateLock.lock()
                let elapsed = Date().timeIntervalSince(self.lastDataTime)
                let done = self.finished
                if !done && elapsed >= 30.0 {
                    self.stalledOut = true
                    self.stateLock.unlock()
                    task.cancel()
                } else {
                    self.stateLock.unlock()
                }
            }
            self.stallTimer = timer
            timer.resume()
        }

        private func cleanup(session: URLSession) {
            stallTimer?.cancel()
            stallTimer = nil
            try? fileHandle?.synchronize()
            try? fileHandle?.close()
            fileHandle = nil
            session.invalidateAndCancel()
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            stateLock.lock()
            lastDataTime = Date()
            stateLock.unlock()

            guard let http = response as? HTTPURLResponse else {
                httpError = NSError(domain: "HF", code: 10, userInfo: [NSLocalizedDescriptionKey: "Non-HTTP response"])
                completionHandler(.cancel)
                return
            }

            let fm = FileManager.default
            if http.statusCode == 206 && startOffset > 0 {
                do {
                    let fh = try FileHandle(forWritingTo: destPartURL)
                    try fh.seekToEnd()
                    fileHandle = fh
                    receivedBytes = startOffset
                    completionHandler(.allow)
                } catch {
                    httpError = error
                    completionHandler(.cancel)
                }
            } else if http.statusCode == 200 {
                if fm.fileExists(atPath: destPartURL.path) {
                    try? fm.removeItem(at: destPartURL)
                }
                fm.createFile(atPath: destPartURL.path, contents: nil)
                do {
                    fileHandle = try FileHandle(forWritingTo: destPartURL)
                    receivedBytes = 0
                    startOffset = 0
                    completionHandler(.allow)
                } catch {
                    httpError = error
                    completionHandler(.cancel)
                }
            } else if http.statusCode == 416 {
                // Range not satisfiable: stale partial file; clear it so retry starts cleanly.
                try? fm.removeItem(at: destPartURL)
                httpError = NSError(domain: "HF", code: 416, userInfo: [NSLocalizedDescriptionKey: "HTTP 416 range mismatch (restarting file)"])
                completionHandler(.cancel)
            } else {
                httpError = NSError(domain: "HF", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) downloading file"])
                completionHandler(.cancel)
            }
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            do {
                try fileHandle?.write(contentsOf: data)
            } catch {
                httpError = error
                dataTask.cancel()
                return
            }
            let now = Date()
            stateLock.lock()
            lastDataTime = now
            stateLock.unlock()

            receivedBytes += UInt64(data.count)
            speedWindowBytes += UInt64(data.count)

            let winDt = now.timeIntervalSince(speedWindowStart)
            if winDt >= 1.0 {
                currentSpeedMBs = (Double(speedWindowBytes) / (1024.0 * 1024.0)) / winDt
                speedWindowStart = now
                speedWindowBytes = 0
            }
            if now.timeIntervalSince(lastProgressEmit) >= 0.25 {
                lastProgressEmit = now
                onProgress(receivedBytes, currentSpeedMBs)
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            stateLock.lock()
            if finished {
                stateLock.unlock()
                return
            }
            finished = true
            let wasStall = stalledOut
            let cont = continuation
            continuation = nil
            activeTask = nil
            stateLock.unlock()

            let finalBytes = receivedBytes
            cleanup(session: session)

            if let hErr = httpError {
                cont?.resume(throwing: hErr)
            } else if wasStall {
                cont?.resume(throwing: NSError(domain: "HF", code: NSURLErrorTimedOut, userInfo: [NSLocalizedDescriptionKey: "Connection stalled (no data for 30s)"]))
            } else if let err = error {
                if (err as NSError).code == NSURLErrorCancelled && Task.isCancelled {
                    cont?.resume(throwing: CancellationError())
                } else {
                    cont?.resume(throwing: err)
                }
            } else if expectedSize > 0 && finalBytes < expectedSize {
                cont?.resume(throwing: NSError(domain: "HF", code: 11, userInfo: [NSLocalizedDescriptionKey: "Short download (\(finalBytes)/\(expectedSize) bytes)"]))
            } else {
                onProgress(finalBytes, currentSpeedMBs)
                cont?.resume(returning: finalBytes)
            }
        }
    }

    private func downloadFileWithResume(
        from fileURL: URL,
        target: URL,
        expected: UInt64,
        fileName: String,
        fileIndex: Int,
        fileCount: Int,
        completedBaseBytes: UInt64,
        totalBytes: UInt64
    ) async throws -> UInt64 {
        let fm = FileManager.default
        let partURL = target.appendingPathExtension("part")
        let maxAttempts = 10

        for attempt in 1...maxAttempts {
            try Task.checkCancellation()

            var existingPart: UInt64 = 0
            if let attrs = try? fm.attributesOfItem(atPath: partURL.path),
               let sz = attrs[.size] as? UInt64 {
                if expected > 0 && sz == expected {
                    if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
                    try fm.moveItem(at: partURL, to: target)
                    return expected
                } else if expected > 0 && sz > expected {
                    try? fm.removeItem(at: partURL)
                    existingPart = 0
                } else {
                    existingPart = sz
                }
            }

            let totGiB = Double(totalBytes) / giB
            let expMB = Double(expected) / (1024.0 * 1024.0)
            let downloader = StreamingFileDownloader(partURL: partURL, expectedSize: expected) { recBytes, speedMBs in
                let overall = min(totalBytes, completedBaseBytes + recBytes)
                let prog = min(1.0, Double(overall) / Double(totalBytes))
                let recMB = Double(recBytes) / (1024.0 * 1024.0)
                let ovGiB = Double(overall) / giB
                let speedStr = speedMBs > 0.05 ? String(format: "%.1f MB/s", speedMBs) : "connecting..."
                Task { @MainActor in
                    self.downloadProgress = prog
                    self.downloadStatus = String(
                        format: "%@ (%.0f / %.0f MB, %@) | %.2f / %.2f GiB (%d/%d)",
                        fileName, recMB, expMB, speedStr, ovGiB, totGiB, fileIndex + 1, fileCount
                    )
                }
            }

            do {
                let got = try await downloader.downloadOnce(from: fileURL, resumeOffset: existingPart)
                if fm.fileExists(atPath: target.path) {
                    try fm.removeItem(at: target)
                }
                try fm.moveItem(at: partURL, to: target)
                return got
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                if Task.isCancelled { throw CancellationError() }
                if attempt == maxAttempts {
                    throw error
                }
                let resumeMB = Double((try? fm.attributesOfItem(atPath: partURL.path)[.size] as? UInt64) ?? existingPart) / (1024.0 * 1024.0)
                let waitSec = min(8, attempt * 2)
                await MainActor.run {
                    self.downloadStatus = String(
                        format: "Resuming %@ from %.0f MB (retry %d/%d in %ds: %@)",
                        fileName, resumeMB, attempt, maxAttempts, waitSec, error.localizedDescription
                    )
                }
                try await Task.sleep(nanoseconds: UInt64(waitSec) * 1_000_000_000)
            }
        }
        throw NSError(domain: "HF", code: 12, userInfo: [NSLocalizedDescriptionKey: "Exceeded retries for \(fileName)"])
    }

    func downloadPackFromHuggingFace() {
        guard !isDownloading else { return }
        let repo = hfRepoId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !repo.isEmpty, repo.contains("/") else {
            lastError = "Enter a valid Hugging Face repo id (e.g. BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS)"
            return
        }
        guard let apiURL = URL(string: "https://huggingface.co/api/models/\(repo)?blobs=true") else {
            lastError = "Invalid Hugging Face repo id"
            return
        }
        isDownloading = true
        downloadProgress = 0
        downloadStatus = "Fetching file list from Hugging Face..."
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true

        let folderName = repo.split(separator: "/").last.map(String.init) ?? "Qwen4-iOS"
        let rootURL = modelsRootURL

        activeDownloadTask = Task.detached {
            defer {
                Task { @MainActor in
                    UIApplication.shared.isIdleTimerDisabled = false
                    self.activeDownloadTask = nil
                }
            }
            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 45
            cfg.timeoutIntervalForResource = 120
            cfg.waitsForConnectivity = true
            let apiSession = URLSession(configuration: cfg)
            defer { apiSession.finishTasksAndInvalidate() }

            do {
                let (data, resp) = try await apiSession.data(from: apiURL)
                guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                    throw NSError(domain: "HF", code: 1, userInfo: [NSLocalizedDescriptionKey: "Hugging Face API returned error for \(repo)"])
                }
                struct HfSibling: Decodable {
                    let rfilename: String
                    let size: UInt64?
                }
                struct HfModelInfo: Decodable {
                    let siblings: [HfSibling]
                }
                let info = try JSONDecoder().decode(HfModelInfo.self, from: data)
                let wanted = info.siblings
                    .filter { s in
                        let n = s.rfilename
                        return !n.contains("/") && !n.hasPrefix(".") && n != "README.md" && n != ".gitattributes"
                    }
                    .sorted { a, b in
                        if (a.rfilename == "config.json") != (b.rfilename == "config.json") {
                            return a.rfilename != "config.json"
                        }
                        return (a.size ?? 0) < (b.size ?? 0)
                    }
                guard !wanted.isEmpty else {
                    throw NSError(domain: "HF", code: 2, userInfo: [NSLocalizedDescriptionKey: "No model files found in \(repo)"])
                }

                let destDir = rootURL.appendingPathComponent(folderName, isDirectory: true)
                try FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)

                let totalBytes = max(UInt64(1), wanted.reduce(UInt64(0)) { $0 + ($1.size ?? 0) })
                var doneBytes: UInt64 = 0

                for (idx, item) in wanted.enumerated() {
                    try Task.checkCancellation()
                    let target = destDir.appendingPathComponent(item.rfilename)
                    let expected = item.size ?? 0
                    if expected > 0,
                       let attrs = try? FileManager.default.attributesOfItem(atPath: target.path),
                       let existing = attrs[.size] as? UInt64, existing == expected {
                        doneBytes += expected
                        let prog = min(1.0, Double(doneBytes) / Double(totalBytes))
                        let doneGiB = Double(doneBytes) / giB
                        let totGiB = Double(totalBytes) / giB
                        await MainActor.run {
                            self.downloadProgress = prog
                            self.downloadStatus = String(format: "Verified %@ | %.2f / %.2f GiB (%d/%d)", item.rfilename, doneGiB, totGiB, idx + 1, wanted.count)
                        }
                        continue
                    }

                    let encoded = item.rfilename.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? item.rfilename
                    let fileURL = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(encoded)")!
                    let actual = try await self.downloadFileWithResume(
                        from: fileURL,
                        target: target,
                        expected: expected,
                        fileName: item.rfilename,
                        fileIndex: idx,
                        fileCount: wanted.count,
                        completedBaseBytes: doneBytes,
                        totalBytes: totalBytes
                    )
                    doneBytes += actual
                    let doneGiB = Double(doneBytes) / giB
                    let totGiB = Double(totalBytes) / giB
                    await MainActor.run {
                        self.downloadProgress = min(1.0, Double(doneBytes) / Double(totalBytes))
                        self.downloadStatus = String(format: "Downloaded %.2f / %.2f GiB (%d/%d files)", doneGiB, totGiB, idx + 1, wanted.count)
                    }
                }

                await MainActor.run {
                    self.isDownloading = false
                    self.downloadProgress = 1.0
                    self.downloadStatus = "Downloaded \(folderName) (\(String(format: "%.2f GiB", Double(doneBytes) / giB)))"
                    self.refreshLocalModels()
                }
            } catch is CancellationError {
                await MainActor.run {
                    self.isDownloading = false
                    self.downloadStatus = "Download cancelled (partial progress kept for Range resume)"
                }
            } catch {
                await MainActor.run {
                    self.isDownloading = false
                    self.lastError = "Hugging Face download failed: \(error.localizedDescription)"
                    self.downloadStatus = "Paused on error (tap Download to resume from last byte)"
                }
            }
        }
    }

    func downloadPackFromLAN() {
        guard !isDownloading else { return }
        let baseStr = downloadURLText.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let manifestURL = URL(string: "\(baseStr)/manifest.json") else {
            lastError = "Invalid server URL"
            return
        }
        isDownloading = true
        downloadProgress = 0
        downloadStatus = "Fetching manifest.json..."
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true

        Task.detached { [modelsRootURL] in
            defer {
                Task { @MainActor in
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            }
            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 300
            cfg.timeoutIntervalForResource = 7200
            cfg.waitsForConnectivity = true
            let session = URLSession(configuration: cfg)
            defer { session.finishTasksAndInvalidate() }
            do {
                let (data, _) = try await session.data(from: manifestURL)
                struct PackFile: Decodable { let name: String; let size: UInt64 }
                struct Manifest: Decodable { let model_name: String; let files: [PackFile] }
                let manifest = try JSONDecoder().decode(Manifest.self, from: data)
                let destDir = modelsRootURL.appendingPathComponent(manifest.model_name, isDirectory: true)
                try FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)

                let totalBytes = max(1, manifest.files.reduce(UInt64(0)) { $0 + $1.size })
                var doneBytes: UInt64 = 0

                for (idx, item) in manifest.files.enumerated() {
                    let target = destDir.appendingPathComponent(item.name)
                    if let attrs = try? FileManager.default.attributesOfItem(atPath: target.path),
                       let existing = attrs[.size] as? UInt64, existing == item.size {
                        doneBytes += item.size
                        await MainActor.run {
                            self.downloadProgress = Double(doneBytes) / Double(totalBytes)
                            self.downloadStatus = "Skipped existing \(item.name) (\(idx + 1)/\(manifest.files.count))"
                        }
                        continue
                    }
                    let sizeMB = Double(item.size) / (1024.0 * 1024.0)
                    await MainActor.run {
                        self.downloadStatus = String(format: "Downloading %@ (%.0f MB, %d/%d)...", item.name, sizeMB, idx + 1, manifest.files.count)
                    }
                    let encodedName = item.name.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? item.name
                    let fileURL = URL(string: "\(baseStr)/files/\(encodedName)")!
                    let (tmpURL, resp) = try await session.download(from: fileURL)
                    guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                        throw NSError(domain: "Download", code: 1, userInfo: [NSLocalizedDescriptionKey: "HTTP error downloading \(item.name)"])
                    }
                    if FileManager.default.fileExists(atPath: target.path) {
                        try FileManager.default.removeItem(at: target)
                    }
                    try FileManager.default.moveItem(at: tmpURL, to: target)
                    doneBytes += item.size
                    let doneGiB = Double(doneBytes) / giB
                    let totGiB = Double(totalBytes) / giB
                    await MainActor.run {
                        self.downloadProgress = Double(doneBytes) / Double(totalBytes)
                        self.downloadStatus = String(format: "Downloaded %.2f / %.2f GiB (%d/%d files)", doneGiB, totGiB, idx + 1, manifest.files.count)
                    }
                }

                await MainActor.run {
                    self.isDownloading = false
                    self.downloadProgress = 1.0
                    self.downloadStatus = "Downloaded \(manifest.model_name) (\(String(format: "%.2f GiB", Double(totalBytes) / giB)))"
                    self.refreshLocalModels()
                }
            } catch {
                await MainActor.run {
                    self.isDownloading = false
                    self.lastError = "Download failed: \(error.localizedDescription)"
                    self.downloadStatus = "Failed"
                }
            }
        }
    }
}
