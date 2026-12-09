import Foundation
import Combine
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
    let id = UUID()
    let role: String
    var thinking: String = ""
    var content: String = ""
    var statsLine: String = ""
}

struct LocalModelInfo: Identifiable {
    let id: String
    let name: String
    let path: URL
    let totalBytes: UInt64
    let fileCount: Int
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

private final class TokenCallbackBox {
    var cancelled = false
    let onToken: (String, Bool) -> Void
    init(_ onToken: @escaping (String, Bool) -> Void) { self.onToken = onToken }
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
        let data = Data(bytes: bytes, count: len)
        let str = String(decoding: data, as: UTF8.self)
        box.onToken(str, isThinking != 0)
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
    @Published var isLoadingModel = false
    @Published var loadStage = ""
    @Published var loadProgress: Float = 0
    @Published var loadDetail = ""
    @Published var lastError: String?

    @Published var selectedTab: Int = 0
    @Published var contextLength: UInt32 = 2048
    @Published var expertCacheMB: UInt32 = 0 // 0 = auto
    @Published var useQ8Backbone: Bool = false

    @Published var messages: [ChatMessage] = []
    @Published var isGenerating = false
    @Published var enableThinking = false
    @Published var temperature: Float = 0.7
    @Published var maxNewTokens: UInt32 = 512
    @Published var liveHud = ""

    @Published var downloadURLText = ""
    @Published var isDownloading = false
    @Published var downloadProgress: Double = 0
    @Published var downloadStatus = ""

    private var handle: OpaquePointer?
    private var activeTokenBox: TokenCallbackBox?
    private let workQueue = BigStackExecutor(name: "org.bobclawblaw.tensorfold.engine", stackSize: 8 * 1024 * 1024)

    var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    var modelsRootURL: URL {
        let u = documentsURL.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    init() {
        refreshLocalModels()
        runFullAutoProbe()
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
            if let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey]) {
                for f in files {
                    if let sz = try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                        total += UInt64(sz)
                        count += 1
                    }
                }
            }
            found.append(LocalModelInfo(id: dir.lastPathComponent, name: dir.lastPathComponent, path: dir, totalBytes: total, fileCount: count))
        }
        localModels = found
    }

    func unloadModel() {
        let old = handle
        handle = nil
        loadedModelName = nil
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
                    max_batch_rows: 64,
                    expert_cache_mb: cacheMB,
                    use_q8_backbone: q8,
                    pread_mode: 1
                )
                return tf_qwen4_open(&p, cProgressCallback, pOpaque, &newHandle, &errBuf, errBuf.count)
            }
            Unmanaged<ProgressCallbackBox>.fromOpaque(pOpaque).release()

            let errStr = String(cString: errBuf)
            DispatchQueue.main.async {
                self.isLoadingModel = false
                if rc == 0, let h = newHandle {
                    self.handle = h
                    self.loadedModelName = model.name
                    self.loadDetail = "Loaded"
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
                    cacheInfo = "LRU: \(st.expert_cache_slots_used)/\(st.expert_cache_slots_total) slots"
                } else {
                    cacheInfo = ""
                }
                DispatchQueue.main.async {
                    self.liveHud = String(format: "Metal %.2f GiB | Foot %.2f GiB | Avail %.2f GiB %@", metalGiB, footGiB, availGiB, cacheInfo)
                }
            }
        }
    }

    func sendPrompt(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating, let h = handle else { return }

        messages.append(ChatMessage(role: "user", content: trimmed))
        let assistantIdx = messages.count
        messages.append(ChatMessage(role: "assistant"))
        isGenerating = true
        lastError = nil

        let thinking: UInt32 = enableThinking ? 1 : 0
        let temp = temperature
        let maxTok = maxNewTokens

        let tbox = TokenCallbackBox { chunk, isThink in
            DispatchQueue.main.async {
                guard assistantIdx < self.messages.count else { return }
                if isThink {
                    self.messages[assistantIdx].thinking += chunk
                } else {
                    self.messages[assistantIdx].content += chunk
                }
            }
        }
        activeTokenBox = tbox
        let tOpaque = Unmanaged.passRetained(tbox).toOpaque()

        workQueue.async {
            var stats = TfQwen4GenStats()
            var errBuf = [CChar](repeating: 0, count: 512)
            let rc: Int32 = trimmed.withCString { cprompt in
                var gp = TfQwen4GenParams(
                    prompt: cprompt,
                    system_prompt: nil,
                    max_new_tokens: maxTok,
                    temperature: temp,
                    top_p: 0.9,
                    top_k: 20,
                    presence_penalty: 0.0,
                    enable_thinking: thinking,
                    raw_prompt: 0,
                    seed: UInt64.random(in: 1...UInt64.max)
                )
                return tf_qwen4_generate(h, &gp, cTokenCallback, tOpaque, &stats, &errBuf, errBuf.count)
            }
            Unmanaged<TokenCallbackBox>.fromOpaque(tOpaque).release()
            let errStr = String(cString: errBuf)

            DispatchQueue.main.async {
                self.isGenerating = false
                self.activeTokenBox = nil
                if rc != 0 {
                    self.lastError = "Generate failed (\(rc)): \(errStr)"
                } else if assistantIdx < self.messages.count {
                    let totalExp = stats.expert_cache_hits + stats.expert_cache_misses
                    let hitPct = totalExp > 0 ? (100.0 * Double(stats.expert_cache_hits) / Double(totalExp)) : 100.0
                    self.messages[assistantIdx].statsLine = String(
                        format: "Prefill %u tok (%.1f tok/s) | Decode %u tok (%.1f tok/s) | Cache %.1f%% hit (%.0f ms IO) | Metal %.2f GiB",
                        stats.prompt_tokens, stats.prefill_tok_s,
                        stats.generated_tokens, stats.decode_tok_s,
                        hitPct, stats.expert_io_ms,
                        Double(stats.metal_allocated_bytes) / giB
                    )
                }
                self.refreshStats()
            }
        }
    }

    func cancelGeneration() {
        activeTokenBox?.cancelled = true
    }

    func resetConversation() {
        guard !isGenerating else { return }
        messages.removeAll()
        lastError = nil
        if let h = handle {
            workQueue.async {
                _ = tf_qwen4_reset(h)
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
