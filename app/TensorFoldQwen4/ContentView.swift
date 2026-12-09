import SwiftUI

struct ContentView: View {
    @EnvironmentObject var engine: EngineManager

    var body: some View {
        TabView(selection: $engine.selectedTab) {
            ProbeView()
                .tabItem { Label("Probe", systemImage: "cpu") }
                .tag(0)
            ModelsView()
                .tabItem { Label("Models", systemImage: "externaldrive") }
                .tag(1)
            ChatView()
                .tabItem { Label("Chat", systemImage: "bubble.left.and.bubble.right") }
                .tag(2)
        }
    }
}

struct ProbeView: View {
    @EnvironmentObject var engine: EngineManager

    var body: some View {
        NavigationStack {
            List {
                Section("Status") {
                    HStack {
                        if engine.probeRunning { ProgressView().padding(.trailing, 6) }
                        Text(engine.probeStatus).font(.subheadline)
                    }
                    Button("Re-run Hardware, Memory & NVMe Probe") {
                        engine.runFullAutoProbe()
                    }
                    .disabled(engine.probeRunning)
                }

                if let p = engine.probe {
                    Section("Apple Silicon GPU & Metal 4") {
                        LabeledContent("Device", value: p.deviceName)
                        LabeledContent("Architecture", value: "\(p.archName) (gen \(p.gpuGeneration))")
                        LabeledContent("OS Version", value: p.osVersion)
                        LabeledContent("Metal 4 Queue", value: p.hasMetal4 ? "YES" : "NO")
                        LabeledContent("Metal 4 NAX Tensor Units", value: p.hasTensorUnits ? "YES" : "NO")
                        LabeledContent("Qwen4 Shaders Compiled", value: "\(p.shadersPassed)/\(p.shadersTotal) (\(String(format: "%.0f ms", p.shaderCompileMs)))")
                    }

                    Section("Memory Ceiling (Live)") {
                        LabeledContent("Physical RAM", value: String(format: "%.2f GiB", p.physicalMemoryGiB))
                        LabeledContent("os_proc_available_memory", value: String(format: "%.2f GiB", p.procAvailableMemoryGiB))
                        LabeledContent("Metal Recommended Working Set", value: String(format: "%.2f GiB", p.recommendedMaxWorkingSetGiB))
                        LabeledContent("Metal Max Buffer Length", value: String(format: "%.2f GiB", p.maxBufferLengthGiB))
                        LabeledContent("Process Physical Footprint", value: String(format: "%.3f GiB", p.physFootprintGiB))
                    }

                    Section("Qwen4 Metal 4 Shader Compile Report") {
                        Text(p.shaderReport)
                            .font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                    }
                }

                if let r = engine.memoryRamp {
                    Section("Safe Metal Allocation Ramp") {
                        LabeledContent("Peak Allocated (128 MiB steps)", value: "\(r.allocatedMB) MiB (\(String(format: "%.2f GiB", Double(r.allocatedMB) / 1024.0)))")
                        LabeledContent("Metal Allocated at Peak", value: String(format: "%.2f GiB", r.metalAllocatedAtPeakGiB))
                        LabeledContent("Footprint at Peak", value: String(format: "%.2f GiB", r.physFootprintAtPeakGiB))
                        LabeledContent("Available Before -> Peak -> After", value: String(format: "%.2f -> %.2f -> %.2f GiB", r.procAvailableBeforeGiB, r.procAvailableAtPeakGiB, r.procAvailableAfterGiB))
                        LabeledContent("Stop Reason", value: r.stoppedByHeadroom ? "Headroom Guard" : (r.stoppedByAllocFail ? "Alloc Fail" : "Target Reached"))
                    }
                }

                if let n = engine.nvmeBench {
                    Section("NVMe Uncached pread() Benchmark") {
                        LabeledContent("4 KB Random (PLE lookup)", value: String(format: "%.1f us (%.0f IOPS)", n.ple4kbAvgUs, n.ple4kbIops))
                        LabeledContent("768 KB Random (2bpw Expert)", value: String(format: "%.2f ms (%.0f MB/s)", n.expert768kbAvgMs, n.expert768kbMBs))
                    }
                }
            }
            .navigationTitle("TensorFold Metal 4 Probe")
        }
    }
}

struct ModelsView: View {
    @EnvironmentObject var engine: EngineManager

    var body: some View {
        NavigationStack {
            List {
                if let err = engine.lastError {
                    Section("Error") {
                        Text(err).foregroundStyle(.red).font(.caption)
                    }
                }

                Section("Runtime Settings") {
                    Picker("Context Length", selection: $engine.contextLength) {
                        Text("2,048").tag(UInt32(2048))
                        Text("4,096").tag(UInt32(4096))
                        Text("8,192").tag(UInt32(8192))
                        Text("16,384").tag(UInt32(16384))
                    }
                    Picker("GPU Expert Cache", selection: $engine.expertCacheMB) {
                        Text("Auto (from Jetsam headroom)").tag(UInt32(0))
                        Text("512 MiB (tight Personal Team)").tag(UInt32(512))
                        Text("768 MiB").tag(UInt32(768))
                        Text("1,024 MiB (iPhone 12 GB)").tag(UInt32(1024))
                        Text("1,536 MiB").tag(UInt32(1536))
                        Text("2,048 MiB").tag(UInt32(2048))
                        Text("3,072 MiB (iPad 16 GB)").tag(UInt32(3072))
                        Text("4,096 MiB").tag(UInt32(4096))
                        Text("6,144 MiB").tag(UInt32(6144))
                    }
                    Toggle("OTF Q8 Decode Backbone", isOn: $engine.useQ8Backbone)
                }

                Section("Download Model Pack from Mac (LAN)") {
                    TextField("http://<mac-ip>:8765", text: $engine.downloadURLText)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    if engine.isDownloading {
                        ProgressView(value: engine.downloadProgress)
                    }
                    if !engine.downloadStatus.isEmpty {
                        Text(engine.downloadStatus).font(.caption).foregroundStyle(.secondary)
                    }
                    Button("Download Pack") {
                        engine.downloadPackFromLAN()
                    }
                    .disabled(engine.isDownloading)
                }

                Section("Local Models (Documents/Models)") {
                    if engine.isLoadingModel {
                        VStack(alignment: .leading, spacing: 6) {
                            ProgressView(value: Double(engine.loadProgress))
                            Text("\(engine.loadStage): \(engine.loadDetail)").font(.caption)
                        }
                    }
                    if engine.localModels.isEmpty {
                        Text("No models found yet. Download from LAN or copy into Documents/Models via Files.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(engine.localModels) { m in
                            HStack {
                                VStack(alignment: .leading) {
                                    Text(m.name).font(.headline)
                                    Text(String(format: "%.2f GiB (%d files)", Double(m.totalBytes) / (1024*1024*1024), m.fileCount))
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                if engine.loadedModelName == m.name {
                                    Button("Unload", role: .destructive) { engine.unloadModel() }
                                } else {
                                    Button("Load") { engine.loadModel(m) }
                                        .disabled(engine.isLoadingModel)
                                }
                            }
                        }
                    }
                    Button("Refresh List") { engine.refreshLocalModels() }
                }
            }
            .navigationTitle("Models")
        }
    }
}

struct ChatView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var draft = ""

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if !engine.liveHud.isEmpty {
                    Text(engine.liveHud)
                        .font(.system(.caption2, design: .monospaced))
                        .padding(6)
                        .frame(maxWidth: .infinity)
                        .background(.ultraThinMaterial)
                }

                if engine.loadedModelName == nil {
                    VStack(spacing: 10) {
                        Text("No model loaded yet")
                            .font(.headline)
                        Text("Download the Qwen4-35B-A3B pack from your Mac in the Models tab and tap Load before sending messages.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                        Button("Open Models Tab") {
                            engine.selectedTab = 1
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    .padding()
                    .frame(maxWidth: .infinity)
                    .background(Color.secondary.opacity(0.1))
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .padding()
                }

                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 12) {
                            ForEach(engine.messages) { msg in
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(msg.role == "user" ? "You" : (engine.loadedModelName ?? "Qwen4"))
                                        .font(.caption.bold())
                                        .foregroundStyle(msg.role == "user" ? .blue : .green)
                                    if !msg.thinking.isEmpty {
                                        DisclosureGroup("Thinking (\(msg.thinking.count) chars)") {
                                            Text(msg.thinking)
                                                .font(.caption)
                                                .foregroundStyle(.secondary)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                        }
                                    }
                                    Text(msg.content.isEmpty && engine.isGenerating ? "..." : msg.content)
                                        .textSelection(.enabled)
                                    if !msg.statsLine.isEmpty {
                                        Text(msg.statsLine)
                                            .font(.system(.caption2, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                .padding(10)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color.secondary.opacity(0.1))
                                .clipShape(RoundedRectangle(cornerRadius: 10))
                                .id(msg.id)
                            }
                        }
                        .padding()
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .onChange(of: engine.messages.count) { _, _ in
                        if let last = engine.messages.last { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }

                if let err = engine.lastError {
                    Text(err).font(.caption).foregroundStyle(.red).padding(.horizontal)
                }

                HStack(spacing: 8) {
                    Toggle("Think", isOn: $engine.enableThinking)
                        .toggleStyle(.button)
                        .font(.caption)
                    TextField(engine.loadedModelName == nil ? "Load a model in Models tab..." : "Ask Qwen4-35B-A3B...", text: $draft, axis: .vertical)
                        .textFieldStyle(.roundedBorder)
                        .lineLimit(1...4)
                    if engine.isGenerating {
                        Button("Stop", role: .destructive) { engine.cancelGeneration() }
                    } else {
                        Button("Send") {
                            let p = draft
                            draft = ""
                            engine.sendPrompt(p)
                        }
                        .disabled(engine.loadedModelName == nil || draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }
                .padding()
                .background(.bar)
            }
            .navigationTitle(engine.loadedModelName ?? "TensorFold Chat")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Clear") { engine.resetConversation() }
                        .disabled(engine.isGenerating || engine.messages.isEmpty)
                }
            }
        }
    }
}
