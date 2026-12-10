import SwiftUI

@main
struct TensorFoldQwen4App: App {
    @StateObject private var engine = EngineManager()
    @StateObject private var voice = VoiceManager()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(engine)
                .environmentObject(voice)
                .onChange(of: scenePhase) { _, newPhase in
                    engine.handleScenePhaseChange(newPhase)
                }
        }
    }
}
