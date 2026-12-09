import SwiftUI

@main
struct TensorFoldQwen4App: App {
    @StateObject private var engine = EngineManager()
    @StateObject private var voice = VoiceManager()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(engine)
                .environmentObject(voice)
        }
    }
}
