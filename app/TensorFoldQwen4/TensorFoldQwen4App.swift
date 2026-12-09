import SwiftUI

@main
struct TensorFoldQwen4App: App {
    @StateObject private var engine = EngineManager()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(engine)
        }
    }
}
