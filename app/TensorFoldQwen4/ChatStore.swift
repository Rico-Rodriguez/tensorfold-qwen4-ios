import Foundation
import UIKit
import PDFKit

struct AttachedDocument: Identifiable, Equatable {
    let id = UUID()
    let filename: String
    let text: String
    let pageCount: Int?
    let wasTruncated: Bool

    var charCount: Int { text.count }
    var estimatedTokens: Int { max(1, text.count / 4) }
}

enum DocumentExtractor {
    static func extract(from url: URL, maxChars: Int = 120_000) -> AttachedDocument? {
        let accessed = url.startAccessingSecurityScopedResource()
        defer {
            if accessed { url.stopAccessingSecurityScopedResource() }
        }
        let filename = url.lastPathComponent
        let ext = url.pathExtension.lowercased()

        if ext == "pdf" {
            guard let doc = PDFDocument(url: url) else { return nil }
            let pages = doc.pageCount
            var chunks: [String] = []
            var total = 0
            var truncated = false
            for idx in 0..<pages {
                guard let page = doc.page(at: idx), let raw = page.string else { continue }
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                let piece = pages > 1 ? "[Page \(idx + 1)]\n\(trimmed)" : trimmed
                if total + piece.count > maxChars {
                    let remaining = max(0, maxChars - total)
                    if remaining > 0 {
                        chunks.append(String(piece.prefix(remaining)))
                    }
                    truncated = true
                    break
                }
                chunks.append(piece)
                total += piece.count + 2
            }
            let combined = chunks.joined(separator: "\n\n")
            guard !combined.isEmpty else { return nil }
            return AttachedDocument(filename: filename, text: combined, pageCount: pages, wasTruncated: truncated)
        }

        guard let data = try? Data(contentsOf: url) else { return nil }
        let rawText = String(data: data, encoding: .utf8)
            ?? String(data: data, encoding: .isoLatin1)
            ?? ""
        let cleaned = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return nil }
        if cleaned.count > maxChars {
            return AttachedDocument(
                filename: filename,
                text: String(cleaned.prefix(maxChars)),
                pageCount: nil,
                wasTruncated: true
            )
        }
        return AttachedDocument(filename: filename, text: cleaned, pageCount: nil, wasTruncated: false)
    }
}

struct PersistedMessage: Identifiable, Codable {
    var id: UUID
    let role: String
    var content: String
    var thinking: String
    var toolRecords: [ToolExecutionRecord]
    var statsLine: String
    var hitMaxOutput: Bool
    var imageFilename: String?
    var attachmentTitle: String?
}

struct ChatThread: Identifiable, Codable {
    var id: UUID
    var title: String
    var createdAt: Date
    var updatedAt: Date
    var compactedSummary: String
    var messages: [PersistedMessage]

    func toMarkdown() -> String {
        var out: [String] = ["# \(title)", ""]
        if !compactedSummary.isEmpty {
            out.append("> Compacted earlier context summary:")
            out.append("> \(compactedSummary.replacingOccurrences(of: "\n", with: "\n> "))")
            out.append("")
        }
        for msg in messages {
            let speaker = msg.role == "user" ? "User" : "Assistant"
            out.append("## \(speaker)")
            if let att = msg.attachmentTitle, !att.isEmpty {
                out.append("*Attached: \(att)*")
            }
            if !msg.thinking.isEmpty {
                out.append("<details><summary>Thinking</summary>\n\n\(msg.thinking)\n\n</details>")
            }
            if !msg.content.isEmpty {
                out.append(msg.content)
            }
            if !msg.statsLine.isEmpty {
                out.append("_\(msg.statsLine)_")
            }
            out.append("")
        }
        return out.joined(separator: "\n")
    }
}

final class ChatStore {
    private let chatsDir: URL
    private let imagesDir: URL
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder

    init(documentsURL: URL) {
        self.chatsDir = documentsURL.appendingPathComponent("Chats", isDirectory: true)
        self.imagesDir = chatsDir.appendingPathComponent("Images", isDirectory: true)
        try? FileManager.default.createDirectory(at: chatsDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: imagesDir, withIntermediateDirectories: true)
        self.encoder = JSONEncoder()
        self.encoder.dateEncodingStrategy = .iso8601
        self.encoder.outputFormatting = [.prettyPrinted]
        self.decoder = JSONDecoder()
        self.decoder.dateDecodingStrategy = .iso8601
    }

    func loadAllThreads() -> [ChatThread] {
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: chatsDir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        var loaded: [ChatThread] = []
        for url in urls where url.pathExtension == "json" {
            if let data = try? Data(contentsOf: url),
               let thread = try? decoder.decode(ChatThread.self, from: data) {
                loaded.append(thread)
            }
        }
        return loaded.sorted { $0.updatedAt > $1.updatedAt }
    }

    func saveThread(_ thread: ChatThread) {
        let url = chatsDir.appendingPathComponent("\(thread.id.uuidString).json")
        if let data = try? encoder.encode(thread) {
            try? data.write(to: url, options: .atomic)
        }
    }

    func deleteThread(_ thread: ChatThread) {
        let url = chatsDir.appendingPathComponent("\(thread.id.uuidString).json")
        try? FileManager.default.removeItem(at: url)
        for m in thread.messages {
            if let imgName = m.imageFilename {
                try? FileManager.default.removeItem(at: imagesDir.appendingPathComponent(imgName))
            }
        }
    }

    func saveImage(_ image: UIImage, messageId: UUID) -> String? {
        let filename = "\(messageId.uuidString).jpg"
        let url = imagesDir.appendingPathComponent(filename)
        if FileManager.default.fileExists(atPath: url.path) {
            return filename
        }
        guard let data = image.jpegData(compressionQuality: 0.82) else { return nil }
        do {
            try data.write(to: url, options: .atomic)
            return filename
        } catch {
            return nil
        }
    }

    func loadImage(named filename: String?) -> UIImage? {
        guard let filename = filename, !filename.isEmpty else { return nil }
        let url = imagesDir.appendingPathComponent(filename)
        guard let data = try? Data(contentsOf: url) else { return nil }
        return UIImage(data: data)
    }

    static func deriveTitle(from messages: [ChatMessage]) -> String {
        guard let first = messages.first(where: { $0.role == "user" }) else {
            return "New Chat"
        }
        let cleaned = first.content
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.isEmpty {
            return first.image != nil ? "Photo Chat" : (first.attachmentTitle ?? "New Chat")
        }
        if cleaned.count <= 48 { return cleaned }
        return String(cleaned.prefix(48)) + "..."
    }
}
