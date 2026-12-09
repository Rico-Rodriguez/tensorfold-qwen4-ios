import SwiftUI
import UIKit

/// Native SwiftUI Markdown renderer for streaming LLM responses (headings, bold/italic/code, lists, quotes, tables, fenced code blocks with Copy).
struct MarkdownMessageView: View {
    let text: String

    private enum Block: Identifiable {
        case heading(id: Int, level: Int, text: String)
        case paragraph(id: Int, text: String)
        case bullet(id: Int, indent: Int, text: String)
        case numbered(id: Int, number: String, text: String)
        case quote(id: Int, text: String)
        case code(id: Int, language: String, code: String)
        case table(id: Int, headers: [String], rows: [[String]])
        case divider(id: Int)

        var id: Int {
            switch self {
            case .heading(let id, _, _),
                 .paragraph(let id, _),
                 .bullet(let id, _, _),
                 .numbered(let id, _, _),
                 .quote(let id, _),
                 .code(let id, _, _),
                 .table(let id, _, _),
                 .divider(let id):
                return id
            }
        }
    }

    var body: some View {
        let blocks = parseBlocks(text)
        VStack(alignment: .leading, spacing: 6) {
            ForEach(blocks) { block in
                switch block {
                case .heading(_, let level, let content):
                    inlineText(content)
                        .font(headingFont(level))
                        .fontWeight(.bold)
                        .padding(.top, level <= 2 ? 4 : 2)
                case .paragraph(_, let content):
                    inlineText(content)
                        .font(.body)
                        .fixedSize(horizontal: false, vertical: true)
                case .bullet(_, let indent, let content):
                    HStack(alignment: .top, spacing: 6) {
                        Text("•")
                            .font(.body.bold())
                            .foregroundStyle(.secondary)
                        inlineText(content)
                            .font(.body)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.leading, CGFloat(indent) * 12)
                case .numbered(_, let num, let content):
                    HStack(alignment: .top, spacing: 6) {
                        Text(num)
                            .font(.body.monospacedDigit())
                            .foregroundStyle(.secondary)
                        inlineText(content)
                            .font(.body)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                case .quote(_, let content):
                    HStack(alignment: .top, spacing: 8) {
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(Color.accentColor.opacity(0.6))
                            .frame(width: 3)
                        inlineText(content)
                            .font(.body)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.vertical, 2)
                case .code(_, let lang, let code):
                    CodeBlockView(language: lang, code: code)
                case .table(_, let headers, let rows):
                    ScrollView(.horizontal, showsIndicators: false) {
                        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                            GridRow {
                                ForEach(Array(headers.enumerated()), id: \.offset) { _, h in
                                    inlineText(h)
                                        .font(.caption.bold())
                                }
                            }
                            Divider()
                            ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                                GridRow {
                                    ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                                        inlineText(cell)
                                            .font(.caption)
                                    }
                                }
                            }
                        }
                        .padding(8)
                    }
                    .background(Color.secondary.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                case .divider:
                    Divider().padding(.vertical, 2)
                }
            }
        }
        .textSelection(.enabled)
    }

    private func headingFont(_ level: Int) -> Font {
        switch level {
        case 1: return .title3
        case 2: return .headline
        default: return .subheadline
        }
    }

    private func inlineText(_ raw: String) -> Text {
        let opts = AttributedString.MarkdownParsingOptions(
            allowsExtendedAttributes: false,
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible
        )
        if let attributed = try? AttributedString(markdown: raw, options: opts) {
            return Text(attributed)
        }
        return Text(raw)
    }

    private func parseBlocks(_ raw: String) -> [Block] {
        // Normalize stray leading/trailing whitespace and strip stray </think> if present.
        let cleaned = raw
            .replacingOccurrences(of: "</think>", with: "")
            .replacingOccurrences(of: "<think>", with: "")
            .replacingOccurrences(of: "\r\n", with: "\n")

        let lines = cleaned.components(separatedBy: "\n")
        var blocks: [Block] = []
        var nextId = 0
        var i = 0
        var paraLines: [String] = []

        func flushParagraph() {
            if !paraLines.isEmpty {
                let joined = paraLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
                if !joined.isEmpty {
                    blocks.append(.paragraph(id: nextId, text: joined))
                    nextId += 1
                }
                paraLines.removeAll()
            }
        }

        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Fenced code block (``` or ~~~)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                flushParagraph()
                let fence = trimmed.hasPrefix("```") ? "```" : "~~~"
                let lang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var codeLines: [String] = []
                i += 1
                while i < lines.count {
                    let cl = lines[i]
                    if cl.trimmingCharacters(in: .whitespaces).hasPrefix(fence) {
                        i += 1
                        break
                    }
                    codeLines.append(cl)
                    i += 1
                }
                blocks.append(.code(id: nextId, language: lang, code: codeLines.joined(separator: "\n")))
                nextId += 1
                continue
            }

            // Blank line separates paragraphs
            if trimmed.isEmpty {
                flushParagraph()
                i += 1
                continue
            }

            // Horizontal divider
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                flushParagraph()
                blocks.append(.divider(id: nextId))
                nextId += 1
                i += 1
                continue
            }

            // Heading (# .. ####)
            if let heading = parseHeading(trimmed) {
                flushParagraph()
                blocks.append(.heading(id: nextId, level: heading.level, text: heading.text))
                nextId += 1
                i += 1
                continue
            }

            // Markdown table
            if trimmed.hasPrefix("|"), i + 1 < lines.count, isTableSeparator(lines[i + 1]) {
                flushParagraph()
                let headers = splitTableRow(trimmed)
                i += 2
                var rows: [[String]] = []
                while i < lines.count {
                    let rowLine = lines[i].trimmingCharacters(in: .whitespaces)
                    if !rowLine.hasPrefix("|") { break }
                    rows.append(splitTableRow(rowLine))
                    i += 1
                }
                blocks.append(.table(id: nextId, headers: headers, rows: rows))
                nextId += 1
                continue
            }

            // Blockquote
            if trimmed.hasPrefix("> ") || trimmed == ">" {
                flushParagraph()
                var qLines: [String] = []
                while i < lines.count {
                    let qt = lines[i].trimmingCharacters(in: .whitespaces)
                    if qt.hasPrefix("> ") {
                        qLines.append(String(qt.dropFirst(2)))
                        i += 1
                    } else if qt == ">" {
                        qLines.append("")
                        i += 1
                    } else {
                        break
                    }
                }
                blocks.append(.quote(id: nextId, text: qLines.joined(separator: "\n")))
                nextId += 1
                continue
            }

            // Unordered list item (- or *)
            if let bullet = parseBullet(line) {
                flushParagraph()
                blocks.append(.bullet(id: nextId, indent: bullet.indent, text: bullet.text))
                nextId += 1
                i += 1
                continue
            }

            // Ordered list item (1. ...)
            if let numbered = parseNumbered(trimmed) {
                flushParagraph()
                blocks.append(.numbered(id: nextId, number: numbered.num, text: numbered.text))
                nextId += 1
                i += 1
                continue
            }

            paraLines.append(line)
            i += 1
        }
        flushParagraph()
        return blocks
    }

    private func parseHeading(_ line: String) -> (level: Int, text: String)? {
        var count = 0
        for ch in line {
            if ch == "#" { count += 1 } else { break }
        }
        guard count >= 1, count <= 6 else { return nil }
        let rest = line.dropFirst(count)
        guard rest.first == " " else { return nil }
        return (count, String(rest.dropFirst()).trimmingCharacters(in: .whitespaces))
    }

    private func parseBullet(_ line: String) -> (indent: Int, text: String)? {
        var spaces = 0
        for ch in line {
            if ch == " " { spaces += 1 }
            else if ch == "\t" { spaces += 2 }
            else { break }
        }
        let rest = line.dropFirst(spaces)
        if rest.hasPrefix("- ") || rest.hasPrefix("* ") || rest.hasPrefix("+ ") {
            return (min(3, spaces / 2), String(rest.dropFirst(2)))
        }
        return nil
    }

    private func parseNumbered(_ line: String) -> (num: String, text: String)? {
        var idx = line.startIndex
        while idx < line.endIndex, line[idx].isNumber {
            idx = line.index(after: idx)
        }
        guard idx > line.startIndex, idx < line.endIndex, line[idx] == "." else { return nil }
        let afterDot = line.index(after: idx)
        guard afterDot < line.endIndex, line[afterDot] == " " else { return nil }
        let num = String(line[..<afterDot])
        let rest = String(line[line.index(after: afterDot)...])
        return (num, rest)
    }

    private func isTableSeparator(_ line: String) -> Bool {
        let t = line.trimmingCharacters(in: .whitespaces)
        guard t.hasPrefix("|"), t.contains("-") else { return false }
        let allowed = CharacterSet(charactersIn: "|-: ")
        return t.unicodeScalars.allSatisfy { allowed.contains($0) }
    }

    private func splitTableRow(_ line: String) -> [String] {
        var s = line.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("|") { s.removeFirst() }
        if s.hasSuffix("|") { s.removeLast() }
        return s.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }
}

private struct CodeBlockView: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language.isEmpty ? "code" : language)
                    .font(.system(.caption2, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    UIPasteboard.general.string = code
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                        copied = false
                    }
                } label: {
                    Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
                        .font(.caption2)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.secondary.opacity(0.14))

            ScrollView(.horizontal, showsIndicators: false) {
                Text(code)
                    .font(.system(.footnote, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(10)
            }
        }
        .background(Color.black.opacity(0.06))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}
