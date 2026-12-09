import Foundation
import UIKit
import JavaScriptCore
import EventKit

struct ParsedToolCall: Identifiable {
    let id = UUID()
    let name: String
    let arguments: [String: String]
}

struct ToolExecutionRecord: Identifiable {
    let id = UUID()
    let name: String
    let argumentsSummary: String
    let output: String
    let durationMs: Double
    let isError: Bool
}

enum ToolRuntime {
    static func systemPrompt(basePrompt: String, toolsEnabled: Bool, allowWebFetch: Bool) -> String {
        guard toolsEnabled else { return basePrompt }
        var specs: [String] = [
            #"{"type":"function","function":{"name":"run_javascript","description":"Execute JavaScript offline in JavaScriptCore for exact math, unit conversions, date math, JSON processing, or algorithms. Return a value or use console.log().","parameters":{"type":"object","properties":{"code":{"type":"string","description":"JavaScript code to evaluate"}},"required":["code"]}}}"#,
            #"{"type":"function","function":{"name":"get_device_info","description":"Get the current local date, time, timezone, device model, OS version, battery level/state, and thermal state.","parameters":{"type":"object","properties":{}}}}"#,
            #"{"type":"function","function":{"name":"read_clipboard","description":"Read the current plain text from the iOS clipboard.","parameters":{"type":"object","properties":{}}}}"#,
            #"{"type":"function","function":{"name":"write_clipboard","description":"Copy plain text to the iOS clipboard.","parameters":{"type":"object","properties":{"text":{"type":"string","description":"Text to copy to clipboard"}},"required":["text"]}}}"#,
            #"{"type":"function","function":{"name":"notes_list","description":"List saved local notes in the app workspace.","parameters":{"type":"object","properties":{}}}}"#,
            #"{"type":"function","function":{"name":"notes_read","description":"Read a saved local note by filename.","parameters":{"type":"object","properties":{"name":{"type":"string","description":"Note filename"}},"required":["name"]}}}"#,
            #"{"type":"function","function":{"name":"notes_write","description":"Create or overwrite a local note in the app workspace.","parameters":{"type":"object","properties":{"name":{"type":"string","description":"Note filename"},"content":{"type":"string","description":"Note text content"}},"required":["name","content"]}}}"#,
            #"{"type":"function","function":{"name":"calendar_events","description":"List upcoming iOS Calendar events for the next N days.","parameters":{"type":"object","properties":{"days_ahead":{"type":"integer","description":"Number of days ahead (default 7, max 30)"}}}}}"#,
            #"{"type":"function","function":{"name":"create_reminder","description":"Create a new item in the user's iOS Reminders app.","parameters":{"type":"object","properties":{"title":{"type":"string","description":"Reminder title"},"notes":{"type":"string","description":"Optional notes"}},"required":["title"]}}}"#,
            #"{"type":"function","function":{"name":"run_shortcut","description":"Trigger an Apple Shortcut on this iPhone or iPad by name.","parameters":{"type":"object","properties":{"name":{"type":"string","description":"Exact Apple Shortcut name"},"input":{"type":"string","description":"Optional text input"}},"required":["name"]}}}"#
        ]
        if allowWebFetch {
            specs.append(#"{"type":"function","function":{"name":"web_fetch","description":"Fetch a public HTTP/HTTPS URL and return readable plain text (truncated to 3500 chars).","parameters":{"type":"object","properties":{"url":{"type":"string","description":"Full https:// URL to fetch"}},"required":["url"]}}}"#)
        }
        return """
        \(basePrompt)

        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:
        <tools>
        \(specs.joined(separator: "\n"))
        </tools>

        If you choose to call a function, use exactly this format:
        <tool_call>
        <function={function-name}>
        <parameter={parameter-name}>
        {parameter-value}
        </parameter>
        </function>
        </tool_call>
        """
    }

    static func parseToolCalls(from text: String) -> (calls: [ParsedToolCall], cleanedText: String) {
        var calls: [ParsedToolCall] = []
        var cleaned = text

        let pattern = #"<tool_call>\s*(.*?)\s*</tool_call>"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.dotMatchesLineSeparators]) else {
            return ([], text)
        }
        let nsText = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
        for m in matches {
            let body = nsText.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            if let xmlCall = parseQwen4XmlCall(body) {
                calls.append(xmlCall)
            } else if let jsonCall = parseJsonCall(body) {
                calls.append(jsonCall)
            }
        }
        if !matches.isEmpty {
            cleaned = regex.stringByReplacingMatches(in: text, range: NSRange(location: 0, length: nsText.length), withTemplate: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return (calls, cleaned)
    }

    private static func parseQwen4XmlCall(_ body: String) -> ParsedToolCall? {
        let fnPattern = #"<function=([^>\s]+)>\s*(.*?)\s*</function>"#
        guard let fnRegex = try? NSRegularExpression(pattern: fnPattern, options: [.dotMatchesLineSeparators]),
              let fnMatch = fnRegex.firstMatch(in: body, range: NSRange(location: 0, length: (body as NSString).length)) else {
            return nil
        }
        let nsBody = body as NSString
        let fnName = nsBody.substring(with: fnMatch.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
        let inner = nsBody.substring(with: fnMatch.range(at: 2))
        var args: [String: String] = [:]
        let pPattern = #"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>"#
        if let pRegex = try? NSRegularExpression(pattern: pPattern, options: [.dotMatchesLineSeparators]) {
            let nsInner = inner as NSString
            for pm in pRegex.matches(in: inner, range: NSRange(location: 0, length: nsInner.length)) {
                let k = nsInner.substring(with: pm.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                let v = nsInner.substring(with: pm.range(at: 2)).trimmingCharacters(in: .whitespacesAndNewlines)
                args[k] = v
            }
        }
        return ParsedToolCall(name: fnName, arguments: args)
    }

    private static func parseJsonCall(_ body: String) -> ParsedToolCall? {
        guard let data = body.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = obj["name"] as? String else {
            return nil
        }
        var args: [String: String] = [:]
        if let dict = obj["arguments"] as? [String: Any] {
            for (k, v) in dict {
                if let s = v as? String {
                    args[k] = s
                } else if let d = try? JSONSerialization.data(withJSONObject: v), let s = String(data: d, encoding: .utf8) {
                    args[k] = s
                } else {
                    args[k] = "\(v)"
                }
            }
        }
        return ParsedToolCall(name: name, arguments: args)
    }

    static func execute(_ call: ParsedToolCall, allowWebFetch: Bool, documentsURL: URL) async -> ToolExecutionRecord {
        let t0 = CFAbsoluteTimeGetCurrent()
        let argSummary = call.arguments.isEmpty
            ? "{}"
            : call.arguments.map { "\($0.key)=\($0.value.prefix(80))" }.sorted().joined(separator: ", ")

        let (output, isErr): (String, Bool)
        switch call.name {
        case "run_javascript":
            (output, isErr) = runJavaScript(call.arguments["code"] ?? "")
        case "get_device_info":
            (output, isErr) = await getDeviceInfo()
        case "read_clipboard":
            (output, isErr) = await MainActor.run {
                let text = UIPasteboard.general.string ?? "(clipboard is empty)"
                return (text, false)
            }
        case "write_clipboard":
            let text = call.arguments["text"] ?? ""
            (output, isErr) = await MainActor.run {
                UIPasteboard.general.string = text
                return ("Copied \(text.count) characters to clipboard.", false)
            }
        case "notes_list":
            (output, isErr) = listNotes(documentsURL: documentsURL)
        case "notes_read":
            (output, isErr) = readNote(name: call.arguments["name"] ?? "", documentsURL: documentsURL)
        case "notes_write":
            (output, isErr) = writeNote(name: call.arguments["name"] ?? "", content: call.arguments["content"] ?? "", documentsURL: documentsURL)
        case "calendar_events":
            let days = Int(call.arguments["days_ahead"] ?? "7") ?? 7
            (output, isErr) = await fetchCalendarEvents(daysAhead: min(30, max(1, days)))
        case "create_reminder":
            (output, isErr) = await createReminder(title: call.arguments["title"] ?? "", notes: call.arguments["notes"])
        case "run_shortcut":
            (output, isErr) = await runShortcut(name: call.arguments["name"] ?? "", input: call.arguments["input"])
        case "web_fetch":
            if !allowWebFetch {
                (output, isErr) = ("Error: web_fetch is disabled in Models settings.", true)
            } else {
                (output, isErr) = await fetchWebPage(urlStr: call.arguments["url"] ?? "")
            }
        default:
            (output, isErr) = ("Error: unknown tool '\(call.name)'.", true)
        }

        let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return ToolExecutionRecord(
            name: call.name,
            argumentsSummary: argSummary,
            output: output,
            durationMs: dtMs,
            isError: isErr
        )
    }

    private static func runJavaScript(_ code: String) -> (String, Bool) {
        guard !code.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return ("Error: empty JavaScript code.", true)
        }
        guard let ctx = JSContext() else {
            return ("Error: failed to initialize JavaScriptCore.", true)
        }
        var logs: [String] = []
        var jsError: String?
        ctx.exceptionHandler = { _, exc in
            jsError = exc?.toString() ?? "JavaScript exception"
        }
        let logBlock: @convention(block) (String) -> Void = { msg in
            logs.append(msg)
        }
        ctx.setObject(logBlock, forKeyedSubscript: "__tf_log" as NSString)
        ctx.evaluateScript("var console = { log: function() { __tf_log(Array.prototype.slice.call(arguments).map(function(x){ return typeof x === 'object' ? JSON.stringify(x) : String(x); }).join(' ')); } };")
        let result = ctx.evaluateScript(code)
        if let err = jsError {
            return ("JS Error: \(err)", true)
        }
        var parts: [String] = []
        if !logs.isEmpty {
            parts.append(logs.joined(separator: "\n"))
        }
        if let res = result, !res.isUndefined {
            parts.append(res.toString() ?? "")
        }
        let out = parts.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        return (out.isEmpty ? "(undefined)" : String(out.prefix(3500)), false)
    }

    private static func getDeviceInfo() async -> (String, Bool) {
        await MainActor.run {
            let dev = UIDevice.current
            dev.isBatteryMonitoringEnabled = true
            let batteryPct = dev.batteryLevel >= 0 ? "\(Int(round(dev.batteryLevel * 100)))%" : "unknown"
            let batteryState: String
            switch dev.batteryState {
            case .charging: batteryState = "charging"
            case .full: batteryState = "full"
            case .unplugged: batteryState = "unplugged"
            default: batteryState = "unknown"
            }
            let thermal: String
            switch ProcessInfo.processInfo.thermalState {
            case .nominal: thermal = "nominal"
            case .fair: thermal = "fair"
            case .serious: thermal = "serious"
            case .critical: thermal = "critical"
            @unknown default: thermal = "unknown"
            }
            let fmt = DateFormatter()
            fmt.dateStyle = .full
            fmt.timeStyle = .long
            fmt.timeZone = TimeZone.current
            let info: [String: Any] = [
                "local_datetime": fmt.string(from: Date()),
                "iso8601_utc": ISO8601DateFormatter().string(from: Date()),
                "timezone": TimeZone.current.identifier,
                "device_model": dev.model,
                "system": "\(dev.systemName) \(dev.systemVersion)",
                "battery": "\(batteryPct) (\(batteryState))",
                "thermal_state": thermal,
                "physical_memory_gib": round(Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0) * 100.0) / 100.0
            ]
            if let data = try? JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys]),
               let str = String(data: data, encoding: .utf8) {
                return (str, false)
            }
            return ("Device: \(dev.model) \(dev.systemName) \(dev.systemVersion)", false)
        }
    }

    private static func notesDir(_ documentsURL: URL) -> URL {
        let dir = documentsURL.appendingPathComponent("AgentNotes", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func sanitizeNoteName(_ raw: String) -> String {
        let base = URL(fileURLWithPath: raw).lastPathComponent
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "..", with: "_")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return base.isEmpty ? "note.txt" : base
    }

    private static func listNotes(documentsURL: URL) -> (String, Bool) {
        let dir = notesDir(documentsURL)
        let files = (try? FileManager.default.contentsOfDirectory(atPath: dir.path).sorted()) ?? []
        return (files.isEmpty ? "(no notes saved yet)" : files.joined(separator: "\n"), false)
    }

    private static func readNote(name: String, documentsURL: URL) -> (String, Bool) {
        let target = notesDir(documentsURL).appendingPathComponent(sanitizeNoteName(name))
        guard let text = try? String(contentsOf: target, encoding: .utf8) else {
            return ("Error: note '\(sanitizeNoteName(name))' not found.", true)
        }
        return (String(text.prefix(3500)), false)
    }

    private static func writeNote(name: String, content: String, documentsURL: URL) -> (String, Bool) {
        let clean = sanitizeNoteName(name)
        let target = notesDir(documentsURL).appendingPathComponent(clean)
        do {
            try content.write(to: target, atomically: true, encoding: .utf8)
            return ("Saved note '\(clean)' (\(content.count) chars).", false)
        } catch {
            return ("Error saving note: \(error.localizedDescription)", true)
        }
    }

    private static func fetchCalendarEvents(daysAhead: Int) async -> (String, Bool) {
        let store = EKEventStore()
        do {
            let granted = try await store.requestFullAccessToEvents()
            guard granted else {
                return ("Calendar access denied by user.", true)
            }
            let now = Date()
            let end = Calendar.current.date(byAdding: .day, value: daysAhead, to: now) ?? now.addingTimeInterval(Double(daysAhead) * 86400)
            let pred = store.predicateForEvents(withStart: now, end: end, calendars: nil)
            let events = store.events(matching: pred).sorted { $0.startDate < $1.startDate }.prefix(20)
            if events.isEmpty {
                return ("No upcoming events in the next \(daysAhead) days.", false)
            }
            let fmt = DateFormatter()
            fmt.dateStyle = .medium
            fmt.timeStyle = .short
            let lines = events.map { ev -> String in
                let loc = (ev.location?.isEmpty == false) ? " @ \(ev.location!)" : ""
                return "- \(fmt.string(from: ev.startDate)): \(ev.title ?? "(untitled)")\(loc)"
            }
            return (lines.joined(separator: "\n"), false)
        } catch {
            return ("Calendar error: \(error.localizedDescription)", true)
        }
    }

    private static func createReminder(title: String, notes: String?) async -> (String, Bool) {
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanTitle.isEmpty else { return ("Error: reminder title is empty.", true) }
        let store = EKEventStore()
        do {
            let granted = try await store.requestFullAccessToReminders()
            guard granted else {
                return ("Reminders access denied by user.", true)
            }
            let rem = EKReminder(eventStore: store)
            rem.title = cleanTitle
            rem.notes = notes
            rem.calendar = store.defaultCalendarForNewReminders()
            try store.save(rem, commit: true)
            return ("Created reminder: '\(cleanTitle)'.", false)
        } catch {
            return ("Reminder error: \(error.localizedDescription)", true)
        }
    }

    private static func runShortcut(name: String, input: String?) async -> (String, Bool) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ("Error: shortcut name is empty.", true) }
        var comps = URLComponents()
        comps.scheme = "shortcuts"
        comps.host = "run-shortcut"
        var items = [URLQueryItem(name: "name", value: trimmed)]
        if let inp = input, !inp.isEmpty {
            items.append(URLQueryItem(name: "input", value: "text"))
            items.append(URLQueryItem(name: "text", value: inp))
        }
        comps.queryItems = items
        guard let url = comps.url else { return ("Error: invalid shortcut URL.", true) }
        return await MainActor.run {
            UIApplication.shared.open(url)
            return ("Launched Apple Shortcut '\(trimmed)'.", false)
        }
    }

    private static func fetchWebPage(urlStr: String) async -> (String, Bool) {
        guard let url = URL(string: urlStr.trimmingCharacters(in: .whitespacesAndNewlines)),
              let scheme = url.scheme?.lowercased(), (scheme == "https" || scheme == "http") else {
            return ("Error: invalid HTTP/HTTPS URL.", true)
        }
        do {
            var req = URLRequest(url: url)
            req.timeoutInterval = 15
            req.setValue("TensorFold-iOS/0.2", forHTTPHeaderField: "User-Agent")
            let (data, resp) = try await URLSession.shared.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<400).contains(code) else {
                return ("HTTP error \(code) fetching \(urlStr)", true)
            }
            var text = String(decoding: data.prefix(128 * 1024), as: UTF8.self)
            // Strip script/style blocks and HTML tags cleanly.
            for pat in [#"(?is)<script[^>]*>.*?</script>"#, #"(?is)<style[^>]*>.*?</style>"#, #"(?is)<[^>]+>"#] {
                if let re = try? NSRegularExpression(pattern: pat) {
                    text = re.stringByReplacingMatches(in: text, range: NSRange(location: 0, length: (text as NSString).length), withTemplate: " ")
                }
            }
            let collapsed = text.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.joined(separator: " ")
            return (String(collapsed.prefix(3500)), false)
        } catch {
            return ("Fetch failed: \(error.localizedDescription)", true)
        }
    }
}
