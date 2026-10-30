// Design 0005 section 4: chat rows to training examples.

import Foundation
import MLXLMCommon

public enum ChatTraining {
    public static let endOfTurn = "<|im_end|>"

    public struct Message: Codable, Sendable, Equatable {
        public var role: String
        public var content: String

        public init(role: String, content: String) {
            self.role = role
            self.content = content
        }
    }

    public struct Row: Codable, Sendable, Equatable {
        public var messages: [Message]

        public init(messages: [Message]) { self.messages = messages }
    }

    /// The first rule the messages break, or nil. A row is an optional system message, then one
    /// user message, then one assistant message, with non-empty user and assistant contents.
    static func brokenRule(_ messages: [Message]) -> String? {
        var rest = messages[...]
        if rest.first?.role == "system" { rest = rest.dropFirst() }
        guard rest.count == 2, rest.first?.role == "user", rest.last?.role == "assistant" else {
            return "messages must be an optional system, one user and one assistant message, in that order"
        }
        if rest.first!.content.isEmpty { return "the user content is empty" }
        if rest.last!.content.isEmpty { return "the assistant content is empty" }
        return nil
    }

    /// Throws `ULIError.dataset("line N: <rule>")` for the first bad row.
    public static func parse(_ jsonl: Data) throws -> [Row] {
        var lines = jsonl.split(separator: UInt8(ascii: "\n"), omittingEmptySubsequences: false)
        if lines.last?.isEmpty == true { lines.removeLast() }
        var rows: [Row] = []
        for (index, line) in lines.enumerated() {
            func bad(_ rule: String) -> ULIError { .dataset("line \(index + 1): \(rule)") }
            guard !line.isEmpty else { throw bad("blank line") }
            guard let object = try? JSONSerialization.jsonObject(with: Data(line)) as? [String: Any]
            else { throw bad("not a JSON object") }
            guard let raw = object["messages"] as? [Any] else { throw bad("no messages array") }
            var messages: [Message] = []
            for item in raw {
                guard let entry = item as? [String: Any], let role = entry["role"] as? String,
                    let content = entry["content"] as? String
                else { throw bad("every message needs a string role and a string content") }
                messages.append(Message(role: role, content: content))
            }
            if let rule = brokenRule(messages) { throw bad(rule) }
            rows.append(Row(messages: messages))
        }
        guard !rows.isEmpty else { throw ULIError.dataset("line 1: the file has no rows") }
        return rows
    }

    /// The prompt is the chat template applied to the system and user messages with thinking off,
    /// decoded to text with special tokens kept. The completion is the assistant content plus
    /// `endOfTurn`.
    public static func example(_ row: Row, tokenizer: any MLXLMCommon.Tokenizer) throws -> TrainingExample {
        if let rule = brokenRule(row.messages) { throw ULIError.dataset("row: \(rule)") }
        let prompt: [[String: any Sendable]] = row.messages.dropLast().map {
            ["role": $0.role, "content": $0.content]
        }
        let ids = try tokenizer.applyChatTemplate(
            messages: prompt, tools: nil, additionalContext: ["enable_thinking": false])
        return TrainingExample(
            prompt: tokenizer.decode(tokenIds: ids, skipSpecialTokens: false),
            completion: row.messages.last!.content + endOfTurn)
    }
}
