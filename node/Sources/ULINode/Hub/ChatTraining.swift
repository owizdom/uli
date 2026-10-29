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

    /// Throws `ULIError.dataset("line N: <rule>")` for the first bad row.
    public static func parse(_ jsonl: Data) throws -> [Row] {
        throw ULIError.unimplemented
    }

    public static func example(_ row: Row, tokenizer: any MLXLMCommon.Tokenizer) throws -> TrainingExample {
        throw ULIError.unimplemented
    }
}
