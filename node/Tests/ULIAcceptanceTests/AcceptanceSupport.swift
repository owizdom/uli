// Helpers for the acceptance tests on the real artifact (spec 0001 section 7).

import Foundation
import MLX
import MLXLMCommon
import Testing
import ULINode

struct ModelMissing: Error, CustomStringConvertible {
    let path: String
    var description: String { "model directory missing: \(path)" }
}

/// Root suite, serial: the tests measure memory and share one GPU.
@Suite("ULIAcceptance", .serialized)
struct AcceptanceSuite {}

enum Real {
    static let directory = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".uli/models/Qwen3.5-9B-MLX-4bit-mtp")

    /// Fails, never skips, when the artifact is absent.
    static func load() async throws -> BaseModel {
        let path = directory.path
        guard FileManager.default.fileExists(atPath: path + "/config.json") else {
            Issue.record("model directory missing: \(path)")
            throw ModelMissing(path: path)
        }
        return try await BaseModel.load(directory: directory)
    }

    static let prompts: [String] = [
        "The capital of France is", "Write a haiku about autumn.",
        "Explain what a hash table is in one paragraph.", "List three uses of copper.",
        "Translate to Spanish: good morning, my friend.", "What is 17 times 23?",
        "Summarize the plot of Romeo and Juliet.", "Name the planets of the solar system.",
        "Why is the sky blue?", "Give a recipe for plain pancakes.",
        "Describe how a bicycle stays upright.", "What does TCP stand for?",
        "Write a limerick about a cat.", "Define entropy in physics.",
        "How do vaccines work?", "Who wrote Pride and Prejudice?",
        "Explain recursion to a ten year old.", "What causes the tides?",
        "Name four sorting algorithms.", "Write a short thank-you note.",
    ]

    static func requests(_ base: BaseModel, maxTokens: Int = 64) -> [InferenceRequest] {
        prompts.enumerated().map { i, text in
            InferenceRequest(
                id: UInt64(i), promptTokens: base.tokenizer.encode(text: text),
                maxTokens: maxTokens)
        }
    }

    static let trainingExamples: [TrainingExample] = (0 ..< 16).map {
        TrainingExample(
            prompt: "Classify the intent of this message: question number \($0)?",
            completion: "label_\($0 % 4)")
    }

    static func waitUntil(timeout: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return condition()
    }

    static func withScheduler<T>(
        base: BaseModel, bank: AdapterBank, _ body: (Scheduler) async throws -> T
    ) async throws -> T {
        let scheduler = Scheduler(base: base, bank: bank)
        scheduler.start()
        do {
            let result = try await body(scheduler)
            await scheduler.stop()
            return result
        } catch {
            await scheduler.stop()
            throw error
        }
    }
}
