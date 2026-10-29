// Design 0004 section 11.1, tests N1 to N7: patch 0003 (the EngineV2 loop observer) on a bare
// EngineV2 over the tiny Qwen3.5 model. No uli driver is involved; every expectation reads the
// recorder or the engine, so a missing call site shows up as a failed expectation.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import ULINode

/// Logs every observer call, in order, under a lock.
final class LoopRecorder: CBv2LoopObserver, @unchecked Sendable {
    enum Entry: Sendable {
        /// `capacity()` as read inside the idle call.
        case idleBegin(active: Int, waiting: Int)
        case idleEnd
        case willBegin([CBv2RequestID])
        case didEnd
        /// A marker the test appends itself.
        case mark(String)
    }

    private let lock = NSLock()
    private var log: [Entry] = []
    private var engineRef: EngineV2?
    private var scriptedSleep: TimeInterval?
    private var scriptedDone = false
    private var firstIdleStartedFlag = false

    /// `firstIdleSleep`: the first idle call sleeps that long and returns true. Every other
    /// idle call returns false.
    init(firstIdleSleep: TimeInterval? = nil) { scriptedSleep = firstIdleSleep }

    func attach(_ engine: EngineV2) { lock.withLock { engineRef = engine } }

    var firstIdleStarted: Bool { lock.withLock { firstIdleStartedFlag } }

    func mark(_ name: String) { lock.withLock { log.append(.mark(name)) } }

    func entries() -> [Entry] { lock.withLock { log } }

    func engineDidBecomeIdle() -> Bool {
        let engine = lock.withLock { engineRef }
        let capacity = engine?.capacity()
        let sleep: TimeInterval? = lock.withLock {
            log.append(.idleBegin(
                active: capacity?.activeRequests ?? -1, waiting: capacity?.waitingRequests ?? -1))
            firstIdleStartedFlag = true
            if let s = scriptedSleep, !scriptedDone {
                scriptedDone = true
                return s
            }
            return nil
        }
        if let sleep { Thread.sleep(forTimeInterval: sleep) }
        lock.withLock { log.append(.idleEnd) }
        return sleep != nil
    }

    func targetForwardWillBegin(rows: [CBv2RequestID]) {
        lock.withLock { log.append(.willBegin(rows)) }
    }

    func targetForwardDidEnd() { lock.withLock { log.append(.didEnd) } }

    // MARK: Queries

    var idleBegins: [(active: Int, waiting: Int)] {
        entries().compactMap { if case let .idleBegin(a, w) = $0 { return (a, w) } else { return nil } }
    }

    var brackets: [[CBv2RequestID]] {
        entries().compactMap { if case let .willBegin(rows) = $0 { return rows } else { return nil } }
    }
}

extension NodeSuite {
    @Suite("PatchLoopObserver")
    struct PatchLoopObserverTests {
        enum SetupError: Error { case notQwen35 }

        static func ids(_ n: Int) -> [CBv2RequestID] { (0 ..< n).map { CBv2RequestID(UInt64($0 + 1)) } }

        /// The engine of design 0004 section 1.1 at tiny scale: contiguous backend, 64 MiB of KV,
        /// prefill chunk 16, greedy sampler.
        static func makeEngine(
            _ base: BaseModel, observer: (any CBv2LoopObserver)?
        ) throws -> EngineV2 {
            guard let model = base.model as? Qwen35TextModel else { throw SetupError.notQwen35 }
            let caches = model.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
            return EngineV2(
                model: CBv2SteppableLanguageModelAdapter(model),
                layerKinds: model.cbv2LayerKinds,
                backend: CBv2ContiguousKVBackend(config: .init(
                    bytesCapacity: 64 << 20, kvDType: .bfloat16)),
                cacheProvider: CBv2LayerCacheBank(caches: caches),
                sampler: CBv2GreedySampler(),
                detokenizerFactory: CBv2TextDetokenizerFactory(tokenizer: base.tokenizer),
                schedulerConfig: .init(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2048,
                    prefillChunkSize: 16, maxWaiting: 64, enablePrefixCache: false),
                loopObserver: observer)
        }

        static func request(
            _ id: CBv2RequestID, prompt: [Int], maxTokens: Int
        ) -> CBv2Request {
            CBv2Request(
                id: id, promptTokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0), maxTokens: maxTokens)
        }

        /// Submits the request and collects its tokens until the stream finishes.
        /// `onToken` runs on the consuming task after each delta, with the running token count.
        static func collect(
            _ engine: EngineV2, _ request: CBv2Request,
            onToken: (@Sendable (Int) async -> Void)? = nil
        ) throws -> Task<[Int], Never> {
            let stream = try engine.submit(request)
            return Task {
                var tokens: [Int] = []
                for await event in stream {
                    switch event {
                    case let .delta(_, new, _):
                        tokens += new
                        await onToken?(tokens.count)
                    case .finished:
                        return tokens
                    }
                }
                return tokens
            }
        }

        /// Prompts 0 to 2 at once, `maxTokens` 8; returns the tokens per prompt in order.
        static func runThree(_ engine: EngineV2) async throws -> [[Int]] {
            let rids = ids(3)
            let tasks = try (0 ..< 3).map {
                try collect(engine, request(rids[$0], prompt: Tiny.prompt($0), maxTokens: 8))
            }
            var out: [[Int]] = []
            for t in tasks { out.append(await t.value) }
            return out
        }

        /// Runs `runThree`, marks `allFinished`, waits 50 ms, shuts the engine down.
        static func runThreeAndSettle(
            _ engine: EngineV2, _ recorder: LoopRecorder
        ) async throws -> [[Int]] {
            let tokens = try await runThree(engine)
            recorder.mark("allFinished")
            try await Task.sleep(nanoseconds: 50_000_000)
            return tokens
        }

        static func isIdleBegin(_ e: LoopRecorder.Entry) -> Bool {
            if case .idleBegin = e { return true }
            return false
        }

        // MARK: N1

        @Test("N1_idleCallsSeeEmptyCapacityAndOneFollowsTheLastFinish")
        func n1() async throws {
            let base = try Tiny.makeBase()
            let recorder = LoopRecorder()
            let engine = try Self.makeEngine(base, observer: recorder)
            recorder.attach(engine)
            let tokens = try await Self.runThreeAndSettle(engine, recorder)
            await engine.shutdown()

            #expect(tokens.map(\.count) == [8, 8, 8], "all three requests ran to maxTokens")
            let idle = recorder.idleBegins
            #expect(!idle.isEmpty, "engineDidBecomeIdle is called at all")
            for (i, call) in idle.enumerated() {
                #expect(call.active == 0, "idle call \(i): activeRequests \(call.active)")
            }
            // Design 0004 amendment 2: before every request has reached the engine, a submit whose
            // enqueue block has not run counts as waiting, and the node's observer, not the patch,
            // refuses in that window (section 2.3). After all three ids appear in a bracket, an idle
            // call must see nothing waiting.
            let entries = recorder.entries()
            var seen = Set<CBv2RequestID>()
            for entry in entries {
                switch entry {
                case .willBegin(let rows): seen.formUnion(rows)
                case .idleBegin(let active, let waiting) where seen.count == 3:
                    #expect(active == 0 && waiting == 0, "idle call after all enqueued: \(active) active, \(waiting) waiting")
                default: break
                }
            }
            #expect(seen.count == 3, "all three requests reached a forward")
            let markIndex = entries.firstIndex {
                if case .mark("allFinished") = $0 { return true } else { return false }
            }
            #expect(markIndex != nil)
            if let markIndex {
                #expect(
                    entries[markIndex...].contains(where: Self.isIdleBegin),
                    "at least one idle call after the last finish")
            }
        }

        // MARK: N2

        @Test("N2_bracketRowsAreDistinctDrawnFromTheRequestsAndCountedPerRequest")
        func n2() async throws {
            let base = try Tiny.makeBase()
            let recorder = LoopRecorder()
            let engine = try Self.makeEngine(base, observer: recorder)
            recorder.attach(engine)
            _ = try await Self.runThreeAndSettle(engine, recorder)
            await engine.shutdown()

            let rids = Self.ids(3)
            let brackets = recorder.brackets
            #expect(!brackets.isEmpty, "targetForwardWillBegin is called at all")
            for (i, rows) in brackets.enumerated() {
                #expect(!rows.isEmpty, "bracket \(i) has rows")
                #expect(Set(rows).count == rows.count, "bracket \(i) has duplicate rows")
                #expect(Set(rows).isSubset(of: Set(rids)), "bracket \(i) names a foreign id")
            }
            for id in rids {
                let n = brackets.filter { $0.contains(id) }.count
                // One prefill forward, 7 decode forwards, at most one chained forward more.
                #expect((8 ... 9).contains(n), "request \(id) appears in \(n) brackets")
            }
            #expect(brackets.contains { $0.count == 3 }, "at least one bracket has 3 rows")
        }

        // MARK: N3

        @Test("N3_callsAlternateStrictlyWillBeginThenDidEndWithNothingBetween")
        func n3() async throws {
            let base = try Tiny.makeBase()
            let recorder = LoopRecorder()
            let engine = try Self.makeEngine(base, observer: recorder)
            recorder.attach(engine)
            _ = try await Self.runThreeAndSettle(engine, recorder)
            await engine.shutdown()

            var open = false
            var closed = 0
            var violations: [String] = []
            for (i, e) in recorder.entries().enumerated() {
                switch e {
                case .willBegin:
                    if open { violations.append("entry \(i): WillBegin inside an open bracket") }
                    open = true
                case .didEnd:
                    if !open { violations.append("entry \(i): DidEnd with no open bracket") }
                    open = false
                    closed += 1
                case .idleBegin, .idleEnd:
                    if open { violations.append("entry \(i): idle call inside an open bracket") }
                case .mark:
                    break
                }
            }
            #expect(violations.isEmpty, "\(violations)")
            #expect(!open, "the last bracket was closed")
            #expect(closed > 0, "at least one WillBegin/DidEnd pair was recorded")
        }

        // MARK: N4

        @Test("N4_requestSubmittedDuringAnIdleCallRunsBeforeAnyLaterIdleCall")
        func n4() async throws {
            let base = try Tiny.makeBase()
            let recorder = LoopRecorder(firstIdleSleep: 0.2)
            let engine = try Self.makeEngine(base, observer: recorder)
            recorder.attach(engine)

            let started = await Tiny.waitUntil(timeout: 10) { recorder.firstIdleStarted }
            #expect(started, "the first idle call never started")
            guard started else {
                await engine.shutdown()
                return
            }
            // 50 ms into the 200 ms call.
            try await Task.sleep(nanoseconds: 50_000_000)
            let r = CBv2RequestID(77)
            let task = try Self.collect(engine, Self.request(r, prompt: Tiny.prompt(0), maxTokens: 4))
            let tokens = await task.value
            await engine.shutdown()

            #expect(tokens.count == 4)
            let entries = recorder.entries()
            let firstEnd = entries.firstIndex {
                if case .idleEnd = $0 { return true } else { return false }
            }
            #expect(firstEnd != nil, "the first idle call returned")
            guard let firstEnd, firstEnd + 1 < entries.count else {
                Issue.record("nothing was recorded after the first idle call returned")
                return
            }
            switch entries[firstEnd + 1] {
            case let .willBegin(rows):
                #expect(rows.contains(r), "the first forward after the idle call has rows \(rows)")
            default:
                Issue.record("the first call after the idle call was \(entries[firstEnd + 1]), not WillBegin")
            }
        }

        // MARK: N5

        @Test("N5_noIdleCallStartsAfterShutdownAndShutdownReturnsWithinTenSeconds")
        func n5() async throws {
            let base = try Tiny.makeBase()
            let recorder = LoopRecorder()
            let engine = try Self.makeEngine(base, observer: recorder)
            recorder.attach(engine)
            let elapsed = ElapsedBox()

            // Design 0004 amendment 2: wait for an idle call before submitting, so one exists
            // before the shutdown mark whatever the startup order.
            let idled = await Tiny.waitUntil { !recorder.idleBegins.isEmpty }
            try #require(idled, "the engine never went idle before the request")

            // shutdown() is called from the consumer at the 4th token, long before the 64th.
            let task = try Self.collect(
                engine, Self.request(CBv2RequestID(1), prompt: Tiny.prompt(0), maxTokens: 64)
            ) { count in
                guard count >= 4, elapsed.claim() else { return }
                recorder.mark("shutdownCalled")
                let t0 = Date()
                await engine.shutdown()
                elapsed.finish(Date().timeIntervalSince(t0))
            }
            _ = await task.value
            let seconds = await elapsed.wait()

            #expect(seconds != nil, "shutdown() never returned")
            if let seconds { #expect(seconds < 10, "shutdown() took \(seconds) s") }
            let entries = recorder.entries()
            #expect(entries.contains(where: Self.isIdleBegin), "idle calls happen before shutdown")
            let markIndex = entries.firstIndex {
                if case .mark("shutdownCalled") = $0 { return true } else { return false }
            }
            #expect(markIndex != nil, "the 4th token arrived")
            if let markIndex {
                #expect(
                    !entries[markIndex...].contains(where: Self.isIdleBegin),
                    "an idle call started after shutdown() was called")
            }
        }

        // MARK: N6

        @Test("N6_noForwardEscapesTheBracketIncludingThreeChunkPrefill")
        func n6() async throws {
            let base = try Tiny.makeBase()
            let recorder = LoopRecorder()
            let engine = try Self.makeEngine(base, observer: recorder)
            recorder.attach(engine)

            // N1 and N2's three prompts plus one 40-token prompt (3 prefill chunks of 16).
            let rids = Self.ids(3)
            let longID = CBv2RequestID(4)
            var tasks = try (0 ..< 3).map {
                try Self.collect(engine, Self.request(rids[$0], prompt: Tiny.prompt($0), maxTokens: 8))
            }
            tasks.append(try Self.collect(
                engine, Self.request(longID, prompt: Tiny.prompt(3, count: 40), maxTokens: 8)))
            for t in tasks { _ = await t.value }
            try await Task.sleep(nanoseconds: 50_000_000)
            let untargeted = engine.untargetedForwardCount
            await engine.shutdown()

            #expect(untargeted == 0, "untargetedForwardCount \(untargeted)")
            // Guard against a vacuous zero: the brackets must have been observed, three for
            // the long prompt's prefill chunks alone.
            let longBrackets = recorder.brackets.filter { $0.contains(longID) }.count
            #expect(longBrackets >= 3, "the 40-token request appears in \(longBrackets) brackets")
        }

        // MARK: N7

        @Test("N7_observerDoesNotChangeGreedyTokens")
        func n7() async throws {
            let base = try Tiny.makeBase()

            let plain = try Self.makeEngine(base, observer: nil)
            let without = try await Self.runThree(plain)
            await plain.shutdown()

            let recorder = LoopRecorder()
            let observed = try Self.makeEngine(base, observer: recorder)
            recorder.attach(observed)
            let with = try await Self.runThree(observed)
            await observed.shutdown()

            #expect(without.map(\.count) == [8, 8, 8])
            #expect(with == without, "tokens differ with the observer attached")
            // The comparison only means something if the observer was actually driven.
            #expect(!recorder.brackets.isEmpty, "the recorder saw no forward")
        }
    }
}

/// One-shot guard and result slot for N5's shutdown, shared between the consumer task and the test.
final class ElapsedBox: @unchecked Sendable {
    private let lock = NSLock()
    private var claimed = false
    private var value: Double?

    /// True for the first caller only.
    func claim() -> Bool {
        lock.withLock {
            if claimed { return false }
            claimed = true
            return true
        }
    }

    func finish(_ seconds: Double) { lock.withLock { value = seconds } }

    /// The recorded seconds, waiting up to 15 s for `finish`.
    func wait() async -> Double? {
        let deadline = Date().addingTimeInterval(15)
        while Date() < deadline {
            if let v = lock.withLock({ value }) { return v }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return lock.withLock { value }
    }
}
