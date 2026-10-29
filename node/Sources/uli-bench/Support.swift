// Arguments, data loading, prompts and the shared run context for uli-bench.

import Foundation
import MLX
import MLXLMCommon
import ULIMeasure
import ULINode

struct BenchError: Error, CustomStringConvertible {
    var description: String
    init(_ d: String) { description = d }
}

// MARK: - Arguments

struct BenchArgs {
    var run: String
    var model: URL
    var data: URL
    var out: URL
    var seed: UInt64 = 0
    /// A2: minutes per arm. The design's value is 10; smaller values are smoke runs.
    var minutes: Double = 10
    /// A2: Poisson arrival rate in requests per second (spec 0001 section 7: 0.2 in M0 and M1).
    var rate: Double = 0.2
    /// A1: passes over the 2,000 training rows.
    var epochs: Int = 1
    /// A1: epochs at the end of training over which the learning rate decays linearly; 0 is constant.
    var decayEpochs: Int = 0
    /// MLX buffer cache limit in megabytes; overrides the scheduler's default. nil keeps the default.
    var cacheLimitMB: Int?
    /// `m0` (the M0 Scheduler, default) or `v2` (EngineScheduler on EngineV2; design 0004 section 8).
    var engine: String = "m0"
    /// a1-grade: the saved adapter to grade.
    var adapter: URL?
    /// a1-equivalence: micro-steps to compare.
    var steps: Int = 200
    var raw: [String]

    static let runs = ["a1-learning", "a2-serving", "a3-memory", "a1-grade", "a1-equivalence"]
    static let usage = """
        usage: uli-bench <a1-learning|a2-serving|a3-memory|a1-grade|a1-equivalence> --model DIR --data DIR --out DIR \
        [--engine m0|v2] [--seed N] [--minutes M] [--epochs E] [--decay-epochs D] [--rate R] [--cache-limit-mb N] \
        [--adapter FILE (a1-grade)] [--steps N (a1-equivalence, default 200)]
        a1-grade and a1-equivalence need --engine v2; a1-learning needs --engine m0.
        """

    static func parse(_ argv: [String]) throws -> BenchArgs {
        guard let run = argv.first, runs.contains(run) else { throw BenchError(usage) }
        var flags: [String: String] = [:]
        var i = 1
        while i < argv.count {
            guard argv[i].hasPrefix("--"), i + 1 < argv.count else { throw BenchError(usage) }
            flags[argv[i]] = argv[i + 1]
            i += 2
        }
        let known: Set<String> = [
            "--model", "--data", "--out", "--seed", "--minutes", "--epochs", "--decay-epochs", "--rate",
            "--cache-limit-mb", "--engine", "--adapter", "--steps",
        ]
        guard Set(flags.keys).isSubset(of: known), let m = flags["--model"], let d = flags["--data"],
            let o = flags["--out"]
        else { throw BenchError(usage) }
        func expand(_ p: String) -> URL { URL(fileURLWithPath: (p as NSString).expandingTildeInPath) }
        var a = BenchArgs(run: run, model: expand(m), data: expand(d), out: expand(o), raw: argv)
        if let s = flags["--seed"] { guard let v = UInt64(s) else { throw BenchError(usage) }; a.seed = v }
        if let s = flags["--minutes"] { guard let v = Double(s), v > 0 else { throw BenchError(usage) }; a.minutes = v }
        if let s = flags["--rate"] { guard let v = Double(s), v > 0, v.isFinite else { throw BenchError(usage) }; a.rate = v }
        if let s = flags["--epochs"] { guard let v = Int(s), v > 0 else { throw BenchError(usage) }; a.epochs = v }
        if let s = flags["--decay-epochs"] { guard let v = Int(s), v >= 0 else { throw BenchError(usage) }; a.decayEpochs = v }
        if let s = flags["--engine"] { guard ["m0", "v2"].contains(s) else { throw BenchError(usage) }; a.engine = s }
        if let s = flags["--adapter"] { a.adapter = expand(s) }
        if let s = flags["--steps"] { guard let v = Int(s), v > 0 else { throw BenchError(usage) }; a.steps = v }
        switch run {
        case "a1-grade":
            guard a.engine == "v2", a.adapter != nil else { throw BenchError(usage) }
        case "a1-equivalence":
            guard a.engine == "v2" else { throw BenchError(usage) }
        case "a1-learning":
            guard a.engine == "m0" else { throw BenchError(usage) }
        default: break
        }
        if let s = flags["--cache-limit-mb"] {
            guard let v = Int(s), v >= 0, v <= Int.max / 1_048_576 else { throw BenchError(usage) }
            a.cacheLimitMB = v
        }
        return a
    }

    /// The cache limit in bytes, or nil when the flag is absent.
    var cacheLimitBytes: Int? { cacheLimitMB.map { $0 * 1_048_576 } }
}

// MARK: - Data

struct Row: Decodable {
    var text: String
    var label: String
}

struct Banking77 {
    var train: [Row]
    var heldout: [Row]
    var labels: [String]

    static func load(_ dir: URL) throws -> Banking77 {
        func rows(_ name: String) throws -> [Row] {
            let text = try String(contentsOf: dir.appendingPathComponent(name), encoding: .utf8)
            let dec = JSONDecoder()
            return try text.split(separator: "\n").map { try dec.decode(Row.self, from: Data($0.utf8)) }
        }
        let labels = try JSONDecoder().decode(
            [String].self, from: Data(contentsOf: dir.appendingPathComponent("labels.json")))
        let b = Banking77(train: try rows("train.jsonl"), heldout: try rows("heldout.jsonl"), labels: labels)
        guard b.labels.count == 77, b.train.count == 2000, b.heldout.count == 500 else {
            throw BenchError(
                "banking77 in \(dir.path): expected 77 labels, 2000 train, 500 held-out; got "
                    + "\(b.labels.count), \(b.train.count), \(b.heldout.count)")
        }
        return b
    }
}

// MARK: - A1 prompt format

/// A1 prompt format (recorded in summary.json under `prompt_format`).
///
/// The model's chat template (`chat_template.jinja`) renders the conversation. It has an
/// `enable_thinking` switch: when it is defined and false, the generation prompt ends in
/// `<think>\n\n</think>\n\n` (an empty thinking block) instead of an open `<think>\n`. Every
/// prompt here is rendered with `enable_thinking: false`, so the model answers directly.
///
/// Base prompt: system message = the instruction plus all 77 labels, user message = the query.
/// Adapter prompt: the same instruction without the label list, user message = the query.
/// Training example: `prompt` = the adapter prompt rendered to text (decoded from the template's
/// tokens, special tokens kept), `completion` = label + the end-of-turn token `<|im_end|>`.
/// Grading: greedy decode, text up to the first end-of-turn or newline, trimmed, exact
/// case-sensitive match against the label.
struct A1Prompts {
    static let instruction =
        "You are an intent classifier for a banking assistant. Classify the customer's message "
        + "into one intent. Reply with the intent name only, exactly as written, and nothing else."

    let tokenizer: any MLXLMCommon.Tokenizer
    let labels: [String]

    var baseSystem: String {
        A1Prompts.instruction + "\n\nIntents:\n" + labels.map { "- \($0)" }.joined(separator: "\n")
    }
    var adapterSystem: String { A1Prompts.instruction }

    func tokens(system: String, query: String) throws -> [Int] {
        try tokenizer.applyChatTemplate(
            messages: [["role": "system", "content": system], ["role": "user", "content": query]],
            tools: nil, additionalContext: ["enable_thinking": false])
    }

    func baseTokens(_ q: String) throws -> [Int] { try tokens(system: baseSystem, query: q) }
    func adapterTokens(_ q: String) throws -> [Int] { try tokens(system: adapterSystem, query: q) }

    var endOfTurn: String { "<|im_end|>" }

    func trainingExamples(_ rows: [Row]) throws -> [TrainingExample] {
        try rows.map { r in
            TrainingExample(
                prompt: tokenizer.decode(tokenIds: try adapterTokens(r.text), skipSpecialTokens: false),
                completion: r.label + endOfTurn)
        }
    }

    var stopTokens: Set<Int> {
        var s: Set<Int> = []
        if let id = tokenizer.convertTokenToId(endOfTurn) { s.insert(id) }
        return s
    }

    /// Longest label in tokens plus a margin, so a correct label is never cut short.
    var maxNewTokens: Int { (labels.map { tokenizer.encode(text: $0, addSpecialTokens: false).count }.max() ?? 16) + 4 }

    func answer(_ tokens: [Int]) -> String {
        let text = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: true)
        let head = text.split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false).first ?? ""
        return head.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func formatSummary() -> JSONNode {
        .object([
            "chat_template": .string("model chat_template.jinja, enable_thinking=false"),
            "base_system": .string("instruction + all 77 labels as '- label' lines"),
            "adapter_system": .string("instruction only, no labels"),
            "instruction": .string(A1Prompts.instruction),
            "training_completion": .string("label + <|im_end|>"),
            "grading": .string("greedy; text up to first end-of-turn or newline, trimmed, exact case-sensitive match"),
            "max_new_tokens": .int(maxNewTokens),
        ])
    }
}

// MARK: - Run context

final class RunContext: @unchecked Sendable {
    let args: BenchArgs
    let pre: Preflight
    let log = EventLog()
    let sampler: Sampler
    let started = Date()
    /// The MLX cache limit read back after the scheduler started; recorded in summary.json.
    private(set) var effectiveCacheLimitBytes: Int?
    /// Set by `startServing` when `--engine v2`.
    private(set) var engineScheduler: EngineScheduler?
    private(set) var engineConfig: EngineSchedulerConfig?
    /// Set by `startServing`: the run trains under `mlxHeadroomOnlyGate` instead of the live gate.
    private(set) var headroomOnlyGate = false
    private var poller: EnginePoller?

    init(args: BenchArgs, pre: Preflight) {
        self.args = args
        self.pre = pre
        sampler = Sampler(intervalSeconds: 0.5, source: Sampler.memorySource())
    }

    /// Builds and starts the scheduler with the scheduler's default cache cap, or the
    /// `--cache-limit-mb` value when given, then records the limit MLX reports.
    func startScheduler(base: BaseModel, bank: AdapterBank) -> Scheduler {
        let scheduler = args.cacheLimitBytes.map {
            Scheduler(base: base, bank: bank, mlxCacheLimitBytes: $0)
        } ?? Scheduler(base: base, bank: bank)
        scheduler.start()
        effectiveCacheLimitBytes = Memory.cacheLimit
        return scheduler
    }

    /// A training gate that refuses on MLX headroom alone, as `TrainingGate.live()` does, and
    /// reads memory pressure normal, free memory unlimited and no swap-outs. For a run that checks
    /// arithmetic, not gate policy: other apps raising system pressure must not stall it.
    static func mlxHeadroomOnlyGate() -> TrainingGate {
        TrainingGate(
            minFreeBytes: 0,
            now: { ProcessInfo.processInfo.systemUptime },
            read: {
                TrainingGate.Reading(
                    mlxActive: Memory.activeMemory, mlxLimit: Memory.memoryLimit,
                    pressure: 1, freeBytes: Int.max, swapouts: 0)
            })
    }

    /// Starts the serving loop the run's `--engine` names. On `v2` it also starts the poller that
    /// writes the `gate_skip` and `idle` events. `store` is only used by `v2`. `headroomOnlyGate`
    /// swaps `TrainingGate.live()` for `mlxHeadroomOnlyGate()` and is recorded in `engineConfig`.
    func startServing(
        base: BaseModel, bank: AdapterBank, store: AdapterStore? = nil, headroomOnlyGate: Bool = false
    ) throws -> any ServingScheduler {
        guard args.engine == "v2" else { return startScheduler(base: base, bank: bank) }
        var config = EngineSchedulerConfig()
        if let limit = args.cacheLimitBytes { config.mlxCacheLimitBytes = limit }
        let gate = headroomOnlyGate ? Self.mlxHeadroomOnlyGate() : TrainingGate.live()
        let scheduler = try EngineScheduler(base: base, bank: bank, store: store, config: config, gate: gate)
        scheduler.start()
        effectiveCacheLimitBytes = Memory.cacheLimit
        engineScheduler = scheduler
        engineConfig = config
        self.headroomOnlyGate = headroomOnlyGate
        poller = EnginePoller(scheduler: scheduler, log: log)
        poller?.start()
        return scheduler
    }

    /// The node's EngineV2 counters now; nil on `m0`.
    func engineCounters() -> EngineCounters? { engineScheduler.map(EnginePoller.counters) }

    /// The `engineConfig` record of metadata.json; nil on `m0`.
    var engineConfigRecord: EngineConfigRecord? {
        guard let c = engineConfig else { return nil }
        return EngineConfigRecord(
            backend: "CBv2ContiguousKVBackend", kvBytes: c.kvBytes, kvDType: "bfloat16",
            maxConcurrentRequests: c.maxConcurrentRequests, prefillChunkSize: c.prefillChunkSize,
            maxPrefillRowsPerStep: 1, prefixCache: false,
            mtpInactiveReason: "EngineScheduler builds EngineV2 with mtpDrafter nil",
            maxAdaptersPerBatch: c.maxAdaptersPerBatch,
            gate: headroomOnlyGate
                ? EngineConfigRecord.headroomOnlyGate(headroomBytes: Scheduler.defaultHeadroomBytes)
                : [
                    "headroomBytes": .int(Scheduler.defaultHeadroomBytes), "minFreeBytes": .int(0),
                    "swapQuietSeconds": .number(10),
                ])
    }

    /// Writes the bundle. `fatal` marks the run invalid and exit code 2.
    /// Returns the exit code: 0 all verdicts pass, 1 a verdict fails, 2 invalid run.
    func finish(results: [String: JSONNode], verdicts: [Verdict], fatal: String? = nil) throws -> Int32 {
        let sampled = sampler.stop()
        poller?.cancel()
        let engineNow = engineCounters()
        let events = log.all
        var validity = Validity.evaluate(
            samples: sampled.samples, gaps: sampled.gaps, events: events, engine: engineNow)
        if let fatal {
            validity.valid = false
            validity.reasons.append("run aborted: \(fatal)")
        }
        let code: Int32 = !validity.valid ? 2 : (verdicts.allSatisfy(\.pass) ? 0 : 1)
        let end = Date()
        let machineEnd = try MachineProbe.probe()
        let meta = RunMetadata(
            run: args.run, arguments: args.raw, startedAt: started, endedAt: end, exitCode: Int(code),
            source: pre.source, model: pre.model, machineStart: pre.machine, machineEnd: machineEnd,
            engine: args.engine == "v2" ? "enginev2" : "m0", engineConfig: engineConfigRecord?.fields)
        var res = results
        if let engineNow {
            res["engine_final_counters"] = .object([
                "idle_calls": .int(engineNow.idleCalls), "pieces_run": .int(engineNow.piecesRun),
                "skips_by_reason": .object(engineNow.skips.mapValues { .int($0) }),
                "untargeted_forward_count": .int(engineNow.untargetedForwards),
                "packed_prefill_groups": .int(engineNow.packedPrefillGroups),
            ])
        }
        res["seed"] = .number(Double(args.seed))
        res["mlx_cache_limit_bytes"] = effectiveCacheLimitBytes.map { JSONNode.int($0) } ?? JSONNode.null
        let summary = Summary(
            run: args.run, valid: validity.valid, invalidReasons: validity.reasons, validity: validity,
            verdicts: verdicts, results: res)
        let dir = try bundleDirectory()
        try EvidenceBundle.write(to: dir, metadata: meta, events: events, samples: sampled.samples, summary: summary)
        print("uli-bench: bundle at \(dir.path)")
        print("uli-bench: valid=\(validity.valid) exit=\(code)")
        for v in verdicts {
            print("  \(v.pass ? "PASS" : "FAIL") \(v.name): \(v.value.map { String($0) } ?? "none") \(v.comparison) \(v.threshold)")
        }
        return code
    }

    /// The directory `finish` writes the bundle to. Nothing creates it before `finish`, so a
    /// call before `finish` returns the same directory, and a file named after it in
    /// `args.out` lands next to the bundle.
    func bundleDirectory() throws -> URL {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        f.locale = Locale(identifier: "en_US_POSIX")
        let base = "\(f.string(from: started))-\(args.run)-\(pre.source.gitCommit.prefix(8))"
        var dir = args.out.appendingPathComponent(base)
        var n = 2
        while FileManager.default.fileExists(atPath: dir.path) {
            dir = args.out.appendingPathComponent("\(base)-\(n)")
            n += 1
        }
        return dir
    }
}

// MARK: - Serving helpers

/// Records one request's three events from its completion, after the fact.
func recordCompletion(_ log: EventLog, id: UInt64, adapter: AdapterID?, tokens: Int, _ c: Completion) {
    log.append("request_submitted", id: id, adapter: adapter?.raw, at: c.enqueuedNanos)
    log.append("first_token", id: id, adapter: adapter?.raw, at: c.firstTokenNanos)
    log.append(
        "request_finished", id: id, adapter: adapter?.raw, values: ["tokens": Double(tokens)], at: c.finishedNanos)
}

func recordFailure(_ log: EventLog, id: UInt64, adapter: AdapterID?, error: Error) {
    let now = DispatchTime.now().uptimeNanoseconds
    log.append("request_submitted", id: id, adapter: adapter?.raw, at: now)
    log.append("request_failed", id: id, adapter: adapter?.raw, at: now)
}

/// Emits the micro-step events from the scheduler's reports.
func recordMicroSteps(_ log: EventLog, _ reports: [MicroStepReport]) {
    for (i, r) in reports.enumerated() {
        let id = UInt64(i)
        log.append("micro_step_start", id: id, at: r.startNanos)
        var values: [String: Double] = [
            "loss": Double(r.loss), "tokens": Double(r.tokens),
            "optimizer_updated": r.optimizerUpdated ? 1 : 0, "duration_ns": Double(r.durationNanos),
            "compute_ns": Double(r.computeNanos), "pieces": Double(r.pieces),
            "longest_piece_ns": Double(r.longestPieceNanos),
            "longest_piece_kind": Double(pieceKindCode(r.longestPieceKind)),
        ]
        // The rate the update used; absent from micro-steps that applied no update.
        if let lr = r.learningRate { values["lr"] = Double(lr) }
        log.append("micro_step_end", id: id, values: values, at: r.endNanos)
    }
}

/// Event values are numbers, so the longest piece's kind is recorded as an index into
/// `pieceKinds`; -1 when the report names no kind.
let pieceKinds = ["embed", "forward", "head", "backward", "update"]

func pieceKindCode(_ kind: String) -> Int { pieceKinds.firstIndex(of: kind) ?? -1 }

/// Micro-steps per kind of longest piece, for the A2 and A3 summaries.
func pieceKindCounts(_ reports: [MicroStepReport]) -> JSONNode {
    var counts: [String: Int] = [:]
    for k in pieceKinds { counts[k] = 0 }
    for r in reports { counts[pieceKinds.contains(r.longestPieceKind) ? r.longestPieceKind : "unnamed", default: 0] += 1 }
    return .object(counts.mapValues { .int($0) })
}

let pieceKindCodesNote = JSONNode.string(
    "longest_piece_kind in micro_step_end events is an index: 0 embed, 1 forward, 2 head, 3 backward, 4 update, -1 unnamed")

/// 200-token prompt token ids: the seeded-shuffled training queries joined and cut at `count` tokens.
func fixedLengthPrompts(
    tokenizer: any MLXLMCommon.Tokenizer, rows: [Row], count: Int, tokens length: Int, seed: UInt64
) throws -> [[Int]] {
    var rng = SplitMix64(seed: seed &+ 0x5EED)
    var out: [[Int]] = []
    for _ in 0..<count {
        var ids: [Int] = []
        while ids.count < length {
            let r = rows[Int(rng.next() % UInt64(rows.count))]
            ids += tokenizer.encode(text: r.text + " ", addSpecialTokens: false)
        }
        out.append(Array(ids.prefix(length)))
    }
    return out
}

func sleepSeconds(_ s: Double) async {
    try? await Task.sleep(nanoseconds: UInt64(max(0, s) * 1e9))
}

// MARK: - EngineV2 counters

/// Reads the node's counters every quarter second and writes the `gate_skip` and `idle` events.
final class EnginePoller: @unchecked Sendable {
    private let scheduler: EngineScheduler
    private let log: EventLog
    private var task: Task<Void, Never>?

    init(scheduler: EngineScheduler, log: EventLog) {
        self.scheduler = scheduler
        self.log = log
    }

    static func counters(_ s: EngineScheduler) -> EngineCounters {
        let st = s.stats
        var skips: [String: Int] = [:]
        for r in TrainingGate.Reason.allCases { skips[r.rawValue] = 0 }
        for (r, n) in s.gateSkips { skips[r.rawValue] = n }
        return EngineCounters(
            idleCalls: st.idleCalls, piecesRun: st.piecesRun, untargetedForwards: st.untargetedForwards,
            packedPrefillGroups: st.packedPrefillGroups, skips: skips)
    }

    func start() {
        let scheduler = scheduler, log = log
        task = Task.detached {
            var deriver = EngineEventDeriver()
            while !Task.isCancelled {
                let now = DispatchTime.now().uptimeNanoseconds
                for e in deriver.observe(at: now, EnginePoller.counters(scheduler)) { log.append(e) }
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
        }
    }

    func cancel() { task?.cancel() }
}
