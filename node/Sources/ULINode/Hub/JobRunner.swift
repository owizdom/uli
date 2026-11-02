// Design 0005 section 3.4: one training job on this node, driven by the hub's heartbeat replies.

import CryptoKit
import Foundation

public struct NodeIdentity: Sendable {
    public var node: String, instance: String, url: String, base: String
    public var baseIdentity: BaseIdentity
    public var kind: String

    public init(
        node: String, instance: String, url: String, base: String, baseIdentity: BaseIdentity,
        kind: String = "uli-node"
    ) {
        self.kind = kind
        self.node = node
        self.instance = instance
        self.url = url
        self.base = base
        self.baseIdentity = baseIdentity
    }
}

public final class JobRunner: @unchecked Sendable {
    /// The one job this node holds, from preparing to the acknowledged outcome.
    private struct Job {
        var assignment: HubAssignment
        var directory: URL
        var phase = "preparing"
        var trainer: Trainer?
        /// Updates the restored checkpoint already held; the reported losses start after them.
        var firstUpdate = 0
        var microSteps = 0
        var updates = 0
        /// Tokens trained on so far: the restored checkpoint's total plus every folded micro-step.
        var tokens = 0
        /// The restored checkpoint's total and the report index it was current at.
        var tokenBase = 0
        var tokenStart = 0
        var lastCheckpoint = 0
        /// Index into the scheduler's reports of the next micro-step to fold into `losses`.
        var cursor = 0
        var lossSum = 0.0
        var lossCount = 0
        var losses: [Double] = []
        var outcome = ""
        var error = ""
        var dataDeleted = false
        /// The trained adapter waiting for the hub to take it.
        var upload: (file: URL, sha256: String)?

        var id: String { assignment.id }

        mutating func absorb(_ reports: [MicroStepReport]) {
            while cursor < reports.count {
                let report = reports[cursor]
                cursor += 1
                tokens += report.tokens
                lossSum += Double(report.loss)
                lossCount += 1
                if report.optimizerUpdated {
                    losses.append(lossSum / Double(lossCount))
                    lossSum = 0
                    lossCount = 0
                }
            }
        }
    }

    private struct TakenCheckpoint: Sendable {
        var updates: Int, microSteps: Int
        var seconds: Double
    }

    private static let loadWindowNanos: UInt64 = 60_000_000_000

    private let hub: any HubTransport
    private let identity: NodeIdentity
    private let scheduler: EngineScheduler
    private let base: BaseModel
    private let bank: AdapterBank
    private let store: AdapterStore
    private let jobsDirectory: URL
    private let meter: RequestMeter
    private let lock = NSLock()
    private var held: Job?

    public init(
        hub: any HubTransport, identity: NodeIdentity, scheduler: EngineScheduler,
        base: BaseModel, bank: AdapterBank, store: AdapterStore,
        jobsDirectory: URL, meter: RequestMeter
    ) {
        self.hub = hub
        self.identity = identity
        self.scheduler = scheduler
        self.base = base
        self.bank = bank
        self.store = store
        self.jobsDirectory = jobsDirectory
        self.meter = meter
    }

    private var current: Job? {
        get { lock.withLock { held } }
        set { lock.withLock { held = newValue } }
    }

    /// One of idle, preparing, training, finishing, ended.
    public var phase: String { current?.phase ?? "idle" }

    /// Removes every entry under the jobs directory and leaves it empty, mode 0700.
    public func clearJobsDirectory() throws {
        let files = FileManager.default
        try files.createDirectory(
            at: jobsDirectory, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        for entry in try files.contentsOfDirectory(at: jobsDirectory, includingPropertiesForKeys: nil) {
            try files.removeItem(at: entry)
        }
        try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: jobsDirectory.path)
    }

    /// Clears the jobs directory, then ticks every 2 s until cancelled.
    public func run() async {
        do {
            try clearJobsDirectory()
        } catch {
            FileHandle.standardError.write(
                Data("uli-node: cannot clear \(jobsDirectory.path): \(error)\n".utf8))
            return
        }
        while !Task.isCancelled {
            await tick()
            try? await Task.sleep(nanoseconds: 2_000_000_000)
        }
    }

    /// One round: heartbeat, then the step the job's phase calls for.
    public func tick() async {
        let beat = makeBeat()
        let reply: HubHeartbeatReply
        do { reply = try await hub.heartbeat(beat) } catch { return }
        if beat.job?.phase == "ended" { current = nil }
        guard let job = current else {
            if let assignment = reply.assign { await prepare(assignment) }
            return
        }
        switch job.phase {
        case "training":
            if reply.cancel.contains(job.id) { await cancel() } else { await advance() }
        case "finishing":
            await uploadAdapter()
        default:
            break
        }
    }

    // MARK: Report

    private func makeBeat() -> HubHeartbeat {
        var report: HubNodeJob?
        if var job = current {
            refresh(&job)
            current = job
            report = HubNodeJob(
                id: job.id, phase: job.phase, microSteps: job.microSteps, updates: job.updates,
                losses: HubLosses(from: job.firstUpdate + 1, values: job.losses),
                outcome: job.outcome, error: job.error, dataDeleted: job.dataDeleted, tokens: job.tokens)
        }
        return HubHeartbeat(
            node: identity.node, instance: identity.instance, url: identity.url,
            base: identity.base, baseIdentity: identity.baseIdentity,
            adapters: HubAdapters(
                stored: store.storedIDs.map(\.raw), resident: store.residentIDs.map(\.raw),
                maxResident: store.residentLimit),
            queueDepth: scheduler.queueDepth, load: load(), job: report, kind: identity.kind)
    }

    /// Counters and per-update losses from the attached trainer.
    private func refresh(_ job: inout Job) {
        guard job.phase == "training", let trainer = job.trainer else { return }
        job.microSteps = trainer.microSteps
        job.updates = trainer.optimizerUpdates
        job.absorb(scheduler.microStepReports)
    }

    private func load() -> HubLoad {
        let now = DispatchTime.now().uptimeNanoseconds
        let cutoff = now > Self.loadWindowNanos ? now - Self.loadWindowNanos : 0
        var compute: UInt64 = 0
        var longest: UInt64 = 0
        for report in scheduler.microStepReports.reversed() {
            if report.endNanos < cutoff { break }
            compute += report.computeNanos
            longest = max(longest, report.longestPieceNanos)
        }
        return HubLoad(
            requestsPerMinute: meter.perMinute(now: Double(now) / 1e9),
            trainingShare: min(1, Double(compute) / Double(Self.loadWindowNanos)),
            longestPieceSeconds: Double(longest) / 1e9)
    }

    // MARK: Prepare

    private func prepare(_ assignment: HubAssignment) async {
        let id = assignment.id
        // An invalid id never reaches a path: the directory is a fixed placeholder child, and
        // end() deletes only after re-checking the id.
        let safeID = Self.isValidJobID(id)
        var job = Job(
            assignment: assignment,
            directory: jobsDirectory.appendingPathComponent(safeID ? id : ".rejected", isDirectory: true))
        current = job
        do {
            guard Self.isValidJobID(id) else {
                throw ULIError.hub("assignment: job id is not j-<8 lowercase hex>")
            }
            let adapter = try AdapterStore.validate(assignment.name)
            let files = FileManager.default
            try files.createDirectory(
                at: job.directory, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: job.directory.path)

            let datasetFile = job.directory.appendingPathComponent("dataset.jsonl")
            try await hub.download(job: id, file: .dataset, to: datasetFile)
            try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: datasetFile.path)
            let dataset = try Data(contentsOf: datasetFile)
            try Self.verify(dataset, expectedBytes: assignment.dataset.bytes, sha256: assignment.dataset.sha256, what: "dataset")
            let tokenizer = base.tokenizer
            let examples = try ChatTraining.parse(dataset).map {
                try ChatTraining.example($0, tokenizer: tokenizer)
            }

            let checkpointFile: URL? = try await {
                guard let reference = assignment.checkpoint else { return nil }
                let file = job.directory.appendingPathComponent("checkpoint.safetensors")
                try await hub.download(job: id, file: .checkpoint, to: file)
                try Self.verify(
                    try Data(contentsOf: file, options: .mappedIfSafe), expectedBytes: reference.bytes,
                    sha256: reference.sha256, what: "checkpoint")
                return file
            }()

            let config = assignment.config
            let bank = self.bank, base = self.base
            let built = try await scheduler.runOnIdle {
                if bank.adapterIDs.contains(adapter) { try bank.remove(adapter) }
                try bank.create(adapter, config: config.adapterConfig, seed: config.seed)
                let trainer = try Trainer(
                    base: base, bank: bank, adapter: adapter, examples: examples,
                    config: config.trainingConfig)
                var carried = 0
                if let checkpointFile {
                    let restored = try TrainerCheckpoint.read(from: checkpointFile)
                    try trainer.restore(restored)
                    carried = restored.tokens
                }
                return (trainer, carried)
            }
            let (trainer, carried) = built
            if let checkpointFile { try? files.removeItem(at: checkpointFile) }

            job.trainer = trainer
            job.firstUpdate = trainer.optimizerUpdates
            job.lastCheckpoint = job.firstUpdate
            job.microSteps = trainer.microSteps
            job.updates = job.firstUpdate
            job.cursor = scheduler.microStepReports.count
            job.tokens = carried
            job.tokenBase = carried
            job.tokenStart = job.cursor
            job.phase = "training"
            current = job
            scheduler.attach(trainer)
        } catch {
            await end(outcome: "failed", error: Self.message(error), dropAdapter: true)
        }
    }

    private static func verify(_ data: Data, expectedBytes: Int64, sha256 expected: String, what: String) throws {
        guard Self.sha256(data) == expected else {
            throw ULIError.hub("\(what): sha256 differs from the assignment's")
        }
        guard Int64(data.count) == expectedBytes else {
            throw ULIError.hub("\(what): \(data.count) bytes, the assignment says \(expectedBytes)")
        }
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func message(_ error: Error) -> String {
        switch error as? ULIError {
        case .dataset(let text), .hub(let text), .checkpoint(let text), .adapterFile(let text),
            .invalidConfig(let text), .engineRefused(let text):
            return text
        default:
            return "\(error)"
        }
    }

    // MARK: Training

    private func advance() async {
        guard let job = current, let trainer = job.trainer else { return }
        switch scheduler.jobEnd(of: trainer) {
        case .failed(let text)?:
            snapshot()
            await scheduler.detachJobAndWait()
            await end(outcome: "failed", error: text, dropAdapter: true)
        case .finished?:
            await finish()
        case nil:
            if trainer.optimizerUpdates >= job.lastCheckpoint + job.assignment.config.checkpointEvery {
                await checkpoint()
            }
        }
    }

    /// Writes a checkpoint at an update boundary through the scheduler, uploads it, and deletes it.
    private func checkpoint() async {
        guard let job = current, let trainer = job.trainer else { return }
        let file = job.directory.appendingPathComponent("checkpoint.safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        let id = job.id
        let tokenBase = job.tokenBase, tokenStart = job.tokenStart
        do {
            let taken: TakenCheckpoint? = try await scheduler.runOnIdle {
                guard trainer.isAtUpdateBoundary else { return nil }
                let reports = self.scheduler.microStepReports
                let started = DispatchTime.now().uptimeNanoseconds
                var checkpoint = try trainer.checkpoint(job: id)
                checkpoint.tokens = tokenBase + reports.dropFirst(tokenStart).reduce(0) { $0 + $1.tokens }
                try checkpoint.write(to: file)
                let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
                return TakenCheckpoint(
                    updates: checkpoint.updates, microSteps: checkpoint.microSteps, seconds: seconds)
            }
            guard let taken else { return }
            let sha = Self.sha256(try Data(contentsOf: file, options: .mappedIfSafe))
            do {
                try await hub.uploadCheckpoint(
                    job: id, from: file, updates: taken.updates, microSteps: taken.microSteps,
                    sha256: sha, writeSeconds: taken.seconds)
            } catch {
                // A 409 means the hub already holds this update count or a later one.
                guard HubClient.status(of: error) == 409 else { return }
            }
            update { $0.lastCheckpoint = taken.updates }
        } catch {
            return
        }
    }

    /// Folds the trainer's counters and losses into the held job before the trainer detaches.
    private func snapshot() {
        update { refresh(&$0) }
    }

    private func update(_ change: (inout Job) -> Void) {
        lock.withLock { if held != nil { change(&held!) } }
    }

    // MARK: Ending

    private func finish() async {
        guard current?.trainer != nil else { return }
        await scheduler.detachJobAndWait()
        snapshot()
        update { $0.phase = "finishing" }
        guard let job = current else { return }
        let adapter = AdapterID(job.assignment.name)
        let config = job.assignment.config.adapterConfig
        let file = jobsDirectory.appendingPathComponent(".upload-\(job.id).safetensors")
        let bank = self.bank, store = self.store
        do {
            try await scheduler.runOnIdle {
                try bank.save(adapter, to: file)
                try store.importFile(file, id: adapter, config: config)
                try bank.remove(adapter)
            }
            let sha = Self.sha256(try Data(contentsOf: file, options: .mappedIfSafe))
            Self.removeDirectChild(job.directory, in: jobsDirectory)
            update {
                $0.trainer = nil
                $0.upload = (file, sha)
            }
        } catch {
            try? FileManager.default.removeItem(at: file)
            await end(outcome: "failed", error: Self.message(error), dropAdapter: true)
            return
        }
        await uploadAdapter()
    }

    /// Sends the stored adapter. Any answer but 200 or 409 leaves it for the next tick.
    private func uploadAdapter() async {
        guard let job = current, let upload = job.upload else { return }
        do {
            try await hub.uploadAdapter(job: job.id, from: upload.file, sha256: upload.sha256, tokens: job.tokens)
        } catch {
            guard HubClient.status(of: error) == 409 else { return }
        }
        try? FileManager.default.removeItem(at: upload.file)
        await end(outcome: "succeeded", error: "", dropAdapter: false)
    }

    private func cancel() async {
        snapshot()
        await scheduler.detachJobAndWait()
        await end(outcome: "cancelled", error: "", dropAdapter: true)
    }

    /// The job id rule shared with the hub (hub/store): "j-" and eight lowercase hex digits.
    static func isValidJobID(_ id: String) -> Bool {
        let u = Array(id.utf8)
        guard u.count == 10, u[0] == UInt8(ascii: "j"), u[1] == UInt8(ascii: "-") else { return false }
        return u[2...].allSatisfy { ($0 >= 0x30 && $0 <= 0x39) || ($0 >= 0x61 && $0 <= 0x66) }
    }

    /// Removes `url` only when its standardized parent is `jobsDirectory` itself and its last
    /// component is not empty, "." or "..". Anything else is left alone.
    static func removeDirectChild(_ url: URL, in jobsDirectory: URL) {
        let target = url.standardizedFileURL
        let root = jobsDirectory.standardizedFileURL
        guard target.deletingLastPathComponent().path == root.path,
            !target.lastPathComponent.isEmpty, target.lastPathComponent != ".", target.lastPathComponent != ".."
        else { return }
        try? FileManager.default.removeItem(at: target)
    }

    /// Deletes the job's files, optionally its bank entry, and records the outcome.
    private func end(outcome: String, error: String, dropAdapter: Bool) async {
        guard let job = current else { return }
        if dropAdapter {
            let adapter = AdapterID(job.assignment.name)
            let bank = self.bank
            _ = try? await scheduler.runOnIdle {
                if bank.adapterIDs.contains(adapter) { try bank.remove(adapter) }
            }
        }
        Self.removeDirectChild(job.directory, in: jobsDirectory)
        if outcome != "succeeded" {
            Self.removeDirectChild(jobsDirectory.appendingPathComponent(".upload-\(job.id).safetensors"), in: jobsDirectory)
        }
        update {
            $0.trainer = nil
            $0.phase = "ended"
            $0.outcome = outcome
            $0.error = error
            $0.dataDeleted = true
        }
    }
}
