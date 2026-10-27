// Measurement runs for spec 0001 tests A1, A2 and A3 on the real model.
// Usage: uli-bench <a1-learning|a2-serving|a3-memory> --model DIR --data DIR --out DIR [--seed N] [--cache-limit-mb N]
// Design: docs/design/0002-measurement-and-evidence.md.

import Foundation
import MLX
import ULIMeasure

func benchMain() async -> Int32 {
    let args: BenchArgs
    do { args = try BenchArgs.parse(Array(CommandLine.arguments.dropFirst())) }
    catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        return 64
    }
    // The MLX buffer cache limit is set before anything allocates, and recorded in summary.json.
    if let bytes = args.cacheLimitBytes { Memory.cacheLimit = bytes }
    // The repository root is found from the working directory, then from the binary's location.
    let start = FileManager.default.currentDirectoryPath
    let binary = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().path
    let probeRoot = (try? SourceProbe.findRepoRoot(from: URL(fileURLWithPath: start))) != nil ? start : binary

    // Rule 2: refuse to start when source, model or machine state cannot be recorded.
    let pre: Preflight
    do { pre = try Preflight.begin(modelDirectory: args.model, probes: .live(from: URL(fileURLWithPath: probeRoot))) }
    catch {
        FileHandle.standardError.write(Data("uli-bench: refusing to start: \(error)\n".utf8))
        return 2
    }
    if pre.source.gitDirty { print("uli-bench: warning: git tree is dirty (recorded in metadata.json)") }
    let ctx = RunContext(args: args, pre: pre)
    do {
        switch args.run {
        case "a1-learning": return try await runA1(ctx: ctx)
        case "a2-serving": return try await runA2(ctx: ctx)
        default: return try await runA3(ctx: ctx)
        }
    } catch {
        // The run failed after starting: keep what was recorded, marked invalid.
        FileHandle.standardError.write(Data("uli-bench: run failed: \(error)\n".utf8))
        return (try? ctx.finish(results: [:], verdicts: [], fatal: "\(error)")) ?? 2
    }
}

exit(await benchMain())
