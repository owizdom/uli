// Tests for the `gate` entry of metadata.json `engineConfig` when a run trains under a gate that
// checks MLX headroom alone (design 0004 amendment 7). No model, no network.

import Foundation
import Testing

@testable import ULIMeasure

@Suite struct HeadroomOnlyGateRecordTests {
    @Test func theGateEntryNamesItsPolicyAndHeadroom() {
        let gate = EngineConfigRecord.headroomOnlyGate(headroomBytes: 5 << 30)
        #expect(gate["policy"] == .string("mlx-headroom-only"))
        #expect(gate["headroomBytes"] == .int(5 << 30))
    }

    @Test func theEntryCarriesNoThresholdForACheckThatDoesNotRun() {
        let gate = EngineConfigRecord.headroomOnlyGate(headroomBytes: 1)
        #expect(Set(gate.keys) == ["policy", "headroomBytes"])
    }

    @Test func theRecordWritesItUnderEngineConfigGate() {
        let r = EngineConfigRecord(
            backend: "contiguous", kvBytes: 1, kvDType: "bfloat16", maxConcurrentRequests: 4,
            prefillChunkSize: 512, maxPrefillRowsPerStep: 1, prefixCache: false, mtpInactiveReason: "none",
            maxAdaptersPerBatch: 4, gate: EngineConfigRecord.headroomOnlyGate(headroomBytes: 7))
        guard case .object(let gate)? = r.fields["gate"] else { Issue.record("no gate object"); return }
        #expect(gate["policy"] == .string("mlx-headroom-only"))
    }
}
