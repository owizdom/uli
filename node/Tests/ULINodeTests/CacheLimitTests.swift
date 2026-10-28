// Design 0003, amendment 12: the scheduler sets MLX's buffer cache limit when it starts.

import Foundation
import MLX
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("CacheLimit")
    struct CacheLimitTests {
        @Test("amendment12_defaultIsOneGiB")
        func defaultValue() {
            #expect(Scheduler.defaultMLXCacheLimitBytes == 1 << 30)
        }

        @Test("amendment12_startSetsTheDefaultCacheLimit")
        func startSetsDefault() async throws {
            let saved = Memory.cacheLimit
            defer { Memory.cacheLimit = saved }
            Memory.cacheLimit = 12_345_678
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let scheduler = Scheduler(base: base, bank: bank)
            #expect(Memory.cacheLimit == 12_345_678, "init changed the limit")
            scheduler.start()
            #expect(Memory.cacheLimit == 1 << 30)
            await scheduler.stop()
        }

        @Test("amendment12_explicitValueOverridesTheDefault")
        func startSetsExplicit() async throws {
            let saved = Memory.cacheLimit
            defer { Memory.cacheLimit = saved }
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let scheduler = Scheduler(base: base, bank: bank, mlxCacheLimitBytes: 256 << 20)
            scheduler.start()
            #expect(Memory.cacheLimit == 256 << 20)
            await scheduler.stop()
        }

        @Test("amendment12_nilLeavesTheGlobalUntouched")
        func nilLeavesGlobal() async throws {
            let saved = Memory.cacheLimit
            defer { Memory.cacheLimit = saved }
            Memory.cacheLimit = 12_345_678
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let scheduler = Scheduler(base: base, bank: bank, mlxCacheLimitBytes: nil)
            scheduler.start()
            #expect(Memory.cacheLimit == 12_345_678)
            await scheduler.stop()
        }
    }
}
