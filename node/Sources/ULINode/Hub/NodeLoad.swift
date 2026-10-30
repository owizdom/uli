// Design 0005 section 3.3: chat requests finished in the last 60 seconds.

import Foundation

public final class RequestMeter: @unchecked Sendable {
    static let window = 60.0

    private let lock = NSLock()
    private var finished: [Double] = []

    public init() {}

    /// `now` is seconds on a monotonic clock.
    public func record(now: Double) {
        lock.withLock {
            finished.append(now)
            prune(now)
        }
    }

    /// Requests finished within the window ending at `now`.
    public func perMinute(now: Double) -> Double {
        lock.withLock {
            prune(now)
            return Double(finished.count) * 60 / Self.window
        }
    }

    private func prune(_ now: Double) {
        let cutoff = now - Self.window
        if let first = finished.firstIndex(where: { $0 > cutoff }) {
            finished.removeFirst(first)
        } else {
            finished.removeAll()
        }
    }
}
