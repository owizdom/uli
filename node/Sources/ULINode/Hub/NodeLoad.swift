// Design 0005 section 3.3: chat requests finished in the last 60 seconds.

import Foundation

public final class RequestMeter: @unchecked Sendable {
    private let lock = NSLock()
    private var finished: [Double] = []

    public init() {}

    /// `now` is seconds on a monotonic clock.
    public func record(now: Double) { fatalError("unimplemented") }

    public func perMinute(now: Double) -> Double { fatalError("unimplemented") }
}
