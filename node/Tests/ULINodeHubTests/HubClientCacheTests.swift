// Spec 0001 section 4.6: downloaded training data is never kept by a response cache.

import Foundation
import Testing

@testable import ULINode

extension HubSuite {
    @Suite("HubClient cache")
    struct HubClientCacheTests {
        @Test("the hub client's default session keeps no response cache")
        func defaultSessionHasNoCache() {
            let config = HubClient.uncachedSession().configuration
            #expect(config.urlCache == nil)
            #expect(config.requestCachePolicy == .reloadIgnoringLocalCacheData)
        }
    }
}
