// Track C2 stub, added for T9 (design 0004 section 6). Track F15 implements it.

import ULINode

struct NodeOptions {
    var host: String

    static func parse(_ arguments: [String]) throws -> NodeOptions {
        throw ULIError.unimplemented("NodeOptions.parse")
    }
}
