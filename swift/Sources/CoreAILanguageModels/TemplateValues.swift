// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Jinja

/// Values for chat templates that need more than the request's own types.
package enum TemplateValues {
    /// A tool definition as the template takes it: the tool's own JSON, in the client's order, with the
    /// client's number spellings (`1` an int, `1.0` a double). The client's text is what Python's
    /// `json.loads` would have decoded, so `tojson` and `| string` print what Hugging Face prints.
    ///
    /// Without that text (nil, or text that does not parse), `spec` is the value. Its keys come sorted,
    /// because swift-jinja decodes a Swift dictionary that way, so a tool built in Swift renders in a
    /// fixed order rather than the order its author meant.
    package static func tool(sourceJSON: String?, spec: [String: any Sendable]) -> Value {
        if let sourceJSON, let value = orderedValue(sourceJSON) { return value }
        return (try? Value(any: spec)) ?? .null
    }

    /// The additional context that gives a template `tools` as `tools`, in order. swift-transformers
    /// sets `tools` from its own parameter, a Swift dictionary whose keys sort. Its
    /// `additionalContext` is written after that, so this replaces the sorted copy. Pass the same tools
    /// as `tools` too, so the template still chooses its tool-use variant when there are tools.
    package static func toolsContext(_ tools: [Value]) -> [String: any Sendable] {
        ["tools": Value.array(tools)]
    }

    /// A JSON document as a template value. An object keeps its keys in the order the text writes them.
    /// A repeated key keeps its first position and its last value, as Python's `json` does. A number
    /// written with no fraction or exponent is an int, any other a double. Nil when the text is not
    /// JSON or nests deeper than ``maxArgumentDepth``.
    static func orderedValue(_ json: String) -> Value? {
        guard nestingDepth(of: json) <= maxArgumentDepth else { return nil }
        var parser = OrderedJSONParser(bytes: Array(json.utf8))
        guard let value = parser.value(), parser.reachedEnd() else { return nil }
        return value
    }

    /// A recursive-descent reader of a JSON document that builds template values. The text has been
    /// validated by the request's decoder before it gets here, so it only needs to be read.
    private struct OrderedJSONParser {
        let bytes: [UInt8]
        var index = 0

        init(bytes: [UInt8]) { self.bytes = bytes }

        mutating func reachedEnd() -> Bool {
            skipSpace()
            return index == bytes.count
        }

        mutating func value() -> Value? {
            skipSpace()
            guard index < bytes.count else { return nil }
            switch bytes[index] {
            case UInt8(ascii: "{"): return object()
            case UInt8(ascii: "["): return array()
            case UInt8(ascii: "\""): return string().map { Value.string($0) }
            case UInt8(ascii: "t"): return literal("true", .boolean(true))
            case UInt8(ascii: "f"): return literal("false", .boolean(false))
            case UInt8(ascii: "n"): return literal("null", .null)
            default: return number()
            }
        }

        private mutating func object() -> Value? {
            index += 1
            var members = OrderedDictionary<String, Value>()
            skipSpace()
            if at("}") {
                index += 1
                return .object(members)
            }
            while true {
                skipSpace()
                guard let key = string() else { return nil }
                skipSpace()
                guard at(":") else { return nil }
                index += 1
                guard let member = value() else { return nil }
                members[key] = member
                skipSpace()
                if at(",") {
                    index += 1
                } else if at("}") {
                    index += 1
                    return .object(members)
                } else {
                    return nil
                }
            }
        }

        private mutating func array() -> Value? {
            index += 1
            var elements: [Value] = []
            skipSpace()
            if at("]") {
                index += 1
                return .array(elements)
            }
            while true {
                guard let element = value() else { return nil }
                elements.append(element)
                skipSpace()
                if at(",") {
                    index += 1
                } else if at("]") {
                    index += 1
                    return .array(elements)
                } else {
                    return nil
                }
            }
        }

        /// The decoded string at `index`, which must be a quoted string.
        private mutating func string() -> String? {
            guard at("\"") else { return nil }
            let start = index
            index += 1
            while index < bytes.count {
                switch bytes[index] {
                case UInt8(ascii: "\\"): index += 2
                case UInt8(ascii: "\""):
                    index += 1
                    // `JSONDecoder` reads the escapes, including surrogate pairs, as it reads any string.
                    return try? JSONDecoder().decode(String.self, from: Data(bytes[start..<index]))
                default: index += 1
                }
            }
            return nil
        }

        private mutating func number() -> Value? {
            let start = index
            while index < bytes.count, !Self.numberEnd.contains(bytes[index]) { index += 1 }
            guard index > start, let text = String(bytes: bytes[start..<index], encoding: .utf8) else { return nil }
            if text.contains(where: { $0 == "." || $0 == "e" || $0 == "E" }) {
                return Double(text).map { .double($0) }
            }
            if let int = Int(text) { return .int(int) }
            // An integer past `Int`'s range: Python would keep every digit; this keeps the magnitude.
            return Double(text).map { .double($0) }
        }

        private mutating func literal(_ word: String, _ result: Value) -> Value? {
            let end = index + word.utf8.count
            guard end <= bytes.count, bytes[index..<end].elementsEqual(word.utf8) else { return nil }
            index = end
            return result
        }

        private static let whitespace: Set<UInt8> = [0x20, 0x09, 0x0A, 0x0D]

        private static let numberEnd: Set<UInt8> = [
            UInt8(ascii: ","), UInt8(ascii: "}"), UInt8(ascii: "]"), UInt8(ascii: " "),
            UInt8(ascii: "\t"), UInt8(ascii: "\n"), UInt8(ascii: "\r"),
        ]

        private func at(_ ascii: Unicode.Scalar) -> Bool {
            index < bytes.count && bytes[index] == UInt8(ascii: ascii)
        }

        private mutating func skipSpace() {
            while index < bytes.count, Self.whitespace.contains(bytes[index]) { index += 1 }
        }
    }

    /// A past tool call as an entry in a chat template's `tool_calls`: `id`, `type`, then
    /// `function` with `name` before `arguments`, in OpenAI's order. A Swift dictionary would reach
    /// the template with its keys sorted, and Mistral's template writes `function` with `tojson`.
    ///
    /// The arguments are the value they encode. Clients send them as a JSON string, as the OpenAI
    /// API does, but chat templates are written for an object: some write each argument (Qwen3.5's
    /// `arguments|items`), some refuse anything that is not a mapping, and some `tojson` it, which
    /// would encode a string twice (Qwen2.5, gpt-oss). An object's keys keep the order the client wrote
    /// them in (`keyOrder` `.written`), so a template that writes them out, as Qwen3.5's does, shows the
    /// client's order, and the same request renders the same way every time. `.sorted` is for arguments
    /// with no order of their own (a `GeneratedContent`). No arguments at all (an empty string, as some
    /// clients send for a tool that takes none) are an empty object. Arguments that are not JSON, or that
    /// nest deeper than ``maxArgumentDepth``, stay the string they came as.
    package static func toolCall(
        id: String, name: String, arguments: String, keyOrder: ArgumentKeyOrder = .written
    ) -> Value {
        let parsed: Value?
        if arguments.allSatisfy(\.isWhitespace) {
            parsed = .object([:])
        } else {
            switch keyOrder {
            case .written: parsed = orderedValue(arguments)
            case .sorted: parsed = Self.arguments(arguments)
            }
        }
        let function: OrderedDictionary<String, Value> = [
            "name": .string(name), "arguments": parsed ?? .string(arguments),
        ]
        let call: OrderedDictionary<String, Value> = [
            "id": .string(id), "type": .string("function"), "function": .object(function),
        ]
        return .object(call)
    }

    /// Which order an object's keys reach a template in: the order the text has, or sorted.
    package enum ArgumentKeyOrder: Sendable {
        case written
        case sorted
    }

    /// The deepest nesting of arrays and objects decoded. Decoding recurses once per level, and
    /// templates render on Swift concurrency threads, whose stacks are small; real tool arguments
    /// nest a few levels.
    static let maxArgumentDepth = 128

    /// A tool call's `arguments` string as the value it encodes. Nil when it is not JSON or nests
    /// deeper than ``maxArgumentDepth``.
    static func arguments(_ json: String) -> Value? {
        guard nestingDepth(of: json) <= maxArgumentDepth else { return nil }
        return try? JSONDecoder().decode(Value.self, from: Data(json.utf8))
    }

    /// How deeply `json`'s arrays and objects nest, not counting brackets inside strings.
    static func nestingDepth(of json: String) -> Int {
        var depth = 0
        var deepest = 0
        var inString = false
        var escaped = false
        for byte in json.utf8 {
            if inString {
                if escaped {
                    escaped = false
                } else if byte == UInt8(ascii: "\\") {
                    escaped = true
                } else if byte == UInt8(ascii: "\"") {
                    inString = false
                }
                continue
            }
            switch byte {
            case UInt8(ascii: "\""): inString = true
            case UInt8(ascii: "["), UInt8(ascii: "{"):
                depth += 1
                deepest = max(deepest, depth)
            case UInt8(ascii: "]"), UInt8(ascii: "}"): depth -= 1
            default: break
            }
        }
        return deepest
    }
}
