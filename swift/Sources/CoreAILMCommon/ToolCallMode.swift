// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation

/// What the server does with a chat request's tools, from `tools`, `tool_choice` and
/// `parallel_tool_calls`. Tools are rendered into the prompt in every mode.
public enum ToolCallMode: Sendable, Equatable {
    /// The request has no tools (absent or empty): nothing to parse.
    case noTools
    /// `tool_choice` "none": no tool calls are parsed, and the model's open marker is banned.
    case disabled
    /// `tool_choice` "auto" or absent: tool calls are parsed from the reply; with `parallel` false,
    /// only the first is kept.
    case auto(parallel: Bool)
    /// `tool_choice` "required" or a named function: the reply is constrained to `schema`, a JSON
    /// tool call (`{"name", "arguments"}`) or an array of them.
    case forced(schema: String)

    /// Whether tool calls are parsed out of the reply with the model's markers.
    public var parsesToolCalls: Bool {
        switch self {
        case .auto: true
        case .noTools, .disabled, .forced: false
        }
    }

    /// Whether the model's tool-call open marker is banned from sampling.
    public var suppressesToolCallMarker: Bool {
        switch self {
        case .disabled: true
        case .noTools, .auto, .forced: false
        }
    }

    /// Whether more than one parsed tool call is kept.
    public var allowsParallelCalls: Bool {
        switch self {
        case .auto(let parallel): parallel
        case .noTools, .disabled, .forced: true
        }
    }

    /// The JSON schema a forced tool call constrains the reply to; nil otherwise.
    public var forcedSchema: String? {
        switch self {
        case .forced(let schema): schema
        case .noTools, .disabled, .auto: nil
        }
    }
}

extension ChatCompletionRequest {
    /// The request's tool-call mode. Throws `ServerError.badRequest` for a `tool_choice` the request
    /// cannot have: "required" or a named function without tools, a function not in `tools`, or a
    /// forced call together with `response_format`, `raw` or image input.
    public func toolCallMode() throws -> ToolCallMode {
        let tools = self.tools ?? []
        switch toolChoice ?? .auto {
        case .auto:
            return tools.isEmpty ? .noTools : .auto(parallel: parallelToolCalls ?? true)
        case .none:
            return tools.isEmpty ? .noTools : .disabled
        case .required:
            guard !tools.isEmpty else {
                throw ServerError.badRequest(#"tool_choice "required" needs at least one tool in tools"#)
            }
            try requireForcedToolChoiceAllowed(#"tool_choice "required""#)
            let calls = try tools.map { try ToolCallSchema.call(for: $0.function) }
            let one = calls.count == 1 ? calls[0] : #"{"anyOf":["# + calls.joined(separator: ",") + "]}"
            guard parallelToolCalls ?? true else { return .forced(schema: one) }
            return .forced(schema: #"{"type":"array","items":"# + one + #","minItems":1}"#)
        case .function(let name):
            guard let tool = tools.first(where: { $0.function.name == name }) else {
                if tools.isEmpty {
                    throw ServerError.badRequest(
                        #"tool_choice names function ""# + name + #"" but the request has no tools"#)
                }
                let names = tools.map(\.function.name).joined(separator: ", ")
                throw ServerError.badRequest(
                    #"tool_choice names function ""# + name + #"", which is not in tools ("# + names + ")")
            }
            try requireForcedToolChoiceAllowed(#"tool_choice function ""# + name + #"""#)
            return .forced(schema: try ToolCallSchema.call(for: tool.function))
        }
    }

    private func requireForcedToolChoiceAllowed(_ what: String) throws {
        if let format = responseFormat, format.extractedSchema != nil {
            throw ServerError.badRequest("\(what) cannot be combined with response_format \(format.type)")
        }
        if raw == true { throw ServerError.badRequest("\(what) cannot be combined with raw") }
        if hasImageInput { throw ServerError.badRequest("\(what) is not supported with image input") }
    }
}

/// JSON schemas for forced tool calls.
enum ToolCallSchema {
    /// `{"name": <the function's name>, "arguments": <its parameters>}`, `name` first so the model writes
    /// it first. The parameters are the client's text when there is one (so properties keep the client's
    /// order), else sorted. Throws `ServerError.badRequest` when `parameters` is not a JSON object.
    static func call(for function: FunctionDefinition) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let name = String(decoding: try encoder.encode(function.name), as: UTF8.self)
        let arguments: String
        switch function.parameters {
        case nil, .null?:
            arguments = #"{"type":"object"}"#
        case .object(let members)? where members.isEmpty:
            arguments = #"{"type":"object"}"#
        case .object?:
            if let text = function.parametersJSON {
                // The client's own object: its properties in the order it wrote them.
                arguments = text
            } else {
                let data = try JSONSerialization.data(
                    withJSONObject: function.parameters!.asJSONObject(),
                    options: [.sortedKeys, .withoutEscapingSlashes])
                arguments = String(decoding: data, as: UTF8.self)
            }
        case .string?, .number?, .bool?, .array?:
            throw ServerError.badRequest(
                #"tools: the parameters of function ""# + function.name + #"" are not a JSON object"#)
        }
        return #"{"type":"object","properties":{"name":{"const":"# + name + #"},"arguments":"# + arguments
            + #"},"required":["name","arguments"],"additionalProperties":false}"#
    }
}
