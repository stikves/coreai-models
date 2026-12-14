// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Testing

@testable import CoreAILMCommon

private let weatherTool =
    #"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#
private let timeTool =
    #"{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}},"required":["timezone"]}}}"#

/// The forced schema of get_weather, and of get_time.
private let optionWeather =
    #"{"type":"object","properties":{"name":{"const":"get_weather"},"arguments":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#
private let optionTime =
    #"{"type":"object","properties":{"name":{"const":"get_time"},"arguments":{"properties":{"timezone":{"type":"string"}},"required":["timezone"],"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#

/// A request with one user message and `extra` fields (each prefixed with a comma).
private func request(_ extra: String) throws -> ChatCompletionRequest {
    try JSONDecoder().decode(
        ChatCompletionRequest.self,
        from: Data(#"{"messages":[{"role":"user","content":"Hi"}]\#(extra)}"#.utf8))
}

private func tools(_ list: String...) -> String {
    #","tools":["# + list.joined(separator: ",") + "]"
}

/// The message of the `ServerError.badRequest` that `body` throws, or nil when it does not throw one.
private func refusal<T>(_ body: () throws -> T) -> String? {
    do {
        _ = try body()
        return nil
    } catch ServerError.badRequest(let message) {
        return message
    } catch {
        return "not a badRequest: \(error)"
    }
}

@Suite("tool_choice and parallel_tool_calls")
struct ToolCallModeTests {
    @Test("A request with no tools has no tool-call mode, whatever tool_choice says")
    func noTools() throws {
        #expect(try request("").toolCallMode() == .noTools)
        #expect(try request(#","tool_choice":"auto""#).toolCallMode() == .noTools)
        #expect(try request(#","tool_choice":"none""#).toolCallMode() == .noTools)
        #expect(try request(#","tools":[],"tool_choice":"auto""#).toolCallMode() == .noTools)
    }

    @Test("Auto and none with tools choose the parse modes")
    func autoAndNone() throws {
        #expect(try request(tools(weatherTool)).toolCallMode() == .auto(parallel: true))
        #expect(
            try request(tools(weatherTool) + #","tool_choice":"auto","parallel_tool_calls":false"#).toolCallMode()
                == .auto(parallel: false))
        #expect(try request(tools(weatherTool) + #","tool_choice":"none""#).toolCallMode() == .disabled)
    }

    @Test("Forced schemas: a named function, and required with one, several, or parallel off")
    func exactSchemas() throws {
        let named =
            #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#
        #expect(try request(tools(weatherTool, timeTool) + named).toolCallMode() == .forced(schema: optionWeather))
        #expect(
            try request(tools(weatherTool) + #","tool_choice":"required","parallel_tool_calls":false"#).toolCallMode()
                == .forced(schema: optionWeather))
        #expect(
            try request(tools(weatherTool, timeTool) + #","tool_choice":"required","parallel_tool_calls":false"#)
                .toolCallMode() == .forced(schema: #"{"anyOf":["# + optionWeather + "," + optionTime + "]}"))
        #expect(
            try request(tools(weatherTool, timeTool) + #","tool_choice":"required""#).toolCallMode()
                == .forced(
                    schema: #"{"type":"array","items":{"anyOf":["# + optionWeather + "," + optionTime
                        + #"]},"minItems":1}"#))
    }

    @Test("A forced call's grammar takes the tool's properties in the client's order")
    func forcedSchemaKeepsClientOrder() throws {
        let tool =
            #"{"type":"function","function":{"name":"set","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta"]}}}"#
        let body =
            #"{"messages":[{"role":"user","content":"Hi"}],"tools":["# + tool
            + #"],"tool_choice":{"type":"function","function":{"name":"set"}}}"#
        let mode = try ChatCompletionRequest(json: Data(body.utf8)).toolCallMode()
        #expect(
            mode.forcedSchema
                == #"{"type":"object","properties":{"name":{"const":"set"},"arguments":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta"]}},"required":["name","arguments"],"additionalProperties":false}"#
        )
    }

    @Test("A tool without parameters, or with an empty object, takes an empty arguments object")
    func emptyParameters() throws {
        let expected =
            #"{"type":"object","properties":{"name":{"const":"ping"},"arguments":{"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#
        let named = #","tool_choice":{"type":"function","function":{"name":"ping"}}"#
        let bare = #"{"type":"function","function":{"name":"ping"}}"#
        let empty = #"{"type":"function","function":{"name":"ping","parameters":{}}}"#
        #expect(try request(tools(bare) + named).toolCallMode() == .forced(schema: expected))
        #expect(try request(tools(empty) + named).toolCallMode() == .forced(schema: expected))
    }

    @Test("Refusals are bad requests, and say what is wrong")
    func refusals() throws {
        let required = #","tool_choice":"required""#
        let named =
            #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#
        let jsonSchema =
            #","response_format":{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object"}}}"#
        let jsonObject = #","response_format":{"type":"json_object"}"#

        #expect(refusal { try request(required).toolCallMode() }?.contains("needs at least one tool") == true)
        #expect(refusal { try request(named).toolCallMode() }?.contains("has no tools") == true)

        let unknown = tools(weatherTool, timeTool) + #","tool_choice":{"type":"function","function":{"name":"nope"}}"#
        let unknownMessage = refusal { try request(unknown).toolCallMode() } ?? ""
        #expect(unknownMessage.contains("nope") && unknownMessage.contains("get_weather, get_time"))

        let withSchema = refusal { try request(tools(weatherTool) + required + jsonSchema).toolCallMode() }
        #expect(withSchema?.contains("response_format") == true)
        let withObject = refusal { try request(tools(weatherTool) + required + jsonObject).toolCallMode() }
        #expect(withObject?.contains("response_format") == true)
        let withRaw = refusal { try request(tools(weatherTool) + named + #","raw":true"#).toolCallMode() }
        #expect(withRaw?.contains("raw") == true)

        let image = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(
                #"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"tools":[\#(weatherTool)],"tool_choice":"required"}"#
                    .utf8))
        #expect(refusal { try image.toolCallMode() }?.contains("image input") == true)

        let stringParameters =
            #"{"type":"function","function":{"name":"get_weather","parameters":"x"}}"#
        let notObject = refusal { try request(tools(stringParameters) + named).toolCallMode() }
        #expect(notObject?.contains("not a JSON object") == true)
    }

    @Test("Each mode's helpers answer for that mode")
    func helpers() {
        let cases: [(ToolCallMode, parses: Bool, suppresses: Bool, parallel: Bool, schema: String?)] = [
            (.noTools, false, false, true, nil),
            (.disabled, false, true, true, nil),
            (.auto(parallel: true), true, false, true, nil),
            (.auto(parallel: false), true, false, false, nil),
            (.forced(schema: "{}"), false, false, true, "{}"),
        ]
        for (mode, parses, suppresses, parallel, schema) in cases {
            #expect(mode.parsesToolCalls == parses, "\(mode)")
            #expect(mode.suppressesToolCallMarker == suppresses, "\(mode)")
            #expect(mode.allowsParallelCalls == parallel, "\(mode)")
            #expect(mode.forcedSchema == schema, "\(mode)")
        }
    }
}
