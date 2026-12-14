// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import Jinja
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

@Suite("A chat request through a real chat template")
struct ChatTemplateRenderingTests {
    /// Writes tools and each past call's `function` with `tojson` (as Mistral's template does), and
    /// each argument one by one (as Qwen3.5's does).
    private static let template = """
        {%- if tools %}[TOOLS]{{ tools | tojson }}
        {% endif -%}
        {%- for m in messages -%}
        {%- if m.tool_calls -%}
        {%- for tc in m.tool_calls %}[CALL]{{ tc.function | tojson }}{% for k, v in tc.function.arguments|items %}<{{ k }}={{ v }}>{% endfor %}
        {% endfor -%}
        {%- else %}[{{ m.role }}]{{ m.content }}
        {% endif -%}
        {%- endfor -%}
        """

    /// The prompt llm-server sends for `requestJSON`, as text. The body is decoded as the server decodes it.
    private func render(_ requestJSON: String) async throws -> String {
        let request = try ChatCompletionRequest(json: Data(requestJSON.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: Self.template)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let tokens = tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: nil)
        return tokenizer.decode(tokens: tokens)
    }

    @Test("Tools and a past call render as Python's Jinja2 does with the same values")
    func toolsAndPastCall() async throws {
        let request = #"""
            {"model": "m",
             "messages": [
               {"role": "user", "content": "Find files"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "search", "arguments": "{\"query\": \"files\", \"limit\": 3}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}],
             "tools": [{"type": "function", "function": {"name": "search", "description": "Find files",
               "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 2.5}}}}}]}
            """#
        // The tool's keys in the request's order, its `minimum` an integer and its `maximum` 2.5. The
        // call's function name first; its arguments an object in the order the client wrote them.
        // Jinja2 renders exactly this for the same template, given those values.
        #expect(
            try await render(request) == """
                [TOOLS][{"type": "function", "function": {"name": "search", "description": "Find files", \
                "parameters": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, \
                "maximum": 2.5}}}}}]
                [user]Find files
                [CALL]{"name": "search", "arguments": {"query": "files", "limit": 3}}<query=files><limit=3>[tool]a.txt

                """)
    }

    @Test("A past call's arguments reach a Qwen-style template in the order the client wrote them, at every level")
    func pastCallArgumentsKeepWrittenOrder() async throws {
        let request = #"""
            {"model": "m",
             "messages": [
               {"role": "user", "content": "Go"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "set", "arguments": "{\"zeta\": {\"y\": 2.0, \"a\": [1]}, \"alpha\": \"x\"}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "ok"}]}
            """#
        // `tojson` of the past call's function, as Qwen2.5's template writes it: name, then arguments as written.
        let rendered = try await render(request)
        #expect(
            rendered.contains(
                #"[CALL]{"name": "set", "arguments": {"zeta": {"y": 2.0, "a": [1]}, "alpha": "x"}}"#))
    }

    @Test("A tool built without its request text renders with its keys sorted, as swift-jinja sorts a dictionary")
    func toolWithoutItsTextIsSorted() async throws {
        let body = #"{"messages": [], "tools": [{"type": "function", "function": {"name": "f", "description": "d"}}]}"#
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(body.utf8))
        let tokenizer = try await Self.tokenizer(Self.toolsTojson)
        let tokens = tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: nil)
        #expect(
            tokenizer.decode(tokens: tokens)
                == #"[{"function": {"description": "d", "name": "f"}, "type": "function"}]"#)
    }

    // MARK: Pi's tools through SmolLM3's real template

    /// `{{ tools | tojson }}`, for checking the tools' text alone.
    private static let toolsTojson = "{{ tools | tojson }}"

    private static func tokenizer(_ template: String) async throws -> any Tokenizer {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try await AutoTokenizer.from(modelFolder: directory)
    }

    /// The text of a resource in this test target.
    private static func resource(_ name: String, _ ext: String) throws -> String {
        let url = try #require(Bundle.module.url(forResource: name, withExtension: ext))
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// pi's first request to SmolLM3, as llm-server decodes its body. The user message is a plain string here,
    /// because SmolLM3's template renders list content as empty (see the reference's generator notes).
    private static func piRequest() throws -> ChatCompletionRequest {
        let url = try #require(Bundle.module.url(forResource: "pi_request", withExtension: "json"))
        return try ChatCompletionRequest(json: Data(contentsOf: url))
    }

    /// `Today Date` is the day's date, so the golden and the render both have it written as DATE.
    private static func withDateFixed(_ text: String) -> String {
        text.components(separatedBy: "\n").map { $0.hasPrefix("Today Date: ") ? "Today Date: DATE" : $0 }
            .joined(separator: "\n")
    }

    @Test("Pi's four tools reach a template with each key in the client's order, numbers and all")
    func piToolsAsTojson() async throws {
        let request = try Self.piRequest()
        let expected = try Self.resource("pi_tools_tojson", "txt")
        let tokenizer = try await Self.tokenizer(Self.toolsTojson)
        let tokens = tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: nil)
        #expect(tokenizer.decode(tokens: tokens) == expected)
    }

    /// swift-jinja 3.4.0 or later prints an object with `| string` as Python's `str()` does. Earlier releases
    /// print the same object with its values unquoted, and SmolLM3's template writes each tool with `| string`.
    static let stringFilterIsPythonRepr: Bool = {
        guard let object = try? Value(any: ["a": "b"] as [String: Any]) else { return false }
        return (try? Template("{{ d | string }}").render(["d": object])) == "{'a': 'b'}"
    }()

    @Test(
        "SmolLM3's real template renders pi's request as Hugging Face does, byte for byte (swift-jinja 3.4.0 or later)",
        .enabled(if: stringFilterIsPythonRepr))
    func smolLM3RendersPiRequestAsHuggingFace() async throws {
        let template = try Self.resource("smollm3_chat_template", "jinja")
        let expected = try Self.resource("smollm3_pi_prompt", "txt")
        let request = try Self.piRequest()
        let tokenizer = try await Self.tokenizer(template)
        // No thinking, as the reference's `enable_thinking=False`.
        let tokens = tokenizeMessages(
            request.messages, tools: request.tools, reasoningEffort: ReasoningEffort.none,
            tokenizer: tokenizer, toolCallDetection: nil)
        #expect(Self.withDateFixed(tokenizer.decode(tokens: tokens)) == expected)
    }

    /// Drops `tool_calls` and renders role `tool` as a user turn, as SmolLM3's template does. One line, so its
    /// newlines are the `\n` escapes.
    private static let dropsCalls =
        "{% for m in messages %}{% set c = m.content if m.content is string else '' %}"
        + "{% if m.role == 'user' or m.role == 'tool' %}<|im_start|>user\n{{ c }}<|im_end|>\n"
        + "{% elif m.role == 'assistant' %}<|im_start|>assistant\n{{ c }}<|im_end|>\n{% endif %}{% endfor %}"

    /// A weather call and its result, as an agent sends them back.
    private static let weatherHistory = #"""
        {"model": "m",
         "messages": [
           {"role": "user", "content": "What's the weather in Paris?"},
           {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
           {"role": "tool", "tool_call_id": "c1", "content": "18C, sunny"}]}
        """#

    @Test("A past call and its result reach a template that drops them, as the model writes them")
    func pastCallWrittenInMarkers() async throws {
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.weatherHistory.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(
            chatTemplate: Self.dropsCalls,
            additionalSpecialTokens: [
                "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            ])
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let detection = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)
        let toolHistory = ToolHistoryRendering.resolve(mode: .auto, tokenizer: tokenizer, detection: detection)

        let prompt = tokenizer.decode(
            tokens: tokenizeMessages(
                request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: detection,
                toolHistory: toolHistory))
        #expect(
            prompt == """
                <|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n\
                <|im_start|>assistant\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>\
                <|im_end|>\n<|im_start|>user\n<tool_response>\n18C, sunny\n</tool_response><|im_end|>\n
                """)
    }

    @Test("The template mode gives the same tokens as a request without the parameter")
    func templateModeIsUnchanged() async throws {
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.weatherHistory.utf8))
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: Self.dropsCalls)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let detection = ToolCallDetection(openMarker: "<tool_call>", closeMarker: "</tool_call>", format: .json)

        let withoutParameter = tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: detection)
        let withTemplate = tokenizeMessages(
            request.messages, tools: request.tools, tokenizer: tokenizer, toolCallDetection: detection,
            toolHistory: .template)
        #expect(withTemplate == withoutParameter)
    }
}
