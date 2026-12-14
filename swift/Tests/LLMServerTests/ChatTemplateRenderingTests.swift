// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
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

    /// The prompt llm-server sends for `requestJSON`, as text.
    private func render(_ requestJSON: String) async throws -> String {
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(requestJSON.utf8))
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
        // The schema's `minimum` an integer, not 1.0; the call's function name first; its arguments
        // an object, keys sorted as swift-jinja decodes a `Value`. Jinja2 renders exactly this for the
        // same template, given those values.
        #expect(
            try await render(request) == """
                [TOOLS][{"function": {"description": "Find files", "name": "search", "parameters": \
                {"properties": {"limit": {"maximum": 2.5, "minimum": 1, "type": "integer"}}, "type": "object"}}, \
                "type": "function"}]
                [user]Find files
                [CALL]{"name": "search", "arguments": {"limit": 3, "query": "files"}}<limit=3><query=files>[tool]a.txt

                """)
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
