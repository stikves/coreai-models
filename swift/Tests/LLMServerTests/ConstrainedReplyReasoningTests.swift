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

@Suite("Reasoning around a reply constrained to a schema")
struct ConstrainedReplyReasoningTests {
    private static let thinking = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")
    private static let json = #"{"city": "Paris"}"#

    private static let canTurnOff = ReasoningControls(canTurnOff: true, hasLevels: false)
    /// Muse Glimmer's templates: levels, no off switch.
    private static let levelsOnly = ReasoningControls(canTurnOff: false, hasLevels: true)

    private func effort(_ requested: String?, schema: Bool, _ controls: ReasoningControls = canTurnOff) -> String? {
        promptReasoning(requested: requested, hasOutputSchema: schema, controls: controls).effort
    }

    @Test("A constrained reply's prompt turns thinking off; a free reply's keeps the requested effort")
    func promptEffort() {
        #expect(effort("high", schema: true) == ReasoningEffort.none)
        #expect(effort(nil, schema: true) == ReasoningEffort.none)
        #expect(effort("none", schema: true) == "none")
        #expect(effort("high", schema: false) == "high")
        #expect(effort(nil, schema: false) == nil)
    }

    @Test("A template with no off switch gets its lowest level for none, with a warning when asked for")
    func noOffSwitch() {
        #expect(effort("none", schema: false, Self.levelsOnly) == "low")
        #expect(effort("high", schema: true, Self.levelsOnly) == "low")
        #expect(effort(nil, schema: true, Self.levelsOnly) == "low")
        #expect(effort("high", schema: false, Self.levelsOnly) == "high")
        #expect(effort(nil, schema: false, Self.levelsOnly) == nil)

        func warnings(_ requested: String?, schema: Bool) -> [String] {
            promptReasoning(requested: requested, hasOutputSchema: schema, controls: Self.levelsOnly).warnings
        }
        let none = "reasoning_effort none: this model's chat template cannot turn reasoning off; using low"
        #expect(warnings("none", schema: false) == [none])
        #expect(
            warnings("high", schema: true) == [
                "reasoning_effort high ignored: a reply constrained to a JSON schema cannot reason", none,
            ])
        #expect(warnings(nil, schema: true).isEmpty)
        #expect(warnings("high", schema: false).isEmpty)
        #expect(promptReasoning(requested: "none", hasOutputSchema: false, controls: Self.canTurnOff).warnings.isEmpty)
    }

    @Test("Each warning is a quoted 299 Warning header")
    func warningHeaders() {
        let fields = headers([.contentType: "application/json"], warnings: [#"a "b" \ c"#, "d"])
        #expect(fields[values: .warning] == [#"299 - "a \"b\" \\ c""#, #"299 - "d""#])
        #expect(fields[.contentType] == "application/json")
    }

    @Test("A response_format reply is its JSON, even when the prompt opened a reasoning block")
    func nonStreamed() {
        let reply = chatReply(
            text: Self.json, finishReason: "stop", raw: false, toolCallMode: .noTools, hasOutputSchema: true,
            thinkingFormat: Self.thinking, promptOpensReasoning: true, toolCallParser: nil)
        #expect(reply.content == Self.json)
        #expect(reply.reasoningContent == nil)
    }

    @Test("A streamed response_format reply streams its JSON as content")
    func streamed() async throws {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        let state = ServerState(
            engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        let request = try JSONDecoder().decode(
            ChatCompletionRequest.self, from: Data(#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#.utf8)
        )
        let prepared = PreparedStream(
            requestID: "test", sessionID: nil, promptTokenCount: 3, promptTokensInt32: [1, 2, 3],
            input: .tokens([1, 2, 3]), images: nil, samplingConfig: .greedy,
            decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])),
            requestMaxTokens: 64, prefixReuseTokens: 0, promptOpensReasoning: true,
            toolCallMode: .noTools, outputSchema: #"{"type": "object"}"#)
        var deltas: [ChatCompletionChunk.Delta] = []
        _ = try await runStreamingLoop(
            started: StartedDecode(tokens: ScriptedStream(pieces: [#"{"city": "#, #""Paris"}"#]), start: .now),
            prepared: prepared, chatRequest: request, state: state, emit: { deltas.append($0) })
        #expect(deltas.compactMap(\.content).joined() == Self.json)
        #expect(deltas.allSatisfy { $0.reasoningContent == nil })
    }
}
