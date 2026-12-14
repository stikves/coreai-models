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

/// A finished stream of `pieces`, one result per piece, that ended on end-of-sequence.
private struct ScriptedStream: AsyncSequence, DecodeOutcomeReporting {
    typealias Element = GenerationResult
    typealias Failure = Error
    let pieces: [String]

    var stopReason: StopReason? { .eos }
    var tokensGenerated: Int { pieces.count + 1 }
    func generatedTokenIds(from start: Int) -> [Int32]? { nil }

    struct AsyncIterator: AsyncIteratorProtocol {
        let pieces: [String]
        var index = 0
        mutating func next() async throws -> GenerationResult? {
            guard index < pieces.count else { return nil }
            defer { index += 1 }
            return GenerationResult(text: pieces[index], tokenId: 1, rawLogits: nil)
        }
    }

    func makeAsyncIterator() -> AsyncIterator { AsyncIterator(pieces: pieces) }
}

private let weatherTool =
    #"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#
private let timeTool =
    #"{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"timezone":{"type":"string"}},"required":["timezone"]}}}"#

/// The forced schemas of get_weather and get_time, as `ToolCallMode` builds them.
private let optionWeather =
    #"{"type":"object","properties":{"name":{"const":"get_weather"},"arguments":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#
private let optionTime =
    #"{"type":"object","properties":{"name":{"const":"get_time"},"arguments":{"properties":{"timezone":{"type":"string"}},"required":["timezone"],"type":"object"}},"required":["name","arguments"],"additionalProperties":false}"#

private let thinking = ThinkTagParser.Format.tagPair(open: "<think>", close: "</think>")

/// A request with one user message and `extra` fields (each prefixed with a comma).
private func request(_ extra: String) throws -> ChatCompletionRequest {
    try JSONDecoder().decode(
        ChatCompletionRequest.self,
        from: Data(#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":16\#(extra)}"#.utf8))
}

private func tools(_ list: String...) -> String {
    #","tools":["# + list.joined(separator: ",") + "]"
}

private func makeState() async throws -> ServerState {
    let directory = try ByteLevelTokenizerFixture.directory(
        chatTemplate: ImageInputTests.textTemplate, additionalSpecialTokens: ["<tool_call>", "</tool_call>"])
    defer { try? FileManager.default.removeItem(at: directory) }
    let config = ServerConfig(
        modelName: "stub", defaultMaxTokens: 4, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
        defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
        vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
    return ServerState(
        engine: StubImageEngine(), tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
}

private func preparedStream(mode: ToolCallMode) -> PreparedStream {
    PreparedStream(
        requestID: "test", sessionID: nil, promptTokenCount: 3, promptTokensInt32: [1, 2, 3],
        input: .tokens([1, 2, 3]), images: nil, samplingConfig: .greedy,
        decoderOptions: DecoderOptions(stopSequences: StopSequences(sequences: [])),
        requestMaxTokens: 64, prefixReuseTokens: 0, promptOpensReasoning: false,
        toolCallMode: mode, outputSchema: mode.forcedSchema)
}

/// Runs the streaming loop over `pieces` and returns the deltas it emitted and its outcome.
private func streamDeltas(
    _ pieces: [String], mode: ToolCallMode, request: ChatCompletionRequest, state: ServerState
) async throws -> ([ChatCompletionChunk.Delta], StreamingOutcome) {
    var deltas: [ChatCompletionChunk.Delta] = []
    let outcome = try await runStreamingLoop(
        started: StartedDecode(tokens: ScriptedStream(pieces: pieces), start: SuspendingClock().now),
        prepared: preparedStream(mode: mode), chatRequest: request, state: state,
        emit: { deltas.append($0) })
    return (deltas, outcome)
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

@Suite("tool_choice through the server")
struct ToolChoiceTests {
    @Test("The forced schemas compile, and constrain a reply to one call")
    func schemasConstrain() throws {
        let vocabulary = (32...126).map { String(UnicodeScalar(UInt8($0))) }
        func accepts(_ schema: String, _ reply: String) throws -> Bool {
            var session = try ConstrainedGenerationSession(jsonSchema: schema, vocabulary: vocabulary, vocabType: .raw)
            for character in reply {
                let id = Int32(character.asciiValue!) - 32
                guard session.acceptToken(id) else { return false }
            }
            return true
        }
        let call = #"{"name": "get_weather", "arguments": {"city": "Paris"}}"#
        #expect(try accepts(optionWeather, call))
        #expect(try accepts(#"{"anyOf":["# + optionWeather + "," + optionTime + "]}", call))
        let array = #"{"type":"array","items":{"anyOf":["# + optionWeather + "," + optionTime + #"]},"minItems":1}"#
        #expect(try accepts(array, "[" + call + "]"))
        // The named function is get_weather: a get_time reply is rejected before its end.
        #expect(try !accepts(optionWeather, #"{"name": "get_time", "arguments": {"timezone": "UTC"}}"#))
    }

    @Test("chatReply: forced JSON becomes calls, cut-off JSON stays content")
    func forcedReply() async throws {
        let state = try await makeState()
        func reply(_ text: String, finish: String, mode: ToolCallMode, raw: Bool = false) -> ChatReply {
            chatReply(
                text: text, finishReason: finish, raw: raw, toolCallMode: mode, thinkingFormat: thinking,
                promptOpensReasoning: false, toolCallParser: state.makeToolCallParser())
        }
        let forced = ToolCallMode.forced(schema: "{}")
        let complete = reply(#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#, finish: "stop", mode: forced)
        #expect(complete.toolCalls?.count == 1)
        #expect(complete.content == nil)
        #expect(complete.finishReason == "tool_calls")

        let cut = reply(#"{"name":"get_weather","argu"#, finish: "length", mode: forced)
        #expect(cut.toolCalls == nil)
        #expect(cut.content == #"{"name":"get_weather","argu"#)
        #expect(cut.finishReason == "length")
    }

    @Test("chatReply: parsing follows the mode, and parallel_tool_calls false keeps the first call")
    func modesAndParallel() async throws {
        let state = try await makeState()
        let block = #"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#
        let two = block + " " + block
        func reply(_ text: String, mode: ToolCallMode, raw: Bool = false) -> ChatReply {
            chatReply(
                text: text, finishReason: "stop", raw: raw, toolCallMode: mode, thinkingFormat: thinking,
                promptOpensReasoning: false, toolCallParser: state.makeToolCallParser())
        }
        let disabled = reply(block, mode: .disabled)
        #expect(disabled.toolCalls == nil)
        #expect(disabled.content == block)
        #expect(disabled.finishReason == "stop")

        #expect(reply(two, mode: .auto(parallel: false)).toolCalls?.count == 1)
        #expect(reply(two, mode: .auto(parallel: true)).toolCalls?.count == 2)
        #expect(reply(block, mode: .noTools).toolCalls == nil)
        #expect(reply(block, mode: .auto(parallel: true), raw: true).content == block)
    }

    @Test("A forced tool_choice takes the constrained lane, and a constrained reply is named as such")
    func lane() throws {
        let required = try request(tools(weatherTool) + #","tool_choice":"required""#)
        let namedChoice = #","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#
        let named = try request(tools(weatherTool) + namedChoice)
        let auto = try request(tools(weatherTool))
        let none = try request(tools(weatherTool) + #","tool_choice":"none""#)
        let jsonSchema = try request(
            #","response_format":{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object"}}}"#)

        for forced in [required, named] {
            let schema = try constrainedOutputSchema(forced)
            #expect(schema != nil)
            #expect(BatchServingRouter.lane(hasResponseSchema: schema != nil, hasImages: false) == .fallbackBatchOne)
        }
        #expect(try constrainedOutputSchema(jsonSchema) == jsonSchema.responseFormat?.extractedSchema)
        for free in [auto, none] {
            #expect(try constrainedOutputSchema(free) == nil)
            #expect(BatchServingRouter.lane(hasResponseSchema: false, hasImages: false) == .batched)
        }
        let bare = try request(#","tool_choice":"required""#)
        let refused = refusal { try constrainedOutputSchema(bare) } ?? ""
        #expect(refused.contains("needs at least one tool"))
    }

    @Test("Streamed forced JSON emits no content and one tool-call delta per call")
    func streamedForced() async throws {
        let state = try await makeState()
        let req = try request(tools(weatherTool) + #","tool_choice":"required""#)
        let (deltas, outcome) = try await streamDeltas(
            [#"{"name":"get_"#, #"weather","arguments":{"city":"Paris"}}"#],
            mode: .forced(schema: optionWeather), request: req, state: state)

        #expect(deltas.allSatisfy { ($0.content ?? "").isEmpty })
        let calls = deltas.flatMap { $0.toolCalls ?? [] }
        #expect(calls.count == 1)
        #expect(calls.first?.index == 0)
        #expect(calls.first?.function?.name == "get_weather")
        #expect(calls.first?.function?.arguments == #"{"city":"Paris"}"#)
        #expect(outcome.finishReason == "tool_calls")
    }

    @Test("Streamed: tool_choice none emits its markup as content; parallel false emits one call")
    func streamedNoneAndParallel() async throws {
        let state = try await makeState()
        let req = try request(tools(weatherTool))
        let block = #"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#

        let (noneDeltas, noneOutcome) = try await streamDeltas([block], mode: .disabled, request: req, state: state)
        #expect(noneDeltas.allSatisfy { $0.toolCalls == nil })
        #expect(noneDeltas.compactMap(\.content).joined() == block)
        #expect(noneOutcome.finishReason == "stop")

        let (oneDeltas, oneOutcome) = try await streamDeltas(
            [block, " " + block], mode: .auto(parallel: false), request: req, state: state)
        #expect(oneDeltas.flatMap { $0.toolCalls ?? [] }.count == 1)
        #expect(oneOutcome.finishReason == "tool_calls")
    }

    @Test("A call's arguments text is the same streamed or not: the model's order, slashes and number spelling")
    func streamAndNonStreamArgumentsMatch() async throws {
        let state = try await makeState()
        let req = try request(tools(weatherTool))
        let args = #"{"path": "/a/b.py", "old": "x", "new": "y", "limit": 1.0}"#
        let block = #"<tool_call>{"name": "edit", "arguments": "# + args + "}</tool_call>"

        let whole = chatReply(
            text: block, finishReason: "stop", raw: false, toolCallMode: .auto(parallel: true),
            thinkingFormat: thinking, promptOpensReasoning: false, toolCallParser: state.makeToolCallParser())
        #expect(whole.toolCalls?.first?.function.arguments == args)

        let cut = block.index(block.startIndex, offsetBy: 40)
        let cut2 = block.index(block.startIndex, offsetBy: 75)
        let (deltas, _) = try await streamDeltas(
            [String(block[..<cut]), String(block[cut..<cut2]), String(block[cut2...])],
            mode: .auto(parallel: true), request: req, state: state)
        let streamed = deltas.flatMap { $0.toolCalls ?? [] }
        #expect(streamed.count == 1)
        #expect(streamed.first?.function?.arguments == args)
        #expect(streamed.first?.function?.arguments == whole.toolCalls?.first?.function.arguments)
    }

    @Test("The open marker is banned for tool_choice none, and only then")
    func markerBan() async throws {
        let state = try await makeState()
        let marker = try #require(state.toolCallOpenMarkerTokenId)
        #expect(marker == Int32(ByteLevelTokenizerFixture.firstAdditionalTokenId))
        let greedy = try request(#","temperature":0"#)

        let banned = try makeSamplingConfig(for: greedy, toolCallMode: .disabled, state: state)
        #expect(banned.logitBias?[marker] == -100)

        let free = try makeSamplingConfig(for: greedy, toolCallMode: .auto(parallel: true), state: state)
        #expect(free.logitBias == nil)

        let biased = try request(#","temperature":0,"logit_bias":{"\#(marker)":5}"#)
        let overridden = try makeSamplingConfig(for: biased, toolCallMode: .disabled, state: state)
        #expect(overridden.logitBias?[marker] == -100)
    }

    @Test("The usage chunk carries the request's usage with no choices")
    func usageChunkCarriesUsage() throws {
        let outcome = StreamingOutcome(
            prefixReuseTokens: 0, ttftSeconds: 0, totalSeconds: 0, genTokenCount: 5, promptTokenCount: 7,
            finishReason: "stop", systemFingerprint: "fp_x")
        let chunk = usageChunk(for: outcome, requestID: "r", created: 1, model: "m")
        let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(chunk)) as! [String: Any]
        #expect((obj["choices"] as? [Any])?.isEmpty == true)
        #expect(obj["usage"] as? [String: Int] == ["prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12])
        #expect(obj["system_fingerprint"] as? String == "fp_x")
    }

    @Test("stream_options without stream is a bad request")
    func streamOptionsNeedStream() async throws {
        let state = try await makeState()
        let req = try request(#","stream_options":{"include_usage":true}"#)
        await #expect(throws: ServerError.self) {
            try await prepareStreaming(chatRequest: req, state: state, streaming: false)
        }
    }

    @Test("A bad tool_choice is refused before any generation")
    func badToolChoiceRefused() async throws {
        let state = try await makeState()
        let req = try request(#","tool_choice":"required""#)
        await #expect(throws: ServerError.self) {
            try await prepareStreaming(chatRequest: req, state: state, streaming: false)
        }
    }
}
