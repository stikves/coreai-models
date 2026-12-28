// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Foundation
import Hummingbird
import TestUtilities
import Testing
import Tokenizers

@testable import llm_server

/// An engine whose first token comes after `firstTokenDelay`, and that counts the tokens it hands out.
final class DelayedFirstTokenEngine: InferenceEngine, @unchecked Sendable {
    struct Config: Codable, InferenceConfiguration {
        var maxContextLength: Int
    }

    struct Output: InferenceOutputSequence {
        typealias Element = InferenceOutput
        typealias Failure = any Error
        let tokens: [Int32]
        let firstTokenDelay: Duration
        let handedOut: Counter

        var stopReason: StopReason? { .eos }
        func setStopReason(_ reason: StopReason) {}

        struct Iterator: AsyncIteratorProtocol {
            var remaining: ArraySlice<Int32>
            let firstTokenDelay: Duration
            let handedOut: Counter
            var started = false
            mutating func next() async throws -> InferenceOutput? {
                if !started {
                    started = true
                    try await Task.sleep(for: firstTokenDelay)
                }
                guard let id = remaining.popFirst() else { return nil }
                handedOut.increment()
                return InferenceOutput(tokenId: id)
            }
        }
        func makeAsyncIterator() -> Iterator {
            Iterator(remaining: tokens[...], firstTokenDelay: firstTokenDelay, handedOut: handedOut)
        }
    }

    final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func increment() {
            lock.lock()
            count += 1
            lock.unlock()
        }
        var value: Int {
            lock.lock()
            defer { lock.unlock() }
            return count
        }
    }

    let config = Config(maxContextLength: 4096)
    let firstTokenDelay: Duration
    let handedOut = Counter()

    init(firstTokenDelay: Duration) {
        self.firstTokenDelay = firstTokenDelay
    }

    func generate(
        with input: [TokenId], samplingConfiguration: SamplingConfiguration, inferenceOptions: InferenceOptions
    ) async throws -> Output {
        Output(tokens: [72, 105, 33], firstTokenDelay: firstTokenDelay, handedOut: handedOut)
    }

    func reset(to tokenIndex: Int) async throws {}
}

/// Collects the frames a streamed reply writes. With `failsOnKeepAlive`, a keep-alive write throws, as a
/// write to a client that hung up does.
final class FrameWriter: ResponseBodyWriter, @unchecked Sendable {
    struct Hangup: Error {}

    private(set) var frames: [String] = []
    let failsOnKeepAlive: Bool
    /// Sleeps before each data frame, as a slow client does.
    let slowDataFrames: Duration?
    /// Called with each frame before it is recorded.
    let observe: (@Sendable (String) -> Void)?

    init(
        failsOnKeepAlive: Bool = false, slowDataFrames: Duration? = nil,
        observe: (@Sendable (String) -> Void)? = nil
    ) {
        self.failsOnKeepAlive = failsOnKeepAlive
        self.slowDataFrames = slowDataFrames
        self.observe = observe
    }

    func write(_ buffer: ByteBuffer) async throws {
        let text = String(decoding: buffer.readableBytesView, as: UTF8.self)
        if failsOnKeepAlive, text.hasPrefix(": keep-alive") { throw Hangup() }
        if let slowDataFrames, text.hasPrefix("data:") { try await Task.sleep(for: slowDataFrames) }
        observe?(text)
        frames.append(text)
    }

    func finish(_ trailingHeaders: HTTPFields?) async throws {}

    /// The data frames with the request id and timestamp dropped and the keys sorted, so two streams of the
    /// same reply compare equal.
    var dataFrames: [String] {
        frames.filter { $0.hasPrefix("data:") }.map { frame in
            var json = frame.dropFirst("data: ".count).trimmingCharacters(in: .whitespacesAndNewlines)
            guard json != "[DONE]",
                let object = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
            else { return json }
            var kept = object
            kept["id"] = nil
            kept["created"] = nil
            let data = try! JSONSerialization.data(withJSONObject: kept, options: [.sortedKeys])
            json = String(decoding: data, as: UTF8.self)
            return json
        }
    }
    var keepAliveFrames: [String] { frames.filter { $0.hasPrefix(": keep-alive") } }
}

@Suite("SSE keep-alive", .timeLimit(.minutes(1)))
struct SSEKeepAliveTests {
    static let request = #"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":8}"#

    static func makeState(
        engine: DelayedFirstTokenEngine, keepAlive: Duration?
    ) async throws -> (ServerState, URL) {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: ImageInputTests.textTemplate)
        var config = ServerConfig(
            modelName: "stub", defaultMaxTokens: 8, defaultTemperature: 0, defaultTopP: nil, defaultTopK: nil,
            defaultMinP: nil, defaultReasoningEffort: nil, supportsLogprobs: false, maxContextLength: 4096,
            vocabSize: nil, additionalEosTokenIds: [], maxQueueDepth: 1)
        config.sseKeepAlive = keepAlive
        let state = ServerState(
            engine: engine, tokenizer: try await AutoTokenizer.from(modelFolder: directory), config: config)
        return (state, directory)
    }

    static func stream(
        engine: DelayedFirstTokenEngine, keepAlive: Duration?, writer: FrameWriter
    ) async throws -> FrameWriter {
        let (state, directory) = try await makeState(engine: engine, keepAlive: keepAlive)
        defer { try? FileManager.default.removeItem(at: directory) }
        let chatRequest = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(request.utf8))
        let response = try await handleChatCompletion(chatRequest, state: state)
        _ = try? await response.body.write(writer)
        return writer
    }

    @Test("Keep-alive off writes no comment, and a fast reply's data frames are the same with it on")
    func offIsTodaysBytes() async throws {
        let off = try await Self.stream(
            engine: DelayedFirstTokenEngine(firstTokenDelay: .zero), keepAlive: nil, writer: FrameWriter())
        #expect(off.keepAliveFrames.isEmpty)
        let on = try await Self.stream(
            engine: DelayedFirstTokenEngine(firstTokenDelay: .zero), keepAlive: .milliseconds(20),
            writer: FrameWriter())
        #expect(on.dataFrames == off.dataFrames)
        #expect(off.dataFrames.last == "[DONE]")
    }

    @Test("A first token that comes after three intervals gives comment frames, then the same data frames")
    func firstTokenWait() async throws {
        let baseline = try await Self.stream(
            engine: DelayedFirstTokenEngine(firstTokenDelay: .zero), keepAlive: nil, writer: FrameWriter())
        let delayed = try await Self.stream(
            engine: DelayedFirstTokenEngine(firstTokenDelay: .milliseconds(120)), keepAlive: .milliseconds(30),
            writer: FrameWriter())
        #expect(delayed.keepAliveFrames.count >= 2)
        #expect(delayed.dataFrames == baseline.dataFrames)
    }

    @Test("A slow client does not let decoding run ahead: tokens produced never exceed data frames written")
    func noReadAhead() async throws {
        let engine = DelayedFirstTokenEngine(firstTokenDelay: .zero)
        let dataFrames = DelayedFirstTokenEngine.Counter()
        let violations = DelayedFirstTokenEngine.Counter()
        let writer = FrameWriter(
            slowDataFrames: .milliseconds(20),
            observe: { text in
                guard text.hasPrefix("data:") else { return }
                dataFrames.increment()
                // Frame k carries at most token k-1 (the role frame is k = 1), so the engine may be at most one
                // token ahead of what the client has been sent.
                if engine.handedOut.value > dataFrames.value { violations.increment() }
            })
        let (state, directory) = try await Self.makeState(engine: engine, keepAlive: .milliseconds(20))
        defer { try? FileManager.default.removeItem(at: directory) }
        let chatRequest = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.request.utf8))
        let response = try await handleChatCompletion(chatRequest, state: state)
        _ = try? await response.body.write(writer)
        #expect(violations.value == 0)
        #expect(engine.handedOut.value == 3)
    }

    @Test("A reply ends at once even with a long keep-alive interval, so no timer outlives it")
    func finishesWithoutWaitingForTimer() async throws {
        let engine = DelayedFirstTokenEngine(firstTokenDelay: .zero)
        let writer = FrameWriter()
        let start = ContinuousClock.now
        let (state, directory) = try await Self.makeState(engine: engine, keepAlive: .seconds(60))
        defer { try? FileManager.default.removeItem(at: directory) }
        let chatRequest = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(Self.request.utf8))
        let response = try await handleChatCompletion(chatRequest, state: state)
        _ = try? await response.body.write(writer)
        #expect(ContinuousClock.now - start < .seconds(2))
        #expect(writer.dataFrames.last == "[DONE]")
    }

    @Test("A client that hangs up during prefill ends the stream, and no token is decoded")
    func hangUpDuringPrefill() async throws {
        let engine = DelayedFirstTokenEngine(firstTokenDelay: .seconds(30))
        let writer = try await Self.stream(
            engine: engine, keepAlive: .milliseconds(20), writer: FrameWriter(failsOnKeepAlive: true))
        #expect(writer.keepAliveFrames.isEmpty)
        #expect(engine.handedOut.value == 0)
    }
}
