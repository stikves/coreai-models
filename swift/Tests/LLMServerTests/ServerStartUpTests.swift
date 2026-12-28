// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import Foundation
import Testing

@testable import llm_server

/// Covers how `llm-server` starts: the engine and tokenizer load together, and the engine warms at
/// the default query length that covers the prefill graph.
@Suite("LLMServer start-up")
struct ServerStartUpTests {
    /// Records what the start-up order did, across the tasks that load the engine and the tokenizer.
    private final class Probe: @unchecked Sendable {
        private let lock = NSLock()
        private var tokenizerStarted = false
        private var tokenizerStartedWhileEngineLoading = false

        func markTokenizerStarted() { lock.withLock { tokenizerStarted = true } }
        var isTokenizerStarted: Bool { lock.withLock { tokenizerStarted } }
        func recordEngineLoad() { lock.withLock { tokenizerStartedWhileEngineLoading = tokenizerStarted } }
        var sawTokenizerWhileEngineLoading: Bool { lock.withLock { tokenizerStartedWhileEngineLoading } }
    }

    @Test("The tokenizer loads while the engine is still loading, not after it")
    func tokenizerDoesNotWaitForEngine() async throws {
        let probe = Probe()
        let engine = ScriptedEngine()
        let (_, tokenizer) = try await LLMServer.loadEngineAndTokenizer(
            createEngine: {
                // Give a concurrent tokenizer load time to start; a serial load never starts it here.
                var waited = 0
                while !probe.isTokenizerStarted, waited < 200 {
                    try await Task.sleep(for: .milliseconds(10))
                    waited += 1
                }
                probe.recordEngineLoad()
                return engine
            },
            loadTokenizer: {
                probe.markTokenizerStarted()
                return 7
            },
            sampling: .greedy)

        #expect(probe.sawTokenizerWhileEngineLoading)
        #expect(tokenizer == 7)
    }

    @Test("The engine warms at query length 0, which covers the prefill graph, once")
    func warmsAtDefaultQueryLength() async throws {
        let engine = ScriptedEngine()
        _ = try await LLMServer.loadEngineAndTokenizer(
            createEngine: { engine },
            loadTokenizer: { () }, sampling: .greedy)

        #expect(engine.warmupQueryLengths == [0])
    }
}
