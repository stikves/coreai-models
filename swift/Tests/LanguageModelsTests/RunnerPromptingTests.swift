// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

@Suite("RunnerPrompting")
struct RunnerPromptingTests {
    private static let agenticVocab: [String: Int] = [
        "<eos>": 2, "<|eom|>": 7, "<|eot|>": 8, "<|message|>": 9,
    ]

    @Test("The agentic end-of-turn token joins the additional stop tokens")
    func agenticEndOfTurnIncluded() {
        let tokenizer = MockTokenizer(vocab: Self.agenticVocab)
        #expect(RunnerPrompting.additionalStopTokenIds(tokenizerDirectory: nil, tokenizer: tokenizer) == [8])
    }

    @Test("A non-agentic vocabulary adds no stop tokens")
    func nonAgenticAddsNothing() {
        let tokenizer = MockTokenizer(vocab: ["<eos>": 2])
        #expect(RunnerPrompting.additionalStopTokenIds(tokenizerDirectory: nil, tokenizer: tokenizer).isEmpty)
    }

    @Test("The stop set is the end-of-sequence token plus the additional tokens")
    func stopSetIncludesEos() {
        let tokenizer = MockTokenizer(vocab: Self.agenticVocab)
        let additional = RunnerPrompting.additionalStopTokenIds(tokenizerDirectory: nil, tokenizer: tokenizer)
        #expect(RunnerPrompting.stopTokenIds(tokenizer: tokenizer, additional: additional) == [2, 8])
    }

    @Test("A bundle's stop tokens are its declared eos_token_ids plus the agentic end-of-turn token")
    func bundleStopTokensAddEndOfTurn() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "RunnerPromptingTests-\(UUID().uuidString)/m")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let metadata = """
            {"metadata_version": "0.2", "kind": "llm", "name": "m", "assets": {"main": "model.aimodel"},
             "language": {"tokenizer": "x/y", "vocab_size": 200, "max_context_length": 64,
                          "eos_token_ids": [2, 50]}}
            """
        try metadata.write(to: dir.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        let bundle = try LanguageModelBundle(at: dir)
        var vocab = Self.agenticVocab
        vocab["<|tool_response>"] = 50
        let tokenizer = MockTokenizer(vocab: vocab)
        #expect(RunnerPrompting.additionalStopTokenIds(bundle: bundle, tokenizer: tokenizer) == [8, 50])
    }
}

@Suite("LanguageModelBundle stop tokens")
struct BundleStopTokenTests {
    /// A bundle at a fresh temporary path with an embedded tokenizer directory whose
    /// `tokenizer_config.json` lists `specials`, and metadata declaring `eosTokenIds` (omitted when nil).
    private static func bundle(eosTokenIds: [Int]?, specials: [String]) throws -> LanguageModelBundle {
        let dir = FileManager.default.temporaryDirectory.appending(path: "BundleStopTokenTests-\(UUID().uuidString)/m")
        let tokenizerDir = dir.appending(path: "tokenizer")
        try FileManager.default.createDirectory(at: tokenizerDir, withIntermediateDirectories: true)
        try "{}".write(to: tokenizerDir.appending(path: "tokenizer.json"), atomically: true, encoding: .utf8)
        let specialJSON = try String(
            data: JSONSerialization.data(withJSONObject: ["additional_special_tokens": specials]), encoding: .utf8)!
        try specialJSON.write(
            to: tokenizerDir.appending(path: "tokenizer_config.json"), atomically: true, encoding: .utf8)
        let eos = eosTokenIds.map { ", \"eos_token_ids\": \($0)" } ?? ""
        let metadata = """
            {"metadata_version": "0.2", "kind": "llm", "name": "m", "assets": {"main": "model.aimodel"},
             "language": {"tokenizer": "x/y", "vocab_size": 200000, "max_context_length": 64,
                          "embedded_tokenizer": true\(eos)}}
            """
        try metadata.write(to: dir.appending(path: "metadata.json"), atomically: true, encoding: .utf8)
        return try LanguageModelBundle(at: dir)
    }

    @Test("Declared eos_token_ids replace the heuristic: gpt-oss stops on <|call|>, not <|end|>")
    func gptOssStopSet() throws {
        let bundle = try Self.bundle(eosTokenIds: [199999, 200002, 200012], specials: ["<|end|>", "<|call|>"])
        let tokenizer = MockTokenizer(vocab: [
            "<eos>": 2, "<|end|>": 200007, "<|call|>": 200012,
        ])
        let additional = bundle.additionalStopTokenIds(tokenizer: tokenizer)
        #expect(additional == [199999, 200002, 200012])
        let stop = tokenizer.runtimeStopTokens(additional: additional)
        #expect(stop.contains(200012))
        #expect(!stop.contains(200007))
    }

    @Test("Without eos_token_ids, the tokenizer heuristic still stops on <|end|> (Phi-like)")
    func phiHeuristicUnchanged() throws {
        let bundle = try Self.bundle(eosTokenIds: nil, specials: ["<|end|>"])
        let tokenizer = MockTokenizer(vocab: ["<eos>": 2, "<|end|>": 7])
        #expect(bundle.additionalStopTokenIds(tokenizer: tokenizer) == [7])
    }

    @Test("Qwen-like eos_token_ids stop on <|endoftext|> and <|im_end|> but not <|im_start|>")
    func qwenStopSet() throws {
        let bundle = try Self.bundle(eosTokenIds: [151643, 151645], specials: ["<|im_start|>", "<|im_end|>"])
        let tokenizer = MockTokenizer(vocab: [
            "<eos>": 2, "<|im_start|>": 151644, "<|im_end|>": 151645,
        ])
        let additional = bundle.additionalStopTokenIds(tokenizer: tokenizer)
        #expect(additional == [151643, 151645])
        let stop = tokenizer.runtimeStopTokens(additional: additional)
        #expect(!stop.contains(151644))
    }

    @Test("The main end-of-sequence token is not repeated in the declared set")
    func mainEosRemoved() throws {
        let bundle = try Self.bundle(eosTokenIds: [2, 50], specials: [])
        #expect(bundle.additionalStopTokenIds(tokenizer: MockTokenizer(vocab: ["<eos>": 2])) == [50])
    }
}
