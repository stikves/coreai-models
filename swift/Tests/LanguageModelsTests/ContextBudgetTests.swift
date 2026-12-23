// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAILanguageModels

@Suite("ContextBudget")
struct ContextBudgetTests {
    @Test("A prompt and its tokens to generate that exactly fill the context are accepted")
    func fitsAtTheBoundary() {
        #expect(ContextBudget.problem(promptTokens: 1000, maxTokens: 24, contextLength: 1024) == nil)
        #expect(ContextBudget.problem(promptTokens: 1024, maxTokens: 0, contextLength: 1024) == nil)
    }

    @Test("A prompt and tokens to generate past the context are rejected with all three sizes")
    func refusesPastTheContext() throws {
        let cases: [(prompt: Int, maxTokens: Int, context: Int)] = [
            (1024, 128, 1024), (1000, 25, 1024), (16384, 1, 16384), (16390, 1, 16384),
        ]
        for (prompt, maxTokens, context) in cases {
            let message = try #require(
                ContextBudget.problem(promptTokens: prompt, maxTokens: maxTokens, contextLength: context))
            #expect(message.contains("\(prompt)"))
            #expect(message.contains("\(maxTokens)"))
            #expect(message.contains("\(context)"))
        }
    }
}
