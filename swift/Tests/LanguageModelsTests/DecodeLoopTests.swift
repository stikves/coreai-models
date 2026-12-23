// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAILanguageModels

/// Covers the decode loop the sequential and static-shape engines share: the generation-length
/// clamp, next-token selection, and the per-engine sampling policy.
@Suite("DecodeLoop")
struct DecodeLoopTests {
    @Test("clampMaxTokens: forced replays its own count, else clamps the request to remaining context")
    func clampMaxTokens() {
        // Forced continuation ignores the request and the context budget.
        #expect(
            DecodeLoop.clampMaxTokens(
                requested: 999, forcedCount: 5, inputCount: 100, maxContextLength: 128) == 5)
        // No request ("unbounded") clamps to the context left after the prompt.
        #expect(
            DecodeLoop.clampMaxTokens(
                requested: nil, forcedCount: nil, inputCount: 100, maxContextLength: 128) == 28)
        // A request smaller than the remaining context is honored as-is.
        #expect(
            DecodeLoop.clampMaxTokens(
                requested: 10, forcedCount: nil, inputCount: 100, maxContextLength: 128) == 10)
    }

    @Test("nextToken: replays the forced token, else returns the sampler's greedy argmax")
    func nextToken() {
        let logits: [LogitsScalarType] = [0.1, 0.2, 0.9, 0.3]
        // Forced continuation replays the token at `step`, ignoring the logits.
        #expect(
            DecodeLoop.nextToken(
                fromLogits: logits, forced: [7, 42], step: 1,
                sampling: SamplingConfiguration(temperature: 0), tokenHistory: []) == 42)
        // No forced tokens: greedy sampling (temperature 0) picks the argmax.
        #expect(
            DecodeLoop.nextToken(
                fromLogits: logits, forced: nil, step: 0,
                sampling: SamplingConfiguration(temperature: 0), tokenHistory: []) == 2)
    }

    @Test("a soft-cap policy caps the returned logits and samples from the capped values")
    func softcapPolicy() async throws {
        let raw: [LogitsScalarType] = [1, 30, 20]
        let cap = 10.0
        var loop = DecodeLoop(
            input: [5],
            samplingConfiguration: SamplingConfiguration(temperature: 0),
            samplingPolicy: SamplingPolicy(logitSoftcap: cap, normalizesSampling: false),
            inferenceOptions: InferenceOptions(maxTokens: 1, logits: .lastPosition),
            maxContextLength: 16,
            stopReasonStore: StopReasonStore(),
            generationToken: GenerationToken(),
            onInvalidRow: {},
            release: {}
        )
        let output = try #require(try await loop.decodeStep { _ in raw })
        var capped = raw
        LogitSoftcapProcessor.apply(to: &capped, cap: Float(cap))
        #expect(output.logits == capped)
        #expect(output.tokenId == 1)
    }

    /// The order in which a run's reset hook and token release were called.
    private final class Events: @unchecked Sendable {
        var log: [String] = []
    }

    /// Runs `steps` decode steps over a `vocab`-wide model whose row at `nanStep` is poisoned: a NaN, or
    /// all `poison` (as a failed GPU step leaves it). Returns the steps that completed and the error that
    /// stopped the loop, if any. `events` records the reset hook and the release.
    private static func runSteps(
        steps: Int, nanStep: Int, vocab: Int, forced: [Int32]?, poison: LogitsScalarType = .nan,
        events: Events = Events()
    ) async -> (completed: [InferenceOutput], error: Error?) {
        var loop = DecodeLoop(
            input: [3],
            samplingConfiguration: SamplingConfiguration(temperature: 0),
            samplingPolicy: SamplingPolicy(logitSoftcap: nil, normalizesSampling: false),
            inferenceOptions: InferenceOptions(
                maxTokens: steps, logits: .allPositions, forcedContinuation: forced),
            maxContextLength: 8_192,
            stopReasonStore: StopReasonStore(),
            generationToken: GenerationToken(),
            onInvalidRow: { events.log.append("reset") },
            release: { events.log.append("release") }
        )
        var completed: [InferenceOutput] = []
        do {
            while loop.shouldContinue() {
                // The row for step s is computed from the s + 1 tokens seen so far.
                guard
                    let output = try await loop.decodeStep(forward: { inputs in
                        var row = [LogitsScalarType](repeating: 0, count: vocab)
                        row[1] = 1
                        if inputs.count == nanStep + 1 {
                            if poison.isNaN {
                                row[0] = poison
                            } else {
                                row = [LogitsScalarType](repeating: poison, count: vocab)
                            }
                        }
                        return row
                    })
                else { break }
                completed.append(output)
            }
            return (completed, nil)
        } catch {
            return (completed, error)
        }
    }

    @Test(
        "a forced NaN row at a long-context position is scored, not sampled; a sampled one stops the loop")
    func forcedNaNRowIsScored() async throws {
        // 2,500 steps: the NaN row is past the first 2,048, in the middle of a long run.
        let steps = 2_500
        let nanStep = 2_100
        let vocab = 8
        let forced = (0..<steps).map { Int32($0 % vocab) }

        // Forced: every step completes and hands its row back, the NaN one included, with the forced token.
        let scoredEvents = Events()
        let scored = await Self.runSteps(
            steps: steps, nanStep: nanStep, vocab: vocab, forced: forced, events: scoredEvents)
        #expect(scored.error == nil)
        #expect(scoredEvents.log == ["release"])  // the run ends at maxTokens; no reset
        #expect(scored.completed.count == steps)
        #expect(scored.completed.map(\.tokenId) == forced)
        let nanRow = try #require(scored.completed[nanStep].logits)
        #expect(nanRow[0].isNaN)
        let rowsWithNaN = scored.completed.indices.filter { index in
            scored.completed[index].logits?.contains(where: \.isNaN) == true
        }
        #expect(rowsWithNaN == [nanStep])

        // Sampled: the same row stops the loop at its position, and no token is chosen from it.
        let sampledEvents = Events()
        let sampled = await Self.runSteps(
            steps: steps, nanStep: nanStep, vocab: vocab, forced: nil, events: sampledEvents)
        #expect(sampled.completed.count == nanStep)
        // The engine's reset runs before the release, while the engine is still held.
        #expect(sampledEvents.log == ["reset", "release"])
        if case .some(InferenceRuntimeError.invalidLogits(let position, let reason)) = sampled.error {
            #expect(position == nanStep)
            #expect(reason == .nan)
        } else {
            Issue.record("the sampled NaN row did not stop the loop: \(String(describing: sampled.error))")
        }
    }

    @Test("a sampled zero row (a failed GPU step) stops the loop as unwritten; a forced one is scored")
    func zeroRowStopsTheLoop() async throws {
        let steps = 2_500
        let zeroStep = 2_100
        let vocab = 8
        let zeroEvents = Events()
        let sampled = await Self.runSteps(
            steps: steps, nanStep: zeroStep, vocab: vocab, forced: nil, poison: 0, events: zeroEvents)
        #expect(sampled.completed.count == zeroStep)
        #expect(zeroEvents.log == ["reset", "release"])
        if case .some(InferenceRuntimeError.invalidLogits(let position, let reason)) = sampled.error {
            #expect(position == zeroStep)
            #expect(reason == .unwritten)
        } else {
            Issue.record("the sampled zero row did not stop the loop: \(String(describing: sampled.error))")
        }
        // A forced row is handed back for scoring.
        let forced = (0..<steps).map { Int32($0 % vocab) }
        let scored = await Self.runSteps(steps: steps, nanStep: zeroStep, vocab: vocab, forced: forced, poison: 0)
        #expect(scored.error == nil)
        #expect(scored.completed.count == steps)
    }

    @Test("a run whose rows are all valid never calls the reset hook")
    func validRowsDoNotReset() async {
        let events = Events()
        let run = await Self.runSteps(steps: 50, nanStep: 99, vocab: 8, forced: nil, events: events)
        #expect(run.error == nil)
        #expect(run.completed.count == 50)
        #expect(events.log == ["release"])
    }
}
