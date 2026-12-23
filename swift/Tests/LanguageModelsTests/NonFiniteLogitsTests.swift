// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Metal
import TestUtilities
import Testing

@testable import CoreAILanguageModels

/// The logits row check: a row a token would be sampled from is refused when it holds a NaN, or when it is
/// one value everywhere (a row the GPU never wrote). +inf and -inf are valid.
@Suite("Invalid logits row check")
struct NonFiniteLogitsTests {
    static let vocab = 248_320

    /// The reason a failure refuses a row, or nil for any other outcome.
    static func reason(_ failure: InferenceRuntimeError?) -> InvalidLogitsReason? {
        if case .some(.invalidLogits(_, let reason)) = failure { return reason }
        return nil
    }

    @Test("A finite row is valid; +inf and -inf entries are not refused")
    func finiteRowsAreValid() {
        var row = [Float16](repeating: -1, count: Self.vocab)
        row[7] = 3
        row[100] = -.infinity
        row[200] = .infinity
        #expect(LogitRowFiniteness.failure(in: row, position: 0) == nil)
    }

    @Test("A NaN at the first or last entry of a full-vocabulary row refuses the row", arguments: [0, Self.vocab - 1])
    func nanRowIsRefused(index: Int) {
        var row = [Float16](repeating: 0, count: Self.vocab)
        row[index] = .nan
        let failure = LogitRowFiniteness.failure(in: row, position: 9)
        #expect(Self.reason(failure) == .nan)
        if case .some(.invalidLogits(let position, _)) = failure {
            #expect(position == 9)
        }
    }

    @Test(
        "A constant finite row is refused as unwritten, at any value; one differing entry makes it valid",
        arguments: [Float16(0), Float16(-0.0), Float16(1), Float16(-7.5), Float16(65504)])
    func constantRowIsRefused(value: Float16) {
        var row = [Float16](repeating: value, count: Self.vocab)
        let failure = LogitRowFiniteness.failure(in: row, position: 9)
        #expect(Self.reason(failure) == .unwritten)
        #expect(failure?.errorDescription?.contains("out of memory") == true)
        row[Self.vocab - 1] = value == 0 ? 1 : 0
        #expect(LogitRowFiniteness.failure(in: row, position: 9) == nil)
    }

    @Test("Mixed +0 and -0 is a constant row; all +inf, all -inf and one-entry rows are valid")
    func constantRowEdges() {
        let zeros = (0..<64).map { $0 % 2 == 0 ? Float16(0) : Float16(-0.0) }
        #expect(Self.reason(LogitRowFiniteness.failure(in: zeros, position: 0)) == .unwritten)
        for row in [[Float16](repeating: .infinity, count: 64), [Float16](repeating: -.infinity, count: 64), [3]] {
            #expect(LogitRowFiniteness.failure(in: row, position: 0) == nil)
        }
    }

    @Test(
        "Half-precision rows are checked at their byte offset: a NaN row and a zero row are refused, a finite one is not"
    )
    func halfPrecisionRowAtOffset() {
        let vocab = 8
        let rows = 2_100
        // Written rows hold 0, 1, ..., vocab - 1, so no row is constant.
        var values = (0..<(vocab * rows)).map { Float16($0 % vocab) }
        values[vocab * 1_500 + 3] = .nan
        func failure(_ bytes: UnsafeRawPointer, row: Int) -> InferenceRuntimeError? {
            LogitRowFiniteness.failure(
                halfLogitsRow: bytes, byteOffset: row * vocab * MemoryLayout<UInt16>.size, rowLength: vocab,
                position: row)
        }
        values.withUnsafeBytes { bytes in
            #expect(failure(bytes.baseAddress!, row: rows - 1) == nil)
            #expect(Self.reason(failure(bytes.baseAddress!, row: 1_500)) == .nan)
        }
        for i in (vocab * 700)..<(vocab * 701) { values[i] = 0 }
        values.withUnsafeBytes { bytes in
            #expect(Self.reason(failure(bytes.baseAddress!, row: 700)) == .unwritten)
        }
    }

    // MARK: - GPU paths

    /// Records what a wrapped sampler completion delivered to its caller.
    private final class CompletionRecord: @unchecked Sendable {
        var calls = 0
        var token: Int32?
        var error: Error?
    }

    @Test(
        "A constrained step checks the row it samples from, the last of a long slice; an earlier NaN row is not sampled",
        .enabled(if: !CIEnvironment.isVM))
    func constrainedStepChecksSampledRow() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let vocab = 16
        let queryLength = 2_100  // long T: the sampled row sits past the first 2,048 rows
        let logits = try #require(
            device.makeBuffer(length: queryLength * vocab * MemoryLayout<UInt16>.size, options: .storageModeShared))
        let rows = logits.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<(queryLength * vocab) { rows[i] = Float16(i % vocab) }
        let lastRowOffset = (queryLength - 1) * vocab * MemoryLayout<UInt16>.size

        func deliver(token: Int32, error: Error? = nil) -> CompletionRecord {
            let record = CompletionRecord()
            let wrapped = LogitRowFiniteness.guardingSampledRow(
                { token, error in
                    record.calls += 1
                    record.token = token
                    record.error = error
                },
                logits: logits, byteOffset: lastRowOffset, rowLength: vocab, position: 2_099)
            wrapped(token, error)
            return record
        }

        // A NaN in an earlier row is not the sampled row: the step completes with the token.
        rows[3 * vocab + 2] = .nan
        let earlier = deliver(token: 5)
        #expect(earlier.calls == 1)
        #expect(earlier.error == nil)
        #expect(earlier.token == 5)

        // A NaN in the sampled (last) row stops the step, whatever token the sampler gave.
        rows[(queryLength - 1) * vocab + 7] = .nan
        let sampled = deliver(token: 0)
        #expect(sampled.calls == 1)
        #expect(Self.reason(sampled.error as? InferenceRuntimeError) == .nan)

        // A zero sampled row (the GPU step failed) stops the step as unwritten.
        for i in ((queryLength - 1) * vocab)..<(queryLength * vocab) { rows[i] = 0 }
        let unwritten = deliver(token: 0)
        #expect(Self.reason(unwritten.error as? InferenceRuntimeError) == .unwritten)
        for i in ((queryLength - 1) * vocab)..<(queryLength * vocab) { rows[i] = Float16(i % vocab) }

        // A sampler's own error passes through unchanged, and the row is not consulted.
        let passing = deliver(token: 0, error: InferenceRuntimeError.invalidState("sampler failed"))
        #expect(passing.calls == 1)
        if case .some(InferenceRuntimeError.invalidState) = passing.error {
        } else {
            Issue.record("a sampler error was replaced: \(String(describing: passing.error))")
        }
    }

    @Test(
        "The pipelined completion refuses a zero row, unless a GPU error is recorded: the caller then yields that error",
        .enabled(if: !CIEnvironment.isVM))
    func pipelinedCompletionCheck() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let logits = try #require(device.makeBuffer(length: Self.vocab * 2, options: .storageModeShared))
        logits.contents().initializeMemory(as: UInt8.self, repeating: 0, count: Self.vocab * 2)

        func deliver(gpuErrors: GPUErrorHolder?) -> CompletionRecord {
            let record = CompletionRecord()
            let wrapped = LogitRowFiniteness.guardingSampledRow(
                { token, error in
                    record.calls += 1
                    record.error = error
                },
                logits: logits, byteOffset: 0, rowLength: Self.vocab, position: 42, gpuErrors: gpuErrors)
            wrapped(0, nil)
            return record
        }

        let refused = deliver(gpuErrors: GPUErrorHolder())
        #expect(Self.reason(refused.error as? InferenceRuntimeError) == .unwritten)

        // A recorded GPU error explains the zero row: the check is skipped, and the caller yields the GPU error.
        let holder = GPUErrorHolder()
        holder.record(InferenceRuntimeError.genericError("command buffer failed"))
        let explained = deliver(gpuErrors: holder)
        #expect(explained.calls == 1)
        #expect(explained.error == nil)
    }

    @Test(
        "GPU argmax on an all-NaN row returns an in-vocabulary id, and the row check refuses the row",
        .enabled(if: !CIEnvironment.isVM))
    func gpuArgmaxNonFiniteRow() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let sampler = try MPSGraphArgmaxSampler(device: device, vocabSize: Self.vocab)
        let logits = try #require(device.makeBuffer(length: Self.vocab * 2, options: .storageModeShared))
        let output = try #require(device.makeBuffer(length: 64, options: .storageModeShared))
        let queue = try #require(device.makeCommandQueue())
        let row = logits.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<Self.vocab { row[i] = .nan }

        await withCheckedContinuation { continuation in
            try! sampler.encode(
                to: queue, logitsBuffer: logits, logitsOffset: 0, outputBuffer: output, outputOffset: 0,
                completion: { _, _ in continuation.resume() })
        }

        // The id is clamped, so a -1 can never be fed back as the next input.
        let token = output.contents().assumingMemoryBound(to: Int32.self).pointee
        #expect((0..<Int32(Self.vocab)).contains(token), "argmax of a non-finite row is \(token)")
        let failure = LogitRowFiniteness.failure(
            halfLogitsRow: UnsafeRawPointer(logits.contents()), byteOffset: 0, rowLength: Self.vocab, position: 42)
        #expect(Self.reason(failure) == .nan)
    }

    @Test("GPU argmax on a finite row passes the row check and returns the peak", .enabled(if: !CIEnvironment.isVM))
    func gpuArgmaxFiniteRow() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let sampler = try MPSGraphArgmaxSampler(device: device, vocabSize: Self.vocab)
        let logits = try #require(device.makeBuffer(length: Self.vocab * 2, options: .storageModeShared))
        let output = try #require(device.makeBuffer(length: 64, options: .storageModeShared))
        let queue = try #require(device.makeCommandQueue())
        let row = logits.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<Self.vocab { row[i] = -2 }
        row[Self.vocab - 1] = 5

        await withCheckedContinuation { continuation in
            try! sampler.encode(
                to: queue, logitsBuffer: logits, logitsOffset: 0, outputBuffer: output, outputOffset: 0,
                completion: { _, _ in continuation.resume() })
        }

        let token = output.contents().assumingMemoryBound(to: Int32.self).pointee
        #expect(token == Int32(Self.vocab - 1))
        #expect(
            LogitRowFiniteness.failure(
                halfLogitsRow: UnsafeRawPointer(logits.contents()), byteOffset: 0, rowLength: Self.vocab,
                position: 42) == nil)
    }
}
