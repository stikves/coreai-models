// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Metal

/// Checks the logit row a token is sampled from, before the sampler reads it.
///
/// A row is refused when it holds a NaN, or when all its entries are one finite value, as a row the GPU
/// never wrote holds (a failed command buffer, out of memory for example). The constant check catches rows
/// the framework wrote as constant or NaN, not a stale row left from an earlier step.
/// +inf and -inf are valid: grammar masks and logit biases use -inf, and +inf is sampled as before.
enum LogitRowFiniteness {
    /// The error for a row that must not be sampled, or nil when the row is valid. `position` is the
    /// absolute position whose logits the row holds.
    static func failure<T: BinaryFloatingPoint>(
        in row: UnsafeBufferPointer<T>, position: Int
    ) -> InferenceRuntimeError? {
        if row.contains(where: { $0.isNaN }) {
            return refuse(.nan, position: position)
        }
        if isConstant(row) {
            return refuse(.unwritten, position: position)
        }
        return nil
    }

    static func failure<T: BinaryFloatingPoint>(in row: [T], position: Int) -> InferenceRuntimeError? {
        row.withUnsafeBufferPointer { failure(in: $0, position: position) }
    }

    /// The error for the half-precision row at `byteOffset` in `logits`, the layout the GPU writes.
    static func failure(
        halfLogitsRow logits: UnsafeRawPointer, byteOffset: Int, rowLength: Int, position: Int
    ) -> InferenceRuntimeError? {
        let base = (logits + byteOffset).assumingMemoryBound(to: Float16.self)
        return failure(in: UnsafeBufferPointer(start: base, count: rowLength), position: position)
    }

    /// Wraps a GPU sampler's completion so the row it sampled from is checked before the completion runs,
    /// which the pipelined engine needs, since the logits ring reuses the row once the completion releases
    /// its slot. A refused row reaches `completion` as its error. A sampler error passes through unchanged,
    /// and so does a recorded GPU error: its failed command buffer left the row unwritten, so it is the
    /// better report.
    static func guardingSampledRow(
        _ completion: @escaping (Int32, Error?) -> Void,
        logits: MTLBuffer,
        byteOffset: Int,
        rowLength: Int,
        position: Int,
        gpuErrors: GPUErrorHolder? = nil
    ) -> (Int32, Error?) -> Void {
        { token, error in
            if error == nil, gpuErrors?.error == nil,
                let refusal = failure(
                    halfLogitsRow: UnsafeRawPointer(logits.contents()), byteOffset: byteOffset,
                    rowLength: rowLength, position: position)
            {
                completion(token, refusal)
                return
            }
            completion(token, error)
        }
    }

    /// Two or more entries that are all one finite value. +0 and -0 are one value; an all +inf or all -inf
    /// row is not constant.
    private static func isConstant<T: BinaryFloatingPoint>(_ row: UnsafeBufferPointer<T>) -> Bool {
        guard row.count > 1, let first = row.first, first.isFinite else { return false }
        return row.allSatisfy { $0 == first }
    }

    private static func refuse(_ reason: InvalidLogitsReason, position: Int) -> InferenceRuntimeError {
        CLILogger.log(
            "invalid logits at position \(position) (\(reason)); stopping the request", component: "NonFinite")
        return .invalidLogits(position: position, reason: reason)
    }
}
