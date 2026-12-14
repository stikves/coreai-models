// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILMCommon
import CoreAILanguageModels
import Testing

@testable import llm_server

@Suite("Chat error status")
struct ChatErrorStatusTests {
    @Test("An engine's refusal of the request's options is a 400")
    func engineRefusalIsBadRequest() {
        let refusals: [InferenceRuntimeError] = [
            .requestRefused("Seeded/reproducible generation is not supported on the GPU pipelined engine")
        ]
        for error in refusals {
            let mapped = badRequestIfRefused(error)
            #expect((mapped as? ServerError)?.isBadRequest == true)
            #expect(chatErrorStatus(mapped) == .badRequest)
        }
    }

    @Test("A refusal from the preflight (a zero-size image) is a 400 without the decode-start mapping")
    func preflightRefusalIsBadRequest() {
        let error = InferenceRuntimeError.requestRefused("encodeImage: source image has zero width or height")
        #expect(chatErrorStatus(error) == .badRequest)
    }

    @Test("Internal and configuration faults stay 500, even when they name an option")
    func engineFaultsAreInternalServerError() {
        let faults: [InferenceRuntimeError] = [
            .invalidArgument("The 'bnns' sampler backend is not supported on the GPU pipelined engine"),
            .invalidArgument("Cannot determine vocabulary size from tokenizer."),
            .invalidState("return_token_ids: the decoding strategy recorded no token IDs"),
            .unsupportedDecoderOption("ConstrainedGenerator cannot record token IDs"),
        ]
        for error in faults {
            let mapped = badRequestIfRefused(error)
            #expect(mapped is InferenceRuntimeError)
            #expect(chatErrorStatus(mapped) == .internalServerError)
        }
    }

    @Test("Other engine errors pass through unchanged")
    func othersPassThrough() {
        let full = badRequestIfRefused(InferenceRuntimeError.queueFull(depth: 2))
        #expect(full is InferenceRuntimeError)
        #expect(chatErrorStatus(full) == .tooManyRequests)
        #expect(chatErrorStatus(badRequestIfRefused(InferenceRuntimeError.invalidState("x"))) == .internalServerError)
    }

    @Test("Server errors: a bad request is 400, anything else is 500")
    func serverErrors() {
        #expect(chatErrorStatus(ServerError.badRequest("x")) == .badRequest)
        #expect(chatErrorStatus(ServerError.queueFull(depth: 1)) == .internalServerError)
    }
}
