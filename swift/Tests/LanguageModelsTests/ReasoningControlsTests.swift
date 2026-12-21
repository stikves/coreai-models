// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CoreAILanguageModels
import Foundation
import TestUtilities
import Testing
import Tokenizers

@Suite("Reasoning controls found by rendering the chat template")
struct ReasoningControlsTests {
    private static let messages = "{% for m in messages %}{{ m.content }}{% endfor %}"

    private func controls(_ template: String) async throws -> ReasoningControls {
        let directory = try ByteLevelTokenizerFixture.directory(chatTemplate: template)
        defer { try? FileManager.default.removeItem(at: directory) }
        return ReasoningControls.detect(using: try await AutoTokenizer.from(modelFolder: directory))
    }

    @Test("enable_thinking turns reasoning off (Qwen3)")
    func offSwitch() async throws {
        let template =
            Self.messages + "{% if enable_thinking is defined and not enable_thinking %}<think></think>{% endif %}"
        let found = try await controls(template)
        #expect(found == ReasoningControls(canTurnOff: true, hasLevels: false))
        #expect(found.applied(to: "none").effort == "none")
        #expect(found.applied(to: "none").warning == nil)
    }

    @Test("reasoning_strength with a default and no off level (Muse Glimmer 30B)")
    func strengthOnly() async throws {
        let template = """
            {%- set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' -%}
            Reasoning strength: {{ rs }}.
            """ + Self.messages
        let found = try await controls(template)
        #expect(found == ReasoningControls(canTurnOff: false, hasLevels: true))
        #expect(found.applied(to: "none").effort == "low")
        #expect(found.applied(to: " None ").effort == "low")
        #expect(found.applied(to: "high").effort == "high")
        #expect(found.applied(to: nil).effort == nil)
        #expect(
            found.applied(to: "none").warning
                == "reasoning_effort none: this model's chat template cannot turn reasoning off; using low")
    }

    @Test("reasoning_effort that raises for an unknown level (Muse Glimmer 1.5)")
    func effortRaisesOnNone() async throws {
        let template = """
            {%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
            {%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
            {%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
            {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}
            {%- endif -%}
            Reasoning strength: {{ reasoning_effort_map[reasoning_effort] }}.
            """ + Self.messages
        let found = try await controls(template)
        #expect(found == ReasoningControls(canTurnOff: false, hasLevels: true))
        #expect(found.applied(to: "none").effort == "low")
    }

    @Test("A template that ignores both keeps none as it is")
    func neither() async throws {
        let found = try await controls(Self.messages)
        #expect(found == ReasoningControls(canTurnOff: false, hasLevels: false))
        #expect(found.applied(to: "none").effort == "none")
    }
}
