// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Foundation
import Tokenizers

/// How a chat template controls reasoning, found by rendering a one-message conversation with each
/// reasoning variable set two ways.
///
/// Some templates turn reasoning off with `enable_thinking` (Qwen3). Others take only a level, with no
/// off value: Muse Glimmer 30B reads `reasoning_strength`, Muse Glimmer 1.5 reads `reasoning_effort`
/// and raises for any value but low, medium, high and xhigh. For those, `none` becomes the lowest level.
public struct ReasoningControls: Sendable, Equatable {
    /// `enable_thinking: false` renders a different prompt than `true`.
    public let canTurnOff: Bool
    /// A low and a high level (`reasoning_effort` and `reasoning_strength`) render different prompts.
    public let hasLevels: Bool

    /// The level that stands in for `none` on a template with levels and no off switch.
    public static let lowestLevel = "low"

    public init(canTurnOff: Bool, hasLevels: Bool) {
        self.canTurnOff = canTurnOff
        self.hasLevels = hasLevels
    }

    /// The level used instead of `none`, or nil when the template takes `none` as it is.
    public var levelForNone: String? {
        hasLevels && !canTurnOff ? Self.lowestLevel : nil
    }

    /// Renders a probe conversation with each setting. A render that fails counts as "no effect" for
    /// levels and as "can turn off" for `enable_thinking`, so a template the probe cannot render keeps
    /// today's handling of `none`.
    public static func detect(using tokenizer: any Tokenizer) -> ReasoningControls {
        let probe: [Message] = [["role": "user", "content": "Hi"]]
        func render(_ context: [String: any Sendable]) -> [Int]? {
            try? tokenizer.applyChatTemplate(messages: probe, tools: nil, additionalContext: context)
        }
        let off = render(["enable_thinking": false])
        let on = render(["enable_thinking": true])
        let low = render(["reasoning_effort": "low", "reasoning_strength": "low"])
        let high = render(["reasoning_effort": "high", "reasoning_strength": "high"])
        return ReasoningControls(
            canTurnOff: off == nil || on == nil || off != on,
            hasLevels: low != nil && high != nil && low != high)
    }

    /// `effort`, with `none` replaced by `levelForNone` where the template cannot turn reasoning off,
    /// and the warning for that replacement.
    public func applied(to effort: String?) -> (effort: String?, warning: String?) {
        guard let level = levelForNone,
            effort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "none"
        else { return (effort, nil) }
        return (level, "reasoning_effort none: this model's chat template cannot turn reasoning off; using \(level)")
    }
}
