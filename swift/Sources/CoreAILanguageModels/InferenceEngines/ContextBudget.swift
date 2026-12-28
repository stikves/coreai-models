// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

/// How a generation request fits the model's context.
package enum ContextBudget {
    /// Why `promptTokens` followed by `maxTokens` generated tokens cannot run in `contextLength`, or nil
    /// when they fit. Every engine generates `maxTokens` tokens when this returns nil.
    package static func problem(promptTokens: Int, maxTokens: Int, contextLength: Int) -> String? {
        guard promptTokens + maxTokens > contextLength else { return nil }
        return "\(promptTokens) prompt tokens + \(maxTokens) tokens to generate = \(promptTokens + maxTokens), "
            + "more than the model's context length of \(contextLength); shorten the prompt, generate fewer "
            + "tokens, or export the model with a longer context"
    }
}
