// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Testing

@testable import CoreAILanguageModels

@Suite("TokenizerInfoCache")
struct TokenizerInfoCacheTests {
    @Test func sameVocabularyAndStopsShareOneTokenizerInfo() {
        let cache = TokenizerInfoCache()
        let first = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [2])
        let second = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [2])
        #expect(first === second)
    }

    @Test func differentStopSetGetsItsOwnTokenizerInfo() {
        let cache = TokenizerInfoCache()
        let withTwo = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [2])
        let withThree = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [3])
        #expect(withTwo !== withThree)
        #expect(withThree.stopTokenIds == [3])
    }

    @Test func stopSetComparesAsASet() {
        let cache = TokenizerInfoCache()
        let plain = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [2, 3])
        let reordered = cache.tokenizerInfo(
            vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [3, 2, 3])
        #expect(plain === reordered)
    }

    @Test func emptyStopListIsTheSameAsNoStopList() {
        let cache = TokenizerInfoCache()
        let none = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: nil)
        let empty = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [])
        #expect(none === empty)
    }

    @Test func sameSizeDifferentVocabularyGetsItsOwnTokenizerInfo() {
        let cache = TokenizerInfoCache()
        var other = sharedToyVocab
        other[other.count - 1] = "zzz"
        let original = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw)
        let changed = cache.tokenizerInfo(vocabulary: other, vocabType: .raw)
        #expect(original !== changed)
    }

    @Test func vocabularyTypeIsPartOfTheKey() {
        let cache = TokenizerInfoCache()
        let raw = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw)
        let byteLevel = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .byteLevel)
        #expect(raw !== byteLevel)
    }

    @Test func ninthKeyEvictsTheLeastRecentlyUsedEntry() {
        let cache = TokenizerInfoCache(maxEntries: 8)
        func info(_ stop: Int32) -> TokenizerInfo {
            cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw, stopTokenIds: [stop])
        }
        let first = (0..<8).map { info(Int32($0)) }
        // Key 0 was built first; using it again makes key 1 the least recently used.
        #expect(info(0) === first[0])
        _ = info(8)
        #expect(info(0) === first[0])
        #expect(info(1) !== first[1])
    }

    @Test func defaultCacheKeepsEightEntries() {
        #expect(TokenizerInfoCache.maxEntries == 8)
    }

    // The deprecated forwarders: marked deprecated so the calls below do not warn.
    @available(*, deprecated)
    @Test func deprecatedGetOrCreateReturnsTheSameObjectAsTheNewAPI() async {
        let cache = TokenizerInfoCache()
        let legacy = await cache.getOrCreate(modelName: "toy", vocabulary: sharedToyVocab, vocabType: .raw)
        let current = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw)
        #expect(legacy === current)
    }

    @available(*, deprecated)
    @Test func deprecatedClearEmptiesTheCache() async {
        let cache = TokenizerInfoCache()
        let before = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw)
        await cache.clear()
        let after = cache.tokenizerInfo(vocabulary: sharedToyVocab, vocabType: .raw)
        #expect(before !== after)
    }

    @Test func compilerMemoryBoundIsPositive() {
        // The bound reaches xgrammar through `GrammarCompiler.init`; no seam exposes the value the bridge
        // received, so this checks only the constant.
        #expect(GrammarCompiler.maxMemoryBytes > 0)
    }
}
