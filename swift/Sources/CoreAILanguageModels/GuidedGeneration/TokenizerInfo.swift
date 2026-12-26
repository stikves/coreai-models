// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import CXGrammar
import Foundation

public final class TokenizerInfo {
    private let handle: OpaquePointer
    public let vocabulary: [String]
    public let vocabularySize: Int
    public let vocabType: VocabularyType
    public let addPrefixSpace: Bool
    /// Ids a grammar allows only once its JSON is complete, or nil (or empty) when xgrammar detects them from
    /// the vocabulary.
    public let stopTokenIds: [Int32]?

    /// Extract vocabulary from any tokenizer with a vocabulary property
    ///
    /// - Parameter stopTokenIds: Ids to treat as stop tokens (e.g. EOS), which a grammar allows
    ///   only once its JSON is complete. Nil or empty lets xgrammar detect them from the vocabulary, which
    ///   can miss a model's real end of turn.
    public init(
        vocabulary: [String],
        vocabType: VocabularyType = .raw,
        stopTokenIds: [Int32]? = nil,
        addPrefixSpace: Bool = false
    ) {
        self.vocabulary = vocabulary
        self.vocabType = vocabType
        self.addPrefixSpace = addPrefixSpace
        self.stopTokenIds = stopTokenIds

        // Convert Swift strings to C string array
        let cStrings = vocabulary.map { strdup($0) }
        defer {
            for ptr in cStrings { free(ptr) }
        }

        let cStringArray = UnsafeMutablePointer<UnsafePointer<Int8>?>.allocate(capacity: vocabulary.count)
        defer {
            cStringArray.deallocate()
        }

        for (i, cStr) in cStrings.enumerated() {
            cStringArray[i] = UnsafePointer(cStr)
        }

        // Call C bridge — NULL indicates a programming error (corrupt vocabulary)
        let created = { (stops: UnsafePointer<Int32>?, count: Int) in
            xgrammar_tokenizer_info_create(
                cStringArray, Int32(vocabulary.count), vocabType.cValue, stops, Int32(count), addPrefixSpace)
        }
        let handle =
            stopTokenIds.map { ids in ids.withUnsafeBufferPointer { created($0.baseAddress, ids.count) } }
            ?? created(nil, 0)
        guard let handle else {
            preconditionFailure(
                "Failed to create xgrammar TokenizerInfo: invalid vocabulary (\(vocabulary.count) tokens)")
        }

        self.handle = handle
        self.vocabularySize = Int(xgrammar_tokenizer_info_get_vocab_size(handle))
    }

    deinit {
        xgrammar_tokenizer_info_free(handle)
    }

    internal var cHandle: OpaquePointer {
        handle
    }
}

// MARK: - Vocabulary Caching

/// Everything a `TokenizerInfo` is built from. Equal keys give the same `TokenizerInfo`.
///
/// Stop ids compare as a set (sorted, without repeats), and an empty list is the same as nil: both
/// let xgrammar detect them.
struct TokenizerInfoKey: Hashable, Sendable {
    let vocabulary: [String]
    let vocabType: VocabularyType
    let addPrefixSpace: Bool
    let stopTokenIds: [Int32]?

    init(vocabulary: [String], vocabType: VocabularyType, stopTokenIds: [Int32]?, addPrefixSpace: Bool) {
        self.vocabulary = vocabulary
        self.vocabType = vocabType
        self.addPrefixSpace = addPrefixSpace
        self.stopTokenIds = stopTokenIds.flatMap { ids in ids.isEmpty ? nil : Array(Set(ids)).sorted() }
    }
}

/// Shared cache of `TokenizerInfo`, which holds the whole vocabulary handed to xgrammar. Every guided
/// session (the constrained strategies and the pipelined engine) builds through it, so a request whose
/// vocabulary and stop set were seen before reuses the object built then.
///
/// Holds at most `maxEntries` keys and evicts the least recently used one. A server sees many stop sets,
/// so the bound keeps memory from growing with them.
public final class TokenizerInfoCache: @unchecked Sendable {
    /// The number of distinct keys kept. The only place this bound lives.
    static let maxEntries = 8

    /// The cache the guided-generation sessions use.
    public static let shared = TokenizerInfoCache()

    private let lock = NSLock()
    private let capacity: Int
    private var entries: [TokenizerInfoKey: TokenizerInfo] = [:]
    /// Keys in use order, least recently used first.
    private var recency: [TokenizerInfoKey] = []

    public init() {
        self.capacity = Self.maxEntries
    }

    init(maxEntries: Int) {
        precondition(maxEntries > 0, "A TokenizerInfoCache needs room for at least one entry")
        self.capacity = maxEntries
    }

    /// The cached `TokenizerInfo` for this vocabulary and stop set, built on first use.
    public func tokenizerInfo(
        vocabulary: [String],
        vocabType: VocabularyType = .byteLevel,
        stopTokenIds: [Int32]? = nil,
        addPrefixSpace: Bool = false
    ) -> TokenizerInfo {
        let key = TokenizerInfoKey(
            vocabulary: vocabulary, vocabType: vocabType, stopTokenIds: stopTokenIds,
            addPrefixSpace: addPrefixSpace)
        lock.lock()
        defer { lock.unlock() }
        if let cached = entries[key] {
            touch(key)
            return cached
        }
        let info = TokenizerInfo(
            vocabulary: vocabulary, vocabType: vocabType, stopTokenIds: stopTokenIds,
            addPrefixSpace: addPrefixSpace)
        entries[key] = info
        recency.append(key)
        if recency.count > capacity {
            entries[recency.removeFirst()] = nil
        }
        return info
    }

    /// Marks `key` as the most recently used. Call with the lock held.
    private func touch(_ key: TokenizerInfoKey) {
        if let index = recency.firstIndex(of: key) {
            recency.remove(at: index)
        }
        recency.append(key)
    }

    /// Forwards to `tokenizerInfo(vocabulary:vocabType:stopTokenIds:addPrefixSpace:)` with no stop ids.
    @available(*, deprecated, message: "Use tokenizerInfo(vocabulary:vocabType:) on TokenizerInfoCache.shared.")
    public func getOrCreate(
        modelName: String,
        vocabulary: [String],
        vocabType: VocabularyType = .byteLevel
    ) async -> TokenizerInfo {
        tokenizerInfo(vocabulary: vocabulary, vocabType: vocabType)
    }

    /// Empties the cache.
    @available(
        *, deprecated,
        message: "Entries are evicted least-recently-used; create a new TokenizerInfoCache to start empty."
    )
    public func clear() async {
        removeAllEntries()
    }

    /// Empties both tables under the lock. Synchronous, because `NSLock` cannot be taken in an async context.
    private func removeAllEntries() {
        lock.lock()
        defer { lock.unlock() }
        entries.removeAll()
        recency.removeAll()
    }
}

public enum VocabularyType: Sendable, Hashable {
    case raw
    case byteFallback
    case byteLevel

    /// Infers the encoding from the token strings. SentencePiece byte-fallback vocabularies
    /// (Gemma, Llama) carry all 256 `<0xHH>` byte tokens; anything else is treated as
    /// byte-level BPE. A mismatched type makes xgrammar map token ids to the wrong strings.
    public static func detect(vocabulary: [String]) -> VocabularyType {
        var byteTokens = Set<String>()
        for token in vocabulary where token.utf8.count == 6 && token.hasPrefix("<0x") && token.hasSuffix(">") {
            byteTokens.insert(token.uppercased())
            if byteTokens.count == 256 { return .byteFallback }
        }
        return .byteLevel
    }

    var cValue: XGrammarVocabType {
        switch self {
        case .raw: return XGRAMMAR_VOCAB_RAW
        case .byteFallback: return XGRAMMAR_VOCAB_BYTE_FALLBACK
        case .byteLevel: return XGRAMMAR_VOCAB_BYTE_LEVEL
        }
    }
}
