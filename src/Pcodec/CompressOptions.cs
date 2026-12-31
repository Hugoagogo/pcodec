// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

namespace Clast.Pcodec;

/// <summary>
/// Options passed to <see cref="Pco.Compress{T}"/> and <see cref="PcoWriter{T}"/>.
/// All defaults give the auto-picked behavior; set fields to pin specific
/// choices (typically only useful for benchmarking and migration tooling).
/// </summary>
/// <remarks>
/// <see cref="default(CompressOptions)"/> means: full auto mode/delta selection,
/// default chunk size for multi-chunk encoding.
/// </remarks>
public struct CompressOptions
{
    /// <summary>Default chunk size for streaming and multi-chunk encoding (64K elements).</summary>
    public const int DefaultChunkSize = 65536;

    /// <summary>The compression level used when <see cref="CompressionLevel"/> is null.</summary>
    public const int DefaultCompressionLevel = 8;

    /// <summary>The highest <see cref="CompressionLevel"/>.</summary>
    public const int MaxCompressionLevel = 12;

    /// <summary>
    /// How hard to search for good bins, in [0, 12]; null (the default) means
    /// <see cref="DefaultCompressionLevel"/>. The same as <c>compression_level</c> in the Rust
    /// reference: the search starts from up to <c>2^level</c> bins, and its cost grows with
    /// the square of that number. Levels above 8 rarely pay off for chunks under a million values.
    /// </summary>
    public int? CompressionLevel;

    /// <summary>
    /// Judge delta encodings by a larger sample, and consider more of them: every Consecutive
    /// order, Lookback even where it saves little, and Conv1 for types of up to 32 bits.
    /// Off by default, which makes the same choices as the Rust reference. Compresses several
    /// times slower, often without gain, but some data (oscillating signals, or chunks of a few
    /// thousand values) gets much smaller. Has no effect with <see cref="FixedDeltaOrder"/>.
    /// </summary>
    public bool ThoroughDeltaSearch;

    /// <summary>
    /// If null (the default), auto-pick mode (Classic / IntMult / FloatMult /
    /// FloatQuant) and delta encoding (Consecutive / Lookback) per chunk, from a
    /// sample of its values. If set to a value in [0, 7], force Classic mode with that
    /// Consecutive delta order and skip detection.
    /// </summary>
    public int? FixedDeltaOrder;

    /// <summary>
    /// Chunk size used when the input exceeds the single-chunk format limit
    /// (16,777,216 elements) or when streaming via <see cref="PcoWriter{T}"/>.
    /// 0 (default) ⇒ use <see cref="DefaultChunkSize"/>. Smaller chunks reduce
    /// streaming-writer buffering at the cost of per-chunk metadata overhead;
    /// larger chunks improve compression ratio but slow flush latency.
    /// </summary>
    public int ChunkSize;

    internal int EffectiveCompressionLevel => CompressionLevel ?? DefaultCompressionLevel;

    /// <summary>The chunk size that will actually be used (resolves <c>0</c> → <see cref="DefaultChunkSize"/>).</summary>
    internal int EffectiveChunkSize => ChunkSize > 0 ? ChunkSize : DefaultChunkSize;
}
