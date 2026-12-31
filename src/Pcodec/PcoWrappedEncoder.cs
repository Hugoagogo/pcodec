// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using Clast.Pcodec.Internal;

namespace Clast.Pcodec;

/// <summary>
/// Encoder for the pco <i>wrapped</i> format. Produces the header, plus
/// per-chunk metadata + page bytes as separately-addressable buffers so the
/// host (Vortex, parquet, ClickHouse) can interleave them with its own
/// framing.
/// </summary>
/// <remarks>
/// <para>
/// Pipeline:
/// <list type="number">
///   <item>Construct a <see cref="PcoWrappedEncoder{T}"/>; <see cref="Header"/>
///         is the 1–2 bytes the host should persist alongside the array.</item>
///   <item>For each chunk, call <see cref="EncodeChunk"/>; the result holds
///         (a) chunk-metadata bytes the host stores once per chunk, and
///         (b) page bytes the host stores once per page (this encoder produces
///         exactly one page per chunk).</item>
/// </list>
/// </para>
/// <para>
/// For the standalone format (a self-contained .pco file), use
/// <see cref="Pco.Compress{T}"/> or <see cref="PcoWriter{T}"/>.
/// </para>
/// </remarks>
public sealed class PcoWrappedEncoder<T> where T : unmanaged
{
    private readonly NumberType _numberType;
    private readonly LatentType _latentType;
    private readonly byte[] _header;

    public PcoWrappedEncoder()
    {
        _numberType = NumberLatent.ResolveNumberType<T>();
        _latentType = LatentTypes.ForNumberType(_numberType);
        // Wrapped header for major >= 4 is two bytes: major then minor.
        _header = new byte[] { (byte)Constants.CurrentFormatMajor, (byte)Constants.CurrentFormatMinor };
    }

    /// <summary>The wrapped header bytes (1–2 bytes) the host should persist alongside the array.</summary>
    public ReadOnlySpan<byte> Header => _header;

    /// <summary>
    /// Encode one chunk's worth of values. Returns separate buffers for the
    /// chunk metadata (stored once per chunk) and the page bytes (stored once
    /// per page; this encoder emits exactly one page per chunk).
    /// </summary>
    public WrappedChunkBytes EncodeChunk(ReadOnlySpan<T> values, CompressOptions options = default)
    {
        Pco.ValidateOptions(options);

        EncoderScratch scratch = EncoderScratch.Rent();
        Encoder.EncodedChunk chunk = Pco.EncodeChunk(scratch, values, _numberType, _latentType, options);
        BitWriter writer = scratch.Writer;
        writer.Reset();
        Encoder.WriteChunkMeta(writer, chunk);
        byte[] chunkMeta = writer.ToArray();
        writer.Reset();
        Encoder.WritePage(writer, chunk);
        byte[] page = writer.ToArray();
        EncoderScratch.Return(scratch);
        return new WrappedChunkBytes(chunkMeta, page);
    }
}

/// <summary>
/// Encoded byte buffers for one wrapped-format chunk: <see cref="ChunkMeta"/>
/// is persisted once per chunk; <see cref="Page"/> is persisted once per page
/// (one page per chunk in this encoder). Both are independent contiguous byte
/// buffers — the host stores them alongside its own framing.
/// </summary>
public readonly struct WrappedChunkBytes
{
    public byte[] ChunkMeta { get; }
    public byte[] Page { get; }

    internal WrappedChunkBytes(byte[] chunkMeta, byte[] page)
    {
        ChunkMeta = chunkMeta;
        Page = page;
    }
}
