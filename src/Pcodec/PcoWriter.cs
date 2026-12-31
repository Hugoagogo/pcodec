// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using System.Buffers;
using Clast.Pcodec.Internal;

namespace Clast.Pcodec;

/// <summary>
/// Streaming pco encoder. Buffers up to <c>ChunkSize</c> values, then flushes
/// them as a single chunk to the underlying <see cref="IBufferWriter{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// The header is emitted on the first <see cref="Write"/> call; the format
/// terminator is emitted on <see cref="Dispose"/>. Calling <see cref="Flush"/>
/// emits any buffered partial chunk but doesn't end the stream.
/// </para>
/// <para>
/// <b>Auto vs. fixed delta order:</b> by default, each chunk's mode and delta
/// encoding are selected from a sample of its values. Set
/// <see cref="CompressOptions.FixedDeltaOrder"/> to skip detection and encode every
/// chunk in Classic mode with that order.
/// </para>
/// </remarks>
public sealed class PcoWriter<T> : IDisposable where T : unmanaged
{
    private readonly IBufferWriter<byte> _output;
    private readonly NumberType _numberType;
    private readonly LatentType _latentType;
    private readonly CompressOptions _options;
    private readonly int _nHint;

    private readonly T[] _buffer;
    private int _bufferLen;
    private bool _headerWritten;
    private bool _disposed;

    /// <param name="output">Sink for encoded bytes. The writer copies into spans
    /// returned by <see cref="IBufferWriter{T}.GetSpan"/> + <c>Advance</c>.</param>
    /// <param name="options">Encoding options. <c>default</c> means full auto
    /// mode/delta selection with the default chunk size; see
    /// <see cref="CompressOptions"/> for the knobs.</param>
    /// <param name="totalCountHint">Best-effort total element count to write into
    /// the file header for decoder preallocation. Pass null if unknown.</param>
    public PcoWriter(
        IBufferWriter<byte> output,
        CompressOptions options = default,
        long? totalCountHint = null)
    {
        if (output is null) throw new ArgumentNullException(nameof(output));
        Pco.ValidateOptions(options);
        int chunkSize = options.EffectiveChunkSize;
        if (chunkSize > 1 << Constants.BitsToEncodeNEntries)
        {
            throw new ArgumentOutOfRangeException(nameof(options),
                $"ChunkSize cannot exceed {1 << Constants.BitsToEncodeNEntries}");
        }

        _output = output;
        _numberType = NumberLatent.ResolveNumberType<T>();
        _latentType = LatentTypes.ForNumberType(_numberType);
        _options = options;
        _nHint = totalCountHint.HasValue
            ? (int)Math.Min(totalCountHint.Value, int.MaxValue)
            : 0;
        _buffer = new T[chunkSize];
    }

    /// <summary>Append <paramref name="values"/>. Encoded chunks are emitted to the
    /// underlying buffer writer as the internal buffer fills.</summary>
    public void Write(ReadOnlySpan<T> values)
    {
        EnsureNotDisposed();
        EnsureHeader();
        int srcOffset = 0;
        while (srcOffset < values.Length)
        {
            int spaceLeft = _buffer.Length - _bufferLen;
            int toCopy = Math.Min(spaceLeft, values.Length - srcOffset);
            values.Slice(srcOffset, toCopy).CopyTo(_buffer.AsSpan(_bufferLen, toCopy));
            _bufferLen += toCopy;
            srcOffset += toCopy;
            if (_bufferLen == _buffer.Length)
            {
                FlushBufferedChunk();
            }
        }
    }

    /// <summary>Force-emit any buffered values as a partial chunk.</summary>
    public void Flush()
    {
        EnsureNotDisposed();
        EnsureHeader();
        if (_bufferLen > 0) FlushBufferedChunk();
    }

    /// <summary>Flush any pending data and emit the format terminator.
    /// Required to produce a valid pco byte stream.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        EnsureHeader();
        if (_bufferLen > 0) FlushBufferedChunk();
        var span = _output.GetSpan(1);
        span[0] = Constants.MagicTerminationByte;
        _output.Advance(1);
    }

    private void EnsureHeader()
    {
        if (_headerWritten) return;
        EncoderScratch scratch = EncoderScratch.Rent();
        scratch.Writer.Reset();
        Encoder.WriteStandaloneHeader(scratch.Writer, _numberType, _nHint);
        WriteToOutput(scratch.Writer.WrittenBytes());
        EncoderScratch.Return(scratch);
        _headerWritten = true;
    }

    private void FlushBufferedChunk()
    {
        EncoderScratch scratch = EncoderScratch.Rent();
        Encoder.EncodedChunk chunk = Pco.EncodeChunk<T>(
            scratch, _buffer.AsSpan(0, _bufferLen), _numberType, _latentType, _options);
        scratch.Writer.Reset();
        Encoder.WriteStandaloneChunk(scratch.Writer, chunk);
        WriteToOutput(scratch.Writer.WrittenBytes());
        EncoderScratch.Return(scratch);
        _bufferLen = 0;
    }

    private void WriteToOutput(ReadOnlySpan<byte> bytes)
    {
        if (bytes.IsEmpty) return;
        var dst = _output.GetSpan(bytes.Length);
        bytes.CopyTo(dst);
        _output.Advance(bytes.Length);
    }

    private void EnsureNotDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(PcoWriter<T>));
    }
}
