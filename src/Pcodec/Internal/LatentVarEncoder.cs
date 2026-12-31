// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace Clast.Pcodec.Internal;

/// <summary>
/// Encoder for one latent variable (primary, secondary or delta) of a chunk: trains its
/// bins, then writes its chunk metadata, page metadata and page body.
/// </summary>
/// <remarks>Reused from chunk to chunk; see <see cref="EncoderScratch"/>.</remarks>
internal sealed unsafe class LatentVarEncoder
{
    /// <summary>Rust caps the ANS table size at the maximum compression level.</summary>
    private const int MaxEstimatedAnsSizeLog = CompressOptions.MaxCompressionLevel;

    /// <summary>With at most this many bins, comparing with each beats a binary search.</summary>
    private const int MaxLinearSearchBins = 12;

    /// <summary>x · log2(x), for quantized weights.</summary>
    private static readonly double[] WeightLog2 = CreateWeightLog2();

    private ulong[] _latents = Array.Empty<ulong>();
    private int _start;

    private int _nBins;
    private ulong[] _lowers = Array.Empty<ulong>(); // padded to a power of 2 for the search
    private int[] _offsetBits = Array.Empty<int>();
    private int[] _counts = Array.Empty<int>();
    private uint[] _weights = Array.Empty<uint>();
    private int _maxOffsetBits;

    private readonly AnsEncoder _ans = new AnsEncoder();
    private ushort[] _symbols = Array.Empty<ushort>();
    private uint[] _ansBits = Array.Empty<uint>();
    private readonly uint[] _finalStateIdxs = new uint[Constants.AnsInterleaving];

    /// <summary>Number of post-delta latents (== body length).</summary>
    public int N { get; private set; }

    public LatentType LatentType { get; private set; }

    public int LatentBits { get; private set; }

    /// <summary>log2 of the ANS table size after quantization.</summary>
    public int AnsSizeLog { get; private set; }

    /// <summary>Average body bits per latent, according to the bins.</summary>
    public double AvgBitsPerLatent { get; private set; }

    /// <summary>
    /// Choose bins for <paramref name="n"/> latents starting at <paramref name="start"/>.
    /// The array is kept (not copied) until the body has been written.
    /// </summary>
    public void Train(
        ulong[] latents, int start, int n, LatentType latentType, int unoptimizedBinsLog, EncoderScratch scratch)
    {
        _latents = latents;
        _start = start;
        N = n;
        LatentType = latentType;
        LatentBits = LatentTypes.BitWidth(latentType);
        _maxOffsetBits = 0;
        AnsSizeLog = 0;
        AvgBitsPerLatent = 0;
        _nBins = 0;
        if (n == 0) return;

        ulong[] work = EncoderScratch.Ensure(ref scratch.Work, n);
        Array.Copy(latents, start, work, 0, n);
        Histogram hist = scratch.Histogram;
        ulong maxLatent = ulong.MaxValue >> (64 - LatentBits);
        hist.Build(work, n, unoptimizedBinsLog, maxLatent);

        int nLogCeil = BitMath.BitLength((ulong)n - 1);
        int estimatedAnsSizeLog = Math.Min(Math.Min(unoptimizedBinsLog + 2, MaxEstimatedAnsSizeLog), nLogCeil);
        int nBins = scratch.BinOptimizer.Optimize(hist, BinMetaBits(estimatedAnsSizeLog));
        EnsureBins(nBins);
        int[] starts = scratch.BinOptimizer.Starts;
        for (int k = 0; k < nBins; k++)
        {
            int first = starts[k];
            int end = k + 1 < nBins ? starts[k + 1] : hist.NBins;
            int count = 0;
            for (int i = first; i < end; i++) count += hist.Counts[i];
            SetBin(k, count, hist.Lowers[first], BitMath.BitLength(hist.Uppers[end - 1] - hist.Lowers[first]));
        }
        _nBins = nBins;
        AnsSizeLog = scratch.BinOptimizer.QuantizeWeights(_counts, nBins, n, estimatedAnsSizeLog, _weights);

        double bits = 0;
        for (int k = 0; k < nBins; k++)
        {
            uint w = _weights[k];
            bits += w * (double)(AnsSizeLog + _offsetBits[k]) - WeightLog2[w];
        }
        AvgBitsPerLatent = bits / (1 << AnsSizeLog);
    }

    /// <summary>Use one bin that spans the whole type, which stores the latents as they are.</summary>
    public void UseTrivialBin(ulong[] latents, int n, LatentType latentType)
    {
        _latents = latents;
        _start = 0;
        N = n;
        LatentType = latentType;
        LatentBits = LatentTypes.BitWidth(latentType);
        AnsSizeLog = 0;
        AvgBitsPerLatent = LatentBits;
        _maxOffsetBits = 0;
        EnsureBins(1);
        SetBin(0, n, 0, LatentBits);
        _weights[0] = 1;
        _nBins = 1;
    }

    private void EnsureBins(int nBins)
    {
        if (_weights.Length < nBins)
        {
            int size = 1 << BitMath.BitLength((ulong)Math.Max(nBins, 32) - 1);
            _lowers = new ulong[size];
            _offsetBits = new int[size];
            _counts = new int[size];
            _weights = new uint[size];
        }
    }

    private void SetBin(int k, int count, ulong lower, int offsetBits)
    {
        _counts[k] = count;
        _lowers[k] = lower;
        _offsetBits[k] = offsetBits;
        _maxOffsetBits = Math.Max(_maxOffsetBits, offsetBits);
    }

    private int BinMetaBits(int ansSizeLog) =>
        ansSizeLog + LatentBits + LatentTypes.OffsetBitsFieldWidth(LatentType);

    // ---------- sizes ----------

    /// <summary>Exact size of what <see cref="WriteChunkMeta"/> writes, in bits.</summary>
    public int ChunkMetaBits =>
        Constants.BitsToEncodeAnsSizeLog + Constants.BitsToEncodeNBins + _nBins * BinMetaBits(AnsSizeLog);

    /// <summary>Exact size of what <see cref="WritePageMeta"/> writes, in bits.</summary>
    public int PageMetaBits(int nMoments) => AnsSizeLog * Constants.AnsInterleaving + nMoments * LatentBits;

    /// <summary>Upper bound on the size of the body, in bits.</summary>
    public long WorstCaseBodyBits
    {
        get
        {
            long bits = 0;
            for (int k = 0; k < _nBins; k++)
            {
                bits += (long)_counts[k] * (_offsetBits[k] + AnsSizeLog - BitMath.FloorLog2(_weights[k]));
            }
            return bits;
        }
    }

    // ---------- encoding ----------

    /// <summary>Find each latent's bin and ANS-encode the bins. Call once, after training.</summary>
    public void EncodeBins()
    {
        Array.Clear(_finalStateIdxs, 0, _finalStateIdxs.Length);
        if (_nBins <= 1) return;

        _ans.Build(AnsSizeLog, _weights, _nBins);
        ushort[] symbolArray = EncoderScratch.Ensure(ref _symbols, N);
        uint[] ansBitArray = EncoderScratch.Ensure(ref _ansBits, N);
        fixed (ulong* latents = _latents)
        fixed (ushort* symbols = symbolArray)
        fixed (uint* ansBits = ansBitArray)
        {
            FindSymbols(latents + _start, N, symbols);
            _ans.EncodeReverse(symbols, N, ansBits, _finalStateIdxs);
        }
    }

    private void FindSymbols(ulong* latents, int n, ushort* symbols)
    {
        int nBins = _nBins;
        int sizeLog = BitMath.BitLength((ulong)nBins - 1);
        for (int k = nBins; k < 1 << sizeLog; k++) _lowers[k] = ulong.MaxValue;

        fixed (ulong* lowers = _lowers)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Vector256.IsHardwareAccelerated && nBins <= MaxLinearSearchBins)
            {
                for (; i + 8 <= n; i += 8)
                {
                    var x0 = Vector256.Load(latents + i);
                    var x1 = Vector256.Load(latents + i + 4);
                    var idx0 = Vector256<long>.Zero;
                    var idx1 = Vector256<long>.Zero;
                    for (int k = 1; k < nBins; k++)
                    {
                        var lower = Vector256.Create(lowers[k]);
                        idx0 -= Vector256.GreaterThanOrEqual(x0, lower).AsInt64();
                        idx1 -= Vector256.GreaterThanOrEqual(x1, lower).AsInt64();
                    }
                    StoreSymbols(idx0, idx1, symbols + i);
                }
            }
            else if (Avx2.IsSupported)
            {
                var last = Vector256.Create((long)nBins - 1);
                for (; i + 16 <= n; i += 16)
                {
                    var x0 = Vector256.Load(latents + i);
                    var x1 = Vector256.Load(latents + i + 4);
                    var x2 = Vector256.Load(latents + i + 8);
                    var x3 = Vector256.Load(latents + i + 12);
                    var idx0 = Vector256<long>.Zero;
                    var idx1 = Vector256<long>.Zero;
                    var idx2 = Vector256<long>.Zero;
                    var idx3 = Vector256<long>.Zero;
                    for (long half = 1L << (sizeLog - 1); half > 0; half >>= 1)
                    {
                        var step = Vector256.Create(half);
                        idx0 = SearchStep(lowers, x0, idx0, step);
                        idx1 = SearchStep(lowers, x1, idx1, step);
                        idx2 = SearchStep(lowers, x2, idx2, step);
                        idx3 = SearchStep(lowers, x3, idx3, step);
                    }
                    // Padding can only be overshot into by the type's largest value.
                    StoreSymbols(Vector256.Min(idx0, last), Vector256.Min(idx1, last), symbols + i);
                    StoreSymbols(Vector256.Min(idx2, last), Vector256.Min(idx3, last), symbols + i + 8);
                }
            }
#endif
            for (; i < n; i++)
            {
                ulong x = latents[i];
                int idx = 0;
                for (int half = 1 << (sizeLog - 1); half > 0; half >>= 1)
                {
                    idx += x >= lowers[idx + half] ? half : 0;
                }
                symbols[i] = (ushort)Math.Min(idx, nBins - 1);
            }
        }
    }

#if NET8_0_OR_GREATER
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static Vector256<long> SearchStep(ulong* lowers, Vector256<ulong> x, Vector256<long> idx, Vector256<long> step)
    {
        var candidate = idx + step;
        var value = Avx2.GatherVector256(lowers, candidate, 8);
        return Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(x, value).AsInt64(), candidate, idx);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void StoreSymbols(Vector256<long> lo, Vector256<long> hi, ushort* dst)
    {
        var narrow = Vector256.Narrow(lo, hi);
        Vector128.Narrow(narrow.GetLower().AsUInt32(), narrow.GetUpper().AsUInt32()).Store(dst);
    }
#endif

    /// <summary>Writes this var's chunk-metadata block (ans_size_log, n_bins, bins).</summary>
    public void WriteChunkMeta(BitWriter w)
    {
        w.WriteBitsFromUInt64Up57((ulong)AnsSizeLog, Constants.BitsToEncodeAnsSizeLog);
        w.WriteBitsFromUInt64Up57((ulong)_nBins, Constants.BitsToEncodeNBins);
        int offsetBitsFieldWidth = LatentTypes.OffsetBitsFieldWidth(LatentType);
        for (int i = 0; i < _nBins; i++)
        {
            w.WriteBitsFromUInt64Up57(_weights[i] - 1, AnsSizeLog);
            w.WriteBitsFromUInt64(_lowers[i], LatentBits);
            w.WriteBitsFromUInt64Up57((ulong)_offsetBits[i], offsetBitsFieldWidth);
        }
    }

    /// <summary>Writes this var's page-meta entry (delta state, then ANS final state idxs).</summary>
    public void WritePageMeta(BitWriter w, ReadOnlySpan<ulong> deltaMoments)
    {
        foreach (ulong moment in deltaMoments)
        {
            w.WriteBitsFromUInt64(moment, LatentBits);
        }
        for (int k = 0; k < Constants.AnsInterleaving; k++)
        {
            w.WriteBitsFromUInt64Up57(_finalStateIdxs[k], AnsSizeLog);
        }
    }

    /// <summary>
    /// Writes one batch (at most 256 latents) of body data: ANS bits, then offsets.
    /// Ranges past the end of the body write nothing.
    /// </summary>
    public void WriteBatchBody(BitWriter w, int batchStart)
    {
        int n = Math.Min(Constants.FullBatchN, N - batchStart);
        if (n <= 0) return;
        bool hasAns = _nBins > 1;
        if (!hasAns && _maxOffsetBits == 0) return;

        w.EnsureCapacity((n * (64 + Constants.MaxAnsBits) + 7) / 8);
        fixed (byte* buffer = w.Buffer)
        fixed (ulong* latentArray = _latents)
        {
            var packer = new BitPacker(buffer + w.ByteIdx, w.BitsPastByte);
            ulong* latents = latentArray + _start + batchStart;
            if (hasAns)
            {
                fixed (uint* ansBits = &_ansBits[batchStart])
                fixed (ushort* symbols = &_symbols[batchStart])
                fixed (ulong* lowers = _lowers)
                fixed (int* offsetBits = _offsetBits)
                {
                    PackAnsBits(ref packer, ansBits, n);
                    PackOffsets(ref packer, latents, symbols, lowers, offsetBits, n);
                }
            }
            else
            {
                PackSingleBinOffsets(ref packer, latents, n);
            }
            w.ByteIdx = (int)(packer.Dst - buffer);
            w.BitsPastByte = (uint)packer.NBits;
        }
    }

    private static void PackAnsBits(ref BitPacker target, uint* ansBits, int n)
    {
        BitPacker p = target;
        int i = 0;
        // Each value has at most 14 bits, so 4 fit between flushes.
        for (; i + 4 <= n; i += 4)
        {
            uint a = ansBits[i], b = ansBits[i + 1], c = ansBits[i + 2], d = ansBits[i + 3];
            p.Add((ushort)a, (int)(a >> 16));
            p.Add((ushort)b, (int)(b >> 16));
            p.Add((ushort)c, (int)(c >> 16));
            p.Add((ushort)d, (int)(d >> 16));
            p.Flush();
        }
        for (; i < n; i++)
        {
            p.Add((ushort)ansBits[i], (int)(ansBits[i] >> 16));
            p.Flush();
        }
        target = p;
    }

    private void PackOffsets(
        ref BitPacker target, ulong* latents, ushort* symbols, ulong* lowers, int* offsetBits, int n)
    {
        BitPacker p = target;
        int i = 0;
        if (_maxOffsetBits == 0) return;
        if (_maxOffsetBits <= 28)
        {
            for (; i + 2 <= n; i += 2)
            {
                int a = symbols[i], b = symbols[i + 1];
                p.Add(latents[i] - lowers[a], offsetBits[a]);
                p.Add(latents[i + 1] - lowers[b], offsetBits[b]);
                p.Flush();
            }
        }
        if (_maxOffsetBits <= BitPacker.MaxBitsPerFlush)
        {
            for (; i < n; i++)
            {
                int s = symbols[i];
                p.Add(latents[i] - lowers[s], offsetBits[s]);
                p.Flush();
            }
        }
        else
        {
            for (; i < n; i++)
            {
                int s = symbols[i];
                p.AddWide(latents[i] - lowers[s], offsetBits[s]);
            }
        }
        target = p;
    }

    private void PackSingleBinOffsets(ref BitPacker target, ulong* latents, int n)
    {
        BitPacker p = target;
        ulong lower = _lowers[0];
        int bits = _offsetBits[0];
        if (bits <= BitPacker.MaxBitsPerFlush)
        {
            for (int i = 0; i < n; i++)
            {
                p.Add(latents[i] - lower, bits);
                p.Flush();
            }
        }
        else
        {
            for (int i = 0; i < n; i++) p.AddWide(latents[i] - lower, bits);
        }
        target = p;
    }

    private static double[] CreateWeightLog2()
    {
        var table = new double[(1 << Constants.MaxAnsBits) + 1];
        for (int i = 1; i < table.Length; i++) table[i] = i * Math.Log(i, 2);
        return table;
    }
}
