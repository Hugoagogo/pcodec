// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif

namespace Clast.Pcodec.Internal;

/// <summary>
/// Merges adjacent <see cref="Histogram"/> bins into the partitioning with the smallest
/// estimated size (ANS bits + offset bits + bin metadata), and quantizes bin weights.
/// </summary>
/// <remarks>
/// Mirrors Rust's <c>bin_optimization::optimize_bins</c>. The search is quadratic in the
/// number of histogram bins, which is why the compression level caps that number.
/// </remarks>
internal sealed unsafe class BinOptimizer
{
    private const float SingleBinSpeedupWorthInBitsPerNum = 0.1f;
    private const float TrivialOffsetSpeedupWorthInBitsPerNum = 0.1f;

    /// <summary>With at most this many bins, computing every offset width beats tracking changes.</summary>
    private const int MaxDirectWidthBins = 48;

    /// <summary>Offset bits as float, indexed by the leading zero count of the range.</summary>
    private static readonly float[] OffsetBitsByLeadingZeros = CreateOffsetBits();

    private uint[] _cCounts = Array.Empty<uint>();
    private float[] _bestCosts = Array.Empty<float>();
    private int[] _bestJs = Array.Empty<int>();
    private float[] _offsetBits = Array.Empty<float>();
    private float[] _floatWeights = Array.Empty<float>();

    /// <summary>First histogram bin of each optimized bin, in ascending order.</summary>
    public int[] Starts = Array.Empty<int>();

    /// <summary>
    /// Choose the partitioning of <paramref name="hist"/>. Returns the number of optimized
    /// bins; bin <c>k</c> covers histogram bins <c>Starts[k]</c> up to the next start.
    /// </summary>
    public int Optimize(Histogram hist, float binMetaCost)
    {
        int m = hist.NBins;
        if (_cCounts.Length < m + 8)
        {
            // The vectorized search reads up to 7 elements past the end.
            int size = Math.Max(m, 256) + 8;
            _cCounts = new uint[size];
            _bestCosts = new float[size];
            _bestJs = new int[size];
            _offsetBits = new float[size];
            Starts = new int[size];
        }
        if (m == 1)
        {
            Starts[0] = 0;
            return 1;
        }

        _cCounts[0] = 0;
        for (int i = 0; i < m; i++) _cCounts[i + 1] = _cCounts[i] + (uint)hist.Counts[i];
        uint totalCount = _cCounts[m];
        float totalCountLog2 = Log2Approx(totalCount);

        _bestCosts[0] = 0f;
        fixed (uint* cCounts = _cCounts)
        fixed (float* bestCosts = _bestCosts, offsetBits = _offsetBits, bitsTable = OffsetBitsByLeadingZeros)
        fixed (ulong* lowers = hist.Lowers, uppers = hist.Uppers)
        {
            // reached[b]: how many of the first lowers are known to need more than b offset bits.
            int* reached = stackalloc int[64];
            new Span<int>(reached, 64).Clear();
            bool trackWidths = m > MaxDirectWidthBins;
            for (int i = 0; i < m; i++)
            {
                if (trackWidths)
                {
                    UpdateOffsetBits(lowers, uppers[i], offsetBits, reached, i);
                }
                else
                {
                    ulong upper = uppers[i];
                    for (int j = 0; j <= i; j++)
                    {
                        offsetBits[j] = bitsTable[BitMath.LeadingZeroCount(upper - lowers[j])];
                    }
                }
                _bestJs[i] = FindBestJ(
                    cCounts, bestCosts, offsetBits, i, binMetaCost, totalCountLog2, out bestCosts[i + 1]);
            }
        }
        float bestCost = _bestCosts[m];

        // Fewer or simpler bins decode faster, which is worth a small size penalty.
        float singleBinCost = BinCost(binMetaCost, hist.Lowers[0], hist.Uppers[m - 1], totalCount, totalCountLog2);
        if (singleBinCost < bestCost + SingleBinSpeedupWorthInBitsPerNum * totalCount)
        {
            Starts[0] = 0;
            return 1;
        }

        bool trivialOffsets = true;
        for (int i = 0; i < m && trivialOffsets; i++) trivialOffsets = hist.Lowers[i] == hist.Uppers[i];
        if (trivialOffsets)
        {
            float cost = 0f;
            for (int i = 0; i < m; i++)
            {
                cost += BinCost(binMetaCost, hist.Lowers[i], hist.Uppers[i], (uint)hist.Counts[i], totalCountLog2);
            }
            if (cost < bestCost + TrivialOffsetSpeedupWorthInBitsPerNum * totalCount)
            {
                for (int i = 0; i < m; i++) Starts[i] = i;
                return m;
            }
        }

        int nBins = 0;
        for (int i = m - 1; ; i = _bestJs[i] - 1)
        {
            Starts[nBins++] = _bestJs[i];
            if (_bestJs[i] == 0) break;
        }
        Array.Reverse(Starts, 0, nBins);
        return nBins;
    }

    /// <summary>
    /// Update the offset bits of bins from <c>lowers[j]</c> to <paramref name="upper"/> for
    /// all <c>j</c> up to <paramref name="i"/>. Both bounds ascend, so between one
    /// <paramref name="i"/> and the next only the <c>j</c> that cross a power of 2 change.
    /// </summary>
    private static void UpdateOffsetBits(ulong* lowers, ulong upper, float* offsetBits, int* reached, int i)
    {
        offsetBits[i] = BitMath.BitLength(upper - lowers[i]);
        if (i == 0) return;
        int width = BitMath.BitLength(upper - lowers[i - 1]);
        // Every earlier j needs at least as many bits as i - 1 does.
        for (width = Math.Max(width - 1, 0); width < 64; width++)
        {
            int j = reached[width];
            while (j < i && (upper - lowers[j]) >> width != 0)
            {
                // Narrower widths may lag behind, so don't let them lower the result.
                offsetBits[j] = Math.Max(offsetBits[j], width + 1);
                j++;
            }
            reached[width] = j;
            if (j == 0) break;
        }
    }

    /// <summary>
    /// The cheapest first histogram bin <c>j</c> for an optimized bin that ends at
    /// <paramref name="i"/>; ties go to the largest <c>j</c>.
    /// </summary>
    private static int FindBestJ(
        uint* cCounts, float* bestCosts, float* offsetBits,
        int i, float binMetaCost, float totalCountLog2, out float bestCost)
    {
        uint cAfterI = cCounts[i + 1];
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated)
        {
            var vAfterI = Vector256.Create((int)cAfterI);
            var vMeta = Vector256.Create(binMetaCost);
            var vTotalLog = Vector256.Create(totalCountLog2);
            var vMax = Vector256.Create(float.MaxValue);
            var vBest = vMax;
            var vIndex = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7);
            var vBestJ = Vector256<int>.Zero;
            var vEight = Vector256.Create(8);
            for (int j = 0; j <= i; j += 8)
            {
                var intCount = vAfterI - Vector256.Load((int*)cCounts + j);
                var count = Vector256.ConvertToSingle(intCount);
                var ansCost = vTotalLog - Log2Approx(count);
                var cost = Vector256.Load(bestCosts + j)
                    + (vMeta + (ansCost + Vector256.Load(offsetBits + j)) * count);
                if (j + 7 > i)
                {
                    var inRange = Vector256.LessThan(vIndex, Vector256.Create(i + 1));
                    cost = Vector256.ConditionalSelect(inRange.AsSingle(), cost, vMax);
                    vIndex = Vector256.ConditionalSelect(inRange, vIndex, Vector256<int>.Zero);
                }
                var better = Vector256.LessThanOrEqual(cost, vBest);
                vBest = Vector256.ConditionalSelect(better, cost, vBest);
                vBestJ = Vector256.ConditionalSelect(better.AsInt32(), vIndex, vBestJ);
                vIndex += vEight;
            }

            var half = Vector128.Min(vBest.GetLower(), vBest.GetUpper());
            half = Vector128.Min(half, Vector128.Shuffle(half, Vector128.Create(2, 3, 0, 1)));
            half = Vector128.Min(half, Vector128.Shuffle(half, Vector128.Create(1, 0, 3, 2)));
            var isBest = Vector256.Equals(vBest, Vector256.Create(half, half)).AsInt32();
            vBestJ &= isBest;
            var halfJ = Vector128.Max(vBestJ.GetLower(), vBestJ.GetUpper());
            halfJ = Vector128.Max(halfJ, Vector128.Shuffle(halfJ, Vector128.Create(2, 3, 0, 1)));
            halfJ = Vector128.Max(halfJ, Vector128.Shuffle(halfJ, Vector128.Create(1, 0, 3, 2)));
            bestCost = half.ToScalar();
            return halfJ.ToScalar();
        }
#endif
        float best = float.MaxValue;
        int bestJ = 0;
        for (int j = 0; j <= i; j++)
        {
            float count = cAfterI - cCounts[j];
            float ansCost = totalCountLog2 - Log2Approx(count);
            float cost = bestCosts[j] + (binMetaCost + (ansCost + offsetBits[j]) * count);
            if (cost <= best)
            {
                best = cost;
                bestJ = j;
            }
        }
        bestCost = best;
        return bestJ;
    }

    private static float BinCost(float binMetaCost, ulong lower, ulong upper, uint count, float totalCountLog2)
    {
        float ansCost = totalCountLog2 - Log2Approx(count);
        float offsetCost = BitMath.BitLength(upper - lower);
        return binMetaCost + (ansCost + offsetCost) * count;
    }

    // ---------- fast log2 ----------

    // Rust's log2_approx: exact exponent plus a quadratic on [z, 2z].
    private const float LogZ = 0.674f;
    private const float LogB = 2.0f / LogZ;
    private const float LogC = -LogB / (6.0f * LogZ);
    private const float LogA = -LogB - LogC;
    private const uint SignificandMask = 0x7FFFFF;
    private static readonly uint LogZSignificand = FloatLatent.SingleToUInt32Bits(LogZ) & SignificandMask;

    private static float Log2Approx(float x)
    {
        uint bits = FloatLatent.SingleToUInt32Bits(x);
        uint significand = bits & SignificandMask;
        uint highBit = significand > LogZSignificand ? 1u : 0u;
        int logInt = (int)((bits >> 23) + highBit) - 127;
        float normalized = FloatLatent.UInt32BitsToSingle(((0x7Fu ^ highBit) << 23) | significand);
        return logInt + LogA + normalized * (LogB + LogC * normalized);
    }

#if NET8_0_OR_GREATER
    private static Vector256<float> Log2Approx(Vector256<float> x)
    {
        var bits = x.AsInt32();
        var significand = bits & Vector256.Create((int)SignificandMask);
        // All ones (-1) where the scalar version's highBit is 1.
        var high = Vector256.GreaterThan(significand, Vector256.Create((int)LogZSignificand));
        var logInt = Vector256.ShiftRightLogical(bits, 23) - high - Vector256.Create(127);
        var exponent = Vector256.Create(0x7F << 23) ^ (high & Vector256.Create(1 << 23));
        var normalized = (exponent | significand).AsSingle();
        return Vector256.ConvertToSingle(logInt) + Vector256.Create(LogA)
            + normalized * (Vector256.Create(LogB) + Vector256.Create(LogC) * normalized);
    }
#endif

    private static float[] CreateOffsetBits()
    {
        var table = new float[65];
        for (int i = 0; i < table.Length; i++) table[i] = 64 - i;
        return table;
    }

    // ---------- weight quantization ----------

    /// <summary>
    /// Quantize bin counts to weights that sum to a power of 2. Returns that power's log,
    /// at most <paramref name="maxSizeLog"/> unless there are more bins than that allows.
    /// Mirrors Rust's <c>quantize_weights</c>.
    /// </summary>
    public int QuantizeWeights(int[] counts, int nBins, int totalCount, int maxSizeLog, uint[] weights)
    {
        if (nBins == 1)
        {
            weights[0] = 1;
            return 0;
        }

        int sizeLog = Math.Max(BitMath.BitLength((ulong)nBins - 1), maxSizeLog);
        int requiredSum = 1 << sizeLog;
        float multiplier = (float)requiredSum / totalCount;

        // Every bin gets a weight of 1; share out the rest in proportion to what each wants.
        float[] floatWeights = EncoderScratch.Ensure(ref _floatWeights, nBins);
        float desiredSurplus = 0f;
        for (int i = 0; i < nBins; i++)
        {
            float surplus = Math.Max(counts[i] * multiplier - 1f, 0f);
            floatWeights[i] = surplus;
            desiredSurplus += surplus;
        }
        float surplusMult = desiredSurplus == 0f ? 0f : (requiredSum - nBins) / desiredSurplus;
        int sum = 0;
        for (int i = 0; i < nBins; i++)
        {
            float w = 1f + floatWeights[i] * surplusMult;
            floatWeights[i] = w;
            weights[i] = (uint)(w + 0.5f);
            sum += (int)weights[i];
        }

        // Rounding may have made the sum off by a few; fix it up. One pass over the weights that
        // were rounded the wrong way is enough; later passes take any weight, so this always ends.
        for (int i = 0; sum > requiredSum; i++)
        {
            int k = i % nBins;
            if (weights[k] > 1 && (i >= nBins || weights[k] > floatWeights[k]))
            {
                weights[k]--;
                sum--;
            }
        }
        for (int i = 0; sum < requiredSum; i++)
        {
            int k = i % nBins;
            if (i >= nBins || weights[k] < floatWeights[k])
            {
                weights[k]++;
                sum++;
            }
        }

        // If every weight is divisible by 2^k, shrink the table.
        uint anyBits = 0;
        for (int i = 0; i < nBins; i++) anyBits |= weights[i];
        int shift = BitMath.TrailingZeroCount(anyBits);
        for (int i = 0; i < nBins; i++) weights[i] >>= shift;
        return sizeLog - shift;
    }
}
