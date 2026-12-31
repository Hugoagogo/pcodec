// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif

namespace Clast.Pcodec.Internal;

/// <summary>
/// Count-balanced histogram of a latent variable: up to <c>2^nBinsLog</c> bins with
/// tight, exclusive ranges and exact counts, the input to <see cref="BinOptimizer"/>.
/// </summary>
/// <remarks>
/// Mirrors Rust's <c>histograms::histogram</c>. A quicksort that stops recursing as soon
/// as a slice falls inside one bin, so it costs O(n · nBinsLog) rather than a full sort.
/// </remarks>
internal sealed unsafe class Histogram
{
    public int[] Counts = Array.Empty<int>();
    public ulong[] Lowers = Array.Empty<ulong>();
    public ulong[] Uppers = Array.Empty<ulong>();
    public int NBins;

    private ulong _n;
    private int _nBinsLog;
    private int _applied;
    private int _nextAvailableBin;

    private bool _hasIncomplete;
    private int _incompleteCount;
    private ulong _incompleteLower;
    private ulong _incompleteUpper;

    /// <summary>A bound on a slice's values; tight if some value in the slice equals it.</summary>
    private readonly struct Bound
    {
        public readonly ulong Value;
        public readonly bool Tight;

        public Bound(ulong value, bool tight)
        {
            Value = value;
            Tight = tight;
        }
    }

    /// <summary>
    /// Build the histogram of <paramref name="n"/> &gt; 0 latents, reordering them.
    /// <paramref name="maxLatent"/> is the latent type's largest value.
    /// </summary>
    public void Build(ulong[] latents, int n, int nBinsLog, ulong maxLatent)
    {
        int maxBins = 1 << nBinsLog;
        if (Counts.Length < maxBins)
        {
            Counts = new int[maxBins];
            Lowers = new ulong[maxBins];
            Uppers = new ulong[maxBins];
        }
        NBins = 0;
        _n = (ulong)n;
        _nBinsLog = nBinsLog;
        _applied = 0;
        _nextAvailableBin = 0;
        _hasIncomplete = false;

        fixed (ulong* p = latents)
        {
            if (AllEqual(p, n))
            {
                // Common for secondary latents: every value sits exactly on the grid.
                Counts[0] = n;
                Lowers[0] = p[0];
                Uppers[0] = p[0];
                NBins = 1;
                return;
            }
            int badPivotLimit = 1 + BitMath.FloorLog2((uint)n + 1);
            Recurse(p, n, new Bound(0, false), new Bound(maxLatent, false), badPivotLimit);
        }
    }

    private int BinIdx(int cumulativeCount) => (int)(((ulong)cumulativeCount << _nBinsLog) / _n);

    /// <summary>How many latents belong in bins up to and including <paramref name="binIdx"/>.</summary>
    private int CumulativeCount(int binIdx) =>
        (int)((((ulong)binIdx + 1) * _n + (1UL << _nBinsLog) - 1) >> _nBinsLog);

    private void ApplyIncomplete(ulong* latents, int n, Bound lower, Bound upper)
    {
        if (n == 0) return;

        ulong lo = lower.Value, hi = upper.Value;
        bool needLower = !_hasIncomplete && !lower.Tight;
        if (needLower || !upper.Tight)
        {
            MinMax(latents, n, out ulong min, out ulong max);
            if (needLower) lo = min;
            if (!upper.Tight) hi = max;
        }
        if (_hasIncomplete)
        {
            _incompleteCount += n;
        }
        else
        {
            _hasIncomplete = true;
            _incompleteCount = n;
            _incompleteLower = lo;
        }
        _incompleteUpper = hi;
        _applied += n;
    }

    private bool CompleteBin(int binIdx)
    {
        if (!_hasIncomplete) return false;
        _nextAvailableBin = binIdx + 1;
        Counts[NBins] = _incompleteCount;
        Lowers[NBins] = _incompleteLower;
        Uppers[NBins] = _incompleteUpper;
        NBins++;
        _hasIncomplete = false;
        return true;
    }

    private void ApplyConstantRun(ulong* latents, int n)
    {
        int start = _applied;
        int binIdx = BinIdx(start + n / 2);
        if (binIdx > _nextAvailableBin)
        {
            // The previous bin is still free: close the pending one early, or use it.
            int spare = binIdx - 1;
            if (!CompleteBin(spare)) binIdx = spare;
        }
        var bound = new Bound(latents[0], true);
        ApplyIncomplete(latents, n, bound, bound);
        if (start + n >= CumulativeCount(binIdx)) CompleteBin(binIdx);
    }

    private void ApplySorted(ulong* latents, int n)
    {
        while (n > 0)
        {
            int targetBin = BinIdx(_applied);
            int targetI = CumulativeCount(targetBin) - _applied;
            if (targetI >= n)
            {
                ApplyIncomplete(latents, n, new Bound(latents[0], true), new Bound(latents[n - 1], true));
                if (targetI == n) CompleteBin(targetBin);
                return;
            }

            int l = targetI - 1;
            int r = targetI;
            ulong x = latents[l];
            while (l > 0 && latents[l - 1] == x) l--;
            while (r < n && latents[r] == x) r++;
            if (l > 0)
            {
                ApplyIncomplete(latents, l, new Bound(latents[0], true), new Bound(latents[l - 1], true));
            }
            ApplyConstantRun(latents + l, r - l);
            latents += r;
            n -= r;
        }
    }

    private void Recurse(ulong* latents, int n, Bound lb, Bound ub, int badPivotLimit)
    {
        while (n > 0)
        {
            int targetBin = BinIdx(_applied);
            int targetCount = CumulativeCount(targetBin);
            int end = _applied + n;
            if (end <= targetCount)
            {
                ApplyIncomplete(latents, n, lb, ub);
                if (end == targetCount) CompleteBin(targetBin);
                return;
            }
            if (lb.Value == ub.Value || n == 1)
            {
                ApplyConstantRun(latents, n);
                return;
            }

            ulong pivot = SortUtils.ChoosePivot(latents, n);
            Bound lhsUb, rhsLb;
            if (pivot > lb.Value)
            {
                lhsUb = new Bound(pivot - 1, false);
                rhsLb = new Bound(pivot, true);
            }
            else
            {
                lhsUb = new Bound(pivot, true);
                pivot++;
                rhsLb = new Bound(pivot, false);
            }

            int lhsN = SortUtils.Partition(latents, n, pivot);
            int rhsN = n - lhsN;
            if (1 + Math.Min(lhsN, rhsN) < n / 8)
            {
                if (--badPivotLimit == 0)
                {
                    SortUtils.HeapSort(latents, n);
                    ApplySorted(latents, n);
                    return;
                }
                SortUtils.BreakPatterns(latents, lhsN);
                SortUtils.BreakPatterns(latents + lhsN, rhsN);
            }

            Recurse(latents, lhsN, lb, lhsUb, badPivotLimit);
            latents += lhsN;
            n = rhsN;
            lb = rhsLb;
        }
    }

    private static bool AllEqual(ulong* p, int n)
    {
        ulong first = p[0];
        int i = 1;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated)
        {
            var target = Vector256.Create(first);
            for (; i + 4 <= n; i += 4)
            {
                if (Vector256.Load(p + i) != target) return false;
            }
        }
#endif
        for (; i < n; i++)
        {
            if (p[i] != first) return false;
        }
        return true;
    }

    private static void MinMax(ulong* p, int n, out ulong min, out ulong max)
    {
        ulong lo = p[0], hi = p[0];
        int i = 1;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && n >= 8)
        {
            var vlo = Vector256.Load(p);
            var vhi = vlo;
            for (i = 4; i + 4 <= n; i += 4)
            {
                var v = Vector256.Load(p + i);
                vlo = Vector256.Min(vlo, v);
                vhi = Vector256.Max(vhi, v);
            }
            for (int k = 0; k < 4; k++)
            {
                lo = Math.Min(lo, vlo.GetElement(k));
                hi = Math.Max(hi, vhi.GetElement(k));
            }
        }
#endif
        for (; i < n; i++)
        {
            ulong v = p[i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        min = lo;
        max = hi;
    }
}
