// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>Quicksort building blocks. Mirrors Rust's <c>sort_utils</c>.</summary>
internal static unsafe class SortUtils
{
    /// <summary>Median of three, or (for 50 or more values) of three medians of three neighbours.</summary>
    public static ulong ChoosePivot(ulong* v, int n)
    {
        int a = n / 4, b = n / 2, c = (int)((long)n * 3 / 4);
        if (n < 8) return v[b];
        if (n < 50) return Median(v[a], v[b], v[c]);
        return Median(
            Median(v[a - 1], v[a], v[a + 1]),
            Median(v[b - 1], v[b], v[b + 1]),
            Median(v[c - 1], v[c], v[c + 1]));
    }

    private static ulong Median(ulong a, ulong b, ulong c) =>
        Math.Max(Math.Min(a, b), Math.Min(Math.Max(a, b), c));

    /// <summary>Move values below <paramref name="pivot"/> to the front; returns how many there are.</summary>
    public static int Partition(ulong* v, int n, ulong pivot)
    {
        // Lomuto partitioning without a data-dependent branch.
        ulong* left = v;
        ulong* end = v + n;
        for (ulong* p = v; p < end; p++)
        {
            ulong value = *p;
            *p = *left;
            *left = value;
            left += value < pivot ? 1 : 0;
        }
        return (int)(left - v);
    }

    /// <summary>Scatter a few values to break patterns that cause imbalanced partitions.</summary>
    public static void BreakPatterns(ulong* v, int n)
    {
        if (n < 8) return;
        ulong seed = (ulong)n;
        int modulus = 1 << BitMath.BitLength((ulong)n - 1);
        int pos = n / 4 * 2;
        for (int i = 0; i < 3; i++)
        {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            int other = (int)seed & (modulus - 1);
            if (other >= n) other -= n;
            (v[pos - 1 + i], v[other]) = (v[other], v[pos - 1 + i]);
        }
    }

    /// <summary>Guaranteed O(n log n) sort for inputs that defeat the quicksort's pivots.</summary>
    public static void HeapSort(ulong* v, int n)
    {
        for (int i = n / 2 - 1; i >= 0; i--) SiftDown(v, n, i);
        for (int i = n - 1; i > 0; i--)
        {
            (v[0], v[i]) = (v[i], v[0]);
            SiftDown(v, i, 0);
        }
    }

    private static void SiftDown(ulong* v, int n, int node)
    {
        ulong value = v[node];
        while (true)
        {
            int child = 2 * node + 1;
            if (child >= n) break;
            if (child + 1 < n && v[child] < v[child + 1]) child++;
            if (value >= v[child]) break;
            v[node] = v[child];
            node = child;
        }
        v[node] = value;
    }
}
