// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif

namespace Clast.Pcodec.Internal;

/// <summary>
/// Lookback delta encoding: for each body latent, picks a lookback distance
/// <c>k</c> (1..window_n) such that <c>latent[i] - latent[i-k]</c> is small,
/// then encodes the residual. Catches non-consecutive repeating patterns (e.g.,
/// time-series with periodicity > 1, dictionary-like data).
/// </summary>
/// <remarks>
/// Mirrors Rust's <c>delta::lookback::choose_lookbacks</c> + <c>encode_in_place</c>.
/// Three lookback-candidate sources combine per element:
///   * brute (slots 0..5): the first few lookback distances 1..6
///   * repeating (slots 6..9): recently-chosen lookbacks
///   * hash (slots 10..15): values matching by hash bucket at two coarsenesses
///                          so we can catch values that are close in magnitude
///                          even at a far lookback distance.
/// </remarks>
internal static unsafe class LookbackEncode
{
    private const int ProposedLookbacks = 16;
    private const int BruteLookbacks = 6;
    private const int RepeatingLookbacks = 4;
    /// <summary>Latents are hashed as they are, and again without their low 8 bits.</summary>
    private const int Coarseness = 8;
    private const ulong HashFnMul = 11400714819323197441UL; // ≈ 2^64 / φ

    private const int MinWindowNLog = 4;
    private const int MaxWindowNLog = 15;

    /// <summary>Search tables, reused between chunks.</summary>
    internal sealed class Tables
    {
        public int[] LastIndexByHash = Array.Empty<int>();
        public uint[] Counts = Array.Empty<uint>();
        /// <summary>Bit width of each of <see cref="Counts"/>, which changes less often.</summary>
        public int[] Goodness = Array.Empty<int>();
    }

    /// <summary>The window size log the encoder uses for a page of <paramref name="n"/> latents.</summary>
    public static int WindowNLogFor(int n) =>
        Math.Min(Math.Max(BitMath.BitLength((ulong)n - 1), MinWindowNLog), MaxWindowNLog);

    /// <summary>
    /// Choose a lookback per body latent, writing <c>n - stateN</c> of them to
    /// <paramref name="lookbacks"/>. Returns how many were written.
    /// </summary>
    public static int ChooseLookbacks(
        int windowNLog, int stateNLog, ulong[] latentArray, int n, ulong mask, ulong[] lookbacks, Tables tables)
    {
        int stateN = 1 << stateNLog;
        int windowN = 1 << windowNLog;
        if (n <= stateN) return 0;
        if (windowN < ProposedLookbacks)
        {
            throw new ArgumentException(
                $"Pco: lookback window_n ({windowN}) must be at least {ProposedLookbacks} during encoding",
                nameof(windowNLog));
        }

        int hashTableN = windowN * 2;
        int countsN = Math.Min(windowN, n);
        int[] hashArray = EncoderScratch.Ensure(ref tables.LastIndexByHash, 2 * hashTableN);
        uint[] countArray = EncoderScratch.Ensure(ref tables.Counts, countsN);
        int[] goodnessArray = EncoderScratch.Ensure(ref tables.Goodness, countsN);
        Array.Clear(hashArray, 0, 2 * hashTableN);
        for (int i = 0; i < countsN; i++)
        {
            countArray[i] = 1;
            goodnessArray[i] = 1;
        }

        int* proposed = stackalloc int[ProposedLookbacks];
        for (int i = 0; i < ProposedLookbacks; i++) proposed[i] = Math.Min(i + 1, stateN);


        int bestLookback = 1;
        int repeatingIdx = 0;
        int unusedBits = BitMath.LeadingZeroCount(mask);
        ulong hashMask = (ulong)hashTableN - 1;
        fixed (ulong* latents = latentArray)
        fixed (int* fineTable = hashArray)
        fixed (int* goodness = goodnessArray)
        {
            int* coarseTable = fineTable + hashTableN;
            for (int i = stateN; i < n; i++)
            {
                ulong l = latents[i];

                int brute = Math.Min(i, ProposedLookbacks);
                proposed[brute - 1] = brute;

                Propose(l, i, windowN, hashMask, fineTable, proposed, BruteLookbacks + RepeatingLookbacks);
                Propose(l >> Coarseness, i, windowN, hashMask, coarseTable, proposed, BruteLookbacks + RepeatingLookbacks + 3);

                // Goodness: how often this lookback was used, and how small the residual is.
                // Packed with the proposal so that ties go to the earliest one, and taking the
                // largest needs no unpredictable branch.
                int best;
#if NET8_0_OR_GREATER
                if (Vector256.IsHardwareAccelerated)
                {
                    var current = Vector256.Create(l);
                    best = MaxScore(
                        Scores(current, latents + i, goodness, proposed, unusedBits, Vector256.Create(15, 14, 13, 12, 11, 10, 9, 8)),
                        Scores(current, latents + i, goodness, proposed + 8, unusedBits, Vector256.Create(7, 6, 5, 4, 3, 2, 1, 0)));
                }
                else
#endif
                {
                    best = 0;
                    for (int p = 0; p < ProposedLookbacks; p++)
                    {
                        int lookback = proposed[p];
                        ulong other = latents[i - lookback];
                        // The absolute difference, wrapping around at the latent type's width.
                        long delta = unchecked((long)((l - other) << unusedBits));
                        long sign = delta >> 63;
                        delta = unchecked((delta ^ sign) - sign);
                        int g = goodness[lookback - 1] + BitMath.LeadingZeroCount((ulong)delta >> unusedBits);
                        best = Math.Max(best, g * ProposedLookbacks + (ProposedLookbacks - 1 - p));
                    }
                }
                int newBest = proposed[ProposedLookbacks - 1 - (best & (ProposedLookbacks - 1))];

                if (newBest != bestLookback) repeatingIdx++;
                proposed[BruteLookbacks + (repeatingIdx & (RepeatingLookbacks - 1))] = newBest;
                bestLookback = newBest;
                lookbacks[i - stateN] = (ulong)newBest;
                uint count = ++countArray[newBest - 1];
                if ((count & (count - 1)) == 0) goodness[newBest - 1]++;
            }
        }
        return n - stateN;
    }

#if NET8_0_OR_GREATER
    /// <summary>Scores of eight proposals; the same as the scalar code calculates.</summary>
    private static Vector256<int> Scores(
        Vector256<ulong> current, ulong* end, int* goodness, int* lookbacks, int unusedBits, Vector256<int> tieBreaker)
    {
        long l0 = lookbacks[0], l1 = lookbacks[1], l2 = lookbacks[2], l3 = lookbacks[3];
        long l4 = lookbacks[4], l5 = lookbacks[5], l6 = lookbacks[6], l7 = lookbacks[7];
        var bits = Vector256.Narrow(
            DifferenceBits(current, Vector256.Create(end[-l0], end[-l1], end[-l2], end[-l3]), unusedBits),
            DifferenceBits(current, Vector256.Create(end[-l4], end[-l5], end[-l6], end[-l7]), unusedBits));
        goodness--;
        var used = Vector256.Create(
            goodness[l0], goodness[l1], goodness[l2], goodness[l3], goodness[l4], goodness[l5], goodness[l6], goodness[l7]);
        var leadingZeros = Vector256.Create(64) - Vector256.Max(bits, Vector256<int>.Zero);
        return Vector256.ShiftLeft(used + leadingZeros, 4) + tieBreaker;
    }

    /// <summary>Bit length of the absolute differences, or something negative for 0.</summary>
    private static Vector256<long> DifferenceBits(Vector256<ulong> a, Vector256<ulong> b, int unusedBits)
    {
        var delta = Vector256.ShiftLeft(a - b, unusedBits).AsInt64();
        var sign = Vector256.LessThan(delta, Vector256<long>.Zero);
        var x = Vector256.ShiftRightLogical(((delta ^ sign) - sign).AsUInt64(), unusedBits);
        // Read the bit length off the exponent of a double. Clearing the bit below the
        // highest one keeps the conversion from rounding up to the next power of 2.
        x = Vector256.AndNot(x, Vector256.ShiftRightLogical(x, 1));
        return Vector256.ShiftRightLogical(Vector256.ConvertToDouble(x).AsInt64(), 52) - Vector256.Create(1022L);
    }

    private static int MaxScore(Vector256<int> a, Vector256<int> b)
    {
        var v = Vector256.Max(a, b);
        var half = Vector128.Max(v.GetLower(), v.GetUpper());
        half = Vector128.Max(half, Vector128.Shuffle(half, Vector128.Create(2, 3, 0, 1)));
        half = Vector128.Max(half, Vector128.Shuffle(half, Vector128.Create(1, 0, 3, 2)));
        return half.ToScalar();
    }
#endif

    /// <summary>Propose the last positions whose bucket is the same as, or next to, this one.</summary>
    private static void Propose(
        ulong bucket, int i, int windowN, ulong hashMask, int* lastIndexByHash, int* proposed, int slot)
    {
        int* own = lastIndexByHash + Hash(bucket, hashMask);
        int below = i - lastIndexByHash[Hash(unchecked(bucket - 1), hashMask)];
        int same = i - *own;
        int above = i - lastIndexByHash[Hash(unchecked(bucket + 1), hashMask)];
        proposed[slot] = below <= windowN ? below : Math.Min(slot, i);
        proposed[slot + 1] = same <= windowN ? same : Math.Min(slot + 1, i);
        proposed[slot + 2] = above <= windowN ? above : Math.Min(slot + 2, i);
        *own = i;
    }

    private static long Hash(ulong x, ulong hashMask)
    {
        x = unchecked((x ^ (x >> 32)) * HashFnMul);
        return (long)((x ^ (x >> 32)) & hashMask);
    }

    /// <summary>
    /// Apply lookback delta in place, then toggle-center. The body starts at index
    /// <paramref name="stateN"/>; <paramref name="state"/> receives the values before it.
    /// </summary>
    public static void EncodeInPlace(
        int stateN, ulong[] lookbacks, ulong[] latents, int n, ulong mask, ulong mid, ulong[] state)
    {
        for (int i = n - 1; i >= stateN; i--)
        {
            int lookback = (int)lookbacks[i - stateN];
            latents[i] = (unchecked(latents[i] - latents[i - lookback]) & mask) ^ mid;
        }

        // Pad state at the FRONT with zeros for the n < stateN case so the
        // decoder reconstructs cleanly.
        int realStateN = Math.Min(n, stateN);
        Array.Clear(state, 0, stateN);
        Array.Copy(latents, 0, state, stateN - realStateN, realStateN);
    }
}
