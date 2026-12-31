// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Picks the values that mode and delta selection look at. Mirrors Rust's
/// <c>sampling</c> module, including its random number generator, so both
/// implementations judge a chunk by the same values.
/// </summary>
internal static class Sampling
{
    public const int MinSample = 10;
    /// <summary>1 in this many values goes into a sample.</summary>
    private const int SampleRatio = 40;
    private const int DeltaTargetGroupN = 200;

    /// <summary>Target sample size, or 0 when there are too few values to learn from.</summary>
    private static int SampleN(int n) => n >= MinSample ? MinSample + (n - MinSample) / SampleRatio : 0;

    /// <summary>
    /// Draw the mode sample without replacement (Floyd's algorithm) into
    /// <see cref="EncoderScratch.ModeSample"/>. Returns its size; 0 if the chunk is too small.
    /// </summary>
    public static int ChooseModeSample(ReadOnlySpan<ulong> latents, EncoderScratch scratch)
    {
        int n = latents.Length;
        int target = SampleN(n);
        if (target == 0) return 0;

        ulong[] sample = EncoderScratch.Ensure(ref scratch.ModeSample, target);
        int visitedLen = (n + 7) / 8;
        byte[] visited = EncoderScratch.Ensure(ref scratch.Visited, visitedLen);
        Array.Clear(visited, 0, visitedLen);

        var rng = Xoroshiro128PlusPlus.Seed0;
        int count = 0;
        for (int j = n - target; j < n; j++)
        {
            int idx = (int)(rng.Next() % ((ulong)j + 1));
            if ((visited[idx >> 3] & (1 << (idx & 7))) != 0) idx = j;
            visited[idx >> 3] |= (byte)(1 << (idx & 7));
            sample[count++] = latents[idx];
        }
        return count;
    }

    /// <summary>
    /// Copy a few contiguous groups spread over the chunk into
    /// <see cref="EncoderScratch.DeltaSample"/>, so delta encodings can be judged with
    /// few unnatural jumps. The sample has at least <paramref name="minTarget"/> values, if
    /// there are that many. Returns the sample's size; 0 if the chunk is too small.
    /// </summary>
    public static int ChooseDeltaSample(ulong[] primary, int n, int minTarget, EncoderScratch scratch)
    {
        int target = SampleN(n);
        if (target == 0) return 0;
        target = Math.Max(target, Math.Min(minTarget, n));

        int groupN = Math.Min(DeltaTargetGroupN, n);
        int nGroups = (target + DeltaTargetGroupN - 1) / DeltaTargetGroupN;
        nGroups = Math.Min(nGroups, n / groupN);
        int size = groupN * nGroups;
        int stride = groupN + Math.Max(0, n - size) / (Math.Max(nGroups, 2) - 1);

        ulong[] sample = EncoderScratch.Ensure(ref scratch.DeltaSample, size);
        for (int g = 0; g < nGroups; g++)
        {
            Array.Copy(primary, stride * g, sample, groupN * g, groupN);
        }
        return size;
    }

    /// <summary>xoroshiro128++ as in Rust's <c>rand_xoshiro</c>.</summary>
    private struct Xoroshiro128PlusPlus
    {
        /// <summary><c>seed_from_u64(0)</c>: the first two outputs of SplitMix64 from 0.</summary>
        public static readonly Xoroshiro128PlusPlus Seed0 = new Xoroshiro128PlusPlus
        {
            _s0 = SplitMix64(0x9E3779B97F4A7C15UL),
            _s1 = SplitMix64(unchecked(2 * 0x9E3779B97F4A7C15UL)),
        };

        private ulong _s0;
        private ulong _s1;

        public ulong Next()
        {
            unchecked
            {
                ulong s0 = _s0, s1 = _s1;
                ulong result = Rotl(s0 + s1, 17) + s0;
                s1 ^= s0;
                _s0 = Rotl(s0, 49) ^ s1 ^ (s1 << 21);
                _s1 = Rotl(s1, 28);
                return result;
            }
        }

        private static ulong Rotl(ulong x, int k) => (x << k) | (x >> (64 - k));

        private static ulong SplitMix64(ulong z)
        {
            unchecked
            {
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                return z ^ (z >> 31);
            }
        }
    }
}

/// <summary>
/// Estimates how many bits per value a mode saves over Classic, by grouping a
/// sample by its primary latent. Primaries that repeat a lot would be memorized
/// as a bin of their own in Classic mode, so savings on them don't count.
/// Mirrors Rust's <c>est_bits_saved_per_num</c>.
/// </summary>
internal sealed class SavingsCounter
{
    private const int ClassicMemorizableBins = 256;

    private ulong[] _keys = Array.Empty<ulong>();
    private int[] _counts = Array.Empty<int>();
    private double[] _saved = Array.Empty<double>();
    private int _sizeLog;

    /// <summary>Start a new estimate over a sample of <paramref name="sampleN"/> values.</summary>
    public void Reset(int sampleN)
    {
        _sizeLog = BitMath.BitLength((ulong)sampleN) + 1;
        int size = 1 << _sizeLog;
        if (_keys.Length < size)
        {
            _keys = new ulong[size];
            _counts = new int[size];
            _saved = new double[size];
        }
        else
        {
            Array.Clear(_counts, 0, size);
        }
    }

    public void Add(ulong primary, double bitsSaved)
    {
        int mask = (1 << _sizeLog) - 1;
        int slot = (int)(unchecked(primary * 0x9E3779B97F4A7C15UL) >> (64 - _sizeLog));
        while (_counts[slot] != 0 && _keys[slot] != primary) slot = (slot + 1) & mask;
        if (_counts[slot]++ == 0)
        {
            _keys[slot] = primary;
            _saved[slot] = bitsSaved;
        }
        else
        {
            _saved[slot] += bitsSaved;
        }
    }

    public double BitsSavedPerNum(int sampleN)
    {
        int infrequentCutoff = Math.Max(1, sampleN / ClassicMemorizableBins);
        double sum = 0;
        for (int slot = 0; slot < 1 << _sizeLog; slot++)
        {
            int count = _counts[slot];
            if (count > 0 && count <= infrequentCutoff) sum += _saved[slot];
        }
        return sum / sampleN;
    }
}
