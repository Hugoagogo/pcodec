// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// The values mode detection for floats looks at: magnitudes of a sample of the chunk's
/// normal numbers. f32 values are held as doubles, and <see cref="Round"/> brings every
/// arithmetic result back to f32, which gives the same results as f32 arithmetic.
/// </summary>
internal readonly struct FloatSample
{
    public readonly double[] Values;
    public readonly int N;
    public readonly bool IsF32;

    private FloatSample(double[] values, int n, bool isF32)
    {
        Values = values;
        N = n;
        IsF32 = isF32;
    }

    /// <summary>Explicit mantissa bits.</summary>
    public int PrecisionBits => IsF32 ? 23 : 52;

    public int LatentBits => IsF32 ? 32 : 64;

    /// <summary>Draw a sample; <see cref="N"/> is 0 if too few values are usable.</summary>
    public static FloatSample Choose(ReadOnlySpan<ulong> latents, bool isF32, EncoderScratch scratch)
    {
        int sampled = Sampling.ChooseModeSample(latents, scratch);
        double[] values = EncoderScratch.Ensure(ref scratch.FloatSample, sampled);
        int n = 0;
        for (int i = 0; i < sampled; i++)
        {
            ulong latent = scratch.ModeSample[i];
            double abs = Math.Abs(isF32
                ? FloatLatent.FromLatentOrderedF32((uint)latent)
                : FloatLatent.FromLatentOrderedF64(latent));
            // Infinities, NaNs and tiny floats can be compressed, but not learned from.
            // The comparisons are false for NaN.
            double smallest = isF32 ? 1.1754943508222875e-38 : 2.2250738585072014e-308;
            double largest = isF32 ? float.MaxValue * 0.5 : double.MaxValue * 0.5;
            if (abs >= smallest && abs <= largest) values[n++] = abs;
        }
        return new FloatSample(values, n >= Sampling.MinSample ? n : 0, isF32);
    }

    /// <summary>Round to the sample's own precision.</summary>
    public double Round(double x) => IsF32 ? (float)x : x;

    /// <summary>Bits of a value in the sample's own format.</summary>
    public ulong Bits(double x) =>
        IsF32 ? FloatLatent.SingleToUInt32Bits((float)x) : FloatLatent.DoubleToUInt64Bits(x);

    /// <summary>Trailing zeros of the mantissa, at most <see cref="PrecisionBits"/>.</summary>
    public int TrailingMantissaZeros(double x) => Math.Min(PrecisionBits, BitMath.TrailingZeroCount(Bits(x)));

    /// <summary>The unbiased exponent of a positive double; -1023 for 0.</summary>
    public static int Exponent(double x) => (int)(FloatLatent.DoubleToUInt64Bits(x) >> 52) - 1023;

    /// <summary>Round a value ≥ 0 to the nearest integer, halves up.</summary>
    public static double RoundToInt(double x)
    {
        double floor = Math.Floor(x);
        return x - floor >= 0.5 ? floor + 1 : floor;
    }
}

/// <summary>
/// Detects whether the floats look like multiples of some common base (0.1, 0.01, 1/7, 4096, …)
/// with small floating point errors, suitable for FloatMult mode.
/// </summary>
/// <remarks>
/// Mirrors Rust's <c>mode::float_mult::compute_bid</c>: three methods each propose a base,
/// and the one with the largest estimated savings on the sample wins.
/// </remarks>
internal static class FloatMultDetector
{
    private const int RequiredPrecisionBits = 6;
    private const double SnapThresholdAbsolute = 0.02;
    private const double SnapThresholdDecimalRelative = 0.01;
    private const int InterestingTrailingZeros = 5;
    private const double RequiredTrailingZerosFrequency = 0.5;
    private const double RequiredPowerOfTenFrequency = 0.5;
    private const double RequiredGcdPairFrequency = 0.001;
    private const int PowerOfTenMaxSampleN = 200;
    private const double PowerOfTenPValue = 0.01;
    private const double Log10Of2 = 0.301029995663981195;
    private const double RequiredBitsSavedPerNum = 0.5;

    /// <summary>A base with its inverse; whichever is exact was chosen first.</summary>
    internal readonly struct Config
    {
        public readonly double Base;
        public readonly double InvBase;

        public Config(double @base, double invBase)
        {
            Base = @base;
            InvBase = invBase;
        }
    }

    /// <summary>f64 detector. Returns latent-ordered base or null.</summary>
    public static ulong? DetectF64(ReadOnlySpan<ulong> latents) =>
        DetectBase(latents, isF32: false) is double b ? FloatLatent.ToLatentOrderedF64(b) : null;

    /// <summary>f32 detector. Returns latent-ordered base or null.</summary>
    public static ulong? DetectF32(ReadOnlySpan<ulong> latents) =>
        DetectBase(latents, isF32: true) is double b ? FloatLatent.ToLatentOrderedF32((float)b) : null;

    private static double? DetectBase(ReadOnlySpan<ulong> latents, bool isF32)
    {
        EncoderScratch scratch = EncoderScratch.Rent();
        FloatSample sample = FloatSample.Choose(latents, isF32, scratch);
        double? result = Detect(sample, scratch, out Config config) > 0 ? config.Base : null;
        EncoderScratch.Return(scratch);
        return result;
    }

    /// <summary>Returns the estimated bits saved per value over Classic; 0 if no base is worthwhile.</summary>
    public static double Detect(in FloatSample sample, EncoderScratch scratch, out Config config)
    {
        config = default;
        double best = 0;
        if (sample.N == 0) return best;

        if (TryPowersOfTen(sample, out Config candidate)) Consider(sample, scratch, candidate, ref best, ref config);
        if (TryTrailingZeros(sample, scratch, out candidate)) Consider(sample, scratch, candidate, ref best, ref config);
        if (TryEuclidean(sample, scratch, out candidate)) Consider(sample, scratch, candidate, ref best, ref config);
        return best;
    }

    private static void Consider(
        in FloatSample sample, EncoderScratch scratch, Config candidate, ref double best, ref Config config)
    {
        double saved = BitsSavedPerNum(sample, scratch, candidate);
        // Ties go to the later method, as in Rust.
        if (saved >= RequiredBitsSavedPerNum && saved >= best)
        {
            best = saved;
            config = candidate;
        }
    }

    private static double BitsSavedPerNum(in FloatSample sample, EncoderScratch scratch, Config config)
    {
        int precisionBits = sample.PrecisionBits;
        SavingsCounter savings = scratch.Savings;
        savings.Reset(sample.N);
        for (int i = 0; i < sample.N; i++)
        {
            double x = sample.Values[i];
            double mult = FloatSample.RoundToInt(sample.Round(x * config.InvBase));
            int exponent = FloatSample.Exponent(mult);
            int interBaseBits = exponent < 0 ? 0 : Math.Max(0, precisionBits - exponent);
            // Both are positive, so their bits are in the same order as their values.
            ulong approx = sample.Bits(mult * config.Base);
            ulong actual = sample.Bits(x);
            ulong absAdj = actual > approx ? actual - approx : approx - actual;
            // Assume P(adj) ≈ 1 / (2 · (adj² + 1)), so an adjustment costs 1 + 2 · log2|adj| bits.
            int adjBits = 1 + 2 * BitMath.BitLength(absAdj);
            savings.Add(FloatLatent.DoubleToUInt64Bits(mult), interBaseBits - adjBits);
        }
        return savings.BitsSavedPerNum(sample.N);
    }

    private static Config FromBase(in FloatSample sample, double b) => new Config(b, sample.Round(1.0 / b));

    private static Config FromInvBase(in FloatSample sample, double inv) => new Config(sample.Round(1.0 / inv), inv);

    // ---------- decimals too fine for the Euclidean algorithm ----------

    private static bool TryPowersOfTen(in FloatSample sample, out Config config)
    {
        double[] values = sample.Values;
        int n = Math.Min(sample.N, PowerOfTenMaxSampleN);
        int typicalLog10 = (int)Math.Log10(ChoosePivot(values, n));
        int minLog = Math.Min(typicalLog10 - (int)(sample.PrecisionBits * Log10Of2) + 1, -1);
        int maxLog = Math.Min(typicalLog10 - (int)(sample.PrecisionBits * Log10Of2 / 2.0) + 1, -1);
        double pValue = sample.Round(PowerOfTenPValue);

        for (int log = maxLog; log >= minLog; log--)
        {
            double invBase = sample.Round(PowerOf10(-log));
            int amenable = 0;
            for (int i = 0; i < n; i++)
            {
                double mult = sample.Round(values[i] * invBase);
                double distance = Math.Abs(mult - FloatSample.RoundToInt(mult));
                if (distance < pValue) amenable++;
            }
            if (amenable >= n * RequiredPowerOfTenFrequency)
            {
                config = FromInvBase(sample, invBase);
                return true;
            }
        }
        config = default;
        return false;
    }

    private static readonly double[] ExactPowersOf10 =
    {
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    };

    private static double PowerOf10(int exponent) =>
        exponent < ExactPowersOf10.Length ? ExactPowersOf10[exponent] : Math.Pow(10, exponent);

    /// <summary>As <see cref="SortUtils.ChoosePivot"/>: a typical value, cheaply.</summary>
    private static double ChoosePivot(double[] v, int n)
    {
        int a = n / 4, b = n / 2, c = n * 3 / 4;
        if (n < 8) return v[b];
        if (n < 50) return Median(v[a], v[b], v[c]);
        return Median(
            Median(v[a - 1], v[a], v[a + 1]),
            Median(v[b - 1], v[b], v[b + 1]),
            Median(v[c - 1], v[c], v[c + 1]));
    }

    private static double Median(double a, double b, double c) =>
        Math.Max(Math.Min(a, b), Math.Min(Math.Max(a, b), c));

    // ---------- multiples of an exact power of 2 ----------

    private static bool TryTrailingZeros(in FloatSample sample, EncoderScratch scratch, out Config config)
    {
        config = default;
        double[] values = sample.Values;
        int precisionBits = sample.PrecisionBits;

        // The greatest k such that 2^k divides all the floats with enough trailing zeros.
        int k = int.MaxValue;
        int count = 0;
        for (int i = 0; i < sample.N; i++)
        {
            int trailingZeros = sample.TrailingMantissaZeros(values[i]);
            if (trailingZeros >= InterestingTrailingZeros)
            {
                count++;
                k = Math.Min(k, FloatSample.Exponent(values[i]) - (precisionBits - trailingZeros));
            }
        }
        int required = Math.Max((int)Math.Ceiling(sample.N * RequiredTrailingZerosFrequency), Sampling.MinSample);
        if (count < required) return false;

        ulong[] multiples = EncoderScratch.Ensure(ref scratch.ModeSample, sample.N);
        int nMultiples = 0;
        for (int i = 0; i < sample.N; i++)
        {
            double x = values[i];
            int exponent = FloatSample.Exponent(x);
            int ownK = exponent - (precisionBits - sample.TrailingMantissaZeros(x));
            if (ownK >= k && exponent < k + sample.LatentBits)
            {
                ulong mantissa = (FloatLatent.DoubleToUInt64Bits(x) << 11) | 0x8000_0000_0000_0000UL;
                multiples[nMultiples++] = mantissa >> (63 - (exponent - k));
            }
        }
        if (nMultiples < required) return false;

        ulong intBase = IntMultDetector.ChooseCandidateBase(multiples, nMultiples, scratch, out _);
        double b = sample.Round(sample.Round(Math.Max(intBase, 1)) * Math.Pow(2, k));
        if (!(b > 0)) return false;
        config = FromBase(sample, b);
        return true;
    }

    // ---------- approximate Euclidean GCD ----------

    private static bool TryEuclidean(in FloatSample sample, EncoderScratch scratch, out Config config)
    {
        config = default;
        double raw = ApproxSampleGcd(sample, scratch);
        if (raw == 0) return false;
        double centered = CenterSampleBase(sample, raw);
        if (!(centered > 0) || double.IsInfinity(centered)) return false;
        config = SnapToIntReciprocal(sample, centered);
        return true;
    }

    /// <summary>A GCD that is common among pairs of the sample, or 0.</summary>
    private static double ApproxSampleGcd(in FloatSample sample, EncoderScratch scratch)
    {
        double[] values = sample.Values;
        double[] gcds = EncoderScratch.Ensure(ref scratch.PairGcds, sample.N / 2);
        int n = 0;
        for (int i = 0; i + 1 < sample.N; i += 2)
        {
            double gcd = ApproxPairGcd(sample, Math.Max(values[i], values[i + 1]), Math.Min(values[i], values[i + 1]));
            if (gcd != 0) gcds[n++] = gcd;
        }

        int required = 1 + (int)Math.Ceiling(sample.N * RequiredGcdPairFrequency);
        if (n < required) return 0;

        Array.Sort(gcds, 0, n);
        double tolerance = sample.Round(0.01);
        for (int tenths = 1; tenths <= 5; tenths += 2)
        {
            double candidate = gcds[(int)(tenths / 10.0 * n)];
            double maxDistance = sample.Round(tolerance * candidate);
            int similar = 0;
            for (int i = 0; i < n; i++)
            {
                if (Math.Abs(gcds[i] - candidate) < maxDistance) similar++;
            }
            if (similar >= required) return candidate;
        }
        return 0;
    }

    /// <summary>
    /// Approximate Euclidean GCD on a positive pair, tracking accumulated error.
    /// Returns 0 if the algorithm can't converge with the available precision.
    /// </summary>
    private static double ApproxPairGcd(in FloatSample sample, double greater, double lesser)
    {
        double machineEps = sample.IsF32 ? 1.1920928955078125e-07 : 2.220446049250313e-16; // 2^-precision
        double insignificant = sample.Round(greater * (machineEps * (1 << RequiredPrecisionBits)));
        if (lesser <= insignificant || lesser == greater) return 0;

        double a = greater, aErr = 0;
        double b = lesser, bErr = 0;
        while (true)
        {
            double prev = a;
            double ratio = FloatSample.RoundToInt(sample.Round(a / b));
            aErr = sample.Round(aErr + sample.Round(sample.Round(ratio * bErr) + sample.Round(a * machineEps)));
            a = Math.Abs(sample.Round(a - sample.Round(ratio * b)));

            if (a <= prev * (1.0 / 65536) || a <= aErr) return b;
            // The negated form also stops on NaN.
            if (a <= insignificant || !(a > aErr * (1 << RequiredPrecisionBits))) return 0;

            (a, b) = (b, a);
            (aErr, bErr) = (bErr, aErr);
        }
    }

    /// <summary>
    /// Refine the Euclidean-derived base by minimizing the weighted average
    /// deviation of <c>mult * base - x</c> over the sample.
    /// </summary>
    private static double CenterSampleBase(in FloatSample sample, double b)
    {
        double invBase = sample.Round(1.0 / b);
        double tweakSum = 0, tweakWeight = 0;
        for (int i = 0; i < sample.N; i++)
        {
            double x = sample.Values[i];
            double mult = FloatSample.RoundToInt(sample.Round(x * invBase));
            if (mult == 0.0) continue;
            int exponent = FloatSample.Exponent(mult);
            if (exponent < sample.PrecisionBits)
            {
                double overshoot = sample.Round(sample.Round(mult * b) - x);
                double weight = sample.PrecisionBits - exponent;
                tweakSum = sample.Round(tweakSum + sample.Round(weight * sample.Round(overshoot / mult)));
                tweakWeight = sample.Round(tweakWeight + weight);
            }
        }
        return sample.Round(b - sample.Round(tweakSum / tweakWeight));
    }

    /// <summary>
    /// If the inverse base is close to an integer (e.g., 7 for 1/7) or a
    /// power of 10, snap to that exact value; else keep the raw base.
    /// </summary>
    /// <remarks>
    /// Rust also snaps the inverse of a base over 50 to 0, which makes that base useless.
    /// We keep it, so on rare chunks we find a FloatMult base that Rust misses.
    /// </remarks>
    private static Config SnapToIntReciprocal(in FloatSample sample, double b)
    {
        double invBase = sample.Round(1.0 / b);
        double rounded = FloatSample.RoundToInt(invBase);
        if (Math.Abs(sample.Round(invBase - rounded)) < sample.Round(SnapThresholdAbsolute) && rounded > 0)
        {
            return FromInvBase(sample, rounded);
        }
        double decimalInvBase = sample.Round(Math.Pow(10, FloatLatent.RoundAwayF64(Math.Log10(invBase))));
        if (sample.Round(Math.Abs(sample.Round(invBase - decimalInvBase)) / invBase)
            < sample.Round(SnapThresholdDecimalRelative))
        {
            return FromInvBase(sample, decimalInvBase);
        }
        return FromBase(sample, b);
    }
}
