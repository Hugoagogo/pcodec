// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Detects whether the integer latents have a hidden multiplicative base
/// (i.e., values look like <c>k * base + small_noise</c>).
/// </summary>
/// <remarks>
/// Mirrors Rust's <c>mode::int_mult</c>:
/// 1. Sample latents and compute <c>gcd(b - a, c - a)</c> for triples a ≤ b ≤ c.
/// 2. Score each GCD that occurs with a z-test against the null hypothesis that integers
///    are uniform mod GCD, then estimate worst-case bits saved.
/// 3. Validate the best one against the sample's per-value savings.
/// </remarks>
internal static class IntMultDetector
{
    private const double ZetaOf2 = 1.6449340668482264; // π²/6
    private const double LcbRatio = 1.0;
    internal const double RequiredBitsSavedPerNum = 0.5;

    /// <summary>Returns the base, or null if IntMult isn't worthwhile.</summary>
    public static ulong? Detect(ReadOnlySpan<ulong> latents)
    {
        EncoderScratch scratch = EncoderScratch.Rent();
        ulong? result = Detect(latents, scratch);
        EncoderScratch.Return(scratch);
        return result;
    }

    public static ulong? Detect(ReadOnlySpan<ulong> latents, EncoderScratch scratch)
    {
        int sampleN = Sampling.ChooseModeSample(latents, scratch);
        if (sampleN < Sampling.MinSample) return null;
        ulong[] sample = scratch.ModeSample;

        ulong candidate = ChooseCandidateBase(sample, sampleN, scratch, out double bitsSavedPerAdj);
        if (candidate == 0) return null;

        SavingsCounter savings = scratch.Savings;
        savings.Reset(sampleN);
        for (int i = 0; i < sampleN; i++) savings.Add(sample[i] / candidate, bitsSavedPerAdj);
        return savings.BitsSavedPerNum(sampleN) > RequiredBitsSavedPerNum ? candidate : null;
    }

    /// <summary>
    /// The GCD with the best score among the sample's triples, or 0 if none is significant.
    /// </summary>
    public static ulong ChooseCandidateBase(ulong[] sample, int n, EncoderScratch scratch, out double bitsSaved)
    {
        int totalTriples = n / 3;
        ulong[] gcds = EncoderScratch.Ensure(ref scratch.Work, totalTriples);
        int nGcds = 0;
        for (int t = 0; t < totalTriples; t++)
        {
            ulong a = sample[3 * t];
            ulong b = sample[3 * t + 1];
            ulong c = sample[3 * t + 2];
            ulong lowest = Math.Min(a, Math.Min(b, c));
            // The lowest contributes a difference of 0, which doesn't change the GCD.
            ulong gcd = Gcd(Gcd(a - lowest, b - lowest), c - lowest);
            if (gcd > 1) gcds[nGcds++] = gcd;
        }

        Array.Sort(gcds, 0, nGcds);
        ulong best = 0;
        bitsSaved = 0;
        for (int i = 0; i < nGcds;)
        {
            int end = i + 1;
            while (end < nGcds && gcds[end] == gcds[i]) end++;
            double score = ScoreTripleGcd(gcds[i], end - i, totalTriples);
            if (score > bitsSaved)
            {
                bitsSaved = score;
                best = gcds[i];
            }
            i = end;
        }
        return best;
    }

    /// <summary>
    /// Bits saved per adjustment by a candidate GCD in the worst case, or 0 if there isn't
    /// enough evidence for it or it saves too little.
    /// </summary>
    private static double ScoreTripleGcd(double gcd, double triplesWithGcd, double totalTriples)
    {
        // 1. z-test against random null hypothesis. The "natural" per-triple
        //    probability of an exactly-matching GCD is 1/(ζ(2)·gcd²).
        double naturalProb = 1.0 / (ZetaOf2 * gcd * gcd);
        double stdev = Math.Sqrt(naturalProb * (1.0 - naturalProb) / totalTriples);
        double zScore = (triplesWithGcd / totalTriples - naturalProb) / stdev;
        if (zScore < 3.0) return 0;

        // 2. Lower confidence bound on observed triples. Multiply by ζ(2) to
        //    correct for the chance of having observed a multiple of GCD.
        double triplesLcb = triplesWithGcd - LcbRatio * Math.Sqrt(triplesWithGcd);
        if (triplesLcb <= 0) return 0;
        double congruenceProbLcb = Math.Min(1.0, ZetaOf2 * triplesLcb / totalTriples);

        // 3. Worst-case categorical entropy: assume the residue distribution
        //    has one concentrated mass at probability p, the rest uniform over
        //    GCD-1 categories. p satisfies p³ + (1-p)³/(GCD-1)² = congruence_prob_lcb.
        double gcdM1 = gcd - 1.0;
        double concentratedP = SolveConcentratedP(
            1.0 / (gcdM1 * gcdM1), congruenceProbLcb, 1.0 / gcd, Math.Pow(congruenceProbLcb, 1.0 / 3.0) + 2.220446049250313e-16);
        if (double.IsNaN(concentratedP)) return 0;
        double bitsSaved = Log2(gcd) - WorstCaseCategoricalEntropy(concentratedP, gcdM1);
        return bitsSaved < RequiredBitsSavedPerNum ? 0 : bitsSaved;
    }

    /// <summary>
    /// Root of <c>p³ + (1-p)³ · inv - target</c> in [lb, ub] by the method of false position;
    /// NaN if there is none.
    /// </summary>
    private static double SolveConcentratedP(double inv, double target, double lb, double ub)
    {
        const double xTolerance = 1e-4;
        double flb = Eval(lb, inv, target);
        double fub = Eval(ub, inv, target);
        if (flb > 0 || fub < 0) return double.NaN;

        while (ub - lb > xTolerance && fub - flb > 0)
        {
            double lbProp = 0.001 + 0.998 * fub / (fub - flb);
            double mid = lbProp * lb + (1.0 - lbProp) * ub;
            double fmid = Eval(mid, inv, target);
            if (fmid < 0) { lb = mid; flb = fmid; }
            else { ub = mid; fub = fmid; }
        }
        return (lb + ub) / 2.0;
    }

    private static double Eval(double p, double inv, double target)
    {
        double q = 1.0 - p;
        return p * p * p + q * q * q * inv - target;
    }

    /// <summary>Entropy of one category with probability p, and the rest uniform over the others.</summary>
    internal static double WorstCaseCategoricalEntropy(double p, double nCategoriesM1)
    {
        return SingleCategoryEntropy(p)
            + nCategoriesM1 * SingleCategoryEntropy((1.0 - p) / nCategoriesM1);
    }

    private static double SingleCategoryEntropy(double p) => p <= 0 || p >= 1 ? 0 : -p * Log2(p);

    private static double Log2(double x) => Math.Log(x) * 1.4426950408889634;

    private static ulong Gcd(ulong a, ulong b)
    {
        while (b != 0)
        {
            ulong t = a % b;
            a = b;
            b = t;
        }
        return a;
    }
}
