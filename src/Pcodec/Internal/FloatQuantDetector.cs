// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Detects whether the float sample looks like quantized values (e.g., upcast
/// f32→f64 with the low 29 mantissa bits zero). Mirrors Rust's
/// <c>mode::float_quant::compute_bid</c>.
/// </summary>
internal static class FloatQuantDetector
{
    /// <summary>Threshold (bits saved per num) to commit to FloatQuant.</summary>
    private const double RequiredBitsSavedPerNum = 1.5;

    /// <summary>f32 detector. Returns the best k or null.</summary>
    public static int? DetectF32(ReadOnlySpan<ulong> latents) => Detect(latents, isF32: true);

    /// <summary>f64 detector. Returns the best k or null.</summary>
    public static int? DetectF64(ReadOnlySpan<ulong> latents) => Detect(latents, isF32: false);

    private static int? Detect(ReadOnlySpan<ulong> latents, bool isF32)
    {
        EncoderScratch scratch = EncoderScratch.Rent();
        FloatSample sample = FloatSample.Choose(latents, isF32, scratch);
        int? result = Detect(sample, scratch, out int k) > 0 ? k : null;
        EncoderScratch.Return(scratch);
        return result;
    }

    /// <summary>Returns the estimated bits saved per value over Classic; 0 if quantizing isn't worthwhile.</summary>
    public static double Detect(in FloatSample sample, EncoderScratch scratch, out int k)
    {
        k = 0;
        if (sample.N == 0) return 0;
        double savedPerInfrequentPrimary = EstimateBestK(sample, out k);
        if (savedPerInfrequentPrimary <= RequiredBitsSavedPerNum) return 0;

        SavingsCounter savings = scratch.Savings;
        savings.Reset(sample.N);
        for (int i = 0; i < sample.N; i++)
        {
            savings.Add(sample.Bits(sample.Values[i]) >> k, savedPerInfrequentPrimary);
        }
        double saved = savings.BitsSavedPerNum(sample.N);
        return saved > RequiredBitsSavedPerNum ? saved : 0;
    }

    private static double EstimateBestK(in FloatSample sample, out int bestK)
    {
        // atLeast[i] = count of samples with at least i trailing zeros in the mantissa.
        Span<int> atLeast = stackalloc int[53];
        atLeast.Clear();
        for (int i = 0; i < sample.N; i++) atLeast[sample.TrailingMantissaZeros(sample.Values[i])]++;
        for (int i = sample.PrecisionBits - 1; i >= 0; i--) atLeast[i] += atLeast[i + 1];

        // Pick the first local maximum of bits_saved = k - worst_case_entropy; later maxima
        // usually mean the primary distribution becomes degenerate.
        bestK = 0;
        double bestBitsSaved = 0.0;
        for (int k = 1; k <= sample.PrecisionBits; k++)
        {
            if (atLeast[k] == 0) break;
            double freq = (double)atLeast[k] / sample.N;
            double bitsSaved = k - IntMultDetector.WorstCaseCategoricalEntropy(freq, (1L << k) - 1L);
            if (bitsSaved <= bestBitsSaved) break;
            bestK = k;
            bestBitsSaved = bitsSaved;
        }
        return bestBitsSaved;
    }
}
