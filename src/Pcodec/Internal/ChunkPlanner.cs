// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Chooses a chunk's mode and delta encoding by looking at a small sample of it, like
/// the Rust reference does, so that the whole chunk is encoded only once.
/// </summary>
internal static class ChunkPlanner
{
    /// <summary>Lookback decodes slower than other encodings, so it has to earn its place.</summary>
    private const float LookbackRequiredByteSavingsPerN = 0.25f;

    private const int ThoroughMinSample = 2000;
    private static readonly int[] ThoroughConv1Orders = { 1, 2, 3, 8 };

    /// <summary>
    /// log2 of the number of histogram bins to start from. Mirrors Rust: the compression
    /// level itself, or less for chunks too small to make use of that many.
    /// </summary>
    public static int UnoptimizedBinsLog(int compressionLevel, int n)
    {
        int fastBinsLog = Math.Max(0, BitMath.FloorLog2((uint)n) - 4);
        return compressionLevel <= fastBinsLog
            ? compressionLevel
            : fastBinsLog + (compressionLevel - fastBinsLog) / 2;
    }

    /// <summary>Choose the mode; the delta fields of the result are left at NoOp.</summary>
    public static Encoder.ChunkOptions ChooseMode(ReadOnlySpan<ulong> latents, NumberType numberType, EncoderScratch scratch)
    {
        var options = new Encoder.ChunkOptions { Mode = ModeVariant.Classic };
        switch (numberType)
        {
            case NumberType.Float32:
            case NumberType.Float64:
                bool isF32 = numberType == NumberType.Float32;
                FloatSample sample = FloatSample.Choose(latents, isF32, scratch);
                double multSaved = FloatMultDetector.Detect(sample, scratch, out FloatMultDetector.Config config);
                double quantSaved = FloatQuantDetector.Detect(sample, scratch, out int k);
                if (quantSaved > 0 && quantSaved >= multSaved)
                {
                    options.Mode = ModeVariant.FloatQuant;
                    options.FloatQuantK = k;
                }
                else if (multSaved > 0)
                {
                    options.Mode = ModeVariant.FloatMult;
                    options.MultBase = isF32
                        ? FloatLatent.ToLatentOrderedF32((float)config.Base)
                        : FloatLatent.ToLatentOrderedF64(config.Base);
                    options.FloatMultInvBase = config.InvBase;
                }
                break;

            case NumberType.Float16:
                break;

            default:
                if (IntMultDetector.Detect(latents, scratch) is ulong intBase)
                {
                    options.Mode = ModeVariant.IntMult;
                    options.MultBase = intBase;
                }
                break;
        }
        return options;
    }

    /// <summary>
    /// Choose the delta encoding for the primary latents by estimating the compressed size
    /// of a sample under each candidate. A <paramref name="thorough"/> search takes a larger
    /// sample and tries more candidates; otherwise the choice is the Rust reference's.
    /// </summary>
    public static void ChooseDelta(
        ref Encoder.ChunkOptions options, ulong[] primary, int n, LatentType latentType, int unoptimizedBinsLog,
        bool thorough, EncoderScratch scratch)
    {
        int sampleN = Sampling.ChooseDeltaSample(primary, n, thorough ? ThoroughMinSample : 0, scratch);
        if (sampleN == 0) return;
        ulong[] sample = scratch.DeltaSample;
        ulong[] trial = EncoderScratch.Ensure(ref scratch.DeltaTrial, sampleN);
        int latentBits = LatentTypes.BitWidth(latentType);
        ulong mask = ulong.MaxValue >> (64 - latentBits);
        ulong mid = 1UL << (latentBits - 1);
        LatentVarEncoder trialVar = scratch.TrialVar;

        trialVar.Train(sample, 0, sampleN, latentType, unoptimizedBinsLog, scratch);
        float bestCost = EstimateBytes(trialVar, 0, null);

        float lookbackPenalty = thorough ? 0f : LookbackRequiredByteSavingsPerN * sampleN;
        if (bestCost > lookbackPenalty)
        {
            ulong[] lookbacks = EncoderScratch.Ensure(ref scratch.Lookbacks, sampleN);
            Array.Copy(sample, trial, sampleN);
            int nLookbacks = LookbackEncode.ChooseLookbacks(
                LookbackEncode.WindowNLogFor(sampleN), 0, trial, sampleN, mask, lookbacks, scratch.LookbackTables);
            LookbackEncode.EncodeInPlace(1, lookbacks, trial, sampleN, mask, mid, scratch.Moments);
            scratch.DeltaVar.Train(lookbacks, 0, nLookbacks, LatentType.U32, unoptimizedBinsLog, scratch);
            trialVar.Train(trial, 1, nLookbacks, latentType, unoptimizedBinsLog, scratch);
            float cost = EstimateBytes(trialVar, 1, scratch.DeltaVar) + lookbackPenalty;
            if (cost < bestCost)
            {
                bestCost = cost;
                options.LookbackWindowNLog = LookbackEncode.WindowNLogFor(n);
                options.LookbackStateNLog = 0;
            }
        }

        if (thorough && latentBits <= 32)
        {
            // Before the consecutive orders, which overwrite the sample.
            foreach (int order in ThoroughConv1Orders)
            {
                if (order >= sampleN) break;
                Conv1Encode.Conv1Config? config =
                    Conv1Encode.ChooseConfig(order, new ReadOnlySpan<ulong>(primary, 0, n), latentBits);
                if (config is null) continue;
                Array.Copy(sample, trial, sampleN);
                Conv1Encode.EncodeInPlace(config.Value, trial, sampleN, mask, mid, scratch.Moments);
                trialVar.Train(trial, order, sampleN - order, latentType, unoptimizedBinsLog, scratch);
                float cost = EstimateBytes(trialVar, order, null) + order * sizeof(int);
                if (cost < bestCost)
                {
                    bestCost = cost;
                    options.LookbackWindowNLog = 0;
                    options.Conv1Config = config;
                }
            }
        }

        int deltaN = sampleN;
        for (int order = 1; order <= Constants.MaxConsecutiveDeltaOrder; order++)
        {
            deltaN = ConsecutiveEncode.DifferencesInPlace(sample, deltaN);
            ConsecutiveEncode.ToggleCenter(sample, trial, deltaN, mask, mid);
            trialVar.Train(trial, 0, deltaN, latentType, unoptimizedBinsLog, scratch);
            float cost = EstimateBytes(trialVar, order, null);
            if (!(cost < bestCost))
            {
                // Cost is almost always convex in the order.
                if (thorough) continue;
                break;
            }
            bestCost = cost;
            options.ConsecutiveDeltaOrder = order;
            options.LookbackWindowNLog = 0;
            options.Conv1Config = null;
        }
    }

    /// <summary>Estimated size of a one-page chunk in Classic mode with these latent variables.</summary>
    private static float EstimateBytes(LatentVarEncoder primary, int primaryStateN, LatentVarEncoder? delta)
    {
        long metaBits = Constants.BitsToEncodeModeVariant + Constants.MaxDeltaEncodingBits + primary.ChunkMetaBits;
        long pageMetaBits = primary.PageMetaBits(primaryStateN);
        long bodyBits = (long)Math.Ceiling(primary.N * primary.AvgBitsPerLatent);
        if (delta is not null)
        {
            metaBits += delta.ChunkMetaBits;
            pageMetaBits += delta.PageMetaBits(0);
            bodyBits += (long)Math.Ceiling(delta.N * delta.AvgBitsPerLatent);
        }
        return (metaBits + 7) / 8 + (pageMetaBits + 7) / 8 + (bodyBits + 7) / 8;
    }
}
