// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Encodes chunks: splits values into latent variables, delta-encodes and bins them, and
/// writes the result in the standalone or wrapped layout.
/// </summary>
internal static class Encoder
{
    /// <summary>
    /// Per-encode options. <see cref="Mode"/> determines the latent-split rule
    /// (Classic ⇒ no split; IntMult ⇒ primary = quotient by <see cref="MultBase"/>,
    /// secondary = remainder; FloatMult ⇒ primary = int_float_to_latent(round(num/base)),
    /// secondary = ULP adjustment toggle-centered).
    /// </summary>
    internal struct ChunkOptions
    {
        public ModeVariant Mode;
        /// <summary>For IntMult: the integer base. For FloatMult: <c>to_latent_ordered(base)</c>.</summary>
        public ulong MultBase;
        /// <summary>For FloatMult: the inverse to find multiples with; 0 to derive it from the base.</summary>
        public double FloatMultInvBase;
        /// <summary>For FloatQuant: number of low mantissa bits routed to the secondary latent.</summary>
        public int FloatQuantK;
        /// <summary>Consecutive delta order in [0, 7]; 0 means no Consecutive delta.</summary>
        public int ConsecutiveDeltaOrder;
        /// <summary>Lookback window log in [1, 24]; 0 means no Lookback delta. Mutually exclusive with Consecutive.</summary>
        public int LookbackWindowNLog;
        /// <summary>Lookback state log; required when <see cref="LookbackWindowNLog"/> &gt; 0.</summary>
        public int LookbackStateNLog;
        /// <summary>If non-null, use Conv1 delta encoding with these parameters. Mutually exclusive with Consecutive/Lookback.</summary>
        public Conv1Encode.Conv1Config? Conv1Config;
    }

    public static byte[] Encode(
        Span<ulong> latents,
        NumberType numberType,
        LatentType latentType,
        int consecutiveDeltaOrder = 0)
        => Encode(latents, numberType, latentType, new ChunkOptions
        {
            Mode = ModeVariant.Classic,
            ConsecutiveDeltaOrder = consecutiveDeltaOrder,
        });

    public static byte[] Encode(
        Span<ulong> latents,
        NumberType numberType,
        LatentType latentType,
        ChunkOptions options)
    {
        ValidateOptions(options, latentType);
        ValidateChunkSize(latents.Length);

        EncoderScratch scratch = EncoderScratch.Rent();
        latents.CopyTo(scratch.EnsureLatents(latents.Length));
        BitWriter w = scratch.Writer;
        w.Reset();
        WriteStandaloneHeader(w, numberType, latents.Length);
        if (latents.Length > 0)
        {
            EncodedChunk chunk = EncodeChunk(
                scratch, latents.Length, numberType, latentType, options, CompressOptions.DefaultCompressionLevel);
            WriteStandaloneChunk(w, chunk);
        }
        w.WriteAlignedByte(Constants.MagicTerminationByte);
        byte[] result = w.ToArray();
        EncoderScratch.Return(scratch);
        return result;
    }

    private static void ValidateOptions(in ChunkOptions options, LatentType latentType)
    {
        if (options.ConsecutiveDeltaOrder < 0 || options.ConsecutiveDeltaOrder > Constants.MaxConsecutiveDeltaOrder)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                $"Pco: consecutive delta order must be in [0, {Constants.MaxConsecutiveDeltaOrder}]; got {options.ConsecutiveDeltaOrder}");
        }
        if (options.LookbackWindowNLog > 0)
        {
            if (options.ConsecutiveDeltaOrder > 0)
            {
                throw new ArgumentException(
                    "Pco: Consecutive and Lookback delta encodings are mutually exclusive",
                    nameof(options));
            }
            if (options.LookbackStateNLog < 0 || options.LookbackStateNLog > options.LookbackWindowNLog)
            {
                throw new ArgumentException(
                    $"Pco: lookback state_n_log ({options.LookbackStateNLog}) must be in [0, window_n_log={options.LookbackWindowNLog}]",
                    nameof(options));
            }
        }
        if (options.Conv1Config.HasValue)
        {
            if (options.ConsecutiveDeltaOrder > 0 || options.LookbackWindowNLog > 0)
            {
                throw new ArgumentException(
                    "Pco: Conv1 delta encoding is mutually exclusive with Consecutive/Lookback",
                    nameof(options));
            }
            if (latentType == LatentType.U64)
            {
                throw new ArgumentException(
                    "Pco: Conv1 delta encoding cannot be used with 64-bit latents",
                    nameof(options));
            }
        }
        if (options.Mode == ModeVariant.IntMult && options.MultBase <= 1)
        {
            throw new ArgumentException(
                $"Pco: IntMult mode requires base > 1; got {options.MultBase}",
                nameof(options));
        }
        if (options.Mode == ModeVariant.FloatMult
            && latentType != LatentType.U32
            && latentType != LatentType.U64)
        {
            throw new ArgumentException(
                $"Pco: FloatMult mode only supports f32/f64 (got latent type {latentType})",
                nameof(options));
        }
        if (options.Mode == ModeVariant.FloatQuant)
        {
            int latentBitsCheck = LatentTypes.BitWidth(latentType);
            if (options.FloatQuantK < 1 || options.FloatQuantK >= latentBitsCheck)
            {
                throw new ArgumentException(
                    $"Pco: FloatQuant k must be in [1, {latentBitsCheck - 1}]; got {options.FloatQuantK}",
                    nameof(options));
            }
        }
    }

    // ---------- Chunk ----------

    /// <summary>
    /// A chunk that is ready to be written. Its latent variables live in the
    /// <see cref="EncoderScratch"/> it was encoded with, until that encodes another chunk.
    /// </summary>
    internal struct EncodedChunk
    {
        public ChunkOptions Options;
        public NumberType NumberType;
        public int LatentBits;
        public int N;
        public LatentVarEncoder Primary;
        public LatentVarEncoder? Secondary;
        public LatentVarEncoder? Delta;
        public ulong[] PrimaryMoments;
        public int PrimaryNMoments;
    }

    /// <summary>
    /// Encode the first <paramref name="n"/> &gt; 0 of <see cref="EncoderScratch.Latents"/>.
    /// Without <paramref name="fixedOptions"/>, mode and delta encoding are chosen from samples.
    /// </summary>
    internal static EncodedChunk EncodeChunk(
        EncoderScratch scratch, int n, NumberType numberType, LatentType latentType, ChunkOptions? fixedOptions, int compressionLevel,
        bool thoroughDeltaSearch = false)
    {
        int latentBits = LatentTypes.BitWidth(latentType);
        int binsLog = ChunkPlanner.UnoptimizedBinsLog(compressionLevel, n);
        ChunkOptions options = fixedOptions
            ?? ChunkPlanner.ChooseMode(new ReadOnlySpan<ulong>(scratch.Latents, 0, n), numberType, scratch);

        bool hasSecondary = SplitLatents(scratch, n, latentType, options);
        if (fixedOptions is null)
        {
            ChunkPlanner.ChooseDelta(ref options, scratch.Primary, n, latentType, binsLog, thoroughDeltaSearch, scratch);
        }

        var chunk = new EncodedChunk
        {
            Options = options,
            NumberType = numberType,
            LatentBits = latentBits,
            N = n,
            Primary = scratch.PrimaryVar,
            PrimaryMoments = scratch.Moments,
        };
        DeltaEncodeAndTrain(scratch, ref chunk, latentType, binsLog);
        if (hasSecondary)
        {
            // Secondary latents matter less for size, so spend less time on them.
            scratch.SecondaryVar.Train(
                scratch.Secondary, 0, n, latentType, Math.Min(binsLog, MaxSecondaryBinsLog), scratch);
            chunk.Secondary = scratch.SecondaryVar;
        }

        if (fixedOptions is null && MayExceedUncompressedSize(chunk, latentType))
        {
            chunk.Options = new ChunkOptions { Mode = ModeVariant.Classic };
            chunk.Primary.UseTrivialBin(scratch.Latents, n, latentType);
            chunk.PrimaryNMoments = 0;
            chunk.Secondary = null;
            chunk.Delta = null;
        }

        chunk.Delta?.EncodeBins();
        chunk.Primary.EncodeBins();
        chunk.Secondary?.EncodeBins();
        return chunk;
    }

    private const int MaxSecondaryBinsLog = 6;

    /// <summary>Fill the scratch's primary and (if the mode has them) secondary latents.</summary>
    private static bool SplitLatents(EncoderScratch scratch, int n, LatentType latentType, in ChunkOptions options)
    {
        var latents = new ReadOnlySpan<ulong>(scratch.Latents, 0, n);
        ulong[] primary = EncoderScratch.Ensure(ref scratch.Primary, n);
        if (options.Mode == ModeVariant.Classic)
        {
            latents.CopyTo(primary);
            return false;
        }

        ulong[] secondary = EncoderScratch.Ensure(ref scratch.Secondary, n);
        int latentBits = LatentTypes.BitWidth(latentType);
        switch (options.Mode)
        {
            case ModeVariant.IntMult:
                IntMultSplit.Split(latents, options.MultBase, latentBits, primary, secondary);
                break;
            case ModeVariant.FloatMult when latentType == LatentType.U32:
                float baseF = FloatLatent.FromLatentOrderedF32((uint)options.MultBase);
                float invBaseF = options.FloatMultInvBase != 0 ? (float)options.FloatMultInvBase : 1.0f / baseF;
                FloatMultSplit.SplitF32(latents, baseF, invBaseF, primary, secondary);
                break;
            case ModeVariant.FloatMult:
                double baseD = FloatLatent.FromLatentOrderedF64(options.MultBase);
                double invBaseD = options.FloatMultInvBase != 0 ? options.FloatMultInvBase : 1.0 / baseD;
                FloatMultSplit.SplitF64(latents, baseD, invBaseD, primary, secondary);
                break;
            case ModeVariant.FloatQuant:
                FloatQuantSplit.Split(latents, options.FloatQuantK, latentBits, primary, secondary);
                break;
            default:
                throw new NotSupportedException($"Pco: encoder mode {options.Mode} is not yet implemented");
        }
        return true;
    }

    private static void DeltaEncodeAndTrain(EncoderScratch scratch, ref EncodedChunk chunk, LatentType latentType, int binsLog)
    {
        ulong[] primary = scratch.Primary;
        ulong[] moments = scratch.Moments;
        int n = chunk.N;
        ulong mask = ulong.MaxValue >> (64 - chunk.LatentBits);
        ulong mid = 1UL << (chunk.LatentBits - 1);
        int bodyStart = 0;
        int bodyN = n;
        if (chunk.Options.Conv1Config is Conv1Encode.Conv1Config conv1)
        {
            chunk.PrimaryNMoments = conv1.Weights.Length;
            Conv1Encode.EncodeInPlace(conv1, primary, n, mask, mid, moments);
            bodyStart = Math.Min(conv1.Weights.Length, n);
            bodyN = n - bodyStart;
        }
        else if (chunk.Options.LookbackWindowNLog > 0)
        {
            int stateN = 1 << chunk.Options.LookbackStateNLog;
            if (moments.Length < stateN) chunk.PrimaryMoments = scratch.Moments = moments = new ulong[stateN];
            ulong[] lookbacks = EncoderScratch.Ensure(ref scratch.Lookbacks, n);
            bodyN = LookbackEncode.ChooseLookbacks(
                chunk.Options.LookbackWindowNLog, chunk.Options.LookbackStateNLog, primary, n, mask, lookbacks, scratch.LookbackTables);
            LookbackEncode.EncodeInPlace(stateN, lookbacks, primary, n, mask, mid, moments);
            bodyStart = n - bodyN;
            chunk.PrimaryNMoments = stateN;
            chunk.Delta = scratch.DeltaVar;
            chunk.Delta.Train(lookbacks, 0, bodyN, LatentType.U32, binsLog, scratch);
        }
        else if (chunk.Options.ConsecutiveDeltaOrder > 0)
        {
            chunk.PrimaryNMoments = chunk.Options.ConsecutiveDeltaOrder;
            for (int pass = 0; pass < chunk.PrimaryNMoments; pass++)
            {
                moments[pass] = bodyN > 0 ? primary[0] & mask : 0;
                bodyN = ConsecutiveEncode.DifferencesInPlace(primary, bodyN);
            }
            ConsecutiveEncode.ToggleCenter(primary, primary, bodyN, mask, mid);
        }
        chunk.Primary.Train(primary, bodyStart, bodyN, latentType, binsLog, scratch);
    }

    /// <summary>
    /// Whether the chunk could come out larger than storing the latents as they are. The
    /// choices were made on a sample, which may not have been representative.
    /// </summary>
    private static bool MayExceedUncompressedSize(in EncodedChunk chunk, LatentType latentType)
    {
        if (chunk.Options.Mode == ModeVariant.Classic
            && chunk.Options.ConsecutiveDeltaOrder == 0
            && chunk.Options.LookbackWindowNLog == 0
            && !chunk.Options.Conv1Config.HasValue)
        {
            return false;
        }

        long metaBits = Constants.BitsToEncodeModeVariant + Constants.MaxDeltaEncodingBits;
        long uncompressedBits = metaBits
            + Constants.BitsToEncodeAnsSizeLog + Constants.BitsToEncodeNBins
            + chunk.LatentBits + LatentTypes.OffsetBitsFieldWidth(latentType);
        long uncompressed = (uncompressedBits + 7) / 8 + ((long)chunk.N * chunk.LatentBits + 7) / 8;

        metaBits += chunk.Options.Mode switch
        {
            ModeVariant.Classic => 0,
            ModeVariant.FloatQuant => Constants.BitsToEncodeQuantizeK,
            _ => chunk.LatentBits,
        };
        metaBits += chunk.Primary.ChunkMetaBits;
        long pageMetaBits = chunk.Primary.PageMetaBits(chunk.PrimaryNMoments);
        long bodyBits = 7 + chunk.Primary.WorstCaseBodyBits;
        AddWorstCase(chunk.Delta, ref metaBits, ref pageMetaBits, ref bodyBits);
        AddWorstCase(chunk.Secondary, ref metaBits, ref pageMetaBits, ref bodyBits);
        return (metaBits + 7) / 8 + (pageMetaBits + 7) / 8 + (bodyBits + 7) / 8 > uncompressed;
    }

    private static void AddWorstCase(LatentVarEncoder? latentVar, ref long metaBits, ref long pageMetaBits, ref long bodyBits)
    {
        if (latentVar is null) return;
        metaBits += latentVar.ChunkMetaBits;
        pageMetaBits += latentVar.PageMetaBits(0);
        bodyBits += latentVar.WorstCaseBodyBits;
    }

    // ---------- Writing ----------

    /// <summary>
    /// Write a chunk in the standalone layout: preamble + chunk meta + page meta + page body.
    /// The caller writes the header before the first chunk and a terminator after the last.
    /// </summary>
    internal static void WriteStandaloneChunk(BitWriter w, in EncodedChunk chunk)
    {
        w.WriteAlignedByte((byte)chunk.NumberType);
        w.WriteBitsFromUInt64Up57((ulong)(chunk.N - 1), Constants.BitsToEncodeNEntries);
        WriteChunkMeta(w, chunk);
        WritePage(w, chunk);
    }

    /// <summary>Write the chunk-metadata block (mode + delta + per-var bin tables, byte-aligned at end).</summary>
    internal static void WriteChunkMeta(BitWriter w, in EncodedChunk chunk)
    {
        WriteModeBits(w, chunk.Options, chunk.LatentBits);
        WriteDeltaEncodingBits(w, chunk.Options);
        chunk.Delta?.WriteChunkMeta(w);
        chunk.Primary.WriteChunkMeta(w);
        chunk.Secondary?.WriteChunkMeta(w);
        w.FinishByte();
    }

    /// <summary>Write the page-meta + page-body block (single page per chunk in our encoder).</summary>
    internal static void WritePage(BitWriter w, in EncodedChunk chunk)
    {
        chunk.Delta?.WritePageMeta(w, default);
        chunk.Primary.WritePageMeta(w, new ReadOnlySpan<ulong>(chunk.PrimaryMoments, 0, chunk.PrimaryNMoments));
        chunk.Secondary?.WritePageMeta(w, default);
        w.FinishByte();

        // A delta-encoded variable has fewer latents than the page has numbers, so its last
        // batches come out short.
        for (int batchStart = 0; batchStart < chunk.N; batchStart += Constants.FullBatchN)
        {
            chunk.Delta?.WriteBatchBody(w, batchStart);
            chunk.Primary.WriteBatchBody(w, batchStart);
            chunk.Secondary?.WriteBatchBody(w, batchStart);
        }
        w.FinishByte();
    }

    private static void ValidateChunkSize(int n)
    {
        if (n > (1 << Constants.BitsToEncodeNEntries))
        {
            throw new ArgumentException(
                $"Pco: chunk size {n} exceeds the per-chunk maximum of {1 << Constants.BitsToEncodeNEntries}; " +
                "multi-chunk encoding is not yet supported");
        }
    }

    /// <summary>
    /// Write the .pco standalone header. Call once, before any chunk;
    /// <paramref name="nHint"/> is a best-effort total-element preallocation hint (0 = unknown).
    /// </summary>
    internal static void WriteStandaloneHeader(BitWriter w, NumberType numberType, int nHint)
    {
        w.WriteAlignedByte(Constants.MagicByte0);
        w.WriteAlignedByte(Constants.MagicByte1);
        w.WriteAlignedByte(Constants.MagicByte2);
        w.WriteAlignedByte(Constants.MagicByte3);
        w.WriteBitsFromUInt64Up57((ulong)Constants.CurrentStandaloneVersion, Constants.BitsToEncodeStandaloneVersion);
        w.WriteAlignedByte((byte)numberType);
        WriteNHintVarint(w, (ulong)nHint);
        w.WriteAlignedByte((byte)Constants.CurrentFormatMajor);
        w.WriteAlignedByte((byte)Constants.CurrentFormatMinor);
    }

    private static void WriteNHintVarint(BitWriter w, ulong n)
    {
        int power;
        if (n == 0)
        {
            power = 1;
        }
        else if (n <= uint.MaxValue)
        {
            power = BitMath.FloorLog2((uint)n) + 1;
        }
        else
        {
            power = 32 + BitMath.FloorLog2((uint)(n >> 32)) + 1;
        }
        w.WriteBitsFromUInt64Up57((ulong)(power - 1), Constants.BitsToEncodeVarintPower);
        w.WriteBitsFromUInt64(n, power);
        w.FinishByte();
    }

    private static void WriteModeBits(BitWriter w, ChunkOptions options, int latentBits)
    {
        switch (options.Mode)
        {
            case ModeVariant.Classic:
                w.WriteBitsFromUInt64Up57(0, Constants.BitsToEncodeModeVariant);
                break;
            case ModeVariant.IntMult:
                w.WriteBitsFromUInt64Up57(1, Constants.BitsToEncodeModeVariant);
                w.WriteBitsFromUInt64(options.MultBase, latentBits);
                break;
            case ModeVariant.FloatMult:
                w.WriteBitsFromUInt64Up57(2, Constants.BitsToEncodeModeVariant);
                w.WriteBitsFromUInt64(options.MultBase, latentBits);
                break;
            case ModeVariant.FloatQuant:
                w.WriteBitsFromUInt64Up57(3, Constants.BitsToEncodeModeVariant);
                w.WriteBitsFromUInt64Up57((ulong)options.FloatQuantK, Constants.BitsToEncodeQuantizeK);
                break;
            default:
                throw new NotSupportedException($"Pco: encoder mode {options.Mode} is not yet implemented");
        }
    }

    private static void WriteDeltaEncodingBits(BitWriter w, ChunkOptions options)
    {
        if (options.Conv1Config.HasValue)
        {
            var conv1 = options.Conv1Config.Value;
            w.WriteBitsFromUInt64Up57(3, Constants.BitsToEncodeDeltaEncodingVariant); // Conv1
            w.WriteBitsFromUInt64Up57((ulong)conv1.Quantization, Constants.BitsToEncodeDeltaConvQuantization);
            // Bias is i64; write as latent (bits + MID).
            ulong biasLatent = unchecked((ulong)conv1.Bias - 0x8000_0000_0000_0000UL);
            w.WriteBitsFromUInt64(biasLatent, 64);
            // n_weights - 1 in 5 bits.
            w.WriteBitsFromUInt64Up57((ulong)(conv1.Weights.Length - 1), Constants.BitsToEncodeDeltaConvNWeights);
            // Each weight is i32 (per the wire format); store as latent (bits + MID).
            foreach (long wt in conv1.Weights)
            {
                if (wt < int.MinValue || wt > int.MaxValue)
                {
                    throw new ArgumentException($"Pco: Conv1 weight {wt} exceeds 32-bit range");
                }
                uint weightLatent = unchecked((uint)((int)wt - int.MinValue));
                w.WriteBitsFromUInt64(weightLatent, 32);
            }
        }
        else if (options.LookbackWindowNLog > 0)
        {
            w.WriteBitsFromUInt64Up57(2, Constants.BitsToEncodeDeltaEncodingVariant); // Lookback
            w.WriteBitsFromUInt64Up57((ulong)(options.LookbackWindowNLog - 1), Constants.BitsToEncodeDeltaLookbackWindowNLog);
            w.WriteBitsFromUInt64Up57((ulong)options.LookbackStateNLog, Constants.BitsToEncodeDeltaLookbackStateNLog);
            w.WriteBool(false); // secondary_uses_delta=false
        }
        else if (options.ConsecutiveDeltaOrder == 0)
        {
            w.WriteBitsFromUInt64Up57(0, Constants.BitsToEncodeDeltaEncodingVariant); // NoOp
        }
        else
        {
            w.WriteBitsFromUInt64Up57(1, Constants.BitsToEncodeDeltaEncodingVariant); // Consecutive
            w.WriteBitsFromUInt64Up57((ulong)options.ConsecutiveDeltaOrder, Constants.BitsToEncodeDeltaEncodingOrder);
            w.WriteBool(false); // secondary_uses_delta=false (always for our encoder)
        }
    }
}
