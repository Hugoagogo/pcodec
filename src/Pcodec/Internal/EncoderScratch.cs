// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Working memory for encoding one chunk. Every buffer grows on demand and is
/// reused by the next chunk on the same thread, so small chunks don't pay for
/// allocating (and zeroing) search tables each time.
/// </summary>
internal sealed class EncoderScratch
{
    /// <summary>Chunks beyond this size don't keep their buffers alive after encoding.</summary>
    private const int MaxRetainedN = 1 << 18;

    [ThreadStatic]
    private static EncoderScratch? t_cached;

    /// <summary>The chunk's values as latents, before any split.</summary>
    public ulong[] Latents = Array.Empty<ulong>();
    public ulong[] Primary = Array.Empty<ulong>();
    public ulong[] Secondary = Array.Empty<ulong>();
    /// <summary>The Lookback delta latent variable (one lookback per latent).</summary>
    public ulong[] Lookbacks = Array.Empty<ulong>();

    /// <summary>Partially sorted (destroyed) by <see cref="Histogram"/>.</summary>
    public ulong[] Work = Array.Empty<ulong>();

    // Delta selection: the contiguous sample, and a copy that gets delta encoded.
    public ulong[] DeltaSample = Array.Empty<ulong>();
    public ulong[] DeltaTrial = Array.Empty<ulong>();

    /// <summary>The primary latent variable's initial delta state.</summary>
    public ulong[] Moments = new ulong[Constants.MaxConv1Order];

    // Mode detection.
    public ulong[] ModeSample = Array.Empty<ulong>();
    public double[] FloatSample = Array.Empty<double>();
    public double[] PairGcds = Array.Empty<double>();
    public byte[] Visited = Array.Empty<byte>();
    public readonly SavingsCounter Savings = new SavingsCounter();

    public readonly Histogram Histogram = new Histogram();
    public readonly BinOptimizer BinOptimizer = new BinOptimizer();
    public readonly LookbackEncode.Tables LookbackTables = new LookbackEncode.Tables();

    public readonly LatentVarEncoder PrimaryVar = new LatentVarEncoder();
    public readonly LatentVarEncoder SecondaryVar = new LatentVarEncoder();
    public readonly LatentVarEncoder DeltaVar = new LatentVarEncoder();
    public readonly LatentVarEncoder TrialVar = new LatentVarEncoder();

    public readonly BitWriter Writer = new BitWriter();

    private int _maxN;

    /// <summary>Take this thread's scratch (or a new one, when it is already in use).</summary>
    public static EncoderScratch Rent()
    {
        EncoderScratch? scratch = t_cached;
        t_cached = null;
        return scratch ?? new EncoderScratch();
    }

    /// <summary>Give the scratch back. Not calling this (e.g. after an exception) is harmless.</summary>
    public static void Return(EncoderScratch scratch)
    {
        if (scratch._maxN <= MaxRetainedN)
        {
            t_cached = scratch;
        }
    }

    /// <summary>Make sure <see cref="Latents"/> holds at least <paramref name="n"/> values.</summary>
    public ulong[] EnsureLatents(int n)
    {
        _maxN = Math.Max(_maxN, n);
        return Ensure(ref Latents, n);
    }

    /// <summary>Grow <paramref name="buffer"/> to at least <paramref name="n"/> elements; contents are not kept.</summary>
    public static T[] Ensure<T>(ref T[] buffer, int n)
    {
        if (buffer.Length < n)
        {
            buffer = new T[Math.Max(n, 256)];
        }
        return buffer;
    }
}
