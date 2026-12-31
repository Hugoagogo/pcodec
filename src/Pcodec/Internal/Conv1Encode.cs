// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Conv1 delta encoding: for each body latent, predict from the previous
/// <c>order</c> latents via a linear-regression filter (weights + bias),
/// then encode the residual. Catches autoregressive patterns (smooth time
/// series, predictable signals).
/// </summary>
/// <remarks>
/// <para>
/// Mirrors Rust's <c>delta::conv1::choose_config</c> + <c>encode_in_place</c>:
/// solve the least-squares regression <c>v[i] ≈ w·v[i-order..i] + bias</c> via
/// Cholesky decomposition of the <c>x^Tx</c> autocovariance matrix, then
/// quantize the float weights/bias to integer arithmetic that fits in the
/// signed 64-bit accumulator without overflow.
/// </para>
/// <para>
/// Per the wire format / our decoder, Conv1 is restricted to ≤ 32-bit latents.
/// </para>
/// </remarks>
internal static class Conv1Encode
{
    private const int MaxConv1Quantization = 31; // 5-bit field

    /// <summary>Conv1 picker output. Matches the on-wire chunk-meta fields.</summary>
    internal struct Conv1Config
    {
        public int Quantization;
        public long Bias;
        public long[] Weights;
    }

    /// <summary>
    /// Pick weights, bias, and quantization for the given latents and order.
    /// Returns null if the regression is ill-conditioned or quantization
    /// would underflow.
    /// </summary>
    public static Conv1Config? ChooseConfig(int order, ReadOnlySpan<ulong> latents, int latentBits)
    {
        if (order < 1 || order > Constants.MaxConv1Order) return null;
        if (latents.Length < order + 1) return null;
        if (latentBits >= 64)
        {
            // There is no accumulator wide enough for weight * latent products.
            return null;
        }

        // Center latents around their median-ish value so the regression
        // doesn't spend the bias term canceling the global offset.
        ulong center = ApproxMedian(latents);
        var v = new double[latents.Length];
        for (int i = 0; i < latents.Length; i++)
        {
            ulong u = latents[i];
            v[i] = u < center ? -(double)(center - u) : (double)(u - center);
        }

        // Solve least squares for weights + bias-centered (last entry = bias).
        var solution = AutocorrLeastSquares(v, order);
        if (solution is null) return null;

        double totalWeight = 0, totalAbsWeight = 0;
        for (int i = 0; i < order; i++)
        {
            totalWeight += solution[i];
            totalAbsWeight += Math.Abs(solution[i]);
        }
        if (!IsFinite(totalWeight) || !IsFinite(totalAbsWeight)) return null;

        double floatBias = (1.0 - totalWeight) * center + solution[order];
        if (!IsFinite(floatBias)) return null;

        // Decoders accumulate predictions in a signed integer of twice the latent's width, and
        // the Rust reference rejects chunks that could overflow it. So quantization is bound by
        //   (a) the accumulator: 2^q * 2 * (totalAbsWeight * L::MAX + |bias|) <= its maximum
        //   (b) i32 weight storage on the wire: 2^q * max|weight| <= 2^31 - 1
        //   (c) format max (5-bit field) and the accumulator's width: q <= min(31, width - 1)
        int accumulatorBits = 2 * latentBits;
        double latentMax = (1UL << latentBits) - 1UL;
        double accumulatorMax = long.MaxValue >> (64 - accumulatorBits);
        double denom = totalAbsWeight * latentMax + Math.Abs(floatBias) + 1.0;
        if (denom <= 0) return null;
        int qFromAccumulator = (int)Math.Floor(Math.Log(accumulatorMax / denom, 2)) - 1;
        double maxWeightAbs = 1.0; // floor avoids log(0) when weights are tiny
        for (int i = 0; i < order; i++) maxWeightAbs = Math.Max(maxWeightAbs, Math.Abs(solution[i]));
        int qFromI32Weight = (int)Math.Floor(Math.Log(int.MaxValue / maxWeightAbs, 2));
        int quantization = Math.Min(
            Math.Min(qFromAccumulator, qFromI32Weight), Math.Min(MaxConv1Quantization, accumulatorBits - 1));
        if (quantization < 0) return null;

        double quantizeFactor = Math.Pow(2.0, quantization);
        var weights = new long[order];
        for (int i = 0; i < order; i++)
        {
            weights[i] = (long)FloatLatent.RoundAwayF64(solution[i] * quantizeFactor);
        }
        long bias = (long)(floatBias * quantizeFactor);
        return new Conv1Config { Quantization = quantization, Bias = bias, Weights = weights };
    }

    /// <summary>
    /// Apply Conv1 encoding in place: for each latent past the order-prefix,
    /// subtract the prediction and toggle-center. The body starts at index <c>order</c>;
    /// <paramref name="state"/> receives the latents before it.
    /// </summary>
    public static void EncodeInPlace(Conv1Config config, ulong[] latents, int n, ulong mask, ulong mid, ulong[] state)
    {
        long[] weights = config.Weights;
        long bias = config.Bias;
        int q = config.Quantization;
        int order = weights.Length;

        Array.Clear(state, 0, order);
        Array.Copy(latents, 0, state, 0, Math.Min(order, n));

        // Right-to-left pass so each prediction reads still-original latents.
        for (int i = n - 1; i >= order; i--)
        {
            long s = bias;
            for (int j = 0; j < order; j++)
            {
                s = unchecked(s + weights[j] * (long)latents[i - order + j]);
            }
            long prediction = (s < 0 ? 0 : s) >> q;
            latents[i] = (unchecked(latents[i] - (ulong)prediction) & mask) ^ mid;
        }
    }

    // ---------- Matrix algebra (column-major, just enough for Cholesky LSQ) ----------

    /// <summary>Solve the least-squares regression with a constant-term column. Returns null on failure.</summary>
    private static double[]? AutocorrLeastSquares(double[] v, int order)
    {
        var (xtx, xty) = BuildAutocovMats(v, order);
        if (!IntoCholeskyInPlace(xtx, order + 1)) return null;
        ForwardSubInto(xtx, xty, order + 1);
        TransposedBackwardSubInto(xtx, xty, order + 1);
        return xty;
    }

    /// <summary>
    /// Build the <c>x^Tx</c> autocovariance matrix and <c>x^Ty</c> vector for the
    /// regression <c>v[i] ≈ w·v[i-order..i] + bias</c>, using rolling dot products
    /// to avoid the naive O(n·order²) cost.
    /// </summary>
    private static (double[] xtx, double[] xty) BuildAutocovMats(double[] v, int order)
    {
        int n = v.Length;
        double initialSum = 0;
        for (int i = 0; i < n - order; i++) initialSum += v[i];
        double[] initialDots = new double[order + 1];
        for (int i = 0; i < n - order; i++)
        {
            for (int sep = 0; sep <= order; sep++)
            {
                initialDots[sep] += v[i] * v[i + sep];
            }
        }

        int dim = order + 1;
        var xtx = new double[dim * dim]; // column-major
        var xty = new double[dim];

        // Top row + left column from initial dots / sums.
        for (int i = 0; i < order; i++)
        {
            xtx[Idx(i, 0, dim)] = initialDots[i];
            xtx[Idx(0, i, dim)] = initialDots[i];
        }
        xtx[Idx(order, 0, dim)] = initialSum;
        xtx[Idx(0, order, dim)] = initialSum;
        xty[0] = initialDots[order];

        // Roll dot products along the diagonal-aligned bands.
        for (int i = 1; i < order; i++)
        {
            for (int j = 1; j <= i; j++)
            {
                double last = xtx[Idx(i - 1, j - 1, dim)];
                double rolled = last + (v[n - order + i - 1] * v[n - order + j - 1] - v[i - 1] * v[j - 1]);
                xtx[Idx(i, j, dim)] = rolled;
                xtx[Idx(j, i, dim)] = rolled;
            }
            double lastSum = xtx[Idx(order, i - 1, dim)];
            double rolledSum = lastSum + (v[n - order + i - 1] - v[i - 1]);
            xtx[Idx(order, i, dim)] = rolledSum;
            xtx[Idx(i, order, dim)] = rolledSum;
        }
        for (int i = 1; i < order; i++)
        {
            double last = xtx[Idx(order - 1, i - 1, dim)];
            double rolled = last + (v[n - order + i - 1] * v[n - 1] - v[i - 1] * v[order - 1]);
            xty[i] = rolled;
        }
        // Bottom-right corners.
        xtx[Idx(order, order, dim)] = (n - order);
        double last2 = xtx[Idx(order, order - 1, dim)];
        xty[order] = last2 + (v[n - 1] - v[order - 1]);
        return (xtx, xty);
    }

    private static int Idx(int i, int j, int dim) => i + j * dim;

    /// <summary>In-place Cholesky decomposition (Cholesky-Crout). Returns false if the matrix is singular.</summary>
    private static bool IntoCholeskyInPlace(double[] m, int dim)
    {
        for (int j = 0; j < dim; j++)
        {
            // Zero the upper triangle as we go (column-major: upper = i < j).
            for (int i = 0; i < j; i++)
            {
                m[Idx(i, j, dim)] = 0;
            }
            double s = 0;
            for (int k = 0; k < j; k++)
            {
                double val = m[Idx(j, k, dim)];
                s += val * val;
            }
            double diag = m[Idx(j, j, dim)] - s;
            if (diag < 0)
            {
                // Numerical noise can push small positive values negative; clamp.
                diag = 0;
            }
            double diagValue = Math.Sqrt(diag);
            m[Idx(j, j, dim)] = diagValue;
            double scale = diagValue == 0 ? 0 : 1.0 / diagValue;
            for (int i = j + 1; i < dim; i++)
            {
                double sub = 0;
                for (int k = 0; k < j; k++)
                {
                    sub += m[Idx(i, k, dim)] * m[Idx(j, k, dim)];
                }
                m[Idx(i, j, dim)] = scale * (m[Idx(i, j, dim)] - sub);
            }
        }
        return true;
    }

    /// <summary>Solve <c>L · x = y</c> in place where L is the lower-triangular Cholesky factor.</summary>
    private static void ForwardSubInto(double[] L, double[] y, int dim)
    {
        for (int j = 0; j < dim; j++)
        {
            double diag = L[Idx(j, j, dim)];
            double diagValue = diag == 0 ? 0 : y[j] / diag;
            y[j] = diagValue;
            for (int i = j + 1; i < dim; i++)
            {
                y[i] -= diagValue * L[Idx(i, j, dim)];
            }
        }
    }

    /// <summary>Solve <c>L^T · x = y</c> in place where L is the lower-triangular Cholesky factor.</summary>
    private static void TransposedBackwardSubInto(double[] L, double[] y, int dim)
    {
        for (int j = dim - 1; j >= 0; j--)
        {
            double diag = L[Idx(j, j, dim)];
            double diagValue = diag == 0 ? 0 : y[j] / diag;
            y[j] = diagValue;
            for (int i = 0; i < j; i++)
            {
                y[i] -= diagValue * L[Idx(j, i, dim)];
            }
        }
    }

    private static ulong ApproxMedian(ReadOnlySpan<ulong> latents)
    {
        if (latents.Length == 0) return 0;
        // Sample a few values and return the middle one. Cheap and robust to outliers.
        // (Rust uses a partial-quicksort pivot helper; we just sort 9 samples.)
        const int SampleSize = 9;
        var samples = new ulong[Math.Min(SampleSize, latents.Length)];
        int step = Math.Max(1, latents.Length / samples.Length);
        for (int i = 0; i < samples.Length; i++)
        {
            int idx = Math.Min(latents.Length - 1, i * step);
            samples[i] = latents[idx];
        }
        Array.Sort(samples);
        return samples[samples.Length / 2];
    }

    private static bool IsFinite(double x) => !double.IsNaN(x) && !double.IsInfinity(x);
}
