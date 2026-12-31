// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// FloatQuant mode latent split: <c>primary = latent_ordered(num) >> k</c>,
/// <c>secondary = lowest_k_bits</c> (sign-flipped for negatives so that
/// exactly-quantized values produce <c>secondary == 0</c>).
/// Mirrors Rust's <c>mode::float_quant::split_latents</c>.
/// </summary>
internal static class FloatQuantSplit
{
    public static void Split(ReadOnlySpan<ulong> latents, int k, int latentBits, Span<ulong> primary, Span<ulong> secondary)
    {
        primary = primary.Slice(0, latents.Length);
        secondary = secondary.Slice(0, latents.Length);
        ulong lowestKBitsMax = (1UL << k) - 1UL;
        for (int i = 0; i < latents.Length; i++)
        {
            ulong num = latents[i];
            primary[i] = num >> k;
            // Latents below MID come from negative floats. For those, latent_ordered
            // inverts all bits, which flips low k bits from 0 to all-1s when the float is
            // exactly quantized; un-flip here so secondary == 0 for either sign.
            ulong flip = (num >> (latentBits - 1)) - 1UL; // 0 for positive, all ones for negative
            secondary[i] = (num ^ flip) & lowestKBitsMax;
        }
    }
}
