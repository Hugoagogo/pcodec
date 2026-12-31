// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// FloatMult mode latent split: <c>primary = int_float_to_latent(round(num * inv_base))</c>,
/// <c>secondary = (to_latent_ordered(num) - to_latent_ordered(mult * base)).toggle_center()</c>.
/// Mirrors Rust's <c>mode::float_mult::split_latents</c>.
/// </summary>
internal static class FloatMultSplit
{
    /// <summary>f32 split of <c>to_latent_ordered(num)</c> values into (mults, adjs).</summary>
    public static void SplitF32(ReadOnlySpan<ulong> latents, float baseF, float invBase, Span<ulong> mults, Span<ulong> adjs)
    {
        const uint MID = 0x8000_0000u;
        mults = mults.Slice(0, latents.Length);
        adjs = adjs.Slice(0, latents.Length);
        for (int i = 0; i < latents.Length; i++)
        {
            uint numLatent = (uint)latents[i];
            float num = FloatLatent.FromLatentOrderedF32(numLatent);
            float mult = FloatLatent.RoundAwayF32(num * invBase);
            mults[i] = FloatLatent.IntFloatToLatentF32(mult);
            uint unadjLatent = FloatLatent.ToLatentOrderedF32(mult * baseF);
            adjs[i] = unchecked(numLatent - unadjLatent) ^ MID;
        }
    }

    /// <summary>f64 split of <c>to_latent_ordered(num)</c> values into (mults, adjs).</summary>
    public static void SplitF64(ReadOnlySpan<ulong> latents, double baseD, double invBase, Span<ulong> mults, Span<ulong> adjs)
    {
        const ulong MID = 0x8000_0000_0000_0000UL;
        mults = mults.Slice(0, latents.Length);
        adjs = adjs.Slice(0, latents.Length);
        for (int i = 0; i < latents.Length; i++)
        {
            ulong numLatent = latents[i];
            double num = FloatLatent.FromLatentOrderedF64(numLatent);
            double mult = FloatLatent.RoundAwayF64(num * invBase);
            mults[i] = FloatLatent.IntFloatToLatentF64(mult);
            ulong unadjLatent = FloatLatent.ToLatentOrderedF64(mult * baseD);
            adjs[i] = unchecked(numLatent - unadjLatent) ^ MID;
        }
    }
}
