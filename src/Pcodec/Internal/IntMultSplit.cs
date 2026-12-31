// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// IntMult mode latent split: <c>primary = u / base</c>, <c>secondary = u % base</c>,
/// where <c>u</c> is the latent-ordered unsigned representation of the input.
/// Mirrors Rust's <c>mode::int_mult::split_latents</c>.
/// </summary>
internal static class IntMultSplit
{
    /// <summary>
    /// Split <paramref name="latents"/> into (mults, adjs) using the given base.
    /// <paramref name="multBase"/> must be &gt; 1 (callers enforce this).
    /// </summary>
    public static void Split(ReadOnlySpan<ulong> latents, ulong multBase, int latentBits, Span<ulong> mults, Span<ulong> adjs)
    {
        mults = mults.Slice(0, latents.Length);
        adjs = adjs.Slice(0, latents.Length);
#if NET8_0_OR_GREATER
        if (latentBits <= 32)
        {
            // For 32-bit u and base, the high half of u * ceil(2^64 / base) is exactly u / base.
            ulong reciprocal = ulong.MaxValue / multBase + 1;
            for (int i = 0; i < latents.Length; i++)
            {
                ulong u = latents[i];
                ulong mult = Math.BigMul(u, reciprocal, out _);
                mults[i] = mult;
                adjs[i] = u - mult * multBase;
            }
            return;
        }
#endif
        for (int i = 0; i < latents.Length; i++)
        {
            ulong u = latents[i];
            ulong mult = u / multBase;
            mults[i] = mult;
            adjs[i] = u - mult * multBase;
        }
    }
}
