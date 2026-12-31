// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif

namespace Clast.Pcodec.Internal;

/// <summary>Consecutive delta encoding of latents held as ulongs.</summary>
internal static unsafe class ConsecutiveEncode
{
    /// <summary>
    /// Replace <paramref name="n"/> latents by their <c>n - 1</c> first-order differences,
    /// packed at the start. Returns the new length. Differences wrap at 64 bits; callers
    /// reduce them to the latent type with <see cref="ToggleCenter"/>.
    /// </summary>
    public static int DifferencesInPlace(ulong[] latentArray, int n)
    {
        if (n <= 1) return 0;
        int count = n - 1;
        fixed (ulong* p = latentArray)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Vector256.IsHardwareAccelerated)
            {
                // Writing index i after reading i and i + 1 never clobbers a later input.
                for (; i + 4 <= count; i += 4)
                {
                    (Vector256.Load(p + i + 1) - Vector256.Load(p + i)).Store(p + i);
                }
            }
#endif
            for (; i < count; i++) p[i] = unchecked(p[i + 1] - p[i]);
        }
        return count;
    }

    /// <summary>
    /// Copy latents, reducing them to the latent type and moving 0 to the middle of its
    /// range, so small negative and positive differences end up next to each other.
    /// </summary>
    public static void ToggleCenter(ulong[] source, ulong[] destination, int n, ulong mask, ulong mid)
    {
        fixed (ulong* src = source, dst = destination)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Vector256.IsHardwareAccelerated)
            {
                var vMask = Vector256.Create(mask);
                var vMid = Vector256.Create(mid);
                for (; i + 4 <= n; i += 4)
                {
                    ((Vector256.Load(src + i) & vMask) ^ vMid).Store(dst + i);
                }
            }
#endif
            for (; i < n; i++) dst[i] = (src[i] & mask) ^ mid;
        }
    }
}
