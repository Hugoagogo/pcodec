// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

namespace Clast.Pcodec.Internal;

internal static class BitMath
{
    /// <summary>
    /// Returns floor(log2(x)). Caller must ensure x > 0; behavior with x == 0 is undefined.
    /// </summary>
    public static int FloorLog2(uint x)
    {
#if NET8_0_OR_GREATER
        return System.Numerics.BitOperations.Log2(x);
#else
        int n = 0;
        while ((x >>= 1) != 0)
        {
            n++;
        }
        return n;
#endif
    }

    /// <summary>Number of leading zero bits; 64 for 0.</summary>
    public static int LeadingZeroCount(ulong x)
    {
#if NET8_0_OR_GREATER
        return System.Numerics.BitOperations.LeadingZeroCount(x);
#else
        if (x == 0) return 64;
        int n = 0;
        if ((x & 0xFFFFFFFF00000000UL) == 0) { n += 32; x <<= 32; }
        if ((x & 0xFFFF000000000000UL) == 0) { n += 16; x <<= 16; }
        if ((x & 0xFF00000000000000UL) == 0) { n += 8; x <<= 8; }
        if ((x & 0xF000000000000000UL) == 0) { n += 4; x <<= 4; }
        if ((x & 0xC000000000000000UL) == 0) { n += 2; x <<= 2; }
        if ((x & 0x8000000000000000UL) == 0) { n += 1; }
        return n;
#endif
    }

    /// <summary>Number of trailing zero bits; 64 for 0.</summary>
    public static int TrailingZeroCount(ulong x)
    {
#if NET8_0_OR_GREATER
        return System.Numerics.BitOperations.TrailingZeroCount(x);
#else
        return x == 0 ? 64 : 63 - LeadingZeroCount(x & unchecked(0UL - x));
#endif
    }

    /// <summary>Bits needed to represent x; 0 for 0.</summary>
    public static int BitLength(ulong x) => 64 - LeadingZeroCount(x);
}
