// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;

namespace Clast.Pcodec.Internal;

/// <summary>
/// Appends bits to unmanaged memory, holding the unfinished bits in a register.
/// Every flush stores 8 bytes, so up to 8 bytes past the end get zeroed.
/// </summary>
internal unsafe struct BitPacker
{
    /// <summary>At most this many bits may be added between flushes.</summary>
    public const int MaxBitsPerFlush = 56;

    public byte* Dst;
    public int NBits;
    private ulong _pending;

    public BitPacker(byte* dst, uint bitsPastByte)
    {
        Dst = dst + (bitsPastByte >> 3);
        NBits = (int)(bitsPastByte & 7);
        _pending = *Dst & ((1UL << NBits) - 1);
    }

    /// <summary>Add a value that has no bits set beyond <paramref name="n"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Add(ulong value, int n)
    {
        _pending |= value << NBits;
        NBits += n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Flush()
    {
        Store(_pending);
        int bytes = NBits >> 3;
        Dst += bytes;
        _pending >>= bytes << 3;
        NBits &= 7;
    }

    /// <summary>Add and flush a value of up to 64 bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AddWide(ulong value, int n)
    {
        int lowBits = Math.Min(n, 32);
        Add(value & 0xFFFFFFFFUL, lowBits);
        Flush();
        Add((value >> 16) >> 16, n - lowBits);
        Flush();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Store(ulong value)
    {
        if (!BitConverter.IsLittleEndian) value = BinaryPrimitives.ReverseEndianness(value);
        Unsafe.WriteUnaligned(Dst, value);
    }
}
