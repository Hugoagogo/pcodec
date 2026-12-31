// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;

namespace Clast.Pcodec.Internal;

/// <summary>
/// tANS encoder. Mirror of <see cref="AnsDecoder"/>: encodes bin indices in REVERSE
/// element order. For each symbol the low bits of the current state are emitted, and
/// the caller writes them out in forward order at the end.
/// </summary>
internal sealed unsafe class AnsEncoder
{
    /// <summary>
    /// How to encode one symbol from <c>state</c> in [table_size, 2 · table_size):
    /// emit the low <c>bits = (state + DeltaBits) >> 16</c> bits, then move to
    /// <c>NextStates[NextStateBase + (state >> bits)]</c>.
    /// </summary>
    internal struct SymbolInfo
    {
        public uint DeltaBits;
        public int NextStateBase;
    }

    private SymbolInfo[] _infos = Array.Empty<SymbolInfo>();
    private ushort[] _nextStates = Array.Empty<ushort>();
    private ushort[] _stateSymbols = Array.Empty<ushort>();
    private int[] _fill = Array.Empty<int>();

    public int SizeLog { get; private set; }

    public void Build(int sizeLog, uint[] weights, int nSymbols)
    {
        SizeLog = sizeLog;
        int tableSize = 1 << sizeLog;
        SymbolInfo[] infos = EncoderScratch.Ensure(ref _infos, nSymbols);
        int[] fill = EncoderScratch.Ensure(ref _fill, nSymbols);
        ushort[] nextStates = EncoderScratch.Ensure(ref _nextStates, tableSize);
        ushort[] stateSymbols = EncoderScratch.Ensure(ref _stateSymbols, tableSize);

        int start = 0;
        for (int s = 0; s < nSymbols; s++)
        {
            uint weight = weights[s];
            // state >> bits must land in [weight, 2 · weight), so states from the cutoff
            // up emit one more bit than those below it.
            int minBits = sizeLog - BitMath.FloorLog2(2 * weight - 1);
            uint cutoff = (2 * weight) << minBits;
            infos[s] = new SymbolInfo
            {
                DeltaBits = ((uint)(minBits + 1) << 16) - cutoff,
                NextStateBase = start - (int)weight,
            };
            fill[s] = start;
            start += (int)weight;
        }

        AnsDecoder.SpreadStateSymbols(sizeLog, new ReadOnlySpan<uint>(weights, 0, nSymbols), stateSymbols);
        for (int i = 0; i < tableSize; i++)
        {
            nextStates[fill[stateSymbols[i]]++] = (ushort)(tableSize + i);
        }
    }

    /// <summary>
    /// Encode <paramref name="n"/> symbols from last to first. <c>dst[i]</c> receives the bits
    /// to write for symbol <c>i</c>, with their count in the bits above 16.
    /// </summary>
    public void EncodeReverse(ushort* symbols, int n, uint* dst, uint[] finalStateIdxs)
    {
        uint tableSize = 1u << SizeLog;
        uint* states = stackalloc uint[Constants.AnsInterleaving];
        for (int k = 0; k < Constants.AnsInterleaving; k++) states[k] = tableSize;

        fixed (SymbolInfo* infos = _infos)
        fixed (ushort* nextStates = _nextStates)
        {
            int i = n - 1;
            for (; (i & 3) != 3 && i >= 0; i--)
            {
                states[i & 3] = EncodeOne(infos, nextStates, symbols[i], states[i & 3], dst + i);
            }
            uint s0 = states[0], s1 = states[1], s2 = states[2], s3 = states[3];
            for (i -= 3; i >= 0; i -= 4)
            {
                s0 = EncodeOne(infos, nextStates, symbols[i], s0, dst + i);
                s1 = EncodeOne(infos, nextStates, symbols[i + 1], s1, dst + i + 1);
                s2 = EncodeOne(infos, nextStates, symbols[i + 2], s2, dst + i + 2);
                s3 = EncodeOne(infos, nextStates, symbols[i + 3], s3, dst + i + 3);
            }
            finalStateIdxs[0] = s0 - tableSize;
            finalStateIdxs[1] = s1 - tableSize;
            finalStateIdxs[2] = s2 - tableSize;
            finalStateIdxs[3] = s3 - tableSize;
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static uint EncodeOne(SymbolInfo* infos, ushort* nextStates, int symbol, uint state, uint* dst)
    {
        SymbolInfo* info = infos + symbol;
        int bits = (int)((state + info->DeltaBits) >> 16);
        *dst = (state & ((1u << bits) - 1)) | ((uint)bits << 16);
        return nextStates[info->NextStateBase + (int)(state >> bits)];
    }
}
