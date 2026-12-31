// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Xunit;

namespace Clast.Pcodec.Tests;

/// <summary>
/// Cases ported from the Rust crate's own tests (<c>pco/src/tests</c>, Apache-2.0):
/// <c>recovery.rs</c>, <c>compatibility.rs</c>, <c>stability.rs</c> and <c>corruption.rs</c>.
/// </summary>
public sealed class RustSuiteTests
{
    // ---------- recovery.rs ----------

    private static void AssertRecovers<T>(T[] values, int level) where T : unmanaged
    {
        foreach (CompressOptions options in new[]
        {
            new CompressOptions { CompressionLevel = level },
            new CompressOptions { CompressionLevel = level, ThoroughDeltaSearch = true },
            new CompressOptions { CompressionLevel = level, FixedDeltaOrder = 0 },
            new CompressOptions { CompressionLevel = level, FixedDeltaOrder = 1 },
            new CompressOptions { CompressionLevel = level, FixedDeltaOrder = 7 },
        })
        {
            byte[] bytes = Pco.Compress<T>(values, options);
            AssertSameBits(values, Pco.Decompress<T>(bytes));
            if (RustVerifier.IsAvailable) RustVerifier.AssertDecodes(values, bytes);
        }
    }

    /// <summary>Unlike comparing the values, this tells -0 from 0 and one NaN from another.</summary>
    private static void AssertSameBits<T>(T[] expected, T[] actual) where T : unmanaged =>
        Assert.True(MemoryMarshal.AsBytes<T>(expected).SequenceEqual(MemoryMarshal.AsBytes<T>(actual)));

    [Fact]
    public void Extremes_And_Special_Values()
    {
        AssertRecovers(new[] { ulong.MinValue, ulong.MaxValue }, 0);
        AssertRecovers(new[] { double.MinValue, double.MaxValue }, 0);
        for (int level = 0; level <= 2; level++) AssertRecovers(new[] { 1.2f }, level);
        AssertRecovers(new byte[] { 0, 255, 2, 3, 4, 5 }, 1);
        AssertRecovers(new ushort[] { 0, ushort.MaxValue, 2, 3, 4, 5 }, 1);
        AssertRecovers(new uint[] { 0, uint.MaxValue, 3, 4, 5 }, 1);
        AssertRecovers(new ulong[] { 0, ulong.MaxValue, 3, 4, 5 }, 1);
        AssertRecovers(new sbyte[] { 0, -1, 127, -128, 7 }, 1);
        AssertRecovers(new short[] { 0, -1, short.MaxValue, short.MinValue, 7 }, 1);
        AssertRecovers(new[] { 0, -1, int.MaxValue, int.MinValue, 7 }, 1);
        AssertRecovers(new[] { 0L, -1, long.MaxValue, long.MinValue, 7 }, 1);
        AssertRecovers(
            new[]
            {
                float.MaxValue, float.MinValue, float.NaN, float.NegativeInfinity, float.PositiveInfinity, -0f, 0f, 77.7f,
            },
            1);
        AssertRecovers(
            new[]
            {
                double.MaxValue, double.MinValue, double.NaN, double.NegativeInfinity, double.PositiveInfinity, -0.0, 0.0, 77.7,
            },
            1);
    }

    [Fact]
    public void Empty()
    {
        AssertRecovers(Array.Empty<uint>(), 0);
        AssertRecovers(Array.Empty<ushort>(), 6);
        AssertRecovers(Array.Empty<byte>(), 6);
    }

    [Fact]
    public void Moderate_Data() => AssertRecovers(Enumerable.Range(-50000, 100000).ToArray(), 3);

    [Fact]
    public void Sparse() => AssertRecovers(Enumerable.Repeat(1, 10000).Concat(new[] { 0, 0, 1 }).ToArray(), 1);

    [Fact]
    public void Sparse_Islands()
    {
        var rng = new Random(0);
        AssertRecovers(
            Enumerable.Range(0, 2000).Select(i => i % 100 == 99 ? rng.Next(1000, 1008) : rng.Next(8)).ToArray(), 4);
    }

    [Theory]
    [InlineData(56)]
    [InlineData(57)]
    [InlineData(64)]
    public void Wide_Offsets(int bits) =>
        AssertRecovers(Enumerable.Range(0, 100).Select(i => i % 2 == 0 ? 0 : 1UL << (bits - 1)).ToArray(), 0);

    [Fact]
    public void Int_Mult()
    {
        var rng = new Random(0);
        AssertRecovers(Enumerable.Range(0, 300).Select(_ => rng.Next(-1000, 1000) * 8 - 1).ToArray(), 8);
    }

    [Fact]
    public void Decimals()
    {
        const int N = 300;
        var rng = new Random(0);
        var values = new List<double>();
        for (int i = 0; i < N; i++)
        {
            long bits = BitConverter.DoubleToInt64Bits(rng.Next(-1, 100) * 0.01);
            if (bits != 0) bits += rng.Next(-1, 2);
            values.Add(BitConverter.Int64BitsToDouble(bits));
        }
        // Big numbers, just to test losslessness.
        values.AddRange(Enumerable.Repeat(double.PositiveInfinity, N));
        double[] array = values.ToArray();

        // 7 bits of offset and 2 of adjustment per decimal; at most 3 per infinity.
        Assert.InRange(Pco.Compress<double>(array).Length, 1, (9 * N + 3 * N) / 8 + 100);
        AssertRecovers(array, 2);
    }

    [Fact]
    public void Float_Mult()
    {
        AssertRecovers(Enumerable.Range(0, 300).Select(i => new[] { 100.1, 299.9, 200.0 }[i % 3]).ToArray(), 1);
        // Every value but one is a multiple of the base, so one latent variable is trivial.
        float[] values = Enumerable.Range(0, 100).Select(i => (float)i).ToArray();
        values[77] += 0.0001f;
        AssertRecovers(values, 8);
    }

    [Fact]
    public void Lookback() => AssertRecovers(Enumerable.Range(0, 100).Select(i => i % 9).ToArray(), 8);

    [Fact]
    public void Repeated_Values() =>
        AssertRecovers(Enumerable.Range(0, 10000).Select(i => (long)(i / 5) * (i / 5)).ToArray(), 8);

    [Fact]
    public void Conv1()
    {
        var values = new List<int> { 31, 77, -54 };
        for (int i = 3; i < 2003; i++)
        {
            values.Add(unchecked(values[i - 1] - values[i - 2] + (int)(0.99f * values[i - 3]) + 3));
        }
        AssertRecovers(values.ToArray(), 8);

        AssertRecovers(new ushort[] { 3 }, 8);
        AssertRecovers(new uint[100], 8);
        var rng = new Random(0);
        AssertRecovers(Enumerable.Range(0, 1000).Select(_ => (uint)rng.Next(1000)).ToArray(), 8);
        AssertRecovers(Enumerable.Range(0, 1000).Select(i => (uint)Math.Max(998 * 998 - i * i, 0)).ToArray(), 8);
    }

    // ---------- compatibility.rs: files written by old versions ----------

    private static void AssertCompatible<T>(string name, IEnumerable<T> expected) where T : unmanaged
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "RustAssets", name + ".pco"));
        AssertSameBits(expected.ToArray(), Pco.Decompress<T>(bytes));
    }

    [Fact]
    public void Decodes_Files_From_Every_Rust_Version()
    {
        AssertCompatible("v0_0_0_classic", Enumerable.Range(0, 1000).Concat(Enumerable.Range(2000, 1000)));
        AssertCompatible("v0_0_0_delta_float_mult", Enumerable.Range(0, 2000).Select(i => i == 1337 ? i + 1.001f : i));
        AssertCompatible("v0_1_0_delta_int_mult", Enumerable.Range(0, 2000).Select(i => i * 1000 - (i == 1337 ? 1 : 0)));
        AssertCompatible("v0_1_1_standalone_versioned", Array.Empty<float>());
        uint[] random =
        {
            1121827092, 729032807, 3968137854, 2875434067, 3775328080, 431649926, 1048116090, 1906978350, 14752788, 1180462487,
        };
        AssertCompatible("v0_4_0_lookback_delta", Enumerable.Range(0, 1000).Select(i => random[i % 10]));
        AssertCompatible("v0_4_5_uniform_type", new uint[] { 1, 2, 3, 4, 5 });
        AssertCompatible("v0_4_8_minor_version", new uint[] { 1, 2, 3, 4, 5 });
        ulong[] entries = { 8924659283, 234897984367, 9827358920 };
        AssertCompatible("v1_0_0_dict", Enumerable.Range(0, 3000).Select(i => entries[i % 3]));
        AssertCompatible("v1_0_0_u8", Enumerable.Range(0, 65).Concat(Enumerable.Range(192, 64)).Select(i => (byte)i));
        AssertCompatible("v1_0_0_i8", Enumerable.Range(-128, 65).Concat(Enumerable.Range(64, 64)).Select(i => (sbyte)i));
    }

    [Fact]
    public void Decodes_Conv1_File_From_Rust()
    {
        float xm1 = 0, xm2 = 0;
        var values = new int[2000];
        for (int i = 0; i < values.Length; i++)
        {
            float a = (float)(xm1 * 1.99f);
            float b = (float)(a - xm2);
            float x = (float)(b + (float)(i * 47 % 77 - 38));
            values[i] = (int)(float)(x + 10000f);
            xm2 = xm1;
            xm1 = x;
        }
        AssertCompatible("v1_0_0_conv1", values);
    }

#if NET5_0_OR_GREATER
    private static Half[] PseudorandomHalves()
    {
        float num = 0.1f;
        var values = new Half[2000];
        for (int i = 0; i < values.Length; i++)
        {
            num = (num * 77.7f + 0.1f) % 2f;
            values[i] = (Half)(num < 1f ? -1f - num : num);
        }
        return values;
    }

    [Fact]
    public void Decodes_Half_And_Float_Quant_Files_From_Rust()
    {
        Half[] halves = PseudorandomHalves();
        AssertCompatible("v0_3_0_f16", halves);
        AssertCompatible("v0_3_0_float_quant", halves.Select(h =>
            Math.Abs((float)h) < 1.1f ? BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits((float)h) + 1) : (float)h));
    }

    [Fact]
    public void Halves()
    {
        AssertRecovers(
            new[]
            {
                Half.NegativeInfinity, Half.MinValue, (Half)(-1), (Half)(-0f), Half.NaN, (Half)0, (Half)1, Half.MaxValue,
                Half.PositiveInfinity, (Half)77.7,
            },
            5);
        AssertRecovers(Enumerable.Range(0, 300).Select(i => (Half)new[] { 100.1, 299.9, 200.0 }[i % 3]).ToArray(), 1);
        AssertRecovers(PseudorandomHalves(), 8);
    }
#endif

    // ---------- stability.rs and corruption.rs ----------

    private static void AssertRejectsTruncation<T>(T[] values, int step = 1) where T : unmanaged
    {
        byte[] bytes = Pco.Compress<T>(values, new CompressOptions { FixedDeltaOrder = 0 });
        for (int length = 0; length < bytes.Length; length += step)
        {
            byte[] truncated = bytes.AsSpan(0, length).ToArray();
            Exception? error = Record.Exception(() => Pco.Decompress<T>(truncated));
            Assert.True(error is not null, $"Decoded {length} of {bytes.Length} bytes");
        }
    }

    [Fact]
    public void Truncated_Files_Are_Rejected()
    {
        AssertRejectsTruncation(Enumerable.Range(0, 100).Select(i => i < 50 ? 0 : 1000).ToArray());
        AssertRejectsTruncation(Enumerable.Range(0, 65538).Select(i => i == 0 ? 0 : 1).ToArray());
        AssertRejectsTruncation(Enumerable.Range(0, 1000).Select(i => ulong.MaxValue / 1000 * (ulong)i).ToArray(), 7);
    }

    private static void CorruptEveryByte<T>(T[] values, CompressOptions options) where T : unmanaged
    {
        byte[] valid = Pco.Compress<T>(values, options);
        for (int i = 0; i < valid.Length; i++)
        {
            for (int k = 0; k < 10; k++)
            {
                byte[] corrupt = (byte[])valid.Clone();
                corrupt[i] = k < 8 ? (byte)(valid[i] ^ (1 << k)) : k == 8 ? (byte)0 : (byte)255;
                // Decoding to garbage is fine, and so is any exception. What this checks is that
                // unchecked reads never leave the buffer, which would end the process.
                Record.Exception(() => Pco.Decompress<T>(corrupt));
            }
        }
    }

    [Fact]
    public void Corrupt_Files_Do_Not_Crash()
    {
        long[] values = Enumerable.Range(0, 400).Select(i => (long)(i * 3 % 97)).ToArray();
        CorruptEveryByte(values, new CompressOptions { FixedDeltaOrder = 0 });
        CorruptEveryByte(values, new CompressOptions { FixedDeltaOrder = 1 });
        CorruptEveryByte(values, new CompressOptions { ThoroughDeltaSearch = true });
        CorruptEveryByte(values.Select(v => v * 7).ToArray(), default);
        CorruptEveryByte(Enumerable.Range(0, 400).Select(i => i * 0.25).ToArray(), default);
        CorruptEveryByte(Enumerable.Range(0, 400).Select(i => i * 0.1f).ToArray(), default);
    }
}
