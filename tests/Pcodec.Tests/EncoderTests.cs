// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using System.Linq;
using System.Security.Cryptography;
using Clast.Pcodec.Internal;
using Xunit;

namespace Clast.Pcodec.Tests;

/// <summary>Compression options, and agreement of the encoder's choices with the Rust reference.</summary>
public sealed class EncoderTests
{
    private const int HeaderLength = 6;

    /// <summary>
    /// The expected lengths and hashes come from <c>pcodec.standalone.simple_compress</c>
    /// (Python, pcodec 1.1.0) with the same values and compression level, everything on one page.
    /// The hash leaves out the header, where we also write the optional number type.
    /// </summary>
    [Theory]
    [InlineData("i16", 250, 8, 182, "ed16e524c90dc3d0")]
    [InlineData("i16", 4096, 0, 7702, "389989b252388232")]
    [InlineData("i16", 4096, 8, 2338, "7d62bec1d119d012")]
    [InlineData("i16", 4096, 12, 2340, "e32ae8afb53003b4")]
    [InlineData("i16", 65536, 8, 36105, "1cb53a4cb5e445ee")]
    [InlineData("u16", 250, 8, 334, "72ad017ced40dad0")]
    [InlineData("u16", 4096, 0, 5142, "674f219d1e73ec08")]
    [InlineData("u16", 4096, 8, 5142, "674f219d1e73ec08")]
    [InlineData("u16", 4096, 12, 5142, "674f219d1e73ec08")]
    [InlineData("u16", 65536, 8, 81942, "951f533ef49f1179")]
    [InlineData("i32", 250, 8, 192, "2b7c6c00364fded6")]
    [InlineData("i32", 4096, 0, 2600, "34ec4cf61a31557e")]
    [InlineData("i32", 4096, 8, 2307, "78ffd0840af9d663")]
    [InlineData("i32", 4096, 12, 2308, "faaee919fe26e391")]
    [InlineData("i32", 65536, 8, 36165, "c33de5813325e7d7")]
    [InlineData("u32", 250, 8, 137, "8466574b8c09105f")]
    [InlineData("u32", 4096, 0, 11801, "beaad45fa2184cad")]
    [InlineData("u32", 4096, 8, 1522, "3d28a0512c2e3825")]
    [InlineData("u32", 4096, 12, 1527, "8729fc3a7b10c0b3")]
    [InlineData("u32", 65536, 8, 22974, "232c329ba5e2645a")]
    [InlineData("i64", 250, 8, 130, "1e89f1b375c68a2d")]
    [InlineData("i64", 4096, 0, 1573, "33bd17811cf7dbfb")]
    [InlineData("i64", 4096, 8, 1470, "40523cc6aaef3698")]
    [InlineData("i64", 4096, 12, 1472, "ca48913487dde031")]
    [InlineData("i64", 65536, 8, 16440, "4831c17ef971f99a")]
    [InlineData("u64", 250, 8, 2004, "eeeb04122257fb7a")]
    [InlineData("u64", 4096, 0, 32797, "281fc835a45c3650")]
    [InlineData("u64", 4096, 8, 30570, "1bdd1749e57946ee")]
    [InlineData("u64", 4096, 12, 30558, "cf6f26ecf1d8d451")]
    [InlineData("u64", 65536, 8, 468273, "dd9bef477f9951d5")]
    [InlineData("f32", 250, 8, 192, "78f2bd9f1262a65c")]
    [InlineData("f32", 4096, 0, 2600, "ece7698b7253fda7")]
    [InlineData("f32", 4096, 8, 2331, "bbde87810571fda0")]
    [InlineData("f32", 4096, 12, 2333, "7980faa776643147")]
    [InlineData("f32", 65536, 8, 36214, "f874ddf15cf9c09b")]
    [InlineData("f64", 250, 8, 242, "5ef5a4319d36c543")]
    [InlineData("f64", 4096, 0, 3640, "5ef918ae2c6895c1")]
    [InlineData("f64", 4096, 8, 2663, "eb4fc3622490e28c")]
    [InlineData("f64", 4096, 12, 2664, "dccc40c0303623e8")]
    [InlineData("f64", 65536, 8, 41003, "b22da17ad205db99")]
    [InlineData("f32 halfway", 4096, 8, 6080, "5ec9c0f828f8fa80")]
    [InlineData("f64 halfway", 4096, 8, 6597, "a0ba799c2150cb9c")]
    public void Output_Is_The_Same_As_From_Rust(string type, int n, int level, int length, string hash)
    {
        long[] noise = Noise(n);
        long[] walk = Walk(noise);
        byte[] bytes = type switch
        {
            "i16" => Compress(walk.Select(w => (short)(((w % 30000) + 30000) % 30000)).ToArray(), level),
            "u16" => Compress(noise.Select(r => (ushort)(r % 1000)).ToArray(), level),
            "i32" => Compress(walk.Select(w => (int)(w * 100)).ToArray(), level),
            "u32" => Compress(noise.Select((r, i) => (uint)((i % 7) * 1_000_000 + r % 3)).ToArray(), level),
            "i64" => Compress(noise.Select((r, i) => 1_700_000_000_000 + i * 250L + r % 4).ToArray(), level),
            "u64" => Compress(noise.Select(r => unchecked((ulong)(r * r * r * r))).ToArray(), level),
            // Multiples of a base, and values halfway between two of them.
            "f32 halfway" => Compress(noise.Select((r, i) => (float)((r % 1000 * 100 + (i % 30 == 0 ? 50 : 0)) * (1 - i % 2 * 2))).ToArray(), level),
            "f64 halfway" => Compress(noise.Select((r, i) => (double)((r % 1000 * 100 + (i % 30 == 0 ? 50 : 0)) * (1 - i % 2 * 2))).ToArray(), level),
            "f32" => Compress(walk.Select(w => (float)w / 8f + 20f).ToArray(), level),
            _ => Compress(walk.Select(w => w / 100.0).ToArray(), level),
        };

        Assert.Equal(length, bytes.Length);
        using var sha = SHA256.Create();
        byte[] digest = sha.ComputeHash(bytes, HeaderLength, bytes.Length - HeaderLength);
        Assert.Equal(hash, BitConverter.ToString(digest, 0, hash.Length / 2).Replace("-", "").ToLowerInvariant());
    }

    [Theory]
    [InlineData(0.5, 1)]
    [InlineData(1.5, 2)]
    [InlineData(2.5, 3)]
    [InlineData(-0.5, -1)]
    [InlineData(-2.5, -3)]
    [InlineData(0.25, 0)]
    [InlineData(-0.25, -0.0)]
    [InlineData(-0.0, -0.0)]
    [InlineData(0.49999997, 0)]
    [InlineData(8388607.5, 8388608)]
    [InlineData(8388609, 8388609)]
    [InlineData(-16777215, -16777215)]
    [InlineData(1e30, 1e30)]
    [InlineData(double.PositiveInfinity, double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity, double.NegativeInfinity)]
    [InlineData(double.NaN, double.NaN)]
    public void Rounding_Takes_Halves_Away_From_Zero(double x, double expected)
    {
        // As bits, so that 0 and -0 differ.
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(FloatLatent.RoundAwayF64(x)));
        Assert.Equal(
            BitConverter.DoubleToInt64Bits((float)expected),
            BitConverter.DoubleToInt64Bits(FloatLatent.RoundAwayF32((float)x)));
    }

    [Fact]
    public void Rounding_Is_Exact_Next_To_Half()
    {
        Assert.Equal(0.0, FloatLatent.RoundAwayF64(0.49999999999999994));
        Assert.Equal(4503599627370497.0, FloatLatent.RoundAwayF64(4503599627370497.0));
        Assert.Equal(2251799813685250.0, FloatLatent.RoundAwayF64(2251799813685249.5));
    }

    private static byte[] Compress<T>(T[] values, int level) where T : unmanaged
    {
        byte[] bytes = Pco.Compress<T>(values, new CompressOptions { CompressionLevel = level });
        Assert.Equal(values, Pco.Decompress<T>(bytes));
        return bytes;
    }

    private static long[] Noise(int n)
    {
        var noise = new long[n];
        uint x = 12345;
        for (int i = 0; i < n; i++)
        {
            x = unchecked(x * 1664525 + 1013904223);
            noise[i] = x >> 16;
        }
        return noise;
    }

    private static long[] Walk(long[] noise)
    {
        var walk = new long[noise.Length];
        long sum = 0;
        for (int i = 0; i < noise.Length; i++) walk[i] = sum += noise[i] % 21 - 10;
        return walk;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(9)]
    [InlineData(10)]
    [InlineData(41)]
    [InlineData(250)]
    [InlineData(257)]
    [InlineData(2001)]
    [InlineData(10000)]
    public void Every_Type_RoundTrips_With_Every_Option(int n)
    {
        long[] noise = Noise(n);
        long[] walk = Walk(noise);
        foreach (long[] source in new[] { noise, walk, noise.Select(r => r % 50 == 0 ? r : 7).ToArray() })
        {
            foreach (CompressOptions options in new[]
            {
                default,
                new CompressOptions { CompressionLevel = 0 },
                new CompressOptions { CompressionLevel = CompressOptions.MaxCompressionLevel },
                new CompressOptions { ThoroughDeltaSearch = true },
                new CompressOptions { FixedDeltaOrder = 7 },
            })
            {
                RoundTrip(source.Select(v => unchecked((byte)v)).ToArray(), options);
                RoundTrip(source.Select(v => unchecked((sbyte)v)).ToArray(), options);
                RoundTrip(source.Select(v => unchecked((short)v)).ToArray(), options);
                RoundTrip(source.Select(v => unchecked((ushort)v)).ToArray(), options);
                RoundTrip(source.Select(v => unchecked((int)(v * 1_000_003))).ToArray(), options);
                RoundTrip(source.Select(v => unchecked((uint)v)).ToArray(), options);
                RoundTrip(source.Select(v => unchecked(v * v * v * v * v)).ToArray(), options);
                RoundTrip(source.Select(v => unchecked((ulong)(v * 10))).ToArray(), options);
                RoundTrip(source.Select(v => v * 0.1f).ToArray(), options);
                RoundTrip(source.Select(v => Math.Sqrt(v)).ToArray(), options); // NaN below 0
            }
        }
    }

    private static void RoundTrip<T>(T[] values, CompressOptions options) where T : unmanaged
    {
        byte[] bytes = Pco.Compress<T>(values, options);
        Assert.Equal(values, Pco.Decompress<T>(bytes));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(CompressOptions.MaxCompressionLevel + 1)]
    public void CompressionLevel_Out_Of_Range_Throws(int level) =>
        Assert.Throws<ArgumentOutOfRangeException>(
            () => Pco.Compress<int>(new int[10], new CompressOptions { CompressionLevel = level }));

    [Fact]
    public void Unrepresentative_Sample_Does_Not_Grow_The_Output()
    {
        // The delta sample of a chunk this size is its first 200 values. A ramp there suggests
        // delta encoding, which only makes the noise after it wider.
        var values = new ushort[6000];
        long[] noise = Noise(values.Length);
        for (int i = 0; i < values.Length; i++) values[i] = (ushort)(i < 200 ? i * 300 : noise[i]);
        byte[] bytes = Pco.Compress<ushort>(values);
        Assert.InRange(bytes.Length, 0, values.Length * sizeof(ushort) + 200);
        Assert.Equal(values, Pco.Decompress<ushort>(bytes));
    }

    [Theory]
    [InlineData(8)]
    [InlineData(16)]
    [InlineData(32)]
    public void Conv1_Stays_Within_The_Accumulator_Rust_Decodes_With(int latentBits)
    {
        // An oscillation around the middle of the type's range, which gets large weights.
        double amplitude = Math.Pow(2, latentBits - 2);
        ulong[] latents = Enumerable.Range(0, 1000)
            .Select(i => (ulong)(2 * amplitude + amplitude * Math.Sin(i * 0.05))).ToArray();
        for (int order = 1; order <= 8; order++)
        {
            Conv1Encode.Conv1Config? config = Conv1Encode.ChooseConfig(order, latents, latentBits);
            if (config is null) continue;
            double largest = Math.Abs((double)config.Value.Bias)
                + Math.Pow(2, latentBits) * config.Value.Weights.Sum(w => Math.Abs((double)w));
            Assert.True(largest < Math.Pow(2, 2 * latentBits - 1), $"order {order} may reach {largest}");
            Assert.InRange(config.Value.Quantization, 0, Math.Min(31, 2 * latentBits - 1));
        }
    }

    [Fact]
    public void Threads_Do_Not_Share_Buffers()
    {
        int[][] inputs = Enumerable.Range(0, 64)
            .Select(k => Walk(Noise(100 + 97 * k)).Select(v => (int)v * (k + 1)).ToArray()).ToArray();
        byte[][] expected = inputs.Select(v => Pco.Compress<int>(v)).ToArray();
        byte[][] actual = inputs.AsParallel().AsOrdered().Select(v => Pco.Compress<int>(v)).ToArray();
        Assert.Equal(expected, actual);
    }
}
