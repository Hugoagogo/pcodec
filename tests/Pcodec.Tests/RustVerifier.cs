// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Xunit;

namespace Clast.Pcodec.Tests;

/// <summary>
/// Decodes with the upstream Rust <c>pco</c> crate, through the program that the
/// <c>PCO_VERIFIER</c> environment variable names: either <c>verify_pco.py</c>, next to this
/// file, or an executable with the same interface.
/// </summary>
internal static class RustVerifier
{
    private const string LegacyPath = @"D:\src\pcodec-fixture-gen\target\release\pcodec-fixture-gen.exe";

    private static readonly string Program = Environment.GetEnvironmentVariable("PCO_VERIFIER") ?? LegacyPath;

    public static bool IsAvailable { get; } = File.Exists(Program);

    public const string SkipReason = "Set PCO_VERIFIER to verify_pco.py to check against the Rust implementation.";

    /// <summary>The decoded values as text; floats as the unsigned integer with the same bits.</summary>
    public static string[] Decode(byte[] bytes)
    {
        // Write to a temp file because the verifier reads from a path.
        string tmpPath = Path.Combine(Path.GetTempPath(), $"pco-xval-{Guid.NewGuid():N}.pco");
        try
        {
            File.WriteAllBytes(tmpPath, bytes);
            bool isPython = Program.EndsWith(".py", StringComparison.OrdinalIgnoreCase);
            string python = Path.DirectorySeparatorChar == '\\' ? "python" : "python3";
            var psi = new ProcessStartInfo
            {
                FileName = isPython ? python : Program,
                Arguments = (isPython ? $"\"{Program}\" " : "") + $"\"--verify={tmpPath}\"",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using var proc = Process.Start(psi)!;
            var stderr = proc.StandardError.ReadToEndAsync();
            string stdout = proc.StandardOutput.ReadToEnd();
            proc.WaitForExit();
            if (proc.ExitCode != 0)
            {
                throw new Xunit.Sdk.XunitException($"Rust verifier exited {proc.ExitCode}. stderr: {stderr.Result}");
            }
            return TestPolyfills.SplitChar(stdout, '\n', StringSplitOptions.RemoveEmptyEntries)
                         .Select(s => s.Trim('\r')).ToArray();
        }
        finally
        {
            try { File.Delete(tmpPath); } catch { /* ignore */ }
        }
    }

    /// <summary>Check that Rust decodes <paramref name="bytes"/> to exactly these values, bit for bit.</summary>
    public static void AssertDecodes<T>(T[] values, byte[] bytes) where T : unmanaged
    {
        ReadOnlySpan<byte> raw = MemoryMarshal.AsBytes<T>(values);
        int size = Marshal.SizeOf<T>();
        bool isSigned = typeof(T) == typeof(sbyte) || typeof(T) == typeof(short)
            || typeof(T) == typeof(int) || typeof(T) == typeof(long);
        var expected = new string[values.Length];
        for (int i = 0; i < expected.Length; i++)
        {
            ulong bits = 0;
            for (int k = size - 1; k >= 0; k--) bits = (bits << 8) | raw[i * size + k];
            int unused = 64 - 8 * size;
            expected[i] = isSigned ? ((long)(bits << unused) >> unused).ToString() : bits.ToString();
        }
        Assert.Equal(expected, Decode(bytes));
    }
}

/// <summary>A test that is reported as skipped when there is no Rust verifier.</summary>
internal sealed class RustVerifierFactAttribute : FactAttribute
{
    public RustVerifierFactAttribute()
    {
        if (!RustVerifier.IsAvailable) Skip = RustVerifier.SkipReason;
    }
}

/// <inheritdoc cref="RustVerifierFactAttribute"/>
internal sealed class RustVerifierTheoryAttribute : TheoryAttribute
{
    public RustVerifierTheoryAttribute()
    {
        if (!RustVerifier.IsAvailable) Skip = RustVerifier.SkipReason;
    }
}
