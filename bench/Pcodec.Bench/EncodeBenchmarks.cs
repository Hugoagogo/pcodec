// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using System;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Columns;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Reports;
using BenchmarkDotNet.Running;
using BenchmarkDotNet.Toolchains.InProcess.Emit;

namespace Clast.Pcodec.Bench;

/// <summary>
/// Compression, single-threaded, at the chunk sizes of a small flush, a page and a full chunk.
/// Run with <c>dotnet run -c Release -- encode</c>, plus any BenchmarkDotNet arguments.
/// </summary>
[MemoryDiagnoser]
[Config(typeof(ThroughputConfig))]
[GenericTypeArguments(typeof(short))]
[GenericTypeArguments(typeof(ushort))]
[GenericTypeArguments(typeof(int))]
[GenericTypeArguments(typeof(uint))]
[GenericTypeArguments(typeof(long))]
[GenericTypeArguments(typeof(ulong))]
[GenericTypeArguments(typeof(float))]
[GenericTypeArguments(typeof(double))]
public class EncodeBenchmarks<T> where T : unmanaged
{
    /// <summary>Values compressed per invocation, whatever the chunk size.</summary>
    internal const int TotalN = 1 << 18;

    private T[] _values = [];

    [Params(250, 4096, 65536)]
    public int ChunkN { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        // A sine with a small ripple, to two decimals; scaled to integers for integer types.
        bool isFloat = typeof(T) == typeof(float) || typeof(T) == typeof(double);
        _values = new T[TotalN];
        for (int i = 0; i < TotalN; i++)
        {
            double value = Math.Round(Math.Sin(i * 0.001) * 100 + (i % 7) * 0.01, 2);
            _values[i] = (T)Convert.ChangeType(isFloat ? value : Math.Round(value * 100) + 10_000, typeof(T));
        }
    }

    [Benchmark]
    public long Default() => CompressAll(default);

    [Benchmark]
    public long ThoroughDeltaSearch() => CompressAll(new CompressOptions { ThoroughDeltaSearch = true });

    private long CompressAll(CompressOptions options)
    {
        long bytes = 0;
        for (int start = 0; start < TotalN; start += ChunkN)
        {
            bytes += Pco.Compress<T>(_values.AsSpan(start, Math.Min(ChunkN, TotalN - start)), options).Length;
        }
        return bytes;
    }
}

internal sealed class ThroughputConfig : ManualConfig
{
    public ThroughputConfig()
    {
        // In-process, because BenchmarkDotNet can't find a project whose assembly has another name.
        AddJob(Job.ShortRun.WithToolchain(InProcessEmitToolchain.Instance));
        AddColumn(new ThroughputColumn());
    }

    private sealed class ThroughputColumn : IColumn
    {
        public string Id => nameof(ThroughputColumn);
        public string ColumnName => "MB/s";
        public string Legend => "Uncompressed megabytes (10^6 bytes) per second";
        public bool AlwaysShow => true;
        public ColumnCategory Category => ColumnCategory.Custom;
        public int PriorityInCategory => 0;
        public bool IsNumeric => true;
        public UnitType UnitType => UnitType.Dimensionless;
        public bool IsAvailable(Summary summary) => true;
        public bool IsDefault(Summary summary, BenchmarkCase benchmarkCase) => false;

        public string GetValue(Summary summary, BenchmarkCase benchmarkCase)
        {
            if (summary[benchmarkCase]?.ResultStatistics is not { } statistics) return "NA";
            Type type = benchmarkCase.Descriptor.Type.GetGenericArguments()[0];
            double bytes = EncodeBenchmarks<int>.TotalN * (double)System.Runtime.InteropServices.Marshal.SizeOf(type);
            return (bytes / statistics.Mean * 1000).ToString("F1");
        }

        public string GetValue(Summary summary, BenchmarkCase benchmarkCase, SummaryStyle style) =>
            GetValue(summary, benchmarkCase);
    }
}
