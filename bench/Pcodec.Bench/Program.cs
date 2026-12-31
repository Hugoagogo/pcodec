// Copyright (c) clast-project. All rights reserved.
// Licensed under the Apache License, Version 2.0. See LICENSE in the project root for license information.

using BenchmarkDotNet.Running;

namespace Clast.Pcodec.Bench;

public static class Program
{
    /// <summary>Decode benchmarks, or with <c>encode</c> as the first argument, the encode ones.</summary>
    public static void Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "encode")
        {
            string[] rest = args.Length > 1 ? args[1..] : ["--filter", "*"];
            BenchmarkSwitcher.FromTypes([typeof(EncodeBenchmarks<>)]).Run(rest);
            return;
        }
        DecodeBenchmarks.Run();
    }
}
