using BenchmarkDotNet.Running;

namespace TurboQuant.Benchmarks;

public class Program
{
    public static void Main(string[] args)
    {
        BenchmarkRunner.Run<TurboQuantBenchmarks>();
    }
}
