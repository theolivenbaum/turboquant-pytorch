using System;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Running;
using MathNet.Numerics.LinearAlgebra;
using TurboQuant;

namespace TurboQuant.Benchmarks;

[MemoryDiagnoser]
public class TurboQuantBenchmarks
{
    private float[][] _data = Array.Empty<float[]>();
    private float[][] _queries = Array.Empty<float[]>();
    private TurboQuantProd _prodQuantizer = null!;
    private TurboQuantCompressorV2 _compressorV2 = null!;
    private TurboQuantProdResult[] _compressedData = Array.Empty<TurboQuantProdResult>();
    private TurboQuantCompressorV2Result[] _compressedDataV2 = Array.Empty<TurboQuantCompressorV2Result>();

    [GlobalSetup]
    public void Setup()
    {
        _data = Sift1M.GenerateMockData(count: 1000, dim: 128, seed: 42);
        _queries = Sift1M.GenerateMockData(count: 100, dim: 128, seed: 100);

        _prodQuantizer = new TurboQuantProd(128, 4, seed: 42);
        _compressorV2 = new TurboQuantCompressorV2(128, 4, seed: 42);

        _compressedData = new TurboQuantProdResult[_data.Length];
        _compressedDataV2 = new TurboQuantCompressorV2Result[_data.Length];

        for (int i = 0; i < _data.Length; i++)
        {
            var vec = Vector<float>.Build.DenseOfArray(_data[i]);
            _compressedData[i] = _prodQuantizer.Quantize(vec);
            _compressedDataV2[i] = _compressorV2.Compress(_data[i]);
        }
    }

    [Benchmark]
    public void Quantize_Prod()
    {
        for (int i = 0; i < _data.Length; i++)
        {
            var vec = Vector<float>.Build.DenseOfArray(_data[i]);
            _prodQuantizer.Quantize(vec);
        }
    }

    [Benchmark]
    public void Quantize_V2()
    {
        for (int i = 0; i < _data.Length; i++)
        {
            _compressorV2.Compress(_data[i]);
        }
    }

    [Benchmark]
    public void InnerProduct_Prod()
    {
        for (int q = 0; q < _queries.Length; q++)
        {
            var qVec = Vector<float>.Build.DenseOfArray(_queries[q]);
            for (int i = 0; i < _compressedData.Length; i++)
            {
                _prodQuantizer.InnerProduct(qVec, _compressedData[i]);
            }
        }
    }

    [Benchmark]
    public void InnerProduct_V2()
    {
        for (int q = 0; q < _queries.Length; q++)
        {
            for (int i = 0; i < _compressedDataV2.Length; i++)
            {
                _compressorV2.AsymmetricAttentionScore(_queries[q], _compressedDataV2[i]);
            }
        }
    }
}
