using System;
using System.Collections.Generic;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Single;

namespace TurboQuant;

public class CachedValue
{
    public int[] Indices { get; set; } = Array.Empty<int>();
}

public class TurboQuantKVCache
{
    public int DKey { get; }
    public int DValue { get; }
    public int Bits { get; }

    public TurboQuantProd KeyQuantizer { get; }
    public TurboQuantMSE ValueQuantizer { get; }

    public List<TurboQuantProdResult> KeyCache { get; } = new();
    public List<CachedValue> ValueCache { get; } = new();

    public TurboQuantKVCache(int dKey, int dValue, int bits = 3, int seed = 42)
    {
        DKey = dKey;
        DValue = dValue;
        Bits = bits;

        KeyQuantizer = new TurboQuantProd(dKey, bits, seed: seed);
        ValueQuantizer = new TurboQuantMSE(dValue, bits, seed: seed + 100);
    }

    public void Append(Vector<float> key, Vector<float> value)
    {
        var compressedKey = KeyQuantizer.Quantize(key);
        var valueIndices = ValueQuantizer.Quantize(value);

        KeyCache.Add(compressedKey);
        ValueCache.Add(new CachedValue { Indices = valueIndices });
    }

    public float[] AttentionScores(Vector<float> query)
    {
        float[] scores = new float[KeyCache.Count];
        for (int i = 0; i < KeyCache.Count; i++)
        {
            scores[i] = KeyQuantizer.InnerProduct(query, KeyCache[i]);
        }
        return scores;
    }

    public List<Vector<float>> GetValues()
    {
        var values = new List<Vector<float>>(ValueCache.Count);
        foreach (var cached in ValueCache)
        {
            values.Add(ValueQuantizer.Dequantize(cached.Indices));
        }
        return values;
    }
}
