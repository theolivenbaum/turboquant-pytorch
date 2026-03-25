using System;
using MathNet.Numerics.LinearAlgebra;
using Xunit;
using TurboQuant;

namespace TurboQuant.Tests;

public class TurboQuantTests
{
    private static Vector<float> GenerateRandomUnitVector(int d, Random rand)
    {
        var v = Vector<float>.Build.Dense(d, i => (float)SampleGaussian(rand));
        return v / (float)v.L2Norm();
    }

    private static double SampleGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
    }

    [Fact]
    public void TestMatrixGenerator()
    {
        var pi = MatrixGenerator.GenerateRotationMatrix(128, 42);

        // Check if orthogonal: Pi * Pi^T = I
        var I = pi * pi.Transpose();
        for (int i = 0; i < 128; i++)
        {
            Assert.True(Math.Abs(I[i, i] - 1.0) < 1e-4);
            for (int j = 0; j < 128; j++)
            {
                if (i != j) Assert.True(Math.Abs(I[i, j]) < 1e-4);
            }
        }
    }

    [Fact]
    public void TestTurboQuantMSE_Cycle()
    {
        var mse = new TurboQuantMSE(128, 4, seed: 10);
        var rand = new Random(10);
        var x = GenerateRandomUnitVector(128, rand);

        var (xHat, indices) = mse.Forward(x);

        Assert.Equal(128, indices.Length);

        var residual = x - xHat;
        var error = residual.L2Norm();
        Assert.True(error < 1.0); // Simple bounds
    }

    [Fact]
    public void TestTurboQuantProd_InnerProduct()
    {
        var prod = new TurboQuantProd(128, 4, seed: 42);
        var rand = new Random(42);

        var x = GenerateRandomUnitVector(128, rand);
        var y = GenerateRandomUnitVector(128, rand);

        var compressed = prod.Quantize(x);
        float estimatedIp = prod.InnerProduct(y, compressed);
        float trueIp = y.DotProduct(x);

        // Difference should be small
        Assert.True(Math.Abs(estimatedIp - trueIp) < 0.2);
    }

    [Fact]
    public void TestTurboQuantCompressorV2()
    {
        var comp = new TurboQuantCompressorV2(128, 4, seed: 42);
        var rand = new Random(42);

        var k = GenerateRandomUnitVector(128, rand);
        var q = GenerateRandomUnitVector(128, rand);

        var compressed = comp.Compress(k.AsArray());
        float estimatedIp = comp.AsymmetricAttentionScore(q.AsArray(), compressed);
        float trueIp = q.DotProduct(k);

        // Compressor V2 logic has some subtleties, but checking basic range
        Assert.True(Math.Abs(estimatedIp - trueIp) < 0.2);
    }
}
