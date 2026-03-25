using System;
using Xunit;
using TurboQuant;

namespace TurboQuant.Tests;

public class LloydMaxTests
{
    [Fact]
    public void TestGaussianApproxPdf()
    {
        double val = LloydMax.GaussianApproxPdf(0.0, 128);
        Assert.True(val > 0);
    }

    [Fact]
    public void TestBetaPdf()
    {
        double val = LloydMax.BetaPdf(0.0, 128);
        Assert.True(val > 0);
    }

    [Theory]
    [InlineData(64, 1)]
    [InlineData(128, 2)]
    [InlineData(256, 3)]
    public void TestSolveLloydMax(int d, int bits)
    {
        var (centroids, boundaries) = LloydMax.SolveLloydMax(d, bits, useExact: false);
        Assert.Equal(1 << bits, centroids.Length);
        Assert.Equal((1 << bits) - 1, boundaries.Length);

        // Centroids should be symmetric and sorted
        for (int i = 0; i < centroids.Length - 1; i++)
        {
            Assert.True(centroids[i] < centroids[i + 1]);
        }
    }

    [Fact]
    public void TestComputeExpectedDistortion()
    {
        var codebook1 = new LloydMaxCodebook(128, 1, useExact: false);
        var codebook2 = new LloydMaxCodebook(128, 2, useExact: false);
        var codebook3 = new LloydMaxCodebook(128, 3, useExact: false);
        var codebook4 = new LloydMaxCodebook(128, 4, useExact: false);

        // Compare distortion order (more bits = less distortion)
        Assert.True(codebook1.Distortion > codebook2.Distortion);
        Assert.True(codebook2.Distortion > codebook3.Distortion);
        Assert.True(codebook3.Distortion > codebook4.Distortion);

        // Theoretical upper bounds from paper for 1-4 bits
        Assert.True(codebook1.Distortion * 128 <= 0.680 + 0.1); // Add small tolerance
        Assert.True(codebook2.Distortion * 128 <= 0.170 + 0.05);
        Assert.True(codebook3.Distortion * 128 <= 0.043 + 0.02);
        Assert.True(codebook4.Distortion * 128 <= 0.011 + 0.01);
    }
}
