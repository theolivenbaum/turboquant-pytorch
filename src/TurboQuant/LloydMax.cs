using System;
using MathNet.Numerics.Integration;

namespace TurboQuant;

public class LloydMax
{
    public static double BetaPdf(double x, int d)
    {
        if (Math.Abs(x) >= 1.0)
            return 0.0;

        double coeff = MathNet.Numerics.SpecialFunctions.Gamma(d / 2.0) / (Math.Sqrt(Math.PI) * MathNet.Numerics.SpecialFunctions.Gamma((d - 1) / 2.0));
        return coeff * Math.Pow(1 - x * x, (d - 3) / 2.0);
    }

    public static double GaussianApproxPdf(double x, int d)
    {
        double sigma2 = 1.0 / d;
        return (1.0 / Math.Sqrt(2 * Math.PI * sigma2)) * Math.Exp(-x * x / (2 * sigma2));
    }

    public static (float[] Centroids, float[] Boundaries) SolveLloydMax(int d, int bits, bool useExact = false, int maxIter = 200, double tol = 1e-10)
    {
        int nLevels = 1 << bits;
        Func<double, double> pdf = useExact ? x => BetaPdf(x, d) : x => GaussianApproxPdf(x, d);
        double sigma = 1.0 / Math.Sqrt(d);

        double lo = -3.5 * sigma;
        double hi = 3.5 * sigma;
        double[] centroids = new double[nLevels];
        for (int i = 0; i < nLevels; i++)
        {
            centroids[i] = lo + (hi - lo) * (i + 0.5) / nLevels;
        }

        double[] boundaries = new double[nLevels - 1];

        for (int iteration = 0; iteration < maxIter; iteration++)
        {
            for (int i = 0; i < nLevels - 1; i++)
            {
                boundaries[i] = (centroids[i] + centroids[i + 1]) / 2.0;
            }

            double[] edges = new double[nLevels + 1];
            edges[0] = lo * 3;
            for (int i = 0; i < boundaries.Length; i++)
            {
                edges[i + 1] = boundaries[i];
            }
            edges[nLevels] = hi * 3;

            double[] newCentroids = new double[nLevels];
            double maxShift = 0;

            for (int i = 0; i < nLevels; i++)
            {
                double a = edges[i];
                double b = edges[i + 1];

                double numerator = GaussLegendreRule.Integrate(x => x * pdf(x), a, b, 64);
                double denominator = GaussLegendreRule.Integrate(pdf, a, b, 64);

                if (denominator > 1e-15)
                {
                    newCentroids[i] = numerator / denominator;
                }
                else
                {
                    newCentroids[i] = centroids[i];
                }

                maxShift = Math.Max(maxShift, Math.Abs(newCentroids[i] - centroids[i]));
            }

            centroids = newCentroids;

            if (maxShift < tol)
                break;
        }

        for (int i = 0; i < nLevels - 1; i++)
        {
            boundaries[i] = (centroids[i] + centroids[i + 1]) / 2.0;
        }

        return (Array.ConvertAll(centroids, x => (float)x), Array.ConvertAll(boundaries, x => (float)x));
    }

    public static double ComputeExpectedDistortion(int d, int bits, float[] centroids, float[] boundaries, bool useExact = false)
    {
        Func<double, double> pdf = useExact ? x => BetaPdf(x, d) : x => GaussianApproxPdf(x, d);
        double sigma = 1.0 / Math.Sqrt(d);
        int nLevels = centroids.Length;

        double[] edges = new double[nLevels + 1];
        edges[0] = -3.5 * sigma * 3;
        for (int i = 0; i < boundaries.Length; i++)
        {
            edges[i + 1] = boundaries[i];
        }
        edges[nLevels] = 3.5 * sigma * 3;

        double totalDistortion = 0.0;

        for (int i = 0; i < nLevels; i++)
        {
            double a = edges[i];
            double b = edges[i + 1];
            double c = centroids[i];

            totalDistortion += GaussLegendreRule.Integrate(x => Math.Pow(x - c, 2) * pdf(x), a, b, 64);
        }

        return totalDistortion;
    }
}

public class LloydMaxCodebook
{
    public int D { get; }
    public int Bits { get; }
    public int NLevels { get; }
    public float[] Centroids { get; }
    public float[] Boundaries { get; }
    public double Distortion { get; }

    public LloydMaxCodebook(int d, int bits, bool useExact = false)
    {
        D = d;
        Bits = bits;
        NLevels = 1 << bits;
        var (centroids, boundaries) = LloydMax.SolveLloydMax(d, bits, useExact);
        Centroids = centroids;
        Boundaries = boundaries;
        Distortion = LloydMax.ComputeExpectedDistortion(d, bits, Centroids, Boundaries, useExact);
    }

    public int[] Quantize(float[] x)
    {
        int[] indices = new int[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float val = x[i];
            int bestIndex = 0;
            float minDiff = Math.Abs(val - Centroids[0]);
            for (int j = 1; j < NLevels; j++)
            {
                float diff = Math.Abs(val - Centroids[j]);
                if (diff < minDiff)
                {
                    minDiff = diff;
                    bestIndex = j;
                }
            }
            indices[i] = bestIndex;
        }
        return indices;
    }

    public void Quantize(ReadOnlySpan<float> x, Span<int> indices)
    {
        for (int i = 0; i < x.Length; i++)
        {
            float val = x[i];
            int bestIndex = 0;
            float minDiff = Math.Abs(val - Centroids[0]);
            for (int j = 1; j < NLevels; j++)
            {
                float diff = Math.Abs(val - Centroids[j]);
                if (diff < minDiff)
                {
                    minDiff = diff;
                    bestIndex = j;
                }
            }
            indices[i] = bestIndex;
        }
    }

    public float[] Dequantize(int[] indices)
    {
        float[] x = new float[indices.Length];
        for (int i = 0; i < indices.Length; i++)
        {
            x[i] = Centroids[indices[i]];
        }
        return x;
    }

    public void Dequantize(ReadOnlySpan<int> indices, Span<float> x)
    {
        for (int i = 0; i < indices.Length; i++)
        {
            x[i] = Centroids[indices[i]];
        }
    }
}
