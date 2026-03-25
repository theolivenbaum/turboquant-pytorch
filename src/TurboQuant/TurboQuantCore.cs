using System;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Single;

namespace TurboQuant;

public static class MatrixGenerator
{
    public static Matrix<float> GenerateRotationMatrix(int d, int? seed = null)
    {
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        var G = DenseMatrix.Create(d, d, (i, j) => (float)SampleGaussian(random));
        var qr = G.QR();
        var Q = qr.Q;
        var R = qr.R;

        for (int i = 0; i < d; i++)
        {
            float sign = Math.Sign(R[i, i]);
            if (sign == 0) sign = 1.0f;
            for (int j = 0; j < d; j++)
            {
                Q[j, i] *= sign;
            }
        }

        return Q;
    }

    public static Matrix<float> GenerateQjlMatrix(int d, int? m = null, int? seed = null)
    {
        int rows = m ?? d;
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        return DenseMatrix.Create(rows, d, (i, j) => (float)SampleGaussian(random));
    }

    private static double SampleGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
    }
}

public class TurboQuantMSE
{
    public int D { get; }
    public int Bits { get; }
    public Matrix<float> Pi { get; }
    public Matrix<float> PiTranspose { get; }
    public LloydMaxCodebook Codebook { get; }

    public TurboQuantMSE(int d, int bits, int seed = 42)
    {
        D = d;
        Bits = bits;
        Pi = MatrixGenerator.GenerateRotationMatrix(d, seed);
        PiTranspose = Pi.Transpose();
        Codebook = new LloydMaxCodebook(d, bits);
    }

    public Vector<float> Rotate(Vector<float> x)
    {
        return x * PiTranspose;
    }

    public Vector<float> Unrotate(Vector<float> y)
    {
        return y * Pi;
    }

    public int[] Quantize(Vector<float> x)
    {
        var y = Rotate(x);
        return Codebook.Quantize(y.AsArray() ?? y.ToArray());
    }

    public Vector<float> Dequantize(int[] indices)
    {
        var yHatArr = Codebook.Dequantize(indices);
        var yHat = Vector<float>.Build.DenseOfArray(yHatArr);
        return Unrotate(yHat);
    }

    public (Vector<float> reconstructedX, int[] indices) Forward(Vector<float> x)
    {
        var indices = Quantize(x);
        var xHat = Dequantize(indices);
        return (xHat, indices);
    }
}

public class TurboQuantProdResult
{
    public int[] MseIndices { get; set; } = Array.Empty<int>();
    public sbyte[] QjlSigns { get; set; } = Array.Empty<sbyte>();
    public float ResidualNorm { get; set; }
}

public class TurboQuantProd
{
    public int D { get; }
    public int Bits { get; }
    public int MseBits { get; }
    public int QjlDim { get; }
    public TurboQuantMSE Mse { get; }
    public Matrix<float> S { get; }
    public Matrix<float> STranspose { get; }

    public TurboQuantProd(int d, int bits, int? qjlDim = null, int seed = 42)
    {
        D = d;
        Bits = bits;
        MseBits = Math.Max(bits - 1, 1);
        QjlDim = qjlDim ?? d;
        Mse = new TurboQuantMSE(d, MseBits, seed);
        S = MatrixGenerator.GenerateQjlMatrix(d, QjlDim, seed + 1);
        STranspose = S.Transpose();
    }

    public TurboQuantProdResult Quantize(Vector<float> x)
    {
        var (xHat, mseIndices) = Mse.Forward(x);
        var residual = x - xHat;
        float residualNorm = (float)residual.L2Norm();

        var projected = residual * STranspose;
        var qjlSigns = new sbyte[QjlDim];

        for (int i = 0; i < QjlDim; i++)
        {
            float val = projected[i];
            qjlSigns[i] = val >= 0 ? (sbyte)1 : (sbyte)-1;
        }

        return new TurboQuantProdResult
        {
            MseIndices = mseIndices,
            QjlSigns = qjlSigns,
            ResidualNorm = residualNorm
        };
    }

    public Vector<float> Dequantize(TurboQuantProdResult compressed)
    {
        return Mse.Dequantize(compressed.MseIndices);
    }

    public float InnerProduct(Vector<float> y, TurboQuantProdResult compressed)
    {
        var xMse = Mse.Dequantize(compressed.MseIndices);
        float term1 = y.DotProduct(xMse);

        var yProjected = y * STranspose;
        float qjlIp = 0;
        for (int i = 0; i < QjlDim; i++)
        {
            qjlIp += yProjected[i] * compressed.QjlSigns[i];
        }

        float correctionScale = (float)(Math.Sqrt(Math.PI / 2.0) / QjlDim);
        float term2 = compressed.ResidualNorm * correctionScale * qjlIp;

        return term1 + term2;
    }
}
