using System;
using System.Numerics.Tensors;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Single;

namespace TurboQuant;

public class TurboQuantCompressorV2Result
{
    public float[] KMse { get; set; } = Array.Empty<float>();
    public sbyte[] QjlSigns { get; set; } = Array.Empty<sbyte>();
    public float ResidualNorm { get; set; }
}

public class TurboQuantCompressorV2
{
    public int HeadDim { get; }
    public int Bits { get; }
    public int MseBits { get; }

    public float[] PiArr { get; }
    public float[] Centroids { get; }
    public float[] SArr { get; }

    public TurboQuantCompressorV2(int headDim, int bits, int seed)
    {
        HeadDim = headDim;
        Bits = bits;
        MseBits = Math.Max(bits - 1, 1);

        var pi = MatrixGenerator.GenerateRotationMatrix(headDim, seed);
        PiArr = pi.AsColumnMajorArray();

        var codebook = new LloydMaxCodebook(headDim, MseBits);
        Centroids = codebook.Centroids;

        var s = MatrixGenerator.GenerateQjlMatrix(headDim, headDim, seed + 10000);
        SArr = s.AsColumnMajorArray();
    }

    public TurboQuantCompressorV2Result Compress(ReadOnlySpan<float> state)
    {
        float norm = TensorPrimitives.Norm(state);
        float[] normalized = new float[HeadDim];
        if (norm > 1e-8f)
        {
            TensorPrimitives.Divide(state, norm, normalized);
        }

        float[] rotated = new float[HeadDim];
        // rotated = normalized @ Pi^T
        for (int i = 0; i < HeadDim; i++)
        {
            float sum = 0;
            for (int j = 0; j < HeadDim; j++)
            {
                // PiArr is column major. Pi[j, i] = PiArr[j + i * HeadDim]
                sum += normalized[j] * PiArr[j + i * HeadDim];
            }
            rotated[i] = sum;
        }

        int[] indices = new int[HeadDim];
        for (int i = 0; i < HeadDim; i++)
        {
            float val = rotated[i];
            int bestIndex = 0;
            float minDiff = Math.Abs(val - Centroids[0]);
            for (int j = 1; j < Centroids.Length; j++)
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

        float[] reconstructedRotated = new float[HeadDim];
        for (int i = 0; i < HeadDim; i++)
        {
            reconstructedRotated[i] = Centroids[indices[i]];
        }

        float[] kMse = new float[HeadDim];
        // k_mse = (reconstructed_rotated @ Pi) * norm
        for (int i = 0; i < HeadDim; i++)
        {
            float sum = 0;
            for (int j = 0; j < HeadDim; j++)
            {
                // PiArr is column major: Pi[j, i] = PiArr[j + i * HeadDim]
                // We want reconstructed_rotated @ Pi => sum_j (rec[j] * Pi[j, i])
                // Wait, in Python: k_mse = (reconstructed_rotated @ self.Pi) * vec_norms
                sum += reconstructedRotated[j] * PiArr[j + i * HeadDim];
            }
            kMse[i] = sum * norm;
        }

        float[] residual = new float[HeadDim];
        TensorPrimitives.Subtract(state, kMse, residual);
        float residualNorm = TensorPrimitives.Norm(residual);

        sbyte[] signs = new sbyte[HeadDim];
        // projected = residual @ S^T => sum_j (residual[j] * S^T[j, i]) => sum_j (residual[j] * S[i, j])
        for (int i = 0; i < HeadDim; i++)
        {
            float sum = 0;
            for (int j = 0; j < HeadDim; j++)
            {
                // SArr is column major: S[i, j] = SArr[i + j * HeadDim]
                sum += residual[j] * SArr[i + j * HeadDim];
            }
            signs[i] = sum >= 0 ? (sbyte)1 : (sbyte)-1;
        }

        return new TurboQuantCompressorV2Result
        {
            KMse = kMse,
            QjlSigns = signs,
            ResidualNorm = residualNorm
        };
    }

    public float AsymmetricAttentionScore(ReadOnlySpan<float> query, TurboQuantCompressorV2Result compressed)
    {
        float term1 = TensorPrimitives.Dot(query, compressed.KMse);

        // q_projected = query @ S^T => sum_j (query[j] * S[i, j])
        float[] qProjected = new float[HeadDim];
        for (int i = 0; i < HeadDim; i++)
        {
            float sum = 0;
            for (int j = 0; j < HeadDim; j++)
            {
                sum += query[j] * SArr[i + j * HeadDim];
            }
            qProjected[i] = sum;
        }

        float qjlIp = 0;
        for (int i = 0; i < HeadDim; i++)
        {
            qjlIp += qProjected[i] * compressed.QjlSigns[i];
        }

        float correctionScale = (float)(Math.Sqrt(Math.PI / 2.0) / HeadDim);
        float term2 = correctionScale * qjlIp * compressed.ResidualNorm;

        return term1 + term2;
    }
}
