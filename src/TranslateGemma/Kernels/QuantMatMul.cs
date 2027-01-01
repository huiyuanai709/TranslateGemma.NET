using System.Buffers;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels;

/// <summary>
/// Matrix-vector and thin matrix-matrix products against packed GGML weights.
/// Weights stay quantized. Each output row is dequantized into a scratch panel and dotted with SIMD.
/// </summary>
internal static unsafe class QuantMatMul
{
    /// <summary>
    /// y[m, n] = x[m, k] * W^T, where W is stored as n rows of length k (ggml ne = [k, n]).
    /// </summary>
    public static void Mul(GgufFile file, GgufTensor weight, ReadOnlySpan<float> x, int m, Span<float> y)
    {
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        if (x.Length < m * k || y.Length < m * n)
            throw new ArgumentException("MatMul buffer is smaller than the requested shape.");

        byte* data = file.Data(weight);
        // Embedding and output rows are independent. Parallelize when there is enough work.
        if (n >= 256)
        {
            fixed (float* xp = x)
            fixed (float* yp = y)
            {
                nint xAddr = (nint)xp;
                nint yAddr = (nint)yp;
                nint dataAddr = (nint)data;
                Parallel.For(0, n, () => ArrayPool<float>.Shared.Rent(k), (row, _, scratch) =>
                {
                    float* xBase = (float*)xAddr;
                    float* yBase = (float*)yAddr;
                    byte* rowPtr = GgmlQuant.RowPointer(weight, (byte*)dataAddr, row);
                    GgmlQuant.DequantizeRow(weight.Type, rowPtr, k, scratch);
                    ReadOnlySpan<float> w = scratch.AsSpan(0, k);
                    for (int i = 0; i < m; i++)
                        yBase[i * n + row] = SimdOps.Dot(w, new ReadOnlySpan<float>(xBase + i * k, k));
                    return scratch;
                }, scratch => ArrayPool<float>.Shared.Return(scratch));
            }
            return;
        }

        float[] local = ArrayPool<float>.Shared.Rent(k);
        try
        {
            for (int row = 0; row < n; row++)
            {
                byte* rowPtr = GgmlQuant.RowPointer(weight, data, row);
                GgmlQuant.DequantizeRow(weight.Type, rowPtr, k, local);
                ReadOnlySpan<float> w = local.AsSpan(0, k);
                for (int i = 0; i < m; i++)
                    y[i * n + row] = SimdOps.Dot(w, x.Slice(i * k, k));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(local);
        }
    }

    public static void Embed(GgufFile file, GgufTensor embedding, int token, Span<float> destination)
    {
        int k = embedding.RowsWidth;
        if ((uint)token >= (uint)embedding.RowCount)
            throw new TranslateGemmaException($"Token id {token} is outside the embedding table.");
        byte* row = GgmlQuant.RowPointer(embedding, file.Data(embedding), token);
        GgmlQuant.DequantizeRow(embedding.Type, row, k, destination);
    }

    public static void LoadVector(GgufFile file, GgufTensor tensor, Span<float> destination)
    {
        if (tensor.Type != GgmlType.F32)
            throw new TranslateGemmaException($"Norm tensor {tensor.Name} must be F32.");
        int n = tensor.RowsWidth * tensor.RowCount;
        if (destination.Length < n) throw new ArgumentException("Norm destination is too small.");
        new ReadOnlySpan<float>(file.Data(tensor), n).CopyTo(destination);
    }
}
