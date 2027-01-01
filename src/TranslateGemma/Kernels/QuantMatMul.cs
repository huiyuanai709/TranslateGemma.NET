using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels;

/// <summary>
/// Matrix products against packed GGML weights.
/// Each worker dequantizes a panel of rows once, then a SIMD microkernel multiplies that panel by every token.
/// </summary>
internal static unsafe class QuantMatMul
{
    [ThreadStatic] static float[]? _scratch;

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
        long rowBytes = GgmlQuant.ByteLength(weight.Type, k);
        GgmlType type = weight.Type;

        fixed (float* xp = x)
        fixed (float* yp = y)
        {
            nint xAddr = (nint)xp;
            nint yAddr = (nint)yp;
            nint dataAddr = (nint)data;
            int workers = n >= 64 ? Math.Min(RowWorkers.Count, n) : 1;
            if (workers == 1)
            {
                MulRange(type, (byte*)dataAddr, rowBytes, (float*)xAddr, (float*)yAddr, m, k, n, 0, n);
                return;
            }

            RowWorkers.Run(workers, worker =>
            {
                int start = (int)((long)worker * n / workers);
                int end = (int)((long)(worker + 1) * n / workers);
                MulRange(type, (byte*)dataAddr, rowBytes, (float*)xAddr, (float*)yAddr, m, k, n, start, end);
            });
        }
    }

    static void MulRange(GgmlType type, byte* data, long rowBytes, float* x, float* y, int m, int k, int n, int start, int end)
    {
        if (m == 1)
        {
            for (int row = start; row < end; row++)
                y[row] = QuantDot.Row(type, data + row * rowBytes, x, k);
            return;
        }

        float[] scratch = _scratch ??= new float[Gemm.Panel * 10240];
        if (scratch.Length < Gemm.Panel * k)
            _scratch = scratch = new float[Gemm.Panel * k];

        fixed (float* wp = scratch)
        {
            int row = start;
            for (; row <= end - Gemm.Panel; row += Gemm.Panel)
            {
                for (int r = 0; r < Gemm.Panel; r++)
                    DequantRow(type, data + (row + r) * rowBytes, k, wp + r * k);
                Gemm.PanelMul(wp, Gemm.Panel, k, x, m, y, n, row);
            }

            int tail = end - row;
            if (tail > 0)
            {
                for (int r = 0; r < tail; r++)
                    DequantRow(type, data + (row + r) * rowBytes, k, wp + r * k);
                Gemm.PanelMul(wp, tail, k, x, m, y, n, row);
            }
        }
    }

    static void DequantRow(GgmlType type, byte* row, int k, float* dst)
    {
        switch (type)
        {
            case GgmlType.Q4_K:
                for (int offset = 0; offset < k; offset += GgmlQuant.QkK)
                    QuantDot.DequantQ4KBlock(row + (offset / GgmlQuant.QkK) * 144, dst + offset);
                return;
            case GgmlType.Q5_K:
                for (int offset = 0; offset < k; offset += GgmlQuant.QkK)
                    QuantDot.DequantQ5KBlock(row + (offset / GgmlQuant.QkK) * 176, dst + offset);
                return;
            case GgmlType.Q6_K:
                for (int offset = 0; offset < k; offset += GgmlQuant.QkK)
                    QuantDot.DequantQ6KBlock(row + (offset / GgmlQuant.QkK) * 210, dst + offset);
                return;
            default:
                GgmlQuant.DequantizeRow(type, row, k, new Span<float>(dst, k));
                return;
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
