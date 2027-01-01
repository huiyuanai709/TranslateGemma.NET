using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels;

/// <summary>
/// Matrix products against packed GGML weights.
/// Decode uses a fused quantized row dot. Prefill dequantizes each weight row once and reuses it across tokens.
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
        long rowBytes = GgmlQuant.ByteLength(weight.Type, k);
        GgmlType type = weight.Type;

        fixed (float* xp = x)
        fixed (float* yp = y)
        {
            nint xAddr = (nint)xp;
            nint yAddr = (nint)yp;
            nint dataAddr = (nint)data;
            int workers = n >= 64 ? Math.Max(1, Environment.ProcessorCount) : 1;
            if (workers == 1)
            {
                MulRange(type, (byte*)dataAddr, rowBytes, (float*)xAddr, (float*)yAddr, m, k, n, 0, n);
                return;
            }

            Parallel.For(0, workers, worker =>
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

        const int panel = 4;
        float* scratch = stackalloc float[panel * k];
        int panelRow = start;
        for (; panelRow <= end - panel; panelRow += panel)
        {
            for (int r = 0; r < panel; r++)
                DequantRow(type, data + (panelRow + r) * rowBytes, k, scratch + r * k);
            for (int i = 0; i < m; i++)
            {
                float* xi = x + i * k;
                for (int r = 0; r < panel; r++)
                    y[i * n + panelRow + r] = SimdOps.Dot(new ReadOnlySpan<float>(scratch + r * k, k), new ReadOnlySpan<float>(xi, k));
            }
        }
        for (; panelRow < end; panelRow++)
        {
            DequantRow(type, data + panelRow * rowBytes, k, scratch);
            for (int i = 0; i < m; i++)
                y[i * n + panelRow] = SimdOps.Dot(new ReadOnlySpan<float>(scratch, k), new ReadOnlySpan<float>(x + i * k, k));
        }
    }

    static void DequantRow(GgmlType type, byte* row, int k, float* dst)
    {
        int offset = 0;
        switch (type)
        {
            case GgmlType.Q4_K:
                for (; offset < k; offset += GgmlQuant.QkK)
                    QuantDot.DequantQ4KBlock(row + (offset / GgmlQuant.QkK) * 144, dst + offset);
                return;
            case GgmlType.Q5_K:
                for (; offset < k; offset += GgmlQuant.QkK)
                    QuantDot.DequantQ5KBlock(row + (offset / GgmlQuant.QkK) * 176, dst + offset);
                return;
            case GgmlType.Q6_K:
                for (; offset < k; offset += GgmlQuant.QkK)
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
