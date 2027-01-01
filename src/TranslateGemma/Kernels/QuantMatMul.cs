using System.Runtime.Intrinsics.X86;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels;

/// <summary>
/// Matrix products against packed GGML weights.
/// Each worker dequantizes a panel of rows once, then a SIMD microkernel multiplies that panel by every token.
/// </summary>
internal static unsafe class QuantMatMul
{
    [ThreadStatic] static float[]? _scratch;
    static sbyte[]? _q8;
    static float[]? _q8Scales;
    static int[]? _q8Sums;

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
            if (Packed.PackedMatMul.TryMul(file, weight, xp, m, yp, x.Length, y.Length))
                return;
        }

        bool vnni = m == 1 && type == GgmlType.Q4_K && AvxVnni.IsSupported && Avx2.IsSupported && k % GgmlQuant.QkK == 0;
        if (vnni)
        {
            int blocks = k / GgmlQuant.QkK;
            if (_q8 is null || _q8.Length < k) _q8 = new sbyte[k];
            if (_q8Scales is null || _q8Scales.Length < blocks) _q8Scales = new float[blocks];
            if (_q8Sums is null || _q8Sums.Length < blocks * 8) _q8Sums = new int[blocks * 8];
            fixed (float* xp = x)
            fixed (sbyte* qp = _q8)
            fixed (float* sp = _q8Scales)
            fixed (int* bp = _q8Sums)
                QuantDot.QuantizeQ8K(xp, k, qp, sp, bp);
        }

        fixed (float* xp = x)
        fixed (float* yp = y)
        fixed (sbyte* qp = _q8)
        fixed (float* sp = _q8Scales)
        fixed (int* bp = _q8Sums)
        {
            nint xAddr = (nint)xp;
            nint yAddr = (nint)yp;
            nint dataAddr = (nint)data;
            nint qAddr = (nint)qp;
            nint sAddr = (nint)sp;
            nint bAddr = (nint)bp;
            int workers = n >= 64 ? Math.Min(RowWorkers.Count, n) : 1;
            if (workers == 1)
            {
                MulRange(type, (byte*)dataAddr, rowBytes, (float*)xAddr, (float*)yAddr, m, k, n, 0, n, vnni, (sbyte*)qAddr, (float*)sAddr, (int*)bAddr);
                return;
            }

            RowWorkers.Run(workers, worker =>
            {
                int start = (int)((long)worker * n / workers);
                int end = (int)((long)(worker + 1) * n / workers);
                MulRange(type, (byte*)dataAddr, rowBytes, (float*)xAddr, (float*)yAddr, m, k, n, start, end, vnni, (sbyte*)qAddr, (float*)sAddr, (int*)bAddr);
            });
        }
    }

    /// <summary>
    /// Two or three products that share the same activation rows. Prefill quantizes those
    /// rows once; decode quantizes the single activation once and walks every output row
    /// in one worker pass.
    /// </summary>
    public static void MulShared(GgufFile file, ReadOnlySpan<float> x, int m,
        GgufTensor w0, Span<float> y0, GgufTensor w1, Span<float> y1, GgufTensor? w2 = null, Span<float> y2 = default)
    {
        int count = w2 is null ? 2 : 3;
        int k = w0.RowsWidth;
        if (x.Length < m * k || y0.Length < m * w0.RowCount || y1.Length < m * w1.RowCount
            || (count == 3 && y2.Length < m * w2!.RowCount))
            throw new ArgumentException("MatMul buffer is smaller than the requested shape.");

        fixed (float* xp = x)
        fixed (float* p0 = y0)
        fixed (float* p1 = y1)
        fixed (float* p2 = y2)
        {
            if (Packed.PackedMatMul.TryMulShared(file, xp, m, w0, p0, w1, p1, w2, p2, count, x.Length, y0.Length, y1.Length, y2.Length))
                return;
        }

        Mul(file, w0, x, m, y0);
        Mul(file, w1, x, m, y1);
        if (w2 is not null) Mul(file, w2, x, m, y2);
    }

    static void MulRange(GgmlType type, byte* data, long rowBytes, float* x, float* y, int m, int k, int n, int start, int end, bool vnni, sbyte* q8, float* scales, int* groupSums)
    {
        if (m == 1)
        {
            for (int row = start; row < end; row++)
            {
                if (Sse.IsSupported && row + 1 < end)
                {
                    byte* next = data + (row + 1) * rowBytes;
                    for (long off = 0; off < rowBytes; off += 64)
                        Sse.Prefetch0(next + off);
                }
                y[row] = vnni
                    ? QuantDot.RowQ4KVnni(data + row * rowBytes, q8, scales, groupSums, k)
                    : QuantDot.Row(type, data + row * rowBytes, x, k);
            }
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
