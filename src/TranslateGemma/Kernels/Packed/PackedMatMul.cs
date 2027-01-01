using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using TranslateGemma.Gguf;
using TranslateGemma.Kernels;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// Prefill against Q4_K and Q6_K weights repacked into 8-column panels.
/// Activations are quantized to Q8_K and multiplied with the integer panel kernels.
/// </summary>
internal static unsafe partial class PackedMatMul
{
    static readonly object Gate = new();

    internal static long RepackTicks;
    internal static int RepackCount;

    public static bool TryMul(GgufFile file, GgufTensor weight, float* x, int m, float* y, int xFloats = 0, int yFloats = 0)
    {
        MatMulScratch scratch = MatMulScratch.Current;
        if (UseVnni && MulVnni(file, scratch, x, m, weight, y)) return true;
        if (m == 1) return TryGemv(file, scratch, weight, x, y);
        if (m < 2 || !Simd.UsePanels) return false;
        if (weight.Type is not (GgmlType.Q4_K or GgmlType.Q6_K)) return false;
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        if (k % Qk.SuperBlock != 0 || n % 8 != 0) return false;

        PackedPanel panel = GetPanel(file, weight);
        int padded = (m + 3) & ~3;
        int nb = k / Qk.SuperBlock;
        BlockQ8Kx4* q8 = scratch.PrefillQ8((nuint)((padded / 4) * nb * Qk.Q8Kx4Size));
        float* src = PrepareInput(scratch, x, xFloats, m, k, padded);
        float* dst = PrepareOutput(scratch, y, yFloats, m, n, padded, slot: 0);

        QuantizePrefill(src, q8, k, padded);
        GemmPanel(panel, dst, n, q8, k, padded);

        if (dst != y)
            Buffer.MemoryCopy(dst, y, (long)m * n * sizeof(float), (long)m * n * sizeof(float));
        return true;
    }

    public static bool TryMulShared(GgufFile file, float* x, int m,
        GgufTensor w0, float* y0, GgufTensor w1, float* y1, GgufTensor? w2, float* y2, int count,
        int xFloats = 0, int y0Floats = 0, int y1Floats = 0, int y2Floats = 0)
    {
        MatMulScratch scratch = MatMulScratch.Current;
        if (UseVnni && MulVnni(file, scratch, x, m, w0, y0, w1, y1, count == 3 ? w2 : null, y2)) return true;
        if (m == 1) return TryGemvShared(file, scratch, x, w0, y0, w1, y1, w2, y2, count);
        if (m < 2 || !Simd.UsePanels) return false;
        if (!CanPrefill(w0) || !CanPrefill(w1) || (count == 3 && (w2 is null || !CanPrefill(w2)))) return false;
        int k = w0.RowsWidth;
        if (w1.RowsWidth != k || (count == 3 && w2!.RowsWidth != k)) return false;

        PackedPanel p0 = GetPanel(file, w0);
        PackedPanel p1 = GetPanel(file, w1);
        PackedPanel? p2 = count == 3 ? GetPanel(file, w2!) : null;
        int padded = (m + 3) & ~3;
        int nb = k / Qk.SuperBlock;
        BlockQ8Kx4* q8 = scratch.PrefillQ8((nuint)((padded / 4) * nb * Qk.Q8Kx4Size));
        float* src = PrepareInput(scratch, x, xFloats, m, k, padded);
        float* d0 = PrepareOutput(scratch, y0, y0Floats, m, w0.RowCount, padded, slot: 0);
        float* d1 = PrepareOutput(scratch, y1, y1Floats, m, w1.RowCount, padded, slot: 1);
        float* d2 = count == 3 ? PrepareOutput(scratch, y2, y2Floats, m, w2!.RowCount, padded, slot: 2) : null;

        QuantizePrefill(src, q8, k, padded);
        GemmPanel(p0, d0, w0.RowCount, q8, k, padded);
        GemmPanel(p1, d1, w1.RowCount, q8, k, padded);
        if (p2 != null) GemmPanel(p2, d2, w2!.RowCount, q8, k, padded);

        if (d0 != y0)
            Buffer.MemoryCopy(d0, y0, (long)m * w0.RowCount * sizeof(float), (long)m * w0.RowCount * sizeof(float));
        if (d1 != y1)
            Buffer.MemoryCopy(d1, y1, (long)m * w1.RowCount * sizeof(float), (long)m * w1.RowCount * sizeof(float));
        if (count == 3 && d2 != y2)
            Buffer.MemoryCopy(d2, y2, (long)m * w2!.RowCount * sizeof(float), (long)m * w2!.RowCount * sizeof(float));
        return true;
    }

    static float* PrepareInput(MatMulScratch scratch, float* x, int xFloats, int m, int k, int padded)
    {
        if (padded == m) return x;
        if (xFloats >= padded * k)
        {
            NativeMemory.Clear(x + (long)m * k, (nuint)((long)(padded - m) * k * sizeof(float)));
            return x;
        }

        float* paddedX = scratch.PadX((nuint)((long)padded * k * sizeof(float)));
        Buffer.MemoryCopy(x, paddedX, (long)padded * k * sizeof(float), (long)m * k * sizeof(float));
        NativeMemory.Clear(paddedX + (long)m * k, (nuint)((long)(padded - m) * k * sizeof(float)));
        return paddedX;
    }

    static float* PrepareOutput(MatMulScratch scratch, float* y, int yFloats, int m, int n, int padded, int slot)
    {
        if (padded == m || yFloats >= padded * n) return y;
        nuint bytes = (nuint)((long)padded * n * sizeof(float));
        return slot == 0 ? scratch.PadY(bytes) : slot == 1 ? scratch.PadY1(bytes) : scratch.PadY2(bytes);
    }

    static bool CanPrefill(GgufTensor weight) =>
        weight.Type is GgmlType.Q4_K or GgmlType.Q6_K
        && weight.RowsWidth % Qk.SuperBlock == 0
        && weight.RowCount % 8 == 0;

    static void QuantizePrefill(float* src, BlockQ8Kx4* q8, int k, int padded)
    {
        int nb = k / Qk.SuperBlock;
        int groups = padded / 4;
        int workers = groups >= 4 ? Math.Min(RowWorkers.Count, groups) : 1;
        if (workers <= 1)
        {
            for (int g = 0; g < groups; g++)
                QuantizeQ8Kx4.Quantize4x8(src + g * 4 * k, q8 + g * nb, k);
            return;
        }

        int cursor = 0;
        RowWorkers.Run(workers, _ =>
        {
            while (true)
            {
                int g = Interlocked.Increment(ref cursor) - 1;
                if (g >= groups) break;
                QuantizeQ8Kx4.Quantize4x8(src + g * 4 * k, q8 + g * nb, k);
            }
        });
    }

    static void GemmPanel(PackedPanel panel, float* dst, int n, BlockQ8Kx4* q8, int k, int padded)
    {
        int nb = k / Qk.SuperBlock;
        int groups = n / 8;
        int gemmCursor = 0;
        int workers = n >= 64 ? Math.Min(RowWorkers.Count, groups) : 1;
        void Body(int worker)
        {
            while (true)
            {
                int g = Interlocked.Increment(ref gemmCursor) - 1;
                if (g >= groups) break;
                if (panel.Q4 != null)
                    GemmQ4K.Gemm8x8(k, dst + g * 8, n, panel.Q4 + g * nb, q8, padded, 8, panel.Meta + g * nb);
                else
                    GemmQ6K.Gemm8x8(k, dst + g * 8, n, panel.Q6 + g * nb, q8, padded, 8);
            }
        }

        if (workers <= 1) Body(0);
        else RowWorkers.Run(workers, Body);
    }


    static bool TryGemv(GgufFile file, MatMulScratch scratch, GgufTensor weight, float* x, float* y)
    {
        if (weight.Type is not (GgmlType.Q4_K or GgmlType.Q6_K)) return false;
        if (!Simd.UseAvx2) return false;
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        if (k % Qk.SuperBlock != 0) return false;

        BlockQ8K* q8 = scratch.GemvQ8(k);
        Q8K.QuantizeRow(x, q8, k);

        int nb = k / Qk.SuperBlock;
        byte* data = file.Data(weight);
        int workers = n >= 64 ? Math.Min(RowWorkers.Count, n) : 1;
        void Range(int start, int end)
        {
            GemvRows(weight.Type, data, q8, y, start, end, nb, k);
        }

        if (workers <= 1) Range(0, n);
        else
        {
            RowWorkers.Run(workers, worker =>
            {
                int start = (int)((long)worker * n / workers);
                int end = (int)((long)(worker + 1) * n / workers);
                Range(start, end);
            });
        }
        return true;
    }

    static bool TryGemvShared(GgufFile file, MatMulScratch scratch, float* x,
        GgufTensor w0, float* y0, GgufTensor w1, float* y1, GgufTensor? w2, float* y2, int count)
    {
        if (!Simd.UseAvx2) return false;
        if (!CanGemv(w0) || !CanGemv(w1) || (count == 3 && (w2 is null || !CanGemv(w2)))) return false;
        int k = w0.RowsWidth;
        if (w1.RowsWidth != k || (count == 3 && w2!.RowsWidth != k)) return false;

        BlockQ8K* q8 = scratch.GemvQ8(k);
        Q8K.QuantizeRow(x, q8, k);
        int total = w0.RowCount + w1.RowCount + (count == 3 ? w2!.RowCount : 0);
        int workers = total >= 64 ? Math.Min(RowWorkers.Count, total) : 1;
        void Body(int start, int end)
        {
            GemvSlice(file, q8, w0, y0, 0, start, end, k);
            GemvSlice(file, q8, w1, y1, w0.RowCount, start, end, k);
            if (count == 3) GemvSlice(file, q8, w2!, y2, w0.RowCount + w1.RowCount, start, end, k);
        }

        if (workers <= 1) Body(0, total);
        else
        {
            RowWorkers.Run(workers, worker =>
            {
                int start = (int)((long)worker * total / workers);
                int end = (int)((long)(worker + 1) * total / workers);
                Body(start, end);
            });
        }
        return true;
    }

    static bool CanGemv(GgufTensor weight) =>
        weight.Type is GgmlType.Q4_K or GgmlType.Q6_K && weight.RowsWidth % Qk.SuperBlock == 0;

    static void GemvSlice(GgufFile file, BlockQ8K* q8, GgufTensor weight, float* y, int offset, int start, int end, int k)
    {
        int localStart = Math.Max(start, offset) - offset;
        int localEnd = Math.Min(end, offset + weight.RowCount) - offset;
        if (localStart >= localEnd) return;
        GemvRows(weight.Type, file.Data(weight), q8, y, localStart, localEnd, k / Qk.SuperBlock, k);
    }

    static void GemvRows(GgmlType type, byte* data, BlockQ8K* q8, float* y, int start, int end, int nb, int k)
    {
        if (type == GgmlType.Q4_K)
        {
            BlockQ4K* rows = (BlockQ4K*)data;
            for (int row = start; row < end; row++)
                y[row] = VecDotQ4K.Dot(rows + row * nb, q8, k);
        }
        else
        {
            BlockQ6K* rows = (BlockQ6K*)data;
            for (int row = start; row < end; row++)
                y[row] = Q6K.Dot(rows + row * nb, q8, k);
        }
    }

    internal static bool CanPack(GgufTensor weight) => CanPrefill(weight);

    internal static int LayoutKind => UseVnni ? 2 : 1;

    internal static void EnsurePanel(GgufFile file, GgufTensor weight) => GetPanel(file, weight);

    internal static void PrepareCache(GgufFile file, string cachePath) => PanelCache.Prepare(file, cachePath);

    static PackedPanel GetPanel(GgufFile file, GgufTensor weight)
    {
        if (weight.Panel is { } existing)
        {
            ReleaseUnusedSourcePages(file, weight);
            return existing;
        }
        lock (Gate)
        {
            if (weight.Panel is { } raced)
            {
                ReleaseUnusedSourcePages(file, weight);
                return raced;
            }
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            PackedPanel created = UseVnni ? PackVnni(file, weight) : Pack(file, weight);
            RepackTicks += System.Diagnostics.Stopwatch.GetTimestamp() - t0;
            RepackCount++;
            weight.Panel = created;
            ReleaseUnusedSourcePages(file, weight);
            return created;
        }
    }

    /// <summary>
    /// Drops the original quantized pages once the panel is the only reader.
    /// AVX-512 VNNI decode reads panels. Other tiers still decode from the GGUF rows,
    /// and embedding lookup always reads <c>token_embd.weight</c>.
    /// </summary>
    internal static void ReleaseUnusedSourcePages(GgufFile file, GgufTensor weight)
    {
        if (!UseVnni || weight.Panel is null || !CanPack(weight)) return;
        if (weight.Name == "token_embd.weight") return;
        file.ReleaseSourcePages(weight);
    }

    internal static void ReleaseUnusedSourcePages(GgufFile file)
    {
        foreach (GgufTensor tensor in file.Tensors.Values)
            ReleaseUnusedSourcePages(file, tensor);
    }

    static PackedPanel Pack(GgufFile file, GgufTensor weight)
    {
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        int nb = k / Qk.SuperBlock;
        int groups = n / 8;
        if (weight.Type == GgmlType.Q4_K)
        {
            BlockQ4Kx8* packed = PackedPanel.Alloc<BlockQ4Kx8>(groups, nb);
            BlockQ4Kx8Meta* meta = PackedPanel.Alloc<BlockQ4Kx8Meta>(groups, nb);
            BlockQ4K* src = (BlockQ4K*)file.Data(weight);
            RowWorkers.RunItems(groups, minimum: 2, g =>
            {
                BlockQ4K* tmp = stackalloc BlockQ4K[8];
                for (int b = 0; b < nb; b++)
                {
                    for (int r = 0; r < 8; r++)
                        tmp[r] = src[(g * 8 + r) * nb + b];
                    RepackQ4K.MakeBlockX8(tmp, packed + g * nb + b);
                }
                RepackQ4K.BuildMeta(src + g * 8 * nb, meta + g * nb, k, 8);
            });
            return new PackedPanel { Q4 = packed, Meta = meta };
        }

        BlockQ6Kx8* q6 = PackedPanel.Alloc<BlockQ6Kx8>(groups, nb);
        BlockQ6K* q6src = (BlockQ6K*)file.Data(weight);
        RowWorkers.RunItems(groups, minimum: 2, g =>
        {
            BlockQ6K* tmp = stackalloc BlockQ6K[8];
            for (int b = 0; b < nb; b++)
            {
                for (int r = 0; r < 8; r++)
                    tmp[r] = q6src[(g * 8 + r) * nb + b];
                RepackQ6K.MakeBlockX8(tmp, q6 + g * nb + b);
            }
        });
        return new PackedPanel { Q6 = q6 };
    }
}
