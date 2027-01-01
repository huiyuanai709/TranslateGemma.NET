using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// Prefill against Q4_K and Q6_K weights repacked into 8-column panels.
/// Activations are quantized to Q8_K and multiplied with the integer panel kernels.
/// </summary>
internal static unsafe class PackedMatMul
{
    static readonly Dictionary<nint, Panel> Panels = new();
    static readonly object Gate = new();

    internal static long RepackTicks;
    internal static int RepackCount;

    public static bool TryMul(GgufFile file, GgufTensor weight, float* x, int m, float* y, int xFloats = 0, int yFloats = 0)
    {
        if (m == 1) return TryGemv(file, weight, x, y);
        if (m < 2 || !Simd.UsePanels) return false;
        if (weight.Type is not (GgmlType.Q4_K or GgmlType.Q6_K)) return false;
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        if (k % Qk.SuperBlock != 0 || n % 8 != 0) return false;

        Panel panel = GetPanel(file, weight);
        int padded = (m + 3) & ~3;
        int nb = k / Qk.SuperBlock;
        BlockQ8Kx4* q8 = RentQ8((nuint)((padded / 4) * nb * Qk.Q8Kx4Size));
        float* src = PrepareInput(x, xFloats, m, k, padded);
        float* dst = PrepareOutput(y, yFloats, m, n, padded, slot: 0);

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
        if (m == 1) return TryGemvShared(file, x, w0, y0, w1, y1, w2, y2, count);
        if (m < 2 || !Simd.UsePanels) return false;
        if (!CanPrefill(w0) || !CanPrefill(w1) || (count == 3 && (w2 is null || !CanPrefill(w2)))) return false;
        int k = w0.RowsWidth;
        if (w1.RowsWidth != k || (count == 3 && w2!.RowsWidth != k)) return false;

        Panel p0 = GetPanel(file, w0);
        Panel p1 = GetPanel(file, w1);
        Panel? p2 = count == 3 ? GetPanel(file, w2!) : null;
        int padded = (m + 3) & ~3;
        int nb = k / Qk.SuperBlock;
        BlockQ8Kx4* q8 = RentQ8((nuint)((padded / 4) * nb * Qk.Q8Kx4Size));
        float* src = PrepareInput(x, xFloats, m, k, padded);
        float* d0 = PrepareOutput(y0, y0Floats, m, w0.RowCount, padded, slot: 0);
        float* d1 = PrepareOutput(y1, y1Floats, m, w1.RowCount, padded, slot: 1);
        float* d2 = count == 3 ? PrepareOutput(y2, y2Floats, m, w2!.RowCount, padded, slot: 2) : null;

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

    static float* PrepareInput(float* x, int xFloats, int m, int k, int padded)
    {
        if (padded == m) return x;
        if (xFloats >= padded * k)
        {
            NativeMemory.Clear(x + (long)m * k, (nuint)((long)(padded - m) * k * sizeof(float)));
            return x;
        }

        float* paddedX = RentPadX((nuint)((long)padded * k * sizeof(float)));
        Buffer.MemoryCopy(x, paddedX, (long)padded * k * sizeof(float), (long)m * k * sizeof(float));
        NativeMemory.Clear(paddedX + (long)m * k, (nuint)((long)(padded - m) * k * sizeof(float)));
        return paddedX;
    }

    static float* PrepareOutput(float* y, int yFloats, int m, int n, int padded, int slot)
    {
        if (padded == m || yFloats >= padded * n) return y;
        nuint bytes = (nuint)((long)padded * n * sizeof(float));
        return slot == 0 ? RentPadY(bytes) : slot == 1 ? RentPadY1(bytes) : RentPadY2(bytes);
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

    static void GemmPanel(Panel panel, float* dst, int n, BlockQ8Kx4* q8, int k, int padded)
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


    static BlockQ8K* _gemvQ8;
    static int _gemvQ8Bytes;

    static bool TryGemv(GgufFile file, GgufTensor weight, float* x, float* y)
    {
        if (weight.Type is not (GgmlType.Q4_K or GgmlType.Q6_K)) return false;
        if (!Simd.UseAvx2) return false;
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        if (k % Qk.SuperBlock != 0) return false;

        RentGemvQ8(k);
        Q8K.QuantizeRow(x, _gemvQ8, k);

        int nb = k / Qk.SuperBlock;
        byte* data = file.Data(weight);
        int workers = n >= 64 ? Math.Min(RowWorkers.Count, n) : 1;
        void Range(int start, int end)
        {
            GemvRows(weight.Type, data, y, start, end, nb, k);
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

    static bool TryGemvShared(GgufFile file, float* x,
        GgufTensor w0, float* y0, GgufTensor w1, float* y1, GgufTensor? w2, float* y2, int count)
    {
        if (!Simd.UseAvx2) return false;
        if (!CanGemv(w0) || !CanGemv(w1) || (count == 3 && (w2 is null || !CanGemv(w2)))) return false;
        int k = w0.RowsWidth;
        if (w1.RowsWidth != k || (count == 3 && w2!.RowsWidth != k)) return false;

        RentGemvQ8(k);
        Q8K.QuantizeRow(x, _gemvQ8, k);
        int total = w0.RowCount + w1.RowCount + (count == 3 ? w2!.RowCount : 0);
        int workers = total >= 64 ? Math.Min(RowWorkers.Count, total) : 1;
        void Body(int start, int end)
        {
            GemvSlice(file, w0, y0, 0, start, end, k);
            GemvSlice(file, w1, y1, w0.RowCount, start, end, k);
            if (count == 3) GemvSlice(file, w2!, y2, w0.RowCount + w1.RowCount, start, end, k);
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

    static void GemvSlice(GgufFile file, GgufTensor weight, float* y, int offset, int start, int end, int k)
    {
        int localStart = Math.Max(start, offset) - offset;
        int localEnd = Math.Min(end, offset + weight.RowCount) - offset;
        if (localStart >= localEnd) return;
        GemvRows(weight.Type, file.Data(weight), y, localStart, localEnd, k / Qk.SuperBlock, k);
    }

    static void GemvRows(GgmlType type, byte* data, float* y, int start, int end, int nb, int k)
    {
        if (type == GgmlType.Q4_K)
        {
            BlockQ4K* rows = (BlockQ4K*)data;
            long rowBytes = (long)nb * sizeof(BlockQ4K);
            for (int row = start; row < end; row++)
            {
                if (row + 1 < end) Prefetch(data + (row + 1) * rowBytes, rowBytes);
                y[row] = VecDotQ4K.Dot(rows + row * nb, _gemvQ8, k);
            }
        }
        else
        {
            BlockQ6K* rows = (BlockQ6K*)data;
            long rowBytes = (long)nb * sizeof(BlockQ6K);
            for (int row = start; row < end; row++)
            {
                if (row + 1 < end) Prefetch(data + (row + 1) * rowBytes, rowBytes);
                y[row] = Q6K.Dot(rows + row * nb, _gemvQ8, k);
            }
        }
    }

    static void Prefetch(byte* row, long bytes)
    {
        if (!Sse.IsSupported) return;
        for (long off = 0; off < bytes; off += 64)
            Sse.Prefetch0(row + off);
    }

    static void RentGemvQ8(int k)
    {
        int bytes = Q8K.RowBytes(k);
        if (_gemvQ8Bytes < bytes)
        {
            if (_gemvQ8 != null) NativeMemory.Free(_gemvQ8);
            _gemvQ8 = (BlockQ8K*)NativeMemory.Alloc((nuint)bytes);
            _gemvQ8Bytes = bytes;
        }
    }

    static BlockQ8Kx4* _prefillQ8;
    static nuint _prefillQ8Bytes;

    static BlockQ8Kx4* RentQ8(nuint bytes)
    {
        if (_prefillQ8Bytes < bytes)
        {
            if (_prefillQ8 != null) NativeMemory.Free(_prefillQ8);
            _prefillQ8 = (BlockQ8Kx4*)NativeMemory.Alloc(bytes);
            _prefillQ8Bytes = bytes;
        }
        return _prefillQ8;
    }

    static float* _padX, _padY, _padY1, _padY2;
    static nuint _padXBytes, _padYBytes, _padY1Bytes, _padY2Bytes;

    static float* RentPadX(nuint bytes) => RentPad(ref _padX, ref _padXBytes, bytes);
    static float* RentPadY(nuint bytes) => RentPad(ref _padY, ref _padYBytes, bytes);
    static float* RentPadY1(nuint bytes) => RentPad(ref _padY1, ref _padY1Bytes, bytes);
    static float* RentPadY2(nuint bytes) => RentPad(ref _padY2, ref _padY2Bytes, bytes);

    static float* RentPad(ref float* slot, ref nuint held, nuint bytes)
    {
        if (held < bytes)
        {
            if (slot != null) NativeMemory.Free(slot);
            slot = (float*)NativeMemory.Alloc(bytes);
            held = bytes;
        }
        return slot;
    }

    static Panel GetPanel(GgufFile file, GgufTensor weight)
    {
        nint key = (nint)file.Data(weight);
        lock (Gate)
        {
            if (Panels.TryGetValue(key, out Panel? existing)) return existing;
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            Panel created = Pack(file, weight);
            RepackTicks += System.Diagnostics.Stopwatch.GetTimestamp() - t0;
            RepackCount++;
            Panels[key] = created;
            return created;
        }
    }

    static Panel Pack(GgufFile file, GgufTensor weight)
    {
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        int nb = k / Qk.SuperBlock;
        int groups = n / 8;
        if (weight.Type == GgmlType.Q4_K)
        {
            BlockQ4Kx8* packed = (BlockQ4Kx8*)NativeMemory.Alloc((nuint)(groups * nb * sizeof(BlockQ4Kx8)));
            BlockQ4Kx8Meta* meta = (BlockQ4Kx8Meta*)NativeMemory.Alloc((nuint)(groups * nb * sizeof(BlockQ4Kx8Meta)));
            BlockQ4K* src = (BlockQ4K*)file.Data(weight);
            ParallelGroups(groups, g =>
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
            return new Panel { Q4 = packed, Meta = meta };
        }

        BlockQ6Kx8* q6 = (BlockQ6Kx8*)NativeMemory.Alloc((nuint)(groups * nb * sizeof(BlockQ6Kx8)));
        BlockQ6K* q6src = (BlockQ6K*)file.Data(weight);
        ParallelGroups(groups, g =>
        {
            BlockQ6K* tmp = stackalloc BlockQ6K[8];
            for (int b = 0; b < nb; b++)
            {
                for (int r = 0; r < 8; r++)
                    tmp[r] = q6src[(g * 8 + r) * nb + b];
                RepackQ6K.MakeBlockX8(tmp, q6 + g * nb + b);
            }
        });
        return new Panel { Q6 = q6 };
    }

    static void ParallelGroups(int groups, Action<int> body)
    {
        int workers = Math.Min(RowWorkers.Count, Math.Max(1, groups));
        if (workers == 1)
        {
            for (int g = 0; g < groups; g++) body(g);
            return;
        }

        int cursor = 0;
        RowWorkers.Run(workers, _ =>
        {
            while (true)
            {
                int g = Interlocked.Increment(ref cursor) - 1;
                if (g >= groups) break;
                body(g);
            }
        });
    }

    sealed class Panel
    {
        public BlockQ4Kx8* Q4;
        public BlockQ4Kx8Meta* Meta;
        public BlockQ6Kx8* Q6;
    }
}
