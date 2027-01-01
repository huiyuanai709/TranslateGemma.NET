using System.Runtime.InteropServices;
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

    public static bool TryMul(GgufFile file, GgufTensor weight, float* x, int m, float* y)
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
        nuint actBytes = (nuint)((padded / 4) * nb * Qk.Q8Kx4Size);
        BlockQ8Kx4* q8 = RentQ8(actBytes);
        float* paddedX = null;
        float* paddedY = null;
        try
        {
            float* src = x;
            float* dst = y;
            if (padded != m)
            {
                paddedX = (float*)NativeMemory.Alloc((nuint)((long)padded * k * sizeof(float)));
                paddedY = (float*)NativeMemory.Alloc((nuint)((long)padded * n * sizeof(float)));
                Buffer.MemoryCopy(x, paddedX, (long)padded * k * sizeof(float), (long)m * k * sizeof(float));
                NativeMemory.Clear(paddedX + m * k, (nuint)((long)(padded - m) * k * sizeof(float)));
                src = paddedX;
                dst = paddedY;
            }

            for (int g = 0; g < padded / 4; g++)
                QuantizeQ8Kx4.Quantize4x8(src + g * 4 * k, q8 + g * nb, k);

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

            if (padded != m)
                Buffer.MemoryCopy(paddedY, y, (long)m * n * sizeof(float), (long)m * n * sizeof(float));
            return true;
        }
        finally
        {
            if (paddedX != null) NativeMemory.Free(paddedX);
            if (paddedY != null) NativeMemory.Free(paddedY);
        }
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

        int bytes = Q8K.RowBytes(k);
        if (_gemvQ8Bytes < bytes)
        {
            if (_gemvQ8 != null) NativeMemory.Free(_gemvQ8);
            _gemvQ8 = (BlockQ8K*)NativeMemory.Alloc((nuint)bytes);
            _gemvQ8Bytes = bytes;
        }
        Q8K.QuantizeRow(x, _gemvQ8, k);

        int nb = k / Qk.SuperBlock;
        byte* data = file.Data(weight);
        int workers = n >= 64 ? Math.Min(RowWorkers.Count, n) : 1;
        void Range(int start, int end)
        {
            if (weight.Type == GgmlType.Q4_K)
            {
                BlockQ4K* rows = (BlockQ4K*)data;
                for (int row = start; row < end; row++)
                    y[row] = VecDotQ4K.Dot(rows + row * nb, _gemvQ8, k);
            }
            else
            {
                BlockQ6K* rows = (BlockQ6K*)data;
                for (int row = start; row < end; row++)
                    y[row] = Q6K.Dot(rows + row * nb, _gemvQ8, k);
            }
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
