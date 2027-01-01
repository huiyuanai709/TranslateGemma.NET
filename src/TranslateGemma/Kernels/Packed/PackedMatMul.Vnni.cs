using System.Runtime.InteropServices;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels.Packed;

/// <summary>AVX-512 VNNI dispatch. Prefill and decode read the same aligned panels.</summary>
internal static unsafe partial class PackedMatMul
{
    static bool UseVnni => GemmVnni.IsSupported;

    static BlockQ8Kx4Vnni* _quads;
    static BlockQ8KVnni* _rows;
    static nuint _quadBytes, _rowBytes;

    readonly struct Product(PackedPanel panel, float* y, int groups)
    {
        public readonly PackedPanel Panel = panel;
        public readonly float* Y = y;
        public readonly int Groups = groups;
    }

    static bool MulVnni(GgufFile file, float* x, int m, GgufTensor w0, float* y0,
        GgufTensor? w1 = null, float* y1 = null, GgufTensor? w2 = null, float* y2 = null)
    {
        int k = w0.RowsWidth;
        if (!CanPrefill(w0) || (w1 is not null && (!CanPrefill(w1) || w1.RowsWidth != k)) || (w2 is not null && (!CanPrefill(w2) || w2.RowsWidth != k)))
            return false;

        Product p0 = new(GetPanel(file, w0), y0, w0.RowCount / 8);
        Product p1 = w1 is null ? default : new(GetPanel(file, w1), y1, w1.RowCount / 8);
        Product p2 = w2 is null ? default : new(GetPanel(file, w2), y2, w2.RowCount / 8);
        int nb = k / Qk.SuperBlock;
        int quads = m / 4;
        int tail = m & 3;
        BlockQ8Kx4Vnni* a4 = RentAligned(ref _quads, ref _quadBytes, (nuint)quads * (nuint)nb * (nuint)sizeof(BlockQ8Kx4Vnni));
        BlockQ8KVnni* a1 = RentAligned(ref _rows, ref _rowBytes, (nuint)tail * (nuint)nb * (nuint)sizeof(BlockQ8KVnni));
        QuantizeVnni(x, m, k, a4, a1);

        int total = p0.Groups + p1.Groups + p2.Groups;
        if (m == 1)
        {
            // Decode streams each panel once from memory, so workers keep long contiguous runs.
            RowWorkers.RunRanges(total, minimum: 8, (start, end) => Groups(start, end));
        }
        else
        {
            RowWorkers.RunItems(total, minimum: 8, g => Groups(g, g + 1));
        }
        return true;

        void Groups(int start, int end)
        {
            for (int g = start; g < end; g++)
            {
                if (g < p0.Groups) Group(p0, g);
                else if (g < p0.Groups + p1.Groups) Group(p1, g - p0.Groups);
                else Group(p2, g - p0.Groups - p1.Groups);
            }
        }

        void Group(in Product p, int g)
        {
            long ldc = p.Groups * 8L;
            float* dst = p.Y + g * 8;
            int q = 0;
            if (p.Panel.Q4Vnni != null)
            {
                BlockQ4Kx8Vnni* w = p.Panel.Q4Vnni + (long)g * nb;
                for (; q + 2 <= quads; q += 2) GemmVnni.Q4Rows8(nb, w, a4 + (long)q * nb, a4 + (q + 1L) * nb, dst + q * 4 * ldc, ldc);
                if (q < quads) GemmVnni.Q4Rows4(nb, w, a4 + (long)q * nb, dst + q * 4 * ldc, ldc);
                for (int r = 0; r < tail; r++) GemmVnni.Q4Row1(nb, w, a1 + (long)r * nb, dst + (quads * 4 + r) * ldc);
            }
            else
            {
                BlockQ6Kx8Vnni* w = p.Panel.Q6Vnni + (long)g * nb;
                for (; q + 2 <= quads; q += 2) GemmVnni.Q6Rows8(nb, w, a4 + (long)q * nb, a4 + (q + 1L) * nb, dst + q * 4 * ldc, ldc);
                if (q < quads) GemmVnni.Q6Rows4(nb, w, a4 + (long)q * nb, dst + q * 4 * ldc, ldc);
                for (int r = 0; r < tail; r++) GemmVnni.Q6Row1(nb, w, a1 + (long)r * nb, dst + (quads * 4 + r) * ldc);
            }
        }
    }

    static void QuantizeVnni(float* x, int m, int k, BlockQ8Kx4Vnni* a4, BlockQ8KVnni* a1)
    {
        int nb = k / Qk.SuperBlock;
        int quads = m / 4;
        RowWorkers.RunItems(quads, minimum: 4, g => VnniPack.Quantize4(x + (long)g * 4 * k, a4 + (long)g * nb, k));
        for (int r = 0; r < (m & 3); r++)
            VnniPack.Quantize1(x + (long)(quads * 4 + r) * k, a1 + (long)r * nb, k);
    }

    static PackedPanel PackVnni(GgufFile file, GgufTensor weight)
    {
        int nb = weight.RowsWidth / Qk.SuperBlock;
        int groups = weight.RowCount / 8;
        if (weight.Type == GgmlType.Q4_K)
        {
            BlockQ4Kx8Vnni* q4 = PackedPanel.Alloc<BlockQ4Kx8Vnni>(groups, nb);
            BlockQ4K* src = (BlockQ4K*)file.Data(weight);
            RowWorkers.RunItems(groups, minimum: 2, g => VnniPack.Q4(src + g * 8L * nb, nb, q4 + (long)g * nb, nb));
            return new PackedPanel { Q4Vnni = q4 };
        }

        BlockQ6Kx8Vnni* q6 = PackedPanel.Alloc<BlockQ6Kx8Vnni>(groups, nb);
        BlockQ6K* q6src = (BlockQ6K*)file.Data(weight);
        RowWorkers.RunItems(groups, minimum: 2, g => VnniPack.Q6(q6src + g * 8L * nb, nb, q6 + (long)g * nb, nb));
        return new PackedPanel { Q6Vnni = q6 };
    }

    static T* RentAligned<T>(ref T* slot, ref nuint held, nuint bytes) where T : unmanaged
    {
        if (held < bytes)
        {
            NativeMemory.AlignedFree(slot);
            slot = (T*)NativeMemory.AlignedAlloc(bytes, 64);
            held = bytes;
        }
        return slot;
    }
}
