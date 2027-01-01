using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// Eight Q4_K columns for the AVX-512 VNNI kernels, 1216 bytes against 1152 for the source rows.
/// Scales and mins are decoded to bytes, so the panel needs no wide sidecar and decode can stream
/// it from memory as well. Every 64-byte weight vector is cache-line aligned.
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct BlockQ4Kx8Vnni
{
    public fixed float D[8];
    public fixed float Dmin[8];
    /// <summary>[sub-block * 8 + column].</summary>
    public fixed byte Scales[64];
    /// <summary>[pair * 16 + column * 2 + half], one pair per 64 values.</summary>
    public fixed byte Mins[64];
    /// <summary>Vector t holds bytes 8t..8t+7 of each source row, columns 0..7 in order.</summary>
    public fixed byte Qs[1024];
}

/// <summary>
/// Eight Q6_K columns, still six bits per weight. For each 32 values the low nibbles sit in two
/// vectors (values 0-7 and 16-23, then 8-15 and 24-31) and the high bit pairs in one.
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct BlockQ6Kx8Vnni
{
    public fixed float D[8];
    fixed byte _pad[32];
    /// <summary>[sub-block * 8 + column].</summary>
    public fixed sbyte Scales[128];
    public fixed byte Ql[1024];
    public fixed byte Qh[512];
}

/// <summary>Four activation rows, interleaved by eight values, with the sums the VNNI kernels need.</summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct BlockQ8Kx4Vnni
{
    /// <summary>[d0 d0 d1 d1 d2 d2 d3 d3].</summary>
    public fixed float D[8];
    fixed byte _pad[32];
    public fixed sbyte Qs[1024];
    /// <summary>
    /// [pair * 8 + lane]: two int16 sums of 32 values, lanes [r0 r0 r1 r1 r2 r2 r3 r3].
    /// </summary>
    public fixed int Pairs[32];
    /// <summary>[sub-block * 8 + row * 2 + half]: -32 times the sum of values 0-3, 8-11 or 4-7, 12-15.</summary>
    public fixed int Bias[128];
}

/// <summary>One activation row with the same side sums as <see cref="BlockQ8Kx4Vnni"/>.</summary>
[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct BlockQ8KVnni
{
    public float D;
    fixed byte _pad[44];
    public fixed int Pairs[4];
    public fixed sbyte Qs[256];
    public fixed int Bias[32];
}

/// <summary>Packs weights and activations for the AVX-512 VNNI panel kernels.</summary>
internal static unsafe class VnniPack
{
    public static void Q4(BlockQ4K* src, long rowStride, BlockQ4Kx8Vnni* dst, int nb)
    {
        uint* utmp = stackalloc uint[4];
        for (int b = 0; b < nb; b++, dst++)
        {
            for (int c = 0; c < 8; c++)
            {
                BlockQ4K* block = src + c * rowStride + b;
                dst->D[c] = HalfBits.ToSingle(block->D);
                dst->Dmin[c] = HalfBits.ToSingle(block->Dmin);
                Q4K.UnpackScales(block->Scales, utmp);
                byte* scales = (byte*)utmp;
                for (int s = 0; s < 8; s++)
                {
                    dst->Scales[s * 8 + c] = scales[s];
                    dst->Mins[(s >> 1) * 16 + c * 2 + (s & 1)] = scales[8 + s];
                }
                ulong* from = (ulong*)block->Qs;
                ulong* to = (ulong*)dst->Qs + c;
                for (int t = 0; t < 16; t++) to[t * 8] = from[t];
            }
        }
    }

    public static void Q6(BlockQ6K* src, long rowStride, BlockQ6Kx8Vnni* dst, int nb)
    {
        const ulong low4 = 0x0F0F0F0F0F0F0F0F;
        const ulong low2 = 0x0303030303030303;
        ulong* values = stackalloc ulong[32];
        for (int b = 0; b < nb; b++, dst++)
        {
            for (int c = 0; c < 8; c++)
            {
                BlockQ6K* block = src + c * rowStride + b;
                dst->D[c] = HalfBits.ToSingle(block->D);
                for (int s = 0; s < 16; s++) dst->Scales[s * 8 + c] = block->Scales[s];
                Expand(block, (byte*)values);
                ulong* ql = (ulong*)dst->Ql + c;
                ulong* qh = (ulong*)dst->Qh + c;
                for (int g = 0; g < 8; g++)
                {
                    ulong v0 = values[g * 4], v1 = values[g * 4 + 1], v2 = values[g * 4 + 2], v3 = values[g * 4 + 3];
                    ql[g * 16] = (v0 & low4) | ((v2 & low4) << 4);
                    ql[g * 16 + 8] = (v1 & low4) | ((v3 & low4) << 4);
                    qh[g * 8] = ((v0 >> 4) & low2) | (((v1 >> 4) & low2) << 2) | (((v2 >> 4) & low2) << 4) | (((v3 >> 4) & low2) << 6);
                }
            }
        }
    }

    /// <summary>One Q6_K block to 256 unsigned 6-bit values.</summary>
    static void Expand(BlockQ6K* block, byte* values)
    {
        Vector256<byte> m15 = Vector256.Create((byte)0x0F);
        Vector256<byte> m48 = Vector256.Create((byte)0x30);
        for (int j = 0; j < 2; j++)
        {
            Vector256<byte> l0 = Vector256.Load(block->Ql + j * 64);
            Vector256<byte> l1 = Vector256.Load(block->Ql + j * 64 + 32);
            Vector256<byte> h = Vector256.Load(block->Qh + j * 32);
            byte* v = values + j * 128;
            ((l0 & m15) | (Vector256.ShiftLeft(h.AsUInt16(), 4).AsByte() & m48)).Store(v);
            ((l1 & m15) | (Vector256.ShiftLeft(h.AsUInt16(), 2).AsByte() & m48)).Store(v + 32);
            ((Vector256.ShiftRightLogical(l0.AsUInt16(), 4).AsByte() & m15) | (h & m48)).Store(v + 64);
            ((Vector256.ShiftRightLogical(l1.AsUInt16(), 4).AsByte() & m15) | (Vector256.ShiftRightLogical(h.AsUInt16(), 2).AsByte() & m48)).Store(v + 96);
        }
    }

    /// <summary>Quantizes one activation row to Q8_K and adds the side sums.</summary>
    [SkipLocalsInit]
    public static void Quantize1(float* x, BlockQ8KVnni* y, int k)
    {
        int nb = k / Qk.SuperBlock;
        for (int b = 0; b < nb; b++, x += Qk.SuperBlock, y++)
        {
            y->D = QuantizeBlock(x, y->Qs);
            Vector128<byte> ones = Vector128.Create((byte)1);
            int* halves = y->Bias;
            for (int s = 0; s < 16; s++)
            {
                Vector128<int> v = AvxVnni.MultiplyWideningAndAdd(Vector128<int>.Zero, ones, Vector128.Load(y->Qs + s * 16));
                v = Sse2.Add(v, Sse2.UnpackHigh(v.AsInt64(), v.AsInt64()).AsInt32());
                *(long*)(halves + s * 2) = v.AsInt64().ToScalar();
            }
            for (int p = 0; p < 4; p++)
            {
                int* h = halves + p * 8;
                y->Pairs[p] = Pair(h[0] + h[1] + h[2] + h[3], h[4] + h[5] + h[6] + h[7]);
            }
            for (int i = 0; i < 32; i++) halves[i] *= -32;
        }
    }

    /// <summary>Quantizes four consecutive activation rows of length <paramref name="k"/>.</summary>
    [SkipLocalsInit]
    public static void Quantize4(float* x, BlockQ8Kx4Vnni* y, int k)
    {
        int nb = k / Qk.SuperBlock;
        sbyte* rows = stackalloc sbyte[4 * Qk.SuperBlock];
        Vector256<byte> ones = Vector256.Create((byte)1);
        for (int b = 0; b < nb; b++, x += Qk.SuperBlock, y++)
        {
            for (int r = 0; r < 4; r++)
                y->D[r * 2] = y->D[r * 2 + 1] = QuantizeBlock(x + (long)r * k, rows + r * Qk.SuperBlock);

            for (int t = 0; t < 32; t += 4)
            {
                // Four rows of four qwords, transposed to one qword per row.
                Vector256<long> r0 = Vector256.Load((long*)rows + t);
                Vector256<long> r1 = Vector256.Load((long*)rows + 32 + t);
                Vector256<long> r2 = Vector256.Load((long*)rows + 64 + t);
                Vector256<long> r3 = Vector256.Load((long*)rows + 96 + t);
                Vector256<long> a = Avx2.UnpackLow(r0, r1), c = Avx2.UnpackHigh(r0, r1);
                Vector256<long> e = Avx2.UnpackLow(r2, r3), g = Avx2.UnpackHigh(r2, r3);
                long* q = (long*)y->Qs + t * 4;
                Avx2.Permute2x128(a, e, 0x20).Store(q);
                Avx2.Permute2x128(c, g, 0x20).Store(q + 4);
                Avx2.Permute2x128(a, e, 0x31).Store(q + 8);
                Avx2.Permute2x128(c, g, 0x31).Store(q + 12);
            }

            for (int p = 0; p < 4; p++)
            {
                Vector256<int> s0 = Sum16(y->Qs + p * 256, ones), s1 = Sum16(y->Qs + p * 256 + 64, ones);
                Vector256<int> s2 = Sum16(y->Qs + p * 256 + 128, ones), s3 = Sum16(y->Qs + p * 256 + 192, ones);
                int* bias = y->Bias + p * 32;
                Avx2.Subtract(Vector256<int>.Zero, Avx2.ShiftLeftLogical(s0, 5)).Store(bias);
                Avx2.Subtract(Vector256<int>.Zero, Avx2.ShiftLeftLogical(s1, 5)).Store(bias + 8);
                Avx2.Subtract(Vector256<int>.Zero, Avx2.ShiftLeftLogical(s2, 5)).Store(bias + 16);
                Avx2.Subtract(Vector256<int>.Zero, Avx2.ShiftLeftLogical(s3, 5)).Store(bias + 24);
                Vector256<int> lo = Avx2.Add(s0, s1), hi = Avx2.Add(s2, s3);
                for (int r = 0; r < 4; r++)
                    y->Pairs[p * 8 + r * 2] = y->Pairs[p * 8 + r * 2 + 1] =
                        Pair(lo.GetElement(r * 2) + lo.GetElement(r * 2 + 1), hi.GetElement(r * 2) + hi.GetElement(r * 2 + 1));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<int> Sum16(sbyte* q, Vector256<byte> ones) =>
        AvxVnni.MultiplyWideningAndAdd(
            AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, ones, Vector256.Load(q)), ones, Vector256.Load(q + 32));

    static int Pair(int lo, int hi) => (ushort)(short)lo | (hi << 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float QuantizeBlock(float* x, sbyte* q)
    {
        // A zero block returns scale 0, which writes zeros below.
        float scale = Q8K.ScaleBlock(x, out float delta);
        Vector512<float> sv = Vector512.Create(scale);
        for (int i = 0; i < Qk.SuperBlock; i += 16)
            Avx512F.ConvertToVector128SByteWithSaturation(
                Avx512F.ConvertToVector512Int32(Avx512F.Multiply(Vector512.Load(x + i), sv))).Store(q + i);
        return delta;
    }
}
