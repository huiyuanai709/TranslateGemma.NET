using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels;

/// <summary>
/// Dot product of one packed weight row with a float activation vector.
/// Quantized rows are expanded one GGML block at a time into a stack buffer, then reduced with SIMD.
/// </summary>
internal static unsafe class QuantDot
{
    public static float Row(GgmlType type, byte* row, float* x, int k)
    {
        return type switch
        {
            GgmlType.F32 => SimdOps.Dot(new ReadOnlySpan<float>(row, k), new ReadOnlySpan<float>(x, k)),
            GgmlType.Q8_0 => DotQ80(row, x, k),
            GgmlType.Q4_K => DotQ4K(row, x, k),
            GgmlType.Q5_K => DotQ5K(row, x, k),
            GgmlType.Q6_K => DotQ6K(row, x, k),
            GgmlType.F16 => DotF16(row, x, k),
            GgmlType.BF16 => DotBF16(row, x, k),
            _ => DotFallback(type, row, x, k),
        };
    }

    static float DotFallback(GgmlType type, byte* row, float* x, int k)
    {
        float* tmp = stackalloc float[k];
        GgmlQuant.DequantizeRow(type, row, k, new Span<float>(tmp, k));
        return SimdOps.Dot(new ReadOnlySpan<float>(tmp, k), new ReadOnlySpan<float>(x, k));
    }

    static float DotF16(byte* row, float* x, int k)
    {
        float sum = 0;
        float* tmp = stackalloc float[32];
        int i = 0;
        for (; i <= k - 32; i += 32)
        {
            for (int j = 0; j < 32; j++) tmp[j] = (float)((Half*)row)[i + j];
            sum += SimdOps.Dot(new ReadOnlySpan<float>(tmp, 32), new ReadOnlySpan<float>(x + i, 32));
        }
        for (; i < k; i++) sum += (float)((Half*)row)[i] * x[i];
        return sum;
    }

    static float DotBF16(byte* row, float* x, int k)
    {
        float sum = 0;
        float* tmp = stackalloc float[32];
        int i = 0;
        for (; i <= k - 32; i += 32)
        {
            for (int j = 0; j < 32; j++)
            {
                uint bits = (uint)((ushort*)row)[i + j] << 16;
                tmp[j] = BitConverter.UInt32BitsToSingle(bits);
            }
            sum += SimdOps.Dot(new ReadOnlySpan<float>(tmp, 32), new ReadOnlySpan<float>(x + i, 32));
        }
        for (; i < k; i++)
        {
            uint bits = (uint)((ushort*)row)[i] << 16;
            sum += BitConverter.UInt32BitsToSingle(bits) * x[i];
        }
        return sum;
    }

    static float DotQ80(byte* row, float* x, int k)
    {
        float sum = 0;
        int blocks = k / GgmlQuant.Qk8;
        float* tmp = stackalloc float[GgmlQuant.Qk8];
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 34;
            float d = Half(block);
            sbyte* qs = (sbyte*)(block + 2);
            if (Avx2.IsSupported)
            {
                StoreQ80(qs, tmp, d);
            }
            else
            {
                for (int i = 0; i < 32; i++) tmp[i] = d * qs[i];
            }
            sum += SimdOps.Dot(new ReadOnlySpan<float>(tmp, 32), new ReadOnlySpan<float>(x + b * 32, 32));
        }
        return sum;
    }

    static float DotQ4K(byte* row, float* x, int k)
    {
        float sum = 0;
        int blocks = k / GgmlQuant.QkK;
        float* tmp = stackalloc float[GgmlQuant.QkK];
        for (int b = 0; b < blocks; b++)
        {
            DequantQ4KBlock(row + b * 144, tmp);
            sum += SimdOps.Dot(new ReadOnlySpan<float>(tmp, GgmlQuant.QkK), new ReadOnlySpan<float>(x + b * GgmlQuant.QkK, GgmlQuant.QkK));
        }
        return sum;
    }

    static float DotQ5K(byte* row, float* x, int k)
    {
        float sum = 0;
        int blocks = k / GgmlQuant.QkK;
        float* tmp = stackalloc float[GgmlQuant.QkK];
        for (int b = 0; b < blocks; b++)
        {
            DequantQ5KBlock(row + b * 176, tmp);
            sum += SimdOps.Dot(new ReadOnlySpan<float>(tmp, GgmlQuant.QkK), new ReadOnlySpan<float>(x + b * GgmlQuant.QkK, GgmlQuant.QkK));
        }
        return sum;
    }

    static float DotQ6K(byte* row, float* x, int k)
    {
        float sum = 0;
        int blocks = k / GgmlQuant.QkK;
        float* tmp = stackalloc float[GgmlQuant.QkK];
        for (int b = 0; b < blocks; b++)
        {
            DequantQ6KBlock(row + b * 210, tmp);
            sum += SimdOps.Dot(new ReadOnlySpan<float>(tmp, GgmlQuant.QkK), new ReadOnlySpan<float>(x + b * GgmlQuant.QkK, GgmlQuant.QkK));
        }
        return sum;
    }

    internal static void DequantQ4KBlock(byte* block, float* dst)
    {
        float d = Half(block);
        float min = Half(block + 2);
        byte* scales = block + 4;
        byte* q = block + 16;
        int y = 0;
        int iscale = 0;
        for (int j = 0; j < GgmlQuant.QkK; j += 64)
        {
            GetScaleMin(iscale, scales, out byte sc, out byte m);
            float d1 = d * sc;
            float m1 = min * m;
            GetScaleMin(iscale + 1, scales, out sc, out m);
            float d2 = d * sc;
            float m2 = min * m;
            StoreNibbles(q, dst + y, d1, m1, d2, m2);
            q += 32;
            y += 64;
            iscale += 2;
        }
    }

    static void StoreNibbles(byte* q, float* dst, float d1, float m1, float d2, float m2)
    {
        if (Avx2.IsSupported)
        {
            Vector256<byte> packed = Avx.LoadVector256(q);
            Vector256<byte> mask = Vector256.Create((byte)0x0F);
            Vector256<byte> lo = Avx2.And(packed, mask);
            Vector256<byte> hi = Avx2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), mask);
            StoreScaledBytes(lo, dst, d1, m1);
            StoreScaledBytes(hi, dst + 32, d2, m2);
            return;
        }
        for (int l = 0; l < 32; l++) dst[l] = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; l++) dst[32 + l] = d2 * (q[l] >> 4) - m2;
    }

    static void StoreQ80(sbyte* qs, float* dst, float d)
    {
        Vector256<float> scale = Vector256.Create(d);
        for (int i = 0; i < 32; i += 8)
        {
            Vector128<sbyte> bytes = Vector128.Load(qs + i);
            Vector256<int> ints = Avx2.ConvertToVector256Int32(bytes);
            Avx.Multiply(Avx.ConvertToVector256Single(ints), scale).Store(dst + i);
        }
    }

    static void StoreScaledBytes(Vector256<byte> q, float* dst, float d, float min)
    {
        StoreScaled8(q.GetLower(), dst, d, min);
        StoreScaled8(Sse2.ShiftRightLogical128BitLane(q.GetLower(), 8), dst + 8, d, min);
        StoreScaled8(q.GetUpper(), dst + 16, d, min);
        StoreScaled8(Sse2.ShiftRightLogical128BitLane(q.GetUpper(), 8), dst + 24, d, min);
    }

    static void StoreScaled8(Vector128<byte> bytes, float* dst, float d, float min)
    {
        Vector256<int> ints = Avx2.ConvertToVector256Int32(bytes);
        Vector256<float> values = Avx.ConvertToVector256Single(ints);
        Vector256<float> scaled = Avx.Subtract(Avx.Multiply(values, Vector256.Create(d)), Vector256.Create(min));
        scaled.Store(dst);
    }

    internal static void DequantQ5KBlock(byte* block, float* dst)
    {
        float d = Half(block);
        float min = Half(block + 2);
        byte* scales = block + 4;
        byte* qh = block + 16;
        byte* ql = block + 48;
        int y = 0;
        int iscale = 0;
        byte u1 = 1, u2 = 2;
        for (int j = 0; j < GgmlQuant.QkK; j += 64)
        {
            GetScaleMin(iscale, scales, out byte sc, out byte m);
            float d1 = d * sc;
            float m1 = min * m;
            GetScaleMin(iscale + 1, scales, out sc, out m);
            float d2 = d * sc;
            float m2 = min * m;
            if (Avx2.IsSupported)
            {
                StoreQ5(ql, qh, dst + y, d1, m1, u1, low: true);
                StoreQ5(ql, qh, dst + y + 32, d2, m2, u2, low: false);
            }
            else
            {
                for (int l = 0; l < 32; l++)
                {
                    int hi = (qh[l] & u1) != 0 ? 16 : 0;
                    dst[y + l] = d1 * ((ql[l] & 0xF) + hi) - m1;
                }
                for (int l = 0; l < 32; l++)
                {
                    int hi = (qh[l] & u2) != 0 ? 16 : 0;
                    dst[y + 32 + l] = d2 * ((ql[l] >> 4) + hi) - m2;
                }
            }
            ql += 32;
            y += 64;
            iscale += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    static void StoreQ5(byte* ql, byte* qh, float* dst, float d, float min, byte bit, bool low)
    {
        Vector256<byte> packed = Avx.LoadVector256(ql);
        Vector256<byte> mask = Vector256.Create((byte)0x0F);
        Vector256<byte> nibbles = low
            ? Avx2.And(packed, mask)
            : Avx2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), mask);
        Vector256<byte> highBits = Avx.LoadVector256(qh);
        Vector256<byte> bitMask = Vector256.Create(bit);
        Vector256<byte> selected = Avx2.And(highBits, bitMask);
        Vector256<byte> add = Avx2.And(Avx2.CompareEqual(selected, bitMask), Vector256.Create((byte)16));
        StoreScaledBytes(Avx2.Add(nibbles, add), dst, d, min);
    }

    internal static void DequantQ6KBlock(byte* block, float* dst)
    {
        byte* ql = block;
        byte* qh = block + 128;
        sbyte* sc = (sbyte*)(block + 192);
        float d = Half(block + 208);
        int y = 0;
        for (int n = 0; n < GgmlQuant.QkK; n += 128)
        {
            if (Avx2.IsSupported)
            {
                StoreQ6Group(ql, qh, dst + y, d, sc);
            }
            else
            {
                for (int l = 0; l < 32; l++)
                {
                    int iscale = l / 16;
                    int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    dst[y + l] = d * sc[iscale] * q1;
                    dst[y + l + 32] = d * sc[iscale + 2] * q2;
                    dst[y + l + 64] = d * sc[iscale + 4] * q3;
                    dst[y + l + 96] = d * sc[iscale + 6] * q4;
                }
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    static void StoreQ6Group(byte* ql, byte* qh, float* dst, float d, sbyte* sc)
    {
        // Two 16-value halves share one scale pair layout: lanes 0..15 and 16..31.
        StoreQ6Half(ql, qh, dst, d, sc, 0);
        StoreQ6Half(ql, qh, dst, d, sc, 16);
    }

    static void StoreQ6Half(byte* ql, byte* qh, float* dst, float d, sbyte* sc, int offset)
    {
        int scale = offset == 0 ? 0 : 1;
        Vector128<byte> ql0 = Vector128.Load(ql + offset);
        Vector128<byte> ql1 = Vector128.Load(ql + 32 + offset);
        Vector128<byte> high = Vector128.Load(qh + offset);
        Vector128<byte> lowMask = Vector128.Create((byte)0x0F);
        Vector128<byte> twoBits = Vector128.Create((byte)3);

        Vector128<byte> q1 = Sse2.Or(Sse2.And(ql0, lowMask), ShiftLeft4(Sse2.And(high, twoBits)));
        Vector128<byte> q2 = Sse2.Or(Sse2.And(ql1, lowMask), ShiftLeft4(Sse2.And(ShiftRight2(high), twoBits)));
        Vector128<byte> q3 = Sse2.Or(ShiftRight4(ql0), ShiftLeft4(Sse2.And(ShiftRight4(high), twoBits)));
        Vector128<byte> q4 = Sse2.Or(ShiftRight4(ql1), ShiftLeft4(Sse2.And(ShiftRight6(high), twoBits)));

        StoreQ6Values(q1, dst + offset, d * sc[scale]);
        StoreQ6Values(q2, dst + 32 + offset, d * sc[scale + 2]);
        StoreQ6Values(q3, dst + 64 + offset, d * sc[scale + 4]);
        StoreQ6Values(q4, dst + 96 + offset, d * sc[scale + 6]);
    }

    static void StoreQ6Values(Vector128<byte> q, float* dst, float scale)
    {
        Vector128<byte> biased = Sse2.Subtract(q, Vector128.Create((byte)32));
        byte* raw = stackalloc byte[16];
        biased.Store(raw);
        StoreSigned8(raw, dst, scale);
        StoreSigned8(raw + 8, dst + 8, scale);
    }

    static void StoreSigned8(byte* bytes, float* dst, float scale)
    {
        Vector256<int> ints = Avx2.ConvertToVector256Int32(Vector128.Load(bytes).AsSByte());
        Avx.Multiply(Avx.ConvertToVector256Single(ints), Vector256.Create(scale)).Store(dst);
    }

    static Vector128<byte> ShiftLeft4(Vector128<byte> value)
        => Sse2.And(Sse2.ShiftLeftLogical(value.AsUInt16(), 4).AsByte(), Vector128.Create((byte)0xF0));

    static Vector128<byte> ShiftRight2(Vector128<byte> value)
        => Sse2.And(Sse2.ShiftRightLogical(value.AsUInt16(), 2).AsByte(), Vector128.Create((byte)0x3F));

    static Vector128<byte> ShiftRight4(Vector128<byte> value)
        => Sse2.And(Sse2.ShiftRightLogical(value.AsUInt16(), 4).AsByte(), Vector128.Create((byte)0x0F));

    static Vector128<byte> ShiftRight6(Vector128<byte> value)
        => Sse2.And(Sse2.ShiftRightLogical(value.AsUInt16(), 6).AsByte(), Vector128.Create((byte)0x03));

    static void GetScaleMin(int j, byte* q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float Half(byte* p) => (float)Unsafe.ReadUnaligned<Half>(p);
}
