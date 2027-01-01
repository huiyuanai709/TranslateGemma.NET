using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels;

/// <summary>
/// Dot product of one packed weight row with a float activation vector.
/// Q4_K decode uses AVX-VNNI when the runtime exposes it. Q4_K and Q6_K otherwise unpack in SIMD registers and multiply with the activation vector.
/// Other quantized rows are expanded one GGML block at a time into a stack buffer, then reduced with SIMD.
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

    public static void QuantizeQ8K(float* x, int k, sbyte* q, float* scales, int* groupSums)
    {
        int blocks = k / GgmlQuant.QkK;
        for (int b = 0; b < blocks; b++)
        {
            float* xb = x + b * GgmlQuant.QkK;
            sbyte* qb = q + b * GgmlQuant.QkK;
            float amax = 0;
            for (int i = 0; i < GgmlQuant.QkK; i++)
            {
                float ax = MathF.Abs(xb[i]);
                if (ax > amax) amax = ax;
            }
            float scale = amax / 127f;
            scales[b] = scale;
            float inv = scale == 0 ? 0 : 1f / scale;
            for (int g = 0; g < 8; g++)
            {
                int sum = 0;
                for (int i = 0; i < 32; i++)
                {
                    int v = (int)MathF.Round(xb[g * 32 + i] * inv);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    qb[g * 32 + i] = (sbyte)v;
                    sum += v;
                }
                groupSums[b * 8 + g] = sum;
            }
        }
    }

    public static float RowQ4KVnni(byte* row, sbyte* q8, float* scales, int* groupSums, int k)
    {
        float sum = 0;
        int blocks = k / GgmlQuant.QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 144;
            float d = Half(block);
            float min = Half(block + 2);
            byte* packedScales = block + 4;
            byte* q = block + 16;
            sbyte* qb = q8 + b * GgmlQuant.QkK;
            float dx = scales[b];
            int iscale = 0;
            for (int j = 0; j < GgmlQuant.QkK; j += 64)
            {
                GetScaleMin(iscale, packedScales, out byte sc, out byte m);
                GetScaleMin(iscale + 1, packedScales, out byte sc2, out byte m2);
                Vector256<byte> packed = Avx.LoadVector256(q);
                Vector256<byte> mask = Vector256.Create((byte)0x0F);
                Vector256<byte> lo = Avx2.And(packed, mask);
                Vector256<byte> hi = Avx2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), mask);
                int dot0 = VnniDot32(lo, qb + j);
                int dot1 = VnniDot32(hi, qb + j + 32);
                sum += dx * d * sc * dot0;
                sum -= dx * min * m * groupSums[b * 8 + iscale];
                sum += dx * d * sc2 * dot1;
                sum -= dx * min * m2 * groupSums[b * 8 + iscale + 1];
                q += 32;
                iscale += 2;
            }
        }
        return sum;
    }

    static int VnniDot32(Vector256<byte> codes, sbyte* q8)
    {
        Vector256<int> acc = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, codes, Vector256.Load(q8).AsSByte());
        return Vector256.Sum(acc);
    }

    static float DotQ4K(byte* row, float* x, int k)
    {
        if (Avx2.IsSupported && Fma.IsSupported) return DotQ4KFused(row, x, k);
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

    static float DotQ4KFused(byte* row, float* x, int k)
    {
        return Avx512F.IsSupported ? DotQ4KAvx512(row, x, k) : DotQ4KAvx2(row, x, k);
    }

    static float DotQ4KAvx512(byte* row, float* x, int k)
    {
        Vector512<float> acc = Vector512<float>.Zero;
        int blocks = k / GgmlQuant.QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 144;
            float d = Half(block);
            float min = Half(block + 2);
            byte* scales = block + 4;
            byte* q = block + 16;
            float* xb = x + b * GgmlQuant.QkK;
            int iscale = 0;
            for (int j = 0; j < GgmlQuant.QkK; j += 64)
            {
                GetScaleMin(iscale, scales, out byte sc, out byte m);
                GetScaleMin(iscale + 1, scales, out byte sc2, out byte m2);
                Vector256<byte> packed = Avx.LoadVector256(q);
                Vector256<byte> mask = Vector256.Create((byte)0x0F);
                Vector256<byte> lo = Avx2.And(packed, mask);
                Vector256<byte> hi = Avx2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), mask);
                acc = FmaNibbles512(acc, lo, xb + j, d * sc, min * m);
                acc = FmaNibbles512(acc, hi, xb + j + 32, d * sc2, min * m2);
                q += 32;
                iscale += 2;
            }
        }
        return Vector512.Sum(acc);
    }

    static float DotQ4KAvx2(byte* row, float* x, int k)
    {
        Vector256<float> acc = Vector256<float>.Zero;
        int blocks = k / GgmlQuant.QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 144;
            float d = Half(block);
            float min = Half(block + 2);
            byte* scales = block + 4;
            byte* q = block + 16;
            float* xb = x + b * GgmlQuant.QkK;
            int iscale = 0;
            for (int j = 0; j < GgmlQuant.QkK; j += 64)
            {
                GetScaleMin(iscale, scales, out byte sc, out byte m);
                GetScaleMin(iscale + 1, scales, out byte sc2, out byte m2);
                Vector256<byte> packed = Avx.LoadVector256(q);
                Vector256<byte> mask = Vector256.Create((byte)0x0F);
                Vector256<byte> lo = Avx2.And(packed, mask);
                Vector256<byte> hi = Avx2.And(Avx2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), mask);
                acc = FmaNibbles256(acc, lo, xb + j, d * sc, min * m);
                acc = FmaNibbles256(acc, hi, xb + j + 32, d * sc2, min * m2);
                q += 32;
                iscale += 2;
            }
        }
        return Vector256.Sum(acc);
    }

    static Vector512<float> FmaNibbles512(Vector512<float> acc, Vector256<byte> codes, float* x, float scale, float min)
    {
        Vector512<float> scaleV = Vector512.Create(scale);
        Vector512<float> minV = Vector512.Create(min);
        Vector512<float> q0 = Avx512F.ConvertToVector512Single(Avx512BW.ConvertToVector512Int32(codes.GetLower()));
        Vector512<float> q1 = Avx512F.ConvertToVector512Single(Avx512BW.ConvertToVector512Int32(codes.GetUpper()));
        Vector512<float> w0 = Avx512F.Subtract(Avx512F.Multiply(q0, scaleV), minV);
        Vector512<float> w1 = Avx512F.Subtract(Avx512F.Multiply(q1, scaleV), minV);
        acc = Avx512F.FusedMultiplyAdd(w0, Vector512.Load(x), acc);
        return Avx512F.FusedMultiplyAdd(w1, Vector512.Load(x + 16), acc);
    }

    static Vector256<float> FmaNibbles256(Vector256<float> acc, Vector256<byte> codes, float* x, float scale, float min)
    {
        acc = FmaBytes256(acc, codes.GetLower(), x, scale, min);
        acc = FmaBytes256(acc, Sse2.ShiftRightLogical128BitLane(codes.GetLower(), 8), x + 8, scale, min);
        acc = FmaBytes256(acc, codes.GetUpper(), x + 16, scale, min);
        return FmaBytes256(acc, Sse2.ShiftRightLogical128BitLane(codes.GetUpper(), 8), x + 24, scale, min);
    }

    static Vector256<float> FmaBytes256(Vector256<float> acc, Vector128<byte> codes, float* x, float scale, float min)
    {
        Vector256<float> q = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(codes));
        Vector256<float> w = Avx.Subtract(Avx.Multiply(q, Vector256.Create(scale)), Vector256.Create(min));
        return Fma.MultiplyAdd(w, Vector256.Load(x), acc);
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
        if (Avx2.IsSupported && Fma.IsSupported) return DotQ6KFused(row, x, k);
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

    static float DotQ6KFused(byte* row, float* x, int k)
    {
        return Avx512F.IsSupported ? DotQ6KAvx512(row, x, k) : DotQ6KAvx2(row, x, k);
    }

    static float DotQ6KAvx2(byte* row, float* x, int k)
    {
        Vector256<float> acc = Vector256<float>.Zero;
        int blocks = k / GgmlQuant.QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 210;
            byte* ql = block;
            byte* qh = block + 128;
            sbyte* sc = (sbyte*)(block + 192);
            float d = Half(block + 208);
            float* xb = x + b * GgmlQuant.QkK;
            for (int n = 0; n < GgmlQuant.QkK; n += 128)
            {
                acc = FmaQ6Half256(acc, ql, qh, xb + n, d, sc, 0);
                acc = FmaQ6Half256(acc, ql, qh, xb + n, d, sc, 16);
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return Vector256.Sum(acc);
    }

    static Vector256<float> FmaQ6Half256(Vector256<float> acc, byte* ql, byte* qh, float* x, float d, sbyte* sc, int offset)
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
        acc = FmaQ6Values256(acc, q1, x + offset, d * sc[scale]);
        acc = FmaQ6Values256(acc, q2, x + 32 + offset, d * sc[scale + 2]);
        acc = FmaQ6Values256(acc, q3, x + 64 + offset, d * sc[scale + 4]);
        return FmaQ6Values256(acc, q4, x + 96 + offset, d * sc[scale + 6]);
    }

    static Vector256<float> FmaQ6Values256(Vector256<float> acc, Vector128<byte> q, float* x, float scale)
    {
        Vector128<sbyte> signed = Sse2.Subtract(q, Vector128.Create((byte)32)).AsSByte();
        acc = FmaSigned8(acc, signed, x, scale);
        return FmaSigned8(acc, Sse2.ShiftRightLogical128BitLane(signed.AsByte(), 8).AsSByte(), x + 8, scale);
    }

    static Vector256<float> FmaSigned8(Vector256<float> acc, Vector128<sbyte> codes, float* x, float scale)
    {
        Vector256<float> values = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(codes));
        return Fma.MultiplyAdd(Avx.Multiply(values, Vector256.Create(scale)), Vector256.Load(x), acc);
    }

    static float DotQ6KAvx512(byte* row, float* x, int k)
    {
        Vector512<float> acc = Vector512<float>.Zero;
        int blocks = k / GgmlQuant.QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 210;
            byte* ql = block;
            byte* qh = block + 128;
            sbyte* sc = (sbyte*)(block + 192);
            float d = Half(block + 208);
            float* xb = x + b * GgmlQuant.QkK;
            for (int n = 0; n < GgmlQuant.QkK; n += 128)
            {
                acc = FmaQ6Half(acc, ql, qh, xb + n, d, sc, 0);
                acc = FmaQ6Half(acc, ql, qh, xb + n, d, sc, 16);
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return Vector512.Sum(acc);
    }

    static Vector512<float> FmaQ6Half(Vector512<float> acc, byte* ql, byte* qh, float* x, float d, sbyte* sc, int offset)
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
        acc = FmaQ6Values(acc, q1, x + offset, d * sc[scale]);
        acc = FmaQ6Values(acc, q2, x + 32 + offset, d * sc[scale + 2]);
        acc = FmaQ6Values(acc, q3, x + 64 + offset, d * sc[scale + 4]);
        return FmaQ6Values(acc, q4, x + 96 + offset, d * sc[scale + 6]);
    }

    static Vector512<float> FmaQ6Values(Vector512<float> acc, Vector128<byte> q, float* x, float scale)
    {
        Vector128<sbyte> signed = Sse2.Subtract(q, Vector128.Create((byte)32)).AsSByte();
        Vector512<float> values = Avx512F.ConvertToVector512Single(Avx512BW.ConvertToVector512Int32(signed));
        Vector512<float> weights = Avx512F.Multiply(values, Vector512.Create(scale));
        return Avx512F.FusedMultiplyAdd(weights, Vector512.Load(x), acc);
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
