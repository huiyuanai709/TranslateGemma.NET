using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// AVX-512 VNNI kernels on eight-column panels, for 8, 4 or 1 activation rows.
/// A sub-block dot stays inside int16 (Q4_K: 16·15·127; Q6_K: 8·32·127 once the −32 offset is
/// seeded into the accumulator), so <c>vpdpwssd</c> applies the scale to the low half of each
/// dword and adds it in one instruction. Each row runs the same float operations in every kernel,
/// so a row's result does not depend on how many rows share the call.
/// </summary>
internal static unsafe class GemmVnni
{
    public static bool IsSupported => Simd.UseAvx512 && AvxVnni.V512.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<int> Dp(Vector512<int> acc, Vector512<byte> w, sbyte* a) =>
        AvxVnni.V512.MultiplyWideningAndAdd(acc, w, Vector512.Create(*(long*)a).AsSByte());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<int> Scale(Vector512<int> acc, Vector512<int> dot, Vector512<short> scale) =>
        AvxVnni.V512.MultiplyWideningAndAdd(acc, dot.AsInt16(), scale);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<int> Lanes(int* p) => Vector512.Create(*(long*)p).AsInt32();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Quad(float* p) => Avx512F.BroadcastVector128ToVector512(p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<short> Quad(int* p) => Avx512F.BroadcastVector128ToVector512(p).AsInt16();

    /// <summary>Eight columns to [c0 c1 c0 c1 | c2 c3 c2 c3 | …], the order <see cref="Fold"/> produces.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Columns(float* p, Vector512<long> dup) =>
        Avx512F.PermuteVar8x64(Vector256.Load(p).ToVector512Unsafe().AsDouble(), dup).AsSingle();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<short> Mins(byte* p, Vector512<long> dup) =>
        Avx512F.PermuteVar8x64(Avx2.ConvertToVector256Int16(p).ToVector512Unsafe().AsInt64(), dup).AsInt16();

    /// <summary>Two rows of [c0 c0' c1 c1' …] to [r0c0 r0c1 r1c0 r1c1 | r0c2 …].</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Fold(Vector512<int> a, Vector512<int> b) =>
        Avx512F.ConvertToVector512Single(Avx512F.Add(
            Avx512F.Shuffle(a.AsSingle(), b.AsSingle(), 0x88).AsInt32(),
            Avx512F.Shuffle(a.AsSingle(), b.AsSingle(), 0xDD).AsInt32()));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store2(Vector512<float> acc, float* r0, float* r1)
    {
        Vector512<double> v = Avx512F.PermuteVar8x64(acc.AsDouble(), Vector512.Create(0L, 2, 4, 6, 1, 3, 5, 7));
        v.GetLower().AsSingle().Store(r0);
        v.GetUpper().AsSingle().Store(r1);
    }

    /// <summary>Unsigned byte scales to [s, 0, s, 0] words per column.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<short> ScaleU8(byte* p) =>
        Avx512F.Shuffle(Avx512F.ConvertToVector512Int64(Vector128.CreateScalarUnsafe(*(long*)p).AsByte()).AsInt32(), 0xA0).AsInt16();

    /// <summary>Signed byte scales to [s, 0, s, 0] words per column. The upper word must be zero, not a sign copy.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<short> ScaleS8(sbyte* p) =>
        Avx512F.Shuffle(Avx512F.ConvertToVector512Int64(Sse41.ConvertToVector128Int16(p).AsUInt16()).AsInt32(), 0xA0).AsInt16();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<byte> LowNibbles(byte* q, Vector512<byte> m4) => Avx512F.And(Vector512.LoadAligned(q), m4);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<byte> HighNibbles(byte* q, Vector512<byte> m4) =>
        Avx512F.And(Avx512BW.ShiftRightLogical(Vector512.LoadAligned(q).AsUInt16(), 4).AsByte(), m4);

    /// <summary>−Dmin · Σ bsum·min for a row pair, folded into the accumulator.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Finish(Vector512<float> acc, Vector512<int> a, Vector512<int> b, Vector512<float> d, Vector512<float> dmin,
        float* rows, int* pairs, Vector512<short> n0, Vector512<short> n1, Vector512<short> n2, Vector512<short> n3)
    {
        Vector512<float> r = Quad(rows);
        acc = Avx512F.FusedMultiplyAdd(Fold(a, b), Avx512F.Multiply(d, r), acc);
        Vector512<int> m = AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, n0, Quad(pairs));
        m = AvxVnni.V512.MultiplyWideningAndAdd(m, n1, Quad(pairs + 8));
        m = AvxVnni.V512.MultiplyWideningAndAdd(m, n2, Quad(pairs + 16));
        m = AvxVnni.V512.MultiplyWideningAndAdd(m, n3, Quad(pairs + 24));
        return Avx512F.FusedMultiplyAddNegated(Avx512F.ConvertToVector512Single(m), Avx512F.Multiply(dmin, r), acc);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4Rows8(int nb, BlockQ4Kx8Vnni* w, BlockQ8Kx4Vnni* a, BlockQ8Kx4Vnni* b, float* dst, long ldc)
    {
        Vector512<byte> m4 = Vector512.Create((byte)0x0F);
        Vector512<long> dup = Vector512.Create(0L, 0, 1, 1, 2, 2, 3, 3);
        Vector512<float> f01 = Vector512<float>.Zero, f23 = f01, f45 = f01, f67 = f01;
        for (int i = 0; i < nb; i++, w++, a++, b++)
        {
            Vector512<int> j0 = Vector512<int>.Zero, j1 = j0, j2 = j0, j3 = j0, j4 = j0, j5 = j0, j6 = j0, j7 = j0;
            for (int s = 0; s < 8; s++)
            {
                // Sub-blocks 2n and 2n+1 share bytes: low nibbles first, then high.
                byte* q = w->Qs + (s >> 1) * 256;
                sbyte* p = a->Qs + s * 128;
                sbyte* o = b->Qs + s * 128;
                bool high = (s & 1) != 0;
                Vector512<int> i0 = Vector512<int>.Zero, i1 = i0, i2 = i0, i3 = i0, i4 = i0, i5 = i0, i6 = i0, i7 = i0;
                for (int t = 0; t < 4; t++, q += 64, p += 32, o += 32)
                {
                    Vector512<byte> v = high ? HighNibbles(q, m4) : LowNibbles(q, m4);
                    i0 = Dp(i0, v, p); i1 = Dp(i1, v, p + 8); i2 = Dp(i2, v, p + 16); i3 = Dp(i3, v, p + 24);
                    i4 = Dp(i4, v, o); i5 = Dp(i5, v, o + 8); i6 = Dp(i6, v, o + 16); i7 = Dp(i7, v, o + 24);
                }
                Vector512<short> sc = ScaleU8(w->Scales + s * 8);
                j0 = Scale(j0, i0, sc); j1 = Scale(j1, i1, sc); j2 = Scale(j2, i2, sc); j3 = Scale(j3, i3, sc);
                j4 = Scale(j4, i4, sc); j5 = Scale(j5, i5, sc); j6 = Scale(j6, i6, sc); j7 = Scale(j7, i7, sc);
            }

            Vector512<float> d = Columns(w->D, dup), dmin = Columns(w->Dmin, dup);
            Vector512<short> n0 = Mins(w->Mins, dup), n1 = Mins(w->Mins + 16, dup), n2 = Mins(w->Mins + 32, dup), n3 = Mins(w->Mins + 48, dup);
            f01 = Finish(f01, j0, j1, d, dmin, a->D, a->Pairs, n0, n1, n2, n3);
            f23 = Finish(f23, j2, j3, d, dmin, a->D + 4, a->Pairs + 4, n0, n1, n2, n3);
            f45 = Finish(f45, j4, j5, d, dmin, b->D, b->Pairs, n0, n1, n2, n3);
            f67 = Finish(f67, j6, j7, d, dmin, b->D + 4, b->Pairs + 4, n0, n1, n2, n3);
        }
        Store2(f01, dst, dst + ldc);
        Store2(f23, dst + 2 * ldc, dst + 3 * ldc);
        Store2(f45, dst + 4 * ldc, dst + 5 * ldc);
        Store2(f67, dst + 6 * ldc, dst + 7 * ldc);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4Rows4(int nb, BlockQ4Kx8Vnni* w, BlockQ8Kx4Vnni* a, float* dst, long ldc)
    {
        Vector512<byte> m4 = Vector512.Create((byte)0x0F);
        Vector512<long> dup = Vector512.Create(0L, 0, 1, 1, 2, 2, 3, 3);
        Vector512<float> f01 = Vector512<float>.Zero, f23 = f01;
        for (int i = 0; i < nb; i++, w++, a++)
        {
            Vector512<int> j0 = Vector512<int>.Zero, j1 = j0, j2 = j0, j3 = j0;
            for (int s = 0; s < 8; s++)
            {
                byte* q = w->Qs + (s >> 1) * 256;
                sbyte* p = a->Qs + s * 128;
                bool high = (s & 1) != 0;
                Vector512<int> i0 = Vector512<int>.Zero, i1 = i0, i2 = i0, i3 = i0;
                for (int t = 0; t < 4; t++, q += 64, p += 32)
                {
                    Vector512<byte> v = high ? HighNibbles(q, m4) : LowNibbles(q, m4);
                    i0 = Dp(i0, v, p); i1 = Dp(i1, v, p + 8); i2 = Dp(i2, v, p + 16); i3 = Dp(i3, v, p + 24);
                }
                Vector512<short> sc = ScaleU8(w->Scales + s * 8);
                j0 = Scale(j0, i0, sc); j1 = Scale(j1, i1, sc); j2 = Scale(j2, i2, sc); j3 = Scale(j3, i3, sc);
            }

            Vector512<float> d = Columns(w->D, dup), dmin = Columns(w->Dmin, dup);
            Vector512<short> n0 = Mins(w->Mins, dup), n1 = Mins(w->Mins + 16, dup), n2 = Mins(w->Mins + 32, dup), n3 = Mins(w->Mins + 48, dup);
            f01 = Finish(f01, j0, j1, d, dmin, a->D, a->Pairs, n0, n1, n2, n3);
            f23 = Finish(f23, j2, j3, d, dmin, a->D + 4, a->Pairs + 4, n0, n1, n2, n3);
        }
        Store2(f01, dst, dst + ldc);
        Store2(f23, dst + 2 * ldc, dst + 3 * ldc);
    }

    /// <summary>One activation row against eight columns. Also the decode kernel, so it prefetches the panel.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4Row1(int nb, BlockQ4Kx8Vnni* w, BlockQ8KVnni* a, float* dst)
    {
        Vector512<byte> m4 = Vector512.Create((byte)0x0F);
        Vector256<float> f = Vector256<float>.Zero;
        for (int i = 0; i < nb; i++, w++, a++)
        {
            Simd.PrefetchAhead((byte*)w, 3);
            Vector512<int> j = Vector512<int>.Zero;
            byte* q = w->Qs;
            sbyte* p = a->Qs;
            byte* sc = w->Scales;
            for (int s = 0; s < 4; s++, q += 256, p += 64, sc += 16)
            {
                Vector512<int> lo = Vector512<int>.Zero, hi = lo;
                for (int t = 0; t < 4; t++)
                {
                    Simd.PrefetchAhead(q + t * 64, 1);
                    Vector512<byte> v = Vector512.LoadAligned(q + t * 64);
                    lo = Dp(lo, Avx512F.And(v, m4), p + t * 8);
                    hi = Dp(hi, Avx512F.And(Avx512BW.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), m4), p + 32 + t * 8);
                }
                j = Scale(Scale(j, lo, ScaleU8(sc)), hi, ScaleU8(sc + 8));
            }

            Vector256<float> r = Vector256.Create(a->D);
            f = Fma.MultiplyAdd(Fold1(j), Avx.Multiply(Vector256.Load(w->D), r), f);
            Vector256<int> m = Vector256<int>.Zero;
            for (int t = 0; t < 4; t++)
                m = AvxVnni.MultiplyWideningAndAdd(m, Avx2.ConvertToVector256Int16(w->Mins + t * 16), Vector256.Create(a->Pairs[t]).AsInt16());
            f = Fma.MultiplyAddNegated(Avx.ConvertToVector256Single(m), Avx.Multiply(Vector256.Load(w->Dmin), r), f);
        }
        f.Store(dst);
    }

    /// <summary>[c0 c0' c1 c1' …] to eight column sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> Fold1(Vector512<int> j) =>
        Avx.ConvertToVector256Single(Avx512F.ConvertToVector256Int32(
            Avx512F.Add(j, Avx512F.ShiftRightLogical(j.AsInt64(), 32).AsInt32()).AsInt64()));

    /// <summary>
    /// Rebuilds four weight vectors (values 0-7, 8-15, 16-23 and 24-31 of a 32-value group) from packed bits.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Unpack6(byte* ql, byte* qh, Vector512<byte> m4, Vector512<byte> m48,
        out Vector512<byte> w0, out Vector512<byte> w1, out Vector512<byte> w2, out Vector512<byte> w3)
    {
        Vector512<byte> l0 = Vector512.LoadAligned(ql), l1 = Vector512.LoadAligned(ql + 64), h = Vector512.LoadAligned(qh);
        // 0xEA: (a & b) | c.
        w0 = Avx512F.TernaryLogic(l0, m4, Avx512F.And(Avx512BW.ShiftLeftLogical(h.AsUInt16(), 4).AsByte(), m48), 0xEA);
        w1 = Avx512F.TernaryLogic(l1, m4, Avx512F.And(Avx512BW.ShiftLeftLogical(h.AsUInt16(), 2).AsByte(), m48), 0xEA);
        w2 = Avx512F.TernaryLogic(Avx512BW.ShiftRightLogical(l0.AsUInt16(), 4).AsByte(), m4, Avx512F.And(h, m48), 0xEA);
        w3 = Avx512F.TernaryLogic(Avx512BW.ShiftRightLogical(l1.AsUInt16(), 4).AsByte(), m4,
            Avx512F.And(Avx512BW.ShiftRightLogical(h.AsUInt16(), 2).AsByte(), m48), 0xEA);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q6Rows8(int nb, BlockQ6Kx8Vnni* w, BlockQ8Kx4Vnni* a, BlockQ8Kx4Vnni* b, float* dst, long ldc)
    {
        Vector512<byte> m4 = Vector512.Create((byte)0x0F), m48 = Vector512.Create((byte)0x30);
        Vector512<long> dup = Vector512.Create(0L, 0, 1, 1, 2, 2, 3, 3);
        Vector512<float> f01 = Vector512<float>.Zero, f23 = f01, f45 = f01, f67 = f01;
        for (int i = 0; i < nb; i++, w++, a++, b++)
        {
            Vector512<int> j0 = Vector512<int>.Zero, j1 = j0, j2 = j0, j3 = j0, j4 = j0, j5 = j0, j6 = j0, j7 = j0;
            for (int g = 0; g < 8; g++)
            {
                Unpack6(w->Ql + g * 128, w->Qh + g * 64, m4, m48, out Vector512<byte> w0, out Vector512<byte> w1, out Vector512<byte> w2, out Vector512<byte> w3);
                for (int half = 0; half < 2; half++)
                {
                    int s = g * 2 + half;
                    Vector512<byte> u = half == 0 ? w0 : w2, v = half == 0 ? w1 : w3;
                    Vector512<short> sc = ScaleS8(w->Scales + s * 8);
                    sbyte* p = a->Qs + s * 64;
                    sbyte* o = b->Qs + s * 64;
                    int* c = a->Bias + s * 8;
                    int* e = b->Bias + s * 8;
                    j0 = Scale(j0, Dp(Dp(Lanes(c), u, p), v, p + 32), sc);
                    j1 = Scale(j1, Dp(Dp(Lanes(c + 2), u, p + 8), v, p + 40), sc);
                    j2 = Scale(j2, Dp(Dp(Lanes(c + 4), u, p + 16), v, p + 48), sc);
                    j3 = Scale(j3, Dp(Dp(Lanes(c + 6), u, p + 24), v, p + 56), sc);
                    j4 = Scale(j4, Dp(Dp(Lanes(e), u, o), v, o + 32), sc);
                    j5 = Scale(j5, Dp(Dp(Lanes(e + 2), u, o + 8), v, o + 40), sc);
                    j6 = Scale(j6, Dp(Dp(Lanes(e + 4), u, o + 16), v, o + 48), sc);
                    j7 = Scale(j7, Dp(Dp(Lanes(e + 6), u, o + 24), v, o + 56), sc);
                }
            }

            Vector512<float> d = Columns(w->D, dup);
            f01 = Avx512F.FusedMultiplyAdd(Fold(j0, j1), Avx512F.Multiply(d, Quad(a->D)), f01);
            f23 = Avx512F.FusedMultiplyAdd(Fold(j2, j3), Avx512F.Multiply(d, Quad(a->D + 4)), f23);
            f45 = Avx512F.FusedMultiplyAdd(Fold(j4, j5), Avx512F.Multiply(d, Quad(b->D)), f45);
            f67 = Avx512F.FusedMultiplyAdd(Fold(j6, j7), Avx512F.Multiply(d, Quad(b->D + 4)), f67);
        }
        Store2(f01, dst, dst + ldc);
        Store2(f23, dst + 2 * ldc, dst + 3 * ldc);
        Store2(f45, dst + 4 * ldc, dst + 5 * ldc);
        Store2(f67, dst + 6 * ldc, dst + 7 * ldc);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q6Rows4(int nb, BlockQ6Kx8Vnni* w, BlockQ8Kx4Vnni* a, float* dst, long ldc)
    {
        Vector512<byte> m4 = Vector512.Create((byte)0x0F), m48 = Vector512.Create((byte)0x30);
        Vector512<long> dup = Vector512.Create(0L, 0, 1, 1, 2, 2, 3, 3);
        Vector512<float> f01 = Vector512<float>.Zero, f23 = f01;
        for (int i = 0; i < nb; i++, w++, a++)
        {
            Vector512<int> j0 = Vector512<int>.Zero, j1 = j0, j2 = j0, j3 = j0;
            for (int g = 0; g < 8; g++)
            {
                Unpack6(w->Ql + g * 128, w->Qh + g * 64, m4, m48, out Vector512<byte> w0, out Vector512<byte> w1, out Vector512<byte> w2, out Vector512<byte> w3);
                for (int half = 0; half < 2; half++)
                {
                    int s = g * 2 + half;
                    Vector512<byte> u = half == 0 ? w0 : w2, v = half == 0 ? w1 : w3;
                    Vector512<short> sc = ScaleS8(w->Scales + s * 8);
                    sbyte* p = a->Qs + s * 64;
                    int* c = a->Bias + s * 8;
                    j0 = Scale(j0, Dp(Dp(Lanes(c), u, p), v, p + 32), sc);
                    j1 = Scale(j1, Dp(Dp(Lanes(c + 2), u, p + 8), v, p + 40), sc);
                    j2 = Scale(j2, Dp(Dp(Lanes(c + 4), u, p + 16), v, p + 48), sc);
                    j3 = Scale(j3, Dp(Dp(Lanes(c + 6), u, p + 24), v, p + 56), sc);
                }
            }

            Vector512<float> d = Columns(w->D, dup);
            f01 = Avx512F.FusedMultiplyAdd(Fold(j0, j1), Avx512F.Multiply(d, Quad(a->D)), f01);
            f23 = Avx512F.FusedMultiplyAdd(Fold(j2, j3), Avx512F.Multiply(d, Quad(a->D + 4)), f23);
        }
        Store2(f01, dst, dst + ldc);
        Store2(f23, dst + 2 * ldc, dst + 3 * ldc);
    }

    /// <summary>One activation row against eight columns. Also the decode kernel, so it prefetches the panel.</summary>
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q6Row1(int nb, BlockQ6Kx8Vnni* w, BlockQ8KVnni* a, float* dst)
    {
        Vector512<byte> m4 = Vector512.Create((byte)0x0F), m48 = Vector512.Create((byte)0x30);
        Vector256<float> f = Vector256<float>.Zero;
        for (int i = 0; i < nb; i++, w++, a++)
        {
            Simd.PrefetchAhead((byte*)w, 3);
            Vector512<int> j = Vector512<int>.Zero;
            for (int g = 0; g < 8; g++)
            {
                byte* ql = w->Ql + g * 128;
                byte* qh = w->Qh + g * 64;
                Simd.PrefetchAhead(ql, 2);
                Simd.PrefetchAhead(qh, 1);
                Unpack6(ql, qh, m4, m48, out Vector512<byte> w0, out Vector512<byte> w1, out Vector512<byte> w2, out Vector512<byte> w3);
                sbyte* p = a->Qs + g * 32;
                int* c = a->Bias + g * 4;
                sbyte* sc = w->Scales + g * 16;
                j = Scale(j, Dp(Dp(Lanes(c), w0, p), w1, p + 8), ScaleS8(sc));
                j = Scale(j, Dp(Dp(Lanes(c + 2), w2, p + 16), w3, p + 24), ScaleS8(sc + 8));
            }
            f = Fma.MultiplyAdd(Fold1(j), Avx.Multiply(Vector256.Load(w->D), Vector256.Create(a->D)), f);
        }
        f.Store(dst);
    }
}
