using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TranslateGemma.Kernels;

/// <summary>
/// Small GEMM and GEMV microkernels over already-dequantized float rows.
/// Eight weight rows share each activation load. AVX-512 reuses each weight across four tokens and unrolls two K steps.
/// </summary>
internal static unsafe class Gemm
{
    public const int Panel = 8;

    /// <summary>
    /// y[m, row0 + r] = dot(weights[r], x[m]) for r in 0..rows.
    /// weights is row-major with leading dimension k. y is row-major with leading dimension n.
    /// </summary>
    public static void PanelMul(float* weights, int rows, int k, float* x, int m, float* y, int n, int row0)
    {
        int r = 0;
        if (Avx512F.IsSupported && k >= 16)
        {
            for (; r <= rows - Panel; r += Panel)
                Panel8Avx512(weights + r * k, k, x, m, y, n, row0 + r);
        }
        else if (Avx2.IsSupported && Fma.IsSupported && k >= 8)
        {
            for (; r <= rows - Panel; r += Panel)
                Panel8Avx2(weights + r * k, k, x, m, y, n, row0 + r);
        }

        for (; r < rows; r++)
        {
            float* w = weights + r * k;
            for (int i = 0; i < m; i++)
                y[i * n + row0 + r] = SimdOps.Dot(new ReadOnlySpan<float>(w, k), new ReadOnlySpan<float>(x + i * k, k));
        }
    }

    static void Panel8Avx512(float* w, int k, float* x, int m, float* y, int n, int row0)
    {
        float* w0 = w;
        float* w1 = w + k;
        float* w2 = w + 2 * k;
        float* w3 = w + 3 * k;
        float* w4 = w + 4 * k;
        float* w5 = w + 5 * k;
        float* w6 = w + 6 * k;
        float* w7 = w + 7 * k;
        int limit = k & ~15;
        int i = 0;
        // Four tokens share each weight load. Four rows times four tokens fits in the AVX-512 register file.
        for (; i <= m - 4; i += 4)
        {
            Tile4Avx512(w0, w1, w2, w3, k, limit, x + i * k, y + i * n + row0, n);
            Tile4Avx512(w4, w5, w6, w7, k, limit, x + i * k, y + i * n + row0 + 4, n);
        }
        for (; i <= m - 2; i += 2)
            Tile2Avx512(w0, w1, w2, w3, w4, w5, w6, w7, k, limit, x + i * k, x + (i + 1) * k, y + i * n + row0, y + (i + 1) * n + row0);
        for (; i < m; i++)
            Tile1Avx512(w0, w1, w2, w3, w4, w5, w6, w7, k, limit, x + i * k, y + i * n + row0);
    }

    static void Tile4Avx512(float* w0, float* w1, float* w2, float* w3, int k, int limit, float* x, float* y, int n)
    {
        float* x0 = x;
        float* x1 = x + k;
        float* x2 = x + 2 * k;
        float* x3 = x + 3 * k;
        Vector512<float> a00 = Vector512<float>.Zero, a01 = Vector512<float>.Zero, a02 = Vector512<float>.Zero, a03 = Vector512<float>.Zero;
        Vector512<float> a10 = Vector512<float>.Zero, a11 = Vector512<float>.Zero, a12 = Vector512<float>.Zero, a13 = Vector512<float>.Zero;
        Vector512<float> a20 = Vector512<float>.Zero, a21 = Vector512<float>.Zero, a22 = Vector512<float>.Zero, a23 = Vector512<float>.Zero;
        Vector512<float> a30 = Vector512<float>.Zero, a31 = Vector512<float>.Zero, a32 = Vector512<float>.Zero, a33 = Vector512<float>.Zero;
        int p = 0;
        int unroll = k & ~31;
        for (; p < unroll; p += 32)
        {
            Accumulate4(w0, w1, w2, w3, x0, x1, x2, x3, p,
                ref a00, ref a01, ref a02, ref a03, ref a10, ref a11, ref a12, ref a13,
                ref a20, ref a21, ref a22, ref a23, ref a30, ref a31, ref a32, ref a33);
            Accumulate4(w0, w1, w2, w3, x0, x1, x2, x3, p + 16,
                ref a00, ref a01, ref a02, ref a03, ref a10, ref a11, ref a12, ref a13,
                ref a20, ref a21, ref a22, ref a23, ref a30, ref a31, ref a32, ref a33);
        }
        for (; p < limit; p += 16)
        {
            Accumulate4(w0, w1, w2, w3, x0, x1, x2, x3, p,
                ref a00, ref a01, ref a02, ref a03, ref a10, ref a11, ref a12, ref a13,
                ref a20, ref a21, ref a22, ref a23, ref a30, ref a31, ref a32, ref a33);
        }

        y[0] = Vector512.Sum(a00); y[n] = Vector512.Sum(a01); y[2 * n] = Vector512.Sum(a02); y[3 * n] = Vector512.Sum(a03);
        y[1] = Vector512.Sum(a10); y[n + 1] = Vector512.Sum(a11); y[2 * n + 1] = Vector512.Sum(a12); y[3 * n + 1] = Vector512.Sum(a13);
        y[2] = Vector512.Sum(a20); y[n + 2] = Vector512.Sum(a21); y[2 * n + 2] = Vector512.Sum(a22); y[3 * n + 2] = Vector512.Sum(a23);
        y[3] = Vector512.Sum(a30); y[n + 3] = Vector512.Sum(a31); y[2 * n + 3] = Vector512.Sum(a32); y[3 * n + 3] = Vector512.Sum(a33);
        for (; p < k; p++)
        {
            float xa = x0[p], xb = x1[p], xc = x2[p], xd = x3[p];
            y[0] += w0[p] * xa; y[n] += w0[p] * xb; y[2 * n] += w0[p] * xc; y[3 * n] += w0[p] * xd;
            y[1] += w1[p] * xa; y[n + 1] += w1[p] * xb; y[2 * n + 1] += w1[p] * xc; y[3 * n + 1] += w1[p] * xd;
            y[2] += w2[p] * xa; y[n + 2] += w2[p] * xb; y[2 * n + 2] += w2[p] * xc; y[3 * n + 2] += w2[p] * xd;
            y[3] += w3[p] * xa; y[n + 3] += w3[p] * xb; y[2 * n + 3] += w3[p] * xc; y[3 * n + 3] += w3[p] * xd;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Accumulate4(
        float* w0, float* w1, float* w2, float* w3, float* x0, float* x1, float* x2, float* x3, int p,
        ref Vector512<float> a00, ref Vector512<float> a01, ref Vector512<float> a02, ref Vector512<float> a03,
        ref Vector512<float> a10, ref Vector512<float> a11, ref Vector512<float> a12, ref Vector512<float> a13,
        ref Vector512<float> a20, ref Vector512<float> a21, ref Vector512<float> a22, ref Vector512<float> a23,
        ref Vector512<float> a30, ref Vector512<float> a31, ref Vector512<float> a32, ref Vector512<float> a33)
    {
        Vector512<float> x0v = Vector512.Load(x0 + p);
        Vector512<float> x1v = Vector512.Load(x1 + p);
        Vector512<float> x2v = Vector512.Load(x2 + p);
        Vector512<float> x3v = Vector512.Load(x3 + p);
        Vector512<float> wv = Vector512.Load(w0 + p);
        a00 = Avx512F.FusedMultiplyAdd(wv, x0v, a00); a01 = Avx512F.FusedMultiplyAdd(wv, x1v, a01);
        a02 = Avx512F.FusedMultiplyAdd(wv, x2v, a02); a03 = Avx512F.FusedMultiplyAdd(wv, x3v, a03);
        wv = Vector512.Load(w1 + p);
        a10 = Avx512F.FusedMultiplyAdd(wv, x0v, a10); a11 = Avx512F.FusedMultiplyAdd(wv, x1v, a11);
        a12 = Avx512F.FusedMultiplyAdd(wv, x2v, a12); a13 = Avx512F.FusedMultiplyAdd(wv, x3v, a13);
        wv = Vector512.Load(w2 + p);
        a20 = Avx512F.FusedMultiplyAdd(wv, x0v, a20); a21 = Avx512F.FusedMultiplyAdd(wv, x1v, a21);
        a22 = Avx512F.FusedMultiplyAdd(wv, x2v, a22); a23 = Avx512F.FusedMultiplyAdd(wv, x3v, a23);
        wv = Vector512.Load(w3 + p);
        a30 = Avx512F.FusedMultiplyAdd(wv, x0v, a30); a31 = Avx512F.FusedMultiplyAdd(wv, x1v, a31);
        a32 = Avx512F.FusedMultiplyAdd(wv, x2v, a32); a33 = Avx512F.FusedMultiplyAdd(wv, x3v, a33);
    }

    static void Tile2Avx512(
        float* w0, float* w1, float* w2, float* w3, float* w4, float* w5, float* w6, float* w7,
        int k, int limit, float* x0, float* x1, float* y0, float* y1)
    {
        Vector512<float> a00 = Vector512<float>.Zero, a01 = Vector512<float>.Zero;
        Vector512<float> a10 = Vector512<float>.Zero, a11 = Vector512<float>.Zero;
        Vector512<float> a20 = Vector512<float>.Zero, a21 = Vector512<float>.Zero;
        Vector512<float> a30 = Vector512<float>.Zero, a31 = Vector512<float>.Zero;
        Vector512<float> a40 = Vector512<float>.Zero, a41 = Vector512<float>.Zero;
        Vector512<float> a50 = Vector512<float>.Zero, a51 = Vector512<float>.Zero;
        Vector512<float> a60 = Vector512<float>.Zero, a61 = Vector512<float>.Zero;
        Vector512<float> a70 = Vector512<float>.Zero, a71 = Vector512<float>.Zero;
        int p = 0;
        for (; p < limit; p += 16)
        {
            Vector512<float> x0v = Vector512.Load(x0 + p);
            Vector512<float> x1v = Vector512.Load(x1 + p);
            Vector512<float> wv;
            wv = Vector512.Load(w0 + p); a00 = Avx512F.FusedMultiplyAdd(wv, x0v, a00); a01 = Avx512F.FusedMultiplyAdd(wv, x1v, a01);
            wv = Vector512.Load(w1 + p); a10 = Avx512F.FusedMultiplyAdd(wv, x0v, a10); a11 = Avx512F.FusedMultiplyAdd(wv, x1v, a11);
            wv = Vector512.Load(w2 + p); a20 = Avx512F.FusedMultiplyAdd(wv, x0v, a20); a21 = Avx512F.FusedMultiplyAdd(wv, x1v, a21);
            wv = Vector512.Load(w3 + p); a30 = Avx512F.FusedMultiplyAdd(wv, x0v, a30); a31 = Avx512F.FusedMultiplyAdd(wv, x1v, a31);
            wv = Vector512.Load(w4 + p); a40 = Avx512F.FusedMultiplyAdd(wv, x0v, a40); a41 = Avx512F.FusedMultiplyAdd(wv, x1v, a41);
            wv = Vector512.Load(w5 + p); a50 = Avx512F.FusedMultiplyAdd(wv, x0v, a50); a51 = Avx512F.FusedMultiplyAdd(wv, x1v, a51);
            wv = Vector512.Load(w6 + p); a60 = Avx512F.FusedMultiplyAdd(wv, x0v, a60); a61 = Avx512F.FusedMultiplyAdd(wv, x1v, a61);
            wv = Vector512.Load(w7 + p); a70 = Avx512F.FusedMultiplyAdd(wv, x0v, a70); a71 = Avx512F.FusedMultiplyAdd(wv, x1v, a71);
        }

        y0[0] = Vector512.Sum(a00); y1[0] = Vector512.Sum(a01);
        y0[1] = Vector512.Sum(a10); y1[1] = Vector512.Sum(a11);
        y0[2] = Vector512.Sum(a20); y1[2] = Vector512.Sum(a21);
        y0[3] = Vector512.Sum(a30); y1[3] = Vector512.Sum(a31);
        y0[4] = Vector512.Sum(a40); y1[4] = Vector512.Sum(a41);
        y0[5] = Vector512.Sum(a50); y1[5] = Vector512.Sum(a51);
        y0[6] = Vector512.Sum(a60); y1[6] = Vector512.Sum(a61);
        y0[7] = Vector512.Sum(a70); y1[7] = Vector512.Sum(a71);
        for (; p < k; p++)
        {
            float xa = x0[p], xb = x1[p];
            y0[0] += w0[p] * xa; y1[0] += w0[p] * xb;
            y0[1] += w1[p] * xa; y1[1] += w1[p] * xb;
            y0[2] += w2[p] * xa; y1[2] += w2[p] * xb;
            y0[3] += w3[p] * xa; y1[3] += w3[p] * xb;
            y0[4] += w4[p] * xa; y1[4] += w4[p] * xb;
            y0[5] += w5[p] * xa; y1[5] += w5[p] * xb;
            y0[6] += w6[p] * xa; y1[6] += w6[p] * xb;
            y0[7] += w7[p] * xa; y1[7] += w7[p] * xb;
        }
    }

    static void Tile1Avx512(
        float* w0, float* w1, float* w2, float* w3, float* w4, float* w5, float* w6, float* w7,
        int k, int limit, float* xi, float* yi)
    {
        Vector512<float> a0 = Vector512<float>.Zero;
        Vector512<float> a1 = Vector512<float>.Zero;
        Vector512<float> a2 = Vector512<float>.Zero;
        Vector512<float> a3 = Vector512<float>.Zero;
        Vector512<float> a4 = Vector512<float>.Zero;
        Vector512<float> a5 = Vector512<float>.Zero;
        Vector512<float> a6 = Vector512<float>.Zero;
        Vector512<float> a7 = Vector512<float>.Zero;
        int p = 0;
        for (; p < limit; p += 16)
        {
            Vector512<float> xv = Vector512.Load(xi + p);
            a0 = Avx512F.FusedMultiplyAdd(Vector512.Load(w0 + p), xv, a0);
            a1 = Avx512F.FusedMultiplyAdd(Vector512.Load(w1 + p), xv, a1);
            a2 = Avx512F.FusedMultiplyAdd(Vector512.Load(w2 + p), xv, a2);
            a3 = Avx512F.FusedMultiplyAdd(Vector512.Load(w3 + p), xv, a3);
            a4 = Avx512F.FusedMultiplyAdd(Vector512.Load(w4 + p), xv, a4);
            a5 = Avx512F.FusedMultiplyAdd(Vector512.Load(w5 + p), xv, a5);
            a6 = Avx512F.FusedMultiplyAdd(Vector512.Load(w6 + p), xv, a6);
            a7 = Avx512F.FusedMultiplyAdd(Vector512.Load(w7 + p), xv, a7);
        }

        yi[0] = Vector512.Sum(a0);
        yi[1] = Vector512.Sum(a1);
        yi[2] = Vector512.Sum(a2);
        yi[3] = Vector512.Sum(a3);
        yi[4] = Vector512.Sum(a4);
        yi[5] = Vector512.Sum(a5);
        yi[6] = Vector512.Sum(a6);
        yi[7] = Vector512.Sum(a7);
        for (; p < k; p++)
        {
            float xv = xi[p];
            yi[0] += w0[p] * xv;
            yi[1] += w1[p] * xv;
            yi[2] += w2[p] * xv;
            yi[3] += w3[p] * xv;
            yi[4] += w4[p] * xv;
            yi[5] += w5[p] * xv;
            yi[6] += w6[p] * xv;
            yi[7] += w7[p] * xv;
        }
    }

    static void Panel8Avx2(float* w, int k, float* x, int m, float* y, int n, int row0)
    {
        int limit = k & ~7;
        int i = 0;
        for (; i <= m - 2; i += 2)
            Tile2Avx2(w, k, limit, x + i * k, x + (i + 1) * k, y + i * n + row0, y + (i + 1) * n + row0);
        for (; i < m; i++)
        {
            float* xi = x + i * k;
            Vector256<float> a0 = Vector256<float>.Zero;
            Vector256<float> a1 = Vector256<float>.Zero;
            Vector256<float> a2 = Vector256<float>.Zero;
            Vector256<float> a3 = Vector256<float>.Zero;
            Vector256<float> a4 = Vector256<float>.Zero;
            Vector256<float> a5 = Vector256<float>.Zero;
            Vector256<float> a6 = Vector256<float>.Zero;
            Vector256<float> a7 = Vector256<float>.Zero;
            int p = 0;
            for (; p < limit; p += 8)
            {
                Vector256<float> xv = Vector256.Load(xi + p);
                a0 = Fma.MultiplyAdd(Vector256.Load(w + p), xv, a0);
                a1 = Fma.MultiplyAdd(Vector256.Load(w + k + p), xv, a1);
                a2 = Fma.MultiplyAdd(Vector256.Load(w + 2 * k + p), xv, a2);
                a3 = Fma.MultiplyAdd(Vector256.Load(w + 3 * k + p), xv, a3);
                a4 = Fma.MultiplyAdd(Vector256.Load(w + 4 * k + p), xv, a4);
                a5 = Fma.MultiplyAdd(Vector256.Load(w + 5 * k + p), xv, a5);
                a6 = Fma.MultiplyAdd(Vector256.Load(w + 6 * k + p), xv, a6);
                a7 = Fma.MultiplyAdd(Vector256.Load(w + 7 * k + p), xv, a7);
            }

            float* yi = y + i * n + row0;
            yi[0] = Finish(a0, w, xi, p, k);
            yi[1] = Finish(a1, w + k, xi, p, k);
            yi[2] = Finish(a2, w + 2 * k, xi, p, k);
            yi[3] = Finish(a3, w + 3 * k, xi, p, k);
            yi[4] = Finish(a4, w + 4 * k, xi, p, k);
            yi[5] = Finish(a5, w + 5 * k, xi, p, k);
            yi[6] = Finish(a6, w + 6 * k, xi, p, k);
            yi[7] = Finish(a7, w + 7 * k, xi, p, k);
        }
    }

    static void Tile2Avx2(float* w, int k, int limit, float* x0, float* x1, float* y0, float* y1)
    {
        Vector256<float> a00 = Vector256<float>.Zero, a01 = Vector256<float>.Zero;
        Vector256<float> a10 = Vector256<float>.Zero, a11 = Vector256<float>.Zero;
        Vector256<float> a20 = Vector256<float>.Zero, a21 = Vector256<float>.Zero;
        Vector256<float> a30 = Vector256<float>.Zero, a31 = Vector256<float>.Zero;
        Vector256<float> a40 = Vector256<float>.Zero, a41 = Vector256<float>.Zero;
        Vector256<float> a50 = Vector256<float>.Zero, a51 = Vector256<float>.Zero;
        Vector256<float> a60 = Vector256<float>.Zero, a61 = Vector256<float>.Zero;
        Vector256<float> a70 = Vector256<float>.Zero, a71 = Vector256<float>.Zero;
        int p = 0;
        for (; p < limit; p += 8)
        {
            Vector256<float> x0v = Vector256.Load(x0 + p);
            Vector256<float> x1v = Vector256.Load(x1 + p);
            Vector256<float> wv;
            wv = Vector256.Load(w + p); a00 = Fma.MultiplyAdd(wv, x0v, a00); a01 = Fma.MultiplyAdd(wv, x1v, a01);
            wv = Vector256.Load(w + k + p); a10 = Fma.MultiplyAdd(wv, x0v, a10); a11 = Fma.MultiplyAdd(wv, x1v, a11);
            wv = Vector256.Load(w + 2 * k + p); a20 = Fma.MultiplyAdd(wv, x0v, a20); a21 = Fma.MultiplyAdd(wv, x1v, a21);
            wv = Vector256.Load(w + 3 * k + p); a30 = Fma.MultiplyAdd(wv, x0v, a30); a31 = Fma.MultiplyAdd(wv, x1v, a31);
            wv = Vector256.Load(w + 4 * k + p); a40 = Fma.MultiplyAdd(wv, x0v, a40); a41 = Fma.MultiplyAdd(wv, x1v, a41);
            wv = Vector256.Load(w + 5 * k + p); a50 = Fma.MultiplyAdd(wv, x0v, a50); a51 = Fma.MultiplyAdd(wv, x1v, a51);
            wv = Vector256.Load(w + 6 * k + p); a60 = Fma.MultiplyAdd(wv, x0v, a60); a61 = Fma.MultiplyAdd(wv, x1v, a61);
            wv = Vector256.Load(w + 7 * k + p); a70 = Fma.MultiplyAdd(wv, x0v, a70); a71 = Fma.MultiplyAdd(wv, x1v, a71);
        }

        y0[0] = Finish(a00, w, x0, p, k); y1[0] = Finish(a01, w, x1, p, k);
        y0[1] = Finish(a10, w + k, x0, p, k); y1[1] = Finish(a11, w + k, x1, p, k);
        y0[2] = Finish(a20, w + 2 * k, x0, p, k); y1[2] = Finish(a21, w + 2 * k, x1, p, k);
        y0[3] = Finish(a30, w + 3 * k, x0, p, k); y1[3] = Finish(a31, w + 3 * k, x1, p, k);
        y0[4] = Finish(a40, w + 4 * k, x0, p, k); y1[4] = Finish(a41, w + 4 * k, x1, p, k);
        y0[5] = Finish(a50, w + 5 * k, x0, p, k); y1[5] = Finish(a51, w + 5 * k, x1, p, k);
        y0[6] = Finish(a60, w + 6 * k, x0, p, k); y1[6] = Finish(a61, w + 6 * k, x1, p, k);
        y0[7] = Finish(a70, w + 7 * k, x0, p, k); y1[7] = Finish(a71, w + 7 * k, x1, p, k);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float Finish(Vector256<float> acc, float* w, float* x, int p, int k)
    {
        float sum = Vector256.Sum(acc);
        for (; p < k; p++) sum += w[p] * x[p];
        return sum;
    }
}
