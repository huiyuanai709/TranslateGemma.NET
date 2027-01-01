using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace TranslateGemma.Kernels;

/// <summary>Handwritten SIMD helpers. AVX-512 when available, otherwise AVX2/FMA, otherwise scalar.</summary>
internal static class SimdOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = a.Length;
        if (b.Length < n) throw new ArgumentException("length");
        int i = 0;
        float sum = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 16; i += 16)
            {
                acc = Avx512F.FusedMultiplyAdd(
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref ar, i)),
                    Vector512.LoadUnsafe(ref Unsafe.Add(ref br, i)),
                    acc);
            }
            sum = Vector512.Sum(acc);
        }
        else if (Avx2.IsSupported && n >= 8)
        {
            bool fma = Fma.IsSupported;
            Vector256<float> acc = Vector256<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> va = Vector256.LoadUnsafe(ref Unsafe.Add(ref ar, i));
                Vector256<float> vb = Vector256.LoadUnsafe(ref Unsafe.Add(ref br, i));
                acc = fma ? Fma.MultiplyAdd(va, vb, acc) : Avx.Add(Avx.Multiply(va, vb), acc);
            }
            sum = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> acc = Vector128<float>.Zero;
            ref float ar = ref MemoryMarshal.GetReference(a);
            ref float br = ref MemoryMarshal.GetReference(b);
            for (; i <= n - 4; i += 4)
            {
                Vector128<float> prod = Vector128.LoadUnsafe(ref Unsafe.Add(ref ar, i)) * Vector128.LoadUnsafe(ref Unsafe.Add(ref br, i));
                acc = AdvSimd.IsSupported ? AdvSimd.Add(acc, prod) : acc + prod;
            }
            sum = Vector128.Sum(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>y[i] += scale * x[i]</summary>
    public static void AddScaled(Span<float> y, ReadOnlySpan<float> x, float scale)
    {
        int n = y.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> s = Vector512.Create(scale);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i)), s, Vector512.LoadUnsafe(ref yd)).StoreUnsafe(ref yd);
            }
        }
        else if (Avx2.IsSupported && n >= 8)
        {
            Vector256<float> s = Vector256.Create(scale);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Vector256<float> xv = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                Vector256<float> prev = Vector256.LoadUnsafe(ref yd);
                (Fma.IsSupported ? Fma.MultiplyAdd(xv, s, prev) : Avx.Add(prev, Avx.Multiply(xv, s))).StoreUnsafe(ref yd);
            }
        }
        else if (Vector128.IsHardwareAccelerated && n >= 4)
        {
            Vector128<float> s = Vector128.Create(scale);
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 4; i += 4)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Vector128<float> next = Vector128.LoadUnsafe(ref yd) + Vector128.LoadUnsafe(ref Unsafe.Add(ref xr, i)) * s;
                next.StoreUnsafe(ref yd);
            }
        }
        for (; i < n; i++) y[i] += scale * x[i];
    }

    public static void Add(Span<float> y, ReadOnlySpan<float> x)
    {
        int n = y.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Avx512F.Add(Vector512.LoadUnsafe(ref yd), Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i))).StoreUnsafe(ref yd);
            }
        }
        else if (Avx2.IsSupported && n >= 8)
        {
            ref float yr = ref MemoryMarshal.GetReference(y);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float yd = ref Unsafe.Add(ref yr, i);
                Avx.Add(Vector256.LoadUnsafe(ref yd), Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i))).StoreUnsafe(ref yd);
            }
        }
        for (; i < n; i++) y[i] += x[i];
    }

    public static void Scale(Span<float> x, float scale)
    {
        int n = x.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> s = Vector512.Create(scale);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                ref float xd = ref Unsafe.Add(ref xr, i);
                Avx512F.Multiply(Vector512.LoadUnsafe(ref xd), s).StoreUnsafe(ref xd);
            }
        }
        else if (Avx2.IsSupported && n >= 8)
        {
            Vector256<float> s = Vector256.Create(scale);
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                ref float xd = ref Unsafe.Add(ref xr, i);
                Avx.Multiply(Vector256.LoadUnsafe(ref xd), s).StoreUnsafe(ref xd);
            }
        }
        for (; i < n; i++) x[i] *= scale;
    }

    /// <summary>RMSNorm. GGUF Gemma weights already store the (1 + w) form used by llama.cpp.</summary>
    public static void RmsNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, Span<float> y, float eps)
    {
        int n = x.Length;
        float sum = 0;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 16; i += 16)
            {
                Vector512<float> v = Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc = Avx512F.FusedMultiplyAdd(v, v, acc);
            }
            sum = Vector512.Sum(acc);
        }
        else if (Avx2.IsSupported && n >= 8)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            ref float xr = ref MemoryMarshal.GetReference(x);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> v = Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, i));
                acc = Fma.IsSupported ? Fma.MultiplyAdd(v, v, acc) : Avx.Add(Avx.Multiply(v, v), acc);
            }
            sum = Vector256.Sum(acc);
        }
        for (; i < n; i++) sum += x[i] * x[i];
        float inv = 1f / MathF.Sqrt(sum / n + eps);
        int j = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            Vector512<float> scale = Vector512.Create(inv);
            ref float xr = ref MemoryMarshal.GetReference(x);
            ref float wr = ref MemoryMarshal.GetReference(weight);
            ref float yr = ref MemoryMarshal.GetReference(y);
            for (; j <= n - 16; j += 16)
            {
                Vector512<float> v = Avx512F.Multiply(Vector512.LoadUnsafe(ref Unsafe.Add(ref xr, j)), scale);
                Avx512F.Multiply(v, Vector512.LoadUnsafe(ref Unsafe.Add(ref wr, j))).StoreUnsafe(ref Unsafe.Add(ref yr, j));
            }
        }
        else if (Avx2.IsSupported && n >= 8)
        {
            Vector256<float> scale = Vector256.Create(inv);
            ref float xr = ref MemoryMarshal.GetReference(x);
            ref float wr = ref MemoryMarshal.GetReference(weight);
            ref float yr = ref MemoryMarshal.GetReference(y);
            for (; j <= n - 8; j += 8)
            {
                Vector256<float> v = Avx.Multiply(Vector256.LoadUnsafe(ref Unsafe.Add(ref xr, j)), scale);
                Avx.Multiply(v, Vector256.LoadUnsafe(ref Unsafe.Add(ref wr, j))).StoreUnsafe(ref Unsafe.Add(ref yr, j));
            }
        }
        for (; j < n; j++) y[j] = x[j] * inv * weight[j];
    }

    /// <summary>GELU with the tanh approximation used by Gemma (gelu_pytorch_tanh).</summary>
    public static void GeluTanhMul(Span<float> gate, ReadOnlySpan<float> up)
    {
        const float c = 0.7978845608028654f; // sqrt(2/pi)
        int n = gate.Length;
        int i = 0;
        if (Avx512F.IsSupported && n >= 16)
        {
            ref float gr = ref MemoryMarshal.GetReference(gate);
            ref float ur = ref MemoryMarshal.GetReference(up);
            Vector512<float> half = Vector512.Create(0.5f);
            Vector512<float> one = Vector512.Create(1f);
            Vector512<float> coeff = Vector512.Create(c);
            Vector512<float> cubic = Vector512.Create(0.044715f);
            for (; i <= n - 16; i += 16)
            {
                Vector512<float> x = Vector512.LoadUnsafe(ref Unsafe.Add(ref gr, i));
                Vector512<float> x2 = Avx512F.Multiply(x, x);
                Vector512<float> inner = Avx512F.Multiply(coeff, Avx512F.FusedMultiplyAdd(Avx512F.Multiply(cubic, x2), x, x));
                Vector512<float> g = Avx512F.Multiply(half, Avx512F.Multiply(x, Avx512F.Add(one, Tanh512(inner))));
                Avx512F.Multiply(g, Vector512.LoadUnsafe(ref Unsafe.Add(ref ur, i))).StoreUnsafe(ref Unsafe.Add(ref gr, i));
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            ref float gr = ref MemoryMarshal.GetReference(gate);
            ref float ur = ref MemoryMarshal.GetReference(up);
            Vector256<float> half = Vector256.Create(0.5f);
            Vector256<float> one = Vector256.Create(1f);
            Vector256<float> coeff = Vector256.Create(c);
            Vector256<float> cubic = Vector256.Create(0.044715f);
            for (; i <= n - 8; i += 8)
            {
                Vector256<float> x = Vector256.LoadUnsafe(ref Unsafe.Add(ref gr, i));
                Vector256<float> x2 = Avx.Multiply(x, x);
                Vector256<float> inner = Avx.Multiply(coeff, Fma.MultiplyAdd(Avx.Multiply(cubic, x2), x, x));
                Vector256<float> g = Avx.Multiply(half, Avx.Multiply(x, Avx.Add(one, Tanh256(inner))));
                Avx.Multiply(g, Vector256.LoadUnsafe(ref Unsafe.Add(ref ur, i))).StoreUnsafe(ref Unsafe.Add(ref gr, i));
            }
        }
        for (; i < n; i++)
        {
            float x = gate[i];
            float g = 0.5f * x * (1f + TanhApprox(c * (x + 0.044715f * x * x * x)));
            gate[i] = g * up[i];
        }
    }

    static float TanhApprox(float x)
    {
        float sign = x < 0 ? -1f : 1f;
        float ax = MathF.Abs(x);
        if (ax > 5f) return sign;
        float x2 = ax * ax;
        float num = ax * (135135f + x2 * (17325f + x2 * (378f + x2)));
        float den = 135135f + x2 * (62370f + x2 * (3150f + x2 * 28f));
        return sign * num / den;
    }

    static Vector512<float> Tanh512(Vector512<float> x)
    {
        Vector512<float> sign = Vector512.ConditionalSelect(Vector512.LessThan(x, Vector512<float>.Zero), Vector512.Create(-1f), Vector512.Create(1f));
        Vector512<float> ax = Avx512F.Min(Vector512.Abs(x), Vector512.Create(5f));
        Vector512<float> x2 = Avx512F.Multiply(ax, ax);
        Vector512<float> num = Avx512F.Multiply(ax, Avx512F.Add(Vector512.Create(135135f), Avx512F.Multiply(x2, Avx512F.Add(Vector512.Create(17325f), Avx512F.Multiply(x2, Avx512F.Add(Vector512.Create(378f), x2))))));
        Vector512<float> den = Avx512F.Add(Vector512.Create(135135f), Avx512F.Multiply(x2, Avx512F.Add(Vector512.Create(62370f), Avx512F.Multiply(x2, Avx512F.Add(Vector512.Create(3150f), Avx512F.Multiply(x2, Vector512.Create(28f)))))));
        Vector512<float> t = Avx512F.Multiply(sign, Avx512F.Divide(num, den));
        return Vector512.ConditionalSelect(Vector512.GreaterThan(Vector512.Abs(x), Vector512.Create(5f)), sign, t);
    }

    static Vector256<float> Tanh256(Vector256<float> x)
    {
        Vector256<float> sign = Avx.Or(Avx.And(x, Vector256.Create(-0.0f)), Vector256.Create(1f));
        Vector256<float> ax = Avx.Min(Avx.AndNot(Vector256.Create(-0.0f), x), Vector256.Create(5f));
        Vector256<float> x2 = Avx.Multiply(ax, ax);
        Vector256<float> num = Avx.Multiply(ax, Avx.Add(Vector256.Create(135135f), Avx.Multiply(x2, Avx.Add(Vector256.Create(17325f), Avx.Multiply(x2, Avx.Add(Vector256.Create(378f), x2))))));
        Vector256<float> den = Avx.Add(Vector256.Create(135135f), Avx.Multiply(x2, Avx.Add(Vector256.Create(62370f), Avx.Multiply(x2, Avx.Add(Vector256.Create(3150f), Avx.Multiply(x2, Vector256.Create(28f)))))));
        Vector256<float> t = Avx.Multiply(sign, Avx.Divide(num, den));
        Vector256<float> saturated = Avx.CompareGreaterThan(Avx.AndNot(Vector256.Create(-0.0f), x), Vector256.Create(5f));
        return Avx.BlendVariable(t, sign, saturated);
    }

    public static void Softmax(Span<float> x)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < x.Length; i++) if (x[i] > max) max = x[i];
        float sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            float e = MathF.Exp(x[i] - max);
            x[i] = e;
            sum += e;
        }
        float inv = 1f / sum;
        for (int i = 0; i < x.Length; i++) x[i] *= inv;
    }

    public static int ArgMax(ReadOnlySpan<float> x)
    {
        int best = 0;
        float v = x[0];
        for (int i = 1; i < x.Length; i++)
        {
            if (x[i] > v)
            {
                v = x[i];
                best = i;
            }
        }
        return best;
    }
}
