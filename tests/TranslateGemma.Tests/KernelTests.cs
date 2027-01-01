using TranslateGemma.Gguf;
using TranslateGemma.Kernels;

namespace TranslateGemma.Tests;

public class KernelTests
{
    [Fact]
    public void Dot_Matches_Scalar()
    {
        var a = new float[37];
        var b = new float[37];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = i * 0.25f - 3f;
            b[i] = 1.5f - i * 0.1f;
        }
        float expected = 0;
        for (int i = 0; i < a.Length; i++) expected += a[i] * b[i];
        Assert.Equal(expected, SimdOps.Dot(a, b), 3);
    }

    [Fact]
    public void PanelGemm_Matches_Row_Dots()
    {
        const int rows = 8;
        const int k = 64;
        const int m = 17;
        const int n = 11;
        float[] weights = new float[rows * k];
        float[] x = new float[m * k];
        float[] y = new float[m * n];
        for (int i = 0; i < weights.Length; i++) weights[i] = (i % 13) * 0.1f - 0.4f;
        for (int i = 0; i < x.Length; i++) x[i] = (i % 7) * 0.2f - 0.3f;

        unsafe
        {
            fixed (float* wp = weights)
            fixed (float* xp = x)
            fixed (float* yp = y)
                Gemm.PanelMul(wp, rows, k, xp, m, yp, n, 2);
        }

        for (int i = 0; i < m; i++)
        {
            for (int r = 0; r < rows; r++)
            {
                float expected = 0;
                for (int p = 0; p < k; p++) expected += weights[r * k + p] * x[i * k + p];
                Assert.Equal(expected, y[i * n + 2 + r], 3);
            }
        }
    }

    [Fact]
    public void AddScaled_Matches_Scalar()
    {
        float[] y = new float[19];
        float[] x = new float[19];
        for (int i = 0; i < y.Length; i++)
        {
            y[i] = i;
            x[i] = 0.5f * i - 1f;
        }
        float[] expected = (float[])y.Clone();
        for (int i = 0; i < y.Length; i++) expected[i] += 1.25f * x[i];
        SimdOps.AddScaled(y, x, 1.25f);
        for (int i = 0; i < y.Length; i++) Assert.Equal(expected[i], y[i], 5);
    }

    [Fact]
    public void RmsNorm_Uses_Stored_Weight()
    {
        float[] x = [3f, 4f];
        float[] w = [2f, 0.5f];
        float[] y = new float[2];
        SimdOps.RmsNorm(x, w, y, 0f);
        float inv = 1f / MathF.Sqrt((9f + 16f) / 2f);
        Assert.Equal(3f * inv * 2f, y[0], 5);
        Assert.Equal(4f * inv * 0.5f, y[1], 5);
    }

    [Fact]
    public void Q80_Dequant_Matches_Scale_Times_Code()
    {
        // One block: scale 0.5, codes 1, -2, then zeros.
        byte[] block = new byte[34];
        BitConverter.TryWriteBytes(block.AsSpan(0, 2), (Half)0.5f);
        block[2] = 1;
        block[3] = unchecked((byte)(sbyte)-2);
        float[] dst = new float[32];
        unsafe
        {
            fixed (byte* p = block)
                GgmlQuant.DequantizeRow(GgmlType.Q8_0, p, 32, dst);
        }
        Assert.Equal(0.5f, dst[0], 5);
        Assert.Equal(-1.0f, dst[1], 5);
        Assert.Equal(0f, dst[2], 5);
    }

    [Fact]
    public void GeluTanhMul_Stays_Close_To_MathF()
    {
        float[] gate = new float[37];
        float[] up = new float[37];
        for (int i = 0; i < gate.Length; i++)
        {
            gate[i] = (i - 18) * 0.35f;
            up[i] = 0.5f + i * 0.01f;
        }
        float[] expected = (float[])gate.Clone();
        const float c = 0.7978845608028654f;
        for (int i = 0; i < expected.Length; i++)
        {
            float x = expected[i];
            expected[i] = 0.5f * x * (1f + MathF.Tanh(c * (x + 0.044715f * x * x * x))) * up[i];
        }
        SimdOps.GeluTanhMul(gate, up);
        for (int i = 0; i < gate.Length; i++)
            Assert.Equal(expected[i], gate[i], 2);
    }

    [Fact]
    public void Q4K_Vnni_Dot_Stays_Close_To_Float_Dot()
    {
        if (!System.Runtime.Intrinsics.X86.AvxVnni.IsSupported) return;
        var rng = new Random(13);
        byte[] block = new byte[144];
        rng.NextBytes(block);
        BitConverter.TryWriteBytes(block.AsSpan(0, 2), (Half)0.05f);
        BitConverter.TryWriteBytes(block.AsSpan(2, 2), (Half)0.02f);
        float[] x = new float[256];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        sbyte[] q = new sbyte[256];
        float[] scales = new float[1];
        int[] sums = new int[8];
        float expected, actual;
        unsafe
        {
            fixed (byte* p = block)
            fixed (float* xp = x)
            fixed (sbyte* qp = q)
            fixed (float* sp = scales)
            fixed (int* bp = sums)
            {
                expected = QuantDot.Row(GgmlType.Q4_K, p, xp, 256);
                QuantDot.QuantizeQ8K(xp, 256, qp, sp, bp);
                actual = QuantDot.RowQ4KVnni(p, qp, sp, bp, 256);
            }
        }
        Assert.InRange(MathF.Abs(expected - actual), 0f, 0.15f * MathF.Max(1f, MathF.Abs(expected)));
    }

    [Fact]
    public void QuantDot_Matches_Dequantized_Dot_For_Supported_Blocks()
    {
        CheckQuantDot(GgmlType.Q8_0, 32, 34, seed: 3);
        CheckQuantDot(GgmlType.Q4_K, 256, 144, seed: 5);
        CheckQuantDot(GgmlType.Q5_K, 256, 176, seed: 7);
        CheckQuantDot(GgmlType.Q6_K, 256, 210, seed: 9);
    }

    static void CheckQuantDot(GgmlType type, int k, int blockBytes, int seed)
    {
        var rng = new Random(seed);
        byte[] block = new byte[blockBytes];
        rng.NextBytes(block);
        // Keep the fp16 scales finite and moderate.
        BitConverter.TryWriteBytes(block.AsSpan(0, 2), (Half)0.05f);
        if (type is GgmlType.Q4_K or GgmlType.Q5_K)
            BitConverter.TryWriteBytes(block.AsSpan(2, 2), (Half)0.02f);
        if (type == GgmlType.Q6_K)
            BitConverter.TryWriteBytes(block.AsSpan(208, 2), (Half)0.05f);

        float[] x = new float[k];
        for (int i = 0; i < k; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        float[] w = new float[k];
        float expected;
        float actual;
        unsafe
        {
            fixed (byte* p = block)
            fixed (float* xp = x)
            {
                GgmlQuant.DequantizeRow(type, p, k, w);
                expected = SimdOps.Dot(w, x);
                actual = QuantDot.Row(type, p, xp, k);
            }
        }
        Assert.Equal(expected, actual, 3);
    }

    [Fact]
    public void Q4K_Zero_Block_Dequantizes_To_Zero()
    {
        byte[] block = new byte[144];
        float[] dst = new float[256];
        unsafe
        {
            fixed (byte* p = block)
                GgmlQuant.DequantizeRow(GgmlType.Q4_K, p, 256, dst);
        }
        Assert.All(dst, v => Assert.Equal(0f, v));
    }
}
