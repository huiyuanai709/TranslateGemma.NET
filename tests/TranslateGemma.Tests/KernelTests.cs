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
