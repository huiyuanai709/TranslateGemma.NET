using TranslateGemma.Gguf;
using TranslateGemma.Kernels;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Tests;

public class PackedKernelTests
{
    [Fact]
    public void Packed_Q4_And_Q6_Prefill_Match_Float_Row_Dots()
    {
        string? path = ModelPath();
        if (path is null) return;
        using GgufFile file = GgufFile.Open(path);
        CheckPrefill(file, file.Require("blk.0.attn_q.weight"), 8);
        CheckPrefill(file, file.Require("blk.0.ffn_down.weight"), 8);
    }

    [Fact]
    public void Packed_Decode_Dots_Stay_Close_To_Float_Row_Dots()
    {
        string? path = ModelPath();
        if (path is null) return;
        using GgufFile file = GgufFile.Open(path);
        CheckDecode(file, file.Require("blk.0.attn_q.weight"));
        CheckDecode(file, file.Require("token_embd.weight"));
    }

    static void CheckPrefill(GgufFile file, GgufTensor weight, int m)
    {
        int k = weight.RowsWidth;
        int n = Math.Min(weight.RowCount, 64);
        float[] x = new float[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.013f);
        float[] packed = new float[m * weight.RowCount];
        unsafe
        {
            fixed (float* xp = x)
            fixed (float* yp = packed)
                Assert.True(PackedMatMul.TryMul(file, weight, xp, m, yp));
        }

        // Compare a slice of rows against the float kernel. Q8 activation quantization
        // changes the dot, so the bound is loose; greedy sentences are checked separately.
        float maxRel = 0;
        unsafe
        {
            byte* data = file.Data(weight);
            long rowBytes = GgmlQuant.ByteLength(weight.Type, k);
            fixed (float* xp = x)
            {
                for (int t = 0; t < m; t++)
                for (int row = 0; row < n; row++)
                {
                    float expected = QuantDot.Row(weight.Type, data + row * rowBytes, xp + t * k, k);
                    float actual = packed[t * weight.RowCount + row];
                    float scale = MathF.Max(1f, MathF.Abs(expected));
                    maxRel = MathF.Max(maxRel, MathF.Abs(actual - expected) / scale);
                }
            }
        }
        Assert.True(maxRel < 0.08f, $"{weight.Name} max relative diff {maxRel}");
    }

    static void CheckDecode(GgufFile file, GgufTensor weight)
    {
        int k = weight.RowsWidth;
        int n = Math.Min(weight.RowCount, 32);
        float[] x = new float[k];
        for (int i = 0; i < k; i++) x[i] = MathF.Cos(i * 0.017f);
        float[] packed = new float[weight.RowCount];
        unsafe
        {
            fixed (float* xp = x)
            fixed (float* yp = packed)
                Assert.True(PackedMatMul.TryMul(file, weight, xp, 1, yp));
        }

        float maxRel = 0;
        unsafe
        {
            byte* data = file.Data(weight);
            long rowBytes = GgmlQuant.ByteLength(weight.Type, k);
            fixed (float* xp = x)
            {
                for (int row = 0; row < n; row++)
                {
                    float expected = QuantDot.Row(weight.Type, data + row * rowBytes, xp, k);
                    float scale = MathF.Max(1f, MathF.Abs(expected));
                    maxRel = MathF.Max(maxRel, MathF.Abs(packed[row] - expected) / scale);
                }
            }
        }
        Assert.True(maxRel < 0.08f, $"{weight.Name} max relative diff {maxRel}");
    }

    static string? ModelPath()
    {
        const string local = "/tmp/tg-models/translategemma-4b-it.Q4_K_M.gguf";
        return File.Exists(local) ? local : null;
    }
}
