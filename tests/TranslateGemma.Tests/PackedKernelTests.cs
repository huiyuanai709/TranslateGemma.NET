using TranslateGemma.Gguf;
using TranslateGemma.Kernels;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Tests;

[Collection(NativeKernelCollection.Name)]
public class PackedKernelTests
{
    [Fact]
    public void Packed_Q4_And_Q6_Prefill_Match_Float_Row_Dots()
    {
        string? path = ModelPath();
        if (path is null || !Simd.UsePanels) return;
        using GgufFile file = GgufFile.Open(path);
        CheckPrefill(file, file.Require("blk.0.attn_q.weight"), 8);
        CheckPrefill(file, file.Require("blk.0.ffn_down.weight"), 8);
    }

    [Fact]
    public void Shared_Prefill_Matches_Separate_Panel_Products()
    {
        string? path = ModelPath();
        if (path is null || !Simd.UsePanels) return;
        using GgufFile file = GgufFile.Open(path);
        GgufTensor gate = file.Require("blk.0.ffn_gate.weight");
        GgufTensor up = file.Require("blk.0.ffn_up.weight");
        const int m = 8;
        int k = gate.RowsWidth;
        float[] x = new float[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.011f);
        float[] gateSeparate = new float[m * gate.RowCount];
        float[] upSeparate = new float[m * up.RowCount];
        float[] gateShared = new float[gateSeparate.Length];
        float[] upShared = new float[upSeparate.Length];
        unsafe
        {
            fixed (float* xp = x)
            fixed (float* gs = gateSeparate)
            fixed (float* us = upSeparate)
            fixed (float* gh = gateShared)
            fixed (float* uh = upShared)
            {
                Assert.True(PackedMatMul.TryMul(file, gate, xp, m, gs));
                Assert.True(PackedMatMul.TryMul(file, up, xp, m, us));
                Assert.True(PackedMatMul.TryMulShared(file, xp, m, gate, gh, up, uh, null, null, 2));
            }
        }

        Assert.Equal(gateSeparate, gateShared);
        Assert.Equal(upSeparate, upShared);
    }

    [Fact]
    public void Padded_Prefill_In_Place_Matches_Copied_Tail()
    {
        string? path = ModelPath();
        if (path is null || !Simd.UsePanels) return;
        using GgufFile file = GgufFile.Open(path);
        GgufTensor weight = file.Require("blk.0.attn_q.weight");
        const int m = 5;
        int padded = 8;
        int k = weight.RowsWidth;
        int n = weight.RowCount;
        float[] tightX = new float[m * k];
        float[] wideX = new float[padded * k];
        for (int i = 0; i < tightX.Length; i++)
        {
            tightX[i] = MathF.Sin(i * 0.017f);
            wideX[i] = tightX[i];
        }
        float[] tightY = new float[m * n];
        float[] wideY = new float[padded * n];
        unsafe
        {
            fixed (float* tx = tightX)
            fixed (float* wx = wideX)
            fixed (float* ty = tightY)
            fixed (float* wy = wideY)
            {
                Assert.True(PackedMatMul.TryMul(file, weight, tx, m, ty, tightX.Length, tightY.Length));
                Assert.True(PackedMatMul.TryMul(file, weight, wx, m, wy, wideX.Length, wideY.Length));
            }
        }

        Assert.Equal(tightY, wideY.AsSpan(0, tightY.Length).ToArray());
    }

    [Fact]
    public void Q4_Panel_Gemm_Matches_Scalar_Kernel()
    {
        const int k = 256;
        const int n = 8;
        const int m = 4;
        unsafe
        {
            BlockQ4K* rows = stackalloc BlockQ4K[n];
            for (int r = 0; r < n; r++)
            {
                rows[r].D = 0x3C00;
                rows[r].Dmin = 0x3800;
                for (int i = 0; i < 12; i++) rows[r].Scales[i] = (byte)(r * 3 + i * 5);
                for (int i = 0; i < 128; i++) rows[r].Qs[i] = (byte)(r * 11 + i * 7);
            }

            BlockQ4Kx8* packed = stackalloc BlockQ4Kx8[1];
            BlockQ4Kx8Meta* meta = stackalloc BlockQ4Kx8Meta[1];
            RepackQ4K.MakeBlockX8(rows, packed);
            RepackQ4K.BuildMeta(rows, meta, k, n);

            float* x = stackalloc float[m * k];
            for (int i = 0; i < m * k; i++) x[i] = MathF.Sin(i * 0.019f);
            BlockQ8Kx4* q8 = stackalloc BlockQ8Kx4[1];
            QuantizeQ8Kx4.Quantize4x8(x, q8, k);
            float* fast = stackalloc float[m * n];
            float* scalar = stackalloc float[m * n];
            GemmQ4K.Gemm8x8(k, fast, n, packed, q8, m, n, meta);
            GemmQ4K.GemmScalar(k, scalar, n, packed, q8, m, n);
            for (int i = 0; i < m * n; i++)
                Assert.True(MathF.Abs(fast[i] - scalar[i]) < 1e-2f, $"fast {fast[i]} scalar {scalar[i]} at {i}");
        }
    }

    [Fact]
    public void Q6_Panel_Gemm_Matches_Scalar_Kernel()
    {
        const int k = 256;
        const int n = 8;
        const int m = 4;
        unsafe
        {
            BlockQ6K* rows = stackalloc BlockQ6K[n];
            for (int r = 0; r < n; r++)
            {
                rows[r].D = 0x3C00;
                for (int i = 0; i < 16; i++) rows[r].Scales[i] = (sbyte)(1 + ((r + i) % 5));
                for (int i = 0; i < 128; i++) rows[r].Ql[i] = (byte)(r * 17 + i * 3);
                for (int i = 0; i < 64; i++) rows[r].Qh[i] = (byte)(r * 9 + i * 5);
            }

            BlockQ6Kx8* packed = stackalloc BlockQ6Kx8[1];
            RepackQ6K.MakeBlockX8(rows, packed);
            float* x = stackalloc float[m * k];
            for (int i = 0; i < m * k; i++) x[i] = MathF.Cos(i * 0.013f);
            BlockQ8Kx4* q8 = stackalloc BlockQ8Kx4[1];
            QuantizeQ8Kx4.Quantize4x8(x, q8, k);
            float* fast = stackalloc float[m * n];
            float* scalar = stackalloc float[m * n];
            GemmQ6K.Gemm8x8(k, fast, n, packed, q8, m, n);
            GemmQ6K.GemmScalar(k, scalar, n, packed, q8, m, n);
            for (int i = 0; i < m * n; i++)
                Assert.True(MathF.Abs(fast[i] - scalar[i]) < 1e-2f, $"fast {fast[i]} scalar {scalar[i]} at {i}");
        }
    }

    [Fact]
    public void Packed_Decode_Dots_Stay_Close_To_Float_Row_Dots()
    {
        string? path = ModelPath();
        if (path is null || !Simd.UsePanels) return;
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
