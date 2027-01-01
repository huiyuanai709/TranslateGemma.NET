using System.Runtime.InteropServices;
using TranslateGemma.Gguf;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Tests;

/// <summary>
/// Runs the panel dispatch of the current CPU on synthetic weights and compares it with the scalar
/// row dots, so CI covers it without the real checkpoint.
/// </summary>
[Collection(NativeKernelCollection.Name)]
public sealed unsafe class PanelDispatchTests : IDisposable
{
    const int K = 3 * Qk.SuperBlock;
    const int MaxRows = 13;

    readonly string _path = Path.Combine(Path.GetTempPath(), $"tg-panels-{Guid.NewGuid():N}.gguf");
    readonly GgufFile _file;
    readonly float[] _x = new float[MaxRows * K];

    public PanelDispatchTests()
    {
        WriteModel(_path, seed: 1);
        _file = GgufFile.Open(_path);
        var random = new Random(2);
        for (int i = 0; i < _x.Length; i++) _x[i] = (float)(random.NextDouble() * 2 - 1) * (1 + i / K);
    }

    public void Dispose()
    {
        _file.Dispose();
        File.Delete(_path);
    }

    [Theory]
    [InlineData("q4")]
    [InlineData("q6")]
    [InlineData("q4.max")]
    [InlineData("q6.max")]
    public void Every_Row_Count_Matches_Scalar_Row_Dots(string name)
    {
        if (!Simd.UsePanels) return;
        GgufTensor weight = _file.Require(name);
        for (int m = 1; m <= MaxRows; m++)
        {
            float[]? y = Multiply(weight, _x, m);
            if (y is null)
            {
                Assert.Equal(1, m);
                continue;
            }
            AssertMatchesScalar(weight, _x, m, y);
        }
    }

    [Fact]
    public void Decode_Handles_Row_Counts_That_Do_Not_Fill_A_Panel()
    {
        if (!Simd.UseAvx2) return;
        GgufTensor weight = _file.Require("q4.odd");
        AssertMatchesScalar(weight, _x, 1, Multiply(weight, _x, 1)!);
        Assert.Null(Multiply(weight, _x, 4));
    }

    [Theory]
    [InlineData("q4.max")]
    [InlineData("q6.max")]
    public void Saturated_Weights_And_Activations_Do_Not_Overflow(string name)
    {
        if (!Simd.UsePanels) return;
        GgufTensor weight = _file.Require(name);
        float[] x = new float[9 * K];
        for (int i = 0; i < x.Length; i++) x[i] = i / K % 2 == 0 ? 1f : -1f;
        AssertMatchesScalar(weight, x, 9, Multiply(weight, x, 9)!);
    }

    [Fact]
    public void A_Row_Does_Not_Depend_On_The_Batch_It_Runs_In()
    {
        if (!Simd.UsePanels) return;
        // Single rows use a different float order except on the VNNI path, where they share the panel.
        int smallest = GemmVnni.IsSupported ? 1 : 2;
        foreach (string name in (string[])["q4", "q6"])
        {
            GgufTensor weight = _file.Require(name);
            float[] all = Multiply(weight, _x, MaxRows)!;
            for (int m = smallest; m < MaxRows; m++)
            {
                int skip = MaxRows - m;
                float[] tail = Multiply(weight, _x.AsSpan(skip * K).ToArray(), m)!;
                Assert.Equal(all.AsSpan(skip * weight.RowCount).ToArray(), tail);
            }
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(12)]
    public void Shared_Products_Match_Separate_Products(int m)
    {
        GgufTensor a = _file.Require("q4"), b = _file.Require("q6"), c = _file.Require("q4.max");
        float[]? ya = Multiply(a, _x, m), yb = Multiply(b, _x, m), yc = Multiply(c, _x, m);
        if (ya is null || yb is null || yc is null) return;
        float[] sa = new float[ya.Length], sb = new float[yb.Length], sc = new float[yc.Length];
        fixed (float* x = _x)
        fixed (float* pa = sa)
        fixed (float* pb = sb)
        fixed (float* pc = sc)
            Assert.True(PackedMatMul.TryMulShared(_file, x, m, a, pa, b, pb, c, pc, 3));
        Assert.Equal(ya, sa);
        Assert.Equal(yb, sb);
        Assert.Equal(yc, sc);
    }

    [Fact]
    public void Panels_Belong_To_The_File_That_Created_Them()
    {
        if (!Simd.UsePanels) return;
        string path = _path + ".other";
        try
        {
            // Reopening often maps the new file where the previous one was.
            for (int seed = 10; seed < 14; seed++)
            {
                WriteModel(path, seed);
                using GgufFile file = GgufFile.Open(path);
                GgufTensor weight = file.Require("q4");
                float[] y = Multiply(weight, _x, 4, file)!;
                AssertMatchesScalar(weight, _x, 4, y, file);
                Assert.NotNull(weight.Panel);
                file.Dispose();
                Assert.Null(weight.Panel);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    float[]? Multiply(GgufTensor weight, float[] x, int m, GgufFile? file = null)
    {
        float[] y = new float[m * weight.RowCount];
        fixed (float* xp = x)
        fixed (float* yp = y)
            return PackedMatMul.TryMul(file ?? _file, weight, xp, m, yp) ? y : null;
    }

    void AssertMatchesScalar(GgufTensor weight, float[] x, int m, float[] y, GgufFile? file = null)
    {
        byte* data = (file ?? _file).Data(weight);
        long rowBytes = GgmlQuant.ByteLength(weight.Type, K);
        var q8 = (BlockQ8K*)NativeMemory.Alloc((nuint)Q8K.RowBytes(K));
        try
        {
            for (int t = 0; t < m; t++)
            {
                fixed (float* xp = x) Q8K.QuantizeRow(xp + t * K, q8, K);
                for (int row = 0; row < weight.RowCount; row++)
                {
                    byte* w = data + row * rowBytes;
                    float expected = weight.Type == GgmlType.Q4_K
                        ? VecDotQ4K.DotScalar((BlockQ4K*)w, q8, K)
                        : Q6K.DotScalar((BlockQ6K*)w, q8, K);
                    float actual = y[t * weight.RowCount + row];
                    float limit = 1e-3f * MathF.Max(1f, MathF.Abs(expected));
                    Assert.True(MathF.Abs(actual - expected) <= limit, $"{weight.Name} m={m} token {t} row {row}: {actual} vs {expected}");
                }
            }
        }
        finally
        {
            NativeMemory.Free(q8);
        }
    }

    static void WriteModel(string path, int seed)
    {
        var random = new Random(seed);
        GgufWriter.Write(path, new Dictionary<string, object> { ["general.architecture"] = "gemma3" },
        [
            new("q4", (uint)GgmlType.Q4_K, [K, 72], Q4(random, 72, max: false)),
            new("q6", (uint)GgmlType.Q6_K, [K, 80], Q6(random, 80, max: false)),
            new("q4.max", (uint)GgmlType.Q4_K, [K, 64], Q4(random, 64, max: true)),
            new("q4.odd", (uint)GgmlType.Q4_K, [K, 67], Q4(random, 67, max: false)),
            new("q6.max", (uint)GgmlType.Q6_K, [K, 64], Q6(random, 64, max: true)),
        ]);
    }

    static byte[] Q4(Random random, int rows, bool max)
    {
        byte[] data = new byte[rows * (K / Qk.SuperBlock) * sizeof(BlockQ4K)];
        random.NextBytes(data);
        if (max) data.AsSpan().Fill(0xFF);
        foreach (ref BlockQ4K block in MemoryMarshal.Cast<byte, BlockQ4K>(data))
        {
            block.D = HalfBits.FromSingle(0.001f + random.NextSingle() * 0.01f);
            block.Dmin = HalfBits.FromSingle(random.NextSingle() * 0.01f);
        }
        return data;
    }

    static byte[] Q6(Random random, int rows, bool max)
    {
        byte[] data = new byte[rows * (K / Qk.SuperBlock) * sizeof(BlockQ6K)];
        random.NextBytes(data);
        if (max) data.AsSpan().Fill(0xFF);
        foreach (ref BlockQ6K block in MemoryMarshal.Cast<byte, BlockQ6K>(data))
        {
            block.D = HalfBits.FromSingle(0.0001f + random.NextSingle() * 0.001f);
            for (int i = 0; max && i < 16; i++) block.Scales[i] = i % 3 == 0 ? (sbyte)-128 : (sbyte)127;
        }
        return data;
    }
}

/// <summary>The packed kernels share static activation buffers, so tests that use them run one at a time.</summary>
[CollectionDefinition(Name)]
public sealed class NativeKernelCollection
{
    public const string Name = "native kernels";
}
