using TranslateGemma.Gguf;
using TranslateGemma.Kernels;
using TranslateGemma.Kernels.Packed;
using TranslateGemma.Model;
using TranslateGemma.Tokenizer;

namespace TranslateGemma.Tests;

public class Utf8DeltaTests
{
    [Fact]
    public void Incomplete_Utf8_And_Trim_Match_The_Final_Decode()
    {
        // 早 is E6 97 A9. The three byte tokens must not emit a replacement character.
        string[] tokens =
        [
            "<pad>", "<eos>", "<bos>", "<unk>",
            "▁Hello", "<0xE6>", "<0x97>", "<0xA9>", "!", "▁",
        ];
        float[] scores = new float[tokens.Length];
        int[] types = [3, 3, 3, 3, 1, 6, 6, 6, 1, 1];
        GemmaTokenizer tokenizer = GemmaTokenizer.CreateForTests(tokens, scores, types);

        var delta = new Utf8Delta();
        var chunks = new List<string>();
        foreach (int id in (int[])[9, 4, 5, 6, 7, 8, 9])
        {
            string? piece = delta.Push(tokenizer, id);
            if (piece is not null)
            {
                Assert.DoesNotContain('\uFFFD', piece);
                chunks.Add(piece);
            }
        }
        string? tail = delta.Finish();
        if (tail is not null) chunks.Add(tail);

        string streamed = string.Concat(chunks);
        Assert.Equal(tokenizer.Decode([9, 4, 5, 6, 7, 8, 9], skipSpecial: true).Trim(), streamed);
        Assert.Equal("Hello早!", streamed);
        Assert.Contains(chunks, chunk => chunk.Contains('早'));
    }

    [Fact]
    public void Stable_Length_Holds_Back_A_Split_Character()
    {
        Assert.Equal(0, Utf8Delta.StableLength([0xE6]));
        Assert.Equal(0, Utf8Delta.StableLength([0xE6, 0x97]));
        Assert.Equal(3, Utf8Delta.StableLength([0xE6, 0x97, 0xA9]));
        Assert.Equal(1, Utf8Delta.StableLength([(byte)'A', 0xE6]));
    }
}

[Collection(NativeKernelCollection.Name)]
public sealed class MultiInstanceMatMulTests : IDisposable
{
    const int K = 3 * Qk.SuperBlock;
    readonly string _left = Path.Combine(Path.GetTempPath(), $"tg-left-{Guid.NewGuid():N}.gguf");
    readonly string _right = Path.Combine(Path.GetTempPath(), $"tg-right-{Guid.NewGuid():N}.gguf");

    public MultiInstanceMatMulTests()
    {
        Write(_left, 1);
        Write(_right, 2);
    }

    public void Dispose()
    {
        File.Delete(_left);
        File.Delete(_right);
    }

    [Fact]
    public void Concurrent_Models_Do_Not_Share_Scratch()
    {
        if (!Simd.UsePanels) return;
        using GgufFile left = GgufFile.Open(_left);
        using GgufFile right = GgufFile.Open(_right);
        float[] xLeft = Input(3);
        float[] xRight = Input(9);
        float[] expectLeft = Multiply(left, xLeft, new MatMulScratch());
        float[] expectRight = Multiply(right, xRight, new MatMulScratch());

        float[][] actualLeft = new float[8][];
        float[][] actualRight = new float[8][];
        Parallel.For(0, 8, i =>
        {
            var scratch = new MatMulScratch();
            try
            {
                actualLeft[i] = Multiply(left, xLeft, scratch);
                actualRight[i] = Multiply(right, xRight, scratch);
            }
            finally
            {
                scratch.Dispose();
            }
        });

        for (int i = 0; i < 8; i++)
        {
            Assert.Equal(expectLeft, actualLeft[i]);
            Assert.Equal(expectRight, actualRight[i]);
        }
    }

    static float[] Multiply(GgufFile file, float[] x, MatMulScratch scratch)
    {
        GgufTensor weight = file.Require("q4");
        float[] y = new float[4 * weight.RowCount];
        MatMulScratch? previous = MatMulScratch.Bind(scratch);
        try
        {
            unsafe
            {
                fixed (float* xp = x)
                fixed (float* yp = y)
                    Assert.True(PackedMatMul.TryMul(file, weight, xp, 4, yp));
            }
        }
        finally
        {
            MatMulScratch.Restore(previous);
        }
        return y;
    }

    static float[] Input(int seed)
    {
        var random = new Random(seed);
        float[] x = new float[4 * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 2 - 1);
        return x;
    }

    static void Write(string path, int seed)
    {
        var random = new Random(seed);
        GgufWriter.Write(path, new Dictionary<string, object> { ["general.architecture"] = "gemma3" },
        [
            new("q4", (uint)GgmlType.Q4_K, [K, 16], SyntheticWeights.Q4(random, K, 16)),
        ]);
    }
}

[Collection(NativeKernelCollection.Name)]
public sealed class PanelCacheTests : IDisposable
{
    readonly string _model = Path.Combine(Path.GetTempPath(), $"tg-cache-model-{Guid.NewGuid():N}.gguf");
    readonly string _cache = Path.Combine(Path.GetTempPath(), $"tg-cache-{Guid.NewGuid():N}.panels");

    public PanelCacheTests()
    {
        var random = new Random(4);
        const int k = 256;
        GgufWriter.Write(_model, new Dictionary<string, object> { ["general.architecture"] = "gemma3" },
        [
            new("q4", (uint)GgmlType.Q4_K, [k, 16], SyntheticWeights.Q4(random, k, 16)),
            new("q6", (uint)GgmlType.Q6_K, [k, 16], SyntheticWeights.Q6(random, k, 16)),
        ]);
    }

    public void Dispose()
    {
        File.Delete(_model);
        if (File.Exists(_cache)) File.Delete(_cache);
    }

    [Fact]
    public void Miss_Writes_A_Cache_And_Hit_Maps_The_Same_Panels()
    {
        if (!Simd.UsePanels) return;
        float[] first = PackAndMultiply(out int packed);
        Assert.True(packed > 0);
        Assert.True(File.Exists(_cache));

        int before = PackedMatMul.RepackCount;
        float[] second = PackAndMultiply(out int packedAgain);
        Assert.Equal(0, packedAgain);
        Assert.Equal(before, PackedMatMul.RepackCount);
        Assert.Equal(first, second);

        using GgufFile mapped = GgufFile.Open(_model);
        Assert.True(PanelCache.TryAttach(mapped, _cache));
        Assert.True(mapped.Require("q4").Panel!.Mapped);
        Assert.True(mapped.Require("q6").Panel!.Mapped);
    }

    [Fact]
    public void Corrupt_Truncated_And_Mismatched_Caches_Are_Rebuilt()
    {
        if (!Simd.UsePanels) return;
        PackAndMultiply(out _);
        byte[] good = File.ReadAllBytes(_cache);

        File.WriteAllBytes(_cache, good.AsSpan(0, Math.Min(16, good.Length)).ToArray());
        AssertRebuilds();

        File.WriteAllBytes(_cache, good);
        byte[] smashed = (byte[])good.Clone();
        smashed[0] ^= 0xFF;
        File.WriteAllBytes(_cache, smashed);
        AssertRebuilds();

        File.WriteAllBytes(_cache, good);
        // Layout kind sits after magic and version.
        good[8] ^= 0xFF;
        File.WriteAllBytes(_cache, good);
        AssertRebuilds();

        File.WriteAllBytes(_cache, good);
        good[8] ^= 0xFF;
        // Model length sits after magic, version, and layout kind.
        good[12] ^= 0xFF;
        File.WriteAllBytes(_cache, good);
        AssertRebuilds();
    }

    void AssertRebuilds()
    {
        using GgufFile file = GgufFile.Open(_model);
        Assert.False(PanelCache.TryAttach(file, _cache));
        PanelCache.Prepare(file, _cache);
        Assert.NotNull(file.Require("q4").Panel);
        Assert.True(new FileInfo(_cache).Length > 64);
        using GgufFile again = GgufFile.Open(_model);
        Assert.True(PanelCache.TryAttach(again, _cache));
    }

    float[] PackAndMultiply(out int packed)
    {
        int before = PackedMatMul.RepackCount;
        using GgufFile file = GgufFile.Open(_model);
        PanelCache.Prepare(file, _cache);
        packed = PackedMatMul.RepackCount - before;
        GgufTensor weight = file.Require("q4");
        float[] x = new float[weight.RowsWidth];
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.01f);
        float[] y = new float[weight.RowCount];
        unsafe
        {
            fixed (float* xp = x)
            fixed (float* yp = y)
                Assert.True(PackedMatMul.TryMul(file, weight, xp, 1, yp));
        }
        return y;
    }
}

[Collection(NativeKernelCollection.Name)]
public sealed class SlidingWindowCacheTests : IDisposable
{
    const int Vocab = 64;
    readonly string _path = Path.Combine(Path.GetTempPath(), $"tg-slide-{Guid.NewGuid():N}.gguf");

    public SlidingWindowCacheTests() => WriteTinyModel(_path);

    public void Dispose() => File.Delete(_path);

    [Fact]
    public void Wrapped_Sliding_Rows_Restore_From_The_Prompt_Snapshot()
    {
        using Gemma3Model full = Gemma3Model.Load(_path, 64);
        using Gemma3Model cached = Gemma3Model.Load(_path, 64, promptCacheEntries: 2);
        int[] first = Prompt(0, 1, 20);
        int[] second = Prompt(0, 2, 18);
        Assert.True(first.Length > full.Config.SlidingWindow);

        Assert.Equal(full.Generate(first, 6, default), cached.Generate(first, 6, default, 12));
        List<int> expected = full.Generate(second, 6, default);
        List<int> actual = cached.Generate(second, 6, default, 12);
        Assert.Equal(expected, actual);
        Assert.Equal(full.Logits.ToArray(), cached.Logits.ToArray());
        Assert.Equal(12, cached.ReusedPromptTokens);

        // A longer prompt wraps the ring again; the restored prefix must still match a full prefill.
        int[] third = Prompt(0, 3, 24);
        Assert.Equal(full.Generate(third, 4, default), cached.Generate(third, 4, default, 12));
        Assert.Equal(full.Logits.ToArray(), cached.Logits.ToArray());
    }

    [Fact]
    public void Two_Models_Generate_The_Same_Tokens_When_Called_Together()
    {
        using Gemma3Model left = Gemma3Model.Load(_path, 64);
        using Gemma3Model right = Gemma3Model.Load(_path, 64);
        int[] prompt = Prompt(0, 1, 20);
        List<int> expectLeft = left.Generate(prompt, 4, default);
        List<int> expectRight = right.Generate(prompt, 4, default);
        Assert.Equal(expectLeft, expectRight);

        List<int>? actualLeft = null;
        List<int>? actualRight = null;
        Parallel.Invoke(
            () => actualLeft = left.Generate(prompt, 4, default),
            () => actualRight = right.Generate(prompt, 4, default));
        Assert.Equal(expectLeft, actualLeft);
        Assert.Equal(expectRight, actualRight);
    }

    static int[] Prompt(int pair, int body, int length)
    {
        int[] prompt = new int[12 + length];
        for (int i = 0; i < 12; i++) prompt[i] = 4 + (i * 7 + (i > 1 ? pair * 5 : 0)) % (Vocab - 4);
        for (int i = 0; i < length; i++) prompt[12 + i] = 4 + (i * 11 + body * 13) % (Vocab - 4);
        return prompt;
    }

    static void WriteTinyModel(string path)
    {
        const int hidden = 256, ffn = 512, head = 256, heads = 2, layers = 6;
        var random = new Random(3);
        var tensors = new List<GgufWriter.TensorSpec>
        {
            new("token_embd.weight", (uint)GgmlType.Q6_K, [hidden, Vocab], SyntheticWeights.Q6(random, hidden, Vocab)),
            Norm("output_norm.weight", hidden),
        };
        for (int i = 0; i < layers; i++)
        {
            string p = $"blk.{i}.";
            tensors.Add(Q4(p + "attn_q.weight", hidden, heads * head));
            tensors.Add(Q4(p + "attn_k.weight", hidden, head));
            tensors.Add(new(p + "attn_v.weight", (uint)GgmlType.Q6_K, [hidden, head], SyntheticWeights.Q6(random, hidden, head)));
            tensors.Add(Q4(p + "attn_output.weight", heads * head, hidden));
            tensors.Add(Q4(p + "ffn_gate.weight", hidden, ffn));
            tensors.Add(Q4(p + "ffn_up.weight", hidden, ffn));
            tensors.Add(Q4(p + "ffn_down.weight", ffn, hidden));
            foreach (string name in (string[])["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"])
                tensors.Add(Norm(p + name + ".weight", hidden));
            tensors.Add(Norm(p + "attn_q_norm.weight", head));
            tensors.Add(Norm(p + "attn_k_norm.weight", head));
        }

        GgufWriter.Write(path, new Dictionary<string, object>
        {
            ["general.architecture"] = "gemma3",
            ["gemma3.block_count"] = layers,
            ["gemma3.embedding_length"] = hidden,
            ["gemma3.feed_forward_length"] = ffn,
            ["gemma3.attention.head_count"] = heads,
            ["gemma3.attention.head_count_kv"] = 1,
            ["gemma3.attention.key_length"] = head,
            ["gemma3.attention.sliding_window"] = 8,
            ["tokenizer.ggml.model"] = "llama",
            ["tokenizer.ggml.tokens"] = Enumerable.Range(0, Vocab).Select(i => $"t{i}").ToArray(),
            ["tokenizer.ggml.scores"] = new float[Vocab],
            ["tokenizer.ggml.token_type"] = Enumerable.Repeat(1, Vocab).ToArray(),
        }, tensors);

        GgufWriter.TensorSpec Q4(string name, int k, int n) =>
            new(name, (uint)GgmlType.Q4_K, [k, n], SyntheticWeights.Q4(random, k, n));

        static GgufWriter.TensorSpec Norm(string name, int n)
        {
            float[] ones = new float[n];
            Array.Fill(ones, 1f);
            byte[] data = new byte[n * sizeof(float)];
            Buffer.BlockCopy(ones, 0, data, 0, data.Length);
            return new(name, (uint)GgmlType.F32, [n], data);
        }
    }
}
