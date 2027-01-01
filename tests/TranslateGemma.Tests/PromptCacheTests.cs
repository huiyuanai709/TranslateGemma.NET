using TranslateGemma.Gguf;
using TranslateGemma.Model;

namespace TranslateGemma.Tests;

public class PromptCacheTests
{
    static int[] Tokens(int first, int length) => Enumerable.Range(first, length).ToArray();

    static void Store(PromptCache cache, int[] tokens, float tag)
    {
        Assert.True(cache.ShouldStore(tokens, tokens.Length));
        cache.Store(tokens, tokens.Length, [tag]);
    }

    [Fact]
    public void Live_Rows_Match_Up_To_The_First_Different_Token()
    {
        var cache = new PromptCache(2);
        cache.SetLive([1, 2, 3, 4, 5], 4);
        Assert.Equal(3, cache.Match([1, 2, 3, 9, 5], 5, out float[]? saved));
        Assert.Null(saved);
        Assert.Equal(4, cache.Match([1, 2, 3, 4, 5], 5, out _));
        Assert.Equal(2, cache.Match([1, 2, 3, 4, 5], 2, out _));
        Assert.Equal(0, cache.Match([7, 2, 3], 3, out _));
    }

    [Fact]
    public void Longest_Saved_Prefix_Wins_Over_Live_Rows()
    {
        var cache = new PromptCache(2);
        Store(cache, Tokens(0, 10), 1f);
        cache.SetLive(Tokens(0, 4), 4);
        Assert.Equal(10, cache.Match(Tokens(0, 20), 18, out float[]? saved));
        Assert.Equal([1f], saved!);
        cache.SetLive(Tokens(0, 12), 12);
        Assert.Equal(12, cache.Match(Tokens(0, 20), 18, out saved));
        Assert.Null(saved);
    }

    [Fact]
    public void Least_Recently_Used_Prefix_Is_Evicted()
    {
        var cache = new PromptCache(2);
        int[] a = Tokens(100, 10), b = Tokens(200, 10), c = Tokens(300, 10);
        Store(cache, a, 1f);
        Store(cache, b, 2f);
        cache.SetLive(a, a.Length);
        cache.Match(a, a.Length, out _);
        Store(cache, c, 3f);
        cache.SetLive([], 0);
        Assert.Equal(2, cache.Count);
        Assert.Equal(10, cache.Match(a, 10, out _));
        Assert.Equal(0, cache.Match(b, 10, out _));
        Assert.Equal(10, cache.Match(c, 10, out _));
    }

    [Fact]
    public void Short_Known_And_Disabled_Prefixes_Are_Not_Stored()
    {
        var cache = new PromptCache(1);
        Assert.False(cache.ShouldStore(Tokens(0, 20), 3));
        Assert.False(cache.ShouldStore(Tokens(0, 20), 21));
        Store(cache, Tokens(0, 10), 1f);
        Assert.False(cache.ShouldStore(Tokens(0, 20), 10));
        Assert.True(cache.ShouldStore(Tokens(0, 20), 11));

        var off = new PromptCache(0);
        off.SetLive(Tokens(0, 10), 10);
        Assert.False(off.ShouldStore(Tokens(0, 20), 10));
        Assert.Equal(0, off.Match(Tokens(0, 20), 18, out _));
    }
}

/// <summary>Cached-prefix generation must give the same bits as a full prefill.</summary>
[Collection(NativeKernelCollection.Name)]
public sealed class PrefixReuseTests : IDisposable
{
    const int Vocab = 64;
    const int Shared = 12;
    readonly string _path = Path.Combine(Path.GetTempPath(), $"tg-tiny-{Guid.NewGuid():N}.gguf");

    public PrefixReuseTests() => WriteTinyModel(_path);

    public void Dispose() => File.Delete(_path);

    [Fact]
    public void Cached_Prefixes_Reproduce_Full_Prefill_Exactly()
    {
        using Gemma3Model full = Gemma3Model.Load(_path, 96);
        using Gemma3Model cached = Gemma3Model.Load(_path, 96, promptCacheEntries: 2);
        // Three instruction prefixes against two entries: live rows, saved rows, eviction and misses.
        // Every pair shares two tokens, and the last two prompt tokens are always evaluated.
        // These prompts are longer than the tiny model's sliding window, so a repeated prompt
        // restores the saved instruction prefix instead of the live rows generation already overwrote.
        (int Pair, int Body, int Length, int Reused)[] calls =
        [
            (0, 1, 5, 0), (0, 2, 1, Shared - 1), (1, 1, 9, 2), (0, 3, 20, Shared), (2, 1, 2, 2),
            (1, 2, 3, 2), (1, 2, 3, Shared), (0, 1, 5, 2), (2, 4, 30, 2),
        ];
        foreach (var (pair, body, length, reused) in calls)
        {
            int[] prompt = Prompt(pair, body, length);
            List<int> expected = full.Generate(prompt, 6, default);
            List<int> actual = cached.Generate(prompt, 6, default, Shared);
            Assert.Equal(0, full.ReusedPromptTokens);
            Assert.Equal(expected, actual);
            Assert.Equal(full.Logits.ToArray(), cached.Logits.ToArray());
            Assert.Equal(reused, cached.ReusedPromptTokens);
        }
        Assert.True(full.Logits.ToArray().Distinct().Count() > Vocab / 2);
    }

    [Fact]
    public void A_Cancelled_Prefill_Does_Not_Poison_The_Cache()
    {
        using Gemma3Model full = Gemma3Model.Load(_path, 96);
        using Gemma3Model cached = Gemma3Model.Load(_path, 96, promptCacheEntries: 2);
        cached.Generate(Prompt(0, 1, 8), 2, default, Shared);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => cached.Generate(Prompt(0, 2, 8), 2, cancelled.Token, Shared));

        foreach (int body in (int[])[2, 1])
        {
            int[] prompt = Prompt(0, body, 8);
            Assert.Equal(full.Generate(prompt, 6, default), cached.Generate(prompt, 6, default, Shared));
            Assert.Equal(full.Logits.ToArray(), cached.Logits.ToArray());
            Assert.Equal(Shared, cached.ReusedPromptTokens);
        }
    }

    static int[] Prompt(int pair, int body, int length)
    {
        int[] prompt = new int[Shared + length];
        for (int i = 0; i < Shared; i++) prompt[i] = 4 + (i * 7 + (i > 1 ? pair * 5 : 0)) % (Vocab - 4);
        for (int i = 0; i < length; i++) prompt[Shared + i] = 4 + (i * 11 + body * 13) % (Vocab - 4);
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
