using TranslateGemma.Gguf;

namespace TranslateGemma.Model;

internal sealed class Gemma3Config
{
    public int BlockCount { get; init; }
    public int EmbeddingLength { get; init; }
    public int FeedForwardLength { get; init; }
    public int HeadCount { get; init; }
    public int HeadCountKv { get; init; }
    public int KeyLength { get; init; }
    public int ValueLength { get; init; }
    public int VocabSize { get; init; }
    public int SlidingWindow { get; init; }
    public int SlidingPattern { get; init; }
    public float RmsEps { get; init; }
    public float RopeBase { get; init; }
    public float RopeBaseSwa { get; init; }
    public float RopeScale { get; init; }
    public float RopeScaleSwa { get; init; }
    public float AttentionScale { get; init; }
    public float EmbedScale { get; init; }

    public int QueryWidth => HeadCount * KeyLength;
    public int KvWidth => HeadCountKv * KeyLength;

    public bool IsSliding(int layer) => SlidingWindow > 0 && ((layer + 1) % SlidingPattern) != 0;

    public static Gemma3Config FromGguf(GgufFile file, int vocabSize)
    {
        string arch = file.GetString("general.architecture");
        if (arch != "gemma3")
            throw new TranslateGemmaException($"Expected a gemma3 GGUF, found architecture '{arch}'.");

        int heads = file.GetInt("gemma3.attention.head_count", 8);
        int keyLength = file.GetInt("gemma3.attention.key_length", 256);
        int embedding = file.GetInt("gemma3.embedding_length", 2560);
        float ropeScaleFactor = file.GetFloat("gemma3.rope.scaling.factor", 1f);
        string ropeScaleType = file.GetString("gemma3.rope.scaling.type");
        float ropeScale = ropeScaleType == "linear" && ropeScaleFactor != 0 ? 1f / ropeScaleFactor : 1f;

        return new Gemma3Config
        {
            BlockCount = file.GetInt("gemma3.block_count", 34),
            EmbeddingLength = embedding,
            FeedForwardLength = file.GetInt("gemma3.feed_forward_length", 10240),
            HeadCount = heads,
            HeadCountKv = file.GetInt("gemma3.attention.head_count_kv", 4),
            KeyLength = keyLength,
            ValueLength = file.GetInt("gemma3.attention.value_length", keyLength),
            VocabSize = vocabSize,
            SlidingWindow = file.GetInt("gemma3.attention.sliding_window", 1024),
            SlidingPattern = file.GetInt("gemma3.attention.sliding_window_pattern", 6),
            RmsEps = file.GetFloat("gemma3.attention.layer_norm_rms_epsilon", 1e-6f),
            RopeBase = file.GetFloat("gemma3.rope.freq_base", 1_000_000f),
            RopeBaseSwa = file.GetFloat("gemma3.rope.freq_base_swa", 10_000f),
            RopeScale = ropeScale,
            RopeScaleSwa = 1f,
            AttentionScale = 1f / MathF.Sqrt(keyLength),
            EmbedScale = MathF.Sqrt(embedding),
        };
    }
}
