using TranslateGemma.Gguf;
using TranslateGemma.Kernels;
using TranslateGemma.Tokenizer;

namespace TranslateGemma.Model;

/// <summary>Gemma 3 text decoder used by TranslateGemma 4B. Vision tensors are ignored.</summary>
internal sealed class Gemma3Model : IDisposable
{
    readonly GgufFile _file;
    readonly Gemma3Config _cfg;
    readonly GemmaTokenizer _tokenizer;
    readonly Layer[] _layers;
    readonly GgufTensor _embedding;
    readonly float[] _outputNorm;
    readonly int _maxContext;

    readonly float[] _hidden;
    readonly float[] _normed;
    readonly float[] _query;
    readonly float[] _key;
    readonly float[] _value;
    readonly float[] _attn;
    readonly float[] _attnOut;
    readonly float[] _gate;
    readonly float[] _up;
    readonly float[] _ffn;
    readonly float[] _scores;
    readonly float[] _logits;

    public GemmaTokenizer Tokenizer => _tokenizer;
    public Gemma3Config Config => _cfg;

    Gemma3Model(GgufFile file, Gemma3Config cfg, GemmaTokenizer tokenizer, int maxContext)
    {
        _file = file;
        _cfg = cfg;
        _tokenizer = tokenizer;
        _maxContext = maxContext;
        _embedding = file.Require("token_embd.weight");
        if (_embedding.RowsWidth != cfg.EmbeddingLength)
            throw new TranslateGemmaException("Embedding width does not match gemma3.embedding_length.");

        _outputNorm = new float[cfg.EmbeddingLength];
        QuantMatMul.LoadVector(file, file.Require("output_norm.weight"), _outputNorm);

        _layers = new Layer[cfg.BlockCount];
        for (int i = 0; i < cfg.BlockCount; i++)
            _layers[i] = Layer.Load(file, cfg, i, maxContext);

        _hidden = new float[cfg.EmbeddingLength];
        _normed = new float[cfg.EmbeddingLength];
        _query = new float[cfg.QueryWidth];
        _key = new float[cfg.KvWidth];
        _value = new float[cfg.KvWidth];
        _attn = new float[cfg.QueryWidth];
        _attnOut = new float[cfg.EmbeddingLength];
        _gate = new float[cfg.FeedForwardLength];
        _up = new float[cfg.FeedForwardLength];
        _ffn = new float[cfg.EmbeddingLength];
        _scores = new float[maxContext];
        _logits = new float[cfg.VocabSize];
    }

    public static Gemma3Model Load(string path, int maxContext)
    {
        GgufFile file = GgufFile.Open(path);
        try
        {
            GemmaTokenizer tokenizer = GemmaTokenizer.Load(file);
            Gemma3Config cfg = Gemma3Config.FromGguf(file, tokenizer.VocabSize);
            if (maxContext < 8) maxContext = 8;
            if (maxContext > 8192) maxContext = 8192;
            return new Gemma3Model(file, cfg, tokenizer, maxContext);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    public void ResetCache()
    {
        foreach (Layer layer in _layers) layer.Length = 0;
    }

    /// <summary>Runs the prompt and returns greedy generated token ids, excluding the prompt.</summary>
    public List<int> Generate(IReadOnlyList<int> prompt, int maxNewTokens, CancellationToken cancellationToken)
    {
        if (prompt.Count == 0) throw new TranslateGemmaException("Prompt is empty.");
        if (prompt.Count + maxNewTokens > _maxContext)
            throw new TranslateGemmaException($"Prompt plus generation exceeds the context limit of {_maxContext} tokens.");

        ResetCache();
        for (int i = 0; i < prompt.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Forward(prompt[i], i, computeLogits: i == prompt.Count - 1);
        }

        var generated = new List<int>();
        int position = prompt.Count;
        for (int n = 0; n < maxNewTokens; n++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int next = SimdOps.ArgMax(_logits);
            if (_tokenizer.IsEndOfGeneration(next)) break;
            generated.Add(next);
            if (n + 1 == maxNewTokens) break;
            Forward(next, position, computeLogits: true);
            position++;
        }
        return generated;
    }

    void Forward(int token, int position, bool computeLogits)
    {
        QuantMatMul.Embed(_file, _embedding, token, _hidden);
        SimdOps.Scale(_hidden, _cfg.EmbedScale);

        for (int layerIndex = 0; layerIndex < _layers.Length; layerIndex++)
        {
            Layer layer = _layers[layerIndex];
            SimdOps.RmsNorm(_hidden, layer.AttnNorm, _normed, _cfg.RmsEps);

            QuantMatMul.Mul(_file, layer.Q, _normed, 1, _query);
            QuantMatMul.Mul(_file, layer.K, _normed, 1, _key);
            QuantMatMul.Mul(_file, layer.V, _normed, 1, _value);

            ApplyHeadNormAndRope(_query, layer.QNorm, _cfg.HeadCount, position, layer.Sliding);
            ApplyHeadNormAndRope(_key, layer.KNorm, _cfg.HeadCountKv, position, layer.Sliding);
            SimdOps.Scale(_query, _cfg.AttentionScale);

            layer.Store(position, _key, _value);
            Attend(layer, position);

            QuantMatMul.Mul(_file, layer.O, _attn, 1, _attnOut);
            SimdOps.RmsNorm(_attnOut, layer.AttnPostNorm, _normed, _cfg.RmsEps);
            SimdOps.Add(_hidden, _normed);

            SimdOps.RmsNorm(_hidden, layer.FfnNorm, _normed, _cfg.RmsEps);
            QuantMatMul.Mul(_file, layer.Gate, _normed, 1, _gate);
            QuantMatMul.Mul(_file, layer.Up, _normed, 1, _up);
            SimdOps.GeluTanhMul(_gate, _up);
            QuantMatMul.Mul(_file, layer.Down, _gate, 1, _ffn);
            SimdOps.RmsNorm(_ffn, layer.FfnPostNorm, _normed, _cfg.RmsEps);
            SimdOps.Add(_hidden, _normed);
        }

        if (!computeLogits) return;
        SimdOps.RmsNorm(_hidden, _outputNorm, _normed, _cfg.RmsEps);
        QuantMatMul.Mul(_file, _embedding, _normed, 1, _logits);
    }

    void ApplyHeadNormAndRope(Span<float> states, float[] norm, int heads, int position, bool sliding)
    {
        int dim = _cfg.KeyLength;
        Span<float> tmp = stackalloc float[dim];
        float baseFreq = sliding ? _cfg.RopeBaseSwa : _cfg.RopeBase;
        float scale = sliding ? _cfg.RopeScaleSwa : _cfg.RopeScale;
        for (int h = 0; h < heads; h++)
        {
            Span<float> head = states.Slice(h * dim, dim);
            SimdOps.RmsNorm(head, norm, tmp, _cfg.RmsEps);
            tmp.CopyTo(head);
            ApplyRope(head, position, baseFreq, scale);
        }
    }

    static void ApplyRope(Span<float> head, int position, float freqBase, float freqScale)
    {
        int dim = head.Length;
        int half = dim / 2;
        for (int i = 0; i < half; i++)
        {
            float freq = freqScale * position / MathF.Pow(freqBase, (2f * i) / dim);
            float cos = MathF.Cos(freq);
            float sin = MathF.Sin(freq);
            float x1 = head[i];
            float x2 = head[i + half];
            head[i] = x1 * cos - x2 * sin;
            head[i + half] = x2 * cos + x1 * sin;
        }
    }

    void Attend(Layer layer, int position)
    {
        int dim = _cfg.KeyLength;
        int heads = _cfg.HeadCount;
        int kvHeads = _cfg.HeadCountKv;
        int group = heads / kvHeads;
        int windowStart = 0;
        if (layer.Sliding && _cfg.SlidingWindow > 0)
            windowStart = Math.Max(0, position - _cfg.SlidingWindow + 1);

        _attn.AsSpan().Clear();
        for (int h = 0; h < heads; h++)
        {
            int kv = h / group;
            ReadOnlySpan<float> q = _query.AsSpan(h * dim, dim);
            int count = position - windowStart + 1;
            for (int t = 0; t < count; t++)
            {
                int pos = windowStart + t;
                ReadOnlySpan<float> k = layer.KeyAt(pos, kv, dim);
                _scores[t] = SimdOps.Dot(q, k);
            }
            SimdOps.Softmax(_scores.AsSpan(0, count));
            Span<float> dst = _attn.AsSpan(h * dim, dim);
            for (int t = 0; t < count; t++)
            {
                int pos = windowStart + t;
                ReadOnlySpan<float> v = layer.ValueAt(pos, kv, dim);
                float w = _scores[t];
                for (int d = 0; d < dim; d++) dst[d] += w * v[d];
            }
        }
    }

    public void Dispose()
    {
        foreach (Layer layer in _layers) layer.Dispose();
        _file.Dispose();
    }

    sealed class Layer
    {
        public required GgufTensor Q, K, V, O, Gate, Up, Down;
        public required float[] AttnNorm, QNorm, KNorm, AttnPostNorm, FfnNorm, FfnPostNorm;
        public required float[] KeyCache, ValueCache;
        public required bool Sliding;
        public required int KvWidth;
        public int Length;

        public static Layer Load(GgufFile file, Gemma3Config cfg, int index, int maxContext)
        {
            string p = $"blk.{index}.";
            var layer = new Layer
            {
                Q = file.Require(p + "attn_q.weight"),
                K = file.Require(p + "attn_k.weight"),
                V = file.Require(p + "attn_v.weight"),
                O = file.Require(p + "attn_output.weight"),
                Gate = file.Require(p + "ffn_gate.weight"),
                Up = file.Require(p + "ffn_up.weight"),
                Down = file.Require(p + "ffn_down.weight"),
                AttnNorm = LoadNorm(file, p + "attn_norm.weight", cfg.EmbeddingLength),
                QNorm = LoadNorm(file, p + "attn_q_norm.weight", cfg.KeyLength),
                KNorm = LoadNorm(file, p + "attn_k_norm.weight", cfg.KeyLength),
                AttnPostNorm = LoadNorm(file, p + "post_attention_norm.weight", cfg.EmbeddingLength),
                FfnNorm = LoadNorm(file, p + "ffn_norm.weight", cfg.EmbeddingLength),
                FfnPostNorm = LoadNorm(file, p + "post_ffw_norm.weight", cfg.EmbeddingLength),
                KeyCache = new float[maxContext * cfg.KvWidth],
                ValueCache = new float[maxContext * cfg.KvWidth],
                Sliding = cfg.IsSliding(index),
                KvWidth = cfg.KvWidth,
            };
            CheckShape(layer.Q, cfg.EmbeddingLength, cfg.QueryWidth);
            CheckShape(layer.K, cfg.EmbeddingLength, cfg.KvWidth);
            CheckShape(layer.V, cfg.EmbeddingLength, cfg.KvWidth);
            CheckShape(layer.O, cfg.QueryWidth, cfg.EmbeddingLength);
            CheckShape(layer.Gate, cfg.EmbeddingLength, cfg.FeedForwardLength);
            CheckShape(layer.Up, cfg.EmbeddingLength, cfg.FeedForwardLength);
            CheckShape(layer.Down, cfg.FeedForwardLength, cfg.EmbeddingLength);
            return layer;
        }

        public void Store(int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
        {
            key.CopyTo(KeyCache.AsSpan(position * KvWidth, KvWidth));
            value.CopyTo(ValueCache.AsSpan(position * KvWidth, KvWidth));
            Length = position + 1;
        }

        public ReadOnlySpan<float> KeyAt(int position, int kvHead, int dim)
            => KeyCache.AsSpan(position * KvWidth + kvHead * dim, dim);

        public ReadOnlySpan<float> ValueAt(int position, int kvHead, int dim)
            => ValueCache.AsSpan(position * KvWidth + kvHead * dim, dim);

        public void Dispose() { }

        static float[] LoadNorm(GgufFile file, string name, int length)
        {
            var values = new float[length];
            QuantMatMul.LoadVector(file, file.Require(name), values);
            return values;
        }

        static void CheckShape(GgufTensor tensor, int k, int n)
        {
            if (tensor.RowsWidth != k || tensor.RowCount != n)
                throw new TranslateGemmaException($"Tensor {tensor.Name} has shape [{tensor.RowsWidth}, {tensor.RowCount}], expected [{k}, {n}].");
        }
    }
}
