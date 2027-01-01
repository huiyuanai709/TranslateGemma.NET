using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using TranslateGemma.Gguf;
using TranslateGemma.Kernels;
using TranslateGemma.Kernels.Packed;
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

    float[] _hiddenBatch = [];
    float[] _normBatch = [];
    float[] _queryBatch = [];
    float[] _keyBatch = [];
    float[] _valueBatch = [];
    float[] _attnBatch = [];
    float[] _attnOutBatch = [];
    float[] _gateBatch = [];
    float[] _upBatch = [];
    float[] _ffnBatch = [];
    int _batchRows;
    readonly float[] _ropeCosSwa;
    readonly float[] _ropeSinSwa;
    readonly float[] _ropeCosFull;
    readonly float[] _ropeSinFull;
    readonly float[][] _attendScores;
    readonly PromptCache _promptCache;
    readonly MatMulScratch _scratch;

    public GemmaTokenizer Tokenizer => _tokenizer;
    public Gemma3Config Config => _cfg;

    Gemma3Model(GgufFile file, Gemma3Config cfg, GemmaTokenizer tokenizer, int maxContext, int promptCacheEntries)
    {
        _file = file;
        _cfg = cfg;
        _tokenizer = tokenizer;
        _maxContext = maxContext;
        _promptCache = new PromptCache(promptCacheEntries);
        _scratch = new MatMulScratch();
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

        int half = cfg.KeyLength / 2;
        _ropeCosSwa = new float[maxContext * half];
        _ropeSinSwa = new float[maxContext * half];
        _ropeCosFull = new float[maxContext * half];
        _ropeSinFull = new float[maxContext * half];
        FillRope(_ropeCosSwa, _ropeSinSwa, maxContext, cfg.KeyLength, cfg.RopeBaseSwa, cfg.RopeScaleSwa);
        FillRope(_ropeCosFull, _ropeSinFull, maxContext, cfg.KeyLength, cfg.RopeBase, cfg.RopeScale);
        _attendScores = new float[RowWorkers.Count][];
        for (int i = 0; i < _attendScores.Length; i++)
            _attendScores[i] = new float[maxContext];
    }

    static void FillRope(float[] cos, float[] sin, int maxContext, int dim, float freqBase, float freqScale)
    {
        int half = dim / 2;
        for (int position = 0; position < maxContext; position++)
        {
            int row = position * half;
            for (int i = 0; i < half; i++)
            {
                float freq = freqScale * position / MathF.Pow(freqBase, (2f * i) / dim);
                cos[row + i] = MathF.Cos(freq);
                sin[row + i] = MathF.Sin(freq);
            }
        }
    }

    public static Gemma3Model Load(string path, int maxContext, int promptCacheEntries = 0, string? panelCachePath = null)
    {
        GgufFile file = GgufFile.Open(path);
        try
        {
            GemmaTokenizer tokenizer = GemmaTokenizer.Load(file);
            Gemma3Config cfg = Gemma3Config.FromGguf(file, tokenizer.VocabSize);
            if (maxContext < 8) maxContext = 8;
            if (maxContext > 8192) maxContext = 8192;
            if (!string.IsNullOrWhiteSpace(panelCachePath))
                PackedMatMul.PrepareCache(file, panelCachePath);
            return new Gemma3Model(file, cfg, tokenizer, maxContext, promptCacheEntries);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>Prompt tokens of the last <see cref="Generate"/> call that came from the prompt cache.</summary>
    public int ReusedPromptTokens { get; private set; }

    public void ClearPromptCache() => _promptCache.Clear();

    /// <summary>Logits of the last evaluated token.</summary>
    internal ReadOnlySpan<float> Logits => _logits;

    /// <summary>Runs the prompt and returns greedy generated token ids, excluding the prompt.</summary>
    /// <param name="prompt">Prompt token ids.</param>
    /// <param name="maxNewTokens">Maximum generated tokens.</param>
    /// <param name="cancellationToken">Checked between layers and tokens.</param>
    /// <param name="sharedPrefix">Leading prompt tokens that later prompts are likely to repeat; their K/V rows are kept.</param>
    public List<int> Generate(IReadOnlyList<int> prompt, int maxNewTokens, CancellationToken cancellationToken, int sharedPrefix = 0)
    {
        if (prompt.Count == 0) throw new TranslateGemmaException("Prompt is empty.");
        if (prompt.Count + maxNewTokens > _maxContext)
            throw new TranslateGemmaException($"Prompt plus generation exceeds the context limit of {_maxContext} tokens.");

        int reused = PreparePrompt(prompt, sharedPrefix, cancellationToken);
        ReusedPromptTokens = reused;

        var generated = new List<int>();
        foreach (int next in DecodeTokens(prompt.Count, maxNewTokens, cancellationToken))
            generated.Add(next);
        return generated;
    }

    /// <summary>Same greedy tokens as <see cref="Generate"/>, yielded as they are chosen.</summary>
    public IEnumerable<int> GenerateStream(IReadOnlyList<int> prompt, int maxNewTokens, CancellationToken cancellationToken, int sharedPrefix = 0)
    {
        if (prompt.Count == 0) throw new TranslateGemmaException("Prompt is empty.");
        if (prompt.Count + maxNewTokens > _maxContext)
            throw new TranslateGemmaException($"Prompt plus generation exceeds the context limit of {_maxContext} tokens.");

        int reused = PreparePrompt(prompt, sharedPrefix, cancellationToken);
        ReusedPromptTokens = reused;

        foreach (int next in DecodeTokens(prompt.Count, maxNewTokens, cancellationToken))
            yield return next;
    }

    int PreparePrompt(IReadOnlyList<int> prompt, int sharedPrefix, CancellationToken cancellationToken)
    {
        int reused = RestorePrefix(prompt, out float[]? restored, out int restoredTokens);
        float[]? snapshot = null;
        if (_promptCache.ShouldStore(prompt, sharedPrefix))
        {
            snapshot = GC.AllocateUninitializedArray<float>(2 * _layers.Length * sharedPrefix * _cfg.KvWidth);
            if (restored is not null)
                CopySnapshotPrefix(restored, restoredTokens, snapshot, sharedPrefix, reused);
            else if (reused > 0)
                CopyLivePrefix(snapshot, sharedPrefix, reused);
        }

        try
        {
            Prefill(prompt, reused, cancellationToken, snapshot, sharedPrefix);
        }
        catch (OperationCanceledException)
        {
            _promptCache.DropLive();
            throw;
        }

        _promptCache.SetLive(prompt, prompt.Count);
        if (_cfg.SlidingWindow > 0 && prompt.Count > _cfg.SlidingWindow)
            _promptCache.DropLive();
        if (snapshot is not null)
            _promptCache.Store(prompt, sharedPrefix, snapshot);
        return reused;
    }

    IEnumerable<int> DecodeTokens(int position, int maxNewTokens, CancellationToken cancellationToken)
    {
        try
        {
            for (int n = 0; n < maxNewTokens; n++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int next = SimdOps.ArgMax(_logits);
                if (_tokenizer.IsEndOfGeneration(next)) break;
                yield return next;
                if (n + 1 == maxNewTokens) break;
                Forward(next, position, computeLogits: true);
                position++;
            }
        }
        finally
        {
            // A sliding ring keeps only the last window. Once generation walks past it, the
            // earliest prompt rows are gone and the next call must restore them from a snapshot.
            if (_cfg.SlidingWindow > 0 && position > _cfg.SlidingWindow)
                _promptCache.DropLive();
        }
    }

    /// <summary>
    /// Puts the longest cached prefix of <paramref name="prompt"/> in the K/V cache and returns its length.
    /// Only rows written by prefill are reused, because decode can round the same token differently.
    /// </summary>
    int RestorePrefix(IReadOnlyList<int> prompt, out float[]? saved, out int stored)
    {
        // A one-token prefill takes the decode kernels on some CPUs, so at least two tokens stay.
        int limit = prompt.Count - 2;
        int length = _promptCache.Match(prompt, limit, out saved, out stored);
        if (saved is not null)
            RestoreCache(saved, stored, length);
        // Later rows are about to be overwritten, and a cancelled prefill leaves them half done.
        _promptCache.SetLive(prompt, length);
        return length;
    }

    void RestoreCache(float[] saved, int stored, int tokens)
    {
        int width = _cfg.KvWidth;
        for (int i = 0; i < _layers.Length; i++)
        {
            Layer layer = _layers[i];
            int keyBase = (2 * i) * stored * width;
            int valueBase = (2 * i + 1) * stored * width;
            for (int p = 0; p < tokens; p++)
            {
                layer.WriteKey(p, saved.AsSpan(keyBase + p * width, width));
                layer.WriteValue(p, saved.AsSpan(valueBase + p * width, width));
            }
        }
    }

    void CopySnapshotPrefix(float[] source, int stored, float[] destination, int destinationTokens, int count)
    {
        int width = _cfg.KvWidth;
        for (int i = 0; i < _layers.Length; i++)
        {
            source.AsSpan((2 * i) * stored * width, count * width)
                .CopyTo(destination.AsSpan((2 * i) * destinationTokens * width, count * width));
            source.AsSpan((2 * i + 1) * stored * width, count * width)
                .CopyTo(destination.AsSpan((2 * i + 1) * destinationTokens * width, count * width));
        }
    }

    void CopyLivePrefix(float[] destination, int destinationTokens, int count)
    {
        int width = _cfg.KvWidth;
        for (int i = 0; i < _layers.Length; i++)
        {
            Layer layer = _layers[i];
            for (int p = 0; p < count; p++)
            {
                layer.CopyKey(p, destination.AsSpan(((2 * i) * destinationTokens + p) * width, width));
                layer.CopyValue(p, destination.AsSpan(((2 * i + 1) * destinationTokens + p) * width, width));
            }
        }
    }

    void CapturePrefixRow(float[] snapshot, int snapshotTokens, int layerIndex, int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        int width = _cfg.KvWidth;
        key.CopyTo(snapshot.AsSpan(((2 * layerIndex) * snapshotTokens + position) * width, width));
        value.CopyTo(snapshot.AsSpan(((2 * layerIndex + 1) * snapshotTokens + position) * width, width));
    }

    /// <summary>Evaluates prompt tokens from <paramref name="start"/> on; batch row i is position start + i.</summary>
    void Prefill(IReadOnlyList<int> prompt, int start, CancellationToken cancellationToken, float[]? snapshot, int snapshotTokens)
    {
        MatMulScratch? previous = MatMulScratch.Bind(_scratch);
        try
        {
            PrefillCore(prompt, start, cancellationToken, snapshot, snapshotTokens);
        }
        finally
        {
            MatMulScratch.Restore(previous);
        }
    }

    void PrefillCore(IReadOnlyList<int> prompt, int start, CancellationToken cancellationToken, float[]? snapshot, int snapshotTokens)
    {
        int m = prompt.Count - start;
        EnsureBatch(m);
        int hidden = _cfg.EmbeddingLength;
        for (int i = 0; i < m; i++)
        {
            QuantMatMul.Embed(_file, _embedding, prompt[start + i], _hiddenBatch.AsSpan(i * hidden, hidden));
            SimdOps.Scale(_hiddenBatch.AsSpan(i * hidden, hidden), _cfg.EmbedScale);
        }

        for (int layerIndex = 0; layerIndex < _layers.Length; layerIndex++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Layer layer = _layers[layerIndex];
            ParallelTokens(m, i =>
                SimdOps.RmsNorm(_hiddenBatch.AsSpan(i * hidden, hidden), layer.AttnNorm, _normBatch.AsSpan(i * hidden, hidden), _cfg.RmsEps));

            QuantMatMul.MulShared(_file, _normBatch, m, layer.Q, _queryBatch, layer.K, _keyBatch, layer.V, _valueBatch);

            if (layer.Sliding && start + m > layer.CacheRows)
            {
                // The ring holds one window. A later token would overwrite a row an earlier
                // token still needs, so each sliding position is stored and attended in order.
                for (int i = 0; i < m; i++)
                {
                    ApplyHeadNormAndRope(_queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), layer.QNorm, _cfg.HeadCount, start + i, sliding: true);
                    ApplyHeadNormAndRope(_keyBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth), layer.KNorm, _cfg.HeadCountKv, start + i, sliding: true);
                    SimdOps.Scale(_queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _cfg.AttentionScale);
                    layer.Store(start + i, _keyBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth), _valueBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth));
                    if (snapshot is not null && start + i < snapshotTokens)
                        CapturePrefixRow(snapshot, snapshotTokens, layerIndex, start + i, _keyBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth), _valueBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth));
                    Attend(layer, start + i, _queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _attnBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _scores);
                }
            }
            else
            {
                ParallelTokens(m, i =>
                {
                    ApplyHeadNormAndRope(_queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), layer.QNorm, _cfg.HeadCount, start + i, layer.Sliding);
                    ApplyHeadNormAndRope(_keyBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth), layer.KNorm, _cfg.HeadCountKv, start + i, layer.Sliding);
                    SimdOps.Scale(_queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _cfg.AttentionScale);
                    layer.Store(start + i, _keyBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth), _valueBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth));
                    if (snapshot is not null && start + i < snapshotTokens)
                        CapturePrefixRow(snapshot, snapshotTokens, layerIndex, start + i, _keyBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth), _valueBatch.AsSpan(i * _cfg.KvWidth, _cfg.KvWidth));
                });

                AttendBatch(layer, start, m);
            }

            QuantMatMul.Mul(_file, layer.O, _attnBatch, m, _attnOutBatch);
            ParallelTokens(m, i =>
            {
                SimdOps.RmsNorm(_attnOutBatch.AsSpan(i * hidden, hidden), layer.AttnPostNorm, _normBatch.AsSpan(i * hidden, hidden), _cfg.RmsEps);
                SimdOps.Add(_hiddenBatch.AsSpan(i * hidden, hidden), _normBatch.AsSpan(i * hidden, hidden));
                SimdOps.RmsNorm(_hiddenBatch.AsSpan(i * hidden, hidden), layer.FfnNorm, _normBatch.AsSpan(i * hidden, hidden), _cfg.RmsEps);
            });

            QuantMatMul.MulShared(_file, _normBatch, m, layer.Gate, _gateBatch, layer.Up, _upBatch);
            ParallelTokens(m, i =>
                SimdOps.GeluTanhMul(_gateBatch.AsSpan(i * _cfg.FeedForwardLength, _cfg.FeedForwardLength), _upBatch.AsSpan(i * _cfg.FeedForwardLength, _cfg.FeedForwardLength)));
            QuantMatMul.Mul(_file, layer.Down, _gateBatch, m, _ffnBatch);
            ParallelTokens(m, i =>
            {
                SimdOps.RmsNorm(_ffnBatch.AsSpan(i * hidden, hidden), layer.FfnPostNorm, _normBatch.AsSpan(i * hidden, hidden), _cfg.RmsEps);
                SimdOps.Add(_hiddenBatch.AsSpan(i * hidden, hidden), _normBatch.AsSpan(i * hidden, hidden));
            });
        }

        _hiddenBatch.AsSpan((m - 1) * hidden, hidden).CopyTo(_hidden);
        SimdOps.RmsNorm(_hidden, _outputNorm, _normed, _cfg.RmsEps);
        QuantMatMul.Mul(_file, _embedding, _normed, 1, _logits);
        // Packing walks the GGUF in layer order, and a later tensor can fault an earlier
        // discarded range back in. Sweep again once every panel for this prefill exists.
        PackedMatMul.ReleaseUnusedSourcePages(_file);
    }

    void EnsureBatch(int rows)
    {
        if (rows <= _batchRows) return;
        if (rows > _maxContext) rows = _maxContext;
        _hiddenBatch = new float[rows * _cfg.EmbeddingLength];
        _normBatch = new float[rows * _cfg.EmbeddingLength];
        _queryBatch = new float[rows * _cfg.QueryWidth];
        _keyBatch = new float[rows * _cfg.KvWidth];
        _valueBatch = new float[rows * _cfg.KvWidth];
        _attnBatch = new float[rows * _cfg.QueryWidth];
        _attnOutBatch = new float[rows * _cfg.EmbeddingLength];
        _gateBatch = new float[rows * _cfg.FeedForwardLength];
        _upBatch = new float[rows * _cfg.FeedForwardLength];
        _ffnBatch = new float[rows * _cfg.EmbeddingLength];
        _batchRows = rows;
    }

    void Forward(int token, int position, bool computeLogits)
    {
        MatMulScratch? previous = MatMulScratch.Bind(_scratch);
        try
        {
            ForwardCore(token, position, computeLogits);
        }
        finally
        {
            MatMulScratch.Restore(previous);
        }
    }

    void ForwardCore(int token, int position, bool computeLogits)
    {
        QuantMatMul.Embed(_file, _embedding, token, _hidden);
        SimdOps.Scale(_hidden, _cfg.EmbedScale);

        for (int layerIndex = 0; layerIndex < _layers.Length; layerIndex++)
        {
            Layer layer = _layers[layerIndex];
            SimdOps.RmsNorm(_hidden, layer.AttnNorm, _normed, _cfg.RmsEps);

            QuantMatMul.MulShared(_file, _normed, 1, layer.Q, _query, layer.K, _key, layer.V, _value);

            ApplyHeadNormAndRope(_query, layer.QNorm, _cfg.HeadCount, position, layer.Sliding);
            ApplyHeadNormAndRope(_key, layer.KNorm, _cfg.HeadCountKv, position, layer.Sliding);
            SimdOps.Scale(_query, _cfg.AttentionScale);

            layer.Store(position, _key, _value);
            Attend(layer, position, _query, _attn, _scores);

            QuantMatMul.Mul(_file, layer.O, _attn, 1, _attnOut);
            SimdOps.RmsNorm(_attnOut, layer.AttnPostNorm, _normed, _cfg.RmsEps);
            SimdOps.Add(_hidden, _normed);

            SimdOps.RmsNorm(_hidden, layer.FfnNorm, _normed, _cfg.RmsEps);
            QuantMatMul.MulShared(_file, _normed, 1, layer.Gate, _gate, layer.Up, _up);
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
        float[] cosTable = sliding ? _ropeCosSwa : _ropeCosFull;
        float[] sinTable = sliding ? _ropeSinSwa : _ropeSinFull;
        int half = dim / 2;
        int row = position * half;
        for (int h = 0; h < heads; h++)
        {
            Span<float> head = states.Slice(h * dim, dim);
            SimdOps.RmsNorm(head, norm, tmp, _cfg.RmsEps);
            tmp.CopyTo(head);
            ApplyRope(head, cosTable, sinTable, row, half);
        }
    }

    static void ApplyRope(Span<float> head, float[] cosTable, float[] sinTable, int row, int half)
    {
        int i = 0;
        if (Avx.IsSupported && half >= 8)
        {
            ref float href = ref MemoryMarshal.GetReference(head);
            ref float cref = ref cosTable[row];
            ref float sref = ref sinTable[row];
            for (; i <= half - 8; i += 8)
            {
                Vector256<float> x1 = Vector256.LoadUnsafe(ref href, (nuint)i);
                Vector256<float> x2 = Vector256.LoadUnsafe(ref href, (nuint)(i + half));
                Vector256<float> cos = Vector256.LoadUnsafe(ref cref, (nuint)i);
                Vector256<float> sin = Vector256.LoadUnsafe(ref sref, (nuint)i);
                Vector256<float> y1 = Avx.Subtract(Avx.Multiply(x1, cos), Avx.Multiply(x2, sin));
                Vector256<float> y2 = Avx.Add(Avx.Multiply(x2, cos), Avx.Multiply(x1, sin));
                y1.StoreUnsafe(ref href, (nuint)i);
                y2.StoreUnsafe(ref href, (nuint)(i + half));
            }
        }

        for (; i < half; i++)
        {
            float cos = cosTable[row + i];
            float sin = sinTable[row + i];
            float x1 = head[i];
            float x2 = head[i + half];
            head[i] = x1 * cos - x2 * sin;
            head[i + half] = x2 * cos + x1 * sin;
        }
    }

    static void ParallelTokens(int tokens, Action<int> body)
    {
        int workers = tokens >= 8 ? Math.Min(RowWorkers.Count, tokens) : 1;
        if (workers <= 1)
        {
            for (int i = 0; i < tokens; i++) body(i);
            return;
        }

        RowWorkers.Run(workers, worker =>
        {
            for (int i = worker; i < tokens; i += workers)
                body(i);
        });
    }

    void AttendBatch(Layer layer, int start, int tokens)
    {
        int workers = tokens >= 8 ? Math.Min(RowWorkers.Count, tokens) : 1;
        if (workers <= 1)
        {
            for (int i = 0; i < tokens; i++)
                Attend(layer, start + i, _queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _attnBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _scores);
            return;
        }

        RowWorkers.Run(workers, worker =>
        {
            float[] scores = _attendScores[worker];
            for (int i = worker; i < tokens; i += workers)
                Attend(layer, start + i, _queryBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), _attnBatch.AsSpan(i * _cfg.QueryWidth, _cfg.QueryWidth), scores);
        });
    }

    void Attend(Layer layer, int position, ReadOnlySpan<float> query, Span<float> attn, float[] scores)
    {
        int dim = _cfg.KeyLength;
        int heads = _cfg.HeadCount;
        int kvHeads = _cfg.HeadCountKv;
        int group = heads / kvHeads;
        int windowStart = 0;
        if (layer.Sliding && _cfg.SlidingWindow > 0)
            windowStart = Math.Max(0, position - _cfg.SlidingWindow + 1);

        attn.Clear();
        for (int h = 0; h < heads; h++)
        {
            int kv = h / group;
            ReadOnlySpan<float> q = query.Slice(h * dim, dim);
            int count = position - windowStart + 1;
            for (int t = 0; t < count; t++)
            {
                int pos = windowStart + t;
                scores[t] = SimdOps.Dot(q, layer.KeyAt(pos, kv, dim));
            }
            SimdOps.Softmax(scores.AsSpan(0, count));
            Span<float> dst = attn.Slice(h * dim, dim);
            for (int t = 0; t < count; t++)
            {
                int pos = windowStart + t;
                SimdOps.AddScaled(dst, layer.ValueAt(pos, kv, dim), scores[t]);
            }
        }
    }

    public void Dispose()
    {
        foreach (Layer layer in _layers) layer.Dispose();
        _scratch.Dispose();
        _file.Dispose();
    }

    sealed class Layer
    {
        public required GgufTensor Q, K, V, O, Gate, Up, Down;
        public required float[] AttnNorm, QNorm, KNorm, AttnPostNorm, FfnNorm, FfnPostNorm;
        public required float[] KeyCache, ValueCache;
        public required bool Sliding;
        public required int KvWidth;
        public required int CacheRows;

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
                Sliding = cfg.IsSliding(index),
                KvWidth = cfg.KvWidth,
                CacheRows = cfg.IsSliding(index) ? Math.Min(maxContext, cfg.SlidingWindow) : maxContext,
                KeyCache = [],
                ValueCache = [],
            };
            layer.KeyCache = new float[layer.CacheRows * cfg.KvWidth];
            layer.ValueCache = new float[layer.CacheRows * cfg.KvWidth];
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
            int slot = position % CacheRows;
            key.CopyTo(KeyCache.AsSpan(slot * KvWidth, KvWidth));
            value.CopyTo(ValueCache.AsSpan(slot * KvWidth, KvWidth));
        }

        public ReadOnlySpan<float> KeyAt(int position, int kvHead, int dim)
            => KeyCache.AsSpan((position % CacheRows) * KvWidth + kvHead * dim, dim);

        public ReadOnlySpan<float> ValueAt(int position, int kvHead, int dim)
            => ValueCache.AsSpan((position % CacheRows) * KvWidth + kvHead * dim, dim);

        public void CopyKey(int position, Span<float> destination)
            => KeyCache.AsSpan((position % CacheRows) * KvWidth, KvWidth).CopyTo(destination);

        public void CopyValue(int position, Span<float> destination)
            => ValueCache.AsSpan((position % CacheRows) * KvWidth, KvWidth).CopyTo(destination);

        public void WriteKey(int position, ReadOnlySpan<float> source)
            => source.CopyTo(KeyCache.AsSpan((position % CacheRows) * KvWidth, KvWidth));

        public void WriteValue(int position, ReadOnlySpan<float> source)
            => source.CopyTo(ValueCache.AsSpan((position % CacheRows) * KvWidth, KvWidth));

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
