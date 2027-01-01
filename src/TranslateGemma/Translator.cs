using TranslateGemma.Model;
using TranslateGemma.Tokenizer;

namespace TranslateGemma;

/// <summary>Options for <see cref="Translator"/>.</summary>
public sealed class TranslatorOptions
{
    /// <summary>Maximum prompt plus generated tokens. Default 2048, matching the model card's 2K text context.</summary>
    public int MaxContext { get; set; } = 2048;

    /// <summary>Maximum generated tokens. Default 512.</summary>
    public int MaxNewTokens { get; set; } = 512;

    /// <summary>
    /// Language pairs whose evaluated instruction prompt stays in memory, about 20 MB each. Repeated calls
    /// for a kept pair only evaluate the source text, with identical output. Default 4; 0 turns reuse off.
    /// </summary>
    public int PromptCacheEntries { get; set; } = 4;

    /// <summary>
    /// Keep repacked weight panels on disk so the next load can map them instead of packing again.
    /// Default true. The cache lives under the user cache directory unless <see cref="PanelCachePath"/> is set.
    /// </summary>
    public bool EnablePanelCache { get; set; } = true;

    /// <summary>
    /// Panel cache file or directory. A directory receives one file per model identity and CPU layout.
    /// Null uses <see cref="ModelStore.PanelCacheDirectory"/>.
    /// </summary>
    public string? PanelCachePath { get; set; }
}

/// <summary>Loads TranslateGemma 4B and translates text locally.</summary>
public sealed class Translator : IDisposable
{
    readonly Gemma3Model _model;
    readonly TranslatorOptions _options;

    Translator(Gemma3Model model, TranslatorOptions options)
    {
        _model = model;
        _options = options;
    }

    /// <summary>Path of the GGUF file used by this translator.</summary>
    public string ModelPath { get; private init; } = "";

    /// <summary>
    /// Loads a GGUF file. When <paramref name="modelPath"/> is null, the default Q4_K_M checkpoint
    /// is resolved from a local models/ directory, the user cache, or a first-use download.
    /// </summary>
    public static Translator Load(string? modelPath = null, TranslatorOptions? options = null, Action<ModelDownloadProgress>? progress = null)
    {
        options ??= new TranslatorOptions();
        string path = modelPath ?? ModelStore.Ensure(ModelStore.DefaultFileName, progress);
        string? panelCache = options.EnablePanelCache ? ResolvePanelCache(path, options.PanelCachePath) : null;
        Gemma3Model model = Gemma3Model.Load(path, options.MaxContext, options.PromptCacheEntries, panelCache);
        return new Translator(model, options) { ModelPath = path };
    }

    /// <summary>Translates <paramref name="text"/> from the source language into the target language.</summary>
    public string Translate(string text, string sourceLanguage, string targetLanguage, CancellationToken cancellationToken = default)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        string prompt = ChatTemplate.RenderTextTranslation(sourceLanguage, targetLanguage, text);
        List<int> tokens = _model.Tokenizer.Encode(prompt, addBos: true);
        // Tokens can merge across the end of the instructions, so only the part both encodings share is reusable.
        List<int> instructions = _model.Tokenizer.Encode(ChatTemplate.RenderInstructions(sourceLanguage, targetLanguage), addBos: true);
        int sharedPrefix = PromptCache.CommonPrefix(instructions, tokens, tokens.Count);
        List<int> generated = _model.Generate(tokens, _options.MaxNewTokens, cancellationToken, sharedPrefix);
        return _model.Tokenizer.Decode(generated, skipSpecial: true).Trim();
    }

    /// <summary>
    /// Translates <paramref name="text"/> and yields decoded text as soon as each piece is stable.
    /// Concatenating the chunks gives the same string as <see cref="Translate"/>.
    /// </summary>
    public IEnumerable<string> TranslateStream(string text, string sourceLanguage, string targetLanguage, CancellationToken cancellationToken = default)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        string prompt = ChatTemplate.RenderTextTranslation(sourceLanguage, targetLanguage, text);
        List<int> tokens = _model.Tokenizer.Encode(prompt, addBos: true);
        List<int> instructions = _model.Tokenizer.Encode(ChatTemplate.RenderInstructions(sourceLanguage, targetLanguage), addBos: true);
        int sharedPrefix = PromptCache.CommonPrefix(instructions, tokens, tokens.Count);
        var delta = new Utf8Delta();
        foreach (int id in _model.GenerateStream(tokens, _options.MaxNewTokens, cancellationToken, sharedPrefix))
        {
            string? piece = delta.Push(_model.Tokenizer, id);
            if (piece is not null) yield return piece;
        }
        string? tail = delta.Finish();
        if (tail is not null) yield return tail;
    }

    /// <inheritdoc />
    public void Dispose() => _model.Dispose();

    static string ResolvePanelCache(string modelPath, string? configured)
    {
        var info = new FileInfo(modelPath);
        string name = $"{info.Name}.{info.Length}.{info.LastWriteTimeUtc.Ticks:x}.panels";
        if (string.IsNullOrWhiteSpace(configured))
            return Path.Combine(ModelStore.PanelCacheDirectory, name);
        if (Directory.Exists(configured) || configured.EndsWith(Path.DirectorySeparatorChar) || configured.EndsWith(Path.AltDirectorySeparatorChar))
            return Path.Combine(configured, name);
        return configured;
    }
}
