using TranslateGemma.Model;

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
        Gemma3Model model = Gemma3Model.Load(path, options.MaxContext, options.PromptCacheEntries);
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

    /// <inheritdoc />
    public void Dispose() => _model.Dispose();
}
