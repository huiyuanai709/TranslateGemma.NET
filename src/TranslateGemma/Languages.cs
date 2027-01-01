namespace TranslateGemma;

/// <summary>Language codes accepted by the TranslateGemma chat template.</summary>
public static class Languages
{
    /// <summary>
    /// WMT24++ locales used for the published 55-language-pair evaluation.
    /// The chat template also accepts the regional and script variants in <see cref="TemplateCodes"/>.
    /// </summary>
    public static readonly IReadOnlyList<string> EvaluatedLocales =
    [
        "en", "ar-EG", "ar-SA", "bg-BG", "bn-IN", "ca-ES", "cs-CZ", "da-DK", "de-DE", "el-GR",
        "es-MX", "et-EE", "fa-IR", "fi-FI", "fil-PH", "fr-CA", "fr-FR", "gu-IN", "he-IL", "hi-IN",
        "hr-HR", "hu-HU", "id-ID", "is-IS", "it-IT", "ja-JP", "kn-IN", "ko-KR", "lt-LT", "lv-LV",
        "ml-IN", "mr-IN", "nl-NL", "no-NO", "pa-IN", "pl-PL", "pt-BR", "pt-PT", "ro-RO", "ru-RU",
        "sk-SK", "sl-SI", "sr-RS", "sv-SE", "sw-KE", "sw-TZ", "ta-IN", "te-IN", "th-TH", "tr-TR",
        "uk-UA", "ur-PK", "vi-VN", "zh-Hans", "zh-TW", "zu-ZA",
    ];

    /// <summary>Every language code present in the official chat template.</summary>
    public static IReadOnlyCollection<string> TemplateCodes => LanguageTable.Names.Keys;

    /// <summary>Normalizes a user language code to a template code, or throws.</summary>
    public static string Resolve(string code)
    {
        if (string.IsNullOrWhiteSpace(code))
            throw new TranslateGemmaException("Language code is empty.");

        string normalized = code.Trim().Replace('_', '-');
        if (LanguageTable.Names.ContainsKey(normalized)) return normalized;

        // Common aliases that the official template does not list verbatim.
        string? alias = normalized switch
        {
            "zh-CN" or "zh-SG" => "zh-Hans",
            "zh-HK" or "zh-MO" => "zh-Hant",
            "en-US" or "en-GB" or "en-AU" => "en",
            "pt" => "pt-BR",
            "fil" or "tl" => "fil-PH",
            "nb" or "nn" => "no",
            "iw" => "he",
            "in" => "id",
            _ => null,
        };
        if (alias is not null && LanguageTable.Names.ContainsKey(alias)) return alias;

        int dash = normalized.IndexOf('-');
        if (dash > 0)
        {
            string baseCode = normalized[..dash];
            if (LanguageTable.Names.ContainsKey(baseCode)) return baseCode;
        }

        throw new TranslateGemmaException(
            $"Language code '{code}' is not in the TranslateGemma chat template. Use a code such as en, zh-Hans, de-DE, or ja.");
    }

    /// <summary>English language name used in the translation prompt.</summary>
    public static string DisplayName(string resolvedCode) => LanguageTable.Names[resolvedCode];
}
