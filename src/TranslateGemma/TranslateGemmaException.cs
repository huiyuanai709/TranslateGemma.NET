namespace TranslateGemma;

/// <summary>Raised when a model file, language code, or translation request is invalid.</summary>
public sealed class TranslateGemmaException : Exception
{
    /// <summary>Creates an exception with the given message.</summary>
    public TranslateGemmaException(string message) : base(message) { }

    /// <summary>Creates an exception with the given message and inner exception.</summary>
    public TranslateGemmaException(string message, Exception inner) : base(message, inner) { }
}
