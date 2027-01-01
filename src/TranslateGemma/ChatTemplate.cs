namespace TranslateGemma;

/// <summary>Renders the official TranslateGemma text-translation prompt.</summary>
public static class ChatTemplate
{
    /// <summary>
    /// Builds the user turn and the model generation prompt.
    /// The returned text does not include &lt;bos&gt;; the tokenizer adds it once.
    /// </summary>
    public static string RenderTextTranslation(string sourceLangCode, string targetLangCode, string text) =>
        RenderInstructions(sourceLangCode, targetLangCode) + text.Trim() + "<end_of_turn>\n<start_of_turn>model\n";

    /// <summary>The part of the prompt before the source text. It only depends on the language pair.</summary>
    internal static string RenderInstructions(string sourceLangCode, string targetLangCode)
    {
        string source = Languages.Resolve(sourceLangCode);
        string target = Languages.Resolve(targetLangCode);
        string sourceName = Languages.DisplayName(source);
        string targetName = Languages.DisplayName(target);

        return "<start_of_turn>user\nYou are a professional " + sourceName + " (" + source + ") to " +
               targetName + " (" + target + ") translator. Your goal is to accurately convey the meaning and " +
               "nuances of the original " + sourceName + " text while adhering to " + targetName + " grammar, " +
               "vocabulary, and cultural sensitivities.\n" +
               "Produce only the " + targetName + " translation, without any additional explanations or " +
               "commentary. Please translate the following " + sourceName + " text into " + targetName + ":\n\n\n";
    }
}
