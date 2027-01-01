using System.Text;

namespace TranslateGemma.Tokenizer;

/// <summary>
/// Turns generated tokens into text deltas. Incomplete UTF-8 sequences stay buffered, and
/// leading or trailing whitespace is held back so the concatenated deltas equal Decode().Trim().
/// </summary>
internal sealed class Utf8Delta
{
    readonly List<byte> _bytes = [];
    int _emitted;

    public string? Push(GemmaTokenizer tokenizer, int id)
    {
        tokenizer.AppendBytes(id, _bytes, skipSpecial: true);
        return Emit(finished: false);
    }

    public string? Finish() => Emit(finished: true);

    string? Emit(bool finished)
    {
        string text;
        if (finished)
        {
            text = Encoding.UTF8.GetString(_bytes.ToArray()).Trim();
        }
        else
        {
            int stable = StableLength(_bytes);
            text = Encoding.UTF8.GetString(_bytes.GetRange(0, stable).ToArray()).TrimStart();
            int end = text.Length;
            while (end > 0 && char.IsWhiteSpace(text[end - 1])) end--;
            text = text[..end];
        }

        if (text.Length <= _emitted) return null;
        string delta = text[_emitted..];
        _emitted = text.Length;
        return delta;
    }

    /// <summary>Longest prefix that does not end inside an unfinished UTF-8 sequence.</summary>
    internal static int StableLength(List<byte> bytes)
    {
        int i = bytes.Count;
        int continuations = 0;
        while (i > 0 && (bytes[i - 1] & 0xC0) == 0x80)
        {
            i--;
            continuations++;
        }
        if (i == 0) return 0;
        int need = Utf8Length(bytes[i - 1]);
        if (need <= 1) return continuations == 0 ? bytes.Count : i - 1;
        if (continuations + 1 < need) return i - 1;
        return bytes.Count;
    }

    static int Utf8Length(byte lead)
    {
        if (lead < 0x80) return 1;
        if ((lead & 0xE0) == 0xC0) return 2;
        if ((lead & 0xF0) == 0xE0) return 3;
        if ((lead & 0xF8) == 0xF0) return 4;
        return 1;
    }
}
