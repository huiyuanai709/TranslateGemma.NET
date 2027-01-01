using System.Text;
using TranslateGemma.Gguf;

namespace TranslateGemma.Tokenizer;

/// <summary>
/// Gemma SentencePiece tokenizer loaded from GGUF metadata.
/// Matches llama.cpp SPM: special/user-defined tokens are split out longest-first,
/// spaces become U+2581, and remaining text is merged by token score.
/// </summary>
internal sealed class GemmaTokenizer
{
    const string EscapedSpace = "\u2581";

    readonly string[] _tokens;
    readonly float[] _scores;
    readonly int[] _types;
    readonly Dictionary<string, int> _tokenToId;
    readonly int[] _specialIds;
    readonly Dictionary<byte, int> _byteToId;

    public int BosId { get; }
    public int EosId { get; }
    public int UnkId { get; }
    public int EndOfTurnId { get; }
    public bool AddBos { get; }
    public bool AddSpacePrefix { get; }
    public int VocabSize => _tokens.Length;

    GemmaTokenizer(string[] tokens, float[] scores, int[] types, int bos, int eos, int unk, bool addBos, bool addSpacePrefix)
    {
        _tokens = tokens;
        _scores = scores;
        _types = types;
        BosId = bos;
        EosId = eos;
        UnkId = unk;
        AddBos = addBos;
        AddSpacePrefix = addSpacePrefix;
        _tokenToId = new Dictionary<string, int>(tokens.Length, StringComparer.Ordinal);
        for (int i = 0; i < tokens.Length; i++)
            _tokenToId.TryAdd(tokens[i], i);

        EndOfTurnId = _tokenToId.TryGetValue("<end_of_turn>", out int eot) ? eot : eos;

        var special = new List<int>();
        _byteToId = new Dictionary<byte, int>();
        for (int i = 0; i < types.Length; i++)
        {
            // 3 control, 4 user-defined, 2 unknown. llama.cpp also caches these for partitioning.
            if (types[i] is 2 or 3 or 4) special.Add(i);
            if (types[i] == 6 && TryParseByteToken(tokens[i], out byte b))
                _byteToId[b] = i;
        }
        special.Sort((a, b) => tokens[b].Length.CompareTo(tokens[a].Length));
        _specialIds = special.ToArray();
    }

    public static GemmaTokenizer Load(GgufFile file)
    {
        string[] tokens = file.GetStringArray("tokenizer.ggml.tokens");
        float[] scores = file.GetFloatArray("tokenizer.ggml.scores");
        int[] types = file.GetInt32Array("tokenizer.ggml.token_type");
        if (tokens.Length != scores.Length || tokens.Length != types.Length)
            throw new TranslateGemmaException("Tokenizer arrays have different lengths.");
        string model = file.GetString("tokenizer.ggml.model");
        if (model is not ("llama" or "gemma"))
            throw new TranslateGemmaException($"Unsupported tokenizer model '{model}'.");
        return new GemmaTokenizer(
            tokens, scores, types,
            file.GetInt("tokenizer.ggml.bos_token_id", 2),
            file.GetInt("tokenizer.ggml.eos_token_id", 1),
            file.GetInt("tokenizer.ggml.unknown_token_id", 3),
            file.GetBool("tokenizer.ggml.add_bos_token", true),
            file.GetBool("tokenizer.ggml.add_space_prefix", false));
    }

    /// <summary>Test hook that builds a tokenizer from explicit arrays.</summary>
    internal static GemmaTokenizer CreateForTests(string[] tokens, float[] scores, int[] types, bool addBos = false, bool addSpacePrefix = false)
        => new(tokens, scores, types, 2, 1, 3, addBos, addSpacePrefix);

    public List<int> Encode(string text, bool addBos)
    {
        var output = new List<int>();
        if (addBos && AddBos) output.Add(BosId);
        if (string.IsNullOrEmpty(text)) return output;

        var fragments = Partition(text);
        bool prependSpace = AddSpacePrefix;
        foreach (Fragment fragment in fragments)
        {
            if (fragment.TokenId >= 0)
            {
                output.Add(fragment.TokenId);
                prependSpace = AddSpacePrefix;
                continue;
            }

            string piece = fragment.Text.Replace(" ", EscapedSpace, StringComparison.Ordinal);
            if (prependSpace && !piece.StartsWith(EscapedSpace, StringComparison.Ordinal))
                piece = EscapedSpace + piece;
            Merge(piece, output);
            prependSpace = false;
        }
        return output;
    }

    public string Decode(IReadOnlyList<int> ids, bool skipSpecial)
    {
        var bytes = new List<byte>();
        foreach (int id in ids)
        {
            if ((uint)id >= (uint)_tokens.Length) continue;
            int type = _types[id];
            if (skipSpecial && type is 3) continue;
            if (type == 6 && TryParseByteToken(_tokens[id], out byte b))
            {
                bytes.Add(b);
                continue;
            }
            string piece = _tokens[id].Replace(EscapedSpace, " ", StringComparison.Ordinal);
            bytes.AddRange(Encoding.UTF8.GetBytes(piece));
        }
        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    /// <summary>Appends the UTF-8 bytes that <see cref="Decode"/> would emit for one token.</summary>
    public void AppendBytes(int id, List<byte> bytes, bool skipSpecial)
    {
        if ((uint)id >= (uint)_tokens.Length) return;
        int type = _types[id];
        if (skipSpecial && type is 3) return;
        if (type == 6 && TryParseByteToken(_tokens[id], out byte b))
        {
            bytes.Add(b);
            return;
        }
        string piece = _tokens[id].Replace(EscapedSpace, " ", StringComparison.Ordinal);
        bytes.AddRange(Encoding.UTF8.GetBytes(piece));
    }

    public bool IsEndOfGeneration(int id) => id == EosId || id == EndOfTurnId;

    List<Fragment> Partition(string text)
    {
        var fragments = new List<Fragment> { new(-1, text) };
        foreach (int specialId in _specialIds)
        {
            string needle = _tokens[specialId];
            if (needle.Length == 0) continue;
            var next = new List<Fragment>();
            foreach (Fragment fragment in fragments)
            {
                if (fragment.TokenId >= 0)
                {
                    next.Add(fragment);
                    continue;
                }
                string raw = fragment.Text;
                int start = 0;
                while (start < raw.Length)
                {
                    int match = raw.IndexOf(needle, start, StringComparison.Ordinal);
                    if (match < 0)
                    {
                        next.Add(new Fragment(-1, raw[start..]));
                        break;
                    }
                    if (match > start) next.Add(new Fragment(-1, raw[start..match]));
                    next.Add(new Fragment(specialId, needle));
                    start = match + needle.Length;
                }
            }
            fragments = next;
        }
        return fragments;
    }

    void Merge(string text, List<int> output)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        if (utf8.Length == 0) return;

        var symbols = new List<Symbol>();
        int offset = 0;
        while (offset < utf8.Length)
        {
            int len = Utf8Len(utf8[offset]);
            if (offset + len > utf8.Length) len = utf8.Length - offset;
            symbols.Add(new Symbol(offset, len, symbols.Count - 1, -1));
            offset += len;
        }
        for (int i = 0; i < symbols.Count; i++)
        {
            Symbol s = symbols[i];
            s.Next = i + 1 < symbols.Count ? i + 1 : -1;
            symbols[i] = s;
        }

        var queue = new PriorityQueue<Bigram, Bigram>(BigramComparer.Instance);
        var rev = new Dictionary<string, (int Left, int Right)>(StringComparer.Ordinal);
        for (int i = 1; i < symbols.Count; i++) TryAddBigram(utf8, symbols, queue, rev, i - 1, i);

        while (queue.Count > 0)
        {
            Bigram bigram = queue.Dequeue();
            Symbol left = symbols[bigram.Left];
            Symbol right = symbols[bigram.Right];
            if (left.Length == 0 || right.Length == 0 || left.Length + right.Length != bigram.Size)
                continue;

            left.Length += right.Length;
            left.Next = right.Next;
            symbols[bigram.Left] = left;
            right.Length = 0;
            symbols[bigram.Right] = right;
            if (right.Next >= 0)
            {
                Symbol next = symbols[right.Next];
                next.Prev = bigram.Left;
                symbols[right.Next] = next;
            }
            TryAddBigram(utf8, symbols, queue, rev, left.Prev, bigram.Left);
            TryAddBigram(utf8, symbols, queue, rev, bigram.Left, left.Next);
        }

        for (int i = 0; i != -1; i = symbols[i].Next)
            Resegment(utf8, symbols, rev, symbols[i], output);
    }

    void TryAddBigram(byte[] utf8, List<Symbol> symbols, PriorityQueue<Bigram, Bigram> queue,
        Dictionary<string, (int Left, int Right)> rev, int left, int right)
    {
        if (left < 0 || right < 0) return;
        Symbol l = symbols[left];
        Symbol r = symbols[right];
        string text = Encoding.UTF8.GetString(utf8, l.Start, l.Length + r.Length);
        if (!_tokenToId.TryGetValue(text, out int id)) return;
        queue.Enqueue(new Bigram(left, right, _scores[id], l.Length + r.Length), new Bigram(left, right, _scores[id], l.Length + r.Length));
        rev[text] = (left, right);
    }

    void Resegment(byte[] utf8, List<Symbol> symbols, Dictionary<string, (int Left, int Right)> rev, Symbol symbol, List<int> output)
    {
        var todo = new Stack<Symbol>();
        todo.Push(symbol);
        while (todo.Count > 0)
        {
            Symbol cur = todo.Pop();
            string text = Encoding.UTF8.GetString(utf8, cur.Start, cur.Length);
            if (_tokenToId.TryGetValue(text, out int id))
            {
                output.Add(id);
                continue;
            }
            if (rev.TryGetValue(text, out var pair))
            {
                todo.Push(symbols[pair.Right]);
                todo.Push(symbols[pair.Left]);
                continue;
            }
            for (int j = 0; j < cur.Length; j++)
            {
                byte b = utf8[cur.Start + j];
                output.Add(_byteToId.TryGetValue(b, out int byteId) ? byteId : UnkId);
            }
        }
    }

    static int Utf8Len(byte c)
    {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        return 4;
    }

    static bool TryParseByteToken(string token, out byte value)
    {
        value = 0;
        if (token.Length != 6 || token[0] != '<' || token[1] != '0' || token[2] != 'x' || token[5] != '>')
            return false;
        return byte.TryParse(token.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out value);
    }

    readonly record struct Fragment(int TokenId, string Text);

    struct Symbol
    {
        public int Start;
        public int Length;
        public int Prev;
        public int Next;
        public Symbol(int start, int length, int prev, int next)
        {
            Start = start;
            Length = length;
            Prev = prev;
            Next = next;
        }
    }

    readonly record struct Bigram(int Left, int Right, float Score, int Size);

    sealed class BigramComparer : IComparer<Bigram>
    {
        public static readonly BigramComparer Instance = new();
        public int Compare(Bigram x, Bigram y)
        {
            // Higher score first; equal scores prefer the left-most pair, matching llama.cpp.
            int score = y.Score.CompareTo(x.Score);
            if (score != 0) return score;
            return x.Left.CompareTo(y.Left);
        }
    }
}
