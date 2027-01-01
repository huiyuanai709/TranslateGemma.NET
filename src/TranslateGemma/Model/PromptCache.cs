namespace TranslateGemma.Model;

/// <summary>
/// Tracks which prompt tokens the K/V cache currently holds and keeps copies of a few shared prefixes,
/// most recently used first. Entries match on exact token ids.
/// </summary>
internal sealed class PromptCache(int capacity)
{
    sealed record Entry(int[] Tokens, float[] Data);

    /// <summary>Copies shorter than this cost more than they save.</summary>
    const int MinimumLength = 8;

    readonly List<Entry> _entries = [];
    int[] _live = [];

    public int Count => _entries.Count;

    public void Clear()
    {
        _entries.Clear();
        _live = [];
    }

    /// <summary>Records that the first <paramref name="length"/> rows of the K/V cache came from this prompt.</summary>
    public void SetLive(IReadOnlyList<int> prompt, int length)
    {
        if (capacity > 0) _live = Take(prompt, length);
    }

    /// <summary>Drops the live prefix after a sliding window has overwritten its earliest rows.</summary>
    public void DropLive() => _live = [];

    /// <summary>
    /// Finds the longest usable prefix of at most <paramref name="limit"/> tokens.
    /// <paramref name="saved"/> is null when the rows are already in the K/V cache.
    /// </summary>
    public int Match(IReadOnlyList<int> prompt, int limit, out float[]? saved) =>
        Match(prompt, limit, out saved, out _);

    /// <summary>Same as <see cref="Match(IReadOnlyList{int}, int, out float[])"/> and also returns the stored snapshot length.</summary>
    public int Match(IReadOnlyList<int> prompt, int limit, out float[]? saved, out int stored)
    {
        saved = null;
        stored = 0;
        if (capacity <= 0 || limit <= 0) return 0;
        int live = CommonPrefix(_live, prompt, limit);
        int best = 0, index = -1;
        for (int i = 0; i < _entries.Count; i++)
        {
            int length = CommonPrefix(_entries[i].Tokens, prompt, limit);
            if (length > best) (best, index) = (length, i);
        }
        if (index < 0) return live;

        Entry entry = _entries[index];
        if (best == entry.Tokens.Length)
        {
            // A full match counts as use even when the live rows already cover it.
            _entries.RemoveAt(index);
            _entries.Insert(0, entry);
        }
        if (best <= live) return live;
        saved = entry.Data;
        stored = entry.Tokens.Length;
        return best;
    }

    public bool ShouldStore(IReadOnlyList<int> prompt, int length)
    {
        if (capacity <= 0 || length < MinimumLength || length > prompt.Count) return false;
        foreach (Entry entry in _entries)
            if (CommonPrefix(entry.Tokens, prompt, length) == length) return false;
        return true;
    }

    public void Store(IReadOnlyList<int> prompt, int length, float[] data)
    {
        if (_entries.Count == capacity) _entries.RemoveAt(_entries.Count - 1);
        _entries.Insert(0, new Entry(Take(prompt, length), data));
    }

    internal static int CommonPrefix(IReadOnlyList<int> a, IReadOnlyList<int> b, int limit)
    {
        int n = Math.Min(limit, Math.Min(a.Count, b.Count));
        int i = 0;
        while (i < n && a[i] == b[i]) i++;
        return i;
    }

    static int[] Take(IReadOnlyList<int> prompt, int length)
    {
        int[] tokens = new int[length];
        for (int i = 0; i < length; i++) tokens[i] = prompt[i];
        return tokens;
    }
}
