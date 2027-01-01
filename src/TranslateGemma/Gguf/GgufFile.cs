using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Gguf;

/// <summary>GGML tensor element types used by TranslateGemma GGUF files.</summary>
internal enum GgmlType
{
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    BF16 = 30,
}

/// <summary>One tensor described by a GGUF file. Data stays in the mapped file.</summary>
internal sealed class GgufTensor
{
    public required string Name { get; init; }
    public required GgmlType Type { get; init; }
    public required long[] Dimensions { get; init; }
    public required long DataOffset { get; init; }
    public required long ByteLength { get; init; }

    /// <summary>Repacked copy for the panel kernels, created on first use and freed with the file.</summary>
    public PackedPanel? Panel { get; set; }

    /// <summary>True after the original quantized pages were discarded. The mapping itself stays valid.</summary>
    public bool SourcePagesReleased { get; set; }

    /// <summary>Innermost dimension (ggml ne[0]).</summary>
    public int RowsWidth => checked((int)Dimensions[0]);

    /// <summary>Outer dimension. Rank-1 tensors have one row.</summary>
    public int RowCount => Dimensions.Length == 1 ? 1 : checked((int)Dimensions[1]);
}

/// <summary>Memory-mapped GGUF v3 reader. Metadata is parsed up front; tensor bytes stay mapped.</summary>
internal sealed unsafe class GgufFile : IDisposable
{
    readonly MemoryMappedFile _mmf;
    readonly MemoryMappedViewAccessor _view;
    readonly FileStream _stream;
    readonly byte* _ptr;
    bool _disposed;

    public int Version { get; }
    public IReadOnlyDictionary<string, object> Metadata { get; }
    public IReadOnlyDictionary<string, GgufTensor> Tensors { get; }
    public long DataOffset { get; }
    public string Path { get; }
    public long FileLength { get; }
    public long LastWriteTicks { get; }

    MemoryMappedFile? _panelMmf;
    MemoryMappedViewAccessor? _panelView;
    bool _panelPointer;

    GgufFile(MemoryMappedFile mmf, MemoryMappedViewAccessor view, FileStream stream, byte* ptr, int version,
        Dictionary<string, object> metadata, Dictionary<string, GgufTensor> tensors, long dataOffset,
        string path, long fileLength, long lastWriteTicks)
    {
        _mmf = mmf;
        _view = view;
        _stream = stream;
        _ptr = ptr;
        Version = version;
        Metadata = metadata;
        Tensors = tensors;
        DataOffset = dataOffset;
        Path = path;
        FileLength = fileLength;
        LastWriteTicks = lastWriteTicks;
    }

    public static GgufFile Open(string path)
    {
        var info = new FileInfo(path);
        if (!info.Exists) throw new TranslateGemmaException($"Model file not found: {path}");
        if (info.Length < 16) throw new TranslateGemmaException($"Model file is too small: {path}");

        MemoryMappedFile mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, mapName: null, capacity: 0, MemoryMappedFileAccess.Read);
        MemoryMappedViewAccessor view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        FileStream? stream = null;
        byte* ptr = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
        ptr += view.PointerOffset;
        try
        {
            stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            return Parse(mmf, view, stream, ptr, info);
        }
        catch
        {
            stream?.Dispose();
            view.SafeMemoryMappedViewHandle.ReleasePointer();
            view.Dispose();
            mmf.Dispose();
            throw;
        }
    }

    static GgufFile Parse(MemoryMappedFile mmf, MemoryMappedViewAccessor view, FileStream stream, byte* ptr, FileInfo info)
    {
        long fileLength = info.Length;
        var reader = new Cursor(ptr, fileLength);
        if (reader.ReadU32() != 0x46554747) // "GGUF"
            throw new TranslateGemmaException("File is not a GGUF model.");
        int version = checked((int)reader.ReadU32());
        if (version is < 2 or > 3)
            throw new TranslateGemmaException($"Unsupported GGUF version {version}.");
        long tensorCount = checked((long)reader.ReadU64());
        long kvCount = checked((long)reader.ReadU64());
        if (tensorCount < 0 || tensorCount > 100_000 || kvCount < 0 || kvCount > 100_000)
            throw new TranslateGemmaException("GGUF header counts are out of range.");

        var metadata = new Dictionary<string, object>(StringComparer.Ordinal);
        for (int i = 0; i < kvCount; i++)
        {
            string key = reader.ReadString();
            uint type = reader.ReadU32();
            metadata[key] = reader.ReadValue(type);
        }

        uint alignment = 32;
        if (metadata.TryGetValue("general.alignment", out object? alignObj) && alignObj is uint align && align != 0)
            alignment = align;

        var pending = new List<(string Name, GgmlType Type, long[] Dims, long Rel)>(checked((int)tensorCount));
        for (int i = 0; i < tensorCount; i++)
        {
            string name = reader.ReadString();
            uint nDims = reader.ReadU32();
            if (nDims is 0 or > 4) throw new TranslateGemmaException($"Tensor {name} has unsupported rank {nDims}.");
            var dims = new long[nDims];
            for (int d = 0; d < nDims; d++) dims[d] = checked((long)reader.ReadU64());
            uint type = reader.ReadU32();
            long rel = checked((long)reader.ReadU64());
            pending.Add((name, (GgmlType)type, dims, rel));
        }

        long dataOffset = Align(reader.Position, alignment);
        var tensors = new Dictionary<string, GgufTensor>(StringComparer.Ordinal);
        foreach (var item in pending)
        {
            long elements = 1;
            foreach (long dim in item.Dims) elements = checked(elements * dim);
            long bytes = GgmlQuant.ByteLength(item.Type, elements);
            long abs = checked(dataOffset + item.Rel);
            if (abs < 0 || bytes < 0 || abs + bytes > fileLength)
                throw new TranslateGemmaException($"Tensor {item.Name} extends past the end of the file.");
            tensors[item.Name] = new GgufTensor
            {
                Name = item.Name,
                Type = item.Type,
                Dimensions = item.Dims,
                DataOffset = abs,
                ByteLength = bytes,
            };
        }

        return new GgufFile(mmf, view, stream, ptr, version, metadata, tensors, dataOffset,
            info.FullName, info.Length, info.LastWriteTimeUtc.Ticks);
    }

    /// <summary>Keeps the panel-cache mapping alive until this file is disposed.</summary>
    public void HoldPanelMap(MemoryMappedFile mmf, MemoryMappedViewAccessor view)
    {
        _panelMmf = mmf;
        _panelView = view;
        _panelPointer = true;
    }

    public byte* Data(GgufTensor tensor) => _ptr + tensor.DataOffset;

    /// <summary>
    /// Discards the interior pages of <paramref name="tensor"/>. The file stays mapped, so a later read
    /// faults the bytes back in instead of crashing.
    /// </summary>
    public bool ReleaseSourcePages(GgufTensor tensor)
    {
        // A later pack can fault a discarded range back in, so a sweep has to be able
        // to discard the same tensor again.
        if (!MappedPages.Discard(_stream.SafeFileHandle, tensor.DataOffset, Data(tensor), tensor.ByteLength))
            return tensor.SourcePagesReleased;
        tensor.SourcePagesReleased = true;
        return true;
    }

    /// <summary>Linux residency check for tests. Other systems report resident.</summary>
    public bool SourcePagesResident(GgufTensor tensor) => MappedPages.AnyInteriorPageResident(Data(tensor), tensor.ByteLength);

    public string GetString(string key, string fallback = "")
        => Metadata.TryGetValue(key, out object? value) && value is string s ? s : fallback;

    public int GetInt(string key, int fallback)
    {
        if (!Metadata.TryGetValue(key, out object? value)) return fallback;
        return value switch
        {
            int i => i,
            uint u => checked((int)u),
            long l => checked((int)l),
            ulong ul => checked((int)ul),
            _ => fallback,
        };
    }

    public float GetFloat(string key, float fallback)
    {
        if (!Metadata.TryGetValue(key, out object? value)) return fallback;
        return value switch
        {
            float f => f,
            double d => (float)d,
            int i => i,
            uint u => u,
            _ => fallback,
        };
    }

    public bool GetBool(string key, bool fallback)
        => Metadata.TryGetValue(key, out object? value) && value is bool b ? b : fallback;

    public string[] GetStringArray(string key)
    {
        if (!Metadata.TryGetValue(key, out object? value) || value is not string[] arr)
            throw new TranslateGemmaException($"GGUF metadata {key} is missing.");
        return arr;
    }

    public float[] GetFloatArray(string key)
    {
        if (!Metadata.TryGetValue(key, out object? value) || value is not float[] arr)
            throw new TranslateGemmaException($"GGUF metadata {key} is missing.");
        return arr;
    }

    public int[] GetInt32Array(string key)
    {
        if (!Metadata.TryGetValue(key, out object? value) || value is not int[] arr)
            throw new TranslateGemmaException($"GGUF metadata {key} is missing.");
        return arr;
    }

    public GgufTensor Require(string name)
        => Tensors.TryGetValue(name, out GgufTensor? tensor)
            ? tensor
            : throw new TranslateGemmaException($"Model is missing tensor {name}.");

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (GgufTensor tensor in Tensors.Values)
        {
            tensor.Panel?.Dispose();
            tensor.Panel = null;
        }
        _view.SafeMemoryMappedViewHandle.ReleasePointer();
        _view.Dispose();
        _mmf.Dispose();
        _stream.Dispose();
        if (_panelPointer)
        {
            _panelView!.SafeMemoryMappedViewHandle.ReleasePointer();
            _panelPointer = false;
        }
        _panelView?.Dispose();
        _panelMmf?.Dispose();
    }

    static long Align(long value, uint alignment)
    {
        long a = alignment;
        return (value + a - 1) / a * a;
    }

    ref struct Cursor
    {
        readonly byte* _ptr;
        readonly long _length;
        public long Position;

        public Cursor(byte* ptr, long length)
        {
            _ptr = ptr;
            _length = length;
            Position = 0;
        }

        public uint ReadU32()
        {
            Ensure(4);
            uint v = *(uint*)(_ptr + Position);
            Position += 4;
            return v;
        }

        public ulong ReadU64()
        {
            Ensure(8);
            ulong v = *(ulong*)(_ptr + Position);
            Position += 8;
            return v;
        }

        public string ReadString()
        {
            ulong n = ReadU64();
            if (n > 64 * 1024 * 1024) throw new TranslateGemmaException("GGUF string is too long.");
            Ensure(checked((long)n));
            string s = Encoding.UTF8.GetString(_ptr + Position, (int)n);
            Position += (long)n;
            return s;
        }

        public object ReadValue(uint type) => type switch
        {
            0 => ReadByte(),
            1 => ReadSByte(),
            2 => ReadUInt16(),
            3 => ReadInt16(),
            4 => ReadU32(),
            5 => ReadInt32(),
            6 => ReadFloat(),
            7 => ReadBool(),
            8 => ReadString(),
            9 => ReadArray(),
            10 => ReadU64(),
            11 => ReadInt64(),
            12 => ReadDouble(),
            _ => throw new TranslateGemmaException($"Unsupported GGUF value type {type}."),
        };

        object ReadArray()
        {
            uint elemType = ReadU32();
            ulong count = ReadU64();
            if (count > 2_000_000) throw new TranslateGemmaException("GGUF array is too long.");
            int n = (int)count;
            switch (elemType)
            {
                case 8:
                {
                    var arr = new string[n];
                    for (int i = 0; i < n; i++) arr[i] = ReadString();
                    return arr;
                }
                case 6:
                {
                    var arr = new float[n];
                    for (int i = 0; i < n; i++) arr[i] = ReadFloat();
                    return arr;
                }
                case 5:
                {
                    var arr = new int[n];
                    for (int i = 0; i < n; i++) arr[i] = ReadInt32();
                    return arr;
                }
                case 4:
                {
                    var arr = new uint[n];
                    for (int i = 0; i < n; i++) arr[i] = ReadU32();
                    return arr;
                }
                default:
                    throw new TranslateGemmaException($"Unsupported GGUF array element type {elemType}.");
            }
        }

        byte ReadByte() { Ensure(1); return _ptr[Position++]; }
        sbyte ReadSByte() { Ensure(1); return (sbyte)_ptr[Position++]; }
        ushort ReadUInt16() { Ensure(2); ushort v = *(ushort*)(_ptr + Position); Position += 2; return v; }
        short ReadInt16() { Ensure(2); short v = *(short*)(_ptr + Position); Position += 2; return v; }
        int ReadInt32() { Ensure(4); int v = *(int*)(_ptr + Position); Position += 4; return v; }
        long ReadInt64() { Ensure(8); long v = *(long*)(_ptr + Position); Position += 8; return v; }
        float ReadFloat() { Ensure(4); float v = *(float*)(_ptr + Position); Position += 4; return v; }
        double ReadDouble() { Ensure(8); double v = *(double*)(_ptr + Position); Position += 8; return v; }
        bool ReadBool() { Ensure(1); return _ptr[Position++] != 0; }

        void Ensure(long n)
        {
            if (n < 0 || Position + n > _length)
                throw new TranslateGemmaException("GGUF file is truncated.");
        }
    }
}
