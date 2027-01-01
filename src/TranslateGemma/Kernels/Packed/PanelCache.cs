using System.IO.MemoryMappedFiles;
using System.Text;
using TranslateGemma.Gguf;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// On-disk copy of the repacked Q4_K and Q6_K panels. A matching file is mapped read-only.
/// A missing, truncated, or mismatched file is ignored and rebuilt.
/// </summary>
internal static unsafe class PanelCache
{
    const uint Magic = 0x43504754; // TGPC
    const int Version = 1;

    public static bool TryAttach(GgufFile file, string cachePath)
    {
        if (!File.Exists(cachePath)) return false;
        MemoryMappedFile? mmf = null;
        MemoryMappedViewAccessor? view = null;
        byte* ptr = null;
        bool acquired = false;
        try
        {
            mmf = MemoryMappedFile.CreateFromFile(cachePath, FileMode.Open, mapName: null, capacity: 0, MemoryMappedFileAccess.Read);
            view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
            acquired = true;
            ptr += view.PointerOffset;
            long length = new FileInfo(cachePath).Length;
            if (!TryRead(file, ptr, length))
            {
                ClearMapped(file);
                return false;
            }
            file.HoldPanelMap(mmf, view);
            mmf = null;
            view = null;
            acquired = false;
            PackedMatMul.ReleaseUnusedSourcePages(file);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or TranslateGemmaException)
        {
            ClearMapped(file);
            return false;
        }
        finally
        {
            if (acquired) view!.SafeMemoryMappedViewHandle.ReleasePointer();
            if (view is not null || mmf is not null)
            {
                view?.Dispose();
                mmf?.Dispose();
            }
        }
    }

    public static void Prepare(GgufFile file, string cachePath)
    {
        if (TryAttach(file, cachePath)) return;
        ClearMapped(file);
        foreach (GgufTensor tensor in file.Tensors.Values)
        {
            if (PackedMatMul.CanPack(tensor))
                PackedMatMul.EnsurePanel(file, tensor);
        }
        PackedMatMul.ReleaseUnusedSourcePages(file);
        try
        {
            Write(file, cachePath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // The in-memory panels are already packed; a cache write failure is not fatal.
        }
    }

    static bool TryRead(GgufFile file, byte* ptr, long length)
    {
        if (length < 40) return false;
        var reader = new Cursor(ptr, length);
        if (reader.U32() != Magic || reader.I32() != Version) return false;
        if (reader.I32() != PackedMatMul.LayoutKind) return false;
        if (reader.I64() != file.FileLength || reader.I64() != file.LastWriteTicks) return false;
        int count = reader.I32();
        if (count < 0 || count > file.Tensors.Count) return false;

        var attached = new List<GgufTensor>(count);
        for (int i = 0; i < count; i++)
        {
            string name = reader.String();
            int type = reader.I32();
            int rows = reader.I32();
            int cols = reader.I32();
            long payload = reader.I64();
            long offset = reader.I64();
            if (!file.Tensors.TryGetValue(name, out GgufTensor? tensor)) return false;
            if ((int)tensor.Type != type || tensor.RowsWidth != rows || tensor.RowCount != cols) return false;
            if (!PackedMatMul.CanPack(tensor) || payload != PayloadBytes(tensor) || payload <= 0) return false;
            if (offset < 0 || offset + payload > length || (offset & 63) != 0) return false;
            byte* data = ptr + offset;
            if (((nuint)data & 63) != 0) return false;
            tensor.Panel = OpenPanel(tensor, data);
            attached.Add(tensor);
        }

        int expected = 0;
        foreach (GgufTensor tensor in file.Tensors.Values)
            if (PackedMatMul.CanPack(tensor)) expected++;
        if (attached.Count != expected) return false;
        return true;
    }

    static void Write(GgufFile file, string cachePath)
    {
        string? directory = Path.GetDirectoryName(cachePath);
        if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);
        string temp = cachePath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
            {
                var packed = new List<GgufTensor>();
                foreach (GgufTensor tensor in file.Tensors.Values)
                    if (tensor.Panel is not null && PackedMatMul.CanPack(tensor)) packed.Add(tensor);

                writer.Write(Magic);
                writer.Write(Version);
                writer.Write(PackedMatMul.LayoutKind);
                writer.Write(file.FileLength);
                writer.Write(file.LastWriteTicks);
                writer.Write(packed.Count);

                var records = new List<(GgufTensor Tensor, long RecordAt)>();
                foreach (GgufTensor tensor in packed)
                {
                    records.Add((tensor, stream.Position));
                    WriteString(writer, tensor.Name);
                    writer.Write((int)tensor.Type);
                    writer.Write(tensor.RowsWidth);
                    writer.Write(tensor.RowCount);
                    writer.Write(PayloadBytes(tensor));
                    writer.Write(0L);
                }
                writer.Flush();

                foreach (var (tensor, recordAt) in records)
                {
                    Align(stream);
                    long offset = stream.Position;
                    WritePayload(stream, tensor);
                    long end = stream.Position;
                    stream.Position = OffsetSlot(recordAt, tensor.Name);
                    writer.Write(offset);
                    writer.Flush();
                    stream.Position = end;
                }
            }
            File.Move(temp, cachePath, overwrite: true);
        }
        finally
        {
            if (File.Exists(temp)) File.Delete(temp);
        }
    }

    static long OffsetSlot(long recordAt, string name)
    {
        int nameBytes = Encoding.UTF8.GetByteCount(name);
        return recordAt + 4 + nameBytes + 4 + 4 + 4 + 8;
    }

    static void WritePayload(FileStream stream, GgufTensor tensor)
    {
        PackedPanel panel = tensor.Panel!;
        int nb = tensor.RowsWidth / Qk.SuperBlock;
        int groups = tensor.RowCount / 8;
        if (panel.Q4Vnni != null)
            WriteBytes(stream, panel.Q4Vnni, (long)groups * nb * sizeof(BlockQ4Kx8Vnni));
        else if (panel.Q6Vnni != null)
            WriteBytes(stream, panel.Q6Vnni, (long)groups * nb * sizeof(BlockQ6Kx8Vnni));
        else if (panel.Q4 != null)
        {
            WriteBytes(stream, panel.Q4, (long)groups * nb * sizeof(BlockQ4Kx8));
            WriteBytes(stream, panel.Meta, (long)groups * nb * sizeof(BlockQ4Kx8Meta));
        }
        else
            WriteBytes(stream, panel.Q6, (long)groups * nb * sizeof(BlockQ6Kx8));
    }

    static PackedPanel OpenPanel(GgufTensor tensor, byte* data)
    {
        int nb = tensor.RowsWidth / Qk.SuperBlock;
        int groups = tensor.RowCount / 8;
        if (PackedMatMul.LayoutKind == 2)
        {
            return tensor.Type == GgmlType.Q4_K
                ? new PackedPanel { Q4Vnni = (BlockQ4Kx8Vnni*)data, Mapped = true }
                : new PackedPanel { Q6Vnni = (BlockQ6Kx8Vnni*)data, Mapped = true };
        }
        if (tensor.Type == GgmlType.Q4_K)
        {
            long q4Bytes = (long)groups * nb * sizeof(BlockQ4Kx8);
            return new PackedPanel
            {
                Q4 = (BlockQ4Kx8*)data,
                Meta = (BlockQ4Kx8Meta*)(data + q4Bytes),
                Mapped = true,
            };
        }
        return new PackedPanel { Q6 = (BlockQ6Kx8*)data, Mapped = true };
    }

    static long PayloadBytes(GgufTensor tensor)
    {
        int nb = tensor.RowsWidth / Qk.SuperBlock;
        int groups = tensor.RowCount / 8;
        if (PackedMatMul.LayoutKind == 2)
            return tensor.Type == GgmlType.Q4_K
                ? (long)groups * nb * sizeof(BlockQ4Kx8Vnni)
                : (long)groups * nb * sizeof(BlockQ6Kx8Vnni);
        if (tensor.Type == GgmlType.Q4_K)
            return (long)groups * nb * (sizeof(BlockQ4Kx8) + sizeof(BlockQ4Kx8Meta));
        return (long)groups * nb * sizeof(BlockQ6Kx8);
    }

    static void ClearMapped(GgufFile file)
    {
        foreach (GgufTensor tensor in file.Tensors.Values)
        {
            if (tensor.Panel is { Mapped: true })
            {
                tensor.Panel.Dispose();
                tensor.Panel = null;
            }
        }
    }

    static void WriteBytes(FileStream stream, void* data, long bytes)
    {
        const int chunk = 1 << 20;
        long done = 0;
        while (done < bytes)
        {
            int n = (int)Math.Min(chunk, bytes - done);
            stream.Write(new ReadOnlySpan<byte>((byte*)data + done, n));
            done += n;
        }
    }

    static void Align(FileStream stream)
    {
        long pad = (64 - (stream.Position & 63)) & 63;
        for (int i = 0; i < pad; i++) stream.WriteByte(0);
    }

    static void WriteString(BinaryWriter writer, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    ref struct Cursor
    {
        readonly byte* _ptr;
        readonly long _length;
        long _pos;

        public Cursor(byte* ptr, long length)
        {
            _ptr = ptr;
            _length = length;
        }

        public uint U32() => Read<uint>();
        public int I32() => Read<int>();
        public long I64() => Read<long>();

        public string String()
        {
            int n = I32();
            if (n < 0 || _pos + n > _length) throw new TranslateGemmaException("Panel cache string is truncated.");
            string value = Encoding.UTF8.GetString(_ptr + _pos, n);
            _pos += n;
            return value;
        }

        T Read<T>() where T : unmanaged
        {
            if (_pos + sizeof(T) > _length) throw new TranslateGemmaException("Panel cache is truncated.");
            T value = *(T*)(_ptr + _pos);
            _pos += sizeof(T);
            return value;
        }
    }
}
