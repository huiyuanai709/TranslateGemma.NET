using System.Text;

namespace TranslateGemma.Tests;

/// <summary>Writes a tiny GGUF v3 file for loader tests.</summary>
internal static class GgufWriter
{
    public static void Write(string path, IReadOnlyDictionary<string, object> metadata, IReadOnlyList<TensorSpec> tensors)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write(0x46554747u);
        writer.Write(3u);
        writer.Write((ulong)tensors.Count);
        writer.Write((ulong)metadata.Count);
        foreach (var pair in metadata)
        {
            WriteString(writer, pair.Key);
            WriteValue(writer, pair.Value);
        }

        long headerEnd = stream.Position;
        // Tensor infos are written after we know sizes; compute payload layout first.
        var payloads = new List<byte[]>();
        foreach (TensorSpec tensor in tensors) payloads.Add(tensor.Data);

        // We need tensor info size to place data. Write infos with relative offsets, then pad.
        long offset = 0;
        var aligned = new List<long>();
        foreach (byte[] payload in payloads)
        {
            aligned.Add(offset);
            offset += payload.Length;
            offset = Align(offset, 32);
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            TensorSpec tensor = tensors[i];
            WriteString(writer, tensor.Name);
            writer.Write((uint)tensor.Dimensions.Length);
            foreach (long dim in tensor.Dimensions) writer.Write((ulong)dim);
            writer.Write(tensor.Type);
            writer.Write((ulong)aligned[i]);
        }

        long dataStart = Align(stream.Position, 32);
        while (stream.Position < dataStart) writer.Write((byte)0);
        for (int i = 0; i < payloads.Count; i++)
        {
            writer.Write(payloads[i]);
            long next = i + 1 < payloads.Count ? dataStart + aligned[i + 1] : stream.Position;
            while (stream.Position < next) writer.Write((byte)0);
        }
        _ = headerEnd;
    }

    static void WriteValue(BinaryWriter writer, object value)
    {
        switch (value)
        {
            case string s:
                writer.Write(8u);
                WriteString(writer, s);
                break;
            case uint u:
                writer.Write(4u);
                writer.Write(u);
                break;
            case int i:
                writer.Write(5u);
                writer.Write(i);
                break;
            case float f:
                writer.Write(6u);
                writer.Write(f);
                break;
            case bool b:
                writer.Write(7u);
                writer.Write(b);
                break;
            case string[] arr:
                writer.Write(9u);
                writer.Write(8u);
                writer.Write((ulong)arr.Length);
                foreach (string item in arr) WriteString(writer, item);
                break;
            case float[] arr:
                writer.Write(9u);
                writer.Write(6u);
                writer.Write((ulong)arr.Length);
                foreach (float item in arr) writer.Write(item);
                break;
            case int[] arr:
                writer.Write(9u);
                writer.Write(5u);
                writer.Write((ulong)arr.Length);
                foreach (int item in arr) writer.Write(item);
                break;
            default:
                throw new InvalidOperationException("Unsupported metadata value.");
        }
    }

    static void WriteString(BinaryWriter writer, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    static long Align(long value, int alignment) => (value + alignment - 1) / alignment * alignment;

    internal sealed record TensorSpec(string Name, uint Type, long[] Dimensions, byte[] Data);
}
