using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TranslateGemma.Gguf;

/// <summary>Block sizes and dequantization for the GGML types used by TranslateGemma GGUF files.</summary>
internal static class GgmlQuant
{
    public const int QkK = 256;
    public const int Qk8 = 32;

    public static long ByteLength(GgmlType type, long elements)
    {
        return type switch
        {
            GgmlType.F32 => checked(elements * 4),
            GgmlType.F16 or GgmlType.BF16 => checked(elements * 2),
            GgmlType.Q8_0 => Blocks(elements, Qk8) * 34,
            GgmlType.Q4_K => Blocks(elements, QkK) * 144,
            GgmlType.Q5_K => Blocks(elements, QkK) * 176,
            GgmlType.Q6_K => Blocks(elements, QkK) * 210,
            _ => throw new TranslateGemmaException($"Unsupported GGML tensor type {(int)type}."),
        };
    }

    public static int BlockElements(GgmlType type) => type switch
    {
        GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 => 1,
        GgmlType.Q8_0 => Qk8,
        GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K => QkK,
        _ => throw new TranslateGemmaException($"Unsupported GGML tensor type {(int)type}."),
    };

    public static unsafe void DequantizeRow(GgmlType type, byte* row, int length, Span<float> destination)
    {
        if (destination.Length < length) throw new ArgumentException("Destination is too small.", nameof(destination));
        switch (type)
        {
            case GgmlType.F32:
                new ReadOnlySpan<float>(row, length).CopyTo(destination);
                return;
            case GgmlType.F16:
                for (int i = 0; i < length; i++)
                    destination[i] = (float)((Half*)row)[i];
                return;
            case GgmlType.BF16:
                for (int i = 0; i < length; i++)
                {
                    uint bits = (uint)((ushort*)row)[i] << 16;
                    destination[i] = BitConverter.UInt32BitsToSingle(bits);
                }
                return;
            case GgmlType.Q8_0:
                DequantQ80(row, length, destination);
                return;
            case GgmlType.Q4_K:
                DequantQ4K(row, length, destination);
                return;
            case GgmlType.Q5_K:
                DequantQ5K(row, length, destination);
                return;
            case GgmlType.Q6_K:
                DequantQ6K(row, length, destination);
                return;
            default:
                throw new TranslateGemmaException($"Unsupported GGML tensor type {(int)type}.");
        }
    }

    public static unsafe byte* RowPointer(GgufTensor tensor, byte* data, int row)
    {
        int width = tensor.RowsWidth;
        long rowBytes = ByteLength(tensor.Type, width);
        return data + row * rowBytes;
    }

    static long Blocks(long elements, int block)
    {
        if (elements % block != 0)
            throw new TranslateGemmaException($"Tensor length {elements} is not a multiple of block size {block}.");
        return elements / block;
    }

    static unsafe void DequantQ80(byte* row, int length, Span<float> dst)
    {
        int blocks = length / Qk8;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 34;
            float d = HalfToFloat(block);
            sbyte* qs = (sbyte*)(block + 2);
            int o = b * Qk8;
            for (int i = 0; i < Qk8; i++) dst[o + i] = d * qs[i];
        }
    }

    static unsafe void DequantQ4K(byte* row, int length, Span<float> dst)
    {
        int blocks = length / QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 144;
            float d = HalfToFloat(block);
            float min = HalfToFloat(block + 2);
            byte* scales = block + 4;
            byte* q = block + 16;
            int y = b * QkK;
            int iscale = 0;
            for (int j = 0; j < QkK; j += 64)
            {
                GetScaleMinK4(iscale, scales, out byte sc, out byte m);
                float d1 = d * sc;
                float m1 = min * m;
                GetScaleMinK4(iscale + 1, scales, out sc, out m);
                float d2 = d * sc;
                float m2 = min * m;
                for (int l = 0; l < 32; l++) dst[y + l] = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; l++) dst[y + 32 + l] = d2 * (q[l] >> 4) - m2;
                q += 32;
                y += 64;
                iscale += 2;
            }
        }
    }

    static unsafe void DequantQ5K(byte* row, int length, Span<float> dst)
    {
        int blocks = length / QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 176;
            float d = HalfToFloat(block);
            float min = HalfToFloat(block + 2);
            byte* scales = block + 4;
            byte* qh = block + 16;
            byte* ql = block + 48;
            int y = b * QkK;
            int iscale = 0;
            byte u1 = 1, u2 = 2;
            for (int j = 0; j < QkK; j += 64)
            {
                GetScaleMinK4(iscale, scales, out byte sc, out byte m);
                float d1 = d * sc;
                float m1 = min * m;
                GetScaleMinK4(iscale + 1, scales, out sc, out m);
                float d2 = d * sc;
                float m2 = min * m;
                for (int l = 0; l < 32; l++)
                {
                    int hi = (qh[l] & u1) != 0 ? 16 : 0;
                    dst[y + l] = d1 * ((ql[l] & 0xF) + hi) - m1;
                }
                for (int l = 0; l < 32; l++)
                {
                    int hi = (qh[l] & u2) != 0 ? 16 : 0;
                    dst[y + 32 + l] = d2 * ((ql[l] >> 4) + hi) - m2;
                }
                ql += 32;
                y += 64;
                iscale += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    static unsafe void DequantQ6K(byte* row, int length, Span<float> dst)
    {
        int blocks = length / QkK;
        for (int b = 0; b < blocks; b++)
        {
            byte* block = row + b * 210;
            byte* ql = block;
            byte* qh = block + 128;
            sbyte* sc = (sbyte*)(block + 192);
            float d = HalfToFloat(block + 208);
            int y = b * QkK;
            for (int n = 0; n < QkK; n += 128)
            {
                for (int l = 0; l < 32; l++)
                {
                    int iscale = l / 16;
                    sbyte q1 = (sbyte)(((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    sbyte q2 = (sbyte)(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    sbyte q3 = (sbyte)(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    sbyte q4 = (sbyte)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    dst[y + l] = d * sc[iscale] * q1;
                    dst[y + l + 32] = d * sc[iscale + 2] * q2;
                    dst[y + l + 64] = d * sc[iscale + 4] * q3;
                    dst[y + l + 96] = d * sc[iscale + 6] * q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    }

    static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    static unsafe void GetScaleMinK4(int j, byte* q, out byte d, out byte m)
        => GetScaleMinK4(j, new ReadOnlySpan<byte>(q, 12), out d, out m);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static unsafe float HalfToFloat(byte* p)
        => (float)Unsafe.ReadUnaligned<Half>(p);
}
