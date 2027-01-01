using System.Runtime.InteropServices;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Tests;

/// <summary>Random K-quant rows, or every code and scale at its largest magnitude.</summary>
internal static unsafe class SyntheticWeights
{
    public static byte[] Q4(Random random, int k, int rows, bool max = false)
    {
        byte[] data = new byte[rows * (k / Qk.SuperBlock) * sizeof(BlockQ4K)];
        random.NextBytes(data);
        if (max) data.AsSpan().Fill(0xFF);
        foreach (ref BlockQ4K block in MemoryMarshal.Cast<byte, BlockQ4K>(data))
        {
            block.D = HalfBits.FromSingle(0.001f + random.NextSingle() * 0.01f);
            block.Dmin = HalfBits.FromSingle(random.NextSingle() * 0.01f);
        }
        return data;
    }

    public static byte[] Q6(Random random, int k, int rows, bool max = false)
    {
        byte[] data = new byte[rows * (k / Qk.SuperBlock) * sizeof(BlockQ6K)];
        random.NextBytes(data);
        if (max) data.AsSpan().Fill(0xFF);
        foreach (ref BlockQ6K block in MemoryMarshal.Cast<byte, BlockQ6K>(data))
        {
            block.D = HalfBits.FromSingle(0.0001f + random.NextSingle() * 0.001f);
            for (int i = 0; max && i < 16; i++) block.Scales[i] = i % 3 == 0 ? (sbyte)-128 : (sbyte)127;
        }
        return data;
    }
}
