using System.Runtime.InteropServices;

namespace TranslateGemma.Kernels.Packed;

/// <summary>Native repacked copy of one weight tensor. Only the layout the running CPU uses is set.</summary>
internal sealed unsafe class PackedPanel : IDisposable
{
    public BlockQ4Kx8* Q4 { get; init; }
    public BlockQ4Kx8Meta* Meta { get; init; }
    public BlockQ6Kx8* Q6 { get; init; }
    public BlockQ4Kx8Vnni* Q4Vnni { get; init; }
    public BlockQ6Kx8Vnni* Q6Vnni { get; init; }

    /// <summary>Mapped panels point into a cache file and are released with that mapping.</summary>
    public bool Mapped { get; init; }

    bool _disposed;

    /// <summary>Cache-line aligned, so vector loads of the weights never split a line.</summary>
    public static T* Alloc<T>(int groups, int blocks) where T : unmanaged =>
        (T*)NativeMemory.AlignedAlloc((nuint)groups * (nuint)blocks * (nuint)sizeof(T), 64);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (Mapped) return;
        NativeMemory.AlignedFree(Q4);
        NativeMemory.AlignedFree(Meta);
        NativeMemory.AlignedFree(Q6);
        NativeMemory.AlignedFree(Q4Vnni);
        NativeMemory.AlignedFree(Q6Vnni);
    }
}
