using System.Runtime.InteropServices;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Kernels;

/// <summary>
/// Activation and padding buffers for one matmul caller. A model owns one scratch and binds it
/// for the duration of a generate call, so two translators on different threads cannot overwrite
/// each other's quantized rows. Tests that call the kernels directly use a thread-local scratch.
/// </summary>
internal sealed unsafe class MatMulScratch : IDisposable
{
    [ThreadStatic] static MatMulScratch? _fallback;
    [ThreadStatic] static MatMulScratch? _bound;

    public static MatMulScratch Current => _bound ?? (_fallback ??= new MatMulScratch());

    public static MatMulScratch? Bind(MatMulScratch scratch)
    {
        MatMulScratch? previous = _bound;
        _bound = scratch;
        return previous;
    }

    public static void Restore(MatMulScratch? previous) => _bound = previous;

    BlockQ8K* _gemvQ8;
    int _gemvQ8Bytes;
    BlockQ8Kx4* _prefillQ8;
    nuint _prefillQ8Bytes;
    float* _padX, _padY, _padY1, _padY2;
    nuint _padXBytes, _padYBytes, _padY1Bytes, _padY2Bytes;
    BlockQ8Kx4Vnni* _quads;
    BlockQ8KVnni* _rows;
    nuint _quadBytes, _rowBytes;
    sbyte[]? _q8;
    float[]? _q8Scales;
    int[]? _q8Sums;
    readonly float[]?[] _dequant = new float[RowWorkers.Count][];
    bool _disposed;

    public BlockQ8K* GemvQ8(int k)
    {
        int bytes = Q8K.RowBytes(k);
        if (_gemvQ8Bytes < bytes)
        {
            if (_gemvQ8 != null) NativeMemory.Free(_gemvQ8);
            _gemvQ8 = (BlockQ8K*)NativeMemory.Alloc((nuint)bytes);
            _gemvQ8Bytes = bytes;
        }
        return _gemvQ8;
    }

    public BlockQ8Kx4* PrefillQ8(nuint bytes)
    {
        if (_prefillQ8Bytes < bytes)
        {
            if (_prefillQ8 != null) NativeMemory.Free(_prefillQ8);
            _prefillQ8 = (BlockQ8Kx4*)NativeMemory.Alloc(bytes);
            _prefillQ8Bytes = bytes;
        }
        return _prefillQ8;
    }

    public float* PadX(nuint bytes) => Rent(ref _padX, ref _padXBytes, bytes);
    public float* PadY(nuint bytes) => Rent(ref _padY, ref _padYBytes, bytes);
    public float* PadY1(nuint bytes) => Rent(ref _padY1, ref _padY1Bytes, bytes);
    public float* PadY2(nuint bytes) => Rent(ref _padY2, ref _padY2Bytes, bytes);

    public BlockQ8Kx4Vnni* Quads(nuint bytes) => RentAligned(ref _quads, ref _quadBytes, bytes);
    public BlockQ8KVnni* Rows(nuint bytes) => RentAligned(ref _rows, ref _rowBytes, bytes);

    public void EnsureQ8(int k, int blocks)
    {
        if (_q8 is null || _q8.Length < k) _q8 = new sbyte[k];
        if (_q8Scales is null || _q8Scales.Length < blocks) _q8Scales = new float[blocks];
        if (_q8Sums is null || _q8Sums.Length < blocks * 8) _q8Sums = new int[blocks * 8];
    }

    public sbyte[] Q8 => _q8!;
    public float[] Q8Scales => _q8Scales!;
    public int[] Q8Sums => _q8Sums!;

    public float[] Dequant(int worker, int length)
    {
        float[]? scratch = _dequant[worker];
        if (scratch is null || scratch.Length < length)
            _dequant[worker] = scratch = new float[length];
        return scratch;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gemvQ8 != null) NativeMemory.Free(_gemvQ8);
        if (_prefillQ8 != null) NativeMemory.Free(_prefillQ8);
        if (_padX != null) NativeMemory.Free(_padX);
        if (_padY != null) NativeMemory.Free(_padY);
        if (_padY1 != null) NativeMemory.Free(_padY1);
        if (_padY2 != null) NativeMemory.Free(_padY2);
        NativeMemory.AlignedFree(_quads);
        NativeMemory.AlignedFree(_rows);
        _gemvQ8 = null;
        _prefillQ8 = null;
        _padX = _padY = _padY1 = _padY2 = null;
        _quads = null;
        _rows = null;
        _q8 = null;
        _q8Scales = null;
        _q8Sums = null;
        Array.Clear(_dequant);
    }

    static float* Rent(ref float* slot, ref nuint held, nuint bytes)
    {
        if (held < bytes)
        {
            if (slot != null) NativeMemory.Free(slot);
            slot = (float*)NativeMemory.Alloc(bytes);
            held = bytes;
        }
        return slot;
    }

    static T* RentAligned<T>(ref T* slot, ref nuint held, nuint bytes) where T : unmanaged
    {
        if (bytes == 0) bytes = 64;
        if (held < bytes)
        {
            NativeMemory.AlignedFree(slot);
            slot = (T*)NativeMemory.AlignedAlloc(bytes, 64);
            held = bytes;
        }
        return slot;
    }
}
