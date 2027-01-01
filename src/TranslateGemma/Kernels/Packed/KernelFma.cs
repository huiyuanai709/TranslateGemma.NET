using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// FMA choice inside a packed kernel. The JIT keeps AVX2 fast when the check is
/// <see cref="Simd.UseFma"/>. Native AOT turns that getter into a call and spills
/// vector registers, so the published binary tests <see cref="Fma.IsSupported"/>.
/// </summary>
internal interface IKernelFma
{
    static abstract bool Enabled { get; }
}

internal readonly struct JitKernelFma : IKernelFma
{
    public static bool Enabled
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Simd.UseFma;
    }
}

internal readonly struct AotKernelFma : IKernelFma
{
    public static bool Enabled
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Fma.IsSupported;
    }
}
