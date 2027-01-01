// Adapted from sdcb/HyMT2Sharp (Apache-2.0): packed Q4_K/Q6_K panel layout and integer GEMM microkernels.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace TranslateGemma.Kernels.Packed;

/// <summary>
/// ISA dispatch order: AVX-512 → AVX-VNNI → AVX2 → AdvSimd+SDOT (ARM64) → portable
/// <see cref="System.Numerics.Vector{T}"/> → scalar (kept for tests/reference only).
/// Setting HYMT2SHARP_FORCE_PORTABLE=1 skips the hardware paths so the
/// Vector&lt;T&gt; tier can be exercised everywhere; on ARM64 it is the tier
/// below AdvSimd rather than the only option.
/// Use these to pick a kernel, not inside one: Native AOT re-reads <see cref="ForcePortable"/> through a
/// call, which spills every vector register. Kernels test <c>Fma.IsSupported</c> and the like directly.
/// </summary>
public static class Simd
{
    public static readonly bool ForcePortable =
        Environment.GetEnvironmentVariable("HYMT2SHARP_FORCE_PORTABLE") is "1" or "true" or "TRUE";

    /// <summary>AVX-512 baseline for 512-bit kernels: F + BW + VL.</summary>
    public static bool UseAvx512 =>
        Avx512F.IsSupported && Avx512BW.IsSupported && Avx512F.VL.IsSupported && Avx512BW.VL.IsSupported && !ForcePortable;

    /// <summary>AVX-512 VBMI (<c>vpermb</c>): full-width byte lookups for codebook/tile decode.</summary>
    public static bool UseAvx512Vbmi => UseAvx512 && Avx512Vbmi.IsSupported;

    public static bool UseAvx2 => Avx2.IsSupported && !ForcePortable;
    public static bool UseAvxVnni => AvxVnni.IsSupported && !ForcePortable;
    public static bool UseAvx => Avx.IsSupported && !ForcePortable;
    public static bool UseFma => Fma.IsSupported && !ForcePortable;

    /// <summary>128-bit NEON (mandatory on ARM64; also gates TBL lookups).</summary>
    public static bool UseAdvSimd => AdvSimd.Arm64.IsSupported && !ForcePortable;

    /// <summary>ARM64 dot-product extension (SDOT/UDOT): 16 int8 MACs per instruction.</summary>
    public static bool UseDp => Dp.Arm64.IsSupported && !ForcePortable;

    /// <summary>
    /// Whether the x8 packed weight panels have a fast kernel on this machine
    /// (AVX-512/AVX2 on x86, SDOT on ARM64). Repack runs once at load, so pack
    /// whenever either kernel can consume them. AVX-512 kernels read the same
    /// canonical AVX2 panel layouts — no separate repack variant exists.
    /// </summary>
    public static bool UsePanels => UseAvx512 || UseAvx2 || UseDp;

    /// <summary>
    /// How far ahead of a streamed weight row to prefetch. Issuing a few lines per block keeps
    /// the line fill buffers busy; fetching a whole row at once overruns them and stalls the kernel.
    /// </summary>
    internal const int PrefetchDistance = 4096;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe void PrefetchAhead(byte* p, int lines)
    {
        for (int i = 0; i < lines; i++) Sse.Prefetch0(p + PrefetchDistance + i * 64);
    }
}
