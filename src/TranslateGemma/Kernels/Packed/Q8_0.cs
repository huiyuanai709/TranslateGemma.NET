using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace TranslateGemma.Kernels.Packed;

/// <summary>Lane indices used by the AVX-512 Q4_K panel kernel.</summary>
internal static class Q8_0
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<int> EvenLanes512() =>
        Vector512.Create(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<int> OddLanes512() =>
        Vector512.Create(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
}
