using System.Runtime.InteropServices;

namespace TranslateGemma.Gguf;

/// <summary>
/// Drops resident pages of a mapped file without unmapping it. The next read faults the bytes back in.
/// Only whole pages inside the requested range are discarded, so a neighboring tensor keeps its edge pages.
/// </summary>
internal static unsafe class MappedPages
{
    const int MadvDontNeed = 4;
    const int PosixFadvDontNeed = 4;

    public static bool Discard(SafeHandle handle, long fileOffset, byte* address, long byteLength)
    {
        if (byteLength <= 0 || fileOffset < 0) return false;
        if (!TryInterior(address, byteLength, out nuint alignedStart, out nuint length)) return false;

        if (OperatingSystem.IsWindows())
            return DiscardVirtualMemory((void*)alignedStart, length) != 0;
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS() && !OperatingSystem.IsFreeBSD())
            return false;

        if (Madvise((void*)alignedStart, length, MadvDontNeed) != 0) return false;
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsFreeBSD()) return true;

        long adviseOffset = fileOffset + (long)(alignedStart - (nuint)address);
        bool added = false;
        try
        {
            handle.DangerousAddRef(ref added);
            int fd = checked((int)handle.DangerousGetHandle());
            return PosixFadvise(fd, adviseOffset, (long)length, PosixFadvDontNeed) == 0;
        }
        finally
        {
            if (added) handle.DangerousRelease();
        }
    }

    public static bool AnyInteriorPageResident(byte* address, long byteLength)
    {
        if (!OperatingSystem.IsLinux() || byteLength <= 0) return true;
        if (!TryInterior(address, byteLength, out nuint alignedStart, out nuint length)) return true;

        int pages = checked((int)(length / (nuint)Environment.SystemPageSize));
        byte[] vec = new byte[pages];
        fixed (byte* residency = vec)
        {
            if (Mincore((void*)alignedStart, length, residency) != 0) return true;
        }
        foreach (byte bit in vec)
            if ((bit & 1) != 0) return true;
        return false;
    }

    static bool TryInterior(byte* address, long byteLength, out nuint alignedStart, out nuint length)
    {
        alignedStart = 0;
        length = 0;
        int page = Environment.SystemPageSize;
        if (page <= 0 || (page & (page - 1)) != 0) return false;

        nuint start = (nuint)address;
        nuint end = start + (nuint)byteLength;
        nuint mask = (nuint)page - 1;
        alignedStart = (start + mask) & ~mask;
        nuint alignedEnd = end & ~mask;
        if (alignedEnd <= alignedStart) return false;
        length = alignedEnd - alignedStart;
        return true;
    }

    [DllImport("libc", EntryPoint = "madvise", SetLastError = true)]
    private static extern int Madvise(void* address, nuint length, int advice);

    [DllImport("libc", EntryPoint = "mincore", SetLastError = true)]
    private static extern int Mincore(void* address, nuint length, byte* vec);

    [DllImport("kernel32", EntryPoint = "DiscardVirtualMemory", SetLastError = true)]
    private static extern int DiscardVirtualMemory(void* address, nuint length);

    [DllImport("libc", EntryPoint = "posix_fadvise", SetLastError = true)]
    private static extern int PosixFadvise(int fd, long offset, long length, int advice);
}
