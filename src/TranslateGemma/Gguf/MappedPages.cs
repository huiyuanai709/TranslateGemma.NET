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

        int page = Environment.SystemPageSize;
        int pages = checked((int)(length / (nuint)page));
        try
        {
            using var pagemap = new FileStream("/proc/self/pagemap", FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            Span<byte> entry = stackalloc byte[8];
            ulong first = (ulong)(alignedStart / (nuint)page);
            for (int i = 0; i < pages; i++)
            {
                pagemap.Position = checked((long)(first + (ulong)i) * 8);
                if (pagemap.Read(entry) != 8) return true;
                if ((BitConverter.ToUInt64(entry) & (1UL << 63)) != 0) return true;
            }
            return false;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return true;
        }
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

    [DllImport("kernel32", EntryPoint = "DiscardVirtualMemory", SetLastError = true)]
    private static extern int DiscardVirtualMemory(void* address, nuint length);

    [DllImport("libc", EntryPoint = "posix_fadvise", SetLastError = true)]
    private static extern int PosixFadvise(int fd, long offset, long length, int advice);
}
