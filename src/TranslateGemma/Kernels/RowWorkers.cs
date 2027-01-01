namespace TranslateGemma.Kernels;

/// <summary>
/// Persistent workers for row-parallel matmul. Avoids starting a new Parallel.For team on every layer.
/// </summary>
internal static class RowWorkers
{
    /// <summary>
    /// Decode dispatches about 137 short jobs per token. Spinning across the gap between two of them
    /// (the wait yields, and gives up after a millisecond or so) is cheaper than a kernel sleep and wake.
    /// </summary>
    const int SpinCount = 2000;

    static readonly int WorkerCount = Math.Max(1, Environment.ProcessorCount);
    static readonly ManualResetEventSlim[] Ready = CreateEvents();
    static readonly Thread[] Threads = Start();
    static int KeepAlive => Threads.Length;
    static readonly ManualResetEventSlim Done = new(false, SpinCount);
    static Action<int>? _job;
    static int _workers;
    static int _finished;

    static Thread[] Start()
    {
        var threads = new Thread[WorkerCount];
        for (int i = 0; i < WorkerCount; i++)
        {
            int index = i;
            threads[i] = new Thread(() => Loop(index))
            {
                IsBackground = true,
                Name = "TranslateGemma.MatMul." + index,
            };
            threads[i].Start();
        }
        return threads;
    }

    static ManualResetEventSlim[] CreateEvents()
    {
        var events = new ManualResetEventSlim[WorkerCount];
        for (int i = 0; i < events.Length; i++) events[i] = new ManualResetEventSlim(false, SpinCount);
        return events;
    }

    static void Loop(int index)
    {
        while (true)
        {
            Ready[index].Wait();
            Ready[index].Reset();
            _job!(index);
            if (Interlocked.Increment(ref _finished) == _workers)
                Done.Set();
        }
    }

    public static int Count => WorkerCount;

    public static void Run(int workers, Action<int> job)
    {
        if (workers <= 1)
        {
            job(0);
            return;
        }

        lock (Gate)
        {
            _job = job;
            _workers = workers;
            _finished = 0;
            Done.Reset();
            // Worker 0 runs on the caller so the pool only wakes the other threads.
            for (int i = 1; i < workers; i++) Ready[i].Set();
            job(0);
            if (Interlocked.Increment(ref _finished) != workers)
                Done.Wait();
            _job = null;
        }
    }

    /// <summary>Runs <paramref name="body"/> for every index, handing out one at a time.</summary>
    public static void RunItems(int items, int minimum, Action<int> body)
    {
        int workers = items >= minimum ? Math.Min(WorkerCount, items) : 1;
        if (workers <= 1)
        {
            for (int i = 0; i < items; i++) body(i);
            return;
        }

        int cursor = 0;
        Run(workers, _ =>
        {
            for (int i = Interlocked.Increment(ref cursor) - 1; i < items; i = Interlocked.Increment(ref cursor) - 1)
                body(i);
        });
    }

    /// <summary>Runs <paramref name="body"/> over one contiguous [start, end) range per worker.</summary>
    public static void RunRanges(int items, int minimum, Action<int, int> body)
    {
        int workers = items >= minimum ? Math.Min(WorkerCount, items) : 1;
        if (workers <= 1)
        {
            body(0, items);
            return;
        }

        Run(workers, worker => body((int)((long)worker * items / workers), (int)((long)(worker + 1) * items / workers)));
    }

    static readonly object Gate = new();
}
