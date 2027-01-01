namespace TranslateGemma.Kernels;

/// <summary>
/// Persistent workers for row-parallel matmul. Avoids starting a new Parallel.For team on every layer.
/// </summary>
internal static class RowWorkers
{
    static readonly int WorkerCount = Math.Max(1, Environment.ProcessorCount);
    static readonly ManualResetEventSlim[] Ready = CreateEvents();
    static readonly Thread[] Threads = Start();
    static int KeepAlive => Threads.Length;
    static readonly ManualResetEventSlim Done = new(false);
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
        for (int i = 0; i < events.Length; i++) events[i] = new ManualResetEventSlim(false);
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

    static readonly object Gate = new();
}
