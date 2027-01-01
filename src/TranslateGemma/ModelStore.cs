using System.Collections.Concurrent;
using System.Security.Cryptography;

namespace TranslateGemma;

/// <summary>Progress of a model download.</summary>
/// <param name="FileName">Model file being downloaded.</param>
/// <param name="Received">Bytes received so far.</param>
/// <param name="Total">Total bytes, if the server reported a length.</param>
/// <param name="Stage">"start", "progress", "done" or "failed".</param>
/// <param name="Detail">Source URL, destination path, or error text.</param>
public readonly record struct ModelDownloadProgress(string FileName, long Received, long? Total, string Stage, string Detail);

/// <summary>
/// Locates TranslateGemma GGUF files and downloads missing ones on demand.
/// A file is taken from a local models/ directory, then the per-user cache, and otherwise
/// downloaded into the cache and checked against the pinned SHA-256 before it is used.
/// </summary>
public static class ModelStore
{
    /// <summary>Overrides the cache directory.</summary>
    public const string CacheEnvironmentVariable = "TRANSLATEGEMMA_CACHE";
    /// <summary>Overrides the download base URL. The file name is appended.</summary>
    public const string UrlEnvironmentVariable = "TRANSLATEGEMMA_MODEL_URL";
    /// <summary>Set to 1 to ignore local models/ directories.</summary>
    public const string IgnoreLocalEnvironmentVariable = "TRANSLATEGEMMA_IGNORE_LOCAL_MODELS";

    /// <summary>Default quantized checkpoint. Q4_K_M keeps the download near 2.5 GB.</summary>
    public const string DefaultFileName = "translategemma-4b-it.Q4_K_M.gguf";

    /// <summary>Directory for repacked panel caches, beside the model cache.</summary>
    public static string PanelCacheDirectory
    {
        get
        {
            string models = CacheDirectory;
            string? parent = Path.GetDirectoryName(models);
            return Path.Combine(string.IsNullOrEmpty(parent) ? models : parent, "panels");
        }
    }

    /// <summary>Hugging Face source for the default and optional checkpoints.</summary>
    public const string HuggingFaceBase = "https://huggingface.co/mradermacher/translategemma-4b-it-GGUF/resolve/main/";

    /// <summary>SHA-256 of each supported model file, matching packaging/models.sha256.</summary>
    public static readonly IReadOnlyDictionary<string, string> Sha256 = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["translategemma-4b-it.Q4_K_M.gguf"] = "81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330",
        ["translategemma-4b-it.Q5_K_M.gguf"] = "99427db6ae562d52f63d9d4e87b038692dc2821087088d0fc5c9c4151432f3d1",
        ["translategemma-4b-it.Q8_0.gguf"] = "f5006ddf207becaace1668113a61b31cf8b2e03f0f0baa0d1ca37eb8371d4bc1",
    };

    static readonly HttpClient Http = CreateClient();
    static readonly ConcurrentDictionary<string, object> Locks = new(StringComparer.Ordinal);

    static HttpClient CreateClient()
    {
        var client = new HttpClient { Timeout = TimeSpan.FromMinutes(60) };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("TranslateGemma.NET");
        return client;
    }

    /// <summary>
    /// Per-user cache directory:
    /// Windows %LOCALAPPDATA%\TranslateGemma\models, macOS ~/Library/Caches/TranslateGemma/models,
    /// Linux $XDG_CACHE_HOME/translategemma/models or ~/.cache/translategemma/models.
    /// TRANSLATEGEMMA_CACHE overrides it.
    /// </summary>
    public static string CacheDirectory
    {
        get
        {
            string? env = Environment.GetEnvironmentVariable(CacheEnvironmentVariable);
            if (!string.IsNullOrWhiteSpace(env)) return Path.GetFullPath(env);
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (OperatingSystem.IsWindows())
            {
                string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                if (string.IsNullOrEmpty(local)) local = Path.Combine(home, "AppData", "Local");
                return Path.Combine(local, "TranslateGemma", "models");
            }
            if (OperatingSystem.IsMacOS())
                return Path.Combine(home, "Library", "Caches", "TranslateGemma", "models");
            string? xdg = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
            string root = !string.IsNullOrWhiteSpace(xdg) && Path.IsPathRooted(xdg) ? xdg : Path.Combine(home, ".cache");
            return Path.Combine(root, "translategemma", "models");
        }
    }

    /// <summary>Download sources, in order.</summary>
    public static IReadOnlyList<string> DownloadBases
    {
        get
        {
            string? env = Environment.GetEnvironmentVariable(UrlEnvironmentVariable);
            if (!string.IsNullOrWhiteSpace(env))
                return [env.EndsWith('/') ? env : env + "/"];
            return [HuggingFaceBase];
        }
    }

    static bool IgnoreLocal => Environment.GetEnvironmentVariable(IgnoreLocalEnvironmentVariable) == "1";

    /// <summary>Local models/ directories that exist, in search order.</summary>
    public static List<string> LocalModelDirectories(string? baseDirectory = null, string? currentDirectory = null)
    {
        var result = new List<string>();
        if (IgnoreLocal) return result;
        baseDirectory ??= AppContext.BaseDirectory;
        currentDirectory ??= Directory.GetCurrentDirectory();
        foreach (string start in new[] { baseDirectory, currentDirectory })
        {
            string? dir;
            try { dir = Path.GetFullPath(start); }
            catch (Exception) { continue; }
            for (int depth = 0; dir is not null && depth < 8; depth++)
            {
                string candidate = Path.Combine(dir, "models");
                if (Directory.Exists(candidate) && !result.Contains(candidate))
                    result.Add(candidate);
                dir = Path.GetDirectoryName(dir);
            }
        }
        return result;
    }

    /// <summary>Returns the path of a model if it is already available locally or in the cache, else null.</summary>
    public static string? FindExisting(string fileName)
    {
        foreach (string dir in LocalModelDirectories())
        {
            string path = Path.Combine(dir, fileName);
            if (File.Exists(path) && new FileInfo(path).Length > 0) return path;
        }
        string cached = Path.Combine(CacheDirectory, fileName);
        if (File.Exists(cached) && CacheIsValid(cached, fileName)) return cached;
        return null;
    }

    /// <summary>Returns the path of a model, downloading it into the cache if needed.</summary>
    public static string Ensure(string fileName, Action<ModelDownloadProgress>? progress = null)
    {
        ValidateFileName(fileName);
        string? existing = FindExisting(fileName);
        if (existing is not null) return existing;

        lock (Locks.GetOrAdd(fileName, _ => new object()))
        {
            existing = FindExisting(fileName);
            if (existing is not null) return existing;
            return Download(fileName, progress);
        }
    }

    /// <summary>Human-readable progress line.</summary>
    public static string Describe(ModelDownloadProgress progress)
    {
        static string Mb(long bytes) => (bytes / 1048576.0).ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        return progress.Stage switch
        {
            "start" => $"Downloading {progress.FileName} from {progress.Detail} ...",
            "progress" => progress.Total is long total && total > 0
                ? $"Downloading {progress.FileName}: {Mb(progress.Received)} / {Mb(total)} MB ({progress.Received * 100 / total}%)"
                : $"Downloading {progress.FileName}: {Mb(progress.Received)} MB",
            "done" => $"Downloaded {progress.FileName} to {progress.Detail}",
            _ => $"Download of {progress.FileName} failed: {progress.Detail}",
        };
    }

    static void ValidateFileName(string fileName)
    {
        if (string.IsNullOrWhiteSpace(fileName)
            || fileName.Contains('/')
            || fileName.Contains('\\')
            || fileName.Contains(':')
            || fileName.Contains("..", StringComparison.Ordinal))
            throw new ArgumentException("Invalid model file name.", nameof(fileName));
    }

    static bool CacheIsValid(string path, string fileName)
    {
        try
        {
            if (new FileInfo(path).Length == 0) return false;
            if (!Sha256.TryGetValue(fileName, out string? expected)) return true;
            return string.Equals(HashFile(path), expected, StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception)
        {
            return false;
        }
    }

    static string HashFile(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    static string Download(string fileName, Action<ModelDownloadProgress>? progress)
    {
        string cache = CacheDirectory;
        var errors = new List<string>();
        try
        {
            Directory.CreateDirectory(cache);
        }
        catch (Exception ex)
        {
            throw new TranslateGemmaException($"Model {fileName} is not available locally and the cache directory {cache} cannot be created: {ex.Message}");
        }

        string destination = Path.Combine(cache, fileName);
        foreach (string basis in DownloadBases)
        {
            string url = basis + fileName;
            string partial = Path.Combine(cache, $"{fileName}.{Guid.NewGuid():N}.partial");
            try
            {
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "start", url));
                string hash = Fetch(url, partial, fileName, progress);
                if (Sha256.TryGetValue(fileName, out string? expected) && !string.Equals(hash, expected, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"SHA-256 mismatch (got {hash}, expected {expected})");
                File.Move(partial, destination, overwrite: true);
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "done", destination));
                return destination;
            }
            catch (Exception ex)
            {
                string message = ex is TaskCanceledException ? "timed out" : ex.Message;
                errors.Add($"{url}: {message}");
                progress?.Invoke(new ModelDownloadProgress(fileName, 0, null, "failed", $"{url}: {message}"));
            }
            finally
            {
                try { if (File.Exists(partial)) File.Delete(partial); } catch (Exception) { }
            }
        }

        throw new TranslateGemmaException(
            $"Model {fileName} was not found locally and could not be downloaded. Checked local models/ folders and the cache {cache}. "
            + string.Join("; ", errors)
            + $". Connect to the internet and try again, or put {fileName} in a models/ folder next to the program or in {cache}.");
    }

    static string Fetch(string url, string partial, string fileName, Action<ModelDownloadProgress>? progress)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        using HttpResponseMessage response = Http.Send(request, HttpCompletionOption.ResponseHeadersRead);
        if (!response.IsSuccessStatusCode)
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}");
        long? total = response.Content.Headers.ContentLength;
        using Stream input = response.Content.ReadAsStream();
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using (FileStream output = new(partial, FileMode.CreateNew, FileAccess.Write, FileShare.None))
        {
            byte[] buffer = new byte[128 * 1024];
            long received = 0;
            long lastReport = 0;
            int n;
            while ((n = input.Read(buffer, 0, buffer.Length)) > 0)
            {
                output.Write(buffer, 0, n);
                sha.AppendData(buffer, 0, n);
                received += n;
                if (progress is not null && received - lastReport >= 1024 * 1024)
                {
                    lastReport = received;
                    progress(new ModelDownloadProgress(fileName, received, total, "progress", url));
                }
            }
            output.Flush(flushToDisk: true);
            if (received == 0) throw new InvalidDataException("empty response");
            if (total is long expected && expected != received)
                throw new InvalidDataException($"incomplete download ({received} of {expected} bytes)");
        }
        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }
}
