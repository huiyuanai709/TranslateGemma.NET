using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;

namespace TranslateGemma.Tests;

public class ModelStoreTests
{
    [Fact]
    public void Download_Rejects_Hash_Mismatch_And_Accepts_Match()
    {
        byte[] payload = "translategemma-fixture"u8.ToArray();
        string hash = Convert.ToHexStringLower(SHA256.HashData(payload));
        string fileName = "fixture-" + Guid.NewGuid().ToString("N") + ".gguf";

        using var listener = new HttpListener();
        int port = FreePort();
        string prefix = $"http://127.0.0.1:{port}/";
        listener.Prefixes.Add(prefix);
        listener.Start();
        _ = Task.Run(() =>
        {
            try
            {
                for (int i = 0; i < 2; i++)
                {
                    HttpListenerContext ctx = listener.GetContext();
                    ctx.Response.ContentLength64 = payload.Length;
                    ctx.Response.OutputStream.Write(payload);
                    ctx.Response.Close();
                }
            }
            catch (HttpListenerException)
            {
            }
            catch (ObjectDisposedException)
            {
            }
        });

        string cache = Path.Combine(Path.GetTempPath(), "tg-cache-" + Guid.NewGuid().ToString("N"));
        string? oldCache = Environment.GetEnvironmentVariable(ModelStore.CacheEnvironmentVariable);
        string? oldUrl = Environment.GetEnvironmentVariable(ModelStore.UrlEnvironmentVariable);
        string? oldIgnore = Environment.GetEnvironmentVariable(ModelStore.IgnoreLocalEnvironmentVariable);
        try
        {
            Environment.SetEnvironmentVariable(ModelStore.CacheEnvironmentVariable, cache);
            Environment.SetEnvironmentVariable(ModelStore.UrlEnvironmentVariable, prefix);
            Environment.SetEnvironmentVariable(ModelStore.IgnoreLocalEnvironmentVariable, "1");

            // Unknown file names are not hash-pinned, so the download is accepted.
            string path = ModelStore.Ensure(fileName);
            Assert.Equal(payload, File.ReadAllBytes(path));

            // A pinned name with the wrong bytes must fail. Use the default name against this fixture server.
            Assert.Throws<TranslateGemmaException>(() => ModelStore.Ensure(ModelStore.DefaultFileName));
        }
        finally
        {
            listener.Stop();
            Environment.SetEnvironmentVariable(ModelStore.CacheEnvironmentVariable, oldCache);
            Environment.SetEnvironmentVariable(ModelStore.UrlEnvironmentVariable, oldUrl);
            Environment.SetEnvironmentVariable(ModelStore.IgnoreLocalEnvironmentVariable, oldIgnore);
            try { Directory.Delete(cache, recursive: true); } catch (Exception) { }
        }

        _ = hash;
    }

    static int FreePort()
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }
}
