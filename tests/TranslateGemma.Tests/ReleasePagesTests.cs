using TranslateGemma.Gguf;
using TranslateGemma.Kernels;
using TranslateGemma.Kernels.Packed;

namespace TranslateGemma.Tests;

[Collection(NativeKernelCollection.Name)]
public sealed unsafe class ReleasePagesTests : IDisposable
{
    const int K = 256;
    const int Rows = 256;
    readonly string _path = Path.Combine(Path.GetTempPath(), $"tg-release-{Guid.NewGuid():N}.gguf");

    public ReleasePagesTests()
    {
        var random = new Random(11);
        GgufWriter.Write(_path, new Dictionary<string, object> { ["general.architecture"] = "gemma3" },
        [
            new("token_embd.weight", (uint)GgmlType.Q6_K, [K, Rows], SyntheticWeights.Q6(random, K, Rows)),
            new("blk.0.attn_q.weight", (uint)GgmlType.Q4_K, [K, Rows], SyntheticWeights.Q4(random, K, Rows)),
            new("blk.0.ffn_down.weight", (uint)GgmlType.Q5_K, [K, Rows], new byte[GgmlQuant.ByteLength(GgmlType.Q5_K, K * Rows)]),
        ]);
    }

    public void Dispose() => File.Delete(_path);

    [Fact]
    public void Packed_Weight_Pages_Are_Released_Only_When_Decode_Reads_Panels()
    {
        if (!Simd.UsePanels) return;
        using GgufFile file = GgufFile.Open(_path);
        GgufTensor weight = file.Require("blk.0.attn_q.weight");
        GgufTensor embedding = file.Require("token_embd.weight");
        GgufTensor fallback = file.Require("blk.0.ffn_down.weight");
        byte[] weightBefore = Copy(file, weight);
        byte[] embeddingBefore = Copy(file, embedding);
        byte[] fallbackBefore = Copy(file, fallback);
        float[] embedBefore = Embed(file, embedding, 7);

        PackedMatMul.EnsurePanel(file, weight);
        PackedMatMul.EnsurePanel(file, embedding);

        bool vnni = GemmVnni.IsSupported;
        Assert.Equal(vnni, weight.SourcePagesReleased);
        Assert.False(embedding.SourcePagesReleased);
        Assert.False(fallback.SourcePagesReleased);
        if (vnni && OperatingSystem.IsLinux())
            Assert.False(file.SourcePagesResident(weight));
        Assert.True(file.SourcePagesResident(embedding));
        Assert.True(file.SourcePagesResident(fallback));

        Assert.Equal(weightBefore, Copy(file, weight));
        Assert.Equal(embeddingBefore, Copy(file, embedding));
        Assert.Equal(fallbackBefore, Copy(file, fallback));
        Assert.Equal(embedBefore, Embed(file, embedding, 7));
    }

    [Fact]
    public void Panel_Cache_Hit_Releases_Weight_Pages_And_Keeps_Embedding_Lookup()
    {
        if (!Simd.UsePanels) return;
        string cache = Path.Combine(Path.GetTempPath(), $"tg-release-{Guid.NewGuid():N}.panels");
        try
        {
            using (GgufFile built = GgufFile.Open(_path))
                PanelCache.Prepare(built, cache);

            using GgufFile mapped = GgufFile.Open(_path);
            Assert.True(PanelCache.TryAttach(mapped, cache));
            GgufTensor weight = mapped.Require("blk.0.attn_q.weight");
            GgufTensor embedding = mapped.Require("token_embd.weight");
            float[] embedBefore;
            using (GgufFile fresh = GgufFile.Open(_path))
                embedBefore = Embed(fresh, fresh.Require("token_embd.weight"), 19);

            bool vnni = GemmVnni.IsSupported;
            Assert.Equal(vnni, weight.SourcePagesReleased);
            Assert.False(embedding.SourcePagesReleased);
            if (vnni && OperatingSystem.IsLinux())
                Assert.False(mapped.SourcePagesResident(weight));
            Assert.Equal(embedBefore, Embed(mapped, embedding, 19));
            Assert.True(mapped.SourcePagesResident(embedding));
        }
        finally
        {
            if (File.Exists(cache)) File.Delete(cache);
        }
    }

    [Fact]
    public void Real_Embedding_Lookup_Matches_After_Weight_Pages_Are_Released()
    {
        string? path = RealModel();
        if (path is null || !Simd.UsePanels) return;

        using GgufFile file = GgufFile.Open(path);
        GgufTensor embedding = file.Require("token_embd.weight");
        GgufTensor weight = file.Require("blk.0.attn_q.weight");
        float[] embedBefore = Embed(file, embedding, 105);
        float[] weightRow = Dequant(file, weight, 3);

        PackedMatMul.EnsurePanel(file, weight);
        PackedMatMul.EnsurePanel(file, embedding);

        Assert.Equal(GemmVnni.IsSupported, weight.SourcePagesReleased);
        Assert.False(embedding.SourcePagesReleased);
        if (GemmVnni.IsSupported && OperatingSystem.IsLinux())
            Assert.False(file.SourcePagesResident(weight));
        Assert.True(file.SourcePagesResident(embedding));
        Assert.Equal(embedBefore, Embed(file, embedding, 105));
        Assert.Equal(weightRow, Dequant(file, weight, 3));
    }

    static string? RealModel()
    {
        string? env = Environment.GetEnvironmentVariable("TRANSLATEGEMMA_TEST_MODEL");
        if (!string.IsNullOrWhiteSpace(env) && File.Exists(env)) return env;
        const string local = "/tmp/tg-models/translategemma-4b-it.Q4_K_M.gguf";
        return File.Exists(local) ? local : null;
    }

    static byte[] Copy(GgufFile file, GgufTensor tensor)
    {
        byte[] bytes = new byte[tensor.ByteLength];
        new ReadOnlySpan<byte>(file.Data(tensor), bytes.Length).CopyTo(bytes);
        return bytes;
    }

    static float[] Embed(GgufFile file, GgufTensor embedding, int token)
    {
        float[] row = new float[embedding.RowsWidth];
        QuantMatMul.Embed(file, embedding, token, row);
        return row;
    }

    static float[] Dequant(GgufFile file, GgufTensor tensor, int row)
    {
        float[] values = new float[tensor.RowsWidth];
        GgmlQuant.DequantizeRow(tensor.Type, GgmlQuant.RowPointer(tensor, file.Data(tensor), row), tensor.RowsWidth, values);
        return values;
    }
}
