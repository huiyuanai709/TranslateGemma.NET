using TranslateGemma.Gguf;
using TranslateGemma.Tokenizer;

namespace TranslateGemma.Tests;

/// <summary>
/// Checks against the real Q4_K_M checkpoint when TRANSLATEGEMMA_TEST_MODEL points at it.
/// CI does not download the multi-gigabyte file, so these tests skip in that case.
/// </summary>
public class RealModelTests
{
    static string? ModelPath()
    {
        string? env = Environment.GetEnvironmentVariable("TRANSLATEGEMMA_TEST_MODEL");
        if (!string.IsNullOrWhiteSpace(env) && File.Exists(env)) return env;
        const string local = "/tmp/tg-models/translategemma-4b-it.Q4_K_M.gguf";
        return File.Exists(local) ? local : null;
    }

    [Fact]
    public void Real_Gguf_Metadata_And_Dequant_Are_Finite()
    {
        string? path = ModelPath();
        if (path is null) return;

        using GgufFile file = GgufFile.Open(path);
        Assert.Equal("gemma3", file.GetString("general.architecture"));
        Assert.Equal(34, file.GetInt("gemma3.block_count", 0));
        Assert.Equal(2560, file.GetInt("gemma3.embedding_length", 0));
        Assert.Equal(1024, file.GetInt("gemma3.attention.sliding_window", 0));

        GgufTensor embedding = file.Require("token_embd.weight");
        Assert.Equal(GgmlType.Q6_K, embedding.Type);
        float[] row = new float[embedding.RowsWidth];
        unsafe
        {
            byte* ptr = GgmlQuant.RowPointer(embedding, file.Data(embedding), 0);
            GgmlQuant.DequantizeRow(embedding.Type, ptr, embedding.RowsWidth, row);
        }
        Assert.All(row, v => Assert.True(float.IsFinite(v)));
        Assert.InRange(row[0], 0.0107f, 0.0108f);
        Assert.InRange(row[1], 0.0021f, 0.0022f);

        GgufTensor query = file.Require("blk.0.attn_q.weight");
        Assert.Equal(GgmlType.Q4_K, query.Type);
        float[] qrow = new float[query.RowsWidth];
        unsafe
        {
            byte* ptr = GgmlQuant.RowPointer(query, file.Data(query), 0);
            GgmlQuant.DequantizeRow(query.Type, ptr, query.RowsWidth, qrow);
        }
        Assert.InRange(qrow[0], 0.0173f, 0.0174f);
    }

    [Fact]
    public void Real_Tokenizer_Encodes_Chat_Control_Tokens()
    {
        string? path = ModelPath();
        if (path is null) return;

        using GgufFile file = GgufFile.Open(path);
        GemmaTokenizer tokenizer = GemmaTokenizer.Load(file);
        string prompt = ChatTemplate.RenderTextTranslation("en", "de", "Hello");
        List<int> ids = tokenizer.Encode(prompt, addBos: true);
        Assert.Equal(tokenizer.BosId, ids[0]);
        Assert.Contains(105, ids); // <start_of_turn>
        Assert.Contains(106, ids); // <end_of_turn>
        Assert.True(ids.Count > 20);
        string decoded = tokenizer.Decode(ids, skipSpecial: false);
        Assert.Contains("Hello", decoded);
        Assert.Contains("<start_of_turn>", decoded);
    }
}
