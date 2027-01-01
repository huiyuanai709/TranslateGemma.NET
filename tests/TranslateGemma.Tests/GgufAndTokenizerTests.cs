using TranslateGemma.Gguf;
using TranslateGemma.Tokenizer;

namespace TranslateGemma.Tests;

public class GgufAndTokenizerTests
{
    [Fact]
    public void Reader_Loads_Metadata_And_F32_Tensor()
    {
        string path = Path.Combine(Path.GetTempPath(), $"tg-{Guid.NewGuid():N}.gguf");
        try
        {
            float[] values = [1.5f, -2f, 3.25f, 4f];
            byte[] data = new byte[values.Length * 4];
            Buffer.BlockCopy(values, 0, data, 0, data.Length);
            GgufWriter.Write(path,
                new Dictionary<string, object>
                {
                    ["general.architecture"] = "gemma3",
                    ["answer"] = 42u,
                },
                [new GgufWriter.TensorSpec("norm.weight", 0, [4], data)]);

            using GgufFile file = GgufFile.Open(path);
            Assert.Equal("gemma3", file.GetString("general.architecture"));
            Assert.Equal(42, file.GetInt("answer", 0));
            GgufTensor tensor = file.Require("norm.weight");
            Assert.Equal(GgmlType.F32, tensor.Type);
            float[] loaded = new float[4];
            unsafe { new ReadOnlySpan<float>(file.Data(tensor), 4).CopyTo(loaded); }
            Assert.Equal(values, loaded);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void Tokenizer_Merges_By_Score_And_Splits_Special_Tokens()
    {
        string[] tokens =
        [
            "<pad>", "<eos>", "<bos>", "<unk>",
            "a", "b", "ab", "▁", "\n", "<start_of_turn>",
        ];
        float[] scores = [-1000, -1000, -1000, -1000, -1, -1, 5, 0, 0, 0];
        int[] types = [3, 3, 3, 3, 1, 1, 1, 1, 4, 3];
        GemmaTokenizer tokenizer = GemmaTokenizer.CreateForTests(tokens, scores, types, addBos: true);

        List<int> merged = tokenizer.Encode("ab", addBos: false);
        Assert.Equal([6], merged);

        List<int> special = tokenizer.Encode("<start_of_turn>ab\n", addBos: true);
        Assert.Equal(2, special[0]);
        Assert.Contains(9, special);
        Assert.Contains(6, special);
        Assert.Contains(8, special);

        Assert.Equal("ab", tokenizer.Decode([6], skipSpecial: true));
    }

    [Fact]
    public void Chat_Template_Matches_Official_Text_Prompt()
    {
        string prompt = ChatTemplate.RenderTextTranslation("cs", "de-DE", "V nejhorším případě i k prasknutí čočky.");
        Assert.StartsWith("<start_of_turn>user\nYou are a professional Czech (cs) to German (de-DE) translator.", prompt);
        Assert.Contains("Produce only the German translation, without any additional explanations or commentary.", prompt);
        Assert.Contains("Please translate the following Czech text into German:\n\n\n", prompt);
        Assert.EndsWith("V nejhorším případě i k prasknutí čočky.<end_of_turn>\n<start_of_turn>model\n", prompt);
        Assert.DoesNotContain("<bos>", prompt);
    }

    [Fact]
    public void Language_Aliases_Resolve_To_Template_Codes()
    {
        Assert.Equal("zh-Hans", Languages.Resolve("zh_CN"));
        Assert.Equal("zh-Hant", Languages.Resolve("zh-HK"));
        Assert.Equal("en", Languages.Resolve("en-US"));
        Assert.Equal("de-DE", Languages.Resolve("de-DE"));
        Assert.Throws<TranslateGemmaException>(() => Languages.Resolve("not-a-language"));
    }

    [Fact]
    public void Packaging_Hashes_Match_ModelStore()
    {
        string root = FindRoot();
        foreach (string line in File.ReadAllLines(Path.Combine(root, "packaging", "models.sha256")))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            Assert.True(ModelStore.Sha256.TryGetValue(parts[1], out string? hash), parts[1]);
            Assert.Equal(parts[0], hash);
        }
    }

    static string FindRoot()
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            if (File.Exists(Path.Combine(dir, "TranslateGemma.slnx"))) return dir;
            dir = Path.GetDirectoryName(dir);
        }
        return "/workspace";
    }
}
