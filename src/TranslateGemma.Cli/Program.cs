using TranslateGemma;

static int Usage()
{
    Console.Error.WriteLine("usage:");
    Console.Error.WriteLine("  TranslateGemma.Cli --from <lang> --to <lang> [text]");
    Console.Error.WriteLine("  TranslateGemma.Cli --from <lang> --to <lang> --file <path>");
    Console.Error.WriteLine("  TranslateGemma.Cli --list-languages");
    Console.Error.WriteLine("options:");
    Console.Error.WriteLine("  --model <file.gguf>   use this checkpoint instead of the default Q4_K_M download");
    Console.Error.WriteLine("  --quant q4|q5|q8      choose the downloaded checkpoint (default q4)");
    Console.Error.WriteLine("  --max-tokens <n>      maximum generated tokens (default 512)");
    Console.Error.WriteLine("  --stream              print the translation as it is generated");
    Console.Error.WriteLine("If text is omitted and stdin is redirected, the source text is read from stdin.");
    return 1;
}

static void ReportDownload(ModelDownloadProgress progress)
{
    if (progress.Stage == "progress")
    {
        if (Console.IsErrorRedirected) return;
        Console.Error.Write("\r" + ModelStore.Describe(progress) + "   ");
        return;
    }
    if (!Console.IsErrorRedirected) Console.Error.Write("\r" + new string(' ', 100) + "\r");
    Console.Error.WriteLine(ModelStore.Describe(progress));
}

string? from = null;
string? to = null;
string? model = null;
string? file = null;
string quant = "q4";
int maxTokens = 512;
bool stream = false;
var positional = new List<string>();

for (int i = 0; i < args.Length; i++)
{
    string arg = args[i];
    switch (arg)
    {
        case "-h" or "--help":
            return Usage();
        case "--list-languages":
            foreach (string code in Languages.TemplateCodes.OrderBy(c => c, StringComparer.Ordinal))
                Console.WriteLine($"{code}\t{Languages.DisplayName(code)}");
            return 0;
        case "--from" when i + 1 < args.Length:
            from = args[++i];
            break;
        case "--to" when i + 1 < args.Length:
            to = args[++i];
            break;
        case "--model" when i + 1 < args.Length:
            model = args[++i];
            break;
        case "--file" when i + 1 < args.Length:
            file = args[++i];
            break;
        case "--quant" when i + 1 < args.Length:
            quant = args[++i];
            break;
        case "--max-tokens" when i + 1 < args.Length && int.TryParse(args[i + 1], out int parsed):
            maxTokens = parsed;
            i++;
            break;
        case "--stream":
            stream = true;
            break;
        default:
            if (arg.StartsWith('-'))
            {
                Console.Error.WriteLine($"Unknown option {arg}");
                return Usage();
            }
            positional.Add(arg);
            break;
    }
}

if (from is null || to is null) return Usage();

string text;
if (file is not null) text = File.ReadAllText(file);
else if (positional.Count > 0) text = string.Join(' ', positional);
else if (Console.IsInputRedirected) text = Console.In.ReadToEnd();
else return Usage();

if (model is null)
{
    model = quant.ToLowerInvariant() switch
    {
        "q4" or "q4_k_m" => ModelStore.Ensure("translategemma-4b-it.Q4_K_M.gguf", ReportDownload),
        "q5" or "q5_k_m" => ModelStore.Ensure("translategemma-4b-it.Q5_K_M.gguf", ReportDownload),
        "q8" or "q8_0" => ModelStore.Ensure("translategemma-4b-it.Q8_0.gguf", ReportDownload),
        _ => throw new TranslateGemmaException("Unknown --quant. Use q4, q5, or q8."),
    };
}

try
{
    using Translator translator = Translator.Load(model, new TranslatorOptions { MaxNewTokens = maxTokens });
    if (stream)
    {
        foreach (string piece in translator.TranslateStream(text, from, to))
        {
            Console.Write(piece);
            Console.Out.Flush();
        }
        Console.WriteLine();
    }
    else
    {
        Console.WriteLine(translator.Translate(text, from, to));
    }
    return 0;
}
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 2;
}
