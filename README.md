**English** | [中文](README.zh-CN.md)

# TranslateGemma.NET

Pure managed .NET 11 translation with Google TranslateGemma 4B. Inference is handwritten C# with SIMD kernels, in the same style as [SimdPaddleOCR](https://github.com/huiyuanai709/SimdPaddleOCR), [TinyASR.NET](https://github.com/huiyuanai709/TinyASR.NET), and [Magika.NET](https://github.com/huiyuanai709/Magika.NET). There is no ONNX Runtime, llama.cpp, or other native inference library.

The library loads a GGUF checkpoint, keeps weights packed, and runs the Gemma 3 text decoder on CPU. The CLI translates text with the official TranslateGemma instruction format.

## Status

Implemented:

- GGUF loader for F32, F16, BF16, Q8_0, Q4_K, Q5_K, and Q6_K
- Packed quantized matmul: prefill repacks Q4_K and Q6_K into 8-column panels and multiplies Q8_K activations with integer GEMM kernels; Q, K, and V share one quantized activation, and so do the gate and up projections. On AVX-512 VNNI the same aligned panels feed 8-row, 4-row, and 1-row kernels for both prefill and decode. Decode otherwise uses packed Q4_K and Q6_K dots and prefetches a few cache lines ahead of the current block. The earlier float and AVX-VNNI kernels stay as fallback
- Prompt prefix cache: a warm translator keeps the evaluated instruction prompt for up to four language pairs, so a later call with the same pair only evaluates the source text. Output matches a full prefill. Set `TranslatorOptions.PromptCacheEntries` to 0 to turn reuse off
- Streaming translation: `TranslateStream` yields decoded text as tokens arrive. Incomplete UTF-8 sequences stay buffered, and the concatenated chunks equal `Translate`
- On-disk panel cache: repacked Q4_K and Q6_K panels are written once and mapped on the next load. The default directory is beside the model cache. Set `TranslatorOptions.EnablePanelCache` to false to pack in memory only
- On AVX-512 VNNI, the original quantized pages of a packed weight are discarded after its panel is ready. Packing a later tensor can fault an earlier discarded range back in, so prefill discards those unused pages again once every panel exists. The GGUF stays mapped. Embedding lookup still reads `token_embd.weight`, and tiers whose decode still reads GGUF rows keep those pages
- Each translator owns its matmul scratch, and `Dispose` frees it. Sliding-window layers keep a 1024-token K/V ring, and prefill work buffers grow to the prompt length instead of the full context
- Gemma 3 4B decoder: scaled embeddings, RMSNorm, Q/K RMSNorm, cached RoPE tables with SIMD apply, grouped-query attention and the other per-token prefill steps parallel across prompt tokens, sliding-window layers, GeGLU
- SentencePiece tokenizer from the GGUF vocabulary
- Official text chat template and the template language codes, including the WMT24++ locales
- Greedy decoding
- First-use download into a user cache, with SHA-256 checks
- Native AOT compatible library (`net11.0`)

Not implemented:

- Image translation and the SigLIP vision tower
- Sampling other than greedy decoding

## Model

Weights are not committed. The default file is the Q4_K_M GGUF conversion of `google/translategemma-4b-it`:

| File | Quant | Size | SHA-256 |
| --- | --- | --- | --- |
| `translategemma-4b-it.Q4_K_M.gguf` | Q4_K_M | 2.49 GB | `81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330` |
| `translategemma-4b-it.Q5_K_M.gguf` | Q5_K_M | 2.83 GB | `99427db6ae562d52f63d9d4e87b038692dc2821087088d0fc5c9c4151432f3d1` |
| `translategemma-4b-it.Q8_0.gguf` | Q8_0 | 4.13 GB | `f5006ddf207becaace1668113a61b31cf8b2e03f0f0baa0d1ca37eb8371d4bc1` |

Source: [mradermacher/translategemma-4b-it-GGUF](https://huggingface.co/mradermacher/translategemma-4b-it-GGUF), converted from [google/translategemma-4b-it](https://huggingface.co/google/translategemma-4b-it) revision `10042cb0e6e7fdce748996a71dc3dc432a4e0c89`. The official repository is gated; the GGUF conversion is the download source. Use of the weights is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).

Q4_K_M is the default because it is the smallest of these three files. Q5_K_M and Q8_0 are closer to the unquantized checkpoint. This repository does not publish a translation-quality score.

On the development machine, greedy decoding of the Q4_K_M file matched llama.cpp b13876 for the same rendered prompts:

| Source | Output | Wall time |
| --- | --- | --- |
| en → de, `The workshop opens at eight.` | `Die Veranstaltung beginnt um 8 Uhr.` | 2.8 s |
| en → zh-Hans, `Good morning.` | `早上好。` | 2.5 s |
| en → fr, `Please close the door.` | `Veuillez fermer la porte, s'il vous plaît.` | 3.1 s |

Those wall times are medians of a cold CLI process on an AVX-512 VNNI machine. They include process start, model load, and a one-time weight repack of about 1.3 s. After the model is already loaded, the same prompts took about 1.0 s, 0.7 s, and 1.4 s. A later call that reuses the instruction prompt took about 0.6 s, 0.3 s, and 0.9 s.

The German sentence keeps the time and changes "workshop opens" to "event begins". That wording is what this Q4_K_M file produced in both runtimes. These checks compare implementations. They are not a quality evaluation.

### Where models are found

1. A local `models/` directory next to the executable or one of its parents, then under the current directory or one of its parents.
2. The per-user cache.
3. A download into the cache. The file is written to a `.partial` path and moved into place only after its SHA-256 matches [`packaging/models.sha256`](packaging/models.sha256).

| OS | Cache directory |
| --- | --- |
| Windows | `%LOCALAPPDATA%\TranslateGemma\models` |
| macOS | `~/Library/Caches/TranslateGemma/models` |
| Linux | `$XDG_CACHE_HOME/translategemma/models`, or `~/.cache/translategemma/models` |

- `TRANSLATEGEMMA_CACHE`: use this directory instead of the default cache.
- `TRANSLATEGEMMA_MODEL_URL`: download from this base URL only. The file name is appended.

## Library

```csharp
using TranslateGemma;

using Translator translator = Translator.Load();
string german = translator.Translate("The workshop opens at eight.", "en", "de");
string chinese = translator.Translate("The workshop opens at eight.", "en", "zh-Hans");
```

`Translator.Load()` downloads the default checkpoint on first use. Pass a GGUF path to skip the download. Separate translators can run at the same time; one translator should still be used by one caller at a time. The translator keeps the evaluated instruction prompt for recent language pairs. `TranslateStream` returns the same text as `Translate`, split into stable pieces.

The panel cache is on by default so a resident process restart can map the repacked weights. A cache file records the format version, the CPU layout, and the model size and timestamp. A truncated or mismatched file is ignored and rebuilt.

Language codes follow the official chat template. `zh_CN` is accepted as `zh-Hans`, and `en-US` as `en`.

## CLI

```bash
dotnet run --project src/TranslateGemma.Cli -c Release -- --from en --to zh-Hans "The workshop opens at eight."
dotnet run --project src/TranslateGemma.Cli -c Release -- --from cs --to de-DE --file note.txt
dotnet run --project src/TranslateGemma.Cli -c Release -- --quant q5 --from en --to ja "Good morning."
dotnet run --project src/TranslateGemma.Cli -c Release -- --list-languages
```

`--model` points at a local GGUF file. `--quant q4|q5|q8` selects the downloaded checkpoint. `--stream` prints the translation as it is generated. Download progress is printed to stderr. The translation is printed to stdout.

## Architecture

TranslateGemma 4B is Gemma 3:

- 34 layers, hidden size 2560, GeGLU intermediate size 10240
- 8 query heads, 4 key/value heads, head dimension 256
- sliding window 1024 on 29 layers; full attention every 6th layer
- RoPE base 10000 on sliding layers and 1000000 on full-attention layers, with linear scaling factor 8 on the full-attention layers
- vocabulary 262208, tied input and output embeddings

GGUF norm weights already include Gemma's `1 + w` RMSNorm adjustment.

## Development

The SDK is .NET 11. `global.json` pins `11.0.100` and allows roll-forward within the 11.0 feature band.

```bash
dotnet test TranslateGemma.slnx -c Release
```

Unit tests cover the GGUF reader, quantization blocks, SIMD dot products, the tokenizer, the chat template, language codes, and the download cache. They do not download the multi-gigabyte checkpoint. A real translation run is separate and needs the model file.

Native AOT publish of the CLI, on x64. The default instruction set is `avx2`. On a machine with AVX-512 VNNI, publish with `avx512v3`:

```bash
dotnet publish src/TranslateGemma.Cli -c Release -r linux-x64 -p:PublishAot=true
dotnet publish src/TranslateGemma.Cli -c Release -r linux-x64 -p:PublishAot=true -p:IlcInstructionSet=avx512v3
```

## License

TranslateGemma.NET code is [Apache-2.0](LICENSE). TranslateGemma weights stay under the Gemma Terms of Use. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
