[English](README.md) | **中文**

# TranslateGemma.NET

纯托管 .NET 11 的 Google TranslateGemma 4B 翻译。推理是手写 C# SIMD 内核，风格与 [SimdPaddleOCR](https://github.com/huiyuanai709/SimdPaddleOCR)、[TinyASR.NET](https://github.com/huiyuanai709/TinyASR.NET)、[Magika.NET](https://github.com/huiyuanai709/Magika.NET) 相同。不依赖 ONNX Runtime、llama.cpp 或其他本机推理库。

库加载 GGUF 权重，权重保持量化存放，在 CPU 上运行 Gemma 3 文本解码器。命令行按 TranslateGemma 官方指令格式翻译文本。

## 状态

已实现：

- GGUF 加载：F32、F16、BF16、Q8_0、Q4_K、Q5_K、Q6_K
- 量化矩阵乘：预填充把 Q4_K 和 Q6_K 重排成 8 列面板，再用整数 GEMM 乘 Q8_K 激活；Q、K、V 共用一次激活量化，gate 和 up 也共用一次。在 AVX-512 VNNI 上，同一套对齐面板同时供给预填充和解码的 8 行、4 行和 1 行内核。其余情况解码走打包后的 Q4_K 和 Q6_K 点积，并在当前块前方预取几条缓存行。原来的浮点内核和 AVX-VNNI 仍作为回退
- 提示前缀缓存：已加载的翻译器最多为四个语言对保留算过的指令提示，同一语言对的后续调用只计算源文本，输出与完整预填充一致。把 `TranslatorOptions.PromptCacheEntries` 设为 0 可关闭复用
- 流式翻译：`TranslateStream` 在 token 到达时给出已解码文本。未完成的 UTF-8 序列会留在缓冲区里，各段拼接后与 `Translate` 相同
- 磁盘面板缓存：重排后的 Q4_K 和 Q6_K 面板写入一次，下次加载直接映射。默认目录在模型缓存旁边。把 `TranslatorOptions.EnablePanelCache` 设为 false 则只在内存中重排
- 在 AVX-512 VNNI 上，权重面板就绪后会丢弃该张量原来的量化页。后一个张量的重排可能把先前丢掉的页重新读回来，因此预填充会在面板齐备后再丢弃一次这些不再使用的页。GGUF 仍保持映射。词嵌入查找继续读取 `token_embd.weight`；解码仍要读 GGUF 行的路径会保留这些页
- 每个翻译器拥有自己的矩阵乘暂存，`Dispose` 时释放。滑动窗口层只保留 1024 个 token 的 K/V 环形缓存，预填充工作缓冲按提示长度增长，而不是按完整上下文预分配
- Gemma 3 4B 解码器：缩放词嵌入、RMSNorm、Q/K RMSNorm、缓存的 RoPE 表和 SIMD 旋转、按提示 token 并行的分组查询注意力和其他逐 token 预填充步骤、滑动窗口层、GeGLU
- 从 GGUF 词表加载的 SentencePiece 分词
- 官方文本对话模板，以及模板中的语言代码（含 WMT24++ 语言）
- 贪心解码
- 首次使用时下载到用户缓存，并做 SHA-256 校验
- 库面向 Native AOT（`net11.0`）

未实现：

- 图片翻译和 SigLIP 视觉塔
- 贪心以外的采样

## 模型

权重不提交到仓库。默认文件是 `google/translategemma-4b-it` 的 Q4_K_M GGUF：

| 文件 | 量化 | 大小 | SHA-256 |
| --- | --- | --- | --- |
| `translategemma-4b-it.Q4_K_M.gguf` | Q4_K_M | 2.49 GB | `81200d03e843d2ec1ece6eeafe7d13cb6e5211e1fcd336ade55790b683a08330` |
| `translategemma-4b-it.Q5_K_M.gguf` | Q5_K_M | 2.83 GB | `99427db6ae562d52f63d9d4e87b038692dc2821087088d0fc5c9c4151432f3d1` |
| `translategemma-4b-it.Q8_0.gguf` | Q8_0 | 4.13 GB | `f5006ddf207becaace1668113a61b31cf8b2e03f0f0baa0d1ca37eb8371d4bc1` |

来源：[mradermacher/translategemma-4b-it-GGUF](https://huggingface.co/mradermacher/translategemma-4b-it-GGUF)，由 [google/translategemma-4b-it](https://huggingface.co/google/translategemma-4b-it) 修订 `10042cb0e6e7fdce748996a71dc3dc432a4e0c89` 转换。官方仓库需要授权，因此下载使用该 GGUF 转换。权重的使用受 [Gemma 使用条款](https://ai.google.dev/gemma/terms) 和 [Gemma 禁止用途政策](https://ai.google.dev/gemma/prohibited_use_policy) 约束。

默认使用 Q4_K_M，因为它是这三个文件里最小的。Q5_K_M 和 Q8_0 更接近未量化权重。本仓库不公布翻译质量分数。

在开发机器上，对同一段渲染后的提示做贪心解码时，Q4_K_M 的输出与 llama.cpp b13876 一致：

| 输入 | 输出 | 耗时 |
| --- | --- | --- |
| en → de，`The workshop opens at eight.` | `Die Veranstaltung beginnt um 8 Uhr.` | 2.8 秒 |
| en → zh-Hans，`Good morning.` | `早上好。` | 2.5 秒 |
| en → fr，`Please close the door.` | `Veuillez fermer la porte, s'il vous plaît.` | 3.1 秒 |

这些耗时是 AVX-512 VNNI 机器上冷启动命令行的中位数，包含进程启动、模型加载，以及大约 1.3 秒的一次性权重重排。模型已经加载后，同样三句大约是 1.0 秒、0.7 秒和 1.4 秒。再次调用并复用指令提示时，大约是 0.6 秒、0.3 秒和 0.9 秒。

德语这句保留了时间，但把 workshop opens 写成了 event begins。这是该 Q4_K_M 文件在两个运行时里给出的原文。这些检查比较的是实现是否一致，不是翻译质量评估。

### 模型查找顺序

1. 可执行文件或其上级目录中的 `models/`，然后是当前目录或其上级目录中的 `models/`。
2. 用户缓存目录。
3. 下载到缓存。先写入 `.partial`，SHA-256 与 [`packaging/models.sha256`](packaging/models.sha256) 一致后才就位。

| 系统 | 缓存目录 |
| --- | --- |
| Windows | `%LOCALAPPDATA%\TranslateGemma\models` |
| macOS | `~/Library/Caches/TranslateGemma/models` |
| Linux | `$XDG_CACHE_HOME/translategemma/models`，否则 `~/.cache/translategemma/models` |

- `TRANSLATEGEMMA_CACHE`：改用该目录作为缓存。
- `TRANSLATEGEMMA_MODEL_URL`：只从该基础 URL 下载，后面拼接文件名。

## 库

```csharp
using TranslateGemma;

using Translator translator = Translator.Load();
string german = translator.Translate("The workshop opens at eight.", "en", "de");
string chinese = translator.Translate("The workshop opens at eight.", "en", "zh-Hans");
```

`Translator.Load()` 在首次使用时下载默认权重。传入 GGUF 路径则跳过下载。不同的 translator 可以同时运行；同一个 translator 同一时间仍只给一个调用方使用。翻译器会保留最近语言对已经算过的指令提示。`TranslateStream` 的文本与 `Translate` 相同，只是分成稳定的片段返回。

面板缓存默认开启，常驻进程重启后可以直接映射重排后的权重。缓存文件记录格式版本、CPU 布局，以及模型大小和时间戳。截断或不匹配的文件会被忽略并重建。

语言代码遵循官方对话模板。`zh_CN` 会解析为 `zh-Hans`，`en-US` 会解析为 `en`。

## 命令行

```bash
dotnet run --project src/TranslateGemma.Cli -c Release -- --from en --to zh-Hans "The workshop opens at eight."
dotnet run --project src/TranslateGemma.Cli -c Release -- --from cs --to de-DE --file note.txt
dotnet run --project src/TranslateGemma.Cli -c Release -- --quant q5 --from en --to ja "Good morning."
dotnet run --project src/TranslateGemma.Cli -c Release -- --list-languages
```

`--model` 指定本地 GGUF。`--quant q4|q5|q8` 选择下载的量化文件。`--stream` 在生成过程中输出译文。下载进度写到 stderr，译文写到 stdout。

## 结构

TranslateGemma 4B 基于 Gemma 3：

- 34 层，隐藏维度 2560，GeGLU 中间维度 10240
- 8 个查询头，4 个键/值头，头维度 256
- 29 层滑动窗口 1024；每隔 6 层做一次全局注意力
- 滑动窗口层 RoPE 基频 10000，全局注意力层 1000000，全局层线性缩放因子 8
- 词表 262208，输入和输出嵌入共享

GGUF 中的 RMSNorm 权重已经包含 Gemma 的 `1 + w`。

## 开发

SDK 为 .NET 11。`global.json` 固定 `11.0.100`，并允许在 11.0 功能带内向前滚动。

```bash
dotnet test TranslateGemma.slnx -c Release
```

单元测试覆盖 GGUF 读取、量化块、SIMD 点积、分词、对话模板、语言代码和下载缓存。测试不会下载数 GB 的权重。真实翻译需要模型文件，另行运行。

x64 上对命令行做 Native AOT 发布。默认指令集是 `avx2`。在有 AVX-512 VNNI 的机器上，可以用 `avx512v3` 发布：

```bash
dotnet publish src/TranslateGemma.Cli -c Release -r linux-x64 -p:PublishAot=true
dotnet publish src/TranslateGemma.Cli -c Release -r linux-x64 -p:PublishAot=true -p:IlcInstructionSet=avx512v3
```

## 许可

TranslateGemma.NET 代码采用 [Apache-2.0](LICENSE)。TranslateGemma 权重仍受 Gemma 使用条款约束。见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
