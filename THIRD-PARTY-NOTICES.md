# Third-party notices

TranslateGemma.NET is licensed under the Apache License, Version 2.0. The model weights are not part of this repository. They remain subject to Google's Gemma terms.

## TranslateGemma / Gemma

- Model: https://huggingface.co/google/translategemma-4b-it
- Architecture: Gemma 3
- License: Gemma Terms of Use
- Terms: https://ai.google.dev/gemma/terms
- Prohibited Use Policy: https://ai.google.dev/gemma/prohibited_use_policy
- Copyright: Copyright Google LLC

TranslateGemma 4B is a Gemma 3 model fine-tuned by Google for translation. Use of the weights is subject to the Gemma Terms of Use, including the use restrictions in Section 3.2, and the Gemma Prohibited Use Policy. The weights are not redistributed in this repository.

The default download is a community GGUF quantization of that checkpoint:

- https://huggingface.co/mradermacher/translategemma-4b-it-GGUF
- Files: `translategemma-4b-it.Q4_K_M.gguf`, `translategemma-4b-it.Q5_K_M.gguf`, `translategemma-4b-it.Q8_0.gguf`
- These files are modified versions of Google's model. They are not made or endorsed by Google. The same Gemma terms apply.

The official Hugging Face repository is gated. This project downloads the ungated GGUF conversion and checks the SHA-256 values in `packaging/models.sha256`.

## Design references

- SimdPaddleOCR: https://github.com/huiyuanai709/SimdPaddleOCR
- TinyASR.NET: https://github.com/huiyuanai709/TinyASR.NET
- Magika.NET: https://github.com/huiyuanai709/Magika.NET

No source from those projects is vendored here. The SIMD kernel style, Native AOT layout, and first-use model cache follow the same approach.

## HyMT2Sharp

Packed Q4_K and Q6_K panel kernels under `src/TranslateGemma/Kernels/Packed` are adapted from [sdcb/HyMT2Sharp](https://github.com/sdcb/HyMT2Sharp), which is licensed under the Apache License, Version 2.0. The panel layout, Q8_K activation packing, and integer GEMM structure come from that project. TranslateGemma keeps its own GGUF loader, tokenizer, and decoder.

## GGUF and GGML quantization formats

The loader reads the public GGUF container and GGML block layouts (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32). Those formats are documented by the llama.cpp / ggml project (MIT). This repository contains an independent managed reader and dequantizer.
