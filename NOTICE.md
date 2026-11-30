# License and notices

Copyright (c) 2026 Local BotPsy contributors.

This project is distributed under the [GNU General Public License, version 3 only](LICENSE). The upstream material identified below retains its original license and notices.

- **BotPsy-0.8B** is by Tether Data, S.A. de C.V. (Tether AI Research) and is based on **Qwen3.5-0.8B**, copyright 2026 Alibaba Cloud. The separately distributed weights are [Apache-2.0](licenses/Apache-2.0.txt) and are not included in this repository. The Rust chat encoder adapts the text framing and tool instructions from the [pinned BotPsy GGUF](https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/tree/17bb36aa29c58fcde8e321aaaad3f2f7372aa655); the tokenizer fixture contains renders of the upstream template. The Rust adaptation does not implement the model template's media branches. See the [upstream attributions](https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/blob/17bb36aa29c58fcde8e321aaaad3f2f7372aa655/ATTRIBUTIONS.md) for the model's complete provenance.
- **llama.cpp**, copyright (c) 2023–2026 The ggml authors, is [MIT-licensed](licenses/llama.cpp-MIT.txt). The tokenizer adapts its [Qwen35 pre-tokenization rule](https://github.com/ggml-org/llama.cpp/blob/3ed7284f2d9e22b2d1a7d05c1416c00c5a9f0bc7/src/llama-vocab.cpp#L400-L406) for Rust's regex engine, handling whitespace lookahead separately and batching ASCII digits. GGML's quantized block layout is a reference for the native kernels. The optional verification oracle links against an external llama.cpp checkout, which is not bundled.

Rust dependencies are listed in [Cargo.lock](Cargo.lock) and retain their own licenses. Local BotPsy is an independent implementation; the model and upstream project names identify the compatible checkpoint and references.
