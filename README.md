# Local BotPsy

[![CI](https://github.com/levkoldas/local-botpsy/actions/workflows/ci.yml/badge.svg)](https://github.com/levkoldas/local-botpsy/actions/workflows/ci.yml)

Run [BotPsy-0.8B](https://huggingface.co/qvac/BotPsy-0.8B) locally from Rust on Linux. `botpsy` implements text inference and tokenization natively, with a CPU backend and optional Vulkan compute. It reads a local checkpoint; it does not download weights, call a hosted service, or execute tools.

`botpsy` is a Cargo library for embedding inference directly in a Rust app. Your program owns the session, decides when to generate, and handles the output in the same process. The command-line examples are for trying the library; your app doesn't need to launch them or run an inference server.

[llama.cpp](https://github.com/ggml-org/llama.cpp) is also embeddable, but it's a general-purpose C/C++ engine with broader model and hardware support. `botpsy` trades that breadth for a native Rust API focused on one exact checkpoint. It doesn't link to llama.cpp; the optional development verifier uses it as an independent reference.

- **One supported model:** the publisher’s exact Q4_K_M-iMat GGUF. Other models, quantizations, and repacks are not supported.
- **Stateful inference:** reuse model weights across sessions, append tokens, stream samples, and checkpoint a session for rollback.
- **Text chat and tools:** encode BotPsy’s text chat format, preview text while sampling, and extract framed tool proposals only from a complete turn. Your application owns authorization and execution.

## Quick start

You need Rust 1.99 or newer and little-endian Linux on x86-64 or AArch64. CPU-only builds require no Vulkan runtime. GPU inference requires a compatible Vulkan 1.3 compute driver and `libvulkan.so.1`; the build uses checked-in SPIR-V and does not require the Vulkan SDK.

```sh
git clone https://github.com/levkoldas/local-botpsy.git
cd local-botpsy
```

Download the [pinned checkpoint](https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/blob/17bb36aa29c58fcde8e321aaaad3f2f7372aa655/botpsy-0.8b-q4_k_m-imat.gguf) with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-download), or copy it from another machine. It is 529,296,960 bytes; the loader verifies its SHA-256. Weights are not included in this repository or the Cargo package.

```sh
hf download qvac/BotPsy-0.8B-GGUFs botpsy-0.8b-q4_k_m-imat.gguf \
  --revision 17bb36aa29c58fcde8e321aaaad3f2f7372aa655 --local-dir models
model=models/botpsy-0.8b-q4_k_m-imat.gguf

cargo run --locked --release --no-default-features --example inspect -- checkpoint "$model"
cargo run --locked --release --no-default-features --example generate -- \
  --model "$model" --backend cpu --prompt 'Why does ice float?' --tokens 96
```

For Vulkan, list compatible devices first. Omit `--no-default-features` and pass `--backend vulkan` to generate. Use `--device-uuid HEX` to select a device. Vulkan errors do not trigger a silent CPU fallback.

```sh
cargo run --locked --release --example inspect -- devices
cargo run --locked --release --example generate -- \
  --model "$model" --backend vulkan --prompt 'Why does ice float?' --tokens 96
```

## Embed in Rust

Use `botpsy` as a Cargo dependency from this repository. The default feature enables Vulkan; set `default-features = false` in the dependency to build CPU-only. The following is a one-shot chat example using CPU inference:

```rust,no_run
use std::path::Path;

use botpsy::chat::{ChatMessage, Thinking};
use botpsy::{Backend, DecodeMode, Model, SessionOptions};

fn main() -> Result<(), botpsy::Error> {
    let model = Model::load(
        Path::new("models/botpsy-0.8b-q4_k_m-imat.gguf"),
        Backend::Cpu { threads: None },
    )?;
    let tokenizer = model.tokenizer();
    let mut chat = tokenizer.chat_encoder();
    let mut prompt = Vec::new();
    chat.append(ChatMessage::User("Why does ice float?"), &mut prompt)?;
    chat.append_generation_prompt(Thinking::Disabled, &mut prompt)?;

    let mut output = [0; 96];
    let mut session = model.new_session(SessionOptions {
        context_len: prompt.len() + output.len(),
        ..SessionOptions::default()
    })?;
    session.append(&prompt)?;
    let batch = session.generate(&mut output)?;
    let answer = tokenizer.decode(&output[..batch.written], DecodeMode::SkipSpecial)?;
    println!("{answer}");
    Ok(())
}
```

A session’s context budget covers both prompt and output. Set `context_len` explicitly: the default is 262,144 tokens and reserves 3 GiB of KV address space per session, plus other state and shared model weights. CPU backs those pages as needed; Vulkan allocates KV storage up front. Share a `Model` across independent sessions rather than loading the weights for every conversation.

See the [chat integration guide](https://github.com/levkoldas/local-botpsy/blob/main/docs/chat.md) for incremental UTF-8 display, multi-turn chat, multi-round tool calls, rollback after rejection, and application-owned execution receipts. A model proposal is not an execution receipt, even if its text claims a tool ran.

## Development

```sh
cargo test --locked --no-default-features
cargo test --locked --all-features --all-targets
cargo doc --locked --no-deps
```

The test suite does not need model weights or a GPU. See [development and verification](https://github.com/levkoldas/local-botpsy/blob/main/docs/development.md) for real-model checks, the independent numerical oracle, shader regeneration, and benchmark reporting.

## License

The project is licensed under [GPL-3.0-only](https://github.com/levkoldas/local-botpsy/blob/main/LICENSE). The separately downloaded model weights are Apache-2.0. See [NOTICE.md](https://github.com/levkoldas/local-botpsy/blob/main/NOTICE.md) for upstream source, licenses, and attributions.
