# Development and verification

The runtime uses a pinned GGUF, native Rust CPU kernels, and optional Vulkan compute. `examples/generate.rs` and `examples/inspect.rs` exercise the normal API. The `lab` feature exposes the maintainer-only verification, profiling, and experimental routes used by `verify` and `bench`; those routes are not runtime requirements or performance guarantees.

## Before sending a change

```sh
cargo fmt --all -- --check
cargo test --locked --no-default-features
cargo test --locked --no-default-features --features lab --all-targets
cargo test --locked
cargo test --locked --all-features --all-targets
rustup target add aarch64-unknown-linux-gnu
cargo check --locked --target aarch64-unknown-linux-gnu --all-features --all-targets
```

These checks do not load weights or run Vulkan inference. The AArch64 check compiles the target; it does not validate execution on Arm. `cargo package --locked --list` shows what goes into the source package. Keep weights, local configuration, builds, and raw benchmark reports out of Git.

## Model and backend verification

Set `model` to the local checkpoint path from the [README](../README.md#quick-start). Compare the tokenizer and chat encoder against the pinned fixtures without running inference:

```sh
cargo run --locked --release --no-default-features --features lab --example verify -- \
  tokenizer "$model"
```

For an independent CPU reference, build the optional oracle with CMake and Ninja against [llama.cpp b12169](https://github.com/ggml-org/llama.cpp/tree/3ed7284f2d9e22b2d1a7d05c1416c00c5a9f0bc7):

```sh
git clone --depth 1 --branch b12169 https://github.com/ggml-org/llama.cpp.git target/llama-src
test "$(git -C target/llama-src rev-parse HEAD)" = 3ed7284f2d9e22b2d1a7d05c1416c00c5a9f0bc7
cmake -S tools/oracle -B target/llama-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SOURCE="$PWD/target/llama-src" -DGGML_VULKAN=OFF
cmake --build target/llama-build --target llama-oracle
cargo run --locked --release --no-default-features --features lab --example verify -- \
  inference --backend cpu --model "$model" --oracle target/llama-build/bin/llama-oracle
```

Use `--quick` for a reduced smoke corpus, not to qualify a new implementation. To exercise Vulkan sampling without weights, run `cargo run --locked --features lab --example verify -- sampling --backend vulkan`. Add `--validation` to use the [Khronos Validation Layer](https://vulkan.lunarg.com/doc/view/latest/linux/khronos_validation_layer.html) with `VK_EXT_layer_settings`. See `verify inference --help` and `verify sampling --help` for device selection and deeper checks.

## Shaders

End-user builds don't compile shaders. When changing GLSL, use `bash tools/compile-shaders.sh` to regenerate SPIR-V, and `bash tools/compile-shaders.sh --check` to validate and compare the shipped binaries without modifying them. The tool versions and the SPIR-V inventory are pinned by [the CI workflow](../.github/workflows/ci.yml): glslang 16.6.0, SPIRV-Tools 2026.4, and Vulkan-targeted SPIR-V 1.5. The script also needs Linux `flock`.

## Performance work

`cargo run --locked --release --features lab --example bench -- --help` lists suite, kernel, and dispatch profiling modes. Compare identical prompts, sampling settings, capacities, and output scopes. Check numerical fidelity and same-plan replay before comparing prefill, generation, and inter-token latency. Automatic optimized routes are qualified for particular hardware and workloads; a good result on one driver or CPU does not qualify another one. Check native AArch64 and distinct Vulkan devices and drivers before widening supported fast paths.

Keep raw JSONL under the ignored `target/` directory. Reports may contain local model paths, GPU UUIDs, affinity, driver and kernel details, and the local Git revision. Redact identifiers before sharing results.
