# Contributing

Thanks for your interest! Bug reports and ideas are welcome: please
[open an issue](https://github.com/KaijuKiller/chat_killer/issues/new/choose).

Pull requests are limited to the project's collaborators for now. chat_killer is written by
Claude (Anthropic's AI model) and directed and tested by KaijuKiller (see "How this was made"
in the [README](README.md)), and changes go through that process. If you have a fix in mind,
describe it in an issue; a patch or a link to your fork's branch in the issue is welcome too.

The rest of this page explains how to build and test chat_killer, for your own use, for
checking a fix, and for the project's collaborators.

## Reporting a bug

Open an issue with the bug template. The most useful details are:

- `chat_killer --version` (it also prints the bundled llama.cpp revision)
- the install type: single file, Arch package, or built from source
- your CPU, GPU and driver (`vulkaninfo --summary` if the GPU is involved)
- the model file's name, and for load errors the output of
  `python3 tools/gguf_check.py model.gguf`
- the end of the engine log, `~/.local/share/chat_killer/engine.log`
  (`engine-agent.log` for chat_killer-agent)

Security problems go to [SECURITY.md](SECURITY.md) instead, not a public issue.

## Building

Linux, with Rust 1.88 or newer, CMake, a C/C++ compiler and Clang/libclang:

```bash
cargo build --release                    # chat_killer
cargo build --release --features agent   # chat_killer-agent
```

The first build compiles llama.cpp (vendored in `vendor/`, see
[vendor/README.md](vendor/README.md)) and takes several minutes. Add `--features vulkan`
(or `cuda`, `rocm`) for a GPU build.

## Tests

```bash
cargo test --release                     # chat_killer
cargo test --release --features agent    # adds the agent's tools, sandbox and approvals
cargo clippy --release --all-targets
cargo clippy --release --features agent --all-targets
cargo fmt --check
```

The agent tests run real commands. With [bubblewrap](https://github.com/containers/bubblewrap)
installed they also run them in the sandbox; without it, those parts are skipped.

Some tests need a real model file, so they are `#[ignore]`d and set up with environment
variables:

| Test | Run with |
|---|---|
| engine round trip (load, chat, prompt cache) | `CHAT_KILLER_TEST_MODEL=model.gguf` (optionally `CHAT_KILLER_TEST_MODEL2`, and `CHAT_KILLER_TEST_KV=q8_0` or `q4_0` for a quantized KV cache) `cargo test --release -- --ignored engine_round_trip` |
| the model's own chat template | `CHAT_KILLER_TEST_TEMPLATE_MODEL=model.gguf cargo test --release -- --ignored template --nocapture` (`CHAT_KILLER_TEST_TEMPLATE_EXPECT`, `_END`, `_TOKEN` and `_THINK` add checks) |
| Inkling-style replies (thinking hidden, stop token) | `CHAT_KILLER_TEST_INKLING_MODEL=model.gguf cargo test --release -- --ignored inkling_reply` |
| Qwen-style replies (template opens `<think>`) | `CHAT_KILLER_TEST_QWEN_MODEL=model.gguf cargo test --release -- --ignored qwen_reply` (needs Qwen's special tokens at their usual ids) |
| Thinking setting reaches the template | `CHAT_KILLER_TEST_QWEN_MODEL=model.gguf cargo test --release -- --ignored thinking_setting` (needs Qwen 4's template) |
| sandboxed offline `cargo build` | `CK_CARGO_PROJECT=<a cargo project> cargo test --release --features agent sandbox_uses_home_toolchains` |

Any GGUF file works for a quick check, even a tiny one with random weights:

```bash
./target/release/chat_killer --selftest model.gguf
```

## Screenshots

The README's screenshots are drawn by the real interface code, by a test, and then turned
into images with Playwright:

```bash
CK_SCREEN_DIR=/tmp/shots cargo test --release -- --ignored readme_screens
CK_SCREEN_DIR=/tmp/shots cargo test --release --features agent -- --ignored readme_screens
node tools/screenshots.js /tmp/shots docs/screenshots
```

## Dependencies and licenses

After changing dependencies or updating llama.cpp, regenerate the license notices that
ship with every release:

```bash
python3 packaging/notices.py
```

It stops with an error if llama.cpp vendors a library it doesn't know yet.

## Releases

1. Bump the version in `Cargo.toml`, `launcher/Cargo.toml` and the three PKGBUILDs in
   `packaging/`, then run `cargo update -p chat_killer -p chat_killer_launcher --offline`.
2. Build the prebuilt files: `packaging/build-release.sh x86_64`, then the same with `agent`,
   and both again for `aarch64` (the script lists the tools it needs).
3. Make the pacman packages from `packaging/arch-bin*/PKGBUILD` next to the `*-files.tar.gz`
   archives, and set their checksums in the PKGBUILDs.
4. Make the source tarball for `packaging/arch/PKGBUILD` and set its checksum.
5. Tag the release on `main`, and attach the single files, the packages, the
   `*-files.tar.gz` archives, the source tarball, `MANUAL.txt`, `LICENSE`,
   `THIRD-PARTY-NOTICES.txt` and `SHA256SUMS`.

Releases are marked pre-release until 1.0.
