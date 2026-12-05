# Vendored llama.cpp bindings

chat_killer runs models with [llama.cpp](https://github.com/ggml-org/llama.cpp), through the
Rust bindings [`llama-cpp-2` and `llama-cpp-sys-2`](https://github.com/utilityai/llama-cpp-rs)
0.1.161. The published bindings bundle an older llama.cpp than chat_killer needs (newer
architectures such as Inkling 2 and Qwen 4), so both crates are kept here and wired in through
`[patch.crates-io]` in the top-level `Cargo.toml`.

| Folder | What it is |
|---|---|
| `llama-cpp-sys-2/` | the C/C++ build and raw bindings, with chat_killer's changes |
| `llama-cpp-sys-2/llama.cpp/` | llama.cpp at commit `8b8de44` (see `LLAMA_CPP_COMMIT`), **unmodified**: upstream's files as they are, without its repository tooling, CI, docs and examples |
| `llama-cpp-2/` | the safe Rust API, with chat_killer's changes |

Both crates are licensed MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`); llama.cpp is MIT
(`llama-cpp-sys-2/llama.cpp/LICENSE`). The release notices are in `THIRD-PARTY-NOTICES.txt`.

## What chat_killer changed

Every change is marked with a "chat_killer" comment.

**`llama-cpp-sys-2`**

- `wrapper_compat.h` / `wrapper_compat.cpp`: small shims for 10 llama.cpp functions the newer
  llama.cpp removed but the bindings still call. Also `llama_rs_sampler_sample_checked`, which
  catches C++ exceptions from sampling. Before this, a grammar the model's vocabulary can't
  satisfy aborted the whole program, because Rust can't catch C++ exceptions.
- `wrapper_common.cpp` / `wrapper_common.h`:
  - `common_fit_params` takes a list of model paths in the newer llama.cpp
  - new: `llama_rs_chat_format_jinja`, which formats a conversation with the model's own
    Jinja chat template (llama.cpp's `common_chat_templates_apply`) and returns its stop
    strings, thinking tags and structural tokens; it also passes the Thinking setting on as
    `enable_thinking` and `reasoning_effort`
- `build.rs`: compiles `wrapper_compat.cpp`. It also replaces stale hard links left by earlier
  builds instead of failing with "AlreadyExists".

**`llama-cpp-2`**

- `sampling.rs`: `LlamaSampler::try_sample`, which returns `None` instead of aborting (uses the
  checked sampler above).
- `model.rs`: `apply_chat_template_jinja` and `JinjaChat`, the Rust side of
  `llama_rs_chat_format_jinja`.
- `timing.rs`: the two new performance fields of the newer llama.cpp.
- `context/params/get_set.rs`: `defrag_thold` is kept as a no-op (llama.cpp removed it).

## Updating llama.cpp

1. Replace `llama-cpp-sys-2/llama.cpp/` with the new revision (same subset of files), and put
   the commit in `LLAMA_CPP_COMMIT`.
2. Build, and fix what no longer compiles in the wrappers.
3. Run the tests and a `--selftest` with a few real models (see `CONTRIBUTING.md`).
4. Regenerate the license notices: `python3 packaging/notices.py`.
