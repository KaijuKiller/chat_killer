# chat_killer

An IRC-style terminal chat client for local LLMs. It is **one self-contained program**:
llama.cpp is built in, so GGUF models run inside chat_killer itself, with no separate
server to install or manage. It also works with **Ollama** models. The default colour
theme, *entropy*, is red on black with square corners; twelve others are built in, plus a
*system* theme that follows the Entropy_OS desktop palette.

![chat_killer: an IRC-style chat with a local model, sessions and models in the sidebar](docs/screenshots/chat.png)

*The entropy theme, with an example conversation. More screenshots below.*

**Platforms:** Linux, on x86_64 and aarch64 (64-bit ARM). macOS and Windows have never been
built or tested, and the agent build and single-file version are Linux-only.

## How this was made

chat_killer is a collaboration between a person and an AI:

- **[KaijuKiller](https://github.com/KaijuKiller)** came up with the project and decides what it
  does and how it looks. They chose the features and design, test every version on real hardware
  (Arch Linux, a Quadro P6000 and an RTX 2080 Ti), report what breaks, and publish the releases.
- **[Claude](https://www.anthropic.com/claude)**, Anthropic's AI model, working in Claude Code,
  wrote the code: essentially all of the Rust, the changes to the vendored llama.cpp bindings, the
  tests, the packaging and build scripts, this README, the manual, and the release builds.

On GitHub, both are credited on every commit from 0.6.4 on: KaijuKiller as the commit's author
and Claude as co-author. Whatever the commit metadata says, the code itself was written by Claude.
It is reviewed and tested, but it was written by an AI; please read it with that in mind, and
report anything that looks wrong.

## Features
- **Built-in engine.** The llama.cpp engine starts when you open chat_killer and stops
  when you close it. Prebuilt downloads choose the best CPU variant for your processor and use
  your GPU through Vulkan automatically. It opens no network ports and is linked into the program, so it
  can't conflict with any llama.cpp, llama-server or Ollama you have installed.
- **Drag and drop or paste a `.gguf` file** into the terminal to load it. Typing the path
  and pressing Enter, `/load <path>` and `chat_killer model.gguf` also work. Quoted paths,
  backslash-escaped paths and `file://` URIs are all handled.
- **Images for vision models.** Drop an image on the window (or `/image <file>`) and it goes
  with your next message. GGUF vision models (Gemma 3, Qwen-VL, Mistral Small 3.1, LLaVA, ...)
  load their vision projector (the `mmproj` file next to the model) automatically. Ollama
  vision models get the images too. In agent chats, such a model can look at images in the
  workspace with a `view_image` tool. PNG, JPEG, GIF and BMP files work.
- **Pictures in the chat.** Attached images are shown in a frame with the file name on a tab
  underneath; click one to open it. Ghostty, kitty and WezTerm show the real picture, sixel
  terminals (foot, xterm) too, and other terminals a block preview.
- **Ollama**: browse local models (F4), pull new ones with a progress bar, and chat. If an
  Ollama server is already running, chat_killer uses it and never stops it. If none is
  running but Ollama is installed, chat_killer starts a private one on a free port and
  stops it on exit (turn this off in Settings).
- **Only one model is loaded at a time** in normal chats. Loading a model first frees the
  previous one (from the engine, or by telling Ollama to evict it). On exit everything is
  unloaded.
- **Multiplayer chats.** `/invite` up to 4 models into one chat. After each of your messages
  they reply in turn and can answer each other. `@Name` addresses one member, and `/rounds N`
  lets them keep talking on their own (Esc stops them). Members stay loaded, spread across your
  GPUs, and a model that won't fit is refused.
- **Big models just work.** With GPU layers on automatic, each model is fitted to free GPU
  memory and the rest runs on the CPU. The load notice shows the split, e.g. "38/65 layers on
  GPU".
- **Pick your GPU** in Settings (F2): Automatic (all GPUs), CPU only, or one specific GPU,
  listed with its free memory. It's locked while a model is loaded; `/unload` first.
- **A parameter menu opens every time you load a model.** Values are saved per model and
  filled in on the next load. The menu covers nickname, system prompt, temperature, top-p,
  top-k, min-p, repeat penalty, max tokens, seed, context size, GPU layers, threads,
  thinking, KV cache and vision projector.
- **Thinking control** for reasoning models (Qwen 3/4, DeepSeek R1, gpt-oss, ...): model default,
  off, low, medium, high or max, passed to the model's own chat template. A level the model
  doesn't have uses its nearest one.
- **Smaller KV cache** (q8_0 or q4_0) for big contexts: about half or a quarter of the memory,
  so more of the model fits on the GPU.
- **Model nicknames.** Set one in the parameter menu, or with `/name Rosie` while the
  model is loaded. The nickname is saved with the model. It appears in the chat, top bar
  and sidebar in every session, and the model is told its name in its system prompt.
- **Colour themes**: entropy (default), emerald, cobalt, amber, amethyst and mono, each also
  in a *bright* version in the Entropy_OS style guide's colours, plus *system*, which reads
  the desktop's `palette.toml` and recolours live on SIGUSR1. Pick one in Settings (F2) with
  a live preview, or use `/theme <name>` (e.g. `/theme entropy bright`).
- **Left sidebar** with the session list (each session is a saved chat log) and your saved
  models. Navigate with the keyboard or mouse. `/export` writes an irssi-style `.log` file.
- **Numbered sessions.** Alt+1…9 and Alt+0 jump to the first ten, `/go 12` or `/go name` to
  any. `/move N` (or Shift+↑/↓ in the sidebar) puts a session at the number you want.
- **Responsive layout.** It redraws to fit on every resize. Messages rewrap with hanging
  indents, and the sidebar hides itself on narrow windows.
- **Highlight and copy text.** Drag the mouse over the chat to highlight text, and
  it's copied when you let go (or turn that off in Settings and copy with `Ctrl+C`).
  Double-click copies a whole message, and right-click opens a menu to copy the
  highlight, a message or the whole chat. `Ctrl+Y` or `/copy`
  copies the last reply, and `/copy all` copies the whole session. Copying uses your
  terminal (OSC 52) plus wl-copy, xclip, xsel, pbcopy or PowerShell when available.
- **Streaming replies** with tokens/sec, Esc to stop, `/retry` to regenerate. The engine
  keeps the processed conversation cached, so follow-up messages start quickly.
- **Long chats keep fitting:** choose in Settings whether the oldest messages are trimmed, or
  summarised by the model once the chat fills 80% of the context window (adjustable). The
  summary is sent in their place; `/summary` shows it and `/compact` summarises now. Each
  model's tokenizer is measured as you chat, so the fitting uses its real token counts.
  A reply that fills the window mid-way (long thinking) is carried on after making room.
- **Check a project's dependencies offline** with `/deps ~/projects/myapp`: the packages in its
  lockfiles (Cargo, npm, yarn, pnpm, Poetry, uv, PDM, Pipenv, pip, Go, Bundler, Composer) are checked against
  [OSV](https://osv.dev) advisory files you download yourself in your browser and import with
  `/deps import all.zip`. chat_killer itself never goes online.

## Agent build: chat_killer-agent

![The agent's approval window: a proposed change to src/main.rs shown as a diff](docs/screenshots/agent.png)

*Experimental: so far tested with small test models, not yet with a range of real tool-using models.*

A separate program, `chat_killer-agent`, adds **agent chats**: the model can use tools on the
files in a folder you choose, and keeps going until the job is done. In a chat, type
`/agent ~/projects/myapp` and ask it something, or ask it to change something.

- **Three modes** (`/mode`): `read` lists, reads and searches files; `edit` (the default) also
  creates and changes files; `full` also runs commands. Every path is confined to the workspace
  (symlinks and `..` included), and `.git` can't be written.
- **Every change is approved:** file changes are shown as a diff, commands as their command line,
  and happen only when you press `y`. `/undo` takes back the last change (old versions are backed
  up), `/changes` lists them.
- **Sandboxed commands:** commands run in a [bubblewrap](https://github.com/containers/bubblewrap)
  sandbox: no network, no home folder (only your toolchains, like rustup, nvm or pyenv, read-only;
  `/sandbox tools off` hides those too), and only the workspace writable. They have a time limit, and
  Esc kills them. `/sandbox off` runs them unconfined (the approval window then says so).
- **Reliable tool calls:** with the built-in engine, a grammar guards every call. Once the model
  starts a `<tool_call>`, it can only write valid JSON for a real tool.
- **You stay in control:** `/permissions ask` also asks before read-only tools, `/steps N`
  limits the steps per message, and Esc stops the agent.
- **Asks instead of guessing:** when the model needs something outside the workspace (current
  docs, an error message, a changelog), it asks you. Paste text or drop saved pages, and they
  become the chat's **sources**, which the model reads under `@sources/`. `/search` opens the
  suggested search in your own browser, and `/skip` lets it carry on without. chat_killer itself
  never goes online.
- **Agent panel:** the workspace, mode and sandbox, how full the context window is, the current
  step, and the files changed. It sits right of the chat in wide windows and below it otherwise
  (or under the sessions, set in Settings); Ctrl+T hides it.

  ![The agent panel right of an agent chat: workspace, context use and the changed files](docs/screenshots/agent-panel.png)
- **Installs next to chat_killer**, with its own single file and pacman package
  (`chat_killer-agent-0.7.0-1-x86_64.pkg.tar.zst`). Both share your settings, models and chats;
  agent chats are marked `%`. The normal chat_killer contains no agent code at all.
- **Works best with tool-trained models** (Qwen, Llama 3.1+, Mistral, Hermes) and a context of
  16384+ tokens. See MANUAL.txt section 22.

## Installing (no compiling)
Download from the [Releases page](https://github.com/KaijuKiller/chat_killer/releases). Prebuilt downloads are made for two kinds of processor:

- **x86_64**: any Intel or AMD 64-bit PC
- **aarch64**: 64-bit ARM, e.g. Raspberry Pi 4/5, ARM laptops, Apple Silicon Macs running Asahi Linux

Each one contains **every CPU variant llama.cpp supports for that architecture**: 14 for x86_64
(from the oldest 64-bit CPUs up to AVX-512 and AMX) and 8 for ARM (armv8.0 up to armv9.2).
It also includes a **Vulkan GPU engine**. At startup chat_killer picks the fastest CPU variant
for your processor and uses your GPU automatically if a Vulkan driver is installed. Otherwise it
quietly runs on the CPU. Everything is inside the download, so it all works offline.

**Single file**, which runs anywhere and needs no installation:
```bash
chmod +x chat_killer-0.7.0-x86_64
./chat_killer-0.7.0-x86_64
```
On first run it unpacks itself (about 60 MB) into `~/.cache/chat_killer/<version>/`, which
takes about a second. Later runs start instantly. To run it as `chat_killer`, copy it somewhere
on your PATH, e.g. `install -m755 chat_killer-0.7.0-x86_64 ~/.local/bin/chat_killer`.
To add it to your applications menu (it opens in your terminal), run it once with
`--install-desktop`; `--uninstall-desktop` takes it out again.

**Arch Linux package**, installed with pacman:
```bash
sudo pacman -U chat_killer-0.7.0-1-x86_64.pkg.tar.zst      # or ...-aarch64.pkg.tar.zst
```
It installs into `/usr/lib/chat_killer/` (plus `/usr/bin/chat_killer`, the docs and an
applications menu entry), with
nothing unpacked at runtime. Remove it with `sudo pacman -R chat_killer`.

**Requirements:** Linux with glibc 2.39 or newer (Arch, Manjaro, Ubuntu 24.04+, Fedora 40+,
Debian 13+, Raspberry Pi OS based on Debian 13). For GPU acceleration, install a Vulkan driver:
on Arch, `vulkan-icd-loader` plus `vulkan-radeon`, `nvidia-utils` or `vulkan-intel`.

**No conflicts:** chat_killer's copy of llama.cpp is private. It is only ever loaded from
chat_killer's own folder (even if `LD_LIBRARY_PATH` points elsewhere), and other programs never
see it. Your llama.cpp, Ollama or Vulkan installs are left alone.

**Check it works** without opening the interface:
```bash
chat_killer --selftest path/to/model.gguf    # prints which CPU variant / GPU it chose
```

## Building from source
chat_killer builds on a newer llama.cpp than the published Rust bindings include, so it supports
recent architectures such as Inkling 2 and Qwen 4. The updated bindings live in `vendor/` (see
[vendor/README.md](vendor/README.md) for what was changed). `vendor/llama-cpp-sys-2/LLAMA_CPP_COMMIT`
records the llama.cpp revision, and `chat_killer --version` prints it.

You need:
- Rust 1.88+ (edition 2024)
- CMake, a C/C++ compiler, and Clang/libclang (used to build llama.cpp)

```bash
cargo build --release
./target/release/chat_killer            # or: ./target/release/chat_killer ~/models/foo.gguf
```

This builds a version for the build machine's CPU type, with llama.cpp linked in. The first
build takes a few minutes. For GPU acceleration in a source build, add `--features vulkan`
(or `cuda`, `rocm`, `metal`).

To make the prebuilt release files yourself (single file, plus the files for the pacman
package), run `packaging/build-release.sh x86_64` (or `aarch64`); add `agent` for
chat_killer-agent. The pacman recipes for the prebuilt files are `packaging/arch-bin/PKGBUILD` and
`packaging/arch-bin-agent/PKGBUILD`; run `makepkg -si` next to one and it downloads that release's
files. The recipe that builds the package from source instead is `packaging/arch/PKGBUILD`.

## Themes

Six colours, each in a plain and a *bright* version, plus *system* (the Entropy_OS desktop
palette). Switch in Settings (F2) or with `/theme`:

![The themes: entropy, emerald, cobalt, amber, amethyst and mono, plain and bright](docs/screenshots/themes.png)

## Keys
| Key | Action |
|---|---|
| Enter / Alt+Enter | send / newline |
| Esc | stop generation |
| Tab | focus sidebar ↔ input |
| F1 | help (all keys & commands) |
| F2 / Ctrl+G | settings & colour theme |
| F3 / Ctrl+P | parameters of loaded model |
| F4 / Ctrl+O | Ollama browser (Enter load, p pull, r refresh) |
| Alt+1…9, Alt+0, Alt+↑/↓, Ctrl+X | switch session (`/go` for any) |
| Ctrl+N | new session |
| Ctrl+B | toggle sidebar |
| Ctrl+T | toggle the agent panel (agent build) |
| PgUp/PgDn, Shift+↑/↓, wheel | scroll |
| drag / double-click | highlight & copy / copy a message |
| Ctrl+Y | copy last reply |
| Ctrl+C | copy highlight, or quit if nothing is highlighted |
| Ctrl+Q | quit |

Commands: `/load /ollama /pull /unload /reload /params /settings /system /name /theme /gpu
/invite /kick /party /rounds /retry /new /rename /delete /clear /export /image /copy /nick /quit`
(`//text` sends a literal `/text`). Start a message with `@Name` in a multiplayer chat to talk
to one member.

## Data
Everything is stored in `$CHAT_KILLER_HOME`. If that is unset, it uses
`$XDG_DATA_HOME/chat_killer`, then `~/.local/share/chat_killer` (`%APPDATA%\chat_killer`
on Windows): `config.json` (settings, theme and saved model parameters), `sessions/*.json`,
`logs/*.log`, `images/` (copies of attached images, per chat), `engine.log` (llama.cpp's output) and `ollama.log` (only if a private Ollama
was started). The single-file version also unpacks itself into `~/.cache/chat_killer/`
(or `$CHAT_KILLER_CACHE_DIR`) and removes older versions from there automatically.

## Notes
- Drag and drop relies on your terminal pasting the file path. Most terminals do this
  (kitty, WezTerm, iTerm2, GNOME Terminal, Windows Terminal, Alacritty).
- The HTTP client used for Ollama is built without TLS to keep dependencies down, so use
  `http://` URLs.
- To use your terminal's own selection instead, hold Shift while dragging, or turn
  mouse support off in Settings.

## Contributing and security

Bug reports and ideas are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test
and report problems. chat_killer-agent edits files and runs commands, so please report security
problems privately, as described in [SECURITY.md](SECURITY.md).

## License
chat_killer is MIT licensed (see `LICENSE`). The binaries include llama.cpp and other open-source
components under their own permissive licenses (MIT, Apache-2.0, BSD-2-Clause, Zlib, Unicode,
Unlicense/public domain); their texts and copyright notices are in `THIRD-PARTY-NOTICES.txt`, which
ships with every release file and package. After changing dependencies, regenerate it with
`python3 packaging/notices.py`.
