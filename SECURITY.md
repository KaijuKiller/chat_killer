# Security

## Reporting a problem

Please report security problems **privately**, not in a public issue: use
[Report a vulnerability](https://github.com/KaijuKiller/chat_killer/security/advisories/new)
on the repository's Security tab. Include what you did, what happened, and the version
(`chat_killer --version`). You'll get an answer as soon as possible; this is a small
hobby project, so please allow a few days.

Only the newest release is supported with fixes.

## What chat_killer does on your machine

**chat_killer** (the normal program) runs models locally and only reaches the network to
talk to Ollama, at the address in Settings (by default `http://127.0.0.1:11434`). It opens
no ports itself. If it starts a private Ollama, that one listens only on this machine
(127.0.0.1, a free port). It stores settings and chats in `~/.local/share/chat_killer/`.

chat_killer has **no code that fetches anything from the internet**: no update checks, no
telemetry, no downloads, no web tools. It works fully offline. The only network connection
it makes is to the Ollama address above. In chat_killer-agent, `/search` hands a search
URL to your own browser (`xdg-open`); chat_killer never reads the result. What you choose
to paste or drop becomes a source the model reads.

**chat_killer-agent** lets a model use tools on a workspace folder you choose. A model can
be wrong, confused, or steered by text it reads (a file in the workspace can contain
instructions aimed at the model). The agent is designed so that a misbehaving model can't do
harm without you approving it:

- **Workspace only.** Every path the model gives is resolved, symlinks and `..` included, and
  refused if it leads outside the workspace. Nothing inside `.git` can be written.
- **Modes.** `read` mode can only look. `edit` mode can also change files. Only `full` mode
  can run commands.
- **Approval.** Every file change is shown as a diff, and every command as its command line,
  and happens only when you press `y`. A change is written only if the file still matches
  what you were shown. "Always allow" exists for file changes, and for commands only while
  the sandbox is on.
- **Undo.** Changed files are backed up first, and `/undo` restores them. Changes made by
  commands are not covered.
- **Sandbox.** Commands run in [bubblewrap](https://github.com/containers/bubblewrap):
  - there is no network
  - only the workspace can be changed
  - `/usr`, `/etc` and `/opt` can be read, not changed
  - your home folder is hidden, apart from known toolchain folders (rustup, nvm, pyenv, ...),
    which are read-only. Credentials such as `~/.cargo/credentials.toml` and `~/.ssh` stay
    hidden.
  - commands can't see or signal your other programs or type into your terminal
- **Limits.** Commands are killed after their time limit (default 60 seconds), when you press
  Esc, and when you quit.

### What this does not protect against

- **Commands you approve.** The sandbox limits a command, but inside the workspace it can do
  anything: delete files, rewrite your code, or plant a script that something else runs
  later (a build script, a git hook outside `.git`, a test). Read every command and diff
  before pressing `y`.
- **`/sandbox off`.** Commands then run as you, with your files and network. The approval
  window says "NOT sandboxed" when this is the case.
- **The workspace's own contents.** Anything in the workspace can be read by the model and
  ends up in its context. Don't point the agent at a folder holding secrets (`.env` files,
  keys).
- **Sources you give it.** Pages you paste or drop for the agent (ask_user) are read-only to
  it and are presented as reference material, not instructions, but a web page can still
  contain text meant to steer a model. The approvals above apply whatever it reads.
- **The kernel and bubblewrap themselves.** The sandbox relies on Linux namespaces. It is
  strong, but it isn't a virtual machine.

If you find a way around any of the protections listed above, that's a security problem;
please report it privately as described at the top.
