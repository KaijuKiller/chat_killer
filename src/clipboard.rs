//! Copy text to the clipboard without extra dependencies.
//!
//! Two methods are used together:
//! * an OSC 52 escape sequence, which asks the terminal itself to set the
//!   clipboard (works over SSH and in most modern terminals), and
//! * the platform's clipboard tool if one is installed (wl-copy, xclip, xsel,
//!   pbcopy, or PowerShell on Windows / WSL).

use crate::util::base64;
use std::io::Write;
use std::process::{Command, Stdio};

/// Largest payload sent through OSC 52; many terminals reject bigger ones.
const OSC52_MAX: usize = 100_000;

const POWERSHELL_SET: &str = "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())";

/// Copy `text`. Returns a short description of how it was copied.
pub fn copy(text: &str) -> String {
    let n = text.chars().count();
    let osc_sent = send_osc52(text);
    match system_copy(text) {
        Some(tool) => format!("copied {n} characters to the clipboard (via {tool})"),
        None if osc_sent => format!("copied {n} characters via your terminal (OSC 52)"),
        None => format!(
            "{n} characters is too much for the terminal clipboard — install wl-clipboard, xclip or xsel"
        ),
    }
}

fn send_osc52(text: &str) -> bool {
    let b64 = base64(text.as_bytes());
    if b64.len() > OSC52_MAX {
        return false;
    }
    let mut out = std::io::stdout();
    let mut seq = format!("\x1b]52;c;{b64}\x07");
    if std::env::var_os("TMUX").is_some() {
        // Also pass the sequence through tmux to the outer terminal.
        seq.push_str(&format!("\x1bPtmux;\x1b\x1b]52;c;{b64}\x07\x1b\\"));
    }
    out.write_all(seq.as_bytes())
        .and_then(|_| out.flush())
        .is_ok()
}

fn is_wsl() -> bool {
    std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|r| r.to_ascii_lowercase().contains("microsoft"))
        .unwrap_or(false)
}

fn candidates() -> Vec<(&'static str, Vec<&'static str>)> {
    if cfg!(target_os = "macos") {
        return vec![("pbcopy", vec![])];
    }
    if cfg!(windows) {
        return vec![("powershell", vec!["-NoProfile", "-Command", POWERSHELL_SET])];
    }
    let mut v = Vec::new();
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        v.push(("wl-copy", vec![]));
    }
    if std::env::var_os("DISPLAY").is_some() {
        v.push(("xclip", vec!["-selection", "clipboard"]));
        v.push(("xsel", vec!["--clipboard", "--input"]));
    }
    if is_wsl() {
        v.push((
            "powershell.exe",
            vec!["-NoProfile", "-Command", POWERSHELL_SET],
        ));
    }
    v
}

fn system_copy(text: &str) -> Option<&'static str> {
    for (cmd, args) in candidates() {
        let Ok(mut child) = Command::new(cmd)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        let ok = child
            .stdin
            .take()
            .is_some_and(|mut stdin| stdin.write_all(text.as_bytes()).is_ok());
        if !ok {
            let _ = child.kill();
            let _ = child.wait();
            continue;
        }
        // Some tools stay alive to serve the selection; reap them off-thread.
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        return Some(cmd);
    }
    None
}
