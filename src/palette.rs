//! The System theme: the colours of the Entropy_OS desktop, read from its
//! palette file (style guide A4):
//!
//! 1. `$XDG_CONFIG_HOME/entropy/palette.toml` (the user's, written by Settings)
//! 2. `/etc/entropy/theme/palette.toml` (the system default)
//! 3. neither: the `entropy` theme.
//!
//! The palette's keys (`bg.base`, `red.primary`, …) map onto the theme's
//! roles; unknown keys are ignored and missing ones take Entropy's values.
//! Settings sends SIGUSR1 to recolour running apps: the signal only sets a
//! flag, and the main loop calls `reload_if_asked`.

use crate::theme::{Bright, ENTROPY_BRIGHT, Palette};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// The loaded palette (24-bit and 256-colour), or null when the desktop has
/// none. Each load leaks the previous one: a few hundred bytes per reload.
static LOADED: AtomicPtr<[Palette; 2]> = AtomicPtr::new(std::ptr::null_mut());
static RELOAD: AtomicBool = AtomicBool::new(false);

/// The palette files, most specific first.
fn files() -> Vec<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
    let mut v = Vec::new();
    if let Some(c) = config {
        v.push(c.join("entropy/palette.toml"));
    }
    v.push(PathBuf::from("/etc/entropy/theme/palette.toml"));
    v
}

/// Read the desktop's palette (again). Without one, the System theme looks
/// like `entropy`.
pub fn load() {
    let found = files()
        .into_iter()
        .find_map(|f| std::fs::read_to_string(f).ok());
    let new = found.map(|text| {
        let b = from_keys(&parse(&text));
        Box::into_raw(Box::new([
            b.palette(crate::theme::SYSTEM, true),
            b.palette(crate::theme::SYSTEM, false),
        ]))
    });
    LOADED.store(new.unwrap_or(std::ptr::null_mut()), Ordering::Release);
    register();
}

/// The desktop's palette, if it has one.
pub fn current(truecolor: bool) -> Option<&'static Palette> {
    let p = LOADED.load(Ordering::Acquire);
    // SAFETY: a stored pointer comes from Box::into_raw and is never freed.
    let pair = unsafe { p.as_ref() }?;
    Some(&pair[if truecolor { 0 } else { 1 }])
}

/// `key = "#rrggbb"` lines, under `[table]` headers or with dotted keys,
/// as `table.key` → `rrggbb`. Comments and anything else are skipped.
fn parse(text: &str) -> HashMap<String, u32> {
    let mut out = HashMap::new();
    let mut table = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(t) = line.strip_prefix('[').and_then(|l| l.split_once(']')) {
            table = t.0.trim().trim_matches('"').to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().trim_matches('"');
        let key = if table.is_empty() {
            key.to_string()
        } else {
            format!("{table}.{key}")
        };
        // The value: a quoted "#rrggbb", maybe followed by a comment.
        let v = v.trim();
        let Some(v) = v.strip_prefix('"').and_then(|v| v.split('"').next()) else {
            continue;
        };
        if let Some(hex) = v.strip_prefix('#').filter(|h| h.len() == 6)
            && let Ok(n) = u32::from_str_radix(hex, 16)
        {
            out.insert(key.to_ascii_lowercase(), n);
        }
    }
    out
}

/// The theme for a palette's keys (style guide F1), Entropy's values for
/// the ones it leaves out.
fn from_keys(k: &HashMap<String, u32>) -> Bright {
    let e = ENTROPY_BRIGHT;
    let get = |key: &str, default: u32| k.get(key).copied().unwrap_or(default);
    let reds = [
        get("red.bright", e.reds[0]),
        get("red.primary", e.reds[1]),
        get("red.mid", e.reds[2]),
        get("red.dim", e.reds[3]),
        get("red.deep", e.reds[4]),
    ];
    let fg = get("fg.primary", e.neutrals[1]);
    let muted = get("fg.muted", e.neutrals[2]);
    Bright {
        reds,
        border: get("bg.line", e.border),
        // Code text: the main text tinted towards the bright accent.
        code: mix(fg, reds[0], 35),
        on_accent: e.on_accent,
        neutrals: [
            get("bg.base", e.neutrals[0]),
            fg,
            muted,
            get("fg.secondary", e.neutrals[3]),
            mix(muted, get("bg.base", e.neutrals[0]), 25),
        ],
        ok: get("status.ok", e.ok),
        bad: get("status.error", e.bad),
    }
}

/// `a` moved `pct` percent of the way to `b`.
fn mix(a: u32, b: u32, pct: u32) -> u32 {
    let ch = |s: u32| {
        let (x, y) = ((a >> s) & 255, (b >> s) & 255);
        ((x * (100 - pct) + y * pct) / 100) << s
    };
    ch(16) | ch(8) | ch(0)
}

/// Ask Settings to signal this program when the palette changes: its name
/// goes in `$XDG_CONFIG_HOME/entropy/themed-apps`, if the desktop keeps
/// that folder (on other systems nothing is written).
fn register() {
    let Some(dir) = files()
        .into_iter()
        .next()
        .and_then(|f| f.parent().map(PathBuf::from))
        .filter(|d| d.is_dir())
    else {
        return;
    };
    let name = if cfg!(feature = "agent") {
        "chat_killer-agent"
    } else {
        "chat_killer"
    };
    let list = dir.join("themed-apps");
    let text = std::fs::read_to_string(&list).unwrap_or_default();
    if text.lines().any(|l| l.trim() == name) {
        return;
    }
    let sep = if text.is_empty() || text.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    let _ = std::fs::write(&list, format!("{text}{sep}{name}\n"));
}

/// Reload the palette on SIGUSR1 (see `reload_if_asked`).
pub fn listen() {
    #[cfg(unix)]
    {
        extern "C" fn on_signal(_: libc::c_int) {
            RELOAD.store(true, Ordering::Relaxed);
        }
        // SAFETY: the handler only stores to an atomic.
        unsafe {
            libc::signal(libc::SIGUSR1, on_signal as *const () as libc::sighandler_t);
        }
    }
}

/// Reload the palette if the desktop asked for it since the last call.
/// Returns whether the screen needs redrawing.
pub fn reload_if_asked() -> bool {
    if !RELOAD.swap(false, Ordering::Relaxed) {
        return false;
    }
    load();
    crate::theme::following_system()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_desktop_palette() {
        let k = parse(
            "# Entropy_OS palette\n[bg]\nbase = \"#00040e\"  # cobalt\nline = \"#142a5a\"\n\n[red]\nprimary = \"#2f6fe0\"\nbright = '#5aa0ff'\n\"fg.primary\" = \"#e2e6ec\"\nstatus.ok = \"#78c878\"\nbroken = \"blue\"\n",
        );
        assert_eq!(k["bg.base"], 0x00040e);
        assert_eq!(k["bg.line"], 0x142a5a);
        assert_eq!(k["red.primary"], 0x2f6fe0);
        assert!(!k.contains_key("red.bright"), "only double quotes");
        assert_eq!(k["red.fg.primary"], 0xe2e6ec, "a key under [red]");
        assert!(!k.contains_key("red.broken"));
        let b = from_keys(&k);
        assert_eq!(b.reds[1], 0x2f6fe0);
        assert_eq!(b.neutrals[0], 0x00040e);
        assert_eq!(b.border, 0x142a5a);
        // Left out: Entropy's.
        assert_eq!(b.reds[0], ENTROPY_BRIGHT.reds[0]);
        assert_eq!(b.reds[3], ENTROPY_BRIGHT.reds[3]);
        // Dotted keys at the top level work too.
        let k = parse("red.primary = \"#16b85a\"\n");
        assert_eq!(from_keys(&k).reds[1], 0x16b85a);
    }

    #[test]
    fn mixing() {
        assert_eq!(mix(0x000000, 0xffffff, 0), 0x000000);
        assert_eq!(mix(0x000000, 0xffffff, 100), 0xffffff);
        assert_eq!(mix(0x000000, 0xc8c8c8, 50), 0x646464);
    }
}
