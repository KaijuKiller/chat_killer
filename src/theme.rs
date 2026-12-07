//! Colour themes. The default, `entropy`, uses the Entropy_OS palette (the same
//! black and red as tv_killer). Every theme shares the warm near-black
//! neutrals and swaps the accent colours.
//!
//! Colours are written as 24-bit RGB. On terminals that don't announce
//! 24-bit colour (`COLORTERM=truecolor` or `24bit`), each theme uses its own
//! 256-colour values and the neutrals their nearest 256-colour match. `CHAT_KILLER_COLORS=256`
//! or `=truecolor` overrides the detection.

use ratatui::style::Color;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub struct Theme {
    pub name: &'static str,
    /// Main accent: borders, markers, the program badge, selections.
    pub accent: Color,
    /// Bright accent: model nicks, errors, highlights.
    pub bright: Color,
    /// Dark tint: top and status bars, section headers.
    pub dark: Color,
    /// Medium tint: nick brackets, separators, editing fields.
    pub mid: Color,
    /// Text inside ``` code blocks.
    pub code: Color,
    /// Text on an `accent` fill: badges, selections, modal titles.
    pub on_accent: Color,
}

/// Colours every theme shares.
pub struct Neutrals {
    /// Window background.
    pub bg: Color,
    /// Main text.
    pub fg: Color,
    /// Hints, timestamps, less important text.
    pub dim: Color,
    /// Emphasised text and text on an accent fill.
    pub white: Color,
    /// Faint lines and disabled text.
    pub line: Color,
    /// Good news: added lines, "on", success.
    pub ok: Color,
    /// Removed lines.
    pub bad: Color,
}

/// Index of the nearest colour in the xterm 256-colour palette (16–255; the
/// first 16 are left out because terminals redefine them).
const fn nearest(hex: u32) -> u8 {
    let (r, g, b) = (
        (hex >> 16) as i32 & 255,
        (hex >> 8) as i32 & 255,
        hex as i32 & 255,
    );
    let mut best = 16u8;
    let mut best_d = i32::MAX;
    let mut i = 16;
    while i < 256 {
        let (cr, cg, cb) = xterm(i as u8);
        let d = (r - cr) * (r - cr) + (g - cg) * (g - cg) + (b - cb) * (b - cb);
        if d < best_d {
            best_d = d;
            best = i as u8;
        }
        i += 1;
    }
    best
}

/// RGB of an xterm palette entry from 16 to 255.
pub const fn xterm(i: u8) -> (i32, i32, i32) {
    if i >= 232 {
        let v = 8 + (i as i32 - 232) * 10;
        return (v, v, v);
    }
    let n = i as i32 - 16;
    const fn c(v: i32) -> i32 {
        if v == 0 { 0 } else { 55 + v * 40 }
    }
    (c(n / 36), c((n / 6) % 6), c(n % 6))
}

const fn rgb(hex: u32) -> Color {
    Color::Rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

const fn idx(hex: u32) -> Color {
    Color::Indexed(nearest(hex))
}

macro_rules! themes {
    ($($name:literal: $a:literal $b:literal $d:literal $m:literal $c:literal $o:literal
       | $ia:literal $ib:literal $id:literal $im:literal $ic:literal $io:literal;)*) => {
        pub const NAMES: [&str; [$($name),*].len()] = [$($name),*];
        const TRUE: [Theme; NAMES.len()] = [$(Theme {
            name: $name, accent: rgb($a), bright: rgb($b), dark: rgb($d), mid: rgb($m), code: rgb($c), on_accent: rgb($o),
        }),*];
        const FALLBACK: [Theme; NAMES.len()] = [$(Theme {
            name: $name, accent: Color::Indexed($ia), bright: Color::Indexed($ib), dark: Color::Indexed($id),
            mid: Color::Indexed($im), code: Color::Indexed($ic), on_accent: Color::Indexed($io),
        }),*];
    };
}

macro_rules! neutrals {
    ($($field:ident: $hex:literal),*) => {
        const NEUTRALS_TRUE: Neutrals = Neutrals { $($field: rgb($hex)),* };
        const NEUTRALS_FALLBACK: Neutrals = Neutrals { $($field: idx($hex)),* };
    };
}

// 24-bit colours, then the hand-picked 256-colour ones used without 24-bit
// support (nearest-match would turn the dark tints grey).
//          accent   bright   dark     mid      code     on accent  | 256 colours
themes! {
    "entropy":  0xd41f2f 0xff3d4f 0x3b0a10 0x8a1420 0xf0b4b8 0xffffff | 160 196 52 88 217 231;
    "emerald":  0x3f9e4a 0x7fd88a 0x0e2a12 0x24642c 0xb8e6bd 0xffffff | 34 46 22 28 157 231;
    "cobalt":   0x2f6fd4 0x6fa3ff 0x0a1a3b 0x1f468a 0xb4c8f0 0xffffff | 33 39 17 25 153 231;
    "amber":    0xe0a43a 0xf2c063 0x3b2608 0x8a5a14 0xf0dcb4 0x0b0a0a | 208 214 94 130 223 232;
    "amethyst": 0x9a4fd4 0xc48aff 0x260a3b 0x5a248a 0xdcc0f0 0xffffff | 135 171 53 91 183 231;
    "mono":     0xb5abac 0xece6e6 0x1e1b1c 0x3d3638 0xd0c8c9 0x0b0a0a | 250 255 236 240 252 232;
}

neutrals!(
    bg: 0x0b0a0a,
    fg: 0xd8d0d0,
    dim: 0x7a7072,
    white: 0xece6e6,
    line: 0x3d3638,
    ok: 0x7fa36b,
    bad: 0xd27891
);

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static TRUECOLOR: AtomicBool = AtomicBool::new(true);

/// Decide between 24-bit and 256 colours from the environment. Called once
/// at start, before the first frame.
pub fn detect() {
    let forced = std::env::var("CHAT_KILLER_COLORS").unwrap_or_default();
    let colorterm = std::env::var("COLORTERM").unwrap_or_default();
    TRUECOLOR.store(truecolor(&forced, &colorterm), Ordering::Relaxed);
}

fn truecolor(forced: &str, colorterm: &str) -> bool {
    match forced.trim().to_ascii_lowercase().as_str() {
        "256" => false,
        "truecolor" | "24bit" | "24-bit" => true,
        _ => matches!(colorterm.trim(), "truecolor" | "24bit"),
    }
}

/// Force 24-bit colour on or off (screenshots and tests).
#[cfg(test)]
pub fn set_truecolor(on: bool) {
    TRUECOLOR.store(on, Ordering::Relaxed);
}

/// The active theme.
pub fn th() -> &'static Theme {
    let i = CURRENT.load(Ordering::Relaxed).min(NAMES.len() - 1);
    if TRUECOLOR.load(Ordering::Relaxed) {
        &TRUE[i]
    } else {
        &FALLBACK[i]
    }
}

/// The colours every theme shares.
pub fn nt() -> &'static Neutrals {
    if TRUECOLOR.load(Ordering::Relaxed) {
        &NEUTRALS_TRUE
    } else {
        &NEUTRALS_FALLBACK
    }
}

/// Switch theme by name (case-insensitive). `crimson`, the old default, is
/// taken as `entropy`. Returns false if unknown.
pub fn set(name: &str) -> bool {
    let name = name.trim();
    let name = if name.eq_ignore_ascii_case("crimson") {
        "entropy"
    } else {
        name
    };
    match NAMES.iter().position(|n| n.eq_ignore_ascii_case(name)) {
        Some(i) => {
            CURRENT.store(i, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_themes() {
        for ((t, f), n) in TRUE.iter().zip(&FALLBACK).zip(NAMES) {
            assert_eq!(t.name, n);
            assert_eq!(f.name, n);
        }
        assert!(set("Cobalt"));
        assert_eq!(th().name, "cobalt");
        assert!(!set("nope"));
        assert!(set("crimson"));
        assert_eq!(th().name, "entropy");
        assert!(set("entropy"));
    }

    #[test]
    fn fallback_picks_the_nearest_256_colour() {
        assert_eq!(nearest(0x000000), 16);
        assert_eq!(nearest(0xffffff), 231);
        assert_eq!(nearest(0xd70000), 160);
        assert_eq!(nearest(0x080808), 232);
        // The Entropy red lands on a red, not a grey or a pink.
        let (r, g, b) = xterm(nearest(0xd41f2f));
        assert!(r > 150 && g < 60 && b < 80, "{r},{g},{b}");
    }

    #[test]
    fn truecolor_detection() {
        assert!(truecolor("", "truecolor"));
        assert!(truecolor("", "24bit"));
        assert!(!truecolor("", ""));
        assert!(!truecolor("256", "truecolor"));
        assert!(truecolor("truecolor", ""));
    }
}
