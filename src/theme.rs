//! Colour themes. The default, `entropy`, is red on a warm near-black.
//! Each of the six themes has a "bright" version in the colours of the
//! Entropy_OS style guide, and `system` follows the desktop's palette
//! (`crate::palette`). The classic themes share the same near-black
//! neutrals and swap the accent colours.
//!
//! Colours are written as 24-bit RGB. On terminals that don't announce
//! 24-bit colour (`COLORTERM=truecolor` or `24bit`), each theme uses its own
//! 256-colour values and the neutrals their nearest 256-colour match. `CHAT_KILLER_COLORS=256`
//! or `=truecolor` overrides the detection.

use ratatui::style::Color;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub struct Theme {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    /// Main accent: borders, markers, the program badge, selections.
    pub accent: Color,
    /// Bright accent: model nicks, errors, highlights.
    pub bright: Color,
    /// Dark tint: top and status bars, section headers.
    pub dark: Color,
    /// Selected rows and fields that don't have the focus.
    pub select: Color,
    /// Medium tint: nick brackets, separators, editing fields.
    pub mid: Color,
    /// Panel borders, dividers and empty parts of meters.
    pub border: Color,
    /// Text inside ``` code blocks.
    pub code: Color,
    /// Text on an `accent` fill: badges, selections, modal titles.
    pub on_accent: Color,
}

/// The neutral colours of a theme.
pub struct Neutrals {
    /// Window background.
    pub bg: Color,
    /// Main text.
    pub fg: Color,
    /// Hints, timestamps, less important text.
    pub dim: Color,
    /// `dim` text on the bars (`dark`), where it needs to be lighter.
    pub bar_dim: Color,
    /// `mid` on the bars.
    pub bar_mid: Color,
    /// Emphasised text and text on an accent fill.
    pub white: Color,
    /// Faint text: placeholders and disabled.
    pub line: Color,
    /// Good news: added lines, "on", success.
    pub ok: Color,
    /// Removed lines.
    pub bad: Color,
}

/// A theme's accents and neutrals.
pub struct Palette {
    pub theme: Theme,
    pub nt: Neutrals,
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

/// The shared neutrals of the classic themes.
const CLASSIC: [u32; 7] = [
    0x0b0a0a, 0xd8d0d0, 0x7a7072, 0xece6e6, 0x3d3638, 0x7fa36b, 0xd27891,
];

/// A classic theme: its 24-bit colours (accent, bright, dark, mid, code, on
/// accent) and hand-picked 256-colour ones (nearest-match would turn the
/// dark tints grey). Selections use `dark` and borders `mid`, as always.
const fn classic(name: &'static str, c: [u32; 6], i: [u8; 6]) -> (Palette, Palette) {
    let [bg, fg, dim, white, line, ok, bad] = CLASSIC;
    let t = Palette {
        theme: Theme {
            name,
            accent: rgb(c[0]),
            bright: rgb(c[1]),
            dark: rgb(c[2]),
            select: rgb(c[2]),
            mid: rgb(c[3]),
            border: rgb(c[3]),
            code: rgb(c[4]),
            on_accent: rgb(c[5]),
        },
        nt: Neutrals {
            bg: rgb(bg),
            fg: rgb(fg),
            dim: rgb(dim),
            bar_dim: rgb(dim),
            bar_mid: rgb(c[3]),
            white: rgb(white),
            line: rgb(line),
            ok: rgb(ok),
            bad: rgb(bad),
        },
    };
    let x = Color::Indexed;
    let f = Palette {
        theme: Theme {
            name,
            accent: x(i[0]),
            bright: x(i[1]),
            dark: x(i[2]),
            select: x(i[2]),
            mid: x(i[3]),
            border: x(i[3]),
            code: x(i[4]),
            on_accent: x(i[5]),
        },
        nt: Neutrals {
            bg: idx(bg),
            fg: idx(fg),
            dim: idx(dim),
            bar_dim: idx(dim),
            bar_mid: x(i[3]),
            white: idx(white),
            line: idx(line),
            ok: idx(ok),
            bad: idx(bad),
        },
    };
    (t, f)
}

/// The colours of a "bright" theme, in the Entropy_OS style guide's roles.
#[derive(Clone, Copy)]
pub struct Bright {
    /// bright, accent, mid, bar, select (the guide's five accent shades)
    pub reds: [u32; 5],
    pub border: u32,
    pub code: u32,
    pub on_accent: u32,
    /// bg, fg, dim (hints), bar dim (text on bars), line (faint text)
    pub neutrals: [u32; 5],
    pub ok: u32,
    pub bad: u32,
}

/// Entropy's values in the style guide, also what the System theme falls
/// back to for colours the desktop's palette leaves out.
pub const ENTROPY_BRIGHT: Bright = Bright {
    reds: [0xff4e4e, 0xe11622, 0xa8101b, 0x7d0c12, 0x3a0006],
    border: 0x5a141e,
    code: 0xf0b4b8,
    on_accent: 0xffffff,
    neutrals: [0x080404, 0xece2e2, 0x877070, 0xc0acac, 0x6e5c5c],
    ok: 0x78c878,
    bad: 0xff4e4e,
};

impl Bright {
    /// The palette, in 24-bit colour or its nearest 256 colours.
    pub const fn palette(&self, name: &'static str, truecolor: bool) -> Palette {
        const fn c_(hex: u32, truecolor: bool) -> Color {
            if truecolor { rgb(hex) } else { idx(hex) }
        }
        macro_rules! c {
            ($h:expr) => {
                c_($h, truecolor)
            };
        }
        let [bright, accent, mid, bar, select] = self.reds;
        let [bg, fg, dim, bar_dim, line] = self.neutrals;
        Palette {
            theme: Theme {
                name,
                accent: c!(accent),
                bright: c!(bright),
                dark: c!(bar),
                select: c!(select),
                mid: c!(mid),
                border: c!(self.border),
                code: c!(self.code),
                on_accent: c!(self.on_accent),
            },
            nt: Neutrals {
                bg: c!(bg),
                fg: c!(fg),
                dim: c!(dim),
                bar_dim: c!(bar_dim),
                bar_mid: c!(accent),
                white: c!(0xffffff),
                line: c!(line),
                ok: c!(self.ok),
                bad: c!(self.bad),
            },
        }
    }
}

const fn bright(name: &'static str, b: Bright) -> (Palette, Palette) {
    (b.palette(name, true), b.palette(name, false))
}

const fn with(
    reds: [u32; 5],
    border: u32,
    code: u32,
    on_accent: u32,
    neutrals: [u32; 5],
) -> Bright {
    Bright {
        reds,
        border,
        code,
        on_accent,
        neutrals,
        ..ENTROPY_BRIGHT
    }
}

/// The theme that follows the desktop's palette (see `system`).
pub const SYSTEM: &str = "system";

/// Theme names, in menu order; `system` comes last.
pub const NAMES: [&str; 13] = [
    "entropy",
    "entropy bright",
    "cobalt",
    "cobalt bright",
    "emerald",
    "emerald bright",
    "amber",
    "amber bright",
    "amethyst",
    "amethyst bright",
    "mono",
    "mono bright",
    SYSTEM,
];

/// The fixed themes, 24-bit and 256-colour, in the order of `NAMES`.
const THEMES: [(Palette, Palette); 12] = [
    classic(
        "entropy",
        [0xd41f2f, 0xff3d4f, 0x3b0a10, 0x8a1420, 0xf0b4b8, 0xffffff],
        [160, 196, 52, 88, 217, 231],
    ),
    bright("entropy bright", ENTROPY_BRIGHT),
    classic(
        "cobalt",
        [0x2f6fd4, 0x6fa3ff, 0x0a1a3b, 0x1f468a, 0xb4c8f0, 0xffffff],
        [33, 39, 17, 25, 153, 231],
    ),
    bright(
        "cobalt bright",
        with(
            [0x5aa0ff, 0x2f6fe0, 0x1f4fa8, 0x163a7d, 0x06163a],
            0x142a5a,
            0xb4c8f0,
            0xffffff,
            [0x04050a, 0xe2e6ec, 0x707887, 0xacb6c4, 0x5c6270],
        ),
    ),
    classic(
        "emerald",
        [0x3f9e4a, 0x7fd88a, 0x0e2a12, 0x24642c, 0xb8e6bd, 0xffffff],
        [34, 46, 22, 28, 157, 231],
    ),
    bright(
        "emerald bright",
        with(
            [0x4ee08a, 0x16b85a, 0x10883f, 0x0c6430, 0x00301a],
            0x145a2e,
            0xb8e6bd,
            0xffffff,
            [0x040805, 0xe2ece5, 0x708775, 0xacc2b2, 0x5c6e60],
        ),
    ),
    classic(
        "amber",
        [0xe0a43a, 0xf2c063, 0x3b2608, 0x8a5a14, 0xf0dcb4, 0x0b0a0a],
        [208, 214, 94, 130, 223, 232],
    ),
    bright(
        "amber bright",
        with(
            [0xffb04e, 0xe8891a, 0xa8600f, 0x7d460b, 0x3a1f00],
            0x5a3a14,
            0xf0dcb4,
            0x0b0a0a,
            [0x080604, 0xece7e2, 0x877b70, 0xc4b8ac, 0x6e645c],
        ),
    ),
    classic(
        "amethyst",
        [0x9a4fd4, 0xc48aff, 0x260a3b, 0x5a248a, 0xdcc0f0, 0xffffff],
        [135, 171, 53, 91, 183, 231],
    ),
    bright(
        "amethyst bright",
        with(
            [0xc07cff, 0x9a3ee6, 0x6e24a8, 0x521a7d, 0x22063a],
            0x3e145a,
            0xdcc0f0,
            0xffffff,
            [0x070408, 0xe8e2ec, 0x7e7087, 0xb9acc4, 0x665c6e],
        ),
    ),
    classic(
        "mono",
        [0xb5abac, 0xece6e6, 0x1e1b1c, 0x3d3638, 0xd0c8c9, 0x0b0a0a],
        [250, 255, 236, 240, 252, 232],
    ),
    bright(
        "mono bright",
        with(
            [0xffffff, 0xc8c8c8, 0x909090, 0x686868, 0x262626],
            0x3a3a3a,
            0xd0d0d0,
            0x0b0a0a,
            [0x080808, 0xe8e8e8, 0x808080, 0xe0e0e0, 0x606060],
        ),
    ),
];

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

fn palette() -> &'static Palette {
    let i = CURRENT.load(Ordering::Relaxed).min(NAMES.len() - 1);
    let tc = TRUECOLOR.load(Ordering::Relaxed);
    let i = if NAMES[i] == SYSTEM {
        match crate::palette::current(tc) {
            Some(p) => return p,
            None => 0, // no desktop palette: entropy
        }
    } else {
        i
    };
    let (t, f) = &THEMES[i];
    if tc { t } else { f }
}

/// The active theme.
pub fn th() -> &'static Theme {
    &palette().theme
}

/// The active theme's neutral colours.
pub fn nt() -> &'static Neutrals {
    &palette().nt
}

/// The canonical name for a theme name as typed: any case, with spaces,
/// `-` or `_` between the words ("Entropy-Bright"). `crimson`, the old
/// default, is `entropy`.
pub fn canonical(name: &str) -> Option<&'static str> {
    let squash = |s: &str| {
        s.chars()
            .filter(|c| !matches!(c, ' ' | '-' | '_'))
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let want = squash(name.trim());
    if want == "crimson" {
        return Some("entropy");
    }
    NAMES.iter().copied().find(|n| squash(n) == want)
}

/// Switch theme by name (see `canonical`). Returns false if unknown.
pub fn set(name: &str) -> bool {
    match canonical(name).and_then(|n| NAMES.iter().position(|m| *m == n)) {
        Some(i) => {
            if NAMES[i] == SYSTEM {
                crate::palette::load();
            }
            CURRENT.store(i, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// Whether the System theme is the one in use.
pub fn following_system() -> bool {
    NAMES[CURRENT.load(Ordering::Relaxed).min(NAMES.len() - 1)] == SYSTEM
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_themes() {
        for ((t, f), n) in THEMES.iter().zip(NAMES) {
            assert_eq!(t.theme.name, n);
            assert_eq!(f.theme.name, n);
        }
        assert!(set("Cobalt"));
        assert_eq!(th().name, "cobalt");
        assert!(set("entropy-bright"));
        assert_eq!(th().name, "entropy bright");
        assert!(set("EMERALD_BRIGHT"));
        assert_eq!(th().name, "emerald bright");
        assert!(!set("nope"));
        assert!(!set("bright"));
        assert!(set("crimson"));
        assert_eq!(th().name, "entropy");
        assert!(set("entropy"));
    }

    #[test]
    fn classic_themes_keep_their_colours() {
        // entropy is the 0.7.0 look, unchanged.
        let (t, _) = &THEMES[0];
        assert_eq!(t.theme.accent, Color::Rgb(0xd4, 0x1f, 0x2f));
        assert_eq!(t.theme.select, t.theme.dark);
        assert_eq!(t.theme.border, t.theme.mid);
        assert_eq!(t.nt.bar_dim, t.nt.dim);
        assert_eq!(t.nt.bg, Color::Rgb(0x0b, 0x0a, 0x0a));
        // entropy bright is the style guide's.
        let (b, f) = &THEMES[1];
        assert_eq!(b.theme.accent, Color::Rgb(0xe1, 0x16, 0x22));
        assert_eq!(b.theme.dark, Color::Rgb(0x7d, 0x0c, 0x12));
        assert_eq!(b.theme.select, Color::Rgb(0x3a, 0x00, 0x06));
        assert_eq!(b.nt.bg, Color::Rgb(0x08, 0x04, 0x04));
        assert!(matches!(f.theme.accent, Color::Indexed(_)));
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
