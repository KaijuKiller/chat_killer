//! Simple colour themes. Each one keeps the black background and swaps the
//! accent colours. Colours come from the 256-colour palette, which nearly
//! every terminal supports.

use ratatui::style::Color;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Theme {
    pub name: &'static str,
    /// Main accent: borders, markers, the program badge.
    pub accent: Color,
    /// Bright accent: model nicks, errors, highlights.
    pub bright: Color,
    /// Dark tint: top and status bars, selection backgrounds.
    pub dark: Color,
    /// Medium tint: nick brackets, separators, editing fields.
    pub mid: Color,
    /// Text inside ``` code blocks.
    pub code: Color,
}

pub const THEMES: [Theme; 6] = [
    Theme {
        name: "crimson",
        accent: Color::Indexed(160),
        bright: Color::Indexed(196),
        dark: Color::Indexed(52),
        mid: Color::Indexed(88),
        code: Color::Indexed(217),
    },
    Theme {
        name: "emerald",
        accent: Color::Indexed(34),
        bright: Color::Indexed(46),
        dark: Color::Indexed(22),
        mid: Color::Indexed(28),
        code: Color::Indexed(157),
    },
    Theme {
        name: "cobalt",
        accent: Color::Indexed(33),
        bright: Color::Indexed(39),
        dark: Color::Indexed(17),
        mid: Color::Indexed(25),
        code: Color::Indexed(153),
    },
    Theme {
        name: "amber",
        accent: Color::Indexed(208),
        bright: Color::Indexed(214),
        dark: Color::Indexed(94),
        mid: Color::Indexed(130),
        code: Color::Indexed(223),
    },
    Theme {
        name: "amethyst",
        accent: Color::Indexed(135),
        bright: Color::Indexed(171),
        dark: Color::Indexed(53),
        mid: Color::Indexed(91),
        code: Color::Indexed(183),
    },
    Theme {
        name: "mono",
        accent: Color::Indexed(250),
        bright: Color::Indexed(255),
        dark: Color::Indexed(236),
        mid: Color::Indexed(240),
        code: Color::Indexed(252),
    },
];

pub const NAMES: [&str; 6] = ["crimson", "emerald", "cobalt", "amber", "amethyst", "mono"];

static CURRENT: AtomicUsize = AtomicUsize::new(0);

/// The active theme.
pub fn th() -> &'static Theme {
    &THEMES[CURRENT.load(Ordering::Relaxed).min(THEMES.len() - 1)]
}

/// Switch theme by name (case-insensitive). Returns false if unknown.
pub fn set(name: &str) -> bool {
    match THEMES
        .iter()
        .position(|t| t.name.eq_ignore_ascii_case(name.trim()))
    {
        Some(i) => {
            CURRENT.store(i, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn names_match_themes() {
        for (t, n) in super::THEMES.iter().zip(super::NAMES) {
            assert_eq!(t.name, n);
        }
        assert!(super::set("Cobalt"));
        assert_eq!(super::th().name, "cobalt");
        assert!(!super::set("nope"));
        assert!(super::set("crimson"));
    }
}
