//! Images shown in the chat, in a frame with the file name on a tab
//! underneath.
//!
//! The terminal is asked once, at start-up, how it can draw pictures:
//! kitty's graphics protocol (Ghostty, kitty), sixel (foot, xterm, …) or
//! iTerm2's. Terminals that can't draw pictures get a block preview made of
//! coloured half-characters. Everything happens between chat_killer and the
//! terminal; nothing goes online.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use image::DynamicImage;
use ratatui::layout::{Rect, Size};
use ratatui::text::{Line, Span};
use ratatui_image::FontSize;
use ratatui_image::picker::{Picker, ProtocolType};
use ratatui_image::sliced::{SignedPosition, SlicedImage, SlicedProtocol};

/// How images are shown in the chat (the "Images in the chat" setting).
pub const MODES: [&str; 3] = ["auto", "blocks", "off"];

pub fn mode_label(m: &str) -> &'static str {
    match m {
        "blocks" => "block previews",
        "off" => "names only",
        _ => "pictures (best the terminal can do)",
    }
}

/// The tallest a picture may be, in rows.
const MAX_ROWS: u16 = 14;
/// The smallest picture worth drawing, in rows and columns.
const MIN_ROWS: u16 = 3;
const MIN_COLS: u16 = 8;
/// Encoded pictures kept for redrawing (each a few hundred KB at most).
const KEEP: usize = 24;

/// A picture's place in the chat's lines.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// The line with the picture's first row (just under the frame's top).
    pub line: usize,
    /// Column of the picture, from the chat's left edge.
    pub col: u16,
    pub size: Size,
    pub path: PathBuf,
    /// The whole frame, tab included: its first line, column, width and
    /// height (for clicks).
    pub frame_line: usize,
    pub frame_col: u16,
    pub frame_w: u16,
    pub frame_h: u16,
}

/// What the chat needs to lay out a picture.
pub struct Frame {
    pub size: Size,
    /// Width inside the frame (at least the picture's).
    pub inner: u16,
}

pub struct Pictures {
    picker: Option<Picker>,
    /// Pixel size of each image (None: it can't be read).
    dims: HashMap<PathBuf, Option<(u32, u32)>>,
    encoded: HashMap<(PathBuf, Size), SlicedProtocol>,
    order: Vec<(PathBuf, Size)>,
}

impl Default for Pictures {
    /// Block previews with an ordinary font shape, until `detect` runs (and
    /// in tests).
    fn default() -> Self {
        Self {
            picker: Some(Picker::halfblocks()),
            dims: HashMap::new(),
            encoded: HashMap::new(),
            order: Vec::new(),
        }
    }
}

impl Pictures {
    /// Ask the terminal what it can draw. Run once the screen is set up and
    /// before reading any input. `mode` is the setting; CHAT_KILLER_IMAGES
    /// (kitty, sixel, iterm2, blocks or off) overrides it.
    pub fn detect(&mut self, mode: &str) {
        let forced = std::env::var("CHAT_KILLER_IMAGES").unwrap_or_default();
        let mode = if forced.is_empty() {
            mode
        } else {
            forced.as_str()
        };
        self.encoded.clear();
        self.order.clear();
        self.picker = match mode {
            "off" => None,
            "blocks" | "halfblocks" => Some(Picker::halfblocks()),
            _ => {
                // Also ask whether kitty pictures may be sent compressed
                // (used only if the terminal says yes).
                let options = ratatui_image::picker::cap_parser::QueryStdioOptions {
                    kitty_compression: true,
                    ..Default::default()
                };
                let asked = std::time::Instant::now();
                let mut p = Picker::from_query_stdio_with_options(options)
                    .unwrap_or_else(|_| Picker::halfblocks());
                if asked.elapsed() >= std::time::Duration::from_millis(1900) {
                    // The terminal didn't answer in time, and the question's
                    // reader is still waiting for an answer: give it one
                    // (every terminal answers this status report), so it
                    // doesn't take the first keys typed instead.
                    use std::io::Write;
                    let mut out = std::io::stdout();
                    let _ = out.write_all(b"\x1b[5n");
                    let _ = out.flush();
                    std::thread::sleep(std::time::Duration::from_millis(150));
                }
                match mode {
                    "kitty" => p.set_protocol_type(ProtocolType::Kitty),
                    "sixel" => p.set_protocol_type(ProtocolType::Sixel),
                    "iterm2" => p.set_protocol_type(ProtocolType::Iterm2),
                    _ => {}
                }
                Some(p)
            }
        };
    }

    /// Change the setting while running (block previews and names only
    /// need no question to the terminal).
    pub fn set_mode(&mut self, mode: &str) {
        match mode {
            "off" | "blocks" => self.detect(mode),
            _ if self
                .picker
                .as_ref()
                .is_none_or(|p| p.protocol_type() == ProtocolType::Halfblocks) =>
            {
                self.detect(mode)
            }
            _ => {}
        }
    }

    /// How the terminal draws pictures, for /images and the help.
    pub fn describe(&self) -> &'static str {
        match self.picker.as_ref().map(Picker::protocol_type) {
            None => "names only",
            Some(ProtocolType::Kitty) => "pictures (kitty graphics)",
            Some(ProtocolType::Sixel) => "pictures (sixel)",
            Some(ProtocolType::Iterm2) => "pictures (iTerm2 images)",
            Some(ProtocolType::Halfblocks) => "block previews",
        }
    }

    fn font(&self) -> FontSize {
        self.picker
            .as_ref()
            .map(Picker::font_size)
            .unwrap_or(FontSize::new(10, 20))
    }

    fn dims(&mut self, path: &Path) -> Option<(u32, u32)> {
        *self.dims.entry(path.to_path_buf()).or_insert_with(|| {
            image::ImageReader::open(path)
                .ok()?
                .with_guessed_format()
                .ok()?
                .into_dimensions()
                .ok()
        })
    }

    /// The frame for an image, if it is shown as a picture: at most
    /// `max_cols` wide inside the frame and at most `max_rows` tall.
    pub fn frame(
        &mut self,
        path: &Path,
        tab_w: u16,
        max_cols: u16,
        max_rows: u16,
    ) -> Option<Frame> {
        self.picker.as_ref()?;
        let (w, h) = self.dims(path)?;
        let font = self.font();
        let size = fit(w, h, font, max_cols, max_rows.min(MAX_ROWS))?;
        let inner = size.width.max(tab_w + 2).min(max_cols);
        Some(Frame { size, inner })
    }

    /// Draw the pictures that are (partly) visible. `first` is the chat line
    /// at the top of `area`.
    pub fn draw(
        &mut self,
        buf: &mut ratatui::buffer::Buffer,
        area: Rect,
        first: usize,
        places: &[Placement],
    ) {
        let Some(picker) = &self.picker else {
            return;
        };
        for p in places {
            let top = p.line as i64 - first as i64;
            if top >= area.height as i64 || top + (p.size.height as i64) <= 0 {
                continue;
            }
            let key = (p.path.clone(), p.size);
            if !self.encoded.contains_key(&key) {
                let Some(img) = decode(&p.path) else {
                    continue;
                };
                let Ok(proto) = SlicedProtocol::new(picker, img, Some(p.size)) else {
                    continue;
                };
                self.encoded.insert(key.clone(), proto);
                self.order.push(key.clone());
                if self.order.len() > KEEP {
                    let old = self.order.remove(0);
                    self.encoded.remove(&old);
                }
            }
            let pos = SignedPosition::from((
                p.col as i16,
                top.clamp(i16::MIN as i64, i16::MAX as i64) as i16,
            ));
            ratatui::widgets::Widget::render(SlicedImage::new(&self.encoded[&key], pos), area, buf);
        }
    }
}

fn decode(path: &Path) -> Option<DynamicImage> {
    image::ImageReader::open(path)
        .ok()?
        .with_guessed_format()
        .ok()?
        .decode()
        .ok()
}

/// The picture's size in cells: as tall as `max_rows` allows (and no larger
/// than the image itself), keeping its shape.
fn fit(w: u32, h: u32, font: FontSize, max_cols: u16, max_rows: u16) -> Option<Size> {
    if w == 0 || h == 0 || max_cols < MIN_COLS || max_rows < MIN_ROWS {
        return None;
    }
    let (fw, fh) = (font.width.max(1) as f64, font.height.max(1) as f64);
    // Cells the image would take at its own size.
    let natural_rows = (h as f64 / fh).ceil();
    let rows = natural_rows.min(max_rows as f64).max(1.0);
    let mut cols = (rows * fh * w as f64 / h as f64 / fw).round();
    let mut rows = rows;
    if cols > max_cols as f64 {
        cols = max_cols as f64;
        rows = (cols * fw * h as f64 / w as f64 / fh).round().max(1.0);
    }
    Some(Size::new((cols as u16).max(1), rows as u16))
}

/// A file name shortened in the middle to `max` columns, keeping the
/// extension.
pub fn short_name(name: &str, max: usize) -> String {
    let n = name.chars().count();
    if n <= max {
        return name.to_string();
    }
    if max < 4 {
        return name.chars().take(max).collect();
    }
    let ext = name
        .rfind('.')
        .map(|i| &name[i..])
        .filter(|e| e.chars().count() <= 6)
        .unwrap_or("");
    let keep_end = ext.chars().count() + 2.min(max / 4);
    let keep_start = max - 1 - keep_end.min(max - 2);
    let start: String = name.chars().take(keep_start).collect();
    let end: String = name.chars().skip(n - (max - 1 - keep_start)).collect();
    format!("{start}…{end}")
}

/// The frame's lines (without the chat's indent): the top, one empty row
/// per picture row, then the tab with the name and, if there is room, the
/// size on the right (or just after the tab, up to `max_w` columns, when
/// the frame is too narrow for it).
///
/// ```text
/// ┌──────────────────────┐
/// │                      │
/// ├──────────┬───────────┘
/// │ name.png │  640×480 · 37 KB
/// └──────────┘
/// ```
#[allow(clippy::too_many_arguments)]
pub fn frame_lines(
    name: &str,
    meta: &str,
    inner: u16,
    rows: u16,
    max_w: usize,
    border: ratatui::style::Style,
    tab: ratatui::style::Style,
    dim: ratatui::style::Style,
) -> Vec<Line<'static>> {
    let inner = inner as usize;
    let tab_text = format!(" {} ", short_name(name, inner.saturating_sub(4).max(1)));
    let tw = tab_text.chars().count();
    let mut out = vec![Line::from(Span::styled(
        format!("┌{}┐", "─".repeat(inner)),
        border,
    ))];
    for _ in 0..rows {
        out.push(Line::from(vec![
            Span::styled("│", border),
            Span::raw(" ".repeat(inner)),
            Span::styled("│", border),
        ]));
    }
    let rest = inner.saturating_sub(tw + 1);
    out.push(Line::from(Span::styled(
        format!("├{}┬{}┘", "─".repeat(tw), "─".repeat(rest)),
        border,
    )));
    let mut row = vec![
        Span::styled("│", border),
        Span::styled(tab_text, tab),
        Span::styled("│", border),
    ];
    let meta_w = meta.chars().count();
    if !meta.is_empty() && rest + 1 >= meta_w + 3 {
        row.push(Span::raw(" ".repeat(rest + 1 - meta_w - 1)));
        row.push(Span::styled(meta.to_string(), dim));
    } else if !meta.is_empty() && tw + 2 + 2 + meta_w <= max_w {
        row.push(Span::raw("  "));
        row.push(Span::styled(meta.to_string(), dim));
    }
    out.push(Line::from(row));
    out.push(Line::from(Span::styled(
        format!("└{}┘", "─".repeat(tw)),
        border,
    )));
    out
}

/// Pixel size and file size, for the tab's right side.
pub fn meta(pictures: &mut Pictures, path: &Path, bytes: u64) -> String {
    match pictures.dims(path) {
        Some((w, h)) => format!("{w}×{h} · {}", crate::util::human_bytes(bytes)),
        None => crate::util::human_bytes(bytes),
    }
}

/// Open an image (or a page) with the desktop's own program, detached from
/// the terminal.
pub fn open_with_desktop(target: &str) -> Result<(), String> {
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(opener)
        .arg(target)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("{opener}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_keep_their_shape() {
        let font = FontSize::new(10, 20);
        // 16:9 at 12 rows: 12*20 = 240 px tall → 427 px wide → 43 columns
        assert_eq!(fit(1280, 720, font, 80, 12), Some(Size::new(43, 12)));
        // too wide for the room: as wide as allowed, fewer rows
        assert_eq!(fit(1280, 720, font, 30, 12), Some(Size::new(30, 8)));
        // a small image stays small
        assert_eq!(fit(64, 40, font, 80, 12), Some(Size::new(6, 2)));
        // no room
        assert_eq!(fit(1280, 720, font, 4, 12), None);
        assert_eq!(fit(0, 720, font, 80, 12), None);
    }

    #[test]
    fn long_names_keep_their_extension() {
        assert_eq!(short_name("cat.png", 20), "cat.png");
        let s = short_name("a-very-long-screenshot-name-2026.png", 16);
        assert_eq!(s.chars().count(), 16);
        assert!(s.ends_with(".png"), "{s}");
        assert!(s.contains('…'));
    }

    #[test]
    fn the_frame_has_a_tab_with_the_name() {
        let st = ratatui::style::Style::new();
        let lines = frame_lines("mockup.png", "1280×720 · 37 KB", 40, 3, 80, st, st, st);
        let text: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert_eq!(text.len(), 3 + 4);
        assert_eq!(text[0], format!("┌{}┐", "─".repeat(40)));
        assert!(text[4].starts_with("├────────────┬"));
        assert!(text[4].ends_with('┘'));
        assert!(text[5].starts_with("│ mockup.png │"));
        assert!(text[5].ends_with("1280×720 · 37 KB"));
        assert_eq!(text[6], "└────────────┘");
        // every frame line is as wide as the frame
        for t in &text[..5] {
            assert_eq!(t.chars().count(), 42, "{t}");
        }
        assert!(text[5].chars().count() <= 42);

        // too narrow for the size: it goes after the tab if there's room
        let narrow = frame_lines("mockup.png", "1280×720 · 37 KB", 14, 3, 40, st, st, st);
        let row: String = narrow[5].spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(row, "│ mockup.png │  1280×720 · 37 KB");
        let none = frame_lines("mockup.png", "1280×720 · 37 KB", 14, 3, 20, st, st, st);
        let row: String = none[5].spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(row, "│ mockup.png │");
    }
}
