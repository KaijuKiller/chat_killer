//! Mouse text selection in the chat view.

use crate::util::{Join, slice_cols, str_width};

/// Plain-text description of one rendered chat line.
#[derive(Clone, Debug)]
pub struct LineMeta {
    /// The full line as shown (prefix or indent + text).
    pub text: String,
    /// Display column where the message text starts on this line.
    pub content_col: usize,
    /// How this line attaches to the previous one.
    pub join: Join,
    /// Index of the message this line belongs to.
    pub msg: usize,
    /// True for the line that carries the "HH:MM <nick>" prefix.
    pub first: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pos {
    pub line: usize,
    pub col: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Selection {
    pub anchor: Pos,
    pub head: Pos,
    pub dragging: bool,
}

impl Selection {
    pub fn at(p: Pos) -> Self {
        Self {
            anchor: p,
            head: p,
            dragging: true,
        }
    }

    /// (start, end), both inclusive.
    pub fn range(&self) -> (Pos, Pos) {
        if self.anchor <= self.head {
            (self.anchor, self.head)
        } else {
            (self.head, self.anchor)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.anchor == self.head
    }

    /// Selected display columns `from..to` on `line`, if any.
    pub fn cols_on(&self, line: usize, meta: &LineMeta) -> Option<(usize, usize)> {
        let (s, e) = self.range();
        if line < s.line || line > e.line {
            return None;
        }
        let mut from = if line == s.line { s.col } else { 0 };
        if !meta.first {
            from = from.max(meta.content_col);
        }
        let width = str_width(&meta.text);
        let to = if line == e.line {
            (e.col + 1).min(width)
        } else {
            width
        };
        (from < to).then_some((from, to))
    }
}

/// The selected text, with soft-wrapped lines joined back together and
/// hanging indents removed, so copied paragraphs read naturally.
pub fn extract(meta: &[LineMeta], sel: &Selection) -> String {
    let (s, e) = sel.range();
    let mut out = String::new();
    let take = (e.line + 1).saturating_sub(s.line);
    for (line, m) in meta.iter().enumerate().skip(s.line).take(take) {
        if line != s.line {
            match m.join {
                Join::NewLine => out.push('\n'),
                Join::Space => out.push(' '),
                Join::Direct => {}
            }
        }
        if let Some((from, to)) = sel.cols_on(line, m) {
            out.push_str(slice_cols(&m.text, from, to).trim_end());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(text: &str, content_col: usize, join: Join, msg: usize, first: bool) -> LineMeta {
        LineMeta {
            text: text.into(),
            content_col,
            join,
            msg,
            first,
        }
    }

    #[test]
    fn joins_wrapped_lines() {
        let m = vec![
            meta("08:00 <bot> hello there", 12, Join::NewLine, 0, true),
            meta("            general kenobi", 12, Join::Space, 0, false),
            meta("            supercalifrag", 12, Join::NewLine, 0, false),
            meta("            ilistic", 12, Join::Direct, 0, false),
        ];
        let sel = Selection {
            anchor: Pos { line: 0, col: 12 },
            head: Pos { line: 3, col: 99 },
            dragging: false,
        };
        assert_eq!(
            extract(&m, &sel),
            "hello there general kenobi\nsupercalifragilistic"
        );
        // reversed drag gives the same result; partial columns work
        let sel = Selection {
            anchor: Pos { line: 1, col: 19 },
            head: Pos { line: 0, col: 18 },
            dragging: false,
        };
        assert_eq!(extract(&m, &sel), "there general");
    }
}
