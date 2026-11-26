//! A single-line text editor with cursor, used by the input bar and dialogs.

use crate::util::char_width;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

#[derive(Clone, Debug, Default)]
pub struct LineEditor {
    buf: Vec<char>,
    cursor: usize,
}

impl LineEditor {
    pub fn with_text(s: &str) -> Self {
        let mut e = Self::default();
        e.set(s);
        e
    }

    pub fn text(&self) -> String {
        self.buf.iter().collect()
    }

    pub fn set(&mut self, s: &str) {
        self.buf = s.chars().filter(|c| *c != '\r').collect();
        self.cursor = self.buf.len();
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.cursor = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn insert_char(&mut self, c: char) {
        self.buf.insert(self.cursor, c);
        self.cursor += 1;
    }

    /// Insert pasted text. `multiline` keeps newlines; otherwise they become spaces.
    pub fn insert_str(&mut self, s: &str, multiline: bool) {
        for c in s.chars() {
            match c {
                '\r' => {}
                '\n' if !multiline => self.insert_char(' '),
                '\t' => self.insert_char(' '),
                c if c.is_control() && c != '\n' => {}
                c => self.insert_char(c),
            }
        }
    }

    fn word_left_pos(&self) -> usize {
        let mut i = self.cursor;
        while i > 0 && self.buf[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !self.buf[i - 1].is_whitespace() {
            i -= 1;
        }
        i
    }

    fn word_right_pos(&self) -> usize {
        let mut i = self.cursor;
        let n = self.buf.len();
        while i < n && self.buf[i].is_whitespace() {
            i += 1;
        }
        while i < n && !self.buf[i].is_whitespace() {
            i += 1;
        }
        i
    }

    /// Handle an editing key. Returns true if the key was consumed.
    pub fn handle_key(&mut self, key: &KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Char(c) if ctrl => match c {
                'a' => self.cursor = 0,
                'e' => self.cursor = self.buf.len(),
                'u' => {
                    self.buf.drain(..self.cursor);
                    self.cursor = 0;
                }
                'k' => {
                    self.buf.truncate(self.cursor);
                }
                'w' | 'h' => {
                    let p = if c == 'w' {
                        self.word_left_pos()
                    } else {
                        self.cursor.saturating_sub(1)
                    };
                    self.buf.drain(p..self.cursor);
                    self.cursor = p;
                }
                'd' => {
                    if self.cursor < self.buf.len() {
                        self.buf.remove(self.cursor);
                    }
                }
                _ => return false,
            },
            KeyCode::Char(c) if alt => match c {
                'b' => self.cursor = self.word_left_pos(),
                'f' => self.cursor = self.word_right_pos(),
                _ => return false,
            },
            KeyCode::Char(c) => self.insert_char(c),
            KeyCode::Backspace if alt || ctrl => {
                let p = self.word_left_pos();
                self.buf.drain(p..self.cursor);
                self.cursor = p;
            }
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.buf.remove(self.cursor);
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.buf.len() {
                    self.buf.remove(self.cursor);
                }
            }
            KeyCode::Left if ctrl || alt => self.cursor = self.word_left_pos(),
            KeyCode::Right if ctrl || alt => self.cursor = self.word_right_pos(),
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.buf.len()),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.buf.len(),
            _ => return false,
        }
        true
    }

    /// Visible slice of the buffer for a field `width` columns wide, plus the
    /// cursor column within it. Newlines are shown as '⏎'.
    pub fn view(&self, width: usize) -> (String, u16) {
        let width = width.max(1);
        let disp: Vec<char> = self
            .buf
            .iter()
            .map(|&c| if c == '\n' { '⏎' } else { c })
            .collect();
        let widths: Vec<usize> = disp.iter().map(|&c| char_width(c)).collect();
        let mut start = 0;
        let mut before: usize = widths[..self.cursor].iter().sum();
        while before >= width && start < self.cursor {
            before -= widths[start];
            start += 1;
        }
        let mut out = String::new();
        let mut w = 0;
        for i in start..disp.len() {
            if w + widths[i] > width {
                break;
            }
            out.push(disp[i]);
            w += widths[i];
        }
        (out, before as u16)
    }
}
