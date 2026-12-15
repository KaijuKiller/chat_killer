//! Small helpers: time formatting, text wrapping, and drag-and-drop path parsing.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// The program's name: the agent build is a separate program.
pub const APP_NAME: &str = if cfg!(feature = "agent") {
    "chat_killer-agent"
} else {
    "chat_killer"
};

pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
pub struct LocalTime {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

#[cfg(unix)]
pub fn local_time(ts: u64) -> LocalTime {
    // SAFETY: localtime_r is thread-safe and writes only into the provided struct.
    unsafe {
        let t = ts as libc::time_t;
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return utc_time(ts);
        }
        LocalTime {
            year: tm.tm_year as i64 + 1900,
            month: tm.tm_mon as u32 + 1,
            day: tm.tm_mday as u32,
            hour: tm.tm_hour as u32,
            minute: tm.tm_min as u32,
            second: tm.tm_sec as u32,
        }
    }
}

#[cfg(not(unix))]
pub fn local_time(ts: u64) -> LocalTime {
    utc_time(ts)
}

/// Civil-from-days conversion (Howard Hinnant's algorithm).
pub fn utc_time(ts: u64) -> LocalTime {
    let days = (ts / 86_400) as i64;
    let rem = ts % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    LocalTime {
        year,
        month,
        day,
        hour: (rem / 3600) as u32,
        minute: ((rem % 3600) / 60) as u32,
        second: (rem % 60) as u32,
    }
}

const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

pub fn fmt_hm(ts: u64) -> String {
    let t = local_time(ts);
    format!("{:02}:{:02}", t.hour, t.minute)
}

pub fn fmt_datetime(ts: u64) -> String {
    let t = local_time(ts);
    format!(
        "{} {:02} {} {:02}:{:02}:{:02}",
        MONTHS[(t.month.clamp(1, 12) - 1) as usize],
        t.day,
        t.year,
        t.hour,
        t.minute,
        t.second
    )
}

pub fn str_width(s: &str) -> usize {
    UnicodeWidthStr::width(s)
}

pub fn char_width(c: char) -> usize {
    UnicodeWidthChar::width(c).unwrap_or(0)
}

/// Truncate to a display width, appending an ellipsis if shortened.
/// A line like "/load /models/x.gguf" or "/help": a slash command, not a
/// path. Its first word is "/name" with no other slash, is not a .gguf
/// file name, and is not an existing file.
pub fn is_command_line(text: &str) -> bool {
    let first = text.split_whitespace().next().unwrap_or("");
    let Some(name) = first.strip_prefix('/') else {
        return false;
    };
    !name.is_empty()
        && !name.contains('/')
        && !name.to_ascii_lowercase().ends_with(".gguf")
        && !std::path::Path::new(first).exists()
}

/// The first `max` characters of `s`, with " …" when something was cut.
pub fn truncate_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{} …", &s[..i]),
        None => s.to_string(),
    }
}

pub fn truncate(s: &str, max: usize) -> String {
    if str_width(s) <= max {
        return s.to_string();
    }
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut w = 0;
    for c in s.chars() {
        let cw = char_width(c);
        if w + cw + 1 > max {
            break;
        }
        out.push(c);
        w += cw;
    }
    out.push('…');
    out
}

/// How a wrapped line attaches to the line before it (used when copying text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    /// Start of a paragraph or message.
    NewLine,
    /// Soft wrap at a space (the space was dropped by wrapping).
    Space,
    /// A long word was broken mid-word.
    Direct,
}

/// Word-wrap a single paragraph (no newlines) to `width` display columns.
/// Words longer than the width are hard-broken.
#[cfg(test)]
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    wrap_joined(text, width)
        .into_iter()
        .map(|(l, _)| l)
        .collect()
}

/// Like [`wrap`], but also reports how each line joins the previous one.
pub fn wrap_joined(text: &str, width: usize) -> Vec<(String, Join)> {
    let width = width.max(1);
    let mut lines = Vec::new();
    // Leading spaces (code indentation) are kept on the first line.
    let rest = text.trim_start_matches(' ');
    let indent = text.len() - rest.len();
    let (mut cur, text, mut base) = if indent > 0 && indent < width && !rest.is_empty() {
        (" ".repeat(indent), rest, indent)
    } else {
        (String::new(), text, 0)
    };
    let mut cur_w = cur.len();
    let mut cur_join = Join::NewLine;
    for (i, word) in text.split(' ').enumerate() {
        let sep = usize::from(i > 0 && cur.len() > base);
        let ww = str_width(word);
        if cur_w + sep + ww <= width {
            if sep == 1 {
                cur.push(' ');
            }
            cur.push_str(word);
            cur_w += sep + ww;
            continue;
        }
        if cur.len() > base {
            lines.push((std::mem::take(&mut cur), cur_join));
            cur_w = 0;
            base = 0;
            cur_join = Join::Space;
        }
        if ww <= width {
            cur.push_str(word);
            cur_w = ww;
        } else {
            for ch in word.chars() {
                let cw = char_width(ch);
                if cur_w + cw > width && cur_w > 0 {
                    lines.push((std::mem::take(&mut cur), cur_join));
                    cur_w = 0;
                    cur_join = Join::Direct;
                }
                cur.push(ch);
                cur_w += cw;
            }
        }
    }
    lines.push((cur, cur_join));
    lines
}

/// The characters of `s` whose starting display column is in `from..to`.
pub fn slice_cols(s: &str, from: usize, to: usize) -> String {
    let mut out = String::new();
    let mut col = 0;
    for c in s.chars() {
        if col >= to {
            break;
        }
        if col >= from {
            out.push(c);
        }
        col += char_width(c);
    }
    out
}

/// Standard base64 encoding (used for OSC 52 clipboard escapes).
pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(T[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Replace characters that would corrupt terminal rendering.
pub fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\t' => out.push_str("    "),
            '\r' => {}
            '\n' => out.push('\n'),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Split a string like a (simplified) POSIX shell: whitespace separated,
/// honouring single quotes, double quotes and (on Unix) backslash escapes.
/// Returns None on unbalanced quotes.
pub fn shell_split(input: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                in_token = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(ch) => cur.push(ch),
                        None => return None,
                    }
                }
            }
            '"' => {
                in_token = true;
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') if cfg!(unix) => match chars.next() {
                            Some(ch @ ('"' | '\\' | '$' | '`')) => cur.push(ch),
                            Some(ch) => {
                                cur.push('\\');
                                cur.push(ch);
                            }
                            None => return None,
                        },
                        Some(ch) => cur.push(ch),
                        None => return None,
                    }
                }
            }
            '\\' if cfg!(unix) => {
                in_token = true;
                if let Some(ch) = chars.next() {
                    cur.push(ch);
                }
            }
            c if c.is_whitespace() => {
                if in_token {
                    out.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            c => {
                in_token = true;
                cur.push(c);
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    Some(out)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(b) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Turn a dropped/pasted token into a filesystem path (handles file:// URIs and ~).
pub fn normalize_path_token(token: &str) -> PathBuf {
    let t = token.trim();
    if let Some(rest) = t.strip_prefix("file://") {
        // file://host/path or file:///path
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        let mut decoded = percent_decode(rest);
        // file:///C:/x -> C:/x on Windows
        if cfg!(windows)
            && decoded.len() > 2
            && decoded.starts_with('/')
            && decoded.as_bytes()[2] == b':'
        {
            decoded.remove(0);
        }
        return PathBuf::from(decoded);
    }
    if let Some(rest) = t.strip_prefix("~/")
        && let Some(home) = home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(t)
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// A path typed by the user, with a leading `~` meaning the home folder.
pub fn expand_tilde(s: &str) -> PathBuf {
    match (
        s.strip_prefix("~/")
            .or(if s == "~" { Some("") } else { None }),
        home_dir(),
    ) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(s),
    }
}

/// A 128-bit hash of some bytes, as 32 hex digits, the same in every build
/// (to tell files apart; not for security).
pub fn content_hash(data: &[u8]) -> String {
    // Two FNV-1a hashes with different starting points.
    let fnv = |mut h: u64| {
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^ data.len() as u64
    };
    format!(
        "{:016x}{:016x}",
        fnv(0xcbf2_9ce4_8422_2325),
        fnv(0x6c62_272e_07bb_0142)
    )
}

/// The kind of image file these bytes are, by their signature: the image
/// formats chat_killer passes to vision models (its file extension).
pub fn image_kind(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("gif")
    } else if data.len() > 26 && data.starts_with(b"BM") {
        Some("bmp")
    } else {
        None
    }
}

/// Why an image file can't be used, if it can't.
pub fn image_problem(data: &[u8]) -> Option<&'static str> {
    if image_kind(data).is_some() {
        None
    } else if data.len() > 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("WebP images aren't supported — convert it to PNG or JPEG")
    } else {
        Some("it isn't a PNG, JPEG, GIF or BMP image")
    }
}

pub fn is_gguf(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// If the pasted/dropped text consists only of paths to existing .gguf files,
/// return them. Otherwise return None (the text is treated as a normal message).
pub fn parse_dropped_gguf(input: &str) -> Option<Vec<PathBuf>> {
    parse_dropped(input, |p| p.is_file() && is_gguf(p))
}

/// If the pasted/dropped text consists only of paths to existing files or
/// folders, return them.
#[cfg_attr(not(feature = "agent"), allow(dead_code))]
/// Dropped or pasted image files (by their extension).
pub fn parse_dropped_images(input: &str) -> Option<Vec<PathBuf>> {
    parse_dropped(input, |p| p.is_file() && is_image_name(p))
}

pub fn is_image_name(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        ["png", "jpg", "jpeg", "gif", "bmp", "webp"]
            .iter()
            .any(|x| e.eq_ignore_ascii_case(x))
    })
}

pub fn parse_dropped_paths(input: &str) -> Option<Vec<PathBuf>> {
    parse_dropped(input, |p| p.exists())
}

fn parse_dropped(input: &str, ok: impl Fn(&Path) -> bool) -> Option<Vec<PathBuf>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(tokens) = shell_split(trimmed)
        && !tokens.is_empty()
    {
        let paths: Vec<PathBuf> = tokens.iter().map(|t| normalize_path_token(t)).collect();
        if paths.iter().all(|p| ok(p)) {
            return Some(paths);
        }
    }
    // Some terminals drop paths containing spaces without quoting/escaping.
    let p = normalize_path_token(trimmed.trim_matches(|c| c == '"' || c == '\''));
    ok(&p).then(|| vec![p])
}

/// True if the input *looks* like a single .gguf path (used for error hints).
pub fn looks_like_gguf_path(input: &str) -> bool {
    let t = input.trim().trim_matches(|c| c == '"' || c == '\'');
    !t.contains('\n')
        && t.to_ascii_lowercase().ends_with(".gguf")
        && (t.contains('/') || t.contains('\\'))
}

/// Memory available for new allocations (Linux MemAvailable), in bytes.
pub fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slash_commands_are_not_paths() {
        assert!(is_command_line("/load /models/Qwen4-35B.gguf"));
        assert!(is_command_line("  /help"));
        assert!(is_command_line("/go 3"));
        assert!(!is_command_line("/models/Qwen4-35B.gguf"));
        assert!(!is_command_line("/model.gguf"));
        assert!(!is_command_line("/tmp"), "an existing file or folder");
        assert!(!is_command_line("hello /load"));
        assert!(!is_command_line("/"));
    }

    #[test]
    fn wrap_basic() {
        assert_eq!(wrap("hello world foo", 11), vec!["hello world", "foo"]);
        assert_eq!(wrap("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
        assert_eq!(wrap("", 10), vec![""]);
    }

    #[test]
    fn wrap_keeps_indentation() {
        assert_eq!(wrap("    let x = 1;", 40), vec!["    let x = 1;"]);
        assert_eq!(wrap("        if a {", 40), vec!["        if a {"]);
        // the indent stays on the first line only; inner spacing is kept
        assert_eq!(wrap("  aa bb cc", 7), vec!["  aa bb", "cc"]);
        assert_eq!(wrap("a  b", 10), vec!["a  b"]);
        // a long first word after the indent is split, not left alone
        assert_eq!(wrap("  abcdefgh", 6), vec!["  abcd", "efgh"]);
        // indentation wider than the line, and blank indented lines
        assert_eq!(wrap("        x", 4), vec!["x"]);
        assert_eq!(wrap("    ", 10), vec![""]);
    }

    #[test]
    fn wrap_joins() {
        let j: Vec<Join> = wrap_joined("aa bb abcdefgh", 4)
            .into_iter()
            .map(|(_, j)| j)
            .collect();
        assert_eq!(
            j,
            vec![Join::NewLine, Join::Space, Join::Space, Join::Direct]
        );
        assert_eq!(slice_cols("hello world", 2, 7), "llo w");
    }

    #[test]
    fn base64_rfc4648() {
        for (i, o) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(i.as_bytes()), o);
        }
    }

    #[test]
    fn split_quotes() {
        assert_eq!(shell_split("'/a b/c.gguf'").unwrap(), vec!["/a b/c.gguf"]);
        assert_eq!(shell_split("\"x y\" z").unwrap(), vec!["x y", "z"]);
        #[cfg(unix)]
        assert_eq!(shell_split("/a\\ b/c.gguf").unwrap(), vec!["/a b/c.gguf"]);
        assert!(shell_split("'unterminated").is_none());
    }

    #[test]
    fn file_uri() {
        assert_eq!(
            normalize_path_token("file:///tmp/my%20model.gguf"),
            PathBuf::from("/tmp/my model.gguf")
        );
    }

    #[test]
    fn civil() {
        let t = utc_time(1_700_000_000);
        assert_eq!(
            (t.year, t.month, t.day, t.hour, t.minute),
            (2023, 11, 14, 22, 13)
        );
    }
}
