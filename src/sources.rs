//! Sources: what the user hands an agent when it asks for information it
//! can't find in the workspace (the `ask_user` tool), or adds with /source.
//!
//! chat_killer never fetches anything itself. The user looks things up
//! (`/search` only opens their own browser) and pastes text or drops saved
//! pages, files or folders. Each becomes a text file in the chat's sources
//! folder: web pages are reduced to readable text, other text files are kept
//! as they are. The model reads and searches them with its normal tools under
//! `@sources/`, read-only.

use std::fs;
use std::path::{Path, PathBuf};

/// How the model names the sources folder in tool paths.
pub const PREFIX: &str = "@sources";
/// Largest file imported as a source.
pub const MAX_FILE: u64 = 8 * 1024 * 1024;
/// Most files imported from one drop.
const MAX_FILES: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// File name inside the sources folder, e.g. `ratatui-table.md`.
    pub name: String,
    pub lines: usize,
    pub bytes: u64,
}

impl Source {
    /// The path the model uses, e.g. `@sources/ratatui-table.md`.
    pub fn path(&self) -> String {
        format!("{PREFIX}/{}", self.name)
    }
}

/// `@sources` or `@sources/x`: the part inside the folder ("" for the folder).
pub fn strip_prefix(path: &str) -> Option<&str> {
    let p = path.trim();
    let rest = p.strip_prefix(PREFIX)?;
    if rest.is_empty() {
        Some("")
    } else {
        rest.strip_prefix('/').map(|r| r.trim_start_matches('/'))
    }
}

/// The sources in a folder, oldest first.
pub fn list(dir: &Path) -> Vec<Source> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut v: Vec<(std::time::SystemTime, Source)> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let md = e.metadata().ok()?;
            let name = e.file_name().to_string_lossy().into_owned();
            Some((
                md.modified().unwrap_or(std::time::UNIX_EPOCH),
                info(&e.path(), name, md.len()),
            ))
        })
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.name.cmp(&b.1.name)));
    v.into_iter().map(|(_, s)| s).collect()
}

fn info(path: &Path, name: String, bytes: u64) -> Source {
    let lines = fs::read(path)
        .map(|b| String::from_utf8_lossy(&b).lines().count())
        .unwrap_or(0);
    Source { name, lines, bytes }
}

/// A file name made from free text: lowercase words joined by dashes.
pub fn slug(text: &str) -> String {
    let mut s = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() {
            s.extend(c.to_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
        if s.chars().count() >= 48 {
            break;
        }
    }
    let s = s.trim_matches('-').to_string();
    if s.is_empty() { "source".into() } else { s }
}

/// `stem.ext`, or `stem-2.ext`, … if that is taken.
fn unique(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let mut p = dir.join(format!("{stem}.{ext}"));
    let mut n = 2;
    while p.exists() {
        p = dir.join(format!("{stem}-{n}.{ext}"));
        n += 1;
    }
    p
}

fn write(path: &Path, text: &str) -> Result<Source, String> {
    if let Some(d) = path.parent() {
        fs::create_dir_all(d).map_err(|e| format!("cannot create {}: {e}", d.display()))?;
    }
    fs::write(path, text).map_err(|e| format!("cannot save {}: {e}", path.display()))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(Source {
        name,
        lines: text.lines().count(),
        bytes: text.len() as u64,
    })
}

/// Save pasted text as a source named after `title`. HTML is reduced to text.
pub fn save_text(dir: &Path, title: &str, text: &str) -> Result<Source, String> {
    let text = if looks_like_html(text) {
        html_to_text(text)
    } else {
        text.trim().to_string() + "\n"
    };
    write(&unique(dir, &slug(title), "md"), &text)
}

/// Import dropped files and folders (with their subfolders, up to MAX_FILES
/// files; hidden files are left out). Web pages become text, other text
/// files are copied, binary files are skipped. Returns what was added and
/// what was skipped (with the reason).
pub fn import(dir: &Path, paths: &[PathBuf]) -> Result<(Vec<Source>, Vec<String>), String> {
    let mut files = Vec::new();
    for p in paths {
        if p.is_dir() {
            collect(p, &mut files, 0);
        } else {
            files.push(p.clone());
        }
    }
    let mut added = Vec::new();
    let mut skipped = Vec::new();
    for f in files.iter().take(MAX_FILES) {
        let shown = f.display().to_string();
        let md = match fs::metadata(f) {
            Ok(m) => m,
            Err(e) => {
                skipped.push(format!("{shown}: {e}"));
                continue;
            }
        };
        if md.len() > MAX_FILE {
            skipped.push(format!("{shown}: too big"));
            continue;
        }
        let bytes = match fs::read(f) {
            Ok(b) => b,
            Err(e) => {
                skipped.push(format!("{shown}: {e}"));
                continue;
            }
        };
        if bytes.iter().take(8192).any(|b| *b == 0) {
            skipped.push(format!("{shown}: not a text file"));
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let stem = slug(
            &f.file_stem()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default(),
        );
        let ext = f
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let (text, ext) =
            if matches!(ext.as_str(), "html" | "htm" | "xhtml") || looks_like_html(&text) {
                (html_to_text(&text), "md".to_string())
            } else {
                let ext = if ext.is_empty()
                    || ext.len() > 8
                    || !ext.chars().all(|c| c.is_ascii_alphanumeric())
                {
                    "txt".to_string()
                } else {
                    ext
                };
                (text.into_owned(), ext)
            };
        added.push(write(&unique(dir, &stem, &ext), &text)?);
    }
    if files.len() > MAX_FILES {
        skipped.push(format!(
            "{} more files (at most {MAX_FILES} at once)",
            files.len() - MAX_FILES
        ));
    }
    Ok((added, skipped))
}

fn collect(dir: &Path, files: &mut Vec<PathBuf>, depth: usize) {
    if depth > 8 || files.len() > MAX_FILES {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        match e.file_type() {
            Ok(t) if t.is_dir() => collect(&e.path(), files, depth + 1),
            Ok(t) if t.is_file() => files.push(e.path()),
            _ => {}
        }
    }
}

/// Remove a source; `name` may include the `@sources/` prefix.
pub fn remove(dir: &Path, name: &str) -> Result<String, String> {
    let name = strip_prefix(name).unwrap_or(name.trim());
    if name.is_empty() || name.contains('/') || name.contains("..") {
        return Err(format!("no source called {name}"));
    }
    let p = dir.join(name);
    fs::remove_file(&p).map_err(|_| format!("no source called {name}"))?;
    Ok(name.to_string())
}

fn looks_like_html(text: &str) -> bool {
    let head: String = text
        .trim_start()
        .chars()
        .take(400)
        .collect::<String>()
        .to_lowercase();
    head.starts_with("<!doctype html") || head.starts_with("<html") || head.contains("<body")
}

// ---------------------------------------------------------------- HTML

/// Readable text from a web page: headings as `#`, list items as `-`, code
/// blocks fenced, scripts, styles and markup removed, entities decoded.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::new();
    let mut pre = 0usize;
    let mut skip: Option<String> = None;
    let mut title = None;
    let mut rest = html;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            if skip.is_none() {
                text(&mut out, rest, pre > 0);
            }
            break;
        };
        if skip.is_none() {
            text(&mut out, &rest[..lt], pre > 0);
        }
        rest = &rest[lt..];
        if rest.starts_with("<!--") {
            rest = rest.find("-->").map_or("", |i| &rest[i + 3..]);
            continue;
        }
        let Some(gt) = rest.find('>') else { break };
        let tag = &rest[1..gt];
        rest = &rest[gt + 1..];
        let closing = tag.starts_with('/');
        let name: String = tag
            .trim_start_matches('/')
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_lowercase();
        if let Some(s) = &skip {
            if closing && *s == name {
                skip = None;
            }
            continue;
        }
        match name.as_str() {
            "script" | "style" | "noscript" | "svg" | "template" | "iframe" | "canvas" | "head" => {
                if !closing && !tag.ends_with('/') {
                    if name == "head" {
                        // Keep the page title from the head.
                        if let Some(t) = rest.find("</head>").map(|i| &rest[..i]) {
                            title = extract_title(t);
                        }
                    }
                    skip = Some(name);
                }
            }
            "title" if !closing => {
                if let Some(i) = rest.to_lowercase().find("</title>") {
                    title.get_or_insert_with(|| decode(rest[..i].trim()));
                    rest = &rest[i + 8..];
                }
            }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                block(&mut out);
                if !closing {
                    let n = name[1..].parse::<usize>().unwrap_or(1);
                    out.push_str(&"#".repeat(n));
                    out.push(' ');
                }
            }
            "li" if !closing => {
                line(&mut out);
                out.push_str("- ");
            }
            "pre" => {
                if closing {
                    line(&mut out);
                } else {
                    block(&mut out);
                }
                if closing {
                    pre = pre.saturating_sub(1);
                    if pre == 0 {
                        out.push_str("```");
                        block(&mut out);
                    }
                } else {
                    if pre == 0 {
                        out.push_str("```\n");
                    }
                    pre += 1;
                }
            }
            "code" if pre == 0 => out.push('`'),
            "br" => out.push('\n'),
            "td" | "th" if !closing => out.push_str(" | "),
            "p" | "div" | "section" | "article" | "header" | "footer" | "main" | "nav" | "ul"
            | "ol" | "table" | "blockquote" | "dl" | "figure" | "hr" => block(&mut out),
            "tr" | "dt" | "dd" | "figcaption" | "summary" | "details" => line(&mut out),
            _ => {}
        }
    }
    let mut text = tidy(&out);
    if let Some(t) = title.filter(|t| !t.is_empty())
        && !text.starts_with(&format!("# {t}"))
    {
        text = format!("# {t}\n\n{text}");
    }
    text
}

fn extract_title(head: &str) -> Option<String> {
    let lower = head.to_lowercase();
    let a = lower.find("<title")?;
    let start = a + head[a..].find('>')? + 1;
    let end = start + lower[start..].find("</title>")?;
    Some(decode(head[start..end].trim()))
}

/// Append text: whitespace collapsed, except inside <pre>.
fn text(out: &mut String, raw: &str, pre: bool) {
    let t = decode(raw);
    if pre {
        out.push_str(&t);
        return;
    }
    for (i, word) in t.split_whitespace().enumerate() {
        let starts_with_space = i > 0 || t.starts_with(char::is_whitespace);
        let after_word = starts_with_space && !out.ends_with(['\n', ' ', '`']) && !out.is_empty();
        let after_code = i == 0 && out.ends_with('`') && t.starts_with(char::is_whitespace);
        if after_word || after_code {
            out.push(' ');
        }
        out.push_str(word);
    }
    if t.ends_with(char::is_whitespace) && !t.trim().is_empty() {
        out.push(' ');
    }
}

fn line(out: &mut String) {
    let trimmed = out.trim_end_matches(' ').len();
    out.truncate(trimmed);
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn block(out: &mut String) {
    line(out);
    if !out.is_empty() && !out.ends_with("\n\n") {
        out.push('\n');
    }
}

/// Trim line ends and collapse runs of blank lines.
fn tidy(s: &str) -> String {
    let mut out = String::new();
    let mut blank = 0;
    for l in s.lines() {
        let l = l.trim_end();
        if l.trim().is_empty() {
            blank += 1;
            continue;
        }
        if !out.is_empty() {
            out.push_str(if blank > 0 { "\n\n" } else { "\n" });
        }
        blank = 0;
        out.push_str(l);
    }
    out.push('\n');
    out
}

/// Decode HTML entities (the common named ones and numeric ones).
pub fn decode(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest[..rest.len().min(12)].find(';');
        let ent = end.map(|e| &rest[1..e]);
        let ch = ent.and_then(|e| match e {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            "mdash" => Some('—'),
            "ndash" => Some('–'),
            "hellip" => Some('…'),
            "copy" => Some('©'),
            "rarr" => Some('→'),
            "larr" => Some('←'),
            "laquo" => Some('«'),
            "raquo" => Some('»'),
            "lsquo" => Some('‘'),
            "rsquo" => Some('’'),
            "ldquo" => Some('“'),
            "rdquo" => Some('”'),
            _ => {
                let n = e.strip_prefix('#')?;
                let v = match n.strip_prefix(['x', 'X']) {
                    Some(h) => u32::from_str_radix(h, 16).ok(),
                    None => n.parse().ok(),
                }?;
                char::from_u32(v)
            }
        });
        match (ch, end) {
            (Some(c), Some(e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_become_readable_text() {
        let html = r#"<!DOCTYPE html><html><head><title>Table &amp; Rows</title>
            <style>body { color: red }</style><script>alert("x")</script></head>
            <body><nav><a href="/">Home</a></nav>
            <h1>Table</h1><p>A <b>table</b>   shows
            rows &lt;and&gt; columns.</p>
            <ul><li>one</li><li>two &#8212; more</li></ul>
            <pre><code>let t = Table::new(rows);
    t.render();</code></pre>
            <p>Use <code>Row</code> for a row.</p><!-- hidden --></body></html>"#;
        let t = html_to_text(html);
        assert!(t.starts_with("# Table & Rows\n"), "{t}");
        assert!(
            t.contains("# Table\n\nA table shows rows <and> columns."),
            "{t}"
        );
        assert!(t.contains("- one\n- two — more"), "{t}");
        assert!(
            t.contains("```\nlet t = Table::new(rows);\n    t.render();\n```"),
            "{t}"
        );
        assert!(t.contains("Use `Row` for a row."), "{t}");
        assert!(
            !t.contains("alert") && !t.contains("color") && !t.contains("hidden"),
            "{t}"
        );
    }

    #[test]
    fn entities() {
        assert_eq!(
            decode("a &amp; b &#x41;&#66; &unknown; &"),
            "a & b AB &unknown; &"
        );
    }

    #[test]
    fn saving_and_importing() {
        let root = std::env::temp_dir().join(format!("ck-sources-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("chat");
        let s = save_text(
            &dir,
            "ratatui 0.30 Table widget docs!",
            "line one\nline two\n",
        )
        .unwrap();
        assert_eq!(s.name, "ratatui-0-30-table-widget-docs.md");
        assert_eq!(s.lines, 2);
        let s2 = save_text(&dir, "ratatui 0.30 Table widget docs!", "again").unwrap();
        assert_eq!(s2.name, "ratatui-0-30-table-widget-docs-2.md");
        // A dropped folder: a page, a text file, a binary file, a hidden file.
        let drop = root.join("drop");
        fs::create_dir_all(drop.join("sub")).unwrap();
        fs::write(
            drop.join("Page.html"),
            "<html><body><p>Hi &amp; bye</p></body></html>",
        )
        .unwrap();
        fs::write(drop.join("sub/notes.txt"), "plain notes").unwrap();
        fs::write(drop.join("blob.bin"), [0u8, 1, 2]).unwrap();
        fs::write(drop.join(".hidden"), "x").unwrap();
        let (added, skipped) = import(&dir, std::slice::from_ref(&drop)).unwrap();
        let names: Vec<&str> = added.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["page.md", "notes.txt"]);
        assert_eq!(
            fs::read_to_string(dir.join("page.md")).unwrap(),
            "Hi & bye\n"
        );
        assert_eq!(skipped.len(), 1, "{skipped:?}");
        assert_eq!(list(&dir).len(), 4);
        assert_eq!(remove(&dir, "@sources/notes.txt").unwrap(), "notes.txt");
        assert!(remove(&dir, "../chat/page.md").is_err());
        assert_eq!(list(&dir).len(), 3);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn prefix() {
        assert_eq!(strip_prefix("@sources"), Some(""));
        assert_eq!(strip_prefix("@sources/a.md"), Some("a.md"));
        assert_eq!(strip_prefix(" @sources//a.md"), Some("a.md"));
        assert_eq!(strip_prefix("@sourcesx"), None);
        assert_eq!(strip_prefix("src/a.md"), None);
        assert_eq!(slug("  ---  "), "source");
    }
}
