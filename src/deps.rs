//! /deps: an offline check of a project's dependencies against security
//! advisories the user imported (OSV format, e.g. the OSV or RustSec
//! databases downloaded in their own browser). Nothing here goes online.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

/// The ecosystems understood, with OSV's names for them.
pub const ECOSYSTEMS: [&str; 6] = ["crates.io", "npm", "PyPI", "Go", "RubyGems", "Packagist"];

/// Where each ecosystem's database can be downloaded (by the user, in their
/// browser).
pub fn download_url(eco: &str) -> String {
    format!("https://osv-vulnerabilities.storage.googleapis.com/{eco}/all.zip")
}

/// Folders never searched for lockfiles.
const SKIP_DIRS: [&str; 12] = [
    ".git",
    "target",
    "node_modules",
    "vendor",
    ".venv",
    "venv",
    "__pycache__",
    ".tox",
    "dist",
    "build",
    ".cache",
    ".cargo",
];
/// How deep lockfiles are looked for below the project folder.
const MAX_DEPTH: usize = 6;
/// Files bigger than this aren't read as lockfiles.
const MAX_LOCKFILE: u64 = 64 << 20;

/// One package version a project uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub eco: &'static str,
    pub name: String,
    pub version: String,
}

// ------------------------------------------------------------- lockfiles

/// The lockfiles under `root` (relative paths), in a stable order.
pub fn find_lockfiles(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(root, root, 0, &mut out);
    out.sort();
    out
}

fn walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name().to_string_lossy().to_string();
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            if depth < MAX_DEPTH && !SKIP_DIRS.contains(&name.as_str()) && !name.starts_with('.') {
                walk(root, &e.path(), depth + 1, out);
            }
        } else if ft.is_file() && lockfile_kind(&name).is_some() {
            out.push(
                e.path()
                    .strip_prefix(root)
                    .unwrap_or(&e.path())
                    .to_path_buf(),
            );
        }
    }
}

/// The ecosystem of a lockfile, by its name.
pub fn lockfile_kind(name: &str) -> Option<&'static str> {
    Some(match name {
        "Cargo.lock" => "crates.io",
        "package-lock.json" | "npm-shrinkwrap.json" | "yarn.lock" | "pnpm-lock.yaml" => "npm",
        "poetry.lock" | "uv.lock" | "Pipfile.lock" | "pdm.lock" => "PyPI",
        "go.mod" => "Go",
        "Gemfile.lock" => "RubyGems",
        "composer.lock" => "Packagist",
        n if n.starts_with("requirements") && n.ends_with(".txt") => "PyPI",
        _ => return None,
    })
}

/// The packages a lockfile lists.
pub fn parse_lockfile(path: &Path) -> Result<Vec<Package>, String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let eco = lockfile_kind(&name).ok_or("not a lockfile chat_killer knows")?;
    let len = fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > MAX_LOCKFILE {
        return Err(format!("too big ({} MB)", len >> 20));
    }
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let found = match name.as_str() {
        "Cargo.lock" | "poetry.lock" | "uv.lock" | "pdm.lock" => toml_packages(&text),
        "package-lock.json" | "npm-shrinkwrap.json" => npm_lock(&text)?,
        "yarn.lock" => yarn_lock(&text),
        "pnpm-lock.yaml" => pnpm_lock(&text),
        "Pipfile.lock" => pipfile_lock(&text)?,
        "go.mod" => go_mod(&text),
        "Gemfile.lock" => gemfile_lock(&text),
        "composer.lock" => composer_lock(&text)?,
        _ => requirements(&text),
    };
    let mut out: Vec<Package> = found
        .into_iter()
        .filter(|(n, v)| !n.is_empty() && looks_like_version(v))
        .map(|(n, v)| Package {
            eco,
            name: n,
            version: v,
        })
        .collect();
    out.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
    out.dedup();
    Ok(out)
}

fn looks_like_version(v: &str) -> bool {
    v.trim_start_matches('v')
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit())
}

/// `[[package]]` tables with `name` and `version` (Cargo.lock, poetry.lock,
/// uv.lock, pdm.lock). Local packages (no registry source) are left out.
fn toml_packages(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur: Option<(String, String, bool)> = None;
    let mut flush = |cur: &mut Option<(String, String, bool)>| {
        if let Some((n, v, local)) = cur.take()
            && !local
        {
            out.push((n, v));
        }
    };
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            if l == "[[package]]" {
                flush(&mut cur);
                cur = Some((String::new(), String::new(), false));
            } else if !l.starts_with("[package.") {
                flush(&mut cur);
            }
            continue;
        }
        let Some(c) = cur.as_mut() else { continue };
        if let Some(v) = toml_str(l, "name") {
            c.0 = v;
        } else if let Some(v) = toml_str(l, "version") {
            c.1 = v;
        } else if let Some(rest) = l.strip_prefix("source") {
            let rest = rest.trim_start();
            if let Some(src) = rest.strip_prefix('=') {
                let src = src.trim();
                // Cargo: registry+... or git+...; uv: { registry = ... } or
                // { virtual / editable / path / directory / git = ... }.
                c.2 = src.starts_with("\"git+")
                    || ["virtual", "editable", "path", "directory", "git"]
                        .iter()
                        .any(|k| src.starts_with(&format!("{{ {k} =")));
            }
        }
    }
    flush(&mut cur);
    // Cargo.lock: the project's own crates have no source line at all.
    if text.contains("# This file is automatically @generated by Cargo.") {
        return cargo_registry_only(text);
    }
    out
}

/// Cargo.lock packages that come from a registry.
fn cargo_registry_only(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for block in text.split("[[package]]").skip(1) {
        let mut name = None;
        let mut version = None;
        let mut registry = false;
        for l in block.lines().map(str::trim) {
            if l.starts_with('[') {
                break;
            }
            if let Some(v) = toml_str(l, "name") {
                name = Some(v);
            } else if let Some(v) = toml_str(l, "version") {
                version = Some(v);
            } else if let Some(v) = toml_str(l, "source") {
                registry = v.starts_with("registry+") || v.starts_with("sparse+");
            }
        }
        if let (Some(n), Some(v), true) = (name, version, registry) {
            out.push((n, v));
        }
    }
    out
}

/// `key = "value"` on one line.
fn toml_str(line: &str, key: &str) -> Option<String> {
    let rest = line
        .strip_prefix(key)?
        .trim_start()
        .strip_prefix('=')?
        .trim();
    let rest = rest.strip_prefix('"')?;
    Some(rest[..rest.find('"')?].to_string())
}

fn npm_lock(text: &str) -> Result<Vec<(String, String)>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
    let mut out = Vec::new();
    if let Some(pkgs) = v["packages"].as_object() {
        for (path, p) in pkgs {
            let Some(i) = path.rfind("node_modules/") else {
                continue;
            };
            if p["link"].as_bool() == Some(true) {
                continue;
            }
            let name = p["name"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| path[i + "node_modules/".len()..].to_string());
            if let Some(ver) = p["version"].as_str() {
                out.push((name, ver.to_string()));
            }
        }
    } else if let Some(deps) = v["dependencies"].as_object() {
        fn walk(deps: &serde_json::Map<String, Value>, out: &mut Vec<(String, String)>) {
            for (name, d) in deps {
                if let Some(ver) = d["version"].as_str() {
                    out.push((name.clone(), ver.to_string()));
                }
                if let Some(sub) = d["dependencies"].as_object() {
                    walk(sub, out);
                }
            }
        }
        walk(deps, &mut out);
    }
    Ok(out)
}

/// `name@range` (or `name@npm:range`) without the range.
fn npm_spec_name(spec: &str) -> &str {
    let spec = spec.trim().trim_matches('"');
    let at = spec[1..].find('@').map(|i| i + 1);
    match at {
        Some(i) => &spec[..i],
        None => spec,
    }
}

fn yarn_lock(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut name: Option<String> = None;
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if !line.starts_with(' ') {
            name = line
                .strip_suffix(':')
                .and_then(|h| h.split(',').next())
                .map(|spec| npm_spec_name(spec).to_string())
                .filter(|n| n != "__metadata");
            continue;
        }
        let l = line.trim();
        let ver = l
            .strip_prefix("version ")
            .or_else(|| l.strip_prefix("version: "))
            .map(|v| v.trim().trim_matches('"'));
        if let (Some(n), Some(v)) = (&name, ver)
            && line.starts_with("  ")
            && !line.starts_with("    ")
        {
            out.push((n.clone(), v.to_string()));
        }
    }
    out
}

fn pnpm_lock(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut in_packages = false;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if !line.starts_with(' ') {
            in_packages = line.trim_end() == "packages:" || line.trim_end() == "snapshots:";
            continue;
        }
        if !in_packages || line.starts_with("    ") || !line.trim_end().ends_with(':') {
            continue;
        }
        let key = line.trim().trim_end_matches(':').trim_matches(['\'', '"']);
        let key = key.trim_start_matches('/');
        // Peer-dependency suffixes: "react-dom@18.2.0(react@18.2.0)".
        let key = key.split('(').next().unwrap_or(key);
        let split = key[1.min(key.len())..].rfind('@').map(|i| i + 1);
        if let Some(i) = split {
            out.push((key[..i].to_string(), key[i + 1..].to_string()));
        } else if let Some(i) = key.rfind('/') {
            // pnpm 5: "/@babel/core/7.0.0"
            out.push((key[..i].to_string(), key[i + 1..].to_string()));
        }
    }
    out
}

fn pipfile_lock(text: &str) -> Result<Vec<(String, String)>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
    let mut out = Vec::new();
    for section in ["default", "develop"] {
        if let Some(pkgs) = v[section].as_object() {
            for (name, p) in pkgs {
                if let Some(ver) = p["version"].as_str().and_then(|s| s.strip_prefix("==")) {
                    out.push((name.clone(), ver.to_string()));
                }
            }
        }
    }
    Ok(out)
}

/// Pinned lines of a requirements file: `name==1.2.3`.
fn requirements(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let l = line.split('#').next().unwrap_or("");
        let l = l.split(';').next().unwrap_or("").trim();
        if l.starts_with('-') {
            continue;
        }
        let Some((name, ver)) = l.split_once("==") else {
            continue;
        };
        let name = name.split('[').next().unwrap_or(name).trim();
        let ver = ver.split([' ', ',', '\\']).next().unwrap_or("").trim();
        out.push((name.to_string(), ver.to_string()));
    }
    out
}

fn go_mod(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut block = false;
    for line in text.lines() {
        let l = line.split("//").next().unwrap_or("").trim();
        let entry = if block {
            if l == ")" {
                block = false;
                continue;
            }
            l
        } else if let Some(rest) = l.strip_prefix("require") {
            let rest = rest.trim();
            if rest == "(" {
                block = true;
                continue;
            }
            rest
        } else {
            continue;
        };
        let mut parts = entry.split_whitespace();
        if let (Some(m), Some(v)) = (parts.next(), parts.next()) {
            out.push((m.to_string(), v.to_string()));
        }
    }
    out
}

fn gemfile_lock(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut in_specs = false;
    for line in text.lines() {
        if !line.starts_with(' ') {
            in_specs = false;
            continue;
        }
        if line.trim() == "specs:" {
            in_specs = true;
            continue;
        }
        // Gems are indented 4 spaces; their own dependencies 6.
        if !in_specs || !line.starts_with("    ") || line.starts_with("     ") {
            continue;
        }
        let l = line.trim();
        if let Some((name, rest)) = l.split_once(" (") {
            let ver = rest.trim_end_matches(')');
            // "1.15.4-x86_64-linux": the platform isn't part of the version.
            let ver = match ver.find('-') {
                Some(i) if ver[i + 1..].starts_with(|c: char| c.is_ascii_alphabetic()) => &ver[..i],
                _ => ver,
            };
            out.push((name.to_string(), ver.to_string()));
        }
    }
    out
}

fn composer_lock(text: &str) -> Result<Vec<(String, String)>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
    let mut out = Vec::new();
    for section in ["packages", "packages-dev"] {
        for p in v[section].as_array().into_iter().flatten() {
            if let (Some(n), Some(ver)) = (p["name"].as_str(), p["version"].as_str()) {
                out.push((n.to_string(), ver.trim_start_matches('v').to_string()));
            }
        }
    }
    Ok(out)
}

/// Package names as each ecosystem compares them.
pub fn normalize_name(eco: &str, name: &str) -> String {
    match eco {
        "PyPI" => {
            let mut out = String::new();
            let mut sep = false;
            for c in name.trim().chars() {
                if matches!(c, '-' | '_' | '.') {
                    sep = true;
                } else {
                    if sep && !out.is_empty() {
                        out.push('-');
                    }
                    sep = false;
                    out.extend(c.to_lowercase());
                }
            }
            out
        }
        "Packagist" => name.trim().to_lowercase(),
        _ => name.trim().to_string(),
    }
}

// --------------------------------------------------------------- versions

/// Compare two versions of an ecosystem. Semantic versions (crates.io,
/// npm, Go) by the semver rules; others by their numeric and pre/post
/// release parts (close to PEP 440 and RubyGems).
pub fn cmp_versions(eco: &str, a: &str, b: &str) -> Ordering {
    let clean = |v: &str| {
        v.trim()
            .trim_start_matches('v')
            .trim_end_matches("+incompatible")
            .to_string()
    };
    let (a, b) = (clean(a), clean(b));
    if matches!(eco, "crates.io" | "npm" | "Go")
        && let (Ok(x), Ok(y)) = (semver::Version::parse(&a), semver::Version::parse(&b))
    {
        return x.cmp_precedence(&y);
    }
    generic_cmp(&a, &b)
}

#[derive(Debug)]
enum Part {
    Num(u64),
    /// A word, ranked: dev < alpha < beta < rc < (release) < post.
    Word(i8),
}

fn word_rank(w: &str) -> i8 {
    match w.to_ascii_lowercase().as_str() {
        "dev" | "snapshot" => -4,
        "a" | "alpha" => -3,
        "b" | "beta" => -2,
        "c" | "rc" | "pre" | "preview" | "cr" => -1,
        "post" | "p" | "r" | "rev" | "patch" | "pl" => 1,
        _ => -1,
    }
}

fn parts(v: &str) -> Vec<Part> {
    let mut out = Vec::new();
    let mut chars = v.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            let mut n = String::new();
            while let Some(&d) = chars.peek().filter(|d| d.is_ascii_digit()) {
                n.push(d);
                chars.next();
            }
            out.push(Part::Num(n.parse().unwrap_or(u64::MAX)));
        } else if c.is_ascii_alphabetic() {
            let mut w = String::new();
            while let Some(&d) = chars.peek().filter(|d| d.is_ascii_alphabetic()) {
                w.push(d);
                chars.next();
            }
            out.push(Part::Word(word_rank(&w)));
        } else {
            chars.next();
        }
    }
    out
}

fn generic_cmp(a: &str, b: &str) -> Ordering {
    let (pa, pb) = (parts(a), parts(b));
    let n = pa.len().max(pb.len());
    for i in 0..n {
        let ord = match (pa.get(i), pb.get(i)) {
            (Some(Part::Num(x)), Some(Part::Num(y))) => x.cmp(y),
            (Some(Part::Word(x)), Some(Part::Word(y))) => x.cmp(y),
            // A number continues the release; a word is a pre/post tag.
            (Some(Part::Num(_)), Some(Part::Word(r))) => 0.cmp(r).then(Ordering::Greater),
            (Some(Part::Word(r)), Some(Part::Num(_))) => r.cmp(&0).then(Ordering::Less),
            (Some(Part::Num(x)), None) => x.cmp(&0),
            (None, Some(Part::Num(y))) => 0.cmp(y),
            (Some(Part::Word(r)), None) => r.cmp(&0),
            (None, Some(Part::Word(r))) => 0.cmp(r),
            (None, None) => Ordering::Equal,
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

// ------------------------------------------------------------ advisories

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Advisory {
    pub id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub summary: String,
    /// e.g. "HIGH", "unmaintained" (RustSec), or empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub severity: String,
    pub affected: Vec<Affected>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Affected {
    pub eco: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ranges: Vec<Range>,
    /// Versions listed one by one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub versions: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Range {
    /// (kind, version): kind is "introduced", "fixed" or "last_affected".
    pub events: Vec<(String, String)>,
}

impl Affected {
    /// Whether `version` is affected.
    pub fn covers(&self, version: &str) -> bool {
        let eco = self.eco.as_str();
        let v = version.trim_start_matches('v');
        if self
            .versions
            .iter()
            .any(|x| cmp_versions(eco, x, v) == Ordering::Equal)
        {
            return true;
        }
        self.ranges.iter().any(|r| range_covers(eco, r, v))
    }

    /// The versions that fix it, for showing.
    pub fn fixed(&self) -> Vec<String> {
        self.ranges
            .iter()
            .flat_map(|r| r.events.iter())
            .filter(|(k, _)| k == "fixed")
            .map(|(_, v)| v.clone())
            .collect()
    }
}

/// OSV's rule: affected from an "introduced" version up to (not including)
/// the next "fixed", or up to and including a "last_affected".
fn range_covers(eco: &str, r: &Range, v: &str) -> bool {
    let mut events: Vec<&(String, String)> = r.events.iter().collect();
    let key = |x: &str| if x == "0" { None } else { Some(x.to_string()) };
    events.sort_by(|a, b| match (key(&a.1), key(&b.1)) {
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Less,
        (_, None) => Ordering::Greater,
        (Some(x), Some(y)) => cmp_versions(eco, &x, &y),
    });
    let mut affected = false;
    for (kind, at) in events {
        let at_or_below = at == "0" || cmp_versions(eco, at, v) != Ordering::Greater;
        match kind.as_str() {
            "introduced" if at_or_below => affected = true,
            "fixed" if at_or_below => affected = false,
            "last_affected" if at != "0" && cmp_versions(eco, at, v) == Ordering::Less => {
                affected = false
            }
            _ => {}
        }
    }
    affected
}

/// The advisories of an OSV record that concern known ecosystems. None
/// for records that aren't advisories, or were withdrawn.
pub fn from_osv(v: &Value) -> Option<Advisory> {
    let id = v["id"].as_str()?.to_string();
    if v.get("withdrawn").is_some_and(|w| !w.is_null()) {
        return None;
    }
    let mut affected = Vec::new();
    for a in v["affected"].as_array()? {
        let Some(eco) = a["package"]["ecosystem"].as_str() else {
            continue;
        };
        // "Go", "PyPI", ...; ignore suffixes such as "Debian:12".
        let Some(&eco) = ECOSYSTEMS.iter().find(|e| **e == eco) else {
            continue;
        };
        let Some(name) = a["package"]["name"].as_str() else {
            continue;
        };
        let ranges = a["ranges"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|r| matches!(r["type"].as_str(), Some("SEMVER" | "ECOSYSTEM")))
            .map(|r| Range {
                events: r["events"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|e| {
                        let o = e.as_object()?;
                        let (k, val) = o.iter().next()?;
                        let val = val.as_str()?;
                        matches!(k.as_str(), "introduced" | "fixed" | "last_affected")
                            .then(|| (k.clone(), val.to_string()))
                    })
                    .collect(),
            })
            .filter(|r: &Range| !r.events.is_empty())
            .collect::<Vec<_>>();
        let versions: Vec<String> = a["versions"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        if ranges.is_empty() && versions.is_empty() {
            continue;
        }
        affected.push(Affected {
            eco: eco.to_string(),
            name: normalize_name(eco, name),
            ranges,
            versions,
        });
    }
    if affected.is_empty() {
        return None;
    }
    let ds = &v["database_specific"];
    let severity = ds["severity"]
        .as_str()
        .map(str::to_string)
        .or_else(|| {
            // RustSec: "informational": "unmaintained" / "unsound".
            v["affected"][0]["database_specific"]["informational"]
                .as_str()
                .or_else(|| ds["informational"].as_str())
                .map(str::to_string)
        })
        .unwrap_or_default();
    let mut summary = v["summary"]
        .as_str()
        .or_else(|| v["details"].as_str())
        .unwrap_or("")
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if summary.chars().count() > 200 {
        summary = summary.chars().take(200).collect::<String>() + " …";
    }
    let aliases = v["aliases"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| x.as_str().map(str::to_string))
        .collect();
    Some(Advisory {
        id,
        aliases,
        summary,
        severity,
        affected,
    })
}

/// One ecosystem's imported advisories, as saved.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct EcoDb {
    /// When it was last imported (Unix time).
    pub imported: u64,
    /// Where it was imported from.
    #[serde(default)]
    pub source: String,
    pub advisories: Vec<Advisory>,
    /// Whether it holds the ecosystem's whole database, rather than a few
    /// advisories added by hand or that came along with another
    /// ecosystem's file.
    #[serde(default)]
    pub complete: bool,
}

/// An import with at least this many advisories for an ecosystem is taken
/// as its whole database.
const COMPLETE_AT: usize = 200;

fn db_path(dir: &Path, eco: &str) -> PathBuf {
    let slug: String = eco
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    dir.join(format!("{slug}.json"))
}

pub fn load_db(dir: &Path, eco: &str) -> Option<EcoDb> {
    let text = fs::read_to_string(db_path(dir, eco)).ok()?;
    serde_json::from_str(&text).ok()
}

/// What an import added.
#[derive(Debug, Default)]
pub struct ImportReport {
    /// Advisories per ecosystem (new or updated).
    pub added: BTreeMap<String, usize>,
    /// Records that weren't usable advisories.
    pub skipped: usize,
}

/// Advisories gathered during an import, one record at a time (an
/// ecosystem's database can unpack to hundreds of megabytes).
#[derive(Default)]
struct Collector {
    by_eco: HashMap<String, Vec<Advisory>>,
    records: usize,
    skipped: usize,
}

impl Collector {
    fn take(&mut self, bytes: &[u8]) {
        match serde_json::from_slice::<Value>(bytes) {
            Ok(Value::Array(a)) => a.iter().for_each(|r| self.record(r)),
            Ok(v) => self.record(&v),
            Err(_) => self.skipped += 1,
        }
    }

    fn record(&mut self, r: &Value) {
        self.records += 1;
        let Some(a) = from_osv(r) else {
            self.skipped += 1;
            return;
        };
        let mut ecos: Vec<&str> = a.affected.iter().map(|x| x.eco.as_str()).collect();
        ecos.sort();
        ecos.dedup();
        for eco in ecos {
            let mut only = a.clone();
            only.affected.retain(|x| x.eco == eco);
            self.by_eco.entry(eco.to_string()).or_default().push(only);
        }
    }
}

/// Import OSV advisories from a .zip, a folder of .json files, a .json file,
/// or JSON text, into the database folder `dir`.
pub fn import(dir: &Path, arg: &str, now: u64) -> Result<ImportReport, String> {
    let mut c = Collector::default();
    let trimmed = arg.trim();
    let source = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        c.take(trimmed.as_bytes());
        "pasted JSON".to_string()
    } else {
        let path = crate::util::normalize_path_token(trimmed);
        if path.is_dir() {
            let mut files = Vec::new();
            json_files(&path, &mut files);
            if files.is_empty() {
                return Err(format!("{}: no .json files in it", path.display()));
            }
            for f in files {
                if let Ok(bytes) = fs::read(&f) {
                    c.take(&bytes);
                }
            }
        } else if path.is_file() {
            let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if bytes.starts_with(b"PK") {
                zip_entries(&bytes, |name, data| {
                    if name.ends_with(".json") {
                        c.take(data);
                    }
                })?;
            } else {
                c.take(&bytes);
            }
        } else {
            return Err(format!("{}: no such file or folder", path.display()));
        }
        path.display().to_string()
    };
    if c.by_eco.is_empty() {
        return Err(format!(
            "no advisories found in that (OSV format is needed: the all.zip of an ecosystem, its .json files, or one advisory as JSON){}",
            if c.records == 0 {
                ""
            } else {
                " — none for crates.io, npm, PyPI, Go, RubyGems or Packagist"
            }
        ));
    }
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut report = ImportReport {
        skipped: c.skipped,
        ..Default::default()
    };
    for (eco, new) in c.by_eco {
        let mut db = load_db(dir, &eco).unwrap_or_default();
        let mut index: HashMap<String, usize> = db
            .advisories
            .iter()
            .enumerate()
            .map(|(i, a)| (a.id.clone(), i))
            .collect();
        report.added.insert(eco.clone(), new.len());
        db.complete |= new.len() >= COMPLETE_AT;
        for a in new {
            match index.get(&a.id) {
                Some(&i) => db.advisories[i] = a,
                None => {
                    index.insert(a.id.clone(), db.advisories.len());
                    db.advisories.push(a);
                }
            }
        }
        db.imported = now;
        db.source.clone_from(&source);
        let json = serde_json::to_vec(&db).map_err(|e| e.to_string())?;
        crate::config::write_atomic(&db_path(dir, &eco), &json)
            .map_err(|e| format!("saving the {eco} advisories: {e}"))?;
    }
    Ok(report)
}

fn json_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            json_files(&p, out);
        } else if name.ends_with(".json") {
            out.push(p);
        }
    }
}

/// Remove one ecosystem's advisories, or all.
pub fn clear(dir: &Path, eco: Option<&str>) -> usize {
    ECOSYSTEMS
        .iter()
        .filter(|e| eco.is_none_or(|x| x.eq_ignore_ascii_case(e)))
        .filter(|e| fs::remove_file(db_path(dir, e)).is_ok())
        .count()
}

// -------------------------------------------------------------------- zip

/// Each file of a zip archive (stored or deflated; zip64 included), unpacked
/// one at a time.
pub fn zip_entries(data: &[u8], mut each: impl FnMut(&str, &[u8])) -> Result<(), String> {
    let bad = || "not a readable zip file".to_string();
    let u16_at = |o: usize| -> Option<u64> {
        data.get(o..o + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as u64)
    };
    let u32_at = |o: usize| -> Option<u64> {
        data.get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64)
    };
    let u64_at = |o: usize| -> Option<u64> {
        data.get(o..o + 8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
    };
    // End of central directory: within the last 64 KiB + 22 bytes.
    let start = data.len().saturating_sub(65_557);
    let eocd = (start..data.len().saturating_sub(21))
        .rev()
        .find(|&i| data[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(bad)?;
    let mut count = u16_at(eocd + 10).ok_or_else(bad)?;
    let mut cd = u32_at(eocd + 16).ok_or_else(bad)?;
    if (count == 0xFFFF || cd == 0xFFFF_FFFF) && eocd >= 20 {
        let loc = eocd - 20;
        if data[loc..loc + 4] == [0x50, 0x4b, 0x06, 0x07] {
            let rec = u64_at(loc + 8).ok_or_else(bad)? as usize;
            if data.get(rec..rec + 4) == Some(&[0x50, 0x4b, 0x06, 0x06]) {
                count = u64_at(rec + 32).ok_or_else(bad)?;
                cd = u64_at(rec + 48).ok_or_else(bad)?;
            }
        }
    }
    let mut p = cd as usize;
    for _ in 0..count {
        if data.get(p..p + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(bad());
        }
        let method = u16_at(p + 10).ok_or_else(bad)?;
        let mut csize = u32_at(p + 20).ok_or_else(bad)?;
        let mut usize_ = u32_at(p + 24).ok_or_else(bad)?;
        let nlen = u16_at(p + 28).ok_or_else(bad)? as usize;
        let xlen = u16_at(p + 30).ok_or_else(bad)? as usize;
        let clen = u16_at(p + 32).ok_or_else(bad)? as usize;
        let mut local = u32_at(p + 42).ok_or_else(bad)?;
        let name =
            String::from_utf8_lossy(data.get(p + 46..p + 46 + nlen).ok_or_else(bad)?).to_string();
        // Zip64 sizes and offset live in an extra field.
        let mut x = p + 46 + nlen;
        let xend = x + xlen;
        while x + 4 <= xend {
            let id = u16_at(x).ok_or_else(bad)?;
            let len = u16_at(x + 2).ok_or_else(bad)? as usize;
            if id == 1 {
                let mut q = x + 4;
                for field in [&mut usize_, &mut csize, &mut local] {
                    if *field == 0xFFFF_FFFF {
                        *field = u64_at(q).ok_or_else(bad)?;
                        q += 8;
                    }
                }
            }
            x += 4 + len;
        }
        p = xend + clen;
        if name.ends_with('/') {
            continue;
        }
        let l = local as usize;
        if data.get(l..l + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
            return Err(bad());
        }
        let off = l
            + 30
            + u16_at(l + 26).ok_or_else(bad)? as usize
            + u16_at(l + 28).ok_or_else(bad)? as usize;
        let raw = data.get(off..off + csize as usize).ok_or_else(bad)?;
        let bytes = match method {
            0 => std::borrow::Cow::Borrowed(raw),
            8 => std::borrow::Cow::Owned(
                miniz_oxide::inflate::decompress_to_vec_with_limit(
                    raw,
                    (usize_ as usize).max(1) * 2 + 1024,
                )
                .map_err(|_| format!("{name}: damaged in the zip file"))?,
            ),
            m => {
                return Err(format!(
                    "{name}: compressed in a way chat_killer can't read ({m})"
                ));
            }
        };
        each(&name, &bytes);
    }
    Ok(())
}

// ------------------------------------------------------------------ check

/// A dependency an advisory concerns.
#[derive(Debug, Clone)]
pub struct Finding {
    pub advisory: Advisory,
    pub package: Package,
    pub file: PathBuf,
    pub fixed: Vec<String>,
}

/// The result of checking a project.
#[derive(Debug, Default)]
pub struct Report {
    /// Lockfile, its ecosystem, and its package count (or why it couldn't
    /// be read).
    pub lockfiles: Vec<(PathBuf, &'static str, Result<usize, String>)>,
    pub findings: Vec<Finding>,
    /// Ecosystems used, with when their advisories were imported (None =
    /// never) and how many there are.
    pub dbs: BTreeMap<&'static str, Option<(u64, usize, bool)>>,
}

/// Check the lockfiles under `root` against the advisories in `db_dir`.
pub fn check(root: &Path, db_dir: &Path) -> Report {
    let mut report = Report::default();
    let mut packages: Vec<(PathBuf, Package)> = Vec::new();
    for rel in find_lockfiles(root) {
        let eco =
            lockfile_kind(&rel.file_name().unwrap_or_default().to_string_lossy()).unwrap_or("");
        match parse_lockfile(&root.join(&rel)) {
            Ok(pkgs) => {
                report.lockfiles.push((rel.clone(), eco, Ok(pkgs.len())));
                packages.extend(pkgs.into_iter().map(|p| (rel.clone(), p)));
            }
            Err(e) => report.lockfiles.push((rel, eco, Err(e))),
        }
    }
    let mut ecos: Vec<&'static str> = packages.iter().map(|(_, p)| p.eco).collect();
    ecos.extend(report.lockfiles.iter().map(|l| l.1));
    ecos.sort();
    ecos.dedup();
    for eco in ecos {
        let Some(db) = load_db(db_dir, eco) else {
            report.dbs.insert(eco, None);
            continue;
        };
        report
            .dbs
            .insert(eco, Some((db.imported, db.advisories.len(), db.complete)));
        let mut index: HashMap<&str, Vec<(&Advisory, &Affected)>> = HashMap::new();
        for a in &db.advisories {
            for af in &a.affected {
                index.entry(af.name.as_str()).or_default().push((a, af));
            }
        }
        for (file, p) in packages.iter().filter(|(_, p)| p.eco == eco) {
            let name = normalize_name(eco, &p.name);
            for (a, af) in index.get(name.as_str()).into_iter().flatten() {
                if af.covers(&p.version)
                    && !report
                        .findings
                        .iter()
                        .any(|f| f.advisory.id == a.id && f.package == *p)
                {
                    report.findings.push(Finding {
                        advisory: (*a).clone(),
                        package: p.clone(),
                        file: file.clone(),
                        fixed: af.fixed(),
                    });
                }
            }
        }
    }
    report.findings.sort_by(|a, b| {
        (&a.package.name, &a.package.version, &a.advisory.id).cmp(&(
            &b.package.name,
            &b.package.version,
            &b.advisory.id,
        ))
    });
    report
}

/// The report as text for the chat.
pub fn format_report(root_shown: &str, r: &Report) -> String {
    let mut out = format!(
        "dependency check of {root_shown} (offline, against the advisories you imported):\n"
    );
    if r.lockfiles.is_empty() {
        out.push_str("  no lockfiles found (Cargo.lock, package-lock.json, yarn.lock, pnpm-lock.yaml, poetry.lock, uv.lock, Pipfile.lock, requirements*.txt, go.mod, Gemfile.lock, composer.lock)");
        return out;
    }
    for (file, eco, n) in &r.lockfiles {
        match n {
            Ok(n) => out.push_str(&format!("  {}: {n} {eco} packages\n", file.display())),
            Err(e) => out.push_str(&format!("  {}: couldn't read it ({e})\n", file.display())),
        }
    }
    let checked: Vec<&str> = r
        .dbs
        .iter()
        .filter(|(_, d)| d.is_some())
        .map(|(e, _)| *e)
        .collect();
    if !checked.is_empty() {
        if r.findings.is_empty() {
            out.push_str(&format!(
                "no known advisories match ({} checked)\n",
                checked.join(", ")
            ));
        } else {
            out.push_str(&format!(
                "{} advisor{} match:\n",
                r.findings.len(),
                if r.findings.len() == 1 { "y" } else { "ies" }
            ));
            for f in &r.findings {
                let a = &f.advisory;
                let aliases = if a.aliases.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", a.aliases.join(", "))
                };
                let sev = if a.severity.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", a.severity)
                };
                out.push_str(&format!(
                    "  ✗ {}{aliases}: {} {}{sev}\n",
                    a.id, f.package.name, f.package.version
                ));
                if !a.summary.is_empty() {
                    out.push_str(&format!("      {}\n", a.summary));
                }
                let fix = if f.fixed.is_empty() {
                    "no fixed version listed".to_string()
                } else {
                    format!("fixed in {}", f.fixed.join(", "))
                };
                out.push_str(&format!("      {fix} · {}\n", f.file.display()));
            }
        }
    }
    for (eco, d) in &r.dbs {
        match d {
            None => out.push_str(&format!(
                "not checked: no {eco} advisories imported — download {} in your browser, then /deps import <that file>\n",
                download_url(eco)
            )),
            Some((ts, n, true)) => out.push_str(&format!(
                "{eco}: {n} advisories, imported {}\n",
                crate::util::fmt_datetime(*ts)
            )),
            Some((_, n, false)) => out.push_str(&format!(
                "only partly checked: just {n} {eco} advisories (added by hand, or that came with another ecosystem's file) — for all of them, download {} in your browser, then /deps import <that file>\n",
                download_url(eco)
            )),
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ck-deps-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn pkgs(file: &str, text: &str) -> Vec<(String, String)> {
        let d = tmp(&file.replace('.', "_"));
        let p = d.join(file);
        fs::write(&p, text).unwrap();
        let out = parse_lockfile(&p)
            .unwrap()
            .into_iter()
            .map(|p| (p.name, p.version))
            .collect();
        let _ = fs::remove_dir_all(&d);
        out
    }

    fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    #[test]
    fn lockfiles() {
        let cargo = r#"# This file is automatically @generated by Cargo.
# It is not intended for manual editing.
version = 4

[[package]]
name = "myapp"
version = "0.1.0"
dependencies = [
 "tokio",
]

[[package]]
name = "tokio"
version = "1.20.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "abc"

[[package]]
name = "local-git"
version = "0.3.0"
source = "git+https://example.com/x#123"
"#;
        assert_eq!(pkgs("Cargo.lock", cargo), pairs(&[("tokio", "1.20.0")]));

        let npm = r#"{"lockfileVersion": 3, "packages": {
            "": {"name": "app", "version": "1.0.0"},
            "node_modules/lodash": {"version": "4.17.20"},
            "node_modules/a/node_modules/@scope/b": {"version": "2.0.0"},
            "node_modules/linked": {"link": true, "resolved": "../x"},
            "node_modules/gitdep": {"version": "git+https://x/y.git"}
        }}"#;
        assert_eq!(
            pkgs("package-lock.json", npm),
            pairs(&[("@scope/b", "2.0.0"), ("lodash", "4.17.20")])
        );
        let npm1 = r#"{"lockfileVersion": 1, "dependencies": {
            "a": {"version": "1.0.0", "dependencies": {"b": {"version": "2.1.0"}}}}}"#;
        assert_eq!(
            pkgs("package-lock.json", npm1),
            pairs(&[("a", "1.0.0"), ("b", "2.1.0")])
        );

        let yarn1 = "# yarn lockfile v1\n\n\"@babel/core@^7.0.0\", \"@babel/core@^7.1.0\":\n  version \"7.1.2\"\n  dependencies:\n    debug \"^4\"\n\nlodash@^4.17.0:\n  version \"4.17.21\"\n";
        assert_eq!(
            pkgs("yarn.lock", yarn1),
            pairs(&[("@babel/core", "7.1.2"), ("lodash", "4.17.21")])
        );
        let berry = "__metadata:\n  version: 6\n\n\"lodash@npm:^4.17.21\":\n  version: 4.17.21\n  resolution: \"lodash@npm:4.17.21\"\n";
        assert_eq!(pkgs("yarn.lock", berry), pairs(&[("lodash", "4.17.21")]));

        let pnpm = "lockfileVersion: '9.0'\n\nimporters:\n  .:\n    dependencies:\n      lodash:\n        specifier: ^4\n\npackages:\n\n  lodash@4.17.21:\n    resolution: {integrity: x}\n\n  '@types/node@20.1.0':\n    resolution: {integrity: y}\n\nsnapshots:\n\n  react-dom@18.2.0(react@18.2.0):\n    dependencies:\n      react: 18.2.0\n";
        assert_eq!(
            pkgs("pnpm-lock.yaml", pnpm),
            pairs(&[
                ("@types/node", "20.1.0"),
                ("lodash", "4.17.21"),
                ("react-dom", "18.2.0")
            ])
        );
        let pnpm5 = "lockfileVersion: 5.4\npackages:\n  /@babel/core/7.0.0:\n    dev: false\n  /lodash/4.17.21:\n    dev: false\n";
        assert_eq!(
            pkgs("pnpm-lock.yaml", pnpm5),
            pairs(&[("@babel/core", "7.0.0"), ("lodash", "4.17.21")])
        );

        let poetry = "[[package]]\nname = \"Django\"\nversion = \"3.2.0\"\ndescription = \"x\"\n\n[package.dependencies]\nasgiref = \">=3\"\n\n[[package]]\nname = \"requests\"\nversion = \"2.25.0\"\n";
        assert_eq!(
            pkgs("poetry.lock", poetry),
            pairs(&[("Django", "3.2.0"), ("requests", "2.25.0")])
        );
        let uv = "version = 1\n\n[[package]]\nname = \"myproj\"\nversion = \"0.1.0\"\nsource = { virtual = \".\" }\n\n[[package]]\nname = \"jinja2\"\nversion = \"3.1.2\"\nsource = { registry = \"https://pypi.org/simple\" }\n";
        assert_eq!(pkgs("uv.lock", uv), pairs(&[("jinja2", "3.1.2")]));
        let pipfile = r#"{"default": {"flask": {"version": "==2.0.1"}}, "develop": {"pytest": {"version": "==7.0.0"}, "x": {"git": "y"}}}"#;
        assert_eq!(
            pkgs("Pipfile.lock", pipfile),
            pairs(&[("flask", "2.0.1"), ("pytest", "7.0.0")])
        );
        let req = "# deps\nrequests==2.25.0  # pinned\nflask>=2\nuvicorn[standard]==0.20.0 ; python_version > '3.8'\n-r other.txt\n";
        assert_eq!(
            pkgs("requirements.txt", req),
            pairs(&[("requests", "2.25.0"), ("uvicorn", "0.20.0")])
        );

        let gomod = "module example.com/app\n\ngo 1.21\n\nrequire (\n\tgolang.org/x/net v0.10.0\n\tgithub.com/pkg/errors v0.9.1 // indirect\n)\n\nrequire github.com/x/y v1.2.3\n";
        assert_eq!(
            pkgs("go.mod", gomod),
            pairs(&[
                ("github.com/pkg/errors", "v0.9.1"),
                ("github.com/x/y", "v1.2.3"),
                ("golang.org/x/net", "v0.10.0")
            ])
        );
        let gem = "GEM\n  remote: https://rubygems.org/\n  specs:\n    nokogiri (1.15.4-x86_64-linux)\n      racc (~> 1.4)\n    rack (2.2.3)\n\nPLATFORMS\n  x86_64-linux\n";
        assert_eq!(
            pkgs("Gemfile.lock", gem),
            pairs(&[("nokogiri", "1.15.4"), ("rack", "2.2.3")])
        );
        let composer = r#"{"packages": [{"name": "symfony/http-kernel", "version": "v5.4.0"}], "packages-dev": [{"name": "phpunit/phpunit", "version": "9.5.0"}]}"#;
        assert_eq!(
            pkgs("composer.lock", composer),
            pairs(&[
                ("phpunit/phpunit", "9.5.0"),
                ("symfony/http-kernel", "5.4.0")
            ])
        );
    }

    #[test]
    fn finds_lockfiles_but_not_in_dependency_folders() {
        let d = tmp("find");
        for f in [
            "Cargo.lock",
            "web/package-lock.json",
            "web/node_modules/x/package-lock.json",
            "target/Cargo.lock",
            ".hidden/go.mod",
            "py/requirements-dev.txt",
            "README.md",
        ] {
            let p = d.join(f);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "").unwrap();
        }
        let found: Vec<String> = find_lockfiles(&d)
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        assert_eq!(
            found,
            [
                "Cargo.lock",
                "py/requirements-dev.txt",
                "web/package-lock.json"
            ]
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn versions() {
        use Ordering::*;
        let c = |e, a, b| cmp_versions(e, a, b);
        assert_eq!(c("crates.io", "1.2.10", "1.2.9"), Greater);
        assert_eq!(c("npm", "1.0.0-beta.2", "1.0.0"), Less);
        assert_eq!(c("Go", "v0.10.0", "0.9.1"), Greater);
        assert_eq!(c("Go", "v2.0.0+incompatible", "2.0.0"), Equal);
        assert_eq!(c("PyPI", "1.0", "1.0.0"), Equal);
        assert_eq!(c("PyPI", "1.0rc1", "1.0"), Less);
        assert_eq!(c("PyPI", "1.0a1", "1.0b1"), Less);
        assert_eq!(c("PyPI", "1.0.post1", "1.0"), Greater);
        assert_eq!(c("PyPI", "1.0.dev1", "1.0a1"), Less);
        assert_eq!(c("PyPI", "2.0", "10.0"), Less);
        assert_eq!(c("RubyGems", "1.0.0.pre", "1.0.0"), Less);
        assert_eq!(c("RubyGems", "1.0.1", "1.0.0.1"), Greater);
        assert_eq!(c("Packagist", "5.4.10", "5.4.9"), Greater);
        assert_eq!(
            normalize_name("PyPI", "Zope.Interface__x"),
            "zope-interface-x"
        );
    }

    fn advisory_json() -> &'static str {
        r#"{
          "id": "RUSTSEC-2023-0001",
          "aliases": ["CVE-2023-22466", "GHSA-7rrj-xr53-82p7"],
          "summary": "reject_remote_clients configuration corruption",
          "database_specific": {"severity": "MODERATE"},
          "affected": [{
            "package": {"ecosystem": "crates.io", "name": "tokio"},
            "ranges": [{"type": "SEMVER", "events": [
              {"introduced": "1.7.0"}, {"fixed": "1.18.4"},
              {"introduced": "1.19.0"}, {"fixed": "1.20.3"},
              {"introduced": "1.21.0"}, {"fixed": "1.23.1"}]}]
          }]
        }"#
    }

    #[test]
    fn osv_ranges() {
        let a = from_osv(&serde_json::from_str(advisory_json()).unwrap()).unwrap();
        assert_eq!(a.severity, "MODERATE");
        let af = &a.affected[0];
        for (v, hit) in [
            ("1.6.9", false),
            ("1.7.0", true),
            ("1.18.3", true),
            ("1.18.4", false),
            ("1.19.5", true),
            ("1.20.3", false),
            ("1.22.0", true),
            ("1.23.1", false),
            ("1.40.0", false),
        ] {
            assert_eq!(af.covers(v), hit, "{v}");
        }
        assert_eq!(af.fixed(), ["1.18.4", "1.20.3", "1.23.1"]);
        // last_affected, introduced 0, explicit versions, pre-releases.
        let r = Range {
            events: vec![
                ("introduced".into(), "0".into()),
                ("last_affected".into(), "2.0.0".into()),
            ],
        };
        assert!(range_covers("PyPI", &r, "0.1"));
        assert!(range_covers("PyPI", &r, "2.0.0"));
        assert!(!range_covers("PyPI", &r, "2.0.1"));
        let v: Value = serde_json::from_str(r#"{"id": "PYSEC-1", "affected": [{"package": {"ecosystem": "PyPI", "name": "Py_Yaml"}, "versions": ["5.3", "5.3.1"]}]}"#).unwrap();
        let a = from_osv(&v).unwrap();
        assert_eq!(a.affected[0].name, "py-yaml");
        assert!(a.affected[0].covers("5.3.1") && !a.affected[0].covers("5.4"));
        // Withdrawn, other ecosystems and GIT-only ranges are left out.
        let w: Value = serde_json::from_str(r#"{"id": "X", "withdrawn": "2024-01-01T00:00:00Z", "affected": [{"package": {"ecosystem": "npm", "name": "a"}, "versions": ["1.0.0"]}]}"#).unwrap();
        assert!(from_osv(&w).is_none());
        let deb: Value = serde_json::from_str(r#"{"id": "DSA-1", "affected": [{"package": {"ecosystem": "Debian:12", "name": "a"}, "versions": ["1"]}]}"#).unwrap();
        assert!(from_osv(&deb).is_none());
        let git: Value = serde_json::from_str(r#"{"id": "G", "affected": [{"package": {"ecosystem": "npm", "name": "a"}, "ranges": [{"type": "GIT", "events": [{"introduced": "abc"}]}]}]}"#).unwrap();
        assert!(from_osv(&git).is_none());
    }

    /// A zip file with one stored and one deflated entry.
    fn make_zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data, deflate) in files {
            let packed = if *deflate {
                miniz_oxide::deflate::compress_to_vec(data, 6)
            } else {
                data.to_vec()
            };
            let method: u16 = if *deflate { 8 } else { 0 };
            let offset = out.len() as u32;
            let mut local = vec![0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0];
            local.extend(method.to_le_bytes());
            local.extend([0u8; 8]); // time, date, crc (not checked)
            local.extend((packed.len() as u32).to_le_bytes());
            local.extend((data.len() as u32).to_le_bytes());
            local.extend((name.len() as u16).to_le_bytes());
            local.extend(0u16.to_le_bytes());
            local.extend(name.as_bytes());
            out.extend(&local);
            out.extend(&packed);
            let mut c = vec![0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0];
            c.extend(method.to_le_bytes());
            c.extend([0u8; 8]);
            c.extend((packed.len() as u32).to_le_bytes());
            c.extend((data.len() as u32).to_le_bytes());
            c.extend((name.len() as u16).to_le_bytes());
            c.extend([0u8; 12]); // extra, comment, disk, attrs
            c.extend(offset.to_le_bytes());
            c.extend(name.as_bytes());
            central.extend(c);
        }
        let cd = out.len() as u32;
        out.extend(&central);
        out.extend([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
        out.extend((files.len() as u16).to_le_bytes());
        out.extend((files.len() as u16).to_le_bytes());
        out.extend((central.len() as u32).to_le_bytes());
        out.extend(cd.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out
    }

    #[test]
    fn zips() {
        let big = advisory_json().repeat(3);
        let z = make_zip(&[
            ("a/", b"", false),
            ("a/one.json", b"{\"id\": 1}", false),
            ("a/two.json", big.as_bytes(), true),
        ]);
        let mut got = Vec::new();
        zip_entries(&z, |n, d| got.push((n.to_string(), d.to_vec()))).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], ("a/one.json".into(), b"{\"id\": 1}".to_vec()));
        assert_eq!(got[1].1, big.as_bytes());
        assert!(zip_entries(b"PK not really", |_, _| {}).is_err());
        assert!(zip_entries(&z[..z.len() - 30], |_, _| {}).is_err());
    }

    #[test]
    fn import_and_check() {
        let d = tmp("check");
        let db = d.join("db");
        let proj = d.join("proj");
        fs::create_dir_all(proj.join("web")).unwrap();
        fs::write(
            proj.join("Cargo.lock"),
            "# This file is automatically @generated by Cargo.\n[[package]]\nname = \"tokio\"\nversion = \"1.20.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n\n[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("web/package-lock.json"),
            r#"{"packages": {"node_modules/lodash": {"version": "4.17.20"}}}"#,
        )
        .unwrap();
        // Before importing anything: nothing checked, and how to fix that.
        let r = check(&proj, &db);
        assert_eq!(r.lockfiles.len(), 2);
        let text = format_report("~/proj", &r);
        assert!(text.contains("not checked: no crates.io advisories imported"));
        assert!(text.contains("crates.io/all.zip"));
        // Import a zip with the advisory, and pasted JSON for npm.
        let zip = make_zip(&[("RUSTSEC-2023-0001.json", advisory_json().as_bytes(), true)]);
        fs::write(d.join("all.zip"), &zip).unwrap();
        let rep = import(&db, &d.join("all.zip").display().to_string(), 1_700_000_000).unwrap();
        assert_eq!(rep.added.get("crates.io"), Some(&1));
        let npm = r#"[{"id": "GHSA-35jh-r3h4-6jhm", "summary": "Command Injection in lodash", "database_specific": {"severity": "HIGH"}, "affected": [{"package": {"ecosystem": "npm", "name": "lodash"}, "ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "4.17.21"}]}]}]}, {"id": "nope"}]"#;
        let rep = import(&db, npm, 1_700_000_000).unwrap();
        assert_eq!((rep.added.get("npm"), rep.skipped), (Some(&1), 1));
        // Importing again replaces, doesn't duplicate.
        import(&db, npm, 1_700_000_100).unwrap();
        assert_eq!(load_db(&db, "npm").unwrap().advisories.len(), 1);

        let r = check(&proj, &db);
        let ids: Vec<(&str, &str)> = r
            .findings
            .iter()
            .map(|f| (f.advisory.id.as_str(), f.package.name.as_str()))
            .collect();
        assert_eq!(
            ids,
            [
                ("GHSA-35jh-r3h4-6jhm", "lodash"),
                ("RUSTSEC-2023-0001", "tokio")
            ]
        );
        let text = format_report("~/proj", &r);
        assert!(text.contains("2 advisories match"), "{text}");
        assert!(
            text.contains(
                "✗ RUSTSEC-2023-0001 (CVE-2023-22466, GHSA-7rrj-xr53-82p7): tokio 1.20.0 [MODERATE]"
            ),
            "{text}"
        );
        assert!(
            text.contains("fixed in 1.18.4, 1.20.3, 1.23.1 · Cargo.lock"),
            "{text}"
        );
        assert!(
            text.contains("fixed in 4.17.21 · web/package-lock.json"),
            "{text}"
        );
        assert!(!text.contains("not checked:"));
        // One advisory isn't a whole database: the report says so.
        assert!(
            text.contains("only partly checked: just 1 npm advisories"),
            "{text}"
        );
        assert!(!load_db(&db, "npm").unwrap().complete);

        assert!(import(&db, "{\"not\": \"osv\"}", 0).is_err());
        assert!(import(&db, "/nonexistent/file.zip", 0).is_err());
        assert_eq!(clear(&db, Some("npm")), 1);
        assert!(load_db(&db, "npm").is_none() && load_db(&db, "crates.io").is_some());
        let _ = fs::remove_dir_all(&d);
    }

    /// With real OSV data: CK_OSV_ZIP=/path/to/all.zip CK_DEPS_PROJECT=/path
    #[test]
    #[ignore]
    fn real_osv_database() {
        let (Ok(zip), Ok(proj)) = (
            std::env::var("CK_OSV_ZIP"),
            std::env::var("CK_DEPS_PROJECT"),
        ) else {
            return;
        };
        let d = tmp("real");
        let t = std::time::Instant::now();
        let rep = import(&d, &zip, 0).unwrap();
        eprintln!(
            "imported {:?} (skipped {}) in {:.1}s",
            rep.added,
            rep.skipped,
            t.elapsed().as_secs_f64()
        );
        let t = std::time::Instant::now();
        let r = check(Path::new(&proj), &d);
        eprintln!(
            "{}\nchecked in {:.1}s",
            format_report(&proj, &r),
            t.elapsed().as_secs_f64()
        );
        if std::env::var_os("CK_KEEP").is_none() {
            let _ = fs::remove_dir_all(&d);
        }
    }
}
