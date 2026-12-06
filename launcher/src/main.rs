//! The single-file chat_killer.
//!
//! This small program carries the real chat_killer and its llama.cpp
//! libraries (every CPU variant plus Vulkan) appended to its own file. On the
//! first run it unpacks them into a private, versioned cache folder; after
//! that it just starts them. Nothing is downloaded: everything comes from this
//! file, so it works offline.
//!
//! The same launcher is used for chat_killer and chat_killer-agent: the
//! trailer names the program, which decides its cache folder.
//!
//! File layout:  [launcher][zlib(archive)][app: 32 bytes][len: u64 LE][hash: u64 LE][b"CKBUNDL2"]
//!               `app` is the program's name (e.g. "chat_killer-agent"), NUL-padded.
//! Archive:      repeated [name_len: u16][name][mode: u32][size: u64][bytes]

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};

const MAGIC: &[u8; 8] = b"CKBUNDL2";
const NAME_LEN: usize = 32;
const TRAILER: u64 = NAME_LEN as u64 + 24;
const VERSION: &str = env!("CARGO_PKG_VERSION");
const DONE_MARKER: &str = ".complete";

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in data {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn cache_root() -> Result<PathBuf, String> {
    if let Some(d) = std::env::var_os("CHAT_KILLER_CACHE_DIR").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(d));
    }
    if let Some(x) = std::env::var_os("XDG_CACHE_HOME").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(x).join("chat_killer"));
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/chat_killer"))
        .ok_or_else(|| "cannot find a cache folder: set HOME or CHAT_KILLER_CACHE_DIR".into())
}

struct Trailer {
    app: String,
    offset: u64,
    size: u64,
    hash: u64,
}

fn damaged(exe: &Path) -> String {
    format!(
        "{} is incomplete or damaged — please download it again",
        exe.display()
    )
}

/// Read the 24-byte trailer that says where the payload is.
fn read_trailer(exe: &Path, f: &mut File) -> Result<Trailer, String> {
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    if len < TRAILER {
        return Err(damaged(exe));
    }
    let mut t = [0u8; TRAILER as usize];
    f.seek(SeekFrom::Start(len - TRAILER))
        .map_err(|e| e.to_string())?;
    f.read_exact(&mut t).map_err(|e| e.to_string())?;
    let n = NAME_LEN;
    if &t[n + 16..n + 24] != MAGIC {
        return Err(damaged(exe));
    }
    let app = String::from_utf8_lossy(&t[..n])
        .trim_end_matches('\0')
        .to_string();
    let size = u64::from_le_bytes(t[n..n + 8].try_into().unwrap());
    let hash = u64::from_le_bytes(t[n + 8..n + 16].try_into().unwrap());
    let plain_name = !app.is_empty()
        && app
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if size > len - TRAILER || !plain_name {
        return Err(damaged(exe));
    }
    Ok(Trailer {
        app,
        offset: len - TRAILER - size,
        size,
        hash,
    })
}

/// Read the payload (still compressed) and check it against the hash.
fn read_payload(exe: &Path, f: &mut File, t: &Trailer) -> Result<Vec<u8>, String> {
    let mut payload = vec![0u8; t.size as usize];
    f.seek(SeekFrom::Start(t.offset))
        .map_err(|e| e.to_string())?;
    f.read_exact(&mut payload).map_err(|e| e.to_string())?;
    if fnv1a(&payload) != t.hash {
        return Err(damaged(exe));
    }
    Ok(payload)
}

/// Reject absolute paths and `..` so the archive can only write inside `dir`.
fn safe_join(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let rel = Path::new(name);
    if name.is_empty() || !rel.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("bad file name in bundle: {name:?}"));
    }
    Ok(dir.join(rel))
}

fn unpack(payload: &[u8], dir: &Path) -> Result<(), String> {
    let data = miniz_oxide::inflate::decompress_to_vec_zlib(payload)
        .map_err(|e| format!("bundle is damaged ({e:?}) — please download it again"))?;
    let mut pos = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = data
            .get(pos..pos + n)
            .ok_or("bundle is truncated — please download it again")?;
        pos += n;
        Ok(s)
    };
    let mut remaining = data.len();
    while remaining > 0 {
        let name_len = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
        let name =
            String::from_utf8(take(name_len)?.to_vec()).map_err(|_| "bad file name in bundle")?;
        let mode = u32::from_le_bytes(take(4)?.try_into().unwrap());
        let size = u64::from_le_bytes(take(8)?.try_into().unwrap()) as usize;
        let bytes = take(size)?;
        remaining -= 2 + name_len + 4 + 8 + size;
        let path = safe_join(dir, &name)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let mut out =
            File::create(&path).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        out.write_all(bytes)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        out.sync_all().ok();
        fs::set_permissions(&path, fs::Permissions::from_mode(mode & 0o777))
            .map_err(|e| format!("cannot set permissions on {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Make sure this version is unpacked; returns its folder and the program's name.
fn ensure_unpacked(exe: &Path) -> Result<(PathBuf, String), String> {
    let root = cache_root()?;
    let mut f = File::open(exe).map_err(|e| format!("cannot read {}: {e}", exe.display()))?;
    let trailer = read_trailer(exe, &mut f)?;
    let app = trailer.app.clone();
    let name = format!("{app}-{VERSION}-{:016x}", trailer.hash);
    let target = root.join(&name);
    if target.join(DONE_MARKER).is_file() {
        return Ok((target, app)); // already unpacked: nothing more to read
    }
    let payload = read_payload(exe, &mut f, &trailer)?;
    fs::create_dir_all(&root).map_err(|e| format!("cannot create {}: {e}", root.display()))?;
    eprintln!(
        "{app}: unpacking version {VERSION} into {} (first run only)…",
        target.display()
    );
    let tmp = root.join(format!(".unpack-{}-{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&tmp);
    let result = unpack(&payload, &tmp).and_then(|()| {
        File::create(tmp.join(DONE_MARKER)).map_err(|e| e.to_string())?;
        match fs::rename(&tmp, &target) {
            Ok(()) => Ok(()),
            // Another copy finished unpacking at the same moment: use theirs.
            Err(_) if target.join(DONE_MARKER).is_file() => {
                let _ = fs::remove_dir_all(&tmp);
                Ok(())
            }
            Err(_) => {
                let _ = fs::remove_dir_all(&target);
                fs::rename(&tmp, &target).map_err(|e| format!("cannot finish unpacking: {e}"))
            }
        }
    });
    if result.is_err() {
        let _ = fs::remove_dir_all(&tmp);
    }
    result?;
    prune(&root, &app, &name);
    Ok((target, app))
}

/// Remove this program's other unpacked versions (and stale partial
/// unpacks). The other program's folders (chat_killer vs chat_killer-agent)
/// are left alone, so both can be used side by side.
fn prune(root: &Path, app: &str, keep: &str) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for e in entries.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        let hashed = n.rsplit_once('-').is_some_and(|(_, h)| h.len() == 16);
        let ours = n
            .strip_prefix(app)
            .and_then(|r| r.strip_prefix('-'))
            .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
        // Folders from 0.3/0.4 were named "<version>-<hash>" (always chat_killer).
        let legacy = app == "chat_killer" && n.starts_with(|c: char| c.is_ascii_digit());
        let old_version = n != keep && hashed && (ours || legacy);
        let stale_tmp = n.starts_with(".unpack-")
            && e.metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| t.elapsed().is_ok_and(|d| d.as_secs() > 3600));
        if old_version || stale_tmp {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

fn main() -> ExitCode {
    let exe = match std::env::current_exe().and_then(|p| p.canonicalize()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("chat_killer: cannot find its own file: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (dir, app) = match ensure_unpacked(&exe) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("chat_killer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let program = dir.join(&app);
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    // The program's own path is in the cache; --install-desktop needs this file's.
    let err = Command::new(&program)
        .arg0(&app)
        .args(args)
        .env("CHAT_KILLER_LAUNCHER", &exe)
        .exec();
    eprintln!("{app}: cannot start {}: {err}", program.display());
    if err.kind() == std::io::ErrorKind::PermissionDenied {
        eprintln!(
            "(the cache folder may be on a 'noexec' filesystem — set CHAT_KILLER_CACHE_DIR to another folder)"
        );
    }
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_keeps_the_other_program() {
        let root = std::env::temp_dir().join(format!("ck-prune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for d in [
            "chat_killer-0.5.0-0000000000000001",
            "chat_killer-0.4.9-0000000000000002",
            "0.4.1-0000000000000003",
            "chat_killer-agent-0.5.0-0000000000000004",
            "chat_killer-agent-0.4.9-0000000000000005",
            "unrelated",
        ] {
            fs::create_dir_all(root.join(d)).unwrap();
        }
        let left = |d: &str| root.join(d).exists();
        prune(&root, "chat_killer", "chat_killer-0.5.0-0000000000000001");
        assert!(left("chat_killer-0.5.0-0000000000000001"));
        assert!(!left("chat_killer-0.4.9-0000000000000002"));
        assert!(
            !left("0.4.1-0000000000000003"),
            "old-format chat_killer folder"
        );
        assert!(left("chat_killer-agent-0.5.0-0000000000000004"));
        assert!(left("chat_killer-agent-0.4.9-0000000000000005"));
        prune(
            &root,
            "chat_killer-agent",
            "chat_killer-agent-0.5.0-0000000000000004",
        );
        assert!(!left("chat_killer-agent-0.4.9-0000000000000005"));
        assert!(left("chat_killer-0.5.0-0000000000000001"));
        assert!(left("unrelated"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_escaping_paths() {
        let d = Path::new("/tmp/x");
        assert!(safe_join(d, "lib/libllama.so").is_ok());
        assert!(safe_join(d, "../evil").is_err());
        assert!(safe_join(d, "/etc/passwd").is_err());
        assert!(safe_join(d, "").is_err());
    }
}
