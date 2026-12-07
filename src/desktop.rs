//! `--install-desktop` / `--uninstall-desktop`: a menu entry and icon for the
//! current user, pointing at this program's file. The pacman packages install
//! the same entry system-wide, so this is for the single-file download and
//! source builds.

use crate::util;
use std::path::{Path, PathBuf};

#[cfg(not(feature = "agent"))]
const ENTRY: &str = include_str!("../packaging/desktop/chat_killer.desktop");
#[cfg(feature = "agent")]
const ENTRY: &str = include_str!("../packaging/desktop/chat_killer-agent.desktop");
#[cfg(not(feature = "agent"))]
const ICON: &str = include_str!("../packaging/desktop/chat_killer.svg");
#[cfg(feature = "agent")]
const ICON: &str = include_str!("../packaging/desktop/chat_killer-agent.svg");

/// Where the entry and icon go: $XDG_DATA_HOME, else ~/.local/share.
fn paths() -> Result<(PathBuf, PathBuf), String> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| util::home_dir().map(|h| h.join(".local/share")))
        .ok_or("can't find your home folder")?;
    let app = util::APP_NAME;
    Ok((
        data.join(format!("applications/{app}.desktop")),
        data.join(format!("icons/hicolor/scalable/apps/{app}.svg")),
    ))
}

/// The packaged entry with `Exec` pointing at `exe`.
fn entry_for(exe: &Path) -> String {
    // Desktop Entry Exec quoting: double quotes, with " ` $ \ escaped; % doubled.
    let mut quoted = String::from("\"");
    for c in exe.to_string_lossy().chars() {
        match c {
            '"' | '`' | '$' | '\\' => {
                quoted.push('\\');
                quoted.push(c);
            }
            '%' => quoted.push_str("%%"),
            _ => quoted.push(c),
        }
    }
    quoted.push('"');
    ENTRY
        .lines()
        .map(|l| {
            if l.starts_with("Exec=") {
                format!("Exec={quoted}")
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// This program's file: the single file when started through it.
fn own_path() -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("CHAT_KILLER_LAUNCHER").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map_err(|e| format!("can't find this program's file: {e}"))
}

fn refresh(entry: &Path, icon: &Path) {
    let run = |cmd: &str, args: &[&std::ffi::OsStr]| {
        let _ = std::process::Command::new(cmd)
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    };
    if let Some(d) = entry.parent() {
        run("update-desktop-database", &[d.as_os_str()]);
    }
    // icons/hicolor/scalable/apps/x.svg -> icons/hicolor
    if let Some(d) = icon.ancestors().nth(3) {
        run("gtk-update-icon-cache", &["-qt".as_ref(), d.as_os_str()]);
    }
}

pub fn install() -> Result<String, String> {
    let exe = own_path()?;
    let (entry, icon) = paths()?;
    for (path, text) in [(&entry, entry_for(&exe)), (&icon, ICON.to_string())] {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    refresh(&entry, &icon);
    Ok(format!(
        "Added {} to your applications menu.\n  entry: {}\n  icon:  {}\n  runs:  {}\n\
         If you move this file, run --install-desktop again from its new place.",
        util::APP_NAME,
        entry.display(),
        icon.display(),
        exe.display()
    ))
}

pub fn uninstall() -> Result<String, String> {
    let (entry, icon) = paths()?;
    let mut removed = Vec::new();
    for path in [&entry, &icon] {
        match std::fs::remove_file(path) {
            Ok(()) => removed.push(format!("  {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    if removed.is_empty() {
        return Ok("No menu entry to remove.".into());
    }
    refresh(&entry, &icon);
    Ok(format!("Removed:\n{}", removed.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_points_at_the_file() {
        let e = entry_for(Path::new("/opt/my apps/chat_killer-0.6.6-x86_64"));
        assert!(e.contains("Exec=\"/opt/my apps/chat_killer-0.6.6-x86_64\"\n"));
        assert_eq!(e.matches("Exec=").count(), 1);
        assert!(e.contains("Terminal=true"));
        assert!(e.starts_with("[Desktop Entry]\n"));
        let e = entry_for(Path::new("/a/$x\"%"));
        assert!(e.contains("Exec=\"/a/\\$x\\\"%%\"\n"));
    }

    #[test]
    fn packaged_entries_match_the_program_names() {
        for (text, name) in [
            (
                include_str!("../packaging/desktop/chat_killer.desktop"),
                "chat_killer",
            ),
            (
                include_str!("../packaging/desktop/chat_killer-agent.desktop"),
                "chat_killer-agent",
            ),
        ] {
            assert!(text.contains(&format!("\nExec={name}\n")), "{name}");
            assert!(text.contains(&format!("\nIcon={name}\n")), "{name}");
            assert!(text.contains("\nTerminal=true\n"), "{name}");
        }
        assert!(ENTRY.contains(&format!("Exec={}\n", util::APP_NAME)));
    }
}
