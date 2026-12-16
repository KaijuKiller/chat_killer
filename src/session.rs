//! Chat sessions ("channels") and their on-disk logs.

use crate::config::write_atomic;
use crate::util::{fmt_datetime, fmt_hm, now_nanos, now_secs};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    /// Client-side notice; displayed but never sent to the model.
    Notice,
    /// Client-side error; displayed but never sent to the model.
    Error,
    /// A tool's result in an agent chat (nick = the tool's name). Sent back
    /// to the model as a tool response.
    Tool,
}

/// Settings of an agent chat (one whose model can use tools).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentSettings {
    /// The folder the agent's tools work in; nothing outside it is reachable.
    pub workspace: std::path::PathBuf,
    /// Most tool steps per message before the agent has to stop and ask.
    #[serde(default = "default_steps")]
    pub max_steps: u32,
    /// Ask before every tool call (otherwise read-only tools just run).
    #[serde(default)]
    pub ask: bool,
    /// Tools the user allowed "always" for this chat.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub always: Vec<String>,
    /// What the agent may do. Chats saved before 0.6 were read-only, so a
    /// missing field means `read`; new agent chats start in `edit`.
    #[serde(default)]
    pub mode: AgentMode,
    /// Run commands inside a bubblewrap sandbox (no network, only the
    /// workspace writable). Off means commands run as you, unconfined.
    #[serde(default = "yes")]
    pub sandbox: bool,
    /// In the sandbox, let commands use (read-only) the toolchains
    /// installed in the home folder: rustup/cargo, nvm, pyenv, ...
    #[serde(default = "yes")]
    pub toolchains: bool,
}

/// What an agent may do with its workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    /// Look only: list, read and search files.
    #[default]
    Read,
    /// Also create and change files (each change is approved).
    Edit,
    /// Also run commands (each command is approved).
    Full,
}

impl AgentMode {
    pub fn name(self) -> &'static str {
        match self {
            AgentMode::Read => "read",
            AgentMode::Edit => "edit",
            AgentMode::Full => "full",
        }
    }

    #[cfg_attr(not(feature = "agent"), allow(dead_code))]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "read" | "ro" | "read-only" | "readonly" => Some(AgentMode::Read),
            "edit" | "write" => Some(AgentMode::Edit),
            "full" | "run" | "commands" => Some(AgentMode::Full),
            _ => None,
        }
    }
}

fn yes() -> bool {
    true
}

/// A file change an agent made, which `/undo` can take back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UndoEntry {
    /// The file that was changed (absolute).
    pub path: std::path::PathBuf,
    /// A copy of the file from before the change; None if the change
    /// created the file (undoing it deletes the file).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup: Option<std::path::PathBuf>,
    /// Fingerprint of what the agent wrote, to notice later changes.
    pub written: u64,
    /// e.g. "edit_file src/main.rs (+3 -1)".
    pub desc: String,
    pub ts: u64,
}

/// A model-written summary standing in for a chat's older messages, so a
/// long chat keeps fitting in the context window ("summarise" setting).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub text: String,
    /// It covers `messages[..upto]`; later messages are sent as they are.
    pub upto: usize,
    pub ts: u64,
}

fn default_steps() -> u32 {
    20
}

impl AgentSettings {
    #[cfg_attr(not(feature = "agent"), allow(dead_code))]
    pub fn new(workspace: std::path::PathBuf) -> Self {
        Self {
            workspace,
            max_steps: default_steps(),
            ask: false,
            always: Vec::new(),
            mode: AgentMode::Edit,
            sandbox: true,
            toolchains: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    pub ts: u64,
    /// Display nick (user nick or model name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nick: Option<String>,
    /// For model replies: which model wrote it (its key), so multiplayer
    /// chats know whose message is whose even after a nickname change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Images attached to the message (copies kept with the chat).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageRef>,
}

/// An image attached to a message: a copy stored in the chat's image folder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageRef {
    /// The stored copy's file name (its content hash and extension).
    pub file: String,
    /// The name of the file that was attached.
    pub name: String,
    pub bytes: u64,
}

impl ImageRef {
    /// How the image is shown in the chat, and to models as text.
    pub fn label(&self) -> String {
        format!(
            "[image: {} · {}]",
            self.name,
            crate::util::human_bytes(self.bytes)
        )
    }
}

impl Message {
    /// The text with a line naming each attached image first (for showing
    /// and exporting the chat, and in summaries).
    pub fn text_with_images(&self) -> String {
        if self.images.is_empty() {
            return self.content.clone();
        }
        let mut lines: Vec<String> = self.images.iter().map(ImageRef::label).collect();
        if !self.content.is_empty() {
            lines.push(self.content.clone());
        }
        lines.join("\n")
    }

    pub fn new(role: Role, content: impl Into<String>, nick: Option<String>) -> Self {
        Self {
            role,
            content: content.into(),
            ts: now_secs(),
            nick,
            model: None,
            images: Vec::new(),
        }
    }
}

/// Put sessions (oldest first) into a saved order of ids. Those not in the
/// order keep their place after the ordered ones.
pub fn apply_order(sessions: &mut [Session], order: &[String]) {
    sessions.sort_by_key(|s| {
        order
            .iter()
            .position(|id| *id == s.id)
            .unwrap_or(usize::MAX)
    });
}

/// Find a chat by 1-based number, exact name, or a unique name prefix
/// (a leading # is ignored; names compare case-insensitively).
pub fn find_session(sessions: &[Session], arg: &str) -> Result<usize, String> {
    let arg = arg.trim();
    if let Ok(n) = arg.parse::<usize>() {
        return if (1..=sessions.len()).contains(&n) {
            Ok(n - 1)
        } else {
            Err(format!("there is no chat {n} (1–{})", sessions.len()))
        };
    }
    let want = arg.trim_start_matches(['#', '&', '%']).to_lowercase();
    if want.is_empty() {
        return Err("usage: /go <number or name>".into());
    }
    if let Some(i) = sessions.iter().position(|s| s.name.to_lowercase() == want) {
        return Ok(i);
    }
    let hits: Vec<usize> = (0..sessions.len())
        .filter(|&i| sessions[i].name.to_lowercase().starts_with(&want))
        .collect();
    match hits[..] {
        [i] => Ok(i),
        [] => Err(format!("no chat named #{want}")),
        _ => Err(format!(
            "#{want} matches {}",
            hits.iter()
                .map(|&i| format!("#{}", sessions[i].name))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub updated: u64,
    #[serde(default)]
    pub messages: Vec<Message>,
    /// Multiplayer chat members, in speaking order. Empty = normal chat.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub members: Vec<crate::backend::ModelSource>,
    /// Extra rounds the members keep talking after everyone has replied.
    #[serde(default)]
    pub rounds: u32,
    /// Set for agent chats (models can use tools; agent build only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<AgentSettings>,
    /// File changes the agent made in this chat, oldest first (for /undo).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub undo: Vec<UndoEntry>,
    /// The summary of the older messages, if the chat has been summarised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<Summary>,
}

impl Session {
    /// IRC-style marker: # normal, & multiplayer, % agent chat.
    pub fn marker(&self) -> &'static str {
        if self.is_agent() {
            "%"
        } else if self.is_party() {
            "&"
        } else {
            "#"
        }
    }

    pub fn is_agent(&self) -> bool {
        self.agent.is_some()
    }

    pub fn is_party(&self) -> bool {
        !self.members.is_empty()
    }

    pub fn new(name: impl Into<String>) -> Self {
        let now = now_secs();
        Self {
            id: format!("{:x}", now_nanos()),
            name: sanitize_name(&name.into()),
            created: now,
            updated: now,
            messages: Vec::new(),
            members: Vec::new(),
            rounds: 0,
            agent: None,
            undo: Vec::new(),
            summary: None,
        }
    }

    pub fn push(&mut self, msg: Message) -> usize {
        self.updated = msg.ts;
        self.messages.push(msg);
        self.messages.len() - 1
    }

    pub fn chat_count(&self) -> usize {
        self.messages
            .iter()
            .filter(|m| matches!(m.role, Role::User | Role::Assistant))
            .count()
    }

    /// Render the session as an IRC-style plain-text log.
    pub fn to_log(&self, user_nick: &str) -> String {
        let mut out = format!(
            "--- Log opened {} (#{})\n",
            fmt_datetime(self.created),
            self.name
        );
        for m in &self.messages {
            let ts = fmt_hm(m.ts);
            let prefix = match m.role {
                Role::User => format!("{ts} <{}> ", m.nick.as_deref().unwrap_or(user_nick)),
                Role::Assistant => format!("{ts} <{}> ", m.nick.as_deref().unwrap_or("model")),
                Role::Notice => format!("{ts} -!- "),
                Role::Error => format!("{ts} -!- ERROR: "),
                Role::Tool => format!("{ts} -*- {}: ", m.nick.as_deref().unwrap_or("tool")),
            };
            let indent = " ".repeat(prefix.chars().count());
            let text = m.text_with_images();
            for (i, line) in text.lines().enumerate() {
                out.push_str(if i == 0 { &prefix } else { &indent });
                out.push_str(line);
                out.push('\n');
            }
            if text.is_empty() {
                out.push_str(&prefix);
                out.push('\n');
            }
        }
        out.push_str(&format!("--- Log closed {}\n", fmt_datetime(now_secs())));
        out
    }
}

pub fn sanitize_name(name: &str) -> String {
    let s: String = name
        .trim()
        .trim_start_matches('#')
        .chars()
        .map(|c| if c.is_whitespace() { '-' } else { c })
        .filter(|c| !c.is_control())
        .take(40)
        .collect();
    if s.is_empty() { "untitled".into() } else { s }
}

pub struct SessionStore {
    dir: PathBuf,
}

impl SessionStore {
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
        }
    }

    fn path_for(&self, id: &str) -> PathBuf {
        // ids are generated hex strings; guard against path traversal anyway.
        let safe: String = id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        self.dir.join(format!("{safe}.json"))
    }

    /// Load all sessions, oldest first. Returns sessions and a list of load warnings.
    pub fn load_all(&self) -> (Vec<Session>, Vec<String>) {
        let mut sessions = Vec::new();
        let mut warnings = Vec::new();
        let entries = match fs::read_dir(&self.dir) {
            Ok(e) => e,
            Err(e) => {
                warnings.push(format!("cannot read {}: {e}", self.dir.display()));
                return (sessions, warnings);
            }
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            match fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|t| serde_json::from_str::<Session>(&t).map_err(|e| e.to_string()))
            {
                Ok(s) => sessions.push(s),
                Err(e) => warnings.push(format!("skipping {}: {e}", path.display())),
            }
        }
        sessions.sort_by(|a, b| a.created.cmp(&b.created).then_with(|| a.id.cmp(&b.id)));
        (sessions, warnings)
    }

    pub fn save(&self, s: &Session) -> io::Result<()> {
        let json = serde_json::to_string_pretty(s).map_err(io::Error::other)?;
        write_atomic(&self.path_for(&s.id), json.as_bytes())
    }

    pub fn delete(&self, id: &str) -> io::Result<()> {
        match fs::remove_file(self.path_for(id)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(names: &[&str]) -> Vec<Session> {
        names.iter().map(|n| Session::new(*n)).collect()
    }

    #[test]
    fn find_session_by_number_or_name() {
        let s = named(&["main", "research", "rust-help", "rust-bugs"]);
        assert_eq!(find_session(&s, "1"), Ok(0));
        assert_eq!(find_session(&s, "4"), Ok(3));
        assert!(find_session(&s, "5").is_err());
        assert!(find_session(&s, "0").is_err());
        assert_eq!(find_session(&s, "#Research"), Ok(1));
        assert_eq!(find_session(&s, "res"), Ok(1));
        assert_eq!(find_session(&s, "rust-b"), Ok(3));
        let e = find_session(&s, "rust").unwrap_err();
        assert!(e.contains("#rust-help") && e.contains("#rust-bugs"), "{e}");
        assert!(find_session(&s, "nope").is_err());
        assert!(find_session(&s, "#").is_err());
    }

    #[test]
    fn saved_order_comes_first() {
        let mut s = named(&["a", "b", "c", "d"]);
        let order = vec![s[2].id.clone(), "gone".into(), s[0].id.clone()];
        apply_order(&mut s, &order);
        let names: Vec<&str> = s.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, ["c", "a", "b", "d"]);
    }
}
