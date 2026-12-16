//! Persistent configuration: server settings and saved per-model parameters.

use crate::backend::ModelSource;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Paths {
    pub root: PathBuf,
    pub config: PathBuf,
    pub sessions: PathBuf,
    pub logs: PathBuf,
    /// Output of the built-in llama.cpp engine (rewritten each run).
    pub engine_log: PathBuf,
    /// Output of a private Ollama server, if chat_killer started one.
    pub ollama_log: PathBuf,
}

impl Paths {
    pub fn discover() -> io::Result<Self> {
        let root = if let Some(dir) = std::env::var_os("CHAT_KILLER_HOME").filter(|v| !v.is_empty())
        {
            PathBuf::from(dir)
        } else if cfg!(windows) {
            std::env::var_os("APPDATA")
                .map(PathBuf::from)
                .or_else(crate::util::home_dir)
                .ok_or_else(|| io::Error::other("cannot determine APPDATA directory"))?
                .join("chat_killer")
        } else if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            PathBuf::from(xdg).join("chat_killer")
        } else {
            crate::util::home_dir()
                .ok_or_else(|| {
                    io::Error::other("cannot determine home directory (set CHAT_KILLER_HOME)")
                })?
                .join(".local/share/chat_killer")
        };
        let paths = Paths {
            config: root.join("config.json"),
            sessions: root.join("sessions"),
            logs: root.join("logs"),
            // Each program keeps its own log, so both can run at once.
            engine_log: root.join(if cfg!(feature = "agent") {
                "engine-agent.log"
            } else {
                "engine.log"
            }),
            ollama_log: root.join("ollama.log"),
            root,
        };
        fs::create_dir_all(&paths.sessions)?;
        fs::create_dir_all(&paths.logs)?;
        Ok(paths)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerSettings {
    pub nick: String,
    pub theme: String,
    /// Where GGUF models run: "auto", "cpu", or a GPU's name.
    pub gpu: String,
    pub startup_timeout_secs: u64,
    pub ollama_url: String,
    pub ollama_keep_alive: String,
    /// Start a private `ollama serve` when no Ollama server is running.
    pub ollama_autostart: bool,
    pub ollama_bin: String,
    pub mouse: bool,
    /// Highlighting text with the mouse copies it at once. Off: Ctrl+C or
    /// the right-click menu copies it.
    pub copy_on_select: bool,
    /// Where the agent panel goes: "auto", "right", "stacked" (under the
    /// sessions) or "bottom".
    pub agent_panel: String,
    /// The page /search opens in your browser; {} is replaced by the search
    /// terms. chat_killer itself never goes online.
    pub search_url: String,
    /// What happens when a chat no longer fits in the context window:
    /// "trim" leaves out the oldest messages, "summarise" has the model
    /// summarise them first.
    pub context_mode: String,
    /// "summarise": summarise once the chat fills this much (percent) of
    /// the room in the context window.
    pub summarise_at: u64,
    /// How attached images are shown in the chat: "auto" (pictures, as
    /// well as the terminal can draw them), "blocks" or "off" (names only).
    pub images: String,
}

/// The ways of handling a full context window.
pub const CONTEXT_MODES: [&str; 2] = ["trim", "summarise"];

/// The default search page for /search.
pub const SEARCH_URL: &str = "https://duckduckgo.com/?q={}";

/// The agent panel placements.
pub const AGENT_PANELS: [&str; 4] = ["auto", "right", "stacked", "bottom"];

impl Default for ServerSettings {
    fn default() -> Self {
        Self {
            nick: std::env::var("USER")
                .or_else(|_| std::env::var("USERNAME"))
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "you".into()),
            theme: "entropy".into(),
            gpu: "auto".into(),
            startup_timeout_secs: 180,
            ollama_url: "http://127.0.0.1:11434".into(),
            ollama_keep_alive: "30m".into(),
            ollama_autostart: true,
            ollama_bin: "ollama".into(),
            mouse: true,
            copy_on_select: true,
            agent_panel: "auto".into(),
            search_url: SEARCH_URL.into(),
            context_mode: "trim".into(),
            summarise_at: 80,
            images: "auto".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelParams {
    /// Optional nickname: shown in chat, and the model is told its name.
    pub nickname: String,
    pub system_prompt: String,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub min_p: f64,
    pub repeat_penalty: f64,
    /// -1 = unlimited
    pub max_tokens: i64,
    /// -1 = random
    pub seed: i64,
    pub ctx_size: i64,
    /// -1 = backend default
    pub gpu_layers: i64,
    /// 0 = backend default
    pub threads: i64,
    /// How much the model thinks before answering: "" = the model's default,
    /// or one of THINKING_LEVELS. Passed to the model's chat template.
    pub thinking: String,
    /// Element type of the context's key/value cache: "f16", "q8_0" or "q4_0".
    pub kv_cache: String,
    /// The vision projector (mmproj GGUF) that lets the model see images:
    /// "" = look for one next to the model, "none", or a file.
    pub mmproj: String,
    /// This model's measured bytes of text per token, for fitting chats in
    /// the context window (0 = not measured yet). Kept in
    /// `Config::token_ratio`, not with the parameters.
    #[serde(skip)]
    pub bytes_per_token: f64,
    /// Tokens to keep free in the context window for the reply (0 = the
    /// default, a quarter of it). Set from the model's measured reply
    /// lengths, and for continuing a reply; not saved with the parameters.
    #[serde(skip)]
    pub reply_room: usize,
    /// Most tokens the reply's room may take (0 = no limit). With
    /// Summarise, this keeps the chat itself allowed up to "Summarise at"
    /// of the window; a longer reply is carried on mid-way. Not saved.
    #[serde(skip)]
    pub room_cap: usize,
    /// Tokens an image takes up for this model (0 = not measured yet). Kept
    /// in `Config::image_tokens`, not with the parameters.
    #[serde(skip)]
    pub image_tokens: usize,
}

/// Bytes per token assumed before a model has been measured (cautious for
/// English text and code).
pub const DEFAULT_BYTES_PER_TOKEN: f64 = 3.0;
/// Tokens an image is assumed to take before a model has been measured.
pub const DEFAULT_IMAGE_TOKENS: usize = 1024;

impl ModelParams {
    /// The bytes-per-token ratio to budget with.
    pub fn token_ratio(&self) -> f64 {
        if self.bytes_per_token > 0.0 {
            self.bytes_per_token
        } else {
            DEFAULT_BYTES_PER_TOKEN
        }
    }

    /// The tokens to budget for one image.
    pub fn image_cost(&self) -> usize {
        if self.image_tokens > 0 {
            self.image_tokens
        } else {
            DEFAULT_IMAGE_TOKENS
        }
    }
}

/// The thinking settings, besides "" (the model's default).
pub const THINKING_LEVELS: [&str; 5] = ["off", "low", "medium", "high", "max"];
/// The KV cache types offered.
pub const KV_CACHE_TYPES: [&str; 3] = ["f16", "q8_0", "q4_0"];

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            nickname: String::new(),
            system_prompt: "You are a helpful assistant.".into(),
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.1,
            max_tokens: -1,
            seed: -1,
            ctx_size: 4096,
            gpu_layers: -1,
            threads: 0,
            thinking: String::new(),
            kv_cache: "f16".into(),
            mmproj: String::new(),
            bytes_per_token: 0.0,
            reply_room: 0,
            room_cap: 0,
            image_tokens: 0,
        }
    }
}

impl ModelParams {
    /// Parameters that require the model to be reloaded to take effect.
    pub fn load_time_differs(&self, other: &ModelParams) -> bool {
        self.ctx_size != other.ctx_size
            || self.gpu_layers != other.gpu_layers
            || self.threads != other.threads
            || self.kv_cache != other.kv_cache
            || self.mmproj != other.mmproj
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedModel {
    pub source: ModelSource,
    pub params: ModelParams,
    #[serde(default)]
    pub last_used: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub server: ServerSettings,
    pub models: BTreeMap<String, SavedModel>,
    pub last_session: Option<String>,
    /// Chat ids in sidebar order, once the user has reordered chats.
    /// Chats not listed follow, oldest first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub session_order: Vec<String>,
    /// Each model's measured bytes of text per token (by model key), so
    /// chats are fitted to the context window with its real tokenizer.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub token_ratio: BTreeMap<String, f64>,
    /// How long each model's replies get, in tokens, thinking included (by
    /// model key): a running estimate that follows long replies quickly.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub reply_tokens: BTreeMap<String, u64>,
    /// Tokens an image takes up for each model (by model key), measured.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub image_tokens: BTreeMap<String, u64>,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, String> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|e| format!("{}: {e} (fix or delete the file to reset)", path.display())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let json = serde_json::to_string_pretty(self).map_err(io::Error::other)?;
        write_atomic(path, json.as_bytes())
    }

    pub fn params_for(&self, source: &ModelSource) -> ModelParams {
        let key = source.key();
        let mut p = self
            .models
            .get(&key)
            .map(|m| m.params.clone())
            .unwrap_or_default();
        p.bytes_per_token = self.token_ratio.get(&key).copied().unwrap_or(0.0);
        // Room for replies as long as this model's tend to be, with a
        // margin (the context code keeps it between a quarter and half).
        let ctx = if p.ctx_size > 0 {
            p.ctx_size as usize
        } else {
            4096
        };
        p.reply_room = self
            .reply_tokens
            .get(&key)
            .map_or(0, |&n| ((n as usize).saturating_mul(5) / 4).min(ctx / 2));
        p.image_tokens = self.image_tokens.get(&key).map_or(0, |&n| n as usize);
        p
    }

    /// Record how many tokens an image took for a model (an average over a
    /// request's images). Returns whether it changed.
    pub fn note_image_tokens(&mut self, source: &ModelSource, per_image: u64) -> bool {
        per_image > 0 && self.image_tokens.insert(source.key(), per_image) != Some(per_image)
    }

    /// Fold the length of a reply (in tokens, thinking included) into the
    /// model's estimate: longer replies count at once by half the difference,
    /// shorter ones bring it down slowly. Returns whether it changed.
    pub fn note_reply(&mut self, source: &ModelSource, tokens: u64) -> bool {
        if tokens == 0 {
            return false;
        }
        let key = source.key();
        let new = match self.reply_tokens.get(&key) {
            Some(&old) if tokens > old => old + (tokens - old).div_ceil(2),
            Some(&old) => old - (old - tokens) / 10,
            None => tokens,
        };
        self.reply_tokens.insert(key, new) != Some(new)
    }

    /// Fold a new measurement of a model's bytes per token into the saved
    /// ratio. It drops at once (more tokens than thought could overflow the
    /// context) but rises only slowly. Returns whether it changed noticeably.
    pub fn calibrate(&mut self, source: &ModelSource, measured: f64) -> bool {
        if !measured.is_finite() || measured <= 0.0 {
            return false;
        }
        // A margin for text that splits into more tokens than what was measured.
        let target = (measured * 0.85).clamp(0.5, 4.0);
        let key = source.key();
        let new = match self.token_ratio.get(&key) {
            Some(&old) if target < old => target,
            Some(&old) => old + (target - old) * 0.3,
            None => target.min(DEFAULT_BYTES_PER_TOKEN),
        };
        let old = self.token_ratio.insert(key, new);
        old.is_none_or(|o| (o - new).abs() > o * 0.02)
    }

    /// The model's nickname if it has one, otherwise its file / Ollama name.
    pub fn display_name(&self, source: &ModelSource) -> String {
        self.models
            .get(&source.key())
            .map(|m| m.params.nickname.trim())
            .filter(|n| !n.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| source.name())
    }

    /// Saved models, most recently used first.
    pub fn recent_models(&self) -> Vec<&SavedModel> {
        let mut v: Vec<&SavedModel> = self.models.values().collect();
        v.sort_by(|a, b| {
            b.last_used
                .cmp(&a.last_used)
                .then_with(|| a.source.name().cmp(&b.source.name()))
        });
        v
    }
}

/// Write a file atomically (write temp file, then rename over the target).
pub fn write_atomic(path: &Path, data: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, data)?;
    fs::rename(&tmp, path)
}
