//! Generic keyboard-driven form used for Settings and Model Parameters dialogs.

use crate::config::{ModelParams, ServerSettings};
use crate::editor::LineEditor;
use crate::engine::GpuInfo;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

#[derive(Clone, Debug)]
pub enum Kind {
    Text,
    Int {
        min: i64,
        max: i64,
    },
    Float {
        min: f64,
        max: f64,
    },
    Bool,
    /// One of a list of (stored value, label shown); cycled with
    /// Enter/Space/Left/Right.
    Choice(Vec<(String, String)>),
}

impl Kind {
    /// Fields changed by toggling/cycling rather than typing.
    fn is_toggle(&self) -> bool {
        matches!(self, Kind::Bool | Kind::Choice(_))
    }
}

#[derive(Clone, Debug)]
pub struct Field {
    pub key: &'static str,
    pub label: &'static str,
    pub value: String,
    pub kind: Kind,
    pub help: &'static str,
    /// When set, the field can't be changed; this says why.
    pub locked: Option<String>,
}

impl Field {
    fn new(
        key: &'static str,
        label: &'static str,
        value: impl ToString,
        kind: Kind,
        help: &'static str,
    ) -> Self {
        Self {
            key,
            label,
            value: value.to_string(),
            kind,
            help,
            locked: None,
        }
    }

    pub fn lock(mut self, reason: impl Into<String>) -> Self {
        self.locked = Some(reason.into());
        self
    }

    /// The text shown for the current value.
    pub fn shown(&self) -> String {
        match &self.kind {
            Kind::Bool => if self.value == "true" {
                "[x] on"
            } else {
                "[ ] off"
            }
            .to_string(),
            Kind::Choice(opts) => {
                let label = opts
                    .iter()
                    .find(|(v, _)| *v == self.value)
                    .map(|(_, l)| l.as_str());
                format!("◂ {} ▸", label.unwrap_or(&self.value))
            }
            _ if self.value.is_empty() => "(empty)".to_string(),
            _ => self.value.replace('\n', "⏎"),
        }
    }

    fn validate(&self, v: &str) -> Result<String, String> {
        let v = v.trim();
        match self.kind {
            Kind::Text => Ok(v.to_string()),
            Kind::Bool => Ok(v.to_string()),
            Kind::Choice(ref opts) => opts
                .iter()
                .find(|(o, _)| o.eq_ignore_ascii_case(v))
                .map(|(o, _)| o.clone())
                .ok_or_else(|| format!("{}: not one of the choices", self.label)),
            Kind::Int { min, max } => {
                let n: i64 = v
                    .parse()
                    .map_err(|_| format!("{}: expected a whole number", self.label))?;
                if n < min || n > max {
                    return Err(format!("{}: must be between {min} and {max}", self.label));
                }
                Ok(n.to_string())
            }
            Kind::Float { min, max } => {
                let n: f64 = v
                    .parse()
                    .map_err(|_| format!("{}: expected a number", self.label))?;
                if !n.is_finite() || n < min || n > max {
                    return Err(format!("{}: must be between {min} and {max}", self.label));
                }
                Ok(v.to_string())
            }
        }
    }
}

/// Toggle a Bool field or step a Choice field (other kinds are untouched).
fn cycle(f: &mut Field, step: isize) {
    match f.kind {
        Kind::Bool => {
            f.value = if f.value == "true" {
                "false".into()
            } else {
                "true".into()
            }
        }
        Kind::Choice(ref opts) if !opts.is_empty() => {
            let i = opts.iter().position(|(o, _)| *o == f.value).unwrap_or(0) as isize;
            let next = opts[(i + step).rem_euclid(opts.len() as isize) as usize]
                .0
                .clone();
            f.value = next;
        }
        _ => {}
    }
}

pub enum FormAction {
    None,
    Cancel,
    Button(usize),
}

pub struct Form {
    pub title: String,
    pub subtitle: Vec<String>,
    pub fields: Vec<Field>,
    pub buttons: Vec<&'static str>,
    /// Index into fields followed by buttons.
    pub selected: usize,
    pub editing: Option<LineEditor>,
    pub error: Option<String>,
}

impl Form {
    pub fn new(title: impl Into<String>, fields: Vec<Field>, buttons: Vec<&'static str>) -> Self {
        Self {
            title: title.into(),
            subtitle: Vec::new(),
            fields,
            buttons,
            selected: 0,
            editing: None,
            error: None,
        }
    }

    fn total(&self) -> usize {
        self.fields.len() + self.buttons.len()
    }

    pub fn selected_field(&self) -> Option<&Field> {
        self.fields.get(self.selected)
    }

    pub fn selected_button(&self) -> Option<usize> {
        self.selected.checked_sub(self.fields.len())
    }

    pub fn get(&self, key: &str) -> &str {
        self.fields
            .iter()
            .find(|f| f.key == key)
            .map(|f| f.value.as_str())
            .unwrap_or("")
    }

    fn int(&self, key: &str) -> i64 {
        self.get(key).trim().parse().unwrap_or(0)
    }

    fn float(&self, key: &str) -> f64 {
        self.get(key).trim().parse().unwrap_or(0.0)
    }

    fn bool(&self, key: &str) -> bool {
        self.get(key) == "true"
    }

    /// Validate all fields; on error, select the offending field.
    pub fn validate(&mut self) -> bool {
        for (i, f) in self.fields.iter().enumerate() {
            if let Err(e) = f.validate(&f.value) {
                self.selected = i;
                self.error = Some(e);
                return false;
            }
        }
        self.error = None;
        true
    }

    fn commit_edit(&mut self) -> bool {
        let Some(ed) = &self.editing else { return true };
        let field = &self.fields[self.selected];
        match field.validate(&ed.text()) {
            Ok(v) => {
                self.fields[self.selected].value = v;
                self.editing = None;
                self.error = None;
                true
            }
            Err(e) => {
                self.error = Some(e);
                false
            }
        }
    }

    pub fn paste(&mut self, text: &str) {
        if self
            .fields
            .get(self.selected)
            .is_some_and(|f| f.locked.is_some())
        {
            return;
        }
        if self.editing.is_none()
            && let Some(f) = self.fields.get(self.selected)
            && !f.kind.is_toggle()
        {
            self.editing = Some(LineEditor::with_text(&f.value));
        }
        if let Some(ed) = &mut self.editing {
            ed.insert_str(text, false);
        }
    }

    fn move_sel(&mut self, delta: isize) {
        let n = self.total() as isize;
        self.selected = ((self.selected as isize + delta).rem_euclid(n)) as usize;
        self.error = None;
    }

    pub fn handle_key(&mut self, key: &KeyEvent) -> FormAction {
        if let Some(ed) = &mut self.editing {
            match key.code {
                KeyCode::Enter => {
                    if self.commit_edit() {
                        self.move_sel(1);
                    }
                }
                KeyCode::Tab | KeyCode::Down => {
                    if self.commit_edit() {
                        self.move_sel(1);
                    }
                }
                KeyCode::BackTab | KeyCode::Up => {
                    if self.commit_edit() {
                        self.move_sel(-1);
                    }
                }
                KeyCode::Esc => {
                    self.editing = None;
                    self.error = None;
                }
                _ => {
                    ed.handle_key(key);
                }
            }
            return FormAction::None;
        }

        if let Some(reason) = self
            .fields
            .get(self.selected)
            .and_then(|f| f.locked.clone())
        {
            let edits = matches!(
                key.code,
                KeyCode::Left
                    | KeyCode::Right
                    | KeyCode::Enter
                    | KeyCode::Char(' ')
                    | KeyCode::Backspace
                    | KeyCode::Delete
            ) || matches!(key.code, KeyCode::Char(_) if !key.modifiers.contains(KeyModifiers::CONTROL));
            if edits {
                self.error = Some(reason);
                return FormAction::None;
            }
        }
        match key.code {
            KeyCode::Esc => return FormAction::Cancel,
            KeyCode::Down | KeyCode::Tab => self.move_sel(1),
            KeyCode::Up | KeyCode::BackTab => self.move_sel(-1),
            KeyCode::Left | KeyCode::Right if self.selected_button().is_some() => {
                self.move_sel(if key.code == KeyCode::Left { -1 } else { 1 })
            }
            KeyCode::Left | KeyCode::Right => {
                let step = if key.code == KeyCode::Left { -1 } else { 1 };
                if let Some(f) = self.fields.get_mut(self.selected) {
                    cycle(f, step);
                }
            }
            KeyCode::Char('s') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.validate() {
                    return FormAction::Button(0);
                }
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                if let Some(b) = self.selected_button() {
                    if self.validate() {
                        return FormAction::Button(b);
                    }
                } else if let Some(f) = self.fields.get_mut(self.selected) {
                    if f.kind.is_toggle() {
                        cycle(f, 1);
                    } else if key.code == KeyCode::Enter {
                        self.editing = Some(LineEditor::with_text(&f.value));
                    }
                }
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                // Start typing straight into the selected field (replacing it).
                if let Some(f) = self.fields.get(self.selected)
                    && !f.kind.is_toggle()
                {
                    let mut ed = LineEditor::default();
                    ed.insert_char(c);
                    self.editing = Some(ed);
                }
            }
            KeyCode::Backspace | KeyCode::Delete => {
                if let Some(f) = self.fields.get(self.selected)
                    && !f.kind.is_toggle()
                {
                    self.editing = Some(LineEditor::with_text(&f.value));
                }
            }
            _ => {}
        }
        FormAction::None
    }

    pub fn set_values(&mut self, other: Vec<Field>) {
        self.fields = other;
        self.editing = None;
        self.error = None;
    }
}

// ---------------------------------------------------------------- concrete forms

pub fn params_fields(p: &ModelParams) -> Vec<Field> {
    vec![
        Field::new(
            "nickname",
            "Nickname",
            &p.nickname,
            Kind::Text,
            "A name for this model, shown in chat and remembered in every session. The model is told its name. Empty = file/model name.",
        ),
        Field::new(
            "system_prompt",
            "System prompt",
            &p.system_prompt,
            Kind::Text,
            "Instructions sent as the system message. Leave empty for none.",
        ),
        Field::new(
            "temperature",
            "Temperature",
            p.temperature,
            Kind::Float { min: 0.0, max: 5.0 },
            "Randomness. Lower = focused, higher = creative. Typical 0.2–1.0.",
        ),
        Field::new(
            "top_p",
            "Top-p",
            p.top_p,
            Kind::Float { min: 0.0, max: 1.0 },
            "Nucleus sampling: keep tokens within this cumulative probability.",
        ),
        Field::new(
            "top_k",
            "Top-k",
            p.top_k,
            Kind::Int {
                min: 0,
                max: 100_000,
            },
            "Sample only from the k most likely tokens (0 = disabled).",
        ),
        Field::new(
            "min_p",
            "Min-p",
            p.min_p,
            Kind::Float { min: 0.0, max: 1.0 },
            "Drop tokens less likely than min_p × the top token's probability.",
        ),
        Field::new(
            "repeat_penalty",
            "Repeat penalty",
            p.repeat_penalty,
            Kind::Float { min: 0.0, max: 5.0 },
            "Penalise repeated tokens. 1.0 = off.",
        ),
        Field::new(
            "max_tokens",
            "Max tokens",
            p.max_tokens,
            Kind::Int {
                min: -1,
                max: 10_000_000,
            },
            "Maximum tokens per reply (-1 = until the model stops).",
        ),
        Field::new(
            "seed",
            "Seed",
            p.seed,
            Kind::Int {
                min: -1,
                max: i64::from(u32::MAX),
            },
            "RNG seed for reproducible output (-1 = random).",
        ),
        Field::new(
            "ctx_size",
            "Context size",
            p.ctx_size,
            Kind::Int {
                min: 0,
                max: 10_000_000,
            },
            "Context window in tokens. 0 = model default, capped at 8192. [reload]",
        ),
        Field::new(
            "gpu_layers",
            "GPU layers",
            p.gpu_layers,
            Kind::Int {
                min: -1,
                max: 100_000,
            },
            "Layers on the GPU: -1 = automatic, 0 = CPU only. Needs a GPU build or Ollama. [reload]",
        ),
        Field::new(
            "threads",
            "CPU threads",
            p.threads,
            Kind::Int { min: 0, max: 4096 },
            "CPU threads for inference (0 = automatic). [reload]",
        ),
        Field::new(
            "thinking",
            "Thinking",
            &p.thinking,
            Kind::Choice(thinking_choices()),
            "How much a thinking model reasons before answering. Levels the model doesn't have use the nearest it has. Ollama: only off.",
        ),
        Field::new(
            "kv_cache",
            "KV cache",
            &p.kv_cache,
            Kind::Choice(
                crate::config::KV_CACHE_TYPES
                    .iter()
                    .map(|t| (t.to_string(), kv_cache_label(t).to_string()))
                    .collect(),
            ),
            "Memory format of the context. q8_0 halves its memory, nearly lossless; q4_0 quarters it. GGUF only. [reload]",
        ),
        Field::new(
            "mmproj",
            "Vision projector",
            &p.mmproj,
            Kind::Text,
            "The mmproj GGUF file that lets the model see images. Empty = look for one next to the model; none = no images. GGUF only. [reload]",
        ),
    ]
}

fn thinking_choices() -> Vec<(String, String)> {
    let mut v = vec![(String::new(), "model default".to_string())];
    v.extend(
        crate::config::THINKING_LEVELS
            .iter()
            .map(|l| (l.to_string(), l.to_string())),
    );
    v
}

fn kv_cache_label(t: &str) -> &'static str {
    match t {
        "q8_0" => "q8_0 (half the memory)",
        "q4_0" => "q4_0 (a quarter)",
        _ => "f16 (full quality)",
    }
}

pub fn params_from(f: &Form) -> ModelParams {
    ModelParams {
        nickname: clean_nick(f.get("nickname")),
        system_prompt: f.get("system_prompt").to_string(),
        temperature: f.float("temperature"),
        top_p: f.float("top_p"),
        top_k: f.int("top_k"),
        min_p: f.float("min_p"),
        repeat_penalty: f.float("repeat_penalty"),
        max_tokens: f.int("max_tokens"),
        seed: f.int("seed"),
        ctx_size: f.int("ctx_size"),
        gpu_layers: f.int("gpu_layers"),
        threads: f.int("threads"),
        thinking: f.get("thinking").to_string(),
        kv_cache: f.get("kv_cache").to_string(),
        mmproj: f.get("mmproj").trim().to_string(),
        bytes_per_token: 0.0,
        reply_room: 0,
        room_cap: 0,
        image_tokens: 0,
    }
}

/// Nicknames are single IRC-style words of at most 32 characters.
pub fn clean_nick(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join("_")
        .chars()
        .filter(|c| !c.is_control())
        .take(32)
        .collect()
}

/// Choices for the GPU setting: automatic, CPU only, and each GPU found.
fn gpu_choices(current: &str, gpus: &[GpuInfo]) -> Vec<(String, String)> {
    let gb = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let mut v = vec![
        (
            "auto".to_string(),
            if gpus.len() > 1 {
                "Automatic (all GPUs, fit to memory)"
            } else {
                "Automatic (fit to memory)"
            }
            .to_string(),
        ),
        ("cpu".to_string(), "CPU only".to_string()),
    ];
    for g in gpus {
        v.push((
            g.name.clone(),
            format!(
                "{} — {:.1} of {:.1} GB free",
                g.name,
                gb(g.free),
                gb(g.total)
            ),
        ));
    }
    if !v.iter().any(|(k, _)| k == current) {
        v.push((current.to_string(), format!("{current} (not found)")));
    }
    v
}

/// `locked`: a model is loaded, so the GPU can't be changed now.
pub fn settings_fields(s: &ServerSettings, gpus: &[GpuInfo], locked: bool) -> Vec<Field> {
    let mut gpu = Field::new(
        "gpu",
        "GPU",
        &s.gpu,
        Kind::Choice(gpu_choices(&s.gpu, gpus)),
        "Where GGUF models run. Automatic fits each model into free GPU memory (rest on CPU).",
    );
    if locked {
        gpu = gpu.lock(
            "Unload the model first (/unload) — the GPU can't change while a model is loaded",
        );
    }
    let mut fields = vec![
        Field::new(
            "nick",
            "Your nick",
            &s.nick,
            Kind::Text,
            "Name shown for your messages.",
        ),
        gpu,
        Field::new(
            "theme",
            "Colour theme",
            &s.theme,
            Kind::Choice(
                crate::theme::NAMES
                    .iter()
                    .map(|n| (n.to_string(), n.to_string()))
                    .collect(),
            ),
            "←/→ or Enter to change; the preview is live. entropy is the default red and black; the bright themes use the Entropy_OS style guide's colours; system follows the desktop.",
        ),
        Field::new(
            "startup_timeout_secs",
            "Load timeout (s)",
            s.startup_timeout_secs,
            Kind::Int {
                min: 5,
                max: 86_400,
            },
            "How long to wait for an Ollama model to load (built-in GGUF loading has no limit).",
        ),
        Field::new(
            "ollama_url",
            "Ollama URL",
            &s.ollama_url,
            Kind::Text,
            "Your Ollama server, if you run one (plain http). It is used as-is and never stopped.",
        ),
        Field::new(
            "ollama_autostart",
            "Auto-start Ollama",
            s.ollama_autostart,
            Kind::Bool,
            "If no server is running at the URL, start a private one on a free port and stop it on exit.",
        ),
        Field::new(
            "ollama_bin",
            "Ollama program",
            &s.ollama_bin,
            Kind::Text,
            "The ollama executable used for auto-start (a name on $PATH or a full path).",
        ),
        Field::new(
            "ollama_keep_alive",
            "Ollama keep-alive",
            &s.ollama_keep_alive,
            Kind::Text,
            "How long Ollama keeps the model in memory while idle, e.g. 30m, 2h, -1 (forever).",
        ),
        Field::new(
            "mouse",
            "Mouse support",
            s.mouse,
            Kind::Bool,
            "Click, scroll, drag to highlight and copy. Off = use your terminal's own selection.",
        ),
        Field::new(
            "copy_on_select",
            "Copy on select",
            s.copy_on_select,
            Kind::Bool,
            "On: highlighting text copies it at once. Off: highlight, then Ctrl+C or right-click → Copy.",
        ),
        Field::new(
            "context_mode",
            "When a chat is full",
            &s.context_mode,
            Kind::Choice(
                crate::config::CONTEXT_MODES
                    .iter()
                    .map(|m| (m.to_string(), context_mode_label(m).to_string()))
                    .collect(),
            ),
            "Trim leaves the oldest messages out. Summarise has the model summarise them first (takes a moment).",
        ),
        Field::new(
            "summarise_at",
            "Summarise at (%)",
            s.summarise_at,
            Kind::Int { min: 50, max: 95 },
            "With Summarise: how much of the context window the chat may fill before older messages are summarised. The rest is kept for the reply.",
        ),
        Field::new(
            "images",
            "Images in the chat",
            &s.images,
            Kind::Choice(
                crate::pictures::MODES
                    .iter()
                    .map(|m| (m.to_string(), crate::pictures::mode_label(m).to_string()))
                    .collect(),
            ),
            "Pictures: real images in Ghostty, kitty, WezTerm, foot and other terminals that can draw them, block previews elsewhere. Click a picture to open it. /images says what this terminal does.",
        ),
    ];
    if cfg!(feature = "agent") {
        fields.push(Field::new(
            "agent_panel",
            "Agent panel",
            &s.agent_panel,
            Kind::Choice(
                crate::config::AGENT_PANELS
                    .iter()
                    .map(|p| (p.to_string(), agent_panel_label(p).to_string()))
                    .collect(),
            ),
            "Where agent chats show their workspace, context use and changes. Ctrl+T hides or shows it.",
        ));
        fields.push(Field::new(
            "search_url",
            "Search page",
            &s.search_url,
            Kind::Text,
            "Opened in your browser by /search, with {} as the search terms. chat_killer never goes online.",
        ));
    }
    fields
}

fn context_mode_label(m: &str) -> &'static str {
    match m {
        "summarise" => "summarise older messages",
        _ => "trim (leave out the oldest)",
    }
}

fn agent_panel_label(p: &str) -> &'static str {
    match p {
        "right" => "right of the chat",
        "stacked" => "under the sessions",
        "bottom" => "below the chat",
        _ => "automatic (right if wide, else below)",
    }
}

pub fn settings_from(f: &Form) -> ServerSettings {
    ServerSettings {
        nick: {
            let n = f.get("nick").trim();
            if n.is_empty() {
                "you".into()
            } else {
                n.replace(char::is_whitespace, "_")
            }
        },
        theme: f.get("theme").to_string(),
        gpu: f.get("gpu").to_string(),
        startup_timeout_secs: f.int("startup_timeout_secs").max(5) as u64,
        ollama_url: f.get("ollama_url").trim().to_string(),
        ollama_keep_alive: f.get("ollama_keep_alive").trim().to_string(),
        ollama_autostart: f.bool("ollama_autostart"),
        ollama_bin: {
            let b = f.get("ollama_bin").trim();
            if b.is_empty() {
                "ollama".into()
            } else {
                b.to_string()
            }
        },
        mouse: f.bool("mouse"),
        copy_on_select: f.bool("copy_on_select"),
        agent_panel: match f.get("agent_panel") {
            "" => "auto".into(),
            p => p.to_string(),
        },
        search_url: match f.get("search_url").trim() {
            "" => crate::config::SEARCH_URL.into(),
            u => u.to_string(),
        },
        context_mode: match f.get("context_mode") {
            "summarise" => "summarise".into(),
            _ => "trim".into(),
        },
        summarise_at: (f.int("summarise_at").clamp(50, 95)) as u64,
        images: match f.get("images") {
            m @ ("blocks" | "off") => m.into(),
            _ => "auto".into(),
        },
    }
}
