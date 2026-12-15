//! Model backends.
//!
//! * GGUF files run on the built-in llama.cpp engine (see `engine.rs`), inside
//!   this process. Nothing else needs to be installed for them.
//! * Ollama models are pulled, loaded and chatted with through Ollama's REST
//!   API. An Ollama server that is already running is used as-is and never
//!   stopped. If none is running and auto-start is on, chat_killer starts a
//!   private `ollama serve` on a free local port and stops it on exit, so it
//!   can't clash with an Ollama service you start yourself.
//!
//! All I/O happens on worker threads which report back through an `mpsc`
//! channel, so the UI never blocks. Exactly one model is active at a time:
//! every `load` first unloads whatever was loaded before.

use crate::config::{ModelParams, ServerSettings};
use crate::engine::{DevicePref, Engine, GenOpts, GpuInfo, Placement, check_gguf};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "lowercase")]
pub enum ModelSource {
    Gguf(PathBuf),
    Ollama(String),
}

impl ModelSource {
    pub fn key(&self) -> String {
        match self {
            ModelSource::Gguf(p) => format!("gguf:{}", p.display()),
            ModelSource::Ollama(n) => format!("ollama:{n}"),
        }
    }

    pub fn name(&self) -> String {
        match self {
            ModelSource::Gguf(p) => p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.display().to_string()),
            ModelSource::Ollama(n) => n.clone(),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            ModelSource::Gguf(_) => "gguf",
            ModelSource::Ollama(_) => "ollama",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChatMsg {
    pub role: &'static str,
    pub content: String,
    /// Image files shown to the model with this message, in order.
    pub images: Vec<std::path::PathBuf>,
}

#[derive(Clone, Debug)]
pub struct OllamaModel {
    pub name: String,
    pub size: u64,
    pub details: String,
}

#[derive(Debug)]
pub enum BackendEvent {
    /// GPUs found by the built-in engine at startup.
    Devices(Vec<GpuInfo>),
    LoadReady {
        load_id: u64,
        /// Where the model runs, e.g. "CPU" or "GPU: Radeon RX 7600 (Vulkan)".
        device: String,
        /// Whether it can see images.
        vision: crate::engine::Vision,
    },
    LoadFailed {
        load_id: u64,
        error: String,
    },
    Token {
        gen_id: u64,
        text: String,
    },
    GenDone {
        gen_id: u64,
        error: Option<String>,
    },
    /// The request's prompt came to this many tokens (built-in engine;
    /// sent before generating, also when the prompt doesn't fit).
    PromptTokens {
        gen_id: u64,
        tokens: u64,
        /// How many of them are images.
        media: u64,
    },
    /// The context window filled up while the reply was being written
    /// (`reply_tokens` so far, thinking included). Sent before the GenDone
    /// with the error; the engine keeps the reply so that a request with
    /// `GenOpts::resume` set to this `gen_id` can carry it on.
    ContextFull {
        gen_id: u64,
        reply_tokens: u64,
    },
    /// How much of the context window the conversation fills: `used`
    /// tokens of `size` (0 = size unknown).
    Usage {
        gen_id: u64,
        used: u64,
        size: u64,
    },
    OllamaModels(Result<Vec<OllamaModel>, String>),
    PullProgress {
        status: String,
        completed: u64,
        total: u64,
    },
    PullDone {
        model: String,
        result: Result<(), String>,
    },
}

// ---------------------------------------------------------------- HTTP helpers

type Response = ureq::http::Response<ureq::Body>;

fn agent(global_timeout: Option<Duration>) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(5)))
            .timeout_global(global_timeout)
            .build(),
    )
}

fn error_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Object(o) => o
            .get("message")
            .and_then(|m| m.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| v.to_string()),
        other => other.to_string(),
    }
}

fn extract_error(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(body)
        && let Some(e) = v.get("error")
    {
        return error_text(e);
    }
    let t = body.trim();
    if t.is_empty() {
        "(empty response)".into()
    } else {
        crate::util::truncate(t, 300)
    }
}

fn check(url: &str, res: Result<Response, ureq::Error>) -> Result<Response, String> {
    let mut resp = res.map_err(|e| format!("cannot reach {url}: {e}"))?;
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    Err(format!(
        "HTTP {} from {url}: {}",
        status.as_u16(),
        extract_error(&body)
    ))
}

fn post_json(agent: &ureq::Agent, url: &str, body: &Value) -> Result<Response, String> {
    let res = agent
        .post(url)
        .header("Content-Type", "application/json")
        .send(body.to_string());
    check(url, res)
}

fn get(agent: &ureq::Agent, url: &str) -> Result<Response, String> {
    check(url, agent.get(url).call())
}

fn configured_ollama(s: &ServerSettings) -> String {
    let u = s.ollama_url.trim().trim_end_matches('/');
    if u.contains("://") {
        u.to_string()
    } else {
        format!("http://{u}")
    }
}

fn ollama_options(p: &ModelParams) -> Value {
    let mut o = json!({
        "temperature": p.temperature,
        "top_p": p.top_p,
        "top_k": p.top_k,
        "min_p": p.min_p,
        "repeat_penalty": p.repeat_penalty,
    });
    if p.ctx_size > 0 {
        o["num_ctx"] = json!(p.ctx_size);
    }
    if p.max_tokens >= 0 {
        o["num_predict"] = json!(p.max_tokens);
    }
    if p.seed >= 0 {
        o["seed"] = json!(p.seed);
    }
    if p.gpu_layers >= 0 {
        o["num_gpu"] = json!(p.gpu_layers);
    }
    if p.threads > 0 {
        o["num_thread"] = json!(p.threads);
    }
    o
}

/// Last few non-empty lines of a log file, for error messages.
fn log_tail(path: &Path, lines: usize) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(16 * 1024)));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let tail: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    tail[tail.len().saturating_sub(lines)..].join(" | ")
}

/// A private `ollama serve` started by chat_killer (only when no Ollama
/// server was already running).
#[derive(Default)]
struct OllamaManager {
    child: Option<Child>,
    url: Option<String>,
}

type SharedOllama = Arc<Mutex<OllamaManager>>;

fn lock(m: &SharedOllama) -> MutexGuard<'_, OllamaManager> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn ollama_alive(base: &str) -> bool {
    agent(Some(Duration::from_secs(2)))
        .get(&format!("{base}/api/version"))
        .call()
        .is_ok_and(|r| r.status().is_success())
}

fn free_port() -> Result<u16, String> {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .map_err(|e| format!("no free local port for Ollama: {e}"))
}

/// URL of the Ollama server to use, without starting one.
fn current_ollama(mgr: &SharedOllama, s: &ServerSettings) -> String {
    let mut m = lock(mgr);
    if let Some(url) = m.url.clone() {
        if m.child
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
        {
            return url;
        }
        m.child = None;
        m.url = None;
    }
    configured_ollama(s)
}

/// URL of the Ollama server to use, starting a private one if needed.
fn resolve_ollama(mgr: &SharedOllama, s: &ServerSettings, log: &Path) -> Result<String, String> {
    let mut m = lock(mgr);
    if let Some(url) = m.url.clone() {
        if m.child
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
        {
            return Ok(url);
        }
        m.child = None;
        m.url = None;
    }
    let base = configured_ollama(s);
    if ollama_alive(&base) {
        return Ok(base);
    }
    if !s.ollama_autostart {
        return Err(format!(
            "no Ollama server is running at {base} — start Ollama, or turn on Auto-start Ollama in Settings (F2)"
        ));
    }
    let port = free_port()?;
    let url = format!("http://127.0.0.1:{port}");
    let out = File::create(log).map_err(|e| format!("cannot create {}: {e}", log.display()))?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    let mut child = Command::new(&s.ollama_bin)
        .arg("serve")
        .env("OLLAMA_HOST", format!("127.0.0.1:{port}"))
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!(
                    "no Ollama server is running at {base}, and Ollama is not installed ('{}' not found)",
                    s.ollama_bin
                )
            } else {
                format!("could not start '{} serve': {e}", s.ollama_bin)
            }
        })?;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(30) {
        if ollama_alive(&url) {
            m.child = Some(child);
            m.url = Some(url.clone());
            return Ok(url);
        }
        if let Ok(Some(status)) = child.try_wait() {
            let tail = log_tail(log, 2);
            return Err(format!(
                "'{} serve' exited ({status}): {tail}",
                s.ollama_bin
            ));
        }
        thread::sleep(Duration::from_millis(200));
    }
    stop_child(&mut child);
    Err("the private Ollama server did not start within 30s (see ollama.log)".into())
}

/// Ask a process to exit cleanly (so Ollama stops its model runners), then
/// force it after a grace period.
fn stop_child(child: &mut Child) {
    #[cfg(unix)]
    {
        // SAFETY: plain kill(2) on a child we spawned and still own.
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(3) {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

// ---------------------------------------------------------------- Backend

/// One loaded (or loading) model.
#[derive(Clone, Debug)]
pub struct Slot {
    pub id: u64,
    pub source: ModelSource,
    pub state: SlotState,
    load_id: u64,
}

#[derive(Clone, Debug)]
pub enum SlotState {
    Loading {
        since: Instant,
    },
    /// `device` says where it runs ("CPU", "GPU: …"); empty for Ollama.
    Ready {
        device: String,
        vision: crate::engine::Vision,
    },
}

impl Slot {
    pub fn is_ready(&self) -> bool {
        matches!(self.state, SlotState::Ready { .. })
    }

    /// A loaded-looking slot, for drawing the interface in tests.
    #[cfg(test)]
    pub fn demo(id: u64, source: ModelSource, device: &str) -> Self {
        Self {
            id,
            source,
            state: SlotState::Ready {
                device: device.into(),
                vision: crate::engine::Vision::None,
            },
            load_id: 0,
        }
    }
}

/// Result of a load event, for the app to report.
pub struct LoadOutcome {
    pub source: ModelSource,
    pub since: Option<Instant>,
}

pub struct Backend {
    tx: Sender<BackendEvent>,
    /// Loaded models. Normally zero or one; a multiplayer chat keeps one per
    /// member.
    pub slots: Vec<Slot>,
    engine: Engine,
    ollama: SharedOllama,
    next_id: u64,
    gen_id: u64,
    gen_cancel: Option<Arc<AtomicBool>>,
    pull_cancel: Option<Arc<AtomicBool>>,
    engine_log: PathBuf,
    ollama_log: PathBuf,
}

impl Backend {
    /// Create the backend. This starts the built-in engine.
    pub fn new(tx: Sender<BackendEvent>, engine_log: PathBuf, ollama_log: PathBuf) -> Self {
        Self {
            engine: Engine::start(tx.clone()),
            tx,
            slots: Vec::new(),
            ollama: SharedOllama::default(),
            next_id: 0,
            gen_id: 0,
            gen_cancel: None,
            pull_cancel: None,
            engine_log,
            ollama_log,
        }
    }

    /// The model used by normal (single-model) chats: the only loaded one.
    pub fn current_source(&self) -> Option<&ModelSource> {
        self.slots.first().map(|s| &s.source)
    }

    pub fn slot(&self, src: &ModelSource) -> Option<&Slot> {
        self.slots.iter().find(|s| &s.source == src)
    }

    pub fn is_ready_src(&self, src: &ModelSource) -> bool {
        self.slot(src).is_some_and(Slot::is_ready)
    }

    /// True while any model is loaded or loading.
    pub fn any_active(&self) -> bool {
        !self.slots.is_empty()
    }

    pub fn is_pulling(&self) -> bool {
        self.pull_cancel.is_some()
    }

    pub fn log_path(&self) -> &Path {
        &self.engine_log
    }

    /// Describe which Ollama server is in use (for the model browser).
    pub fn ollama_label(&self, s: &ServerSettings) -> String {
        let m = lock(&self.ollama);
        match &m.url {
            Some(url) => format!("{url} (private server started by chat_killer)"),
            None => configured_ollama(s),
        }
    }

    /// Normal load: unload every model, then load `source`.
    pub fn load(
        &mut self,
        source: ModelSource,
        p: &ModelParams,
        s: &ServerSettings,
    ) -> Result<(), String> {
        self.unload(s);
        self.add(source, p, s, false)
    }

    /// Load `source` alongside the models already loaded (multiplayer).
    /// `spread` places it on the GPU with the most free memory.
    pub fn add(
        &mut self,
        source: ModelSource,
        p: &ModelParams,
        s: &ServerSettings,
        spread: bool,
    ) -> Result<(), String> {
        if self.slot(&source).is_some() {
            return Ok(());
        }
        self.next_id += 1;
        let id = self.next_id;
        let load_id = id;
        match &source {
            ModelSource::Gguf(path) => {
                if !path.is_file() {
                    return Err(format!("file not found: {}", path.display()));
                }
                check_gguf(path)?;
                let placement = Placement {
                    pref: DevicePref::parse(&s.gpu),
                    single_gpu: spread,
                };
                self.engine
                    .load(id, load_id, path.clone(), p.clone(), placement);
            }
            ModelSource::Ollama(name) => {
                let body = json!({
                    "model": name,
                    "prompt": "",
                    "stream": false,
                    "keep_alive": s.ollama_keep_alive,
                    "options": ollama_options(p),
                });
                let timeout = Duration::from_secs(s.startup_timeout_secs.max(5));
                let (mgr, settings, log, tx) = (
                    self.ollama.clone(),
                    s.clone(),
                    self.ollama_log.clone(),
                    self.tx.clone(),
                );
                thread::spawn(move || {
                    let res = resolve_ollama(&mgr, &settings, &log).and_then(|base| {
                        post_json(
                            &agent(Some(timeout)),
                            &format!("{base}/api/generate"),
                            &body,
                        )
                    });
                    let ev = match res {
                        Ok(_) => BackendEvent::LoadReady {
                            load_id,
                            device: String::new(),
                            vision: crate::engine::Vision::None,
                        },
                        Err(e) => BackendEvent::LoadFailed { load_id, error: e },
                    };
                    let _ = tx.send(ev);
                });
            }
        }
        self.slots.push(Slot {
            id,
            source,
            state: SlotState::Loading {
                since: Instant::now(),
            },
            load_id,
        });
        Ok(())
    }

    /// Apply a load event. Returns None for events about models that have
    /// since been unloaded.
    pub fn apply_load_event(&mut self, ev: &BackendEvent) -> Option<LoadOutcome> {
        let (BackendEvent::LoadReady { load_id, .. } | BackendEvent::LoadFailed { load_id, .. }) =
            ev
        else {
            return None;
        };
        let i = self.slots.iter().position(|s| s.load_id == *load_id)?;
        let since = match self.slots[i].state {
            SlotState::Loading { since } => Some(since),
            SlotState::Ready { .. } => None,
        };
        let source = self.slots[i].source.clone();
        match ev {
            BackendEvent::LoadReady { device, vision, .. } => {
                self.slots[i].state = SlotState::Ready {
                    device: device.clone(),
                    vision: vision.clone(),
                }
            }
            _ => {
                let slot = self.slots.remove(i);
                self.engine.unload(slot.id);
            }
        }
        Some(LoadOutcome { source, since })
    }

    pub fn engine_log_tail(&self) -> String {
        log_tail(&self.engine_log, 3)
    }

    /// Detect a private Ollama server that stopped while its models were in
    /// use. Returns a message if models were lost.
    pub fn poll_child(&mut self) -> Option<String> {
        let mut m = self.ollama.try_lock().ok()?;
        let status = m.child.as_mut()?.try_wait().ok()??;
        m.child = None;
        m.url = None;
        drop(m);
        let before = self.slots.len();
        self.slots
            .retain(|s| !matches!(s.source, ModelSource::Ollama(_)));
        if self.slots.len() != before {
            self.cancel_gen();
            let tail = log_tail(&self.ollama_log, 2);
            return Some(format!(
                "the private Ollama server stopped ({status}): {tail}"
            ));
        }
        None
    }

    /// Unload one model.
    pub fn remove(&mut self, src: &ModelSource, s: &ServerSettings) {
        let Some(i) = self.slots.iter().position(|sl| &sl.source == src) else {
            return;
        };
        let slot = self.slots.remove(i);
        match slot.source {
            ModelSource::Gguf(_) => self.engine.unload(slot.id),
            ModelSource::Ollama(name) => {
                let (mgr, settings) = (self.ollama.clone(), s.clone());
                thread::spawn(move || {
                    ollama_evict(
                        &current_ollama(&mgr, &settings),
                        &name,
                        Duration::from_secs(10),
                    )
                });
            }
        }
    }

    /// Unload every model.
    pub fn unload(&mut self, s: &ServerSettings) {
        self.cancel_gen();
        let all: Vec<ModelSource> = self.slots.iter().map(|sl| sl.source.clone()).collect();
        for src in all {
            self.remove(&src, s);
        }
    }

    /// Synchronous shutdown for application exit: frees every model and
    /// stops any private Ollama server chat_killer started.
    pub fn shutdown(&mut self, s: &ServerSettings) {
        self.cancel_gen();
        if let Some(c) = self.pull_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
        let mut m = lock(&self.ollama);
        if let Some(mut child) = m.child.take() {
            stop_child(&mut child);
        } else {
            // Someone else's Ollama server: just evict our models from it.
            for sl in &self.slots {
                if let ModelSource::Ollama(name) = &sl.source {
                    ollama_evict(&configured_ollama(s), name, Duration::from_secs(2));
                }
            }
        }
        m.url = None;
        drop(m);
        self.slots.clear();
        self.engine.shutdown();
    }

    pub fn cancel_gen(&mut self) {
        if let Some(c) = self.gen_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
    }

    pub fn gen_finished(&mut self, gen_id: u64) {
        if gen_id == self.gen_id {
            self.gen_cancel = None;
        }
    }

    /// Start streaming a reply from `src`. Returns the generation id.
    pub fn chat(
        &mut self,
        src: &ModelSource,
        msgs: Vec<ChatMsg>,
        p: &ModelParams,
        s: &ServerSettings,
        opts: GenOpts,
    ) -> Result<u64, String> {
        let slot = match self.slot(src) {
            Some(sl) if sl.is_ready() => sl.clone(),
            Some(_) => return Err(format!("{} is still loading", src.name())),
            None => return Err(format!("{} is not loaded", src.name())),
        };
        self.cancel_gen();
        self.gen_id += 1;
        let gen_id = self.gen_id;
        let cancel = Arc::new(AtomicBool::new(false));
        self.gen_cancel = Some(cancel.clone());

        match &slot.source {
            ModelSource::Gguf(_) => {
                self.engine
                    .generate(slot.id, gen_id, msgs, p.clone(), cancel, opts)
            }
            ModelSource::Ollama(name) => {
                let messages: Vec<Value> = msgs
                    .iter()
                    .map(|m| {
                        let mut v = json!({"role": m.role, "content": m.content});
                        // Ollama takes images as base64, with models that see them.
                        let images: Vec<String> = m
                            .images
                            .iter()
                            .filter_map(|f| std::fs::read(f).ok())
                            .filter(|d| crate::util::image_kind(d).is_some())
                            .map(|d| crate::util::base64(&d))
                            .collect();
                        if !images.is_empty() {
                            v["images"] = json!(images);
                        }
                        v
                    })
                    .collect();
                let mut options = ollama_options(p);
                // Ollama can't take our grammar, but it can stop at a tool call's end.
                if !opts.stop.is_empty() {
                    options["stop"] = json!(opts.stop);
                }
                let mut body = json!({
                    "model": name,
                    "messages": messages,
                    "stream": true,
                    "keep_alive": s.ollama_keep_alive,
                    "options": options,
                });
                // Ollama's levels exist for few models; only "off" is passed.
                if p.thinking == "off" {
                    body["think"] = json!(false);
                }
                let (mgr, settings, tx) = (self.ollama.clone(), s.clone(), self.tx.clone());
                let ctx_size = p.ctx_size.max(0) as u64;
                thread::spawn(move || {
                    let url = format!("{}/api/chat", current_ollama(&mgr, &settings));
                    let result = stream_chat(&url, &body, gen_id, ctx_size, &cancel, &tx);
                    let error = if cancel.load(Ordering::Relaxed) {
                        None
                    } else {
                        result.err()
                    };
                    let _ = tx.send(BackendEvent::GenDone { gen_id, error });
                });
            }
        }
        Ok(gen_id)
    }

    pub fn list_ollama(&self, s: &ServerSettings) {
        let (mgr, settings, log, tx) = (
            self.ollama.clone(),
            s.clone(),
            self.ollama_log.clone(),
            self.tx.clone(),
        );
        thread::spawn(move || {
            let res = (|| {
                let base = resolve_ollama(&mgr, &settings, &log)?;
                let mut resp = get(
                    &agent(Some(Duration::from_secs(10))),
                    &format!("{base}/api/tags"),
                )?;
                let text = resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| e.to_string())?;
                let v: Value =
                    serde_json::from_str(&text).map_err(|e| format!("bad response: {e}"))?;
                let mut models: Vec<OllamaModel> = v["models"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|m| {
                                let name = m["name"]
                                    .as_str()
                                    .or_else(|| m["model"].as_str())?
                                    .to_string();
                                let d = &m["details"];
                                let details = [
                                    d["parameter_size"].as_str(),
                                    d["quantization_level"].as_str(),
                                ]
                                .into_iter()
                                .flatten()
                                .collect::<Vec<_>>()
                                .join(" ");
                                Some(OllamaModel {
                                    name,
                                    size: m["size"].as_u64().unwrap_or(0),
                                    details,
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                models.sort_by(|a, b| a.name.cmp(&b.name));
                Ok(models)
            })();
            let _ = tx.send(BackendEvent::OllamaModels(res));
        });
    }

    pub fn pull_ollama(&mut self, model: String, s: &ServerSettings) -> Result<(), String> {
        if self.pull_cancel.is_some() {
            return Err("a pull is already in progress".into());
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.pull_cancel = Some(cancel.clone());
        let (mgr, settings, log, tx) = (
            self.ollama.clone(),
            s.clone(),
            self.ollama_log.clone(),
            self.tx.clone(),
        );
        thread::spawn(move || {
            let result = (|| {
                let base = resolve_ollama(&mgr, &settings, &log)?;
                let resp = post_json(
                    &agent(None),
                    &format!("{base}/api/pull"),
                    &json!({"model": model, "stream": true}),
                )?;
                let reader = BufReader::new(resp.into_body().into_reader());
                let mut last_sent = Instant::now() - Duration::from_secs(1);
                let mut last_status = String::new();
                for line in reader.lines() {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("cancelled".to_string());
                    }
                    let line = line.map_err(|e| format!("connection lost: {e}"))?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let v: Value =
                        serde_json::from_str(&line).map_err(|e| format!("bad response: {e}"))?;
                    if let Some(e) = v.get("error") {
                        return Err(error_text(e));
                    }
                    let status = v["status"].as_str().unwrap_or("").to_string();
                    if status != last_status || last_sent.elapsed() > Duration::from_millis(150) {
                        last_sent = Instant::now();
                        last_status.clone_from(&status);
                        let _ = tx.send(BackendEvent::PullProgress {
                            status,
                            completed: v["completed"].as_u64().unwrap_or(0),
                            total: v["total"].as_u64().unwrap_or(0),
                        });
                    }
                }
                if last_status != "success" {
                    return Err(format!(
                        "pull ended unexpectedly (last status: {last_status})"
                    ));
                }
                Ok(())
            })();
            let _ = tx.send(BackendEvent::PullDone { model, result });
        });
        Ok(())
    }

    pub fn cancel_pull(&mut self) {
        if let Some(c) = &self.pull_cancel {
            c.store(true, Ordering::Relaxed);
        }
    }

    pub fn pull_finished(&mut self) {
        self.pull_cancel = None;
    }
}

fn ollama_evict(base: &str, name: &str, timeout: Duration) {
    let _ = post_json(
        &agent(Some(timeout)),
        &format!("{base}/api/generate"),
        &json!({"model": name, "keep_alive": 0}),
    );
}

fn stream_chat(
    url: &str,
    body: &Value,
    gen_id: u64,
    ctx_size: u64,
    cancel: &AtomicBool,
    tx: &Sender<BackendEvent>,
) -> Result<(), String> {
    let resp = post_json(&agent(None), url, body)?;
    let reader = BufReader::new(resp.into_body().into_reader());
    for line in reader.lines() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(()); // dropping the reader closes the connection and stops generation
        }
        let line = line.map_err(|e| format!("connection lost: {e}"))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).map_err(|e| format!("bad stream chunk: {e}"))?;
        if let Some(e) = v.get("error") {
            return Err(error_text(e));
        }
        if let Some(t) = v["message"]["content"].as_str().filter(|t| !t.is_empty())
            && tx
                .send(BackendEvent::Token {
                    gen_id,
                    text: t.to_string(),
                })
                .is_err()
        {
            return Ok(());
        }
        if v["done"].as_bool() == Some(true) {
            let count = |k: &str| v[k].as_u64().unwrap_or(0);
            let used = count("prompt_eval_count") + count("eval_count");
            if used > 0 {
                let _ = tx.send(BackendEvent::Usage {
                    gen_id,
                    used,
                    size: ctx_size,
                });
            }
            break;
        }
    }
    Ok(())
}
