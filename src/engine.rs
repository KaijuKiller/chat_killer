//! The built-in model engine: llama.cpp running inside chat_killer.
//!
//! Each loaded model gets its own worker thread, which owns the model and its
//! context and handles that model's replies. Normally exactly one model is
//! loaded; a multiplayer chat keeps one worker per member. When a model is
//! unloaded, the next load waits until its memory has really been freed.
//!
//! Models are loaded "fit to memory": with GPU layers on automatic, llama.cpp
//! works out how many layers fit in free GPU memory and keeps the rest on the
//! CPU. If GPU memory still runs out, the model is reloaded on the CPU.
//!
//! The tokens already processed for the previous reply are kept in the KV
//! cache, so a follow-up message only needs to process the new part.
//!
//! A model with a vision projector (an "mmproj" GGUF file) also sees the
//! images attached to messages, through llama.cpp's multimodal library. An
//! image takes up a run of cells in the KV cache, kept like the text tokens.

use crate::backend::{BackendEvent, ChatMsg};
use crate::config::ModelParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::mtmd::{
    MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunkType, MtmdInputChunks, MtmdInputText,
    mtmd_default_marker,
};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::vocab::LlamaVocab;
use std::collections::HashMap;
use std::ffi::CString;
use std::io::Read;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

/// Context size used when the user asks for the model default (0). Many
/// models advertise 128k+ tokens, which would need a huge amount of memory.
pub const DEFAULT_CTX_CAP: u32 = 8192;
const BATCH: u32 = 512;
/// Repeat-penalty window, in tokens.
const PENALTY_LAST_N: i32 = 64;
/// GPU memory left free when fitting a model (for the display, other apps).
/// Override with CHAT_KILLER_GPU_RESERVE_MB.
fn fit_margin() -> usize {
    std::env::var("CHAT_KILLER_GPU_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mb| mb * 1024 * 1024)
        .unwrap_or(1024 * 1024 * 1024)
}

/// Which device(s) a model may use. Stored in settings as "auto", "cpu", or
/// the GPU's name as llama.cpp reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DevicePref {
    Auto,
    Cpu,
    Gpu(String),
}

impl DevicePref {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "" | "auto" => DevicePref::Auto,
            "cpu" => DevicePref::Cpu,
            name => DevicePref::Gpu(name.to_string()),
        }
    }
}

/// A GPU llama.cpp can use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    pub index: usize,
    /// The GPU's name; identical cards get " #2", " #3"… so each is unique.
    pub name: String,
    pub backend: String,
    pub total: usize,
    pub free: usize,
}

/// Where a load should go.
#[derive(Clone, Debug)]
pub struct Placement {
    pub pref: DevicePref,
    /// With `Auto`: put the model on the single GPU with the most free memory
    /// if it fits there (used for multiplayer, so members spread across GPUs).
    pub single_gpu: bool,
}

/// Extra options for one reply (used by agent chats).
#[derive(Clone, Debug, Default)]
pub struct GenOpts {
    /// GBNF grammar the output must follow.
    pub grammar: Option<String>,
    /// With a grammar: only enforce it once this text appears ("lazy"),
    /// e.g. "<tool_call>". None enforces it from the first token.
    pub trigger: Option<String>,
    /// Stop as soon as the reply contains one of these.
    pub stop: Vec<String>,
    /// Show special tokens (e.g. <tool_call>) as text instead of hiding them.
    pub special: bool,
    /// Show every token as generated: no thinking or format tokens hidden,
    /// no end-of-turn markers (for a forced tool call; a lazy one counts as
    /// raw from its trigger on).
    pub raw: bool,
    /// Carry on the reply of this earlier request, which filled the context
    /// window (see `BackendEvent::ContextFull`), after a shorter version of
    /// the same conversation.
    pub resume: Option<u64>,
}

/// A reply cut off by a full context window, kept to be carried on.
struct Resume {
    gen_id: u64,
    /// The tokens written so far (after the prompt).
    tokens: Vec<LlamaToken>,
    /// Whether it was in the middle of thinking.
    thinking: bool,
    /// The text shown so far, and the half-done pieces of the output.
    reply: String,
    text: Utf8Stream,
    turn_end: TurnEnd,
    produced: usize,
}

/// One entry of the prompt as it sits in the KV cache: a text token, or a
/// whole image (which fills `n_tokens` cells and moves the position on by
/// `n_pos`; the two differ for models with M-RoPE such as Qwen-VL).
#[derive(Clone, Debug)]
enum Unit {
    Tok(LlamaToken),
    Media {
        /// The image's content hash (two images are the same if it matches).
        id: String,
        n_tokens: usize,
        n_pos: i32,
        /// Where it is in this request's chunks (not part of its identity).
        chunk: usize,
    },
}

impl PartialEq for Unit {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Unit::Tok(a), Unit::Tok(b)) => a == b,
            (
                Unit::Media {
                    id: a,
                    n_tokens: na,
                    n_pos: pa,
                    ..
                },
                Unit::Media {
                    id: b,
                    n_tokens: nb,
                    n_pos: pb,
                    ..
                },
            ) => a == b && na == nb && pa == pb,
            _ => false,
        }
    }
}

impl Unit {
    fn cells(&self) -> usize {
        match self {
            Unit::Tok(_) => 1,
            Unit::Media { n_tokens, .. } => *n_tokens,
        }
    }
    fn positions(&self) -> i32 {
        match self {
            Unit::Tok(_) => 1,
            Unit::Media { n_pos, .. } => *n_pos,
        }
    }
}

/// KV cache cells taken by these units.
fn cells(units: &[Unit]) -> usize {
    units.iter().map(Unit::cells).sum()
}

/// The position after these units.
fn positions(units: &[Unit]) -> i32 {
    units.iter().map(Unit::positions).sum()
}

/// The text tokens among these units.
fn text_tokens(units: &[Unit]) -> Vec<LlamaToken> {
    units
        .iter()
        .filter_map(|u| match u {
            Unit::Tok(t) => Some(*t),
            Unit::Media { .. } => None,
        })
        .collect()
}

#[allow(clippy::large_enum_variant)] // one command per reply; size is irrelevant
enum WorkerCmd {
    Generate {
        gen_id: u64,
        messages: Vec<ChatMsg>,
        params: ModelParams,
        cancel: Arc<AtomicBool>,
        opts: GenOpts,
    },
    Shutdown,
}

struct Worker {
    tx: Sender<WorkerCmd>,
    handle: JoinHandle<()>,
}

/// Manages one worker thread per loaded model.
pub struct Engine {
    events: Sender<BackendEvent>,
    workers: HashMap<u64, Worker>,
    /// Workers that were told to unload and may still be freeing memory.
    retiring: Vec<JoinHandle<()>>,
}

static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();
/// llama.cpp's memory fitting isn't thread safe, and loads should see each
/// other's memory use, so loading is done one model at a time.
static LOAD_LOCK: Mutex<()> = Mutex::new(());
/// How many of our models sit wholly on each GPU (by device index), so
/// multiplayer members spread out one per GPU.
static GPU_USE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn gpu_use(index: usize) -> usize {
    let u = GPU_USE.lock().unwrap_or_else(|e| e.into_inner());
    u.iter().find(|(i, _)| *i == index).map_or(0, |(_, n)| *n)
}

fn gpu_use_add(index: usize, delta: isize) {
    let mut u = GPU_USE.lock().unwrap_or_else(|e| e.into_inner());
    match u.iter_mut().find(|(i, _)| *i == index) {
        Some((_, n)) => *n = (*n as isize + delta).max(0) as usize,
        None if delta > 0 => u.push((index, delta as usize)),
        None => {}
    }
}

fn backend() -> Result<&'static LlamaBackend, String> {
    BACKEND
        .get_or_init(|| {
            let b = init_backend();
            // On Unix, stderr is redirected to engine.log (see main.rs);
            // elsewhere llama.cpp's messages are silenced.
            #[cfg(not(unix))]
            let b = b.map(|mut b| {
                b.void_logs();
                b
            });
            b
        })
        .as_ref()
        .map_err(|e| format!("the llama.cpp engine failed to start: {e}"))
}

/// Whether the start-up check for GPUs has finished.
static INIT_DONE: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// Wait (at most `limit`) for the start-up check for GPUs to finish. The
/// program must not exit while it runs: llama.cpp's device list would be
/// torn down under it.
pub fn wait_init(limit: std::time::Duration) {
    let (lock, cvar) = &INIT_DONE;
    let Ok(done) = lock.lock() else {
        return;
    };
    let _ = cvar.wait_timeout_while(done, limit, |d| !*d);
}

impl Engine {
    /// Start the engine: initialise llama.cpp in the background and report
    /// the GPUs it finds.
    pub fn start(events: Sender<BackendEvent>) -> Self {
        let ev = events.clone();
        let _ = thread::Builder::new()
            .name("engine-init".into())
            .spawn(move || {
                let gpus = if backend().is_ok() {
                    list_gpus()
                } else {
                    Vec::new()
                };
                let _ = ev.send(BackendEvent::Devices(gpus));
                let (lock, cvar) = &INIT_DONE;
                if let Ok(mut done) = lock.lock() {
                    *done = true;
                }
                cvar.notify_all();
            });
        Self {
            events,
            workers: HashMap::new(),
            retiring: Vec::new(),
        }
    }

    /// Load a model into `slot` (replacing whatever that slot held).
    pub fn load(
        &mut self,
        slot: u64,
        load_id: u64,
        path: PathBuf,
        params: ModelParams,
        placement: Placement,
    ) {
        self.unload(slot);
        // The new model only starts loading once unloaded models are freed.
        let wait: Vec<JoinHandle<()>> = std::mem::take(&mut self.retiring);
        let (tx, rx) = mpsc::channel();
        let ev = self.events.clone();
        let handle = thread::Builder::new()
            .name(format!("model-{slot}"))
            .spawn(move || {
                for h in wait {
                    let _ = h.join();
                }
                worker(rx, ev, load_id, path, params, placement);
            })
            .expect("cannot start a model thread");
        self.workers.insert(slot, Worker { tx, handle });
    }

    pub fn generate(
        &self,
        slot: u64,
        gen_id: u64,
        messages: Vec<ChatMsg>,
        params: ModelParams,
        cancel: Arc<AtomicBool>,
        opts: GenOpts,
    ) {
        let cmd = WorkerCmd::Generate {
            gen_id,
            messages,
            params,
            cancel,
            opts,
        };
        let sent = self
            .workers
            .get(&slot)
            .is_some_and(|w| w.tx.send(cmd).is_ok());
        if !sent {
            let error = Some("that model is not loaded".to_string());
            let _ = self.events.send(BackendEvent::GenDone { gen_id, error });
        }
    }

    /// Unload a slot's model. Its memory is freed in the background; the next
    /// load waits for that to finish.
    pub fn unload(&mut self, slot: u64) {
        self.retiring.retain(|h| !h.is_finished());
        if let Some(w) = self.workers.remove(&slot) {
            let _ = w.tx.send(WorkerCmd::Shutdown);
            self.retiring.push(w.handle);
        }
    }

    /// Unload everything and wait until all memory is freed.
    pub fn shutdown(&mut self) {
        let slots: Vec<u64> = self.workers.keys().copied().collect();
        for s in slots {
            self.unload(s);
        }
        for h in self.retiring.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Check that a file starts with the GGUF magic bytes. llama.cpp can abort
/// the whole process on some malformed files, so obvious junk is refused here.
pub fn check_gguf(path: &Path) -> Result<(), String> {
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)
        .map_err(|_| format!("{} is too small to be a GGUF model", path.display()))?;
    if &magic != b"GGUF" {
        return Err(format!("{} is not a GGUF model file", path.display()));
    }
    Ok(())
}

/// Folder holding the llama.cpp libraries in a prebuilt release: `lib/`
/// next to the real executable (overridable with CHAT_KILLER_LIB_DIR).
#[cfg(feature = "bundle")]
pub fn bundled_lib_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("CHAT_KILLER_LIB_DIR").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    Some(exe.parent()?.join("lib"))
}

/// Load the compute backends. In a prebuilt release this picks the best CPU
/// variant for this processor and adds Vulkan if a GPU driver is present.
fn init_backend() -> Result<LlamaBackend, String> {
    #[cfg(feature = "bundle")]
    {
        let dir = bundled_lib_dir().ok_or("cannot locate the program's lib folder")?;
        llama_cpp_2::llama_backend::load_backends_from_path(&dir);
        if llama_cpp_2::list_llama_ggml_backend_devices().is_empty() {
            return Err(format!(
                "no compute backend could be loaded from {} — the installation may be damaged",
                dir.display()
            ));
        }
    }
    LlamaBackend::init().map_err(|e| e.to_string())
}

/// The GPUs llama.cpp can use, with their current free memory.
pub fn list_gpus() -> Vec<GpuInfo> {
    let mut gpus = raw_gpus();
    let raw: Vec<String> = gpus.iter().map(|g| g.name.clone()).collect();
    for (i, g) in gpus.iter_mut().enumerate() {
        if raw.iter().filter(|n| **n == raw[i]).count() > 1 {
            let nth = raw[..=i].iter().filter(|n| **n == raw[i]).count();
            g.name = format!("{} #{nth}", raw[i]);
        }
    }
    gpus
}

fn raw_gpus() -> Vec<GpuInfo> {
    use llama_cpp_2::LlamaBackendDeviceType as T;
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|d| matches!(d.device_type, T::Gpu | T::IntegratedGpu))
        .map(|d| GpuInfo {
            index: d.index,
            name: d.description.trim().to_string(),
            backend: d.backend,
            total: d.memory_total,
            free: d.memory_free,
        })
        .collect()
}

fn file_size(path: &Path) -> usize {
    std::fs::metadata(path)
        .map(|m| m.len() as usize)
        .unwrap_or(0)
}

/// Model parameters for a load, and a description of where it will run.
/// Returns None for "CPU only".
fn choose_gpus(
    path: &Path,
    placement: &Placement,
    p: &ModelParams,
    extra: usize,
) -> Result<Option<Vec<GpuInfo>>, String> {
    let gpus = list_gpus();
    if p.gpu_layers == 0 || gpus.is_empty() {
        return Ok(None);
    }
    match &placement.pref {
        DevicePref::Cpu => Ok(None),
        DevicePref::Gpu(name) => match gpus.iter().find(|g| &g.name == name) {
            Some(g) => Ok(Some(vec![g.clone()])),
            None => Err(format!(
                "the GPU chosen in Settings ({name}) was not found — available: {}",
                gpus.iter()
                    .map(|g| g.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        },
        DevicePref::Auto if placement.single_gpu => {
            // Multiplayer: among the GPUs that can hold the whole model, use
            // the one running the fewest of our models, then the tightest
            // fit (keeping big GPUs free for big models). If none can hold
            // it whole, split it across all of them.
            let need = file_size(path) + extra + fit_margin();
            let best = gpus
                .iter()
                .filter(|g| g.free >= need)
                .min_by_key(|g| (gpu_use(g.index), g.free))
                .cloned();
            Ok(Some(match best {
                Some(g) => vec![g],
                None => gpus,
            }))
        }
        DevicePref::Auto => Ok(Some(gpus)),
    }
}

/// Load a model where the placement says, fitting it to free GPU memory.
/// Returns the model and a short description of where it runs.
/// Loads a model; also returns the GPU it sits on wholly, if any.
/// `extra` is GPU memory to leave for something else (the vision projector).
fn load_model(
    path: &Path,
    p: &ModelParams,
    placement: &Placement,
    extra: usize,
) -> Result<(LlamaModel, String, Option<usize>), String> {
    check_gguf(path)?;
    let backend = backend()?;
    let _guard = LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cannot = |e: &dyn std::fmt::Display| {
        format!(
            "llama.cpp could not load {}: {e} (see engine.log for details)",
            path.display()
        )
    };

    let Some(gpus) = choose_gpus(path, placement, p, extra)? else {
        let mp = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend, path, &mp).map_err(|e| cannot(&e))?;
        return Ok((model, "CPU".into(), None));
    };

    let indices: Vec<usize> = gpus.iter().map(|g| g.index).collect();
    let base = LlamaModelParams::default()
        .with_devices(&indices)
        .map_err(|e| format!("cannot select the GPU: {e}"))?;
    let mut mp = Box::pin(if p.gpu_layers > 0 {
        base.with_n_gpu_layers(p.gpu_layers as u32)
    } else {
        base
    });
    // A fixed layer count from the parameter menu is used as given;
    // automatic (-1) lets llama.cpp work out how much fits in free memory.
    if p.gpu_layers < 0 {
        let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let ctx = if p.ctx_size > 0 {
            p.ctx_size.min(i64::from(u32::MAX)) as u32
        } else {
            DEFAULT_CTX_CAP
        };
        let kv = kv_cache_type(&p.kv_cache);
        let mut cparams = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(ctx))
            .with_type_k(kv)
            .with_type_v(kv);
        let mut margins = vec![fit_margin() + extra; llama_cpp_2::max_devices().max(1)];
        if mp
            .as_mut()
            .fit_params(&cpath, &mut cparams, &mut margins, 512, 2)
            .is_err()
        {
            // Not even a partial fit: run on the CPU.
            let mp = LlamaModelParams::default().with_n_gpu_layers(0);
            let model = LlamaModel::load_from_file(backend, path, &mp).map_err(|e| cannot(&e))?;
            return Ok((
                model,
                "CPU (not enough free GPU memory for this model)".into(),
                None,
            ));
        }
    }

    match LlamaModel::load_from_file(backend, path, &mp) {
        Ok(model) => {
            let names = gpus
                .iter()
                .map(|g| format!("{} ({})", g.name, g.backend))
                .collect::<Vec<_>>()
                .join(" + ");
            let n_layers = model.n_layer() as i32 + 1;
            let on_gpu = mp.n_gpu_layers();
            if on_gpu == 0 {
                return Ok((
                    model,
                    "CPU (not enough free GPU memory for any layers)".into(),
                    None,
                ));
            }
            let share = if on_gpu >= 0 && on_gpu < n_layers {
                format!(", {on_gpu}/{n_layers} layers on GPU, the rest on CPU")
            } else {
                String::new()
            };
            let whole = (indices.len() == 1 && share.is_empty()).then(|| indices[0]);
            Ok((model, format!("GPU: {names}{share}"), whole))
        }
        Err(gpu_err) => {
            // GPU memory ran out after all (other programs, a too-large
            // manual layer count…): fall back to the CPU.
            let mp = LlamaModelParams::default().with_n_gpu_layers(0);
            match LlamaModel::load_from_file(backend, path, &mp) {
                Ok(model) => Ok((
                    model,
                    format!("CPU (the GPU ran out of memory: {gpu_err})"),
                    None,
                )),
                Err(e) => Err(cannot(&e)),
            }
        }
    }
}

fn worker(
    rx: Receiver<WorkerCmd>,
    ev: Sender<BackendEvent>,
    load_id: u64,
    path: PathBuf,
    params: ModelParams,
    placement: Placement,
) {
    let projector = match find_projector(&path, &params.mmproj) {
        Ok(p) => p,
        Err(error) => {
            let _ = ev.send(BackendEvent::LoadFailed { load_id, error });
            return;
        }
    };
    let extra = projector.as_deref().map_or(0, file_size);
    let (model, device, on_gpu) = match load_model(&path, &params, &placement, extra) {
        Ok(m) => m,
        Err(error) => {
            let _ = ev.send(BackendEvent::LoadFailed { load_id, error });
            return;
        }
    };
    let mut kv_note = String::new();
    let ctx = match backend().and_then(|b| {
        let made = model.new_context(b, context_params(&model, &params));
        // A quantized cache needs support the model or device may lack (head
        // sizes it divides, flash attention for the V cache): fall back to
        // the full-size cache, and say so.
        let made = match made {
            Err(_) if kv_cache_type(&params.kv_cache) != KvCacheType::F16 => {
                let full = ModelParams {
                    kv_cache: "f16".into(),
                    ..params.clone()
                };
                kv_note = format!(
                    " (KV cache f16: {} isn't supported for this model here)",
                    params.kv_cache
                );
                model.new_context(b, context_params(&model, &full))
            }
            other => other,
        };
        made.map_err(|e| {
            format!(
                "could not create a context of {} tokens: {e} — try a smaller Context size",
                effective_ctx(&model, &params)
            )
        })
    }) {
        Ok(c) => c,
        Err(error) => {
            let _ = ev.send(BackendEvent::LoadFailed { load_id, error });
            return;
        }
    };
    if let Some(g) = on_gpu {
        gpu_use_add(g, 1);
    }
    let (mtmd, vision) = match &projector {
        None => (None, Vision::None),
        Some(proj) => load_projector(&model, proj, &params, !device.starts_with("CPU")),
    };
    let device = device + &kv_note;
    let _ = ev.send(BackendEvent::LoadReady {
        load_id,
        device,
        vision,
    });
    serve(&model, ctx, mtmd, &rx, &ev);
    if let Some(g) = on_gpu {
        gpu_use_add(g, -1);
    }
}

/// Whether a loaded model can see images.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Vision {
    /// No vision projector was found or chosen.
    None,
    /// It sees images, through this projector file (its name).
    Ready(String),
    /// A projector was found but can't be used, and why.
    Failed(String),
}

/// The vision projector to load with a model: `setting` is the model's
/// "Vision projector" parameter — empty for automatic (an *mmproj*.gguf file
/// in the model's folder, the one whose name is most like the model's),
/// "none", or a file.
pub fn find_projector(model: &Path, setting: &str) -> Result<Option<PathBuf>, String> {
    let setting = setting.trim();
    if setting.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    if !setting.is_empty() {
        let p = crate::util::expand_tilde(setting);
        return if p.is_file() {
            Ok(Some(p))
        } else {
            Err(format!(
                "the vision projector {} was not found — fix Vision projector (F3), or set it to none",
                p.display()
            ))
        };
    }
    let lower = |p: &Path| {
        p.file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    };
    let name = lower(model);
    if name.contains("mmproj") {
        return Ok(None);
    }
    let Some(dir) = model.parent() else {
        return Ok(None);
    };
    let Ok(entries) = std::fs::read_dir(if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    }) else {
        return Ok(None);
    };
    let mut found: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = lower(p);
            n.contains("mmproj") && n.ends_with(".gguf") && p.is_file()
        })
        .collect();
    found.sort();
    // The most shared leading characters wins; the first name on a tie.
    let shared = |p: &PathBuf| {
        lower(p)
            .chars()
            .zip(name.chars())
            .take_while(|(a, b)| a == b)
            .count()
    };
    let best =
        found
            .iter()
            .map(|p| (shared(p), p))
            .fold(None::<(usize, &PathBuf)>, |best, (n, p)| match best {
                Some((b, _)) if b >= n => best,
                _ => Some((n, p)),
            });
    Ok(best.map(|(_, p)| p.clone()))
}

fn load_projector(
    model: &LlamaModel,
    path: &Path,
    p: &ModelParams,
    gpu: bool,
) -> (Option<MtmdContext>, Vision) {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let params = MtmdContextParams {
        use_gpu: gpu,
        print_timings: false,
        n_threads: threads(p),
        media_marker: CString::new(mtmd_default_marker()).unwrap_or_default(),
        image_min_tokens: -1,
        image_max_tokens: -1,
    };
    match MtmdContext::init_from_file(&path.to_string_lossy(), model, &params) {
        Ok(m) if m.support_vision() => (Some(m), Vision::Ready(name)),
        Ok(_) => (None, Vision::Failed(format!("{name} has no image support"))),
        Err(_) => (
            None,
            Vision::Failed(format!(
                "the vision projector {name} could not be loaded — it may be for another model \
                 (see engine.log; set Vision projector in F3)"
            )),
        ),
    }
}

fn effective_ctx(model: &LlamaModel, p: &ModelParams) -> u32 {
    if p.ctx_size > 0 {
        p.ctx_size.min(i64::from(u32::MAX)) as u32
    } else {
        model.n_ctx_train().clamp(512, DEFAULT_CTX_CAP)
    }
}

pub fn auto_threads() -> i32 {
    let n = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Hyper-threads rarely help token generation; aim for physical cores.
    (if n >= 4 { n / 2 } else { n }).max(1) as i32
}

fn threads(p: &ModelParams) -> i32 {
    if p.threads > 0 {
        p.threads.min(4096) as i32
    } else {
        auto_threads()
    }
}

fn context_params(model: &LlamaModel, p: &ModelParams) -> LlamaContextParams {
    let threads = threads(p);
    let kv = kv_cache_type(&p.kv_cache);
    LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(effective_ctx(model, p)))
        .with_n_batch(BATCH)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_type_k(kv)
        .with_type_v(kv)
}

/// The KV cache setting as llama.cpp's type (anything unknown is f16).
fn kv_cache_type(s: &str) -> KvCacheType {
    match s {
        "q8_0" => KvCacheType::Q8_0,
        "q4_0" => KvCacheType::Q4_0,
        _ => KvCacheType::F16,
    }
}

/// Handle chat requests for a loaded model until told to shut down.
fn serve(
    model: &LlamaModel,
    mut ctx: LlamaContext<'_>,
    mut mtmd: Option<MtmdContext>,
    rx: &Receiver<WorkerCmd>,
    ev: &Sender<BackendEvent>,
) {
    let mut cached: Vec<Unit> = Vec::new();
    let mut saved: Option<Resume> = None;
    while let Ok(WorkerCmd::Generate {
        gen_id,
        messages,
        params,
        cancel,
        opts,
    }) = rx.recv()
    {
        let result = generate(
            model,
            &mut ctx,
            mtmd.as_mut(),
            &mut cached,
            &mut saved,
            &messages,
            &params,
            &opts,
            &cancel,
            gen_id,
            ev,
        );
        let _ = ev.send(BackendEvent::Usage {
            gen_id,
            used: cells(&cached) as u64,
            size: u64::from(ctx.n_ctx()),
        });
        let error = if cancel.load(Ordering::Relaxed) {
            None
        } else {
            result.err()
        };
        let _ = ev.send(BackendEvent::GenDone { gen_id, error });
    }
}

/// A formatted prompt, and the strings that end the model's turn if it writes
/// them as text (they are cut from the reply and never shown).
#[derive(Default)]
struct Prompt {
    text: String,
    turn_end: Vec<String>,
    /// The token that opens the model's thinking, and those that close it.
    think_start: String,
    think_ends: Vec<String>,
    /// Structural tokens of the format (message headers), never shown.
    structural: Vec<String>,
}

/// Text standing in for an image when the model can't see images.
const UNSEEN_IMAGE: &str = "[An image was attached here, but this model can't see images.]";

/// The messages with their images written into the text: a media marker per
/// image (where llama.cpp's multimodal library puts the image), or a note if
/// the model can't see images.
fn with_images(msgs: &[ChatMsg], vision: bool) -> Vec<ChatMsg> {
    let marker = mtmd_default_marker();
    msgs.iter()
        .map(|m| {
            // A marker typed in a message must not count as an image.
            let mut content = m.content.replace(marker, "<_media_>");
            if !m.images.is_empty() {
                let one = if vision { marker } else { UNSEEN_IMAGE };
                let head = vec![one; m.images.len()].join("\n");
                content = if content.is_empty() {
                    head
                } else {
                    format!("{head}\n{content}")
                };
            }
            ChatMsg {
                role: m.role,
                content,
                images: Vec::new(),
            }
        })
        .collect()
}

/// The prompt as units, and the chunks its images are evaluated from.
struct Input {
    units: Vec<Unit>,
    chunks: Option<MtmdInputChunks>,
    /// KV cache cells taken by images.
    media_cells: usize,
}

/// Tokenize a formatted prompt, with the conversation's images if the model
/// can see them.
fn tokenize_prompt(
    model: &LlamaModel,
    mtmd: Option<&MtmdContext>,
    text: &str,
    msgs: &[ChatMsg],
) -> Result<Input, String> {
    let images: Vec<&PathBuf> = msgs.iter().flat_map(|m| &m.images).collect();
    let Some(mtmd) = mtmd.filter(|_| !images.is_empty()) else {
        let units = model
            .vocab()
            .tokenize(text.as_bytes(), true, true)
            .into_iter()
            .map(Unit::Tok)
            .collect();
        return Ok(Input {
            units,
            chunks: None,
            media_cells: 0,
        });
    };
    if text.matches(mtmd_default_marker()).count() != images.len() {
        return Err("the model's chat template left out an attached image".into());
    }
    let mut bitmaps = Vec::with_capacity(images.len());
    for path in images {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let data = std::fs::read(path).map_err(|e| format!("cannot read the image {name}: {e}"))?;
        // Only images go to llama.cpp (which would try other files as video
        // with outside programs).
        if let Some(why) = crate::util::image_problem(&data) {
            return Err(format!("cannot read the image {name}: {why}"));
        }
        // (Its id is a hash of the file, for the cache.)
        let bitmap = MtmdBitmap::from_buffer(mtmd, &data, false)
            .map_err(|_| format!("cannot read the image {name}: the file is damaged"))?;
        bitmaps.push(bitmap);
    }
    let refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();
    let chunks = mtmd
        .tokenize(
            MtmdInputText {
                text: text.to_string(),
                add_special: true,
                parse_special: true,
            },
            &refs,
        )
        .map_err(|e| format!("could not prepare the images: {e}"))?;
    let mut units = Vec::new();
    let mut media_cells = 0;
    for i in 0..chunks.len() {
        let Some(c) = chunks.get(i) else { continue };
        match c.chunk_type() {
            MtmdInputChunkType::Text => {
                units.extend(
                    c.text_tokens()
                        .unwrap_or_default()
                        .iter()
                        .map(|&t| Unit::Tok(t)),
                );
            }
            MtmdInputChunkType::Image | MtmdInputChunkType::Audio => {
                media_cells += c.n_tokens();
                units.push(Unit::Media {
                    id: c.id().unwrap_or_default(),
                    n_tokens: c.n_tokens(),
                    n_pos: c.n_positions(),
                    chunk: i,
                });
            }
        }
    }
    Ok(Input {
        units,
        chunks: Some(chunks),
        media_cells,
    })
}

/// Format the conversation with the model's own chat template.
///
/// The template is run by llama.cpp's Jinja engine first, so any model gets
/// its real format. If that fails, llama.cpp's built-in template patterns are
/// tried, and finally ChatML.
fn format_prompt(model: &LlamaModel, msgs: &[ChatMsg], thinking: &str) -> Result<Prompt, String> {
    let pairs: Vec<(&str, &str)> = msgs.iter().map(|m| (m.role, m.content.as_str())).collect();
    let jinja = thinking_attempts(thinking)
        .into_iter()
        .find_map(|(on, effort)| {
            model
                .apply_chat_template_jinja(&pairs, true, on, effort)
                .ok()
        });
    if let Some(chat) = jinja {
        let mut stops = chat.stops;
        if let Some(end) = jinja_turn_end(model) {
            stops.push(end);
        }
        return Ok(Prompt {
            text: chat.prompt,
            turn_end: clean_stops(stops),
            think_start: chat.thinking_start,
            think_ends: chat.thinking_ends,
            structural: chat.preserved,
        });
    }
    let chat = msgs
        .iter()
        .map(|m| LlamaChatMessage::new(m.role.to_string(), m.content.replace('\0', "")))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let chatml = || LlamaChatTemplate::new("chatml").map_err(|e| e.to_string());
    let chatml_stops = || clean_stops(vec!["<|im_end|>".into(), "<|im_start|>".into()]);
    if let Ok(tmpl) = model.chat_template(None)
        && let Ok(text) = model.apply_chat_template(&tmpl, &chat, true)
    {
        let turn_end = if text.contains("<|im_start|>") {
            chatml_stops()
        } else {
            Vec::new()
        };
        return Ok(Prompt {
            text,
            turn_end,
            ..Prompt::default()
        });
    }
    // Templates llama.cpp doesn't recognise fall back to ChatML.
    let text = model
        .apply_chat_template(&chatml()?, &chat, true)
        .map_err(|e| format!("could not format the conversation: {e}"))?;
    Ok(Prompt {
        text,
        turn_end: chatml_stops(),
        ..Prompt::default()
    })
}

/// Reasoning-effort names templates use, from least to most.
const EFFORT_LADDER: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

/// The (enable_thinking, reasoning_effort) settings to try for a Thinking
/// setting, best first. Templates raise an error for efforts they don't
/// have, so the nearest levels are tried next (higher first on a tie), and
/// finally the template's default.
fn thinking_attempts(thinking: &str) -> Vec<(Option<bool>, Option<&'static str>)> {
    let mut v = Vec::new();
    if thinking == "off" {
        v.push((Some(false), Some("off")));
        v.push((Some(false), Some("none")));
        v.push((Some(false), None));
    } else if let Some(want) = EFFORT_LADDER.iter().position(|e| *e == thinking) {
        let mut order: Vec<usize> = (0..EFFORT_LADDER.len()).collect();
        order.sort_by_key(|&i| (want.abs_diff(i), std::cmp::Reverse(i)));
        v.extend(
            order
                .into_iter()
                .map(|i| (Some(true), Some(EFFORT_LADDER[i]))),
        );
    }
    v.push((None, None));
    v
}

/// The text the template puts after an assistant reply (its end-of-turn
/// marker, e.g. "<|im_end|>"), found by formatting a dummy reply.
fn jinja_turn_end(model: &LlamaModel) -> Option<String> {
    const MARK: &str = "CKREPLYMARK7392";
    let text = model
        .apply_chat_template_jinja(&[("user", "hi"), ("assistant", MARK)], false, None, None)
        .ok()?
        .prompt;
    let after = &text[text.rfind(MARK)? + MARK.len()..];
    Some(after.trim().to_string())
}

/// Keep only stop strings that can't appear in normal text: markers like
/// "<|end|>" or "[/INST]", not plain words or whitespace.
fn clean_stops(stops: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for st in stops {
        let t = st.trim();
        if t.chars().count() >= 3
            && t.contains(['<', '>', '[', ']', '|'])
            && !out.iter().any(|o| o == t)
        {
            out.push(t.to_string());
        }
    }
    out
}

/// The tokens that end the model's turn: each end-of-turn marker that is
/// one token, or, for a marker made of several special tokens (Inkling's
/// `<|end_message|><|content_model_end_sampling|>`), its last one, because
/// the earlier ones also close blocks inside a reply.
fn marker_tokens(model: &LlamaModel, markers: &[String]) -> Vec<LlamaToken> {
    let vocab = model.vocab();
    markers
        .iter()
        .filter_map(
            |m| match vocab.tokenize(m.as_bytes(), false, true).as_slice() {
                [t] => Some(*t),
                [.., last] if is_control(&vocab, *last) => Some(*last),
                _ => None,
            },
        )
        .collect()
}

/// A special token: shown only when special tokens are rendered.
fn is_control(vocab: &LlamaVocab<'_>, t: LlamaToken) -> bool {
    vocab.token_to_piece(t, false, None).is_empty()
        && !vocab.token_to_piece(t, true, None).is_empty()
}

/// The tokens of these markers that are one token each.
fn single_tokens(model: &LlamaModel, markers: &[String]) -> Vec<LlamaToken> {
    let vocab = model.vocab();
    markers
        .iter()
        .filter(|m| !m.is_empty())
        .filter_map(
            |m| match vocab.tokenize(m.as_bytes(), false, true).as_slice() {
                [t] => Some(*t),
                _ => None,
            },
        )
        .collect()
}

/// Streams reply text through, cutting it at the first end-of-turn marker.
/// Text that might be the start of a marker is held back until it's clear.
#[derive(Default)]
struct TurnEnd {
    stops: Vec<String>,
    held: String,
    ended: bool,
}

impl TurnEnd {
    fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            ..Self::default()
        }
    }

    /// Add text; returns what can be shown now. After a marker, `ended` is set
    /// and nothing more is shown.
    fn push(&mut self, s: &str) -> String {
        if self.ended {
            return String::new();
        }
        self.held.push_str(s);
        if let Some(cut) = self
            .stops
            .iter()
            .filter_map(|st| self.held.find(st.as_str()))
            .min()
        {
            self.held.truncate(cut);
            self.ended = true;
            return std::mem::take(&mut self.held);
        }
        let keep = self.prefix_len();
        self.held.drain(..self.held.len() - keep).collect()
    }

    /// Add text that must be shown as it is (inside a tool call): whatever
    /// was held back comes first.
    fn pass(&mut self, s: &str) -> String {
        let mut out = std::mem::take(&mut self.held);
        out.push_str(s);
        out
    }

    /// The rest, once the reply is over.
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// How much of the end of the held text could be the start of a marker.
    fn prefix_len(&self) -> usize {
        let mut best = 0;
        for st in &self.stops {
            for (i, _) in self.held.char_indices() {
                let tail = &self.held[i..];
                if tail.len() > best && tail.len() < st.len() && st.starts_with(tail) {
                    best = tail.len();
                }
            }
        }
        best
    }
}

/// A grammar sampler: enforced from the start, or (with a trigger) only once
/// the trigger text appears.
fn grammar_sampler(
    model: &LlamaModel,
    grammar: &str,
    trigger: Option<&str>,
) -> Result<LlamaSampler, String> {
    let made = match trigger {
        None => LlamaSampler::grammar(model, grammar, "root"),
        Some(t) => {
            // Many models have the trigger as one special token.
            let toks = model.vocab().tokenize(t.as_bytes(), false, true);
            let trigger_tokens: Vec<LlamaToken> = if toks.len() == 1 { toks } else { Vec::new() };
            LlamaSampler::grammar_lazy(model, grammar, "root", [t], &trigger_tokens)
        }
    };
    made.map_err(|e| format!("the tool-call grammar could not be set up: {e:?}"))
}

fn build_sampler(
    model: &LlamaModel,
    p: &ModelParams,
    grammar: Option<LlamaSampler>,
) -> LlamaSampler {
    let mut chain = Vec::new();
    // The grammar goes first, so the other samplers only see allowed tokens.
    chain.extend(grammar);
    if (p.repeat_penalty - 1.0).abs() > f64::EPSILON {
        chain.push(LlamaSampler::penalties(
            model.n_vocab(),
            PENALTY_LAST_N,
            p.repeat_penalty as f32,
            0.0,
            0.0,
        ));
    }
    if p.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
        return LlamaSampler::chain_simple(chain);
    }
    if p.top_k > 0 {
        chain.push(LlamaSampler::top_k(p.top_k.min(i64::from(i32::MAX)) as i32));
    }
    if p.top_p < 1.0 {
        chain.push(LlamaSampler::top_p(p.top_p as f32, 1));
    }
    if p.min_p > 0.0 {
        chain.push(LlamaSampler::min_p(p.min_p as f32, 1));
    }
    chain.push(LlamaSampler::temp(p.temperature as f32));
    let seed = if p.seed >= 0 {
        p.seed.min(i64::from(u32::MAX) - 1) as u32
    } else {
        u32::MAX
    };
    chain.push(LlamaSampler::dist(seed));
    LlamaSampler::chain_simple(chain)
}

/// Collects token bytes and releases them only as complete UTF-8 text
/// (a single character can be split across several tokens).
#[derive(Default)]
struct Utf8Stream {
    buf: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> Option<String> {
        self.buf.extend_from_slice(bytes);
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let out = s.to_string();
                self.buf.clear();
                (!out.is_empty()).then_some(out)
            }
            Err(e) if e.error_len().is_none() => {
                // Incomplete character at the end: emit what's complete.
                let valid = e.valid_up_to();
                if valid == 0 {
                    return None;
                }
                let out = String::from_utf8_lossy(&self.buf[..valid]).into_owned();
                self.buf.drain(..valid);
                Some(out)
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.buf).into_owned();
                self.buf.clear();
                Some(out)
            }
        }
    }
}

/// Which generated tokens are shown: not the model's thinking, not the
/// format's structural tokens, but everything inside a tool call.
struct Visibility {
    thinking: bool,
    /// Inside a tool call every token belongs to the call: end-of-turn
    /// markers don't end it, and nothing is hidden there.
    in_call: bool,
    think_start: Vec<LlamaToken>,
    think_ends: Vec<LlamaToken>,
    structural: Vec<LlamaToken>,
    /// The token that starts a tool call: always shown, and it ends thinking.
    call_start: Vec<LlamaToken>,
}

impl Visibility {
    /// Whether `token` is hidden; updates the state.
    fn hidden(&mut self, token: LlamaToken) -> bool {
        if self.in_call {
            false
        } else if self.call_start.contains(&token) {
            self.in_call = true;
            self.thinking = false;
            false
        } else if self.think_start.contains(&token) {
            self.thinking = true;
            true
        } else if self.thinking && self.think_ends.contains(&token) {
            self.thinking = false;
            true
        } else {
            self.thinking || self.structural.contains(&token)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    mut mtmd: Option<&mut MtmdContext>,
    cached: &mut Vec<Unit>,
    saved: &mut Option<Resume>,
    messages: &[ChatMsg],
    p: &ModelParams,
    opts: &GenOpts,
    cancel: &AtomicBool,
    gen_id: u64,
    ev: &Sender<BackendEvent>,
) -> Result<(), String> {
    let vocab = model.vocab();
    let shown = with_images(messages, mtmd.is_some());
    let prompt = format_prompt(model, &shown, &p.thinking)?;
    // A marker that is one special token stops at that token (control tokens
    // are not shown as text, so the text check alone would miss them).
    let stop_tokens = marker_tokens(model, &prompt.turn_end);
    // Thinking is not shown (the status bar says "thinking" meanwhile), nor
    // are the format's structural tokens such as message headers.
    let think_start = single_tokens(model, std::slice::from_ref(&prompt.think_start));
    let think_ends = single_tokens(model, &prompt.think_ends);
    let structural = single_tokens(model, &prompt.structural);
    let thinking = !prompt.think_start.is_empty()
        && prompt
            .text
            .trim_end()
            .ends_with(prompt.think_start.as_str());
    let mut turn_end = TurnEnd::new(prompt.turn_end);
    let input = tokenize_prompt(model, mtmd.as_deref(), &prompt.text, messages)?;
    let mut tokens = input.units;
    let _ = ev.send(BackendEvent::PromptTokens {
        gen_id,
        tokens: cells(&tokens) as u64,
        media: input.media_cells as u64,
    });
    if !matches!(tokens.last(), Some(Unit::Tok(_))) {
        return Err("the prompt is empty".into());
    }
    let prompt_len = tokens.len();
    // Carrying on a cut-off reply: its tokens follow the (shorter) prompt.
    let resume = match opts.resume {
        None => None,
        Some(id) => match saved.take() {
            Some(r) if r.gen_id == id => Some(r),
            _ => return Err("the cut-off reply can't be carried on any more".into()),
        },
    };
    if let Some(r) = &resume {
        tokens.extend(r.tokens.iter().map(|&t| Unit::Tok(t)));
    }
    let n_ctx = ctx.n_ctx() as usize;
    if cells(&tokens) + 8 > n_ctx {
        return Err(match &resume {
            Some(r) => format!(
                "the reply alone ({} tokens) nearly fills the context window ({n_ctx} tokens) — \
                 set Thinking lower or raise Context size (F3)",
                r.tokens.len()
            ),
            None => format!(
                "the conversation ({} tokens) does not fit in the context window ({n_ctx} tokens) — \
                 raise Context size (F3) or start a new session",
                cells(&tokens)
            ),
        });
    }

    // Reuse the part of the KV cache that matches the new prompt. At least
    // the last prompt token is always re-processed to get fresh logits.
    let common = cached
        .iter()
        .zip(&tokens)
        .take_while(|(a, b)| a == b)
        .count();
    let mut keep = common.min(tokens.len() - 1);
    if keep < cached.len()
        && !matches!(
            ctx.clear_kv_cache_seq(Some(0), Some(positions(&cached[..keep]) as u32), None),
            Ok(true)
        )
    {
        ctx.clear_kv_cache();
        keep = 0;
    }
    cached.truncate(keep);

    let n_batch = (ctx.n_batch() as usize).max(1);
    let mut batch = LlamaBatch::new(n_batch, 1);
    // The position of the next token, and the KV cache cells in use (these
    // differ once a model with M-RoPE has seen an image).
    let mut n_past = positions(cached);
    let mut used = cells(cached);
    let mut i = keep;
    let fail = |ctx: &mut LlamaContext<'_>,
                cached: &mut Vec<Unit>,
                what: &str,
                e: &dyn std::fmt::Display| {
        ctx.clear_kv_cache();
        cached.clear();
        format!("llama.cpp failed while reading {what}: {e}")
    };
    while i < tokens.len() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        if let Unit::Media {
            chunk, n_tokens, ..
        } = &tokens[i]
        {
            let (Some(m), Some(c)) = (
                mtmd.as_deref_mut(),
                input.chunks.as_ref().and_then(|c| c.get(*chunk)),
            ) else {
                return Err("an image is missing from the prompt".into());
            };
            // Reading an image can take a while: say so.
            let _ = ev.send(BackendEvent::Usage {
                gen_id,
                used: used as u64,
                size: n_ctx as u64,
            });
            match c.eval_single(m, ctx, n_past, 0, n_batch as i32, false) {
                Ok(np) => {
                    debug_assert_eq!(np, n_past + tokens[i].positions());
                    n_past = np;
                }
                Err(e) => return Err(fail(ctx, cached, "an image", &e)),
            }
            used += n_tokens;
            cached.push(tokens[i].clone());
            i += 1;
            continue;
        }
        batch.clear();
        let mut end = i;
        while end < tokens.len() && end - i < n_batch {
            let Unit::Tok(tok) = tokens[end] else { break };
            batch
                .add(
                    tok,
                    n_past + (end - i) as i32,
                    &[0],
                    end == tokens.len() - 1,
                )
                .map_err(|e| e.to_string())?;
            end += 1;
        }
        if let Err(e) = ctx.decode(&mut batch) {
            return Err(fail(ctx, cached, "the prompt", &e));
        }
        cached.extend_from_slice(&tokens[i..end]);
        n_past += (end - i) as i32;
        used += end - i;
        i = end;
    }
    let _ = ev.send(BackendEvent::Usage {
        gen_id,
        used: used as u64,
        size: n_ctx as u64,
    });

    let grammar = match &opts.grammar {
        None => None,
        Some(g) => Some(grammar_sampler(model, g, opts.trigger.as_deref())?),
    };
    let has_grammar = grammar.is_some();
    // The token that starts a tool call (an agent step's trigger). Formats
    // such as Qwen's list it as structural and as an end of thinking, but it
    // must reach the reply, or the call is never recognised.
    let call_start = match (&opts.trigger, has_grammar) {
        (Some(t), true) => single_tokens(model, std::slice::from_ref(t)),
        _ => Vec::new(),
    };
    let mut vis = Visibility {
        thinking,
        in_call: opts.raw,
        think_start,
        think_ends,
        structural,
        call_start,
    };
    let mut sampler = build_sampler(model, p, grammar);
    if !has_grammar {
        // Lets the repeat penalty see the conversation. Not with a grammar:
        // the prompt must not be fed to it.
        sampler.accept_many(text_tokens(&tokens));
    }
    let mut reply = String::new();
    let max_new = if p.max_tokens < 0 {
        usize::MAX
    } else {
        p.max_tokens as usize
    };
    let mut text = Utf8Stream::default();
    let mut logits_idx = batch.n_tokens() - 1;
    let mut produced = 0usize;
    if let Some(r) = resume {
        vis.thinking = r.thinking;
        reply = r.reply;
        text = r.text;
        turn_end = r.turn_end;
        produced = r.produced;
    }
    while produced < max_new {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        if used >= n_ctx {
            // Kept to be carried on, unless it's in the middle of a tool
            // call (its grammar can't be picked up again).
            let in_call = vis.in_call
                || (has_grammar && opts.trigger.as_deref().is_some_and(|t| reply.contains(t)));
            if !in_call {
                let tokens = text_tokens(&cached[prompt_len.min(cached.len())..]);
                let reply_tokens = tokens.len() as u64;
                *saved = Some(Resume {
                    gen_id,
                    tokens,
                    thinking: vis.thinking,
                    reply: std::mem::take(&mut reply),
                    text: std::mem::take(&mut text),
                    turn_end: std::mem::take(&mut turn_end),
                    produced,
                });
                let _ = ev.send(BackendEvent::ContextFull {
                    gen_id,
                    reply_tokens,
                });
            }
            return Err(format!(
                "the context window ({n_ctx} tokens) is full, so the reply was cut short — \
                 raise Context size (F3) or start a new session"
            ));
        }
        let Some(token) = sampler.try_sample(ctx, logits_idx) else {
            return Err(if has_grammar {
                "the model could not continue a valid tool call (no allowed next token)".into()
            } else {
                "llama.cpp failed while choosing the next token".into()
            });
        };
        // Inside a tool call every token belongs to the call: end-of-turn
        // markers don't end it, and nothing is hidden there.
        // (A trigger written as several tokens is found in the text.)
        if has_grammar && opts.trigger.as_deref().is_some_and(|t| reply.contains(t)) {
            vis.in_call = true;
        }
        if vocab.is_eog(token) || (!vis.in_call && stop_tokens.contains(&token)) {
            break;
        }
        let hidden = vis.hidden(token);
        let in_call = vis.in_call;
        let piece = if hidden {
            Vec::new()
        } else {
            vocab.token_to_piece(token, opts.special, None)
        };
        if hidden {
            // nothing to show
        } else if let Some(s) = text.push(&piece) {
            // If the model writes its end-of-turn marker as text, the reply
            // ends there and the marker is not shown.
            let shown = if in_call {
                turn_end.pass(&s)
            } else {
                turn_end.push(&s)
            };
            if !shown.is_empty() {
                reply.push_str(&shown);
                if ev
                    .send(BackendEvent::Token {
                        gen_id,
                        text: shown,
                    })
                    .is_err()
                {
                    return Ok(());
                }
            }
            if turn_end.ended || opts.stop.iter().any(|st| reply.contains(st.as_str())) {
                break;
            }
        }
        batch.clear();
        batch
            .add(token, n_past, &[0], true)
            .map_err(|e| e.to_string())?;
        if let Err(e) = ctx.decode(&mut batch) {
            ctx.clear_kv_cache();
            cached.clear();
            return Err(format!("llama.cpp failed while generating: {e}"));
        }
        cached.push(Unit::Tok(token));
        n_past += 1;
        used += 1;
        logits_idx = 0;
        produced += 1;
    }
    if !turn_end.ended {
        let mut rest = text
            .push(&[])
            .map(|r| turn_end.push(&r))
            .unwrap_or_default();
        rest.push_str(&turn_end.finish());
        if !rest.is_empty() {
            let _ = ev.send(BackendEvent::Token { gen_id, text: rest });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_end_markers_are_cut() {
        // The marker arrives in pieces; nothing of it is shown.
        let mut t = TurnEnd::new(vec!["<|im_end|>".into()]);
        let mut shown = String::new();
        for piece in [
            "Paris is",
            " the capital.",
            "<|",
            "im",
            "_end",
            "|>",
            "\n<|im_start|>user",
        ] {
            shown += &t.push(piece);
        }
        assert!(t.ended);
        assert_eq!(shown, "Paris is the capital.");
        // Text that only looks like the start of a marker is shown in the end.
        let mut t = TurnEnd::new(vec!["<|im_end|>".into()]);
        let mut shown = t.push("a <|");
        assert_eq!(shown, "a ");
        shown += &t.push("b");
        assert_eq!(shown, "a <|b");
        shown += &t.push(" <|im");
        shown += &t.finish();
        assert_eq!(shown, "a <|b <|im");
        assert!(!t.ended);
        // No markers: everything passes straight through.
        let mut t = TurnEnd::new(Vec::new());
        assert_eq!(t.push("<|im_end|>"), "<|im_end|>");
        // Multi-byte text right before a marker.
        let mut t = TurnEnd::new(vec!["<|end|>".into()]);
        assert_eq!(t.push("héllo wörld<|en"), "héllo wörld");
        assert_eq!(t.push("d|>more"), "");
        assert!(t.ended);
    }

    #[test]
    fn thinking_levels_fall_back_to_the_nearest() {
        let efforts =
            |t| -> Vec<Option<&str>> { thinking_attempts(t).into_iter().map(|(_, e)| e).collect() };
        assert_eq!(thinking_attempts(""), vec![(None, None)]);
        assert_eq!(
            thinking_attempts("off"),
            vec![
                (Some(false), Some("off")),
                (Some(false), Some("none")),
                (Some(false), None),
                (None, None)
            ]
        );
        // Ties go to the higher level; the template default comes last.
        assert_eq!(
            efforts("medium")[..3],
            [Some("medium"), Some("high"), Some("low")]
        );
        assert_eq!(
            efforts("max")[..3],
            [Some("max"), Some("xhigh"), Some("high")]
        );
        assert_eq!(efforts("low").last(), Some(&None));
        assert!(
            thinking_attempts("low")
                .iter()
                .rev()
                .skip(1)
                .all(|a| a.0 == Some(true))
        );
        assert_eq!(kv_cache_type("q8_0"), KvCacheType::Q8_0);
        assert_eq!(kv_cache_type("bogus"), KvCacheType::F16);
    }

    #[test]
    fn tool_call_start_is_never_hidden() {
        let t = LlamaToken::new;
        // 1 <think>  2 </think>  3 <tool_call>  4 </tool_call>  9 text
        let new = |call_start: Vec<LlamaToken>| Visibility {
            thinking: true,
            in_call: false,
            think_start: vec![t(1)],
            think_ends: vec![t(2), t(3)],
            structural: vec![t(1), t(2), t(3), t(4)],
            call_start,
        };
        let shown = |v: &mut Visibility, toks: &[i32]| -> Vec<i32> {
            toks.iter().copied().filter(|&k| !v.hidden(t(k))).collect()
        };
        // Thinking, then straight into a call (no </think>): the call is shown.
        assert_eq!(shown(&mut new(vec![t(3)]), &[9, 9, 3, 9, 4]), [3, 9, 4]);
        // Thinking, </think>, an answer, then a call.
        assert_eq!(
            shown(&mut new(vec![t(3)]), &[9, 2, 9, 3, 9, 4]),
            [9, 3, 9, 4]
        );
        // Without a call start (a normal chat) the tag stays hidden, as before.
        assert_eq!(shown(&mut new(Vec::new()), &[9, 2, 9, 3, 9, 4]), [9, 9]);
    }

    /// With Qwen 4's real tokenizer and template, a reply that thinks and then
    /// calls a tool keeps its `<tool_call>`, and the thinking stays hidden.
    ///   CHAT_KILLER_TEST_QWEN_MODEL=<model with Qwen 4's template> cargo test -- --ignored qwen_tool_call
    #[test]
    #[ignore]
    #[cfg(feature = "agent")]
    fn qwen_tool_call_keeps_its_tag() {
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_QWEN_MODEL").expect("set CHAT_KILLER_TEST_QWEN_MODEL"),
        );
        let mp = llama_cpp_2::model::params::LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend().unwrap(), &path, &mp).unwrap();
        let msgs = [ChatMsg {
            role: "user",
            content: "what is in this folder?".into(),
            images: Vec::new(),
        }];
        let p = format_prompt(&model, &msgs, "").unwrap();
        assert!(
            p.structural.iter().any(|s| s == "<tool_call>"),
            "{:?}",
            p.structural
        );
        let vocab = model.vocab();
        let call = "{\"name\": \"list_dir\", \"arguments\": {\"path\": \".\"}}";
        for reply in [
            format!("I should list it.</think>\n\n<tool_call>\n{call}\n</tool_call>"),
            format!("I should list it.\n<tool_call>\n{call}\n</tool_call>"),
        ] {
            let mut v = Visibility {
                thinking: p.text.trim_end().ends_with(&p.think_start),
                in_call: false,
                think_start: single_tokens(&model, std::slice::from_ref(&p.think_start)),
                think_ends: single_tokens(&model, &p.think_ends),
                structural: single_tokens(&model, &p.structural),
                call_start: single_tokens(&model, &["<tool_call>".to_string()]),
            };
            let mut shown = Vec::new();
            for tok in vocab.tokenize(reply.as_bytes(), false, true) {
                if !v.hidden(tok) {
                    shown.extend(vocab.token_to_piece(tok, true, None));
                }
            }
            let shown = String::from_utf8(shown).unwrap();
            println!("shown: {shown:?}");
            assert!(!shown.contains("should list"), "thinking shown: {shown:?}");
            let parsed = crate::agent::parse_call(&shown, crate::session::AgentMode::Read);
            assert_eq!(parsed.unwrap().unwrap().name, "list_dir");
            assert!(shown.trim_start().starts_with("<tool_call>"), "{shown:?}");
        }
    }

    /// The Thinking setting reaches a real template: Qwen 4's takes only
    /// xhigh/high/low/off and raises an error for anything else.
    ///   CHAT_KILLER_TEST_QWEN_MODEL=<model with Qwen 4's template> cargo test -- --ignored thinking_setting
    #[test]
    #[ignore]
    fn thinking_setting_reaches_the_template() {
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_QWEN_MODEL").expect("set CHAT_KILLER_TEST_QWEN_MODEL"),
        );
        let mp = llama_cpp_2::model::params::LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend().unwrap(), &path, &mp).unwrap();
        let msgs = [ChatMsg {
            role: "user",
            content: "hi".into(),
            images: Vec::new(),
        }];
        for (setting, expect) in [
            ("", "set to high."),
            ("off", "set to off."),
            ("low", "set to low."),
            ("medium", "set to high."),
            ("high", "set to high."),
            ("max", "set to xhigh."),
        ] {
            let p = format_prompt(&model, &msgs, setting).unwrap();
            assert!(p.text.contains(expect), "{setting:?}: {:?}", p.text);
        }
    }

    /// The model's own template is used, BOS is not doubled, and its
    /// end-of-turn marker is found:
    ///   CHAT_KILLER_TEST_TEMPLATE_MODEL=/path/model.gguf cargo test -- --ignored template --nocapture
    #[test]
    #[ignore]
    fn template_from_model() {
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_TEMPLATE_MODEL")
                .expect("set CHAT_KILLER_TEST_TEMPLATE_MODEL"),
        );
        let backend = backend().unwrap();
        let mp = llama_cpp_2::model::params::LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend, &path, &mp).unwrap();
        let msgs = [
            ChatMsg {
                role: "system",
                content: "Be brief.".into(),
                images: Vec::new(),
            },
            ChatMsg {
                role: "user",
                content: "hello, can you tell me your name?".into(),
                images: Vec::new(),
            },
        ];
        let p = format_prompt(&model, &msgs, "").unwrap();
        println!("prompt: {:?}\nturn end: {:?}", p.text, p.turn_end);
        let tokens = model.vocab().tokenize(p.text.as_bytes(), true, true);
        let bos = model.vocab().bos();
        assert!(tokens.len() < 2 || tokens[1] != bos, "BOS doubled");
        if let Ok(expect) = std::env::var("CHAT_KILLER_TEST_TEMPLATE_EXPECT") {
            assert!(p.text.contains(&expect), "prompt lacks {expect:?}");
        }
        if let Ok(end) = std::env::var("CHAT_KILLER_TEST_TEMPLATE_END") {
            assert!(
                p.turn_end.contains(&end),
                "turn end {:?} lacks {end:?}",
                p.turn_end
            );
        }
        let vocab = model.vocab();
        let stops = marker_tokens(&model, &p.turn_end);
        let names: Vec<String> = stops
            .iter()
            .map(|t| String::from_utf8_lossy(&vocab.token_to_piece(*t, true, None)).into_owned())
            .collect();
        println!(
            "stop tokens: {names:?}\nthinking: {:?} .. {:?}\nstructural: {:?}",
            p.think_start, p.think_ends, p.structural
        );
        if let Ok(want) = std::env::var("CHAT_KILLER_TEST_TEMPLATE_TOKEN") {
            assert_eq!(names, std::slice::from_ref(&want), "stop token");
            assert!(!vocab.is_eog(stops[0]), "test model should not mark it EOG");
        }
        if let Ok(want) = std::env::var("CHAT_KILLER_TEST_TEMPLATE_THINK") {
            assert_eq!(p.think_start, want);
            assert_eq!(
                single_tokens(&model, &p.think_ends).len(),
                p.think_ends.len()
            );
        }
    }

    /// A whole Inkling-style reply, forced by a grammar, shows only its answer:
    /// no thinking, no structural tokens, nothing after the end token.
    ///   CHAT_KILLER_TEST_INKLING_MODEL=<Inkling-format model> cargo test -- --ignored inkling_reply
    #[test]
    #[ignore]
    fn inkling_reply_shows_only_the_answer() {
        use std::time::Duration;
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_INKLING_MODEL")
                .expect("set CHAT_KILLER_TEST_INKLING_MODEL"),
        );
        let (tx, rx) = mpsc::channel();
        let mut engine = Engine::start(tx);
        let auto = Placement {
            pref: DevicePref::Auto,
            single_gpu: false,
        };
        let params = ModelParams {
            max_tokens: 200,
            ctx_size: 2048,
            seed: 7,
            ..Default::default()
        };
        engine.load(1, 1, path, params.clone(), auto);
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Devices(_) => {}
                BackendEvent::LoadReady { load_id: 1, .. } => break,
                other => panic!("load failed: {other:?}"),
            }
        }
        let grammar = concat!(
            "root ::= <|message_model|> <|content_thinking|> \" hidden plan\" <|end_message|> ",
            "<|message_model|> <|content_text|> \" Paris is the capital\" <|end_message|> ",
            "<|content_model_end_sampling|> \" never shown\" [a-z ]*\n",
        );
        let opts = GenOpts {
            grammar: Some(grammar.into()),
            ..GenOpts::default()
        };
        let msgs = vec![ChatMsg {
            role: "user",
            content: "what is the capital of France?".into(),
            images: Vec::new(),
        }];
        engine.generate(1, 9, msgs, params, Arc::new(AtomicBool::new(false)), opts);
        let mut reply = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Token { text, .. } => reply.push_str(&text),
                BackendEvent::GenDone { error, .. } => {
                    assert!(error.is_none(), "generation failed: {error:?}");
                    break;
                }
                _ => {}
            }
        }
        println!("shown: {reply:?}");
        assert_eq!(reply.trim(), "Paris is the capital");
        // A raw reply (a tool call) shows everything, past the end marker too.
        let opts = GenOpts {
            grammar: Some(grammar.into()),
            raw: true,
            ..GenOpts::default()
        };
        let msgs = vec![ChatMsg {
            role: "user",
            content: "again".into(),
            images: Vec::new(),
        }];
        let params = ModelParams {
            max_tokens: 60,
            ctx_size: 2048,
            seed: 7,
            ..Default::default()
        };
        engine.generate(1, 10, msgs, params, Arc::new(AtomicBool::new(false)), opts);
        let mut raw = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Token { text, .. } => raw.push_str(&text),
                BackendEvent::GenDone { error, .. } => {
                    assert!(error.is_none(), "generation failed: {error:?}");
                    break;
                }
                _ => {}
            }
        }
        println!("raw: {raw:?}");
        assert!(
            raw.contains("hidden plan") && raw.contains("never shown"),
            "{raw:?}"
        );
        engine.shutdown();
    }

    /// The same for a Qwen-style reply (ChatML, and a template that opens the
    /// reply inside <think>): the thinking is hidden, the answer shown, and the
    /// reply ends at the end-of-generation token.
    ///   CHAT_KILLER_TEST_QWEN_MODEL=<model with Qwen's template and tokens> cargo test -- --ignored qwen_reply
    #[test]
    #[ignore]
    fn qwen_reply_shows_only_the_answer() {
        use std::time::Duration;
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_QWEN_MODEL").expect("set CHAT_KILLER_TEST_QWEN_MODEL"),
        );
        let (tx, rx) = mpsc::channel();
        let mut engine = Engine::start(tx);
        let auto = Placement {
            pref: DevicePref::Auto,
            single_gpu: false,
        };
        let params = ModelParams {
            max_tokens: 200,
            ctx_size: 2048,
            seed: 7,
            ..Default::default()
        };
        engine.load(1, 1, path, params.clone(), auto);
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Devices(_) => {}
                BackendEvent::LoadReady { load_id: 1, .. } => break,
                other => panic!("load failed: {other:?}"),
            }
        }
        // The prompt already ends with <think>, so the model starts thinking.
        // 151668 is </think> in Qwen 3 / 4 files. A grammar can't produce an
        // end-of-generation token like <|im_end|> before it is complete, so it
        // ends after the answer; llama.cpp then only allows end-of-generation.
        let grammar = "root ::= \" hidden plan\" <[151668]> \" Paris is the capital\"\n";
        let opts = GenOpts {
            grammar: Some(grammar.into()),
            ..GenOpts::default()
        };
        let msgs = vec![ChatMsg {
            role: "user",
            content: "what is the capital of France?".into(),
            images: Vec::new(),
        }];
        engine.generate(1, 9, msgs, params, Arc::new(AtomicBool::new(false)), opts);
        let mut reply = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Token { text, .. } => reply.push_str(&text),
                BackendEvent::GenDone { error, .. } => {
                    assert!(error.is_none(), "generation failed: {error:?}");
                    break;
                }
                _ => {}
            }
        }
        println!("shown: {reply:?}");
        assert_eq!(reply.trim(), "Paris is the capital");
        engine.shutdown();
    }

    #[test]
    fn stop_cleaning() {
        let got = clean_stops(vec![
            "<|im_end|>".into(),
            " <|im_end|>\n".into(),
            "\n".into(),
            "end".into(),
            "[/INST]".into(),
            "".into(),
        ]);
        assert_eq!(got, ["<|im_end|>", "[/INST]"]);
    }

    /// End-to-end check with a real GGUF file:
    ///   CHAT_KILLER_TEST_MODEL=/path/model.gguf cargo test -- --ignored engine
    /// Optionally CHAT_KILLER_TEST_MODEL2 for a second, different model, and
    /// CHAT_KILLER_TEST_KV for the KV cache type (e.g. q4_0).
    #[test]
    #[ignore]
    fn engine_round_trip() {
        use std::time::Duration;
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_MODEL").expect("set CHAT_KILLER_TEST_MODEL"),
        );
        let (tx, rx) = mpsc::channel();
        let mut engine = Engine::start(tx);
        let auto = Placement {
            pref: DevicePref::Auto,
            single_gpu: false,
        };
        let params = ModelParams {
            max_tokens: 24,
            ctx_size: 1024,
            seed: 7,
            kv_cache: std::env::var("CHAT_KILLER_TEST_KV").unwrap_or_else(|_| "f16".into()),
            ..Default::default()
        };
        engine.load(1, 1, path.clone(), params.clone(), auto.clone());
        let mut ready = 0;
        while ready < 1 {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Devices(_) => {}
                BackendEvent::LoadReady { load_id: 1, .. } => ready += 1,
                other => panic!("load failed: {other:?}"),
            }
        }
        let mut convo = vec![
            ChatMsg {
                role: "system",
                content: "Be brief.".into(),
                images: Vec::new(),
            },
            ChatMsg {
                role: "user",
                content: "hello world".into(),
                images: Vec::new(),
            },
        ];
        let collect = |rx: &Receiver<BackendEvent>, id: u64| -> String {
            let mut reply = String::new();
            loop {
                match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                    BackendEvent::Token { gen_id, text } if gen_id == id => reply.push_str(&text),
                    BackendEvent::GenDone { gen_id, error } if gen_id == id => {
                        assert!(error.is_none(), "generation failed: {error:?}");
                        return reply;
                    }
                    other => panic!("unexpected event {other:?}"),
                }
            }
        };
        for round in 0..2u64 {
            let cancel = Arc::new(AtomicBool::new(false));
            engine.generate(
                1,
                round,
                convo.clone(),
                params.clone(),
                cancel,
                GenOpts::default(),
            );
            let reply = collect(&rx, round);
            assert!(!reply.is_empty());
            convo.push(ChatMsg {
                role: "assistant",
                content: reply,
                images: Vec::new(),
            });
            convo.push(ChatMsg {
                role: "user",
                content: "and then?".into(),
                images: Vec::new(),
            });
        }
        // A second model in another slot, loaded alongside the first.
        let path2 = std::env::var("CHAT_KILLER_TEST_MODEL2")
            .map(PathBuf::from)
            .unwrap_or(path);
        engine.load(
            2,
            2,
            path2,
            params.clone(),
            Placement {
                pref: DevicePref::Auto,
                single_gpu: true,
            },
        );
        match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
            BackendEvent::LoadReady { load_id: 2, .. } => {}
            other => panic!("second load failed: {other:?}"),
        }
        engine.generate(
            2,
            20,
            convo.clone(),
            params.clone(),
            Arc::new(AtomicBool::new(false)),
            GenOpts::default(),
        );
        assert!(!collect(&rx, 20).is_empty());
        engine.generate(
            1,
            21,
            convo.clone(),
            params.clone(),
            Arc::new(AtomicBool::new(false)),
            GenOpts::default(),
        );
        assert!(!collect(&rx, 21).is_empty());
        // Cancelling stops a reply early and reports no error.
        let cancel = Arc::new(AtomicBool::new(false));
        let big = ModelParams {
            max_tokens: -1,
            ..params.clone()
        };
        engine.generate(1, 9, convo.clone(), big, cancel.clone(), GenOpts::default());
        let mut got = 0;
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Token { .. } => {
                    got += 1;
                    if got == 3 {
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                BackendEvent::GenDone { gen_id: 9, error } => {
                    assert!(error.is_none());
                    break;
                }
                other => panic!("unexpected event {other:?}"),
            }
        }
        assert!(got < 50, "cancel did not stop generation ({got} pieces)");
        // Unloaded slots refuse work; shutdown frees everything.
        engine.unload(2);
        engine.generate(
            2,
            30,
            convo,
            params,
            Arc::new(AtomicBool::new(false)),
            GenOpts::default(),
        );
        match rx.recv_timeout(Duration::from_secs(10)).unwrap() {
            BackendEvent::GenDone {
                gen_id: 30,
                error: Some(_),
            } => {}
            other => panic!("unexpected event {other:?}"),
        }
        engine.shutdown();
    }

    #[test]
    fn utf8_stream_splits_characters() {
        let mut s = Utf8Stream::default();
        let bytes = "héllo €".as_bytes();
        let mut out = String::new();
        for b in bytes {
            if let Some(t) = s.push(&[*b]) {
                out.push_str(&t);
            }
        }
        assert_eq!(out, "héllo €");
    }

    /// A BMP image of `w`×`h` pixels in one colour.
    fn bmp(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let row = (w * 3).div_ceil(4) * 4;
        let size = 54 + row * h;
        let mut v = Vec::new();
        v.extend_from_slice(b"BM");
        for n in [size, 0, 54, 40] {
            v.extend_from_slice(&n.to_le_bytes());
        }
        v.extend_from_slice(&(w as i32).to_le_bytes());
        v.extend_from_slice(&(h as i32).to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&24u16.to_le_bytes());
        for n in [0u32, row * h, 2835, 2835, 0, 0] {
            v.extend_from_slice(&n.to_le_bytes());
        }
        for _ in 0..h {
            for x in 0..row {
                v.push(if x < w * 3 {
                    rgb[2 - (x % 3) as usize]
                } else {
                    0
                });
            }
        }
        v
    }

    #[test]
    fn images_in_the_prompt() {
        let path = |s: &str| PathBuf::from(s);
        let msgs = [
            ChatMsg {
                role: "user",
                content: "look <__media__>".into(),
                images: vec![path("a.png"), path("b.png")],
            },
            ChatMsg {
                role: "user",
                content: String::new(),
                images: vec![path("c.png")],
            },
        ];
        let seen = with_images(&msgs, true);
        assert_eq!(seen[0].content, "<__media__>\n<__media__>\nlook <_media_>");
        assert_eq!(seen[1].content, "<__media__>");
        assert!(seen.iter().all(|m| m.images.is_empty()));
        let unseen = with_images(&msgs, false);
        assert_eq!(unseen[1].content, UNSEEN_IMAGE);
        assert!(!unseen[0].content.contains("<__media__>"));
    }

    #[test]
    fn finds_the_projector_next_to_the_model() {
        let dir = std::env::temp_dir().join(format!("ck-proj-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("gemma-3-4b-it-Q4_K_M.gguf");
        std::fs::write(&model, b"x").unwrap();
        assert_eq!(find_projector(&model, "").unwrap(), None);
        for f in [
            "mmproj-Qwen2.5-VL-7B-f16.gguf",
            "gemma-3-4b-it-mmproj-f16.gguf",
            "notes.txt",
        ] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        assert_eq!(
            find_projector(&model, "").unwrap(),
            Some(dir.join("gemma-3-4b-it-mmproj-f16.gguf"))
        );
        assert_eq!(find_projector(&model, "none").unwrap(), None);
        assert_eq!(find_projector(&model, " NONE ").unwrap(), None);
        let other = dir.join("mmproj-Qwen2.5-VL-7B-f16.gguf");
        assert_eq!(
            find_projector(&model, &other.to_string_lossy()).unwrap(),
            Some(other)
        );
        assert!(find_projector(&model, "/no/such/mmproj.gguf").is_err());
        // A projector isn't loaded as a model's projector itself.
        assert_eq!(
            find_projector(&dir.join("gemma-3-4b-it-mmproj-f16.gguf"), "").unwrap(),
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Needs a small model with a vision projector next to it:
    ///   CHAT_KILLER_TEST_VISION=/path/model.gguf cargo test -- --ignored vision
    #[test]
    #[ignore]
    fn vision_model_sees_images() {
        use std::time::Duration;
        let path = PathBuf::from(
            std::env::var("CHAT_KILLER_TEST_VISION").expect("set CHAT_KILLER_TEST_VISION"),
        );
        let dir = std::env::temp_dir().join(format!("ck-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let red = dir.join("red.bmp");
        let blue = dir.join("blue.bmp");
        let broken = dir.join("broken.png");
        std::fs::write(&red, bmp(40, 30, [255, 0, 0])).unwrap();
        std::fs::write(&blue, bmp(24, 24, [0, 0, 255])).unwrap();
        std::fs::write(&broken, b"not an image").unwrap();

        let (tx, rx) = mpsc::channel();
        let mut engine = Engine::start(tx);
        let place = Placement {
            pref: DevicePref::Auto,
            single_gpu: false,
        };
        let params = ModelParams {
            max_tokens: 12,
            ctx_size: 2048,
            seed: 7,
            ..Default::default()
        };
        let load = |engine: &mut Engine, id: u64, p: &ModelParams| -> Vision {
            engine.load(1, id, path.clone(), p.clone(), place.clone());
            loop {
                match rx.recv_timeout(Duration::from_secs(120)).unwrap() {
                    BackendEvent::Devices(_) => {}
                    BackendEvent::LoadReady { vision, .. } => return vision,
                    other => panic!("load failed: {other:?}"),
                }
            }
        };
        // (reply, prompt tokens, image tokens, error)
        let run = |engine: &Engine, id: u64, msgs: Vec<ChatMsg>| {
            let cancel = Arc::new(AtomicBool::new(false));
            engine.generate(1, id, msgs, params.clone(), cancel, GenOpts::default());
            let (mut reply, mut tokens, mut media) = (String::new(), 0, 0);
            loop {
                match rx.recv_timeout(Duration::from_secs(120)).unwrap() {
                    BackendEvent::Token { gen_id, text } if gen_id == id => reply.push_str(&text),
                    BackendEvent::PromptTokens {
                        gen_id,
                        tokens: t,
                        media: m,
                    } if gen_id == id => (tokens, media) = (t, m),
                    BackendEvent::GenDone { gen_id, error } if gen_id == id => {
                        return (reply, tokens, media, error);
                    }
                    _ => {}
                }
            }
        };
        let user = |text: &str, images: Vec<PathBuf>| ChatMsg {
            role: "user",
            content: text.into(),
            images,
        };
        let vision = load(&mut engine, 1, &params);
        assert!(matches!(vision, Vision::Ready(_)), "{vision:?}");

        let mut convo = vec![user("what is this?", vec![red.clone()])];
        let (reply, tokens, media, error) = run(&engine, 1, convo.clone());
        assert_eq!(error, None);
        assert!(media > 0 && tokens > media, "{tokens} {media}");
        // The next turn reuses the image already in the cache.
        convo.push(ChatMsg {
            role: "assistant",
            content: reply,
            images: Vec::new(),
        });
        convo.push(user("and this one?", vec![blue.clone()]));
        let (_, tokens2, media2, error) = run(&engine, 2, convo.clone());
        assert_eq!(error, None);
        assert!(media2 > media && tokens2 > tokens, "{tokens2} {media2}");
        // Leaving out the first image: the cache is cut before it.
        let (_, _, media3, error) = run(&engine, 3, convo[2..].to_vec());
        assert_eq!(error, None);
        assert_eq!(media3, media2 - media);
        // Several images in one message, and the same image twice.
        let (_, _, media4, error) = run(
            &engine,
            4,
            vec![user(
                "compare",
                vec![red.clone(), blue.clone(), red.clone()],
            )],
        );
        assert_eq!(error, None);
        assert_eq!(media4, media2 + media);
        // A file that isn't an image.
        let (_, _, _, error) = run(&engine, 5, vec![user("?", vec![broken.clone()])]);
        let error = error.unwrap();
        assert!(
            error.contains("cannot read the image broken.png: it isn't"),
            "{error}"
        );
        // ...and the model carries on after it.
        let (_, _, _, error) = run(&engine, 6, vec![user("hi", vec![blue.clone()])]);
        assert_eq!(error, None);

        // Without its projector, the model is told an image was left out.
        let none = ModelParams {
            mmproj: "none".into(),
            ..params.clone()
        };
        assert_eq!(load(&mut engine, 2, &none), Vision::None);
        let (_, tokens, media, error) = run(&engine, 7, vec![user("what is this?", vec![red])]);
        assert_eq!(error, None);
        assert!(media == 0 && tokens > 10);
        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
