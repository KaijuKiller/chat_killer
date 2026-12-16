//! chat_killer — an IRC-style terminal chat client for local LLMs.
//!
//! Load GGUF models (run by the built-in llama.cpp engine) by dragging the file
//! into the terminal, or pull / chat with Ollama models.

#[cfg(feature = "agent")]
mod agent;
mod app;
mod backend;
mod clipboard;
mod config;
mod deps;
mod desktop;
mod editor;
mod engine;
mod form;
mod palette;
mod pictures;
mod select;
mod session;
#[cfg(feature = "agent")]
mod sources;
mod theme;
mod ui;
mod util;

use app::App;
use config::Paths;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use std::io::{self, Stdout};
use std::process::ExitCode;
use std::time::{Duration, Instant};

type Term = Terminal<CrosstermBackend<Stdout>>;

/// The llama.cpp revision built in (first 7 characters of the commit).
const LLAMA_CPP_COMMIT: &str = {
    let full = include_str!("../vendor/llama-cpp-sys-2/LLAMA_CPP_COMMIT").as_bytes();
    match std::str::from_utf8(full.split_at(7).0) {
        Ok(s) => s,
        Err(_) => "unknown",
    }
};

const TICK: Duration = Duration::from_millis(120);

fn setup_terminal(mouse: bool) -> io::Result<Term> {
    enable_raw_mode()?;
    let mut out = io::stdout();
    execute!(out, EnterAlternateScreen, EnableBracketedPaste)?;
    if mouse {
        execute!(out, EnableMouseCapture)?;
    }
    Terminal::new(CrosstermBackend::new(out))
}

/// The original stderr, saved while it is redirected to engine.log.
#[cfg(unix)]
static SAVED_STDERR: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// Send stderr (where llama.cpp writes its progress and diagnostics) to a log
/// file, so it can't draw over the interface.
fn redirect_stderr(log: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::fd::IntoRawFd;
        let Ok(file) = std::fs::File::create(log) else {
            return;
        };
        let fd = file.into_raw_fd();
        // SAFETY: dup/dup2 on valid descriptors we own.
        unsafe {
            let saved = libc::dup(2);
            if saved >= 0 && libc::dup2(fd, 2) >= 0 {
                SAVED_STDERR.store(saved, std::sync::atomic::Ordering::SeqCst);
            }
            libc::close(fd);
        }
    }
    #[cfg(not(unix))]
    let _ = log;
}

fn restore_stderr() {
    #[cfg(unix)]
    {
        let saved = SAVED_STDERR.swap(-1, std::sync::atomic::Ordering::SeqCst);
        if saved >= 0 {
            // SAFETY: restoring the descriptor saved by redirect_stderr.
            unsafe {
                libc::dup2(saved, 2);
                libc::close(saved);
            }
        }
    }
}

fn restore_terminal() {
    restore_stderr();
    let mut out = io::stdout();
    let _ = execute!(
        out,
        DisableMouseCapture,
        DisableBracketedPaste,
        LeaveAlternateScreen
    );
    let _ = disable_raw_mode();
    let _ = execute!(out, ratatui::crossterm::cursor::Show);
}

fn print_usage() {
    println!(
        "{} {} — IRC-style terminal chat for local LLMs (built-in llama.cpp engine, plus Ollama)\n\n\
         USAGE:\n    {app} [model.gguf]\n    {app} --selftest <model.gguf>   check the engine without the interface\n    \
         {app} --install-desktop           add it to your applications menu (--uninstall-desktop removes it)\n\n\
         Drag & drop or paste a .gguf file into the window to load it; F4 opens the Ollama browser.\n\
         Press F1 inside the app for all keys and commands.\n\n\
         Data directory: $CHAT_KILLER_HOME, else $XDG_DATA_HOME/chat_killer or ~/.local/share/chat_killer\n\
         (%APPDATA%\\chat_killer on Windows).{agent}",
        util::APP_NAME,
        env!("CARGO_PKG_VERSION"),
        app = util::APP_NAME,
        agent = if cfg!(feature = "agent") {
            "\n\nAgent build: in a chat, /agent <folder> lets the model read files in that folder."
        } else {
            ""
        }
    );
}

/// Load a model on the built-in engine, generate a short reply and report
/// where it ran. llama.cpp's own diagnostics are printed too (stderr).
fn selftest(model: &std::path::Path) -> ExitCode {
    use backend::{BackendEvent, ChatMsg};
    use engine::{DevicePref, Engine, Placement};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    println!(
        "{} {} self-test: {}",
        util::APP_NAME,
        env!("CARGO_PKG_VERSION"),
        model.display()
    );
    let (tx, rx) = std::sync::mpsc::channel();
    let mut engine = Engine::start(tx);
    match rx.recv() {
        Ok(BackendEvent::Devices(gpus)) if gpus.is_empty() => {
            println!("[ok] no GPU found — models run on the CPU")
        }
        Ok(BackendEvent::Devices(gpus)) => {
            for (i, g) in gpus.iter().enumerate() {
                println!(
                    "[ok] GPU {}: {} ({}), {:.1} of {:.1} GB free",
                    i + 1,
                    g.name,
                    g.backend,
                    g.free as f64 / 1073741824.0,
                    g.total as f64 / 1073741824.0
                );
            }
        }
        _ => {}
    }
    // The GPU setting from config.json applies here too.
    let gpu = config::Paths::discover()
        .ok()
        .and_then(|p| config::Config::load(&p.config).ok())
        .map(|c| c.server.gpu)
        .unwrap_or_else(|| "auto".into());
    let params = config::ModelParams {
        max_tokens: 24,
        seed: 1,
        ctx_size: 2048,
        ..Default::default()
    };
    let start = Instant::now();
    let placement = Placement {
        pref: DevicePref::parse(&gpu),
        single_gpu: false,
    };
    engine.load(1, 1, model.to_path_buf(), params.clone(), placement);
    let sees = loop {
        match rx.recv() {
            Ok(BackendEvent::LoadReady { device, vision, .. }) => {
                println!(
                    "[ok] model loaded in {:.1}s, running on {device}",
                    start.elapsed().as_secs_f64()
                );
                match &vision {
                    engine::Vision::None => {}
                    engine::Vision::Ready(name) => println!("[ok] it can see images ({name})"),
                    engine::Vision::Failed(why) => println!("[!!] it can't see images: {why}"),
                }
                break matches!(vision, engine::Vision::Ready(_));
            }
            Ok(BackendEvent::LoadFailed { error, .. }) => {
                println!("[FAILED] {error}");
                return ExitCode::FAILURE;
            }
            Ok(_) => {}
            Err(_) => return ExitCode::FAILURE,
        }
    };
    // A vision model also gets a small picture: a red square.
    let picture =
        std::env::temp_dir().join(format!("chat_killer-selftest-{}.bmp", std::process::id()));
    let images = if sees && std::fs::write(&picture, test_bmp()).is_ok() {
        vec![picture.clone()]
    } else {
        Vec::new()
    };
    let messages = vec![ChatMsg {
        role: "user",
        content: if images.is_empty() {
            "Say hello in one short sentence.".into()
        } else {
            "What colour is this picture? Answer in one short sentence.".into()
        },
        images,
    }];
    let cancel = Arc::new(AtomicBool::new(false));
    let start = Instant::now();
    engine.generate(
        1,
        1,
        messages,
        params.clone(),
        cancel,
        // Show everything: a thinking model's reply starts hidden otherwise.
        engine::GenOpts {
            raw: true,
            ..engine::GenOpts::default()
        },
    );
    let mut pieces = 0usize;
    print!("[..] reply: ");
    loop {
        match rx.recv() {
            Ok(BackendEvent::Token { text, .. }) => {
                pieces += 1;
                print!("{text}");
                let _ = std::io::Write::flush(&mut io::stdout());
            }
            Ok(BackendEvent::PromptTokens { media, .. }) if media > 0 => {
                print!("(the picture took {media} tokens) ");
            }
            Ok(BackendEvent::GenDone { error: None, .. }) => break,
            Ok(BackendEvent::GenDone { error: Some(e), .. }) => {
                let _ = std::fs::remove_file(&picture);
                println!("\n[FAILED] {e}");
                return ExitCode::FAILURE;
            }
            _ => {}
        }
    }
    let _ = std::fs::remove_file(&picture);
    let secs = start.elapsed().as_secs_f64();
    println!(
        "\n[ok] {pieces} tokens in {secs:.2}s ({:.1} tok/s)",
        pieces as f64 / secs.max(1e-6)
    );
    #[cfg(feature = "agent")]
    {
        // Agent build: force one tool call through the grammar and check it
        // parses. Even a model with random weights must produce a valid call.
        let messages = vec![ChatMsg {
            role: "user",
            content: "List the files in the workspace.".into(),
            images: Vec::new(),
        }];
        let opts = engine::GenOpts {
            grammar: Some(agent::grammar(session::AgentMode::Read)),
            trigger: None,
            stop: vec![agent::TOOL_CLOSE.into()],
            special: true,
            raw: true,
            resume: None,
        };
        let p = config::ModelParams {
            max_tokens: 1024,
            ..params
        };
        engine.generate(1, 2, messages, p, Arc::new(AtomicBool::new(false)), opts);
        let mut reply = String::new();
        loop {
            match rx.recv() {
                Ok(BackendEvent::Token { text, .. }) => reply.push_str(&text),
                Ok(BackendEvent::GenDone { error: None, .. }) => break,
                Ok(BackendEvent::GenDone { error: Some(e), .. }) => {
                    println!("[FAILED] tool call: {e}");
                    return ExitCode::FAILURE;
                }
                _ => {}
            }
        }
        match agent::parse_call(&reply, session::AgentMode::Read) {
            Some(Ok(call)) => {
                println!("[ok] grammar-checked tool call: {}", agent::describe(&call))
            }
            other => {
                println!("[FAILED] tool call did not parse ({other:?}): {reply}");
                return ExitCode::FAILURE;
            }
        }
    }
    engine.shutdown();
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    // Another llama.cpp install may set GGML_BACKEND_PATH; ggml would then load
    // that (incompatible) backend into this process. Only ours are used.
    // SAFETY: called first thing in main, before any other thread exists.
    unsafe { std::env::remove_var("GGML_BACKEND_PATH") };
    theme::detect();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    for (flag, run) in [
        (
            "--install-desktop",
            desktop::install as fn() -> Result<String, String>,
        ),
        ("--uninstall-desktop", desktop::uninstall),
    ] {
        if args.iter().any(|a| a == flag) {
            return match run() {
                Ok(msg) => {
                    println!("{msg}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{}: {e}", util::APP_NAME);
                    ExitCode::FAILURE
                }
            };
        }
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!(
            "{} {} (llama.cpp {})",
            util::APP_NAME,
            env!("CARGO_PKG_VERSION"),
            LLAMA_CPP_COMMIT
        );
        return ExitCode::SUCCESS;
    }

    if args.first().map(String::as_str) == Some("--selftest") {
        return match args.get(1) {
            Some(model) => selftest(std::path::Path::new(model)),
            None => {
                eprintln!("usage: chat_killer --selftest <model.gguf>");
                ExitCode::FAILURE
            }
        };
    }

    let paths = match Paths::discover() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("chat_killer: cannot create data directory: {e}");
            return ExitCode::FAILURE;
        }
    };
    redirect_stderr(&paths.engine_log);
    let mut app = App::new(paths);

    if let Some(arg) = args.first() {
        match util::parse_dropped_gguf(arg) {
            Some(paths) => {
                let p = std::fs::canonicalize(&paths[0]).unwrap_or_else(|_| paths[0].clone());
                app.open_load_form(backend::ModelSource::Gguf(p));
            }
            None => {
                restore_stderr();
                eprintln!("chat_killer: not an existing .gguf file: {arg}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Restore the terminal even if we panic.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal();
        default_hook(info);
    }));

    let mut terminal = match setup_terminal(app.cfg.server.mouse) {
        Ok(t) => t,
        Err(e) => {
            restore_terminal();
            eprintln!("chat_killer: cannot initialise terminal: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Ask the terminal how it draws pictures (before reading any input).
    app.pictures.detect(&app.cfg.server.images);

    let result = run(&mut terminal, &mut app);
    app.shutdown();
    restore_terminal();

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("chat_killer: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(terminal: &mut Term, app: &mut App) -> io::Result<()> {
    let mut dirty = true;
    let mut last_tick = Instant::now();
    palette::listen();
    while !app.should_quit {
        if app.drain_backend() {
            dirty = true;
        }
        if palette::reload_if_asked() {
            dirty = true;
        }
        if last_tick.elapsed() >= TICK {
            last_tick = Instant::now();
            app.tick = app.tick.wrapping_add(1);
            // Animate spinners / clocks / flash expiry at the tick rate.
            dirty = true;
        }
        if app.mouse_changed {
            app.mouse_changed = false;
            if app.cfg.server.mouse {
                execute!(io::stdout(), EnableMouseCapture)?;
            } else {
                execute!(io::stdout(), DisableMouseCapture)?;
            }
        }
        if dirty {
            terminal.draw(|f| ui::draw(f, app))?;
            dirty = false;
        }
        let timeout = TICK
            .saturating_sub(last_tick.elapsed())
            .min(Duration::from_millis(30));
        if event::poll(timeout)? {
            // Drain all pending input before redrawing (keeps fast pastes/typing smooth).
            loop {
                let ev = event::read()?;
                app.on_event(ev);
                if app.should_quit || !event::poll(Duration::ZERO)? {
                    break;
                }
            }
            dirty = true;
        }
    }
    Ok(())
}

/// A 32×32 red BMP image, for the self-test of vision models.
fn test_bmp() -> Vec<u8> {
    let (w, h) = (32u32, 32u32);
    let size = 54 + w * h * 3;
    let mut v = b"BM".to_vec();
    for n in [size, 0, 54, 40, w, h] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&24u16.to_le_bytes());
    for n in [0u32, w * h * 3, 2835, 2835, 0, 0] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    for _ in 0..w * h {
        v.extend_from_slice(&[0, 0, 255]); // blue, green, red
    }
    v
}
