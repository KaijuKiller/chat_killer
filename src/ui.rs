//! Rendering. Everything is laid out from the current terminal size on every
//! frame, so the interface reflows automatically when the window is resized.

use crate::app::{App, Focus, Modal};
use crate::backend::{ModelSource, SlotState};
use crate::form::Form;
use crate::select::LineMeta;
use crate::session::{Role, Session};
use crate::theme::{nt, th};
use crate::util::{self, Join, fmt_hm, str_width, truncate, wrap_joined};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Scrollbar,
    ScrollbarOrientation, ScrollbarState, Wrap,
};

// Accents come from `theme::th()`, the neutral colours from `theme::nt()`.

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

fn s(fg: Color) -> Style {
    Style::new().fg(fg)
}

fn spinner(app: &App) -> &'static str {
    SPINNER[app.tick % SPINNER.len()]
}

pub fn draw(f: &mut Frame, app: &mut App) {
    draw_screen(f, app);
    bar_contrast(f);
}

/// Text on the bars in the colours a theme gives it there: the bright
/// themes' bars are lighter, so their hints and separators need lighter
/// colours than on the background (the classic themes change nothing).
fn bar_contrast(f: &mut Frame) {
    let (bar, dim, mid) = (th().dark, nt().dim, th().mid);
    let (bar_dim, bar_mid) = (nt().bar_dim, nt().bar_mid);
    if bar_dim == dim && bar_mid == mid {
        return;
    }
    for cell in f.buffer_mut().content.iter_mut() {
        if cell.bg == bar {
            if cell.fg == dim {
                cell.fg = bar_dim;
            } else if cell.fg == mid {
                cell.fg = bar_mid;
            }
        }
    }
}

fn draw_screen(f: &mut Frame, app: &mut App) {
    let area = f.area();
    f.render_widget(
        Block::new().style(Style::new().bg(nt().bg).fg(nt().fg)),
        area,
    );
    if area.width < 24 || area.height < 5 {
        f.render_widget(
            Paragraph::new("window too small")
                .style(s(th().bright))
                .wrap(Wrap { trim: true }),
            area,
        );
        return;
    }

    let [top, middle, status, input] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(area);

    draw_topic(f, app, top);
    let sidebar = app.sidebar_shown(area.width);
    let place = panel_place(app, middle, sidebar);
    let sections = place.map(|_| agent_sections(app));
    // The bottom strip spans the whole width, under the sidebar and chat.
    let middle = match (place, &sections) {
        (Some(PanelPlace::Bottom), Some(secs)) => {
            let h = bottom_height(secs).min(middle.height / 2);
            let [rest, strip] =
                Layout::vertical([Constraint::Min(1), Constraint::Length(h)]).areas(middle);
            draw_panel_bottom(f, strip, secs);
            rest
        }
        _ => middle,
    };
    let middle = match (place, &sections) {
        (Some(PanelPlace::Right), Some(secs)) => {
            let w = (area.width * 22 / 100).clamp(30, 44);
            let [rest, panel] =
                Layout::horizontal([Constraint::Min(1), Constraint::Length(w)]).areas(middle);
            let block = Block::new()
                .borders(Borders::LEFT)
                .border_style(s(th().border));
            let inner = block.inner(panel);
            f.render_widget(block, panel);
            draw_sections(f, inner, secs);
            rest
        }
        _ => middle,
    };
    let chat_area = if sidebar {
        let w = (area.width * 22 / 100).clamp(18, 34).min(area.width / 2);
        let [sb, chat] =
            Layout::horizontal([Constraint::Length(w), Constraint::Min(1)]).areas(middle);
        let stacked = match (place, &sections) {
            (Some(PanelPlace::Stacked), Some(secs)) => Some(secs.as_slice()),
            _ => None,
        };
        draw_sidebar(f, app, sb, stacked);
        chat
    } else {
        app.hit.sessions = Rect::default();
        app.hit.models = Rect::default();
        middle
    };
    draw_chat(f, app, chat_area);
    draw_status(f, app, status);
    draw_input(f, app, input);

    if app.modal.is_some() {
        draw_modal(f, app, area);
    }
    draw_menu(f, app, area);
}

/// The right-click menu, at the mouse (moved in if it would stick out).
fn draw_menu(f: &mut Frame, app: &mut App, area: Rect) {
    let Some(menu) = &mut app.menu else { return };
    let w = menu
        .items
        .iter()
        .map(|(_, l)| str_width(l))
        .max()
        .unwrap_or(4) as u16
        + 4;
    let h = menu.items.len() as u16 + 2;
    let r = Rect {
        x: menu.x.min(area.right().saturating_sub(w)),
        y: menu.y.min(area.bottom().saturating_sub(h)),
        width: w.min(area.width),
        height: h.min(area.height),
    };
    menu.rect = r;
    f.render_widget(Clear, r);
    let block = Block::bordered()
        .border_type(BorderType::Plain)
        .border_style(s(th().accent))
        .style(Style::new().bg(nt().bg).fg(nt().fg));
    let inner = block.inner(r);
    f.render_widget(block, r);
    let lines: Vec<Line> = menu
        .items
        .iter()
        .enumerate()
        .map(|(i, (_, label))| {
            let style = if i == menu.sel {
                Style::new()
                    .bg(th().accent)
                    .fg(th().on_accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                s(nt().fg)
            };
            Line::styled(format!(" {label:<width$} ", width = w as usize - 4), style)
        })
        .collect();
    f.render_widget(Paragraph::new(lines), inner);
}

// ---------------------------------------------------------------- top bar

fn draw_topic(f: &mut Frame, app: &App, area: Rect) {
    let bar = Style::new().bg(th().dark).fg(nt().fg);
    let mut spans = vec![
        Span::styled(
            format!(" {} ", util::APP_NAME),
            Style::new()
                .bg(th().accent)
                .fg(th().on_accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {}{} ", app.cur().marker(), app.cur().name),
            Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", s(th().mid)),
    ];
    let session = app.cur();
    if session.is_party() {
        // Multiplayer: every member with its state.
        for (i, m) in session.members.iter().enumerate() {
            if i > 0 {
                spans.push(Span::styled(", ", s(nt().dim)));
            }
            let speaking = app.generation.as_ref().is_some_and(|g| &g.speaker == m);
            let (dot, style) = match app.backend.slot(m) {
                Some(sl) if sl.is_ready() && speaking => {
                    (spinner(app).to_string(), Style::new().fg(th().bright))
                }
                Some(sl) if sl.is_ready() => ("●".into(), Style::new().fg(th().bright)),
                Some(_) => (spinner(app).to_string(), Style::new().fg(nt().dim)),
                None => ("○".into(), Style::new().fg(nt().dim)),
            };
            spans.push(Span::styled(format!("{dot} "), style));
            spans.push(Span::styled(
                app.cfg.display_name(m),
                Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
            ));
        }
        let rounds = if session.rounds > 0 {
            format!(" · +{} rounds", session.rounds)
        } else {
            String::new()
        };
        spans.push(Span::styled(
            format!("  [multiplayer{rounds}]"),
            s(nt().dim),
        ));
    } else {
        match app.backend.slots.first() {
            None => spans.push(Span::styled(
                "no model loaded — drop a .gguf here or press F4 for Ollama",
                s(nt().dim),
            )),
            Some(sl) if !sl.is_ready() => {
                let SlotState::Loading { since } = sl.state else {
                    unreachable!()
                };
                spans.push(Span::styled(
                    format!(
                        "{} loading {} [{}] {}s",
                        spinner(app),
                        app.cfg.display_name(&sl.source),
                        sl.source.kind(),
                        since.elapsed().as_secs()
                    ),
                    s(th().bright),
                ));
            }
            Some(sl) => {
                let source = &sl.source;
                let p = app.cfg.params_for(source);
                spans.push(Span::styled("● ", s(th().bright)));
                let display = app.cfg.display_name(source);
                let real = source.name();
                spans.push(Span::styled(
                    display.clone(),
                    Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
                ));
                if display != real {
                    spans.push(Span::styled(format!(" ({real})"), s(nt().dim)));
                }
                spans.push(Span::styled(
                    format!(
                        " [{}] ctx {} · temp {} · top-p {}",
                        source.kind(),
                        p.ctx_size,
                        p.temperature,
                        p.top_p
                    ),
                    s(nt().dim),
                ));
                if app.backend.slots.len() > 1 {
                    spans.push(Span::styled(
                        format!(" +{} more loaded", app.backend.slots.len() - 1),
                        s(nt().dim),
                    ));
                }
            }
        }
    }
    if let Some(ag) = &session.agent {
        let ws = match util::home_dir() {
            Some(h) if ag.workspace.starts_with(&h) => {
                format!(
                    "~/{}",
                    ag.workspace
                        .strip_prefix(&h)
                        .map(|p| p.display().to_string())
                        .unwrap_or_default()
                )
            }
            _ => ag.workspace.display().to_string(),
        };
        let ask = if ag.ask { " · asks first" } else { "" };
        let sandbox = match (ag.mode, ag.sandbox) {
            (crate::session::AgentMode::Full, false) => " · NO SANDBOX",
            _ => "",
        };
        spans.push(Span::styled(
            format!("  [agent: {ws} · {}{ask}{sandbox}]", ag.mode.name()),
            s(th().bright),
        ));
    }
    let used: usize = spans.iter().map(|sp| sp.width()).sum();
    let help = " F1 help ";
    if used + help.len() < area.width as usize {
        spans.push(Span::raw(
            " ".repeat(area.width as usize - used - help.len()),
        ));
        spans.push(Span::styled(help, s(nt().dim)));
    }
    f.render_widget(Paragraph::new(Line::from(spans)).style(bar), area);
}

// ---------------------------------------------------------------- sidebar

fn header(title: &str, active: bool, width: u16) -> Paragraph<'static> {
    let style = if active {
        Style::new()
            .bg(th().accent)
            .fg(th().on_accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::new()
            .bg(th().dark)
            .fg(nt().white)
            .add_modifier(Modifier::BOLD)
    };
    let text = format!(" {title}");
    let pad = (width as usize).saturating_sub(str_width(&text));
    Paragraph::new(Line::from(format!("{text}{}", " ".repeat(pad)))).style(style)
}

// ---------------------------------------------------------------- agent panel

/// Where the agent panel is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PanelPlace {
    Right,
    Stacked,
    Bottom,
}

/// Where the agent panel goes for this chat and window, if anywhere. A
/// placement that doesn't fit falls back to the automatic choice: right on
/// wide windows, else below the chat, else under the sessions.
pub fn panel_place(app: &App, middle: Rect, sidebar: bool) -> Option<PanelPlace> {
    if !cfg!(feature = "agent") || !app.agent_panel_visible || !app.cur().is_agent() {
        return None;
    }
    let (w, h) = (middle.width, middle.height);
    let fits = |p: PanelPlace| match p {
        PanelPlace::Right => w >= 90,
        PanelPlace::Bottom => h >= 20,
        PanelPlace::Stacked => sidebar && h >= 20,
    };
    let chosen = match app.cfg.server.agent_panel.as_str() {
        "right" => Some(PanelPlace::Right),
        "stacked" => Some(PanelPlace::Stacked),
        "bottom" => Some(PanelPlace::Bottom),
        _ => None,
    };
    if let Some(p) = chosen.filter(|&p| fits(p)) {
        return Some(p);
    }
    if w >= 140 {
        return Some(PanelPlace::Right);
    }
    [PanelPlace::Bottom, PanelPlace::Stacked]
        .into_iter()
        .find(|&p| fits(p))
}

/// One part of the agent panel: a header (with a note on its right) and lines.
pub struct Section {
    pub(crate) title: &'static str,
    pub(crate) tag: String,
    pub(crate) lines: Vec<Line<'static>>,
}

/// "27.9k" style token counts.
pub(crate) fn fmt_tokens(n: u64) -> String {
    match n {
        0..=999 => n.to_string(),
        1000..=999_999 => format!("{:.1}k", n as f64 / 1000.0).replace(".0k", "k"),
        _ => format!("{:.1}M", n as f64 / 1_000_000.0).replace(".0M", "M"),
    }
}

/// A path with the home folder shown as ~.
fn tilde(p: &std::path::Path) -> String {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    match home.and_then(|h| p.strip_prefix(&h).ok().map(|r| r.to_path_buf())) {
        Some(r) if r.as_os_str().is_empty() => "~".into(),
        Some(r) => format!("~/{}", r.display()),
        None => p.display().to_string(),
    }
}

/// Sources exist only in the agent build; the normal build lists none.
#[cfg(not(feature = "agent"))]
struct SourceLine {
    name: String,
    lines: usize,
}

/// The agent panel's sections for the open (agent) chat.
pub fn agent_sections(app: &mut App) -> Vec<Section> {
    let Some(ag) = app.cur().agent.clone() else {
        return Vec::new();
    };
    let green = nt().ok;
    let sid = app.cur().id.clone();

    // AGENT: where it works and what it may do.
    let mut agent = vec![
        Line::styled(tilde(&ag.workspace), s(nt().white)),
        Line::from(vec![
            Span::styled("mode ", s(nt().dim)),
            Span::styled(
                ag.mode.name().to_string(),
                Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" · sandbox ", s(nt().dim)),
            if ag.sandbox {
                Span::styled("on", s(green))
            } else {
                Span::styled(
                    "OFF",
                    Style::new().fg(th().bright).add_modifier(Modifier::BOLD),
                )
            },
        ]),
    ];
    if ag.sandbox {
        let names = if ag.toolchains {
            app.toolchain_names
                .get_or_insert_with(|| {
                    #[cfg(feature = "agent")]
                    {
                        crate::agent::home_dir()
                            .map(|h| crate::agent::find_toolchains(&h).names(&h))
                            .unwrap_or_default()
                    }
                    #[cfg(not(feature = "agent"))]
                    Vec::new()
                })
                .join(", ")
        } else {
            String::new()
        };
        agent.push(Line::from(vec![
            Span::styled("tools: ", s(nt().dim)),
            if names.is_empty() {
                Span::styled("system only", s(nt().fg))
            } else {
                Span::styled(names, s(nt().fg))
            },
        ]));
    }
    if ag.ask {
        agent.push(Line::styled("asks before every tool", s(nt().dim)));
    }

    // CONTEXT: how full the context window is, and what's happening.
    let mut context = Vec::new();
    match app.usage.get(&sid) {
        Some(&(used, size)) if size > 0 => {
            let frac = (used as f64 / size as f64).clamp(0.0, 1.0);
            let bar_w = 10usize;
            let full = ((frac * bar_w as f64).round() as usize).min(bar_w);
            let color = if frac >= 0.85 {
                th().bright
            } else {
                th().accent
            };
            context.push(Line::from(vec![
                Span::styled("█".repeat(full), s(color)),
                Span::styled("░".repeat(bar_w - full), s(th().border)),
                Span::styled(
                    format!(" {} / {}", fmt_tokens(used), fmt_tokens(size)),
                    s(nt().white),
                ),
            ]));
        }
        Some(&(used, _)) => context.push(Line::styled(
            format!("{} tokens", fmt_tokens(used)),
            s(nt().white),
        )),
        None => context.push(Line::styled("measured after the next reply", s(nt().dim))),
    }
    let generating = app.generation.as_ref().filter(|g| g.session_id == sid);
    let wait = app.agent_wait.as_ref().filter(|w| w.session_id == sid);
    let step = generating
        .map(|g| g.agent_step)
        .or(wait.map(|w| w.step))
        .filter(|&n| n > 0);
    let mut activity = Vec::new();
    if let Some(n) = step {
        activity.push(Span::styled(
            format!("step {n}/{}", ag.max_steps),
            s(nt().white),
        ));
    }
    let doing = if let Some(w) = wait {
        Some(if w.ask.is_some() {
            "asked you for a source".to_string()
        } else if w.approving {
            format!("approve {}?", w.tool)
        } else {
            format!("running {}", w.tool)
        })
    } else {
        generating.map(|g| {
            if g.compact.is_some() {
                format!("summarising older messages · {} tok", g.tokens)
            } else if g.tokens == 0 {
                format!("thinking {}s", g.started.elapsed().as_secs())
            } else {
                format!("writing · {} tok", g.tokens)
            }
        })
    };
    if let Some(d) = doing {
        if !activity.is_empty() {
            activity.push(Span::styled(" · ", s(nt().dim)));
        }
        activity.push(Span::styled(d, s(nt().white)));
    }
    if activity.is_empty() {
        activity.push(Span::styled(
            format!("idle · up to {} steps", ag.max_steps),
            s(nt().dim),
        ));
    }
    context.push(Line::from(activity));

    // SOURCES: what the user gave the agent, newest first.
    const SOURCES_SHOWN: usize = 5;
    #[cfg(feature = "agent")]
    let srcs = app.sources_of(&sid).to_vec();
    #[cfg(not(feature = "agent"))]
    let srcs: Vec<SourceLine> = Vec::new();
    let mut sources = Vec::new();
    for src in srcs.iter().rev().take(SOURCES_SHOWN) {
        sources.push(Line::from(vec![
            Span::styled("¶ ", s(th().accent)),
            Span::styled(src.name.clone(), s(nt().fg)),
            Span::styled(format!(" {}l", src.lines), s(nt().dim)),
        ]));
    }
    if srcs.len() > SOURCES_SHOWN {
        sources.push(Line::styled(
            format!("… {} earlier (/sources)", srcs.len() - SOURCES_SHOWN),
            s(nt().dim),
        ));
    }
    if srcs.is_empty() {
        sources.push(Line::styled("none yet · /source adds one", s(nt().dim)));
    }
    let n_sources = srcs.len();

    // CHANGES: the files changed in this chat, newest first.
    let undo = &app.cur().undo;
    let mut changes = Vec::new();
    const SHOWN: usize = 5;
    for e in undo.iter().rev().take(SHOWN) {
        // "edit_file src/main.rs (+3 -1)" → "src/main.rs (+3 -1)"
        let what = match e.desc.split_once(' ') {
            Some((tool, rest)) if tool.contains('_') => rest,
            _ => e.desc.as_str(),
        };
        changes.push(Line::from(vec![
            Span::styled("✎ ", s(th().accent)),
            Span::styled(what.to_string(), s(nt().fg)),
        ]));
    }
    if undo.len() > SHOWN {
        changes.push(Line::styled(
            format!("… {} earlier (/changes)", undo.len() - SHOWN),
            s(nt().dim),
        ));
    }
    changes.push(Line::styled(
        if undo.is_empty() {
            "none yet"
        } else {
            "/undo takes it back"
        },
        s(nt().dim),
    ));

    vec![
        Section {
            title: "AGENT",
            tag: String::new(),
            lines: agent,
        },
        Section {
            title: "CONTEXT",
            tag: String::new(),
            lines: context,
        },
        Section {
            title: "CHANGES",
            tag: if undo.is_empty() {
                String::new()
            } else {
                undo.len().to_string()
            },
            lines: changes,
        },
        Section {
            title: "SOURCES",
            tag: if n_sources == 0 {
                String::new()
            } else {
                n_sources.to_string()
            },
            lines: sources,
        },
    ]
}

fn section_header(title: &str, tag: &str, width: u16) -> Paragraph<'static> {
    let left = format!(" {title}");
    let right = if tag.is_empty() {
        String::new()
    } else {
        format!("{tag} ")
    };
    let pad = (width as usize).saturating_sub(str_width(&left) + str_width(&right));
    Paragraph::new(Line::from(format!("{left}{}{right}", " ".repeat(pad)))).style(
        Style::new()
            .bg(th().dark)
            .fg(nt().white)
            .add_modifier(Modifier::BOLD),
    )
}

/// A line cut to `width` columns, ending in "…" when something was cut.
fn clip_line(line: &Line<'static>, width: usize) -> Line<'static> {
    let total: usize = line.spans.iter().map(|sp| str_width(&sp.content)).sum();
    if total <= width || width == 0 {
        return line.clone();
    }
    let mut left = width - 1;
    let mut spans = Vec::new();
    for sp in &line.spans {
        if left == 0 {
            break;
        }
        let text = truncate(&sp.content, left);
        let text = text.trim_end_matches('…').to_string();
        left = left.saturating_sub(str_width(&text));
        spans.push(Span::styled(text, sp.style));
    }
    spans.push(Span::styled("…", s(nt().dim)));
    Line::from(spans)
}

/// Lines a section needs: header, its lines, a blank line after.
fn section_height(sec: &Section) -> u16 {
    sec.lines.len() as u16 + 2
}

/// Draw sections one under another; what doesn't fit is cut off.
fn draw_sections(f: &mut Frame, area: Rect, secs: &[Section]) {
    let mut y = area.y;
    let bottom = area.y + area.height;
    for sec in secs {
        if y >= bottom {
            break;
        }
        f.render_widget(
            section_header(sec.title, &sec.tag, area.width),
            Rect::new(area.x, y, area.width, 1),
        );
        y += 1;
        for line in &sec.lines {
            if y >= bottom {
                break;
            }
            let w = area.width.saturating_sub(1);
            f.render_widget(
                Paragraph::new(clip_line(line, w as usize)),
                Rect::new(area.x + 1, y, w, 1),
            );
            y += 1;
        }
        y += 1;
    }
}

/// Height of the bottom strip: the AGENT column, or CONTEXT over CHANGES.
fn bottom_height(secs: &[Section]) -> u16 {
    let col = |a: &[Section]| a.iter().map(section_height).sum::<u16>();
    let (left, right) = secs.split_at(1.min(secs.len()));
    // +1 for the top border, -1 for the last blank line.
    col(left).max(col(right)).clamp(4, 14)
}

/// The panel as a strip under the chat: AGENT | CONTEXT over CHANGES.
fn draw_panel_bottom(f: &mut Frame, area: Rect, secs: &[Section]) {
    let block = Block::new()
        .borders(Borders::TOP)
        .border_style(s(th().border));
    let inner = block.inner(area);
    f.render_widget(block, area);
    let (left, right) = secs.split_at(1.min(secs.len()));
    let [a, b] =
        Layout::horizontal([Constraint::Percentage(45), Constraint::Percentage(55)]).areas(inner);
    draw_sections(
        f,
        Rect::new(a.x, a.y, a.width.saturating_sub(1), a.height),
        left,
    );
    let sep = Block::new()
        .borders(Borders::LEFT)
        .border_style(s(th().border));
    let b_inner = sep.inner(b);
    f.render_widget(sep, b);
    draw_sections(f, b_inner, right);
}

fn draw_sidebar(f: &mut Frame, app: &mut App, area: Rect, stacked: Option<&[Section]>) {
    let block = Block::new()
        .borders(Borders::RIGHT)
        .border_style(s(th().border));
    let inner = block.inner(area);
    f.render_widget(block, area);
    let focused = app.focus == Focus::Sidebar;
    let n_sessions = app.sessions.len();
    let n_models = app.cfg.models.len();
    let models_h = ((n_models.max(1) as u16) + 1).min((inner.height / 3).max(2));
    let (sess_area, models_area) = if let Some(secs) = stacked {
        // Sessions, then the agent panel, then the models.
        let panel_h: u16 = secs.iter().map(section_height).sum();
        let sess_h = (n_sessions as u16 + 1).clamp(2, (inner.height / 3).max(2));
        let [sess, gap, panel, models] = Layout::vertical([
            Constraint::Length(sess_h),
            Constraint::Length(1),
            Constraint::Max(panel_h),
            Constraint::Min(models_h),
        ])
        .areas(inner);
        let _ = gap;
        draw_sections(f, panel, secs);
        let [_, models] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(models_h)]).areas(models);
        (sess, models)
    } else {
        let [sess, gap, models] = Layout::vertical([
            Constraint::Min(2),
            Constraint::Length(1),
            Constraint::Length(models_h),
        ])
        .areas(inner);
        let _ = gap;
        (sess, models)
    };
    let w = inner.width as usize;

    // Sessions
    let [sh, sl] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(sess_area);
    let sel_in_sessions = focused && app.sidebar_sel < n_sessions;
    f.render_widget(header("SESSIONS", sel_in_sessions, sh.width), sh);
    let gen_sid = app.generation.as_ref().map(|g| g.session_id.clone());
    let num_w = n_sessions.to_string().len();
    let items: Vec<ListItem> = app
        .sessions
        .iter()
        .enumerate()
        .map(|(i, sess)| {
            let count = format!("{}", sess.chat_count());
            let busy = gen_sid.as_deref() == Some(sess.id.as_str());
            let num = format!("{:>num_w$} ", i + 1);
            let marker = if busy { spinner(app) } else { sess.marker() };
            let name_w = w.saturating_sub(count.len() + num.len() + 3);
            let name = truncate(&sess.name, name_w);
            let pad = w.saturating_sub(num.len() + 1 + str_width(&name) + count.len() + 1);
            let name_style = if i == app.current {
                Style::new().fg(th().bright).add_modifier(Modifier::BOLD)
            } else {
                s(nt().fg)
            };
            ListItem::new(Line::from(vec![
                Span::styled(num, s(nt().dim)),
                Span::styled(
                    marker.to_string(),
                    s(if busy { th().bright } else { th().accent }),
                ),
                Span::styled(name, name_style),
                Span::raw(" ".repeat(pad)),
                Span::styled(count, s(nt().dim)),
            ]))
        })
        .collect();
    app.sessions_state.select(Some(if sel_in_sessions {
        app.sidebar_sel
    } else {
        app.current
    }));
    let hl = if sel_in_sessions {
        Style::new().bg(th().accent).fg(th().on_accent)
    } else {
        Style::new().bg(th().select)
    };
    f.render_stateful_widget(
        List::new(items).highlight_style(hl),
        sl,
        &mut app.sessions_state,
    );
    app.hit.sessions = sl;

    // Saved models
    let [mh, ml] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(models_area);
    let sel_in_models = focused && app.sidebar_sel >= n_sessions;
    f.render_widget(header("MODELS", sel_in_models, mh.width), mh);
    let loaded = app.backend.current_source().cloned();
    let recent: Vec<ModelSource> = app
        .cfg
        .recent_models()
        .iter()
        .map(|m| m.source.clone())
        .collect();
    if recent.is_empty() {
        f.render_widget(Paragraph::new(" drop a .gguf / F4").style(s(nt().dim)), ml);
    } else {
        let items: Vec<ListItem> = recent
            .iter()
            .map(|src| {
                let is_loaded = app.backend.slot(src).is_some();
                let tag = if matches!(src, ModelSource::Gguf(_)) {
                    "g"
                } else {
                    "o"
                };
                let name = truncate(&app.cfg.display_name(src), w.saturating_sub(4));
                ListItem::new(Line::from(vec![
                    Span::styled(if is_loaded { "● " } else { "  " }, s(th().bright)),
                    Span::styled(
                        name,
                        if is_loaded {
                            Style::new().fg(nt().white).add_modifier(Modifier::BOLD)
                        } else {
                            s(nt().fg)
                        },
                    ),
                    Span::styled(format!(" {tag}"), s(nt().dim)),
                ]))
            })
            .collect();
        let selected = if sel_in_models {
            Some(app.sidebar_sel - n_sessions)
        } else {
            loaded
                .as_ref()
                .and_then(|l| recent.iter().position(|r| r == l))
        };
        app.models_state.select(selected);
        let hl = if sel_in_models {
            Style::new().bg(th().accent).fg(th().on_accent)
        } else {
            Style::new().bg(th().select)
        };
        f.render_stateful_widget(
            List::new(items).highlight_style(hl),
            ml,
            &mut app.models_state,
        );
    }
    app.hit.models = ml;
}

// ---------------------------------------------------------------- chat

fn draw_chat(f: &mut Frame, app: &mut App, area: Rect) {
    app.hit.chat = area;
    app.page_height = area.height as usize;
    let session = &app.sessions[app.current];
    if session.messages.is_empty() {
        app.chat_meta.clear();
        app.chat_pictures.clear();
        app.selection = None;
        draw_welcome(f, app, area);
        return;
    }
    let width = area.width.saturating_sub(1).max(1) as usize; // last column: scrollbar
    let streaming = app
        .generation
        .as_ref()
        .filter(|g| g.session_id == session.id)
        .map(|g| g.msg_index);
    let pics = Pics {
        dir: app.images_dir(&session.id),
        // the whole frame (picture, top, tab) fits in the chat
        max_rows: area.height.saturating_sub(6),
        pictures: &mut app.pictures,
    };
    let session = &app.sessions[app.current];
    let (lines, meta, places) = build_lines(
        session,
        width,
        &app.cfg.server.nick,
        streaming,
        app.tick,
        Some(pics),
    );

    let h = area.height as usize;
    let total = lines.len();
    let max_scroll = total.saturating_sub(h);
    app.scroll = app.scroll.min(max_scroll);
    let end = total - app.scroll;
    let start = end.saturating_sub(h);
    let visible: Vec<Line> = lines[start..end].to_vec();
    let pad = (h - visible.len()) as u16; // bottom-align like an IRC client
    let text_area = Rect {
        x: area.x,
        y: area.y + pad,
        width: width as u16,
        height: area.height - pad,
    };
    f.render_widget(Paragraph::new(visible), text_area);

    // Selection: drop it if the layout changed, then paint the highlight.
    let layout_key = (session.id.clone(), width);
    if app.chat_layout != layout_key {
        app.chat_layout = layout_key;
        app.selection = None;
    }
    if let Some(sel) = &app.selection {
        let buf = f.buffer_mut();
        for (row, line) in (start..end).enumerate() {
            if let Some((from, to)) = sel.cols_on(line, &meta[line]) {
                for x in from..to.min(width) {
                    if let Some(cell) =
                        buf.cell_mut((text_area.x + x as u16, text_area.y + row as u16))
                    {
                        cell.set_style(Style::new().bg(th().accent).fg(th().on_accent));
                    }
                }
            }
        }
    }
    // Pictures go over their frames' empty rows, after the highlight.
    let shown = Rect {
        height: area.height - pad,
        ..text_area
    };
    app.pictures.draw(f.buffer_mut(), shown, start, &places);
    app.chat_pictures = places
        .iter()
        .filter_map(|p| {
            let top = p.frame_line as i64 - start as i64;
            let bottom = top + p.frame_h as i64;
            let (top, bottom) = (top.max(0), bottom.min(shown.height as i64));
            (top < bottom).then(|| {
                (
                    Rect::new(
                        shown.x + p.frame_col,
                        shown.y + top as u16,
                        p.frame_w.min(shown.width.saturating_sub(p.frame_col)),
                        (bottom - top) as u16,
                    ),
                    p.path.clone(),
                )
            })
        })
        .collect();
    app.chat_meta = meta;
    app.chat_view = crate::app::ChatView {
        start,
        y0: text_area.y,
        x0: text_area.x,
    };

    if total > h {
        let mut state = ScrollbarState::new(max_scroll)
            .position(max_scroll - app.scroll)
            .viewport_content_length(h);
        f.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .track_symbol(Some("│"))
                .track_style(s(th().border))
                .thumb_style(s(th().accent)),
            area,
            &mut state,
        );
    }
}

/// What the chat needs to show attached images as pictures.
struct Pics<'a> {
    pictures: &'a mut crate::pictures::Pictures,
    /// The chat's image folder.
    dir: std::path::PathBuf,
    /// The most rows a picture may take.
    max_rows: u16,
}

fn build_lines(
    session: &Session,
    width: usize,
    user_nick: &str,
    streaming: Option<usize>,
    tick: usize,
    mut pics: Option<Pics>,
) -> (
    Vec<Line<'static>>,
    Vec<LineMeta>,
    Vec<crate::pictures::Placement>,
) {
    let narrow = width < 56;
    let nick_w = if narrow {
        0
    } else {
        session
            .messages
            .iter()
            .filter(|m| matches!(m.role, Role::User | Role::Assistant))
            .map(|m| str_width(m.nick.as_deref().unwrap_or(user_nick)))
            .max()
            .unwrap_or(4)
            .clamp(4, 16)
    };

    let mut out = Vec::new();
    let mut metas = Vec::new();
    let mut places = Vec::new();
    for (i, m) in session.messages.iter().enumerate() {
        let ts = Span::styled(format!("{} ", fmt_hm(m.ts)), s(nt().dim));
        let (prefix, text_style): (Vec<Span<'static>>, Style) = match m.role {
            Role::User | Role::Assistant => {
                let nick = m.nick.clone().unwrap_or_else(|| {
                    if m.role == Role::User {
                        user_nick.to_string()
                    } else {
                        "model".into()
                    }
                });
                let nick = truncate(&nick, if narrow { 12 } else { nick_w });
                let padded = format!(
                    "{}{nick}",
                    " ".repeat(nick_w.saturating_sub(str_width(&nick)))
                );
                let nick_style = if m.role == Role::User {
                    Style::new().fg(nt().white).add_modifier(Modifier::BOLD)
                } else {
                    Style::new().fg(th().bright).add_modifier(Modifier::BOLD)
                };
                (
                    vec![
                        ts,
                        Span::styled("<", s(th().mid)),
                        Span::styled(padded, nick_style),
                        Span::styled("> ", s(th().mid)),
                    ],
                    s(if m.role == Role::User {
                        nt().fg
                    } else {
                        nt().white
                    }),
                )
            }
            Role::Notice => (
                vec![
                    ts,
                    Span::styled(
                        "-!- ",
                        Style::new().fg(th().accent).add_modifier(Modifier::BOLD),
                    ),
                ],
                s(nt().dim),
            ),
            Role::Error => (
                vec![
                    ts,
                    Span::styled(
                        "-!- ",
                        Style::new().fg(th().bright).add_modifier(Modifier::BOLD),
                    ),
                ],
                s(th().bright),
            ),
            Role::Tool => (
                vec![
                    ts,
                    Span::styled(
                        "-*- ",
                        Style::new().fg(th().accent).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{}: ", m.nick.as_deref().unwrap_or("tool")),
                        Style::new().fg(th().bright),
                    ),
                ],
                s(nt().dim),
            ),
        };
        let prefix_w: usize = prefix.iter().map(|sp| sp.width()).sum();
        let hanging = width.saturating_sub(prefix_w) >= 16;
        let indent = if hanging { prefix_w } else { 2 };
        let avail = width.saturating_sub(indent).max(1);

        // Images shown as pictures (in a frame under the text); the rest
        // are named in a line above it.
        let mut framed = Vec::new();
        let mut labels = Vec::new();
        for img in &m.images {
            let frame = pics.as_mut().and_then(|p| {
                let path = p.dir.join(&img.file);
                let tab_w = (str_width(&img.name) + 2).min(avail.saturating_sub(6)) as u16;
                p.pictures
                    .frame(&path, tab_w, avail.saturating_sub(2) as u16, p.max_rows)
                    .map(|fr| (path, fr))
            });
            match frame {
                Some(f) => framed.push((img, f)),
                None => labels.push(img.label()),
            }
        }
        let mut content = match m.role {
            Role::Tool => {
                labels.push(tool_result_preview(&m.content));
                labels.join("\n")
            }
            Role::Assistant => tool_call_display(&m.content),
            _ => {
                if !m.content.is_empty() || labels.is_empty() {
                    labels.push(m.content.clone());
                }
                labels.join("\n")
            }
        };
        if streaming == Some(i) {
            content.push(if tick % 4 < 2 { '▌' } else { ' ' });
        }

        let prefix_text: String = prefix.iter().map(|sp| sp.content.as_ref()).collect();
        let mut first = true;
        if !hanging {
            out.push(Line::from(prefix.clone()));
            metas.push(LineMeta {
                text: prefix_text.clone(),
                content_col: prefix_w,
                join: Join::NewLine,
                msg: i,
                first: true,
            });
            first = false;
        }
        let mut in_code = false;
        let paras: Vec<&str> = if content.is_empty() && !framed.is_empty() {
            Vec::new()
        } else {
            content.split('\n').collect()
        };
        for para in paras {
            let fence = para.trim_start().starts_with("```");
            let style = if in_code || fence {
                s(th().code)
            } else {
                text_style
            };
            if fence {
                in_code = !in_code;
            }
            for (wl, join) in wrap_joined(para, avail) {
                let lead = if first {
                    prefix_text.clone()
                } else {
                    " ".repeat(indent)
                };
                let mut plain = format!("{lead}{wl}");
                if streaming == Some(i) {
                    plain = plain.replace('\u{258C}', "");
                }
                metas.push(LineMeta {
                    text: plain,
                    content_col: if first { prefix_w } else { indent },
                    join: if first { Join::NewLine } else { join },
                    msg: i,
                    first,
                });
                let mut spans = if first {
                    prefix.clone()
                } else {
                    vec![Span::raw(" ".repeat(indent))]
                };
                first = false;
                spans.push(Span::styled(wl, style));
                out.push(Line::from(spans));
            }
        }
        for (img, (path, fr)) in framed {
            let meta = match pics.as_mut() {
                Some(p) => crate::pictures::meta(p.pictures, &path, img.bytes),
                None => String::new(),
            };
            let flines = crate::pictures::frame_lines(
                &img.name,
                &meta,
                fr.inner,
                fr.size.height,
                avail,
                s(th().border),
                Style::new()
                    .fg(nt().white)
                    .bg(th().dark)
                    .add_modifier(Modifier::BOLD),
                s(nt().dim),
            );
            places.push(crate::pictures::Placement {
                line: out.len() + 1,
                col: (indent as u16) + 1 + (fr.inner - fr.size.width) / 2,
                size: fr.size,
                path,
                frame_line: out.len(),
                frame_col: indent as u16,
                frame_w: fr.inner + 2,
                frame_h: flines.len() as u16,
            });
            for fl in flines {
                let lead = if first {
                    prefix_text.clone()
                } else {
                    " ".repeat(indent)
                };
                let body: String = fl.spans.iter().map(|sp| sp.content.as_ref()).collect();
                metas.push(LineMeta {
                    text: format!("{lead}{body}"),
                    content_col: if first { prefix_w } else { indent },
                    join: Join::NewLine,
                    msg: i,
                    first,
                });
                let mut spans = if first {
                    prefix.clone()
                } else {
                    vec![Span::raw(" ".repeat(indent))]
                };
                first = false;
                spans.extend(fl.spans);
                out.push(Line::from(spans));
            }
        }
    }
    (out, metas, places)
}

/// Lines of a tool result shown in the chat (the model gets all of it).
const TOOL_PREVIEW_LINES: usize = 4;

fn tool_result_preview(content: &str) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() <= TOOL_PREVIEW_LINES + 1 {
        return content.to_string();
    }
    format!(
        "{}\n… +{} more lines",
        lines[..TOOL_PREVIEW_LINES].join("\n"),
        lines.len() - TOOL_PREVIEW_LINES
    )
}

/// An agent reply that calls a tool: the model's own words, then one line
/// naming the call instead of the raw JSON.
fn tool_call_display(content: &str) -> String {
    let Some(start) = content.find("<tool_call>") else {
        return content.to_string();
    };
    let before = content[..start].trim_end();
    let body = &content[start + "<tool_call>".len()..];
    let body = body.split("</tool_call>").next().unwrap_or("").trim();
    let call = match serde_json::from_str::<serde_json::Value>(body) {
        Ok(v) => {
            let name = v["name"].as_str().unwrap_or("?").to_string();
            let args = v["arguments"]
                .as_object()
                .map(|o| {
                    o.iter()
                        .map(|(k, v)| format!("{k}={}", truncate(&v.to_string(), 60)))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            format!("→ {name}({args})")
        }
        // Still being written (or malformed).
        Err(_) => "→ calling a tool…".to_string(),
    };
    if before.is_empty() {
        call
    } else {
        format!("{before}\n{call}")
    }
}

fn draw_welcome(f: &mut Frame, app: &App, area: Rect) {
    let logo = [
        "░█▀▀░█░█░█▀█░▀█▀░░░█░█░▀█▀░█░░░█░░░█▀▀░█▀▄░",
        "░█░░░█▀█░█▀█░░█░░░░█▀▄░░█░░█░░░█░░░█▀▀░█▀▄░",
        "░▀▀▀░▀░▀░▀░▀░░▀░░░░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀░▀░▀░",
    ];
    let mut lines: Vec<Line> = Vec::new();
    if area.height >= 14 && area.width >= 48 {
        for l in logo {
            lines.push(Line::styled(l, s(th().accent)).centered());
        }
        lines.push(Line::raw(""));
    }
    lines.push(
        Line::styled(
            format!("{}{} — no messages yet", app.cur().marker(), app.cur().name),
            s(nt().white),
        )
        .centered(),
    );
    lines.push(Line::raw(""));
    let hints: [(&str, &str); 5] = [
        (
            "drag & drop",
            "a .gguf file here (or paste its path) to load it",
        ),
        ("F4 / /ollama", "pick or pull an Ollama model"),
        ("F2 / F3", "settings & themes / model parameters"),
        ("Tab", "sessions & saved models sidebar"),
        ("F1", "all keys and commands"),
    ];
    let hint_lines: Vec<Line> = hints
        .iter()
        .map(|(k, v)| {
            Line::from(vec![
                Span::styled(
                    format!("{k:>13} "),
                    Style::new().fg(th().bright).add_modifier(Modifier::BOLD),
                ),
                Span::styled(v.to_string(), s(nt().dim)),
            ])
        })
        .collect();
    let hint_w = hint_lines.iter().map(|l| l.width()).max().unwrap_or(0) as u16;
    let h = (lines.len() + hint_lines.len()) as u16;
    let y = area.y + area.height.saturating_sub(h) / 2;
    let top = Rect {
        x: area.x,
        y,
        width: area.width,
        height: (lines.len() as u16).min(area.height),
    };
    f.render_widget(Paragraph::new(lines), top);
    // Left-aligned block, centred as a whole, so the key column lines up.
    let hint_w = hint_w.min(area.width);
    let hy = top.y + top.height;
    let hints_rect = Rect {
        x: area.x + (area.width - hint_w) / 2,
        y: hy,
        width: hint_w,
        height: (hint_lines.len() as u16).min((area.y + area.height).saturating_sub(hy)),
    };
    f.render_widget(
        Paragraph::new(hint_lines).wrap(Wrap { trim: false }),
        hints_rect,
    );
}

// ---------------------------------------------------------------- status & input

fn bracket(spans: &mut Vec<Span<'static>>, inner: Vec<Span<'static>>) {
    spans.push(Span::styled("[", s(th().bright)));
    spans.extend(inner);
    spans.push(Span::styled("] ", s(th().bright)));
}

fn draw_status(f: &mut Frame, app: &App, area: Rect) {
    let mut sp: Vec<Span<'static>> = vec![Span::raw(" ")];
    bracket(
        &mut sp,
        vec![Span::styled(fmt_hm(util::now_secs()), s(nt().white))],
    );
    bracket(
        &mut sp,
        vec![Span::styled(app.cfg.server.nick.clone(), s(nt().white))],
    );
    bracket(
        &mut sp,
        vec![
            Span::styled(
                format!(
                    "{}:{}{}",
                    app.current + 1,
                    app.cur().marker(),
                    app.cur().name
                ),
                Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" {}/{}", app.current + 1, app.sessions.len()),
                s(nt().dim),
            ),
        ],
    );
    if let Some(g) = &app.generation {
        let rate = g
            .tokens_per_sec()
            .map(|r| format!(" {r:.1} t/s"))
            .unwrap_or_default();
        let who = if app.cur().is_party() || !g.remaining.is_empty() {
            format!("{}: ", app.cfg.display_name(&g.speaker))
        } else {
            String::new()
        };
        let more = if g.remaining.is_empty() {
            String::new()
        } else {
            format!(" (+{} turns)", g.remaining.len())
        };
        let what = if g.compact.is_some() {
            format!(
                "{} {who}summarising older messages · {} tok",
                spinner(app),
                g.tokens
            )
        } else if g.tokens == 0 {
            format!(
                "{} {who}thinking {}s{more}",
                spinner(app),
                g.started.elapsed().as_secs()
            )
        } else {
            format!("{} {who}{} tok{rate}{more}", spinner(app), g.tokens)
        };
        bracket(
            &mut sp,
            vec![
                Span::styled(what, s(nt().white)),
                Span::styled(" Esc stops", s(nt().dim)),
            ],
        );
    }
    if let Some(j) = &app.deps_job {
        bracket(
            &mut sp,
            vec![Span::styled(
                format!("{} {}…", spinner(app), j.what),
                s(nt().white),
            )],
        );
    }
    if let Some(w) = &app.agent_wait {
        let what = if w.ask.is_some() {
            format!(
                "{} waiting for a source: paste, drop files, or type · /search · /skip",
                spinner(app)
            )
        } else if w.approving {
            format!("{} waiting for your approval ({})", spinner(app), w.tool)
        } else {
            format!("{} running {}", spinner(app), w.tool)
        };
        bracket(
            &mut sp,
            vec![
                Span::styled(what, s(nt().white)),
                Span::styled(" Esc stops", s(nt().dim)),
            ],
        );
    }
    if let (Some(g), Some(ag)) = (&app.generation, &app.cur().agent)
        && g.agent_step > 0
    {
        bracket(
            &mut sp,
            vec![Span::styled(
                format!("step {}/{}", g.agent_step, ag.max_steps),
                s(nt().white),
            )],
        );
    }
    if app.generation.is_none()
        && let Some(p) = &app.pending
    {
        let waiting = p
            .turns
            .front()
            .map(|m| app.cfg.display_name(m))
            .unwrap_or_default();
        bracket(
            &mut sp,
            vec![
                Span::styled(
                    format!("{} waiting for {waiting} to load", spinner(app)),
                    s(nt().white),
                ),
                Span::styled(" Esc cancels", s(nt().dim)),
            ],
        );
    }
    if let Some(p) = &app.pull {
        let pct = (p.completed * 100)
            .checked_div(p.total)
            .map(|v| format!(" {v}%"))
            .unwrap_or_default();
        bracket(
            &mut sp,
            vec![Span::styled(
                format!("pull {} {}{pct}", p.model, truncate(&p.status, 24)),
                s(nt().white),
            )],
        );
    }
    if app.scroll > 0 {
        bracket(
            &mut sp,
            vec![Span::styled(
                format!("more ↓{}", app.scroll),
                Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
            )],
        );
    }
    if let Some(msg) = app.flash_text() {
        sp.push(Span::styled(msg.to_string(), s(nt().white)));
    }
    f.render_widget(
        Paragraph::new(Line::from(sp)).style(Style::new().bg(th().dark).fg(nt().fg)),
        area,
    );
}

fn draw_input(f: &mut Frame, app: &mut App, area: Rect) {
    app.hit.input = area;
    let focused = app.focus == Focus::Input && app.modal.is_none();
    let waiting = app.attachments.get(&app.cur().id).map_or(0, Vec::len);
    let prompt = format!(
        "[{}{}{}] ",
        app.cur().marker(),
        truncate(&app.cur().name, (area.width / 4) as usize),
        match waiting {
            0 => String::new(),
            1 => " +1 image".to_string(),
            n => format!(" +{n} images"),
        }
    );
    let pw = str_width(&prompt) as u16;
    let mut spans = vec![Span::styled(
        prompt,
        s(if focused { th().bright } else { nt().dim }),
    )];
    let field_w = area.width.saturating_sub(pw + 1) as usize;
    let (text, cx) = app.input.view(field_w);
    if app.input.is_empty() && focused {
        spans.push(Span::styled(
            truncate(
                if waiting > 0 {
                    "type a message to go with the image, or just press Enter"
                } else {
                    "type a message · /help · drop a .gguf file or an image"
                },
                field_w,
            ),
            s(nt().line),
        ));
    } else {
        spans.push(Span::styled(text, s(nt().white)));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
    if focused {
        f.set_cursor_position(Position::new(area.x + pw + cx, area.y));
    }
}

// ---------------------------------------------------------------- modals

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width.saturating_sub(2)).max(10).min(area.width);
    let h = h.min(area.height.saturating_sub(2)).max(3).min(area.height);
    Rect {
        x: area.x + (area.width - w) / 2,
        y: area.y + (area.height - h) / 2,
        width: w,
        height: h,
    }
}

fn modal_frame(f: &mut Frame, r: Rect, title: &str, footer: &str) -> Rect {
    f.render_widget(Clear, r);
    let mut block = Block::bordered()
        .border_type(BorderType::Plain)
        .border_style(s(th().accent))
        .style(Style::new().bg(nt().bg).fg(nt().fg))
        .title(Line::from(Span::styled(
            format!(" {title} "),
            Style::new()
                .bg(th().accent)
                .fg(th().on_accent)
                .add_modifier(Modifier::BOLD),
        )));
    if !footer.is_empty() && r.width > 10 {
        block = block.title_bottom(
            Line::from(Span::styled(
                truncate(footer, r.width as usize - 4),
                s(nt().dim),
            ))
            .centered(),
        );
    }
    let inner = block.inner(r);
    f.render_widget(block, r);
    Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    }
}

fn draw_modal(f: &mut Frame, app: &App, area: Rect) {
    match app.modal.as_ref().expect("modal") {
        Modal::Form(form, _) => draw_form(f, form, area),
        Modal::Ollama { sel } => draw_ollama(f, app, *sel, area),
        Modal::Prompt {
            title,
            hint,
            editor,
            ..
        } => {
            let r = centered(area, 64, 6);
            let inner = modal_frame(f, r, &format!(" {title} "), "Enter ok · Esc cancel");
            let [h, _, i] = Layout::vertical([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .areas(inner);
            f.render_widget(
                Paragraph::new(truncate(hint, h.width as usize)).style(s(nt().dim)),
                h,
            );
            let (text, cx) = editor.view(i.width.saturating_sub(1) as usize);
            f.render_widget(
                Paragraph::new(text).style(Style::new().bg(th().select).fg(nt().white)),
                i,
            );
            f.set_cursor_position(Position::new(i.x + cx, i.y));
        }
        Modal::Confirm { text, .. } => {
            let r = centered(area, 60, 7);
            let inner = modal_frame(f, r, " Confirm ", "y / Enter yes · n / Esc no");
            f.render_widget(
                Paragraph::new(text.as_str())
                    .wrap(Wrap { trim: true })
                    .style(s(nt().white)),
                inner,
            );
        }
        Modal::Help { scroll } => draw_help(f, *scroll, area),
        Modal::Approve {
            desc,
            speaker,
            tool,
            preview,
            scroll,
            always_ok,
            ..
        } => {
            let who = app.cfg.display_name(speaker);
            let always = if *always_ok {
                "a always (this chat) · "
            } else {
                ""
            };
            if preview.is_empty() {
                let r = centered(area, 72, 11);
                let footer = format!("y once · {always}n deny · Esc stop");
                let inner = modal_frame(f, r, " Allow this tool call? ", &footer);
                let mut lines = vec![
                    Line::from(vec![Span::styled(
                        format!("{who} wants to run:"),
                        s(nt().fg),
                    )]),
                    Line::raw(""),
                    Line::from(Span::styled(
                        format!("  {desc}"),
                        Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
                    )),
                    Line::raw(""),
                    Line::styled("  y / Enter   allow this once", s(nt().dim)),
                ];
                if *always_ok {
                    lines.push(Line::styled(
                        "  a           always allow this tool in this chat",
                        s(nt().dim),
                    ));
                }
                lines.push(Line::styled(
                    "  n           deny (the model is told, and carries on)",
                    s(nt().dim),
                ));
                lines.push(Line::styled(
                    "  Esc         deny and stop the agent",
                    s(nt().dim),
                ));
                f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
                return;
            }
            // A file change (diff) or a command: a big scrollable window.
            let command = tool == "run_command";
            let title = if command {
                " Run this command? "
            } else {
                " Make this change? "
            };
            // Fit the window to the preview (up to the whole screen).
            let r = centered(
                area,
                110,
                (preview.lines().count() as u16).saturating_add(5 + u16::from(command) * 2),
            );
            let footer = format!("y allow · {always}n deny · Esc stop · ↑↓ PgUp/PgDn scroll");
            let inner = modal_frame(f, r, title, &footer);
            let [head, _, body] = Layout::vertical([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(1),
            ])
            .areas(inner);
            let total = preview.lines().count();
            let what = if command {
                "run a command"
            } else {
                "change a file"
            };
            let pos = if total > body.height as usize {
                format!(
                    "  (lines {}-{} of {total})",
                    scroll + 1,
                    (scroll + body.height as usize).min(total)
                )
            } else {
                String::new()
            };
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(format!("{who} wants to {what}"), s(nt().fg)),
                    Span::styled(
                        if command {
                            String::new()
                        } else {
                            format!(": {desc}")
                        },
                        Style::new().fg(nt().white).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(pos, s(nt().dim)),
                ])),
                head,
            );
            let width = body.width as usize;
            let lines: Vec<Line> = preview
                .lines()
                .skip(*scroll)
                .take(body.height as usize)
                .map(|l| {
                    let style = if command {
                        if l.starts_with("$ ") {
                            Style::new().fg(nt().white).add_modifier(Modifier::BOLD)
                        } else if l.contains("NOT sandboxed") {
                            Style::new().fg(th().bright).add_modifier(Modifier::BOLD)
                        } else {
                            s(nt().dim)
                        }
                    } else if l.starts_with("+++") || l.starts_with("---") {
                        Style::new().fg(nt().white).add_modifier(Modifier::BOLD)
                    } else if l.starts_with("@@") {
                        s(th().accent)
                    } else if l.starts_with('+') {
                        Style::new().fg(nt().ok)
                    } else if l.starts_with('-') {
                        Style::new().fg(nt().bad)
                    } else {
                        s(nt().fg)
                    };
                    let l = util::sanitize(l);
                    Line::styled(if command { l } else { truncate(&l, width) }, style)
                })
                .collect();
            let p = Paragraph::new(lines);
            let p = if command {
                p.wrap(Wrap { trim: false })
            } else {
                p
            };
            f.render_widget(p, body);
        }
        Modal::Invite { items, sel } => {
            let r = centered(area, 64, items.len() as u16 + 6);
            let inner = modal_frame(
                f,
                r,
                " Invite a model to this chat ",
                "Enter invite · Esc cancel",
            );
            let [hint, _, list] = Layout::vertical([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(1),
            ])
            .areas(inner);
            f.render_widget(
                Paragraph::new(truncate(
                    "Saved models (load others first, or /invite <path | ollama:name>)",
                    hint.width as usize,
                ))
                .style(s(nt().dim)),
                hint,
            );
            let rows: Vec<ListItem> = items
                .iter()
                .map(|src| {
                    let loaded = if app.backend.slot(src).is_some() {
                        "● "
                    } else {
                        "  "
                    };
                    ListItem::new(Line::from(vec![
                        Span::styled(loaded, s(th().bright)),
                        Span::styled(app.cfg.display_name(src), Style::new().fg(nt().white)),
                        Span::styled(format!("  [{}]", src.kind()), s(nt().dim)),
                    ]))
                })
                .collect();
            let mut state = ListState::default().with_selected(Some(*sel));
            f.render_stateful_widget(
                List::new(rows)
                    .highlight_style(Style::new().bg(th().mid).add_modifier(Modifier::BOLD)),
                list,
                &mut state,
            );
        }
    }
}

fn draw_form(f: &mut Frame, form: &Form, area: Rect) {
    let want_h = form.subtitle.len() as u16 + form.fields.len() as u16 + 8;
    let r = centered(area, 88, want_h);
    let inner = modal_frame(
        f,
        r,
        &form.title,
        "↑↓ move · Enter edit/press · Esc cancel/back · Ctrl+S save",
    );
    let sub_h = (form.subtitle.len() as u16).min(inner.height.saturating_sub(5) / 2);
    let [sub, _, fields_area, _, help, err, buttons] = Layout::vertical([
        Constraint::Length(sub_h),
        Constraint::Length(u16::from(sub_h > 0)),
        Constraint::Min(1),
        Constraint::Length(1),
        Constraint::Length(2),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(inner);

    let sub_lines: Vec<Line> = form
        .subtitle
        .iter()
        .map(|l| Line::styled(truncate(l, sub.width as usize), s(nt().dim)))
        .collect();
    f.render_widget(Paragraph::new(sub_lines), sub);

    let label_w = form
        .fields
        .iter()
        .map(|fl| str_width(fl.label))
        .max()
        .unwrap_or(10)
        .min(fields_area.width as usize / 2);
    let rows = fields_area.height as usize;
    let sel_field = form.selected.min(form.fields.len().saturating_sub(1));
    let offset = if form.fields.len() <= rows {
        0
    } else {
        (sel_field + 1).saturating_sub(rows)
    };
    let value_w = (fields_area.width as usize).saturating_sub(label_w + 4);

    for (row, (i, field)) in form
        .fields
        .iter()
        .enumerate()
        .skip(offset)
        .take(rows)
        .enumerate()
    {
        let y = fields_area.y + row as u16;
        let selected = i == form.selected;
        let label_style = if selected {
            Style::new().fg(th().bright).add_modifier(Modifier::BOLD)
        } else {
            s(nt().fg)
        };
        let mut spans = vec![
            Span::styled(if selected { "▸ " } else { "  " }, s(th().bright)),
            Span::styled(
                format!("{:<label_w$}", truncate(field.label, label_w)),
                label_style,
            ),
            Span::raw("  "),
        ];
        let row_rect = Rect {
            x: fields_area.x,
            y,
            width: fields_area.width,
            height: 1,
        };
        let value_x = fields_area.x + (label_w + 4) as u16;
        match (&form.editing, selected) {
            (Some(ed), true) => {
                let (text, cx) = ed.view(value_w.saturating_sub(1));
                spans.push(Span::styled(
                    format!("{text:<value_w$}"),
                    Style::new().bg(th().mid).fg(nt().white),
                ));
                f.set_cursor_position(Position::new(value_x + cx, y));
            }
            _ => {
                let shown = match &field.locked {
                    Some(_) => format!("{}  (locked)", field.shown()),
                    None => field.shown(),
                };
                let vs = if selected {
                    Style::new().bg(th().select).fg(nt().white)
                } else {
                    s(nt().fg)
                };
                spans.push(Span::styled(truncate(&shown, value_w), vs));
            }
        }
        f.render_widget(Paragraph::new(Line::from(spans)), row_rect);
    }

    if let Some(fl) = form.selected_field() {
        f.render_widget(
            Paragraph::new(fl.help)
                .wrap(Wrap { trim: true })
                .style(s(nt().dim)),
            help,
        );
    }
    if let Some(e) = &form.error {
        f.render_widget(
            Paragraph::new(truncate(e, err.width as usize)).style(s(th().bright)),
            err,
        );
    }
    let mut bspans = Vec::new();
    for (i, b) in form.buttons.iter().enumerate() {
        let style = if form.selected_button() == Some(i) {
            Style::new()
                .bg(th().accent)
                .fg(th().on_accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::new().bg(th().select).fg(nt().fg)
        };
        bspans.push(Span::styled(format!(" {b} "), style));
        bspans.push(Span::raw("  "));
    }
    f.render_widget(Paragraph::new(Line::from(bspans).centered()), buttons);
}

fn draw_ollama(f: &mut Frame, app: &App, sel: usize, area: Rect) {
    let n = app.ollama_models.len();
    let r = centered(area, 76, n as u16 + 9);
    let inner = modal_frame(
        f,
        r,
        " Ollama models ",
        "Enter load · p pull · r refresh · c cancel pull · Esc close",
    );
    let [status, _, list, pull] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(if app.pull.is_some() { 2 } else { 0 }),
    ])
    .areas(inner);
    let st = app.ollama_status.clone().unwrap_or_else(|| {
        format!(
            "{n} model(s) at {}",
            app.backend.ollama_label(&app.cfg.server)
        )
    });
    let st_style = if st.starts_with("Ollama unavailable") {
        s(th().bright)
    } else {
        s(nt().dim)
    };
    f.render_widget(
        Paragraph::new(st).style(st_style).wrap(Wrap { trim: true }),
        status,
    );

    let w = list.width as usize;
    let mut items: Vec<ListItem> = app
        .ollama_models
        .iter()
        .map(|m| {
            let is_loaded = app
                .backend
                .slot(&ModelSource::Ollama(m.name.clone()))
                .is_some();
            let right = format!("{:>9}  {}", util::human_bytes(m.size), m.details);
            let name_w = w.saturating_sub(str_width(&right) + 4);
            let name = truncate(&m.name, name_w);
            let pad = w.saturating_sub(2 + str_width(&name) + str_width(&right));
            ListItem::new(Line::from(vec![
                Span::styled(if is_loaded { "● " } else { "  " }, s(th().bright)),
                Span::styled(name, Style::new().fg(nt().white)),
                Span::raw(" ".repeat(pad)),
                Span::styled(right, s(nt().dim)),
            ]))
        })
        .collect();
    items.push(ListItem::new(Line::styled(
        "  + Pull a new model…",
        s(th().accent),
    )));
    let mut state = ListState::default().with_selected(Some(sel));
    f.render_stateful_widget(
        List::new(items).highlight_style(Style::new().bg(th().mid).add_modifier(Modifier::BOLD)),
        list,
        &mut state,
    );

    if let Some(p) = &app.pull {
        let ratio = if p.total > 0 {
            p.completed as f64 / p.total as f64
        } else {
            0.0
        };
        let bar_w = (pull.width as usize).saturating_sub(8);
        let filled = (ratio * bar_w as f64).round() as usize;
        let lines = vec![
            Line::styled(
                truncate(
                    &format!("pulling {}: {}", p.model, p.status),
                    pull.width as usize,
                ),
                s(nt().fg),
            ),
            Line::from(vec![
                Span::styled("█".repeat(filled), s(th().accent)),
                Span::styled("░".repeat(bar_w - filled.min(bar_w)), s(th().border)),
                Span::styled(format!(" {:>3.0}%", ratio * 100.0), s(nt().white)),
            ]),
        ];
        f.render_widget(Paragraph::new(lines), pull);
    }
}

const AGENT_HELP: &[(&str, &str)] = &[
    (
        "/agent <folder>",
        "make this an agent chat in that folder (/agent off)",
    ),
    (
        "/mode read|edit|full",
        "look only · also change files · also run commands",
    ),
    ("/undo [force]", "take back the agent's last file change"),
    ("/changes", "list the agent's file changes in this chat"),
    (
        "/search [words]",
        "open a web search in your browser (the agent's request by default)",
    ),
    ("/skip", "decline the agent's request for a source"),
    (
        "/sources",
        "list the sources you gave the agent in this chat",
    ),
    (
        "/source <files> | rm <name>",
        "add files or folders as sources, or remove one",
    ),
    (
        "/sandbox on|off",
        "run commands sandboxed (default) or unconfined",
    ),
    (
        "/sandbox tools on|off",
        "let sandboxed commands use your home toolchains (read-only)",
    ),
    (
        "/permissions ask|auto",
        "ask before every tool, or let read-only tools run",
    ),
    ("/steps <1-100>", "tool steps allowed per message"),
    (
        "approval window",
        "y allow · a always · n deny · ↑↓ PgUp/PgDn scroll the diff",
    ),
    ("Esc", "stop the agent (also kills a running command)"),
    (
        "Ctrl+T",
        "hide / show the agent panel (placement: Settings, F2)",
    ),
];

fn draw_help(f: &mut Frame, scroll: u16, area: Rect) {
    let mut sections: Vec<(&str, &[(&str, &str)])> = vec![
        (
            "Models",
            &[
                (
                    "drag & drop / paste",
                    "a .gguf file path into the window to load it",
                ),
                ("F4  Ctrl+O", "Ollama model browser (load / pull)"),
                ("F3  Ctrl+P", "parameters for the loaded model"),
                ("F2  Ctrl+G", "settings and colour themes"),
                ("Esc", "stop the current reply"),
            ],
        ),
        (
            "Multiplayer (several models in one chat)",
            &[
                (
                    "/invite [model]",
                    "add a model to this chat (no name: pick from saved models)",
                ),
                ("@Name message", "only that model replies"),
                (
                    "/rounds <0-10>",
                    "extra rounds the models keep talking on their own",
                ),
                (
                    "/party",
                    "list members and where they run (/party off: back to normal)",
                ),
                ("/kick <name>", "remove a model from this chat"),
                ("Esc", "stop the current reply and any queued turns"),
            ],
        ),
        (
            "GPU",
            &[
                (
                    "F2 → GPU",
                    "Automatic, CPU only, or one specific GPU (locked while a model is loaded)",
                ),
                ("/gpu [auto|cpu|N]", "show or change the GPU setting"),
            ],
        ),
        (
            "Copy & paste",
            &[
                (
                    "drag with the mouse",
                    "highlight chat text; copied on release (F2: Copy on select)",
                ),
                ("double-click", "copy a whole message"),
                (
                    "right-click",
                    "menu: copy the highlight, the message, or the chat",
                ),
                (
                    "Ctrl+C",
                    "copy the highlight (quits when nothing is highlighted)",
                ),
                ("Ctrl+Y  /copy", "copy the last reply (/copy N, /copy all)"),
                ("Esc", "clear the highlight"),
                ("paste", "your terminal's paste key pastes into the input"),
            ],
        ),
        (
            "Navigation",
            &[
                ("Tab", "toggle focus between input and sidebar"),
                ("Alt+↑/↓  Ctrl+X", "previous / next session"),
                ("Alt+1…9  Alt+0", "jump to session 1–9 / 10"),
                ("/go <N|name>", "jump to any session by number or name"),
                ("Ctrl+N", "new session"),
                ("Ctrl+B", "show / hide sidebar"),
                (
                    "PgUp/PgDn  Shift+↑/↓",
                    "scroll chat (Ctrl+Home/End: top/bottom)",
                ),
                ("↑/↓", "input history"),
                ("Alt+Enter", "insert a newline"),
                ("Ctrl+C  Ctrl+Q", "quit"),
            ],
        ),
        (
            "Sidebar (focused)",
            &[
                ("↑↓ / j k", "move"),
                ("Enter", "open session / load saved model"),
                ("e", "edit saved model parameters"),
                ("r  n  d", "rename / new / delete (or forget model)"),
                ("Shift+↑/↓", "move the session up / down the list"),
            ],
        ),
        (
            "Commands",
            &[
                ("/load <path>", "load a GGUF file"),
                ("/ollama [name]", "browse Ollama models, or load one"),
                ("/pull <name>", "pull an Ollama model (/pull cancel)"),
                ("/unload  /reload", "unload / reload the model"),
                ("/params  /settings", "open the dialogs"),
                ("/system <text>", "set the system prompt for this model"),
                (
                    "/name <nickname>",
                    "nickname the loaded model (empty clears)",
                ),
                ("/retry", "regenerate the last reply"),
                ("/new [name]  /rename <name>", "create / rename session"),
                ("/move <N>", "make this session number N"),
                ("/delete  /clear", "delete / clear the session"),
                ("/export", "write an IRC-style .log file"),
                (
                    "/image <file>  /image clear",
                    "attach an image (or drop one) to your next message",
                ),
                (
                    "/deps [folder]",
                    "check dependencies against imported advisories",
                ),
                (
                    "/deps import <file>",
                    "import OSV advisories (all.zip, folder, JSON)",
                ),
                ("/compact", "summarise the older messages now"),
                ("/summary [clear]", "show / remove this chat's summary"),
                ("/nick <name>", "change your nick"),
                ("/theme [name]", "list or switch colour themes"),
                ("/images", "how this terminal shows images"),
                ("/quit", "exit (the model is unloaded)"),
            ],
        ),
    ];
    if cfg!(feature = "agent") {
        sections.insert(2, ("Agent chats", AGENT_HELP));
    }
    let mut lines = Vec::new();
    for (title, rows) in sections {
        lines.push(Line::styled(
            title,
            Style::new().fg(th().bright).add_modifier(Modifier::BOLD),
        ));
        for (k, v) in rows.iter() {
            lines.push(Line::from(vec![
                Span::styled(format!("  {k:<28}"), s(nt().white)),
                Span::styled(v.to_string(), s(nt().dim)),
            ]));
        }
        lines.push(Line::raw(""));
    }
    let r = centered(area, 84, lines.len() as u16 + 2);
    let inner = modal_frame(f, r, " Help ", "↑↓ scroll · any other key closes");
    let max = (lines.len() as u16).saturating_sub(inner.height);
    f.render_widget(Paragraph::new(lines).scroll((scroll.min(max), 0)), inner);
}
