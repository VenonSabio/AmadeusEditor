//! Preview monitor. Frames are rendered on a background thread; the UI only
//! uploads the newest finished frame, so heavy effects never freeze editing.

use std::sync::Arc;

use amadeus_core::model::Project;
use crossbeam_channel::{bounded, Receiver, Sender};
use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use parking_lot::Mutex;

use crate::app::Shared;
use crate::theme;

/// Renders a project frame: (project, sequence id, time, width, height) -> straight RGBA8.
pub type RenderFn = Arc<dyn Fn(&Project, &str, f64, u32, u32) -> Vec<u8> + Send + Sync>;

#[derive(Clone)]
struct Request {
    project: Arc<Project>,
    seq: String,
    t: f64,
    w: u32,
    h: u32,
    key: (u64, i64, u32, u32),
}

pub struct Frame {
    pub key: (u64, i64, u32, u32),
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    pub ms: f32,
}

pub struct PreviewRenderer {
    latest: Arc<Mutex<Option<Request>>>,
    wake: Sender<()>,
    done: Receiver<Frame>,
    pub texture: Option<egui::TextureHandle>,
    pub shown_key: Option<(u64, i64, u32, u32)>,
    requested_key: Option<(u64, i64, u32, u32)>,
    pub last_ms: f32,
    /// rendered frames shown and their render times (for --bench)
    pub stats: Vec<f32>,
    pub enabled: bool,
    /// the last rendered frame (for scopes / snapshot)
    pub last_frame: Option<Arc<Frame>>,
}

impl PreviewRenderer {
    pub fn new(render: Option<RenderFn>) -> PreviewRenderer {
        let latest: Arc<Mutex<Option<Request>>> = Arc::new(Mutex::new(None));
        let (wake_tx, wake_rx) = bounded::<()>(1);
        let (done_tx, done_rx) = bounded::<Frame>(2);
        let enabled = render.is_some();
        if let Some(render) = render {
            let latest2 = latest.clone();
            std::thread::Builder::new()
                .name("preview-render".into())
                .spawn(move || {
                    while wake_rx.recv().is_ok() {
                        let Some(req) = latest2.lock().take() else { continue };
                        let t0 = std::time::Instant::now();
                        let rgba = render(&req.project, &req.seq, req.t, req.w, req.h);
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        if done_tx.send(Frame { key: req.key, w: req.w, h: req.h, rgba, ms }).is_err() {
                            break;
                        }
                    }
                })
                .ok();
        }
        PreviewRenderer { latest, wake: wake_tx, done: done_rx, texture: None, shown_key: None, requested_key: None, last_ms: 0.0, stats: vec![], enabled, last_frame: None }
    }

    pub fn request(&mut self, project: &Project, revision: u64, t: f64, w: u32, h: u32) {
        if !self.enabled {
            return;
        }
        let fps = project.seq().fps;
        let key = (revision, (t * fps + 1e-6).floor() as i64, w, h);
        if self.requested_key == Some(key) {
            return;
        }
        self.requested_key = Some(key);
        *self.latest.lock() = Some(Request { project: Arc::new(project.clone()), seq: project.active_sequence.clone(), t, w, h, key });
        let _ = self.wake.try_send(());
    }

    /// The frame on screen is the last one requested.
    pub fn is_current(&self) -> bool {
        self.requested_key.is_some() && self.requested_key == self.shown_key
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut newest = None;
        while let Ok(f) = self.done.try_recv() {
            newest = Some(f);
        }
        if let Some(f) = newest {
            let img = egui::ColorImage::from_rgba_unmultiplied([f.w as usize, f.h as usize], &f.rgba);
            match &mut self.texture {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => self.texture = Some(ctx.load_texture("preview", img, egui::TextureOptions::LINEAR)),
            }
            self.shown_key = Some(f.key);
            self.last_ms = f.ms;
            self.stats.push(f.ms);
            self.last_frame = Some(Arc::new(f));
        }
        if self.requested_key != self.shown_key {
            ctx.request_repaint();
        }
    }
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    let seq = sh.doc.project.seq();
    let (sw, sh_) = (seq.width as f32, seq.height as f32);
    let fps = seq.fps;
    // transport bar at the bottom
    let bar_h = 34.0;
    let avail = ui.available_rect_before_wrap();
    let view = Rect::from_min_max(avail.min, Pos2::new(avail.right(), avail.bottom() - bar_h));
    let painter = ui.painter_at(view);
    painter.rect_filled(view, 0.0, Color32::from_rgb(10, 10, 12));
    if sh.doc.project.seq().tracks.iter().all(|t| t.clips.is_empty()) {
        welcome(ui, sh, avail);
        ui.allocate_rect(avail, egui::Sense::hover());
        return;
    }
    let k = (view.width() / sw).min(view.height() / sh_).max(0.01);
    let frame_rect = Rect::from_center_size(view.center(), Vec2::new(sw * k, sh_ * k));

    // render at display size * preview scale (never above sequence size)
    let ppp = ui.ctx().pixels_per_point();
    let scale = sh.st.preview_scale.clamp(0.1, 1.0);
    // preview scale = fraction of the sequence resolution, capped by the on-screen size
    let rw = (sw * scale).min(frame_rect.width() * ppp).max(16.0);
    let rh = (rw * sh_ / sw).round().max(16.0);
    let rev = sh.doc.revision;
    let t = sh.st.playhead;
    let project = &sh.doc.project;
    sh.preview.request(project, rev, t, rw.round() as u32, rh as u32);
    sh.preview.poll(ui.ctx());

    if let Some(tex) = &sh.preview.texture {
        painter.image(tex.id(), frame_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
    } else {
        painter.rect_filled(frame_rect, 0.0, Color32::BLACK);
        let msg = if sh.preview.enabled { "Renderizando…" } else { "Motor de render ainda não conectado" };
        painter.text(frame_rect.center(), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(14.0), theme::TEXT_DIM);
    }
    if sh.st.show_safe_areas {
        for f in [0.9f32, 0.8] {
            let r = Rect::from_center_size(frame_rect.center(), frame_rect.size() * f);
            painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_white_alpha(90)), egui::StrokeKind::Inside);
        }
        painter.line_segment([Pos2::new(frame_rect.center().x - 10.0, frame_rect.center().y), Pos2::new(frame_rect.center().x + 10.0, frame_rect.center().y)], Stroke::new(1.0, Color32::from_white_alpha(120)));
        painter.line_segment([Pos2::new(frame_rect.center().x, frame_rect.center().y - 10.0), Pos2::new(frame_rect.center().x, frame_rect.center().y + 10.0)], Stroke::new(1.0, Color32::from_white_alpha(120)));
    }
    // drag on the preview moves the selected clip (position) — direct manipulation
    let resp = ui.interact(frame_rect, ui.id().with("preview_drag"), egui::Sense::drag());
    if resp.dragged() && !sh.st.selection.is_empty() {
        let d = resp.drag_delta() / k;
        let ids = sh.st.selected_ids();
        let t = sh.st.playhead;
        sh.live_edit("Mover no preview", move |p| {
            for id in &ids {
                if let Some(c) = p.seq_mut().clip_mut(id) {
                    let local = t - c.start;
                    let x = c.transform.x.at(local) + d.x as f64;
                    let y = c.transform.y.at(local) + d.y as f64;
                    c.transform.x.set(local, x);
                    c.transform.y.set(local, y);
                }
            }
        });
    }

    // transport
    let bar = Rect::from_min_max(Pos2::new(avail.left(), avail.bottom() - bar_h), avail.max);
    let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::left_to_right(egui::Align::Center)));
    let ui = &mut bar_ui;
    ui.label(egui::RichText::new(amadeus_core::model::timecode(t, fps)).monospace().size(15.0).color(theme::TEXT));
    ui.separator();
    if ui.button("⏮").on_hover_text("Início (Home)").clicked() {
        sh.seek(0.0);
    }
    if ui.button("◀|").on_hover_text("Quadro anterior (←)").clicked() {
        crate::actions::step_frames(sh, -1);
    }
    let play_lbl = if sh.st.playing { "⏸" } else { "▶" };
    if ui.button(egui::RichText::new(play_lbl).size(16.0)).on_hover_text("Reproduzir/pausar (Espaço)").clicked() {
        sh.toggle_play();
    }
    if ui.button("|▶").on_hover_text("Próximo quadro (→)").clicked() {
        crate::actions::step_frames(sh, 1);
    }
    if ui.button("⏭").on_hover_text("Fim (End)").clicked() {
        let d = sh.doc.project.seq().duration();
        sh.seek(d);
    }
    ui.toggle_value(&mut sh.st.loop_play, "🔁").on_hover_text("Repetir (entrada/saída ou sequência)");
    ui.separator();
    ui.label("Preview");
    egui::ComboBox::from_id_salt("pscale").selected_text(format!("{:.0}%", scale * 100.0)).width(60.0).show_ui(ui, |ui| {
        for s in [1.0f32, 0.5, 0.25] {
            ui.selectable_value(&mut sh.st.preview_scale, s, format!("{:.0}%", s * 100.0));
        }
    });
    ui.toggle_value(&mut sh.st.show_safe_areas, "⌗").on_hover_text("Áreas de segurança");
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        if sh.preview.enabled {
            ui.label(egui::RichText::new(format!("{:.0} ms/quadro", sh.preview.last_ms)).small().color(theme::TEXT_DIM));
        }
    });
}


/// Start screen shown while the sequence is empty.
fn welcome(ui: &mut egui::Ui, sh: &mut Shared, view: Rect) {
    let w = 460.0f32.min(view.width() - 24.0);
    let area = Rect::from_center_size(view.center(), Vec2::new(w, (view.height() - 16.0).min(440.0)));
    ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
        ui.vertical_centered(|ui| {
            ui.label(egui::RichText::new("◆ AMADEUS EDITOR").size(26.0).strong().color(theme::ACCENT));
            ui.label(egui::RichText::new("Arraste vídeos para cá ou escolha por onde começar").color(theme::TEXT_DIM));
            ui.add_space(14.0);
            let big = |ui: &mut egui::Ui, text: &str, primary: bool| {
                let mut b = egui::Button::new(egui::RichText::new(text).size(15.0).strong().color(if primary { Color32::WHITE } else { theme::TEXT })).min_size(Vec2::new(w * 0.8, 38.0));
                if primary {
                    b = b.fill(theme::ACCENT);
                }
                ui.add(b).clicked()
            };
            if big(ui, "➕  Importar vídeos e começar a editar", true) {
                sh.ui_cmds.push("Importar mídia");
            }
            ui.add_space(4.0);
            if big(ui, "◆  Pedir uma edição para a Amadeus AI", false) {
                sh.ui_cmds.push("Importar mídia");
                sh.focus_tab = Some(crate::app::Tab::Ai);
            }
            ui.add_space(4.0);
            if big(ui, "🗜  Só comprimir um vídeo (deixar leve)", false) {
                sh.focus_tab = Some(crate::app::Tab::Compress);
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space((ui.available_width() - w * 0.8).max(0.0) / 2.0);
                if ui.add(egui::Button::new("📂 Abrir projeto").min_size(Vec2::new(w * 0.4 - 4.0, 30.0))).clicked() {
                    sh.ui_cmds.push("Abrir projeto");
                }
                if ui.add(egui::Button::new("✨ Ver um exemplo").min_size(Vec2::new(w * 0.4 - 4.0, 30.0))).clicked() {
                    sh.ui_cmds.push("Projeto de exemplo");
                }
            });
            let recent = crate::app::recent_projects();
            if !recent.is_empty() {
                ui.add_space(12.0);
                ui.label(egui::RichText::new("Recentes").small().strong().color(theme::TEXT_DIM));
                for p in recent.iter().take(4) {
                    let name = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    if ui.link(name).on_hover_text(p.display().to_string()).clicked() {
                        sh.open_recent = Some(p.clone());
                    }
                }
            }
        });
    });
}
