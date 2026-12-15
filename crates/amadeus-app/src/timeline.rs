//! Timeline panel: custom-painted, virtualized (only visible clips are drawn).
//!
//! Live drags work on a snapshot: at drag start the project is cloned and a
//! Document interaction begins; every frame the edit is re-applied to a fresh
//! copy of the snapshot, and the release commits a single undo step.

use std::collections::HashSet;

use amadeus_core::edit::{snap_time, PlaceMode};
use amadeus_core::model::*;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};

use crate::app::Shared;
use crate::state::Tool;
use crate::theme;

pub const HEADER_W: f32 = 168.0;
pub const RULER_H: f32 = 26.0;
const EDGE_PX: f32 = 7.0;
const SNAP_PX: f32 = 9.0;

/// Payload for dragging media from the browser onto the timeline.
#[derive(Clone, Debug)]
pub struct MediaDrag(pub Vec<String>);

#[derive(Clone)]
pub enum DragOp {
    Move { ids: Vec<String>, origin: Project, start: Pos2, start_row: usize, anchor_t: f64, anchor_end: f64 },
    TrimStart { id: String, origin: Project, ripple: bool, start_t: f64 },
    TrimEnd { id: String, origin: Project, ripple: bool, start_t: f64 },
    Roll { left: String, right: String, origin: Project },
    Slip { id: String, origin: Project, start: Pos2 },
    Slide { id: String, origin: Project, start: Pos2 },
    Scrub,
    Marquee { start: Pos2 },
    Pan { start: Pos2, scroll_t: f64 },
}

/// A visible row of the timeline.
#[derive(Clone)]
struct Row {
    track_index: usize,
    y0: f32,
    h: f32,
}

fn layout_rows(seq: &Sequence, top: f32) -> Vec<Row> {
    let mut rows = vec![];
    let mut y = top;
    // video tracks: highest index on top
    for (i, t) in seq.tracks.iter().enumerate().rev().filter(|(_, t)| t.kind == TrackKind::Video) {
        rows.push(Row { track_index: i, y0: y, h: t.height });
        y += t.height;
    }
    y += 6.0; // A/V divider
    for (i, t) in seq.tracks.iter().enumerate().filter(|(_, t)| t.kind == TrackKind::Audio) {
        rows.push(Row { track_index: i, y0: y, h: t.height });
        y += t.height;
    }
    rows
}

struct Geo {
    left: f32,
    pps: f32,
    scroll_t: f64,
}

impl Geo {
    fn x(&self, t: f64) -> f32 {
        self.left + ((t - self.scroll_t) as f32) * self.pps
    }
    fn t(&self, x: f32) -> f64 {
        self.scroll_t + ((x - self.left) / self.pps) as f64
    }
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    toolbar(ui, sh);
    ui.separator();
    let avail = ui.available_rect_before_wrap();
    let (resp, painter) = ui.allocate_painter(avail.size(), Sense::click_and_drag());
    let rect = resp.rect;
    painter.rect_filled(rect, 0.0, theme::BG_DARK);

    let seq_snapshot = sh.doc.project.seq().clone();
    let fps = seq_snapshot.fps;
    let geo = Geo { left: rect.left() + HEADER_W, pps: sh.st.px_per_sec, scroll_t: sh.st.scroll_t };
    let tracks_top = rect.top() + RULER_H - sh.st.scroll_y;
    let rows = layout_rows(&seq_snapshot, tracks_top);
    let content_rect = Rect::from_min_max(Pos2::new(geo.left, rect.top() + RULER_H), rect.max);

    // ---------------------------------------------------------------- input: zoom/scroll
    let hover = ui.rect_contains_pointer(rect);
    if hover {
        let (scroll, mods, pointer) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers, i.pointer.hover_pos()));
        if mods.ctrl || mods.command {
            let zoom = ui.input(|i| i.zoom_delta());
            let factor = if zoom != 1.0 { zoom } else { (1.0 + scroll.y * 0.002).clamp(0.5, 2.0) };
            if (factor - 1.0).abs() > 1e-4 {
                let px = pointer.map(|p| p.x).unwrap_or(geo.left);
                let t_at = geo.t(px);
                sh.st.px_per_sec = (sh.st.px_per_sec * factor).clamp(0.5, 4000.0);
                sh.st.scroll_t = (t_at - ((px - geo.left) / sh.st.px_per_sec) as f64).max(0.0);
            }
        } else if mods.shift {
            sh.st.scroll_t = (sh.st.scroll_t - (scroll.y + scroll.x) as f64 / sh.st.px_per_sec as f64).max(0.0);
        } else {
            sh.st.scroll_t = (sh.st.scroll_t - scroll.x as f64 / sh.st.px_per_sec as f64).max(0.0);
            let total_h: f32 = rows.last().map(|r| r.y0 + r.h - tracks_top).unwrap_or(0.0);
            let max_scroll = (total_h - (rect.height() - RULER_H) + 40.0).max(0.0);
            sh.st.scroll_y = (sh.st.scroll_y - scroll.y).clamp(0.0, max_scroll);
        }
    }

    // ---------------------------------------------------------------- draw tracks & clips
    let painter_clip = painter.with_clip_rect(Rect::from_min_max(Pos2::new(rect.left(), rect.top() + RULER_H), rect.max));
    let t0 = geo.t(geo.left);
    let t1 = geo.t(rect.right());
    let selected: HashSet<String> = sh.st.selection.clone();

    for row in &rows {
        let tr = &seq_snapshot.tracks[row.track_index];
        let row_rect = Rect::from_min_size(Pos2::new(rect.left(), row.y0), Vec2::new(rect.width(), row.h));
        if !row_rect.intersects(rect) {
            continue;
        }
        let lane = Rect::from_min_max(Pos2::new(geo.left, row.y0), Pos2::new(rect.right(), row.y0 + row.h));
        let lane_col = if sh.st.selected_track.as_deref() == Some(tr.id.as_str()) { theme::LANE_SEL } else { theme::LANE };
        painter_clip.rect_filled(lane.shrink2(Vec2::new(0.0, 0.5)), 0.0, lane_col);
        for c in tr.clips_in(t0, t1) {
            draw_clip(&painter_clip, sh, &geo, row, tr, c, selected.contains(&c.id), fps);
        }
    }
    // A/V divider line
    if let Some(first_audio) = rows.iter().find(|r| seq_snapshot.tracks[r.track_index].kind == TrackKind::Audio) {
        let y = first_audio.y0 - 3.0;
        painter_clip.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(2.0, theme::BORDER));
    }

    // ---------------------------------------------------------------- headers
    let header_painter = painter.with_clip_rect(Rect::from_min_max(Pos2::new(rect.left(), rect.top() + RULER_H), Pos2::new(geo.left, rect.bottom())));
    header_painter.rect_filled(Rect::from_min_max(Pos2::new(rect.left(), rect.top() + RULER_H), Pos2::new(geo.left, rect.bottom())), 0.0, theme::PANEL);
    for row in &rows {
        track_header(ui, &header_painter, sh, row, rect, &seq_snapshot);
    }

    // ---------------------------------------------------------------- ruler
    draw_ruler(&painter, rect, &geo, fps, &seq_snapshot);

    // ---------------------------------------------------------------- interaction
    let pointer = ui.input(|i| i.pointer.interact_pos());
    let mods = ui.input(|i| i.modifiers);
    let pps = sh.st.px_per_sec;
    let snap_tol = (SNAP_PX / pps) as f64;

    // hit test
    let hit = pointer.and_then(|p| hit_test(p, &rows, &seq_snapshot, &geo));
    let hit_row = pointer.and_then(|p| rows.iter().find(|r| p.y >= r.y0 && p.y < r.y0 + r.h).cloned());

    // cursor feedback
    if let (Some(p), true) = (pointer, hover) {
        if content_rect.contains(p) {
            match (&sh.st.tool, &hit) {
                (Tool::Blade, _) => ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair),
                (_, Some(h)) if h.edge != Edge::Body => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal),
                (Tool::Slip | Tool::Slide, Some(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeColumn),
                (Tool::Hand, _) => ui.ctx().set_cursor_icon(egui::CursorIcon::Grab),
                _ => {}
            }
        }
    }

    if resp.drag_started() {
        if let Some(p) = resp.interact_pointer_pos() {
            let in_ruler = p.y < rect.top() + RULER_H && p.x >= geo.left;
            let in_content = content_rect.contains(p);
            if in_ruler {
                sh.drag = Some(DragOp::Scrub);
            } else if in_content && (sh.st.tool == Tool::Hand || ui.input(|i| i.pointer.middle_down())) {
                sh.drag = Some(DragOp::Pan { start: p, scroll_t: sh.st.scroll_t });
            } else if in_content {
                if let Some(h) = &hit {
                    let tr_locked = seq_snapshot.tracks[h.track_index].locked;
                    if !tr_locked {
                        let origin = sh.doc.project.clone();
                        match (sh.st.tool, h.edge) {
                            (Tool::Blade, _) => {}
                            (Tool::Roll, Edge::Start) | (Tool::Roll, Edge::End) => {
                                let tr = &seq_snapshot.tracks[h.track_index];
                                let ci = tr.clips.iter().position(|c| c.id == h.clip_id).unwrap();
                                let pair = if h.edge == Edge::Start {
                                    if ci > 0 { Some((tr.clips[ci - 1].id.clone(), h.clip_id.clone())) } else { None }
                                } else {
                                    tr.clips.get(ci + 1).map(|n| (h.clip_id.clone(), n.id.clone()))
                                };
                                if let Some((l, r)) = pair {
                                    sh.doc.begin_interaction("Edição de rolagem");
                                    sh.drag = Some(DragOp::Roll { left: l, right: r, origin });
                                }
                            }
                            (tool, Edge::Start) => {
                                sh.doc.begin_interaction("Aparar início");
                                let c = seq_snapshot.clip(&h.clip_id).unwrap();
                                sh.drag = Some(DragOp::TrimStart { id: h.clip_id.clone(), origin, ripple: tool == Tool::Ripple, start_t: c.start });
                            }
                            (tool, Edge::End) => {
                                sh.doc.begin_interaction("Aparar fim");
                                let c = seq_snapshot.clip(&h.clip_id).unwrap();
                                sh.drag = Some(DragOp::TrimEnd { id: h.clip_id.clone(), origin, ripple: tool == Tool::Ripple, start_t: c.end() });
                            }
                            (Tool::Slip, Edge::Body) => {
                                sh.doc.begin_interaction("Slip");
                                sh.drag = Some(DragOp::Slip { id: h.clip_id.clone(), origin, start: p });
                            }
                            (Tool::Slide, Edge::Body) => {
                                sh.doc.begin_interaction("Slide");
                                sh.drag = Some(DragOp::Slide { id: h.clip_id.clone(), origin, start: p });
                            }
                            (_, Edge::Body) => {
                                if !sh.st.selection.contains(&h.clip_id) {
                                    if !(mods.shift || mods.ctrl) {
                                        sh.st.selection.clear();
                                    }
                                    sh.st.selection.insert(h.clip_id.clone());
                                }
                                let ids: Vec<String> = sh.doc.project.seq().expand_selection(&sh.st.selected_ids());
                                let c = seq_snapshot.clip(&h.clip_id).unwrap();
                                let row_idx = rows.iter().position(|r| r.track_index == h.track_index).unwrap_or(0);
                                sh.doc.begin_interaction("Mover clipes");
                                sh.drag = Some(DragOp::Move { ids, origin, start: p, start_row: row_idx, anchor_t: c.start, anchor_end: c.end() });
                            }
                        }
                    }
                } else {
                    sh.drag = Some(DragOp::Marquee { start: p });
                }
            }
        }
    }

    if let (Some(op), Some(p)) = (sh.drag.clone(), resp.interact_pointer_pos().or(pointer)) {
        if resp.dragged() || resp.drag_stopped() {
            apply_drag(sh, &op, p, &geo, &rows, snap_tol, mods.alt, rect);
        }
        if let DragOp::Marquee { start } = op {
            let r = Rect::from_two_pos(start, p);
            painter.rect_filled(r, 0.0, theme::ACCENT.gamma_multiply(0.12));
            painter.rect_stroke(r, 0.0, Stroke::new(1.0, theme::ACCENT), StrokeKind::Inside);
            if resp.drag_stopped() {
                if !(mods.shift || mods.ctrl) {
                    sh.st.selection.clear();
                }
                for row in &rows {
                    if row.y0 + row.h < r.top() || row.y0 > r.bottom() {
                        continue;
                    }
                    let tr = &seq_snapshot.tracks[row.track_index];
                    for c in tr.clips_in(geo.t(r.left()), geo.t(r.right())) {
                        sh.st.selection.insert(c.id.clone());
                    }
                }
            }
        }
    }
    if resp.drag_stopped() {
        if let Some(op) = sh.drag.take() {
            match op {
                DragOp::Scrub | DragOp::Marquee { .. } | DragOp::Pan { .. } => {}
                _ => sh.doc.end_interaction(),
            }
        }
    }

    // clicks
    if resp.clicked() {
        if let Some(p) = resp.interact_pointer_pos() {
            if p.y < rect.top() + RULER_H && p.x >= geo.left {
                sh.seek(geo.t(p.x).max(0.0));
            } else if content_rect.contains(p) {
                match (sh.st.tool, &hit) {
                    (Tool::Blade, _) => {
                        let mut t = sh.doc.project.seq().snap(geo.t(p.x));
                        if sh.st.snapping {
                            let (s, _) = snap_time(t, &[sh.st.playhead], snap_tol);
                            t = s;
                        }
                        if mods.shift {
                            sh.doc.edit("Lâmina em todas as tracks", |pr| {
                                pr.seq_mut().split_all(t, None);
                            });
                        } else if let Some(h) = &hit {
                            let id = h.clip_id.clone();
                            sh.doc.edit("Dividir clipe", |pr| {
                                let ids = pr.seq().companions(&id);
                                pr.seq_mut().split_all(t, Some(&ids));
                            });
                        }
                    }
                    (_, Some(h)) => {
                        if mods.ctrl || mods.shift {
                            if !sh.st.selection.remove(&h.clip_id) {
                                sh.st.selection.insert(h.clip_id.clone());
                            }
                        } else {
                            sh.st.selection.clear();
                            sh.st.selection.insert(h.clip_id.clone());
                        }
                        sh.st.selected_track = Some(seq_snapshot.tracks[h.track_index].id.clone());
                    }
                    (_, None) => {
                        sh.st.selection.clear();
                        if let Some(r) = &hit_row {
                            sh.st.selected_track = Some(seq_snapshot.tracks[r.track_index].id.clone());
                        }
                    }
                }
            }
        }
    }
    if resp.double_clicked() {
        if let Some(h) = &hit {
            // double click: move playhead into the clip & focus inspector
            let c = seq_snapshot.clip(&h.clip_id).unwrap();
            if !(sh.st.playhead >= c.start && sh.st.playhead < c.end()) {
                sh.seek(c.start);
            }
        }
    }

    // context menu
    let ctx_hit = hit.clone();
    resp.context_menu(|ui| {
        if let Some(h) = &ctx_hit {
            if !sh.st.selection.contains(&h.clip_id) {
                sh.st.selection.clear();
                sh.st.selection.insert(h.clip_id.clone());
            }
            clip_menu(ui, sh);
        } else {
            if ui.button("Colar aqui").clicked() {
                if let Some(p) = pointer {
                    sh.seek(geo.t(p.x).max(0.0));
                }
                crate::actions::paste(sh);
                ui.close();
            }
            if let Some(r) = &hit_row {
                let ti = r.track_index;
                let t_at = pointer.map(|p| geo.t(p.x)).unwrap_or(0.0);
                if ui.button("Fechar espaço vazio (ripple)").clicked() {
                    sh.doc.edit("Fechar espaço", |pr| {
                        pr.seq_mut().close_gap_at(ti, t_at);
                    });
                    ui.close();
                }
                if ui.button("Fechar todos os espaços da track").clicked() {
                    sh.doc.edit("Fechar espaços", |pr| pr.seq_mut().close_all_gaps(ti));
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("Adicionar marcador").clicked() {
                let t = sh.st.playhead;
                sh.doc.edit("Marcador", |pr| pr.seq_mut().add_marker(t, ""));
                ui.close();
            }
        }
    });

    // media drop
    if let Some(p) = pointer {
        if content_rect.contains(p) {
            if let Some(payload) = egui::DragAndDrop::payload::<MediaDrag>(ui.ctx()) {
                // ghost
                let t = geo.t(p.x).max(0.0);
                let dur: f64 = payload.0.iter().filter_map(|id| sh.doc.project.media.get(id)).map(|m| m.default_clip_duration()).sum();
                if let Some(r) = &hit_row {
                    let ghost = Rect::from_min_max(Pos2::new(geo.x(t), r.y0 + 2.0), Pos2::new(geo.x(t + dur), r.y0 + r.h - 2.0));
                    painter.rect_stroke(ghost, 3.0, Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
                }
                if ui.input(|i| i.pointer.any_released()) {
                    if let Some(MediaDrag(ids)) = egui::DragAndDrop::take_payload::<MediaDrag>(ui.ctx()).map(|a| (*a).clone()) {
                        let mut t = geo.t(p.x).max(0.0);
                        if sh.st.snapping {
                            let targets = sh.doc.project.seq().snap_targets(&HashSet::new());
                            t = snap_time(t, &targets, snap_tol).0;
                        }
                        let track = hit_row.as_ref().map(|r| r.track_index);
                        let mode = if mods.ctrl { PlaceMode::Insert } else { PlaceMode::Overwrite };
                        sh.doc.edit("Inserir mídia", |pr| {
                            let mut tt = t;
                            for id in &ids {
                                let created = pr.insert_media(id, tt, track, mode);
                                if let Some(c) = created.first().and_then(|cid| pr.seq().clip(cid)) {
                                    tt = c.end();
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- playhead & markers
    let ph_x = geo.x(sh.st.playhead);
    if ph_x >= geo.left && ph_x <= rect.right() {
        painter.line_segment([Pos2::new(ph_x, rect.top()), Pos2::new(ph_x, rect.bottom())], Stroke::new(1.5, theme::PLAYHEAD));
        let tri = vec![Pos2::new(ph_x - 6.0, rect.top()), Pos2::new(ph_x + 6.0, rect.top()), Pos2::new(ph_x, rect.top() + 9.0)];
        painter.add(egui::Shape::convex_polygon(tri, theme::PLAYHEAD, Stroke::NONE));
    }
    // follow playhead while playing
    if sh.st.playing {
        let vis_w = (rect.right() - geo.left) / sh.st.px_per_sec;
        if sh.st.playhead > sh.st.scroll_t + vis_w as f64 * 0.95 || sh.st.playhead < sh.st.scroll_t {
            sh.st.scroll_t = (sh.st.playhead - vis_w as f64 * 0.05).max(0.0);
        }
    }
}

// -------------------------------------------------------------------- toolbar

fn toolbar(ui: &mut egui::Ui, sh: &mut Shared) {
    ui.horizontal(|ui| {
        for tool in Tool::ALL {
            let sel = sh.st.tool == tool;
            if ui.selectable_label(sel, tool.icon()).on_hover_text(tool.label()).clicked() {
                sh.st.tool = tool;
            }
        }
        ui.separator();
        ui.toggle_value(&mut sh.st.snapping, "🧲").on_hover_text("Snapping (S)");
        ui.separator();
        if ui.button("➕ Vídeo").on_hover_text("Adicionar track de vídeo").clicked() {
            sh.doc.edit("Adicionar track", |p| {
                p.seq_mut().add_track(TrackKind::Video);
            });
        }
        if ui.button("➕ Áudio").on_hover_text("Adicionar track de áudio").clicked() {
            sh.doc.edit("Adicionar track", |p| {
                p.seq_mut().add_track(TrackKind::Audio);
            });
        }
        if ui.button("T Texto").on_hover_text("Adicionar título no playhead").clicked() {
            crate::actions::add_text(sh, "Título");
        }
        ui.separator();
        ui.label("Zoom");
        let mut z = sh.st.px_per_sec.ln();
        if ui.add(egui::Slider::new(&mut z, (0.5f32).ln()..=(4000f32).ln()).show_value(false)).changed() {
            sh.st.px_per_sec = z.exp();
        }
        if ui.button("Ajustar").on_hover_text("Mostrar a sequência inteira (Shift+Z)").clicked() {
            sh.fit_timeline = true;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let seq = sh.doc.project.seq();
            ui.label(egui::RichText::new(format!("Duração {}", seq.timecode(seq.duration()))).monospace());
        });
    });
}

// -------------------------------------------------------------------- ruler

fn draw_ruler(painter: &egui::Painter, rect: Rect, geo: &Geo, fps: f64, seq: &Sequence) {
    let r = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + RULER_H));
    painter.rect_filled(r, 0.0, theme::PANEL);
    painter.line_segment([Pos2::new(r.left(), r.bottom()), Pos2::new(r.right(), r.bottom())], Stroke::new(1.0, theme::BORDER));
    // choose a tick step so labels are >= 80 px apart
    let steps = [1.0 / fps, 2.0 / fps, 5.0 / fps, 10.0 / fps, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0];
    let step = steps.iter().cloned().find(|s| (*s as f32) * geo.pps >= 80.0).unwrap_or(3600.0);
    let minor = step / 5.0;
    let t_start = geo.t(geo.left).max(0.0);
    let t_end = geo.t(rect.right());
    let mut t = (t_start / minor).floor() * minor;
    let font = FontId::monospace(10.0);
    while t <= t_end {
        let x = geo.x(t);
        if x >= geo.left {
            let major = ((t / step).round() * step - t).abs() < minor * 0.01;
            let h = if major { 10.0 } else { 4.0 };
            painter.line_segment([Pos2::new(x, r.bottom() - h), Pos2::new(x, r.bottom())], Stroke::new(1.0, theme::TEXT_DIM));
            if major {
                painter.text(Pos2::new(x + 3.0, r.top() + 2.0), Align2::LEFT_TOP, timecode(t, fps), font.clone(), theme::TEXT_DIM);
            }
        }
        t += minor;
    }
    for m in &seq.markers {
        let x = geo.x(m.t);
        if x >= geo.left && x <= rect.right() {
            let c = theme::c32(m.color);
            let tri = vec![Pos2::new(x - 5.0, r.top() + 12.0), Pos2::new(x + 5.0, r.top() + 12.0), Pos2::new(x, r.bottom())];
            painter.add(egui::Shape::convex_polygon(tri, c, Stroke::NONE));
        }
    }
    if let (Some(i), Some(o)) = (seq.in_point, seq.out_point) {
        let a = geo.x(i).max(geo.left);
        let b = geo.x(o).min(rect.right());
        if b > a {
            painter.rect_filled(Rect::from_min_max(Pos2::new(a, r.bottom() - 4.0), Pos2::new(b, r.bottom())), 0.0, theme::ACCENT);
        }
    }
    painter.text(Pos2::new(rect.left() + 8.0, r.center().y), Align2::LEFT_CENTER, timecode(geo.t(geo.left).max(0.0), fps), FontId::monospace(11.0), theme::TEXT);
}

// -------------------------------------------------------------------- clips

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Edge {
    Start,
    End,
    Body,
}

#[derive(Clone, Debug)]
struct Hit {
    track_index: usize,
    clip_id: String,
    edge: Edge,
}

fn hit_test(p: Pos2, rows: &[Row], seq: &Sequence, geo: &Geo) -> Option<Hit> {
    if p.x < geo.left {
        return None;
    }
    let row = rows.iter().find(|r| p.y >= r.y0 && p.y < r.y0 + r.h)?;
    let tr = &seq.tracks[row.track_index];
    let t = geo.t(p.x);
    let tol = (EDGE_PX / geo.pps) as f64;
    // prefer edges (including the one just outside the clip)
    for c in tr.clips_in(t - tol, t + tol) {
        let xs = geo.x(c.start);
        let xe = geo.x(c.end());
        let w = xe - xs;
        let edge_zone = EDGE_PX.min(w / 3.0);
        if (p.x - xs).abs() <= edge_zone && p.x >= xs - 2.0 {
            return Some(Hit { track_index: row.track_index, clip_id: c.id.clone(), edge: Edge::Start });
        }
        if (p.x - xe).abs() <= edge_zone && p.x <= xe + 2.0 {
            return Some(Hit { track_index: row.track_index, clip_id: c.id.clone(), edge: Edge::End });
        }
    }
    let c = tr.clip_at(t)?;
    Some(Hit { track_index: row.track_index, clip_id: c.id.clone(), edge: Edge::Body })
}

#[allow(clippy::too_many_arguments)]
fn draw_clip(p: &egui::Painter, sh: &mut Shared, geo: &Geo, row: &Row, tr: &Track, c: &Clip, selected: bool, fps: f64) {
    let x0 = geo.x(c.start);
    let x1 = geo.x(c.end());
    let r = Rect::from_min_max(Pos2::new(x0, row.y0 + 2.0), Pos2::new(x1.max(x0 + 2.0), row.y0 + row.h - 2.0));
    let base = clip_color(sh, tr, c);
    let fill = if c.enabled { base } else { base.gamma_multiply(0.35) };
    let fill = if tr.muted || tr.hidden { fill.gamma_multiply(0.6) } else { fill };
    p.rect_filled(r, CornerRadius::same(4), fill);

    // waveform for audio clips
    if tr.kind == TrackKind::Audio && c.kind == ClipKind::Media && r.width() > 4.0 {
        if let Some(m) = c.media_id.as_ref().and_then(|id| sh.doc.project.media.get(id)).cloned() {
            if let Some(peaks) = sh.pool.peaks(&m) {
                let mid = r.center().y + 6.0;
                let amp = (r.height() - 16.0) * 0.5;
                let gain = 10f64.powf(c.audio.volume_db.at(0.0) / 20.0) as f32;
                let step = 2.0f32;
                let mut x = r.left().max(geo.left);
                let xr = r.right().min(p.clip_rect().right());
                let wave_col = Color32::from_rgba_unmultiplied(220, 255, 230, 150);
                while x < xr {
                    let ta = geo.t(x);
                    let tb = geo.t(x + step);
                    let sa = c.source_time(ta);
                    let sb = c.source_time(tb);
                    let (lo, hi) = peaks.range(sa.min(sb), sa.max(sb).max(sa.min(sb) + 1e-4));
                    let hi = (hi * gain).clamp(-1.0, 1.0);
                    let lo = (lo * gain).clamp(-1.0, 1.0);
                    p.line_segment([Pos2::new(x, mid - hi * amp), Pos2::new(x, mid - lo * amp)], Stroke::new(step, wave_col));
                    x += step;
                }
            }
        }
    }
    // thumbnails for video/image clips (first frame + last frame if room)
    if tr.kind == TrackKind::Video && c.kind == ClipKind::Media && r.width() > 30.0 && r.height() > 30.0 {
        if let Some(m) = c.media_id.as_ref().and_then(|id| sh.doc.project.media.get(id)).cloned() {
            let th = r.height() - 18.0;
            if let Some(tex) = sh.thumbs.get(p.ctx(), &sh.pool, &m, c.source_time(c.start), th as u32) {
                let size = tex.resolution_vec2();
                let w = (th * size.x / size.y.max(1.0)).min(r.width() - 4.0);
                let tr_rect = Rect::from_min_size(Pos2::new(r.left() + 2.0, r.top() + 16.0), Vec2::new(w, th));
                p.image(tex.id(), tr_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
        }
    }
    // transition indicator
    if let Some(tn) = &c.transition_in {
        let tw = (tn.duration as f32 * geo.pps).min(r.width());
        let tr_rect = Rect::from_min_size(r.min, Vec2::new(tw, r.height()));
        p.rect_filled(tr_rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(255, 255, 255, 40));
        p.line_segment([tr_rect.left_bottom(), tr_rect.right_top()], Stroke::new(1.0, Color32::WHITE));
    }
    // fades
    let draw_fade = |len: f64, at_start: bool| {
        if len <= 0.0 {
            return;
        }
        let w = (len as f32 * geo.pps).min(r.width());
        let pts = if at_start { [r.left_bottom(), Pos2::new(r.left() + w, r.top())] } else { [Pos2::new(r.right() - w, r.top()), r.right_bottom()] };
        p.line_segment(pts, Stroke::new(1.5, Color32::from_white_alpha(180)));
    };
    let (fi, fo) = if tr.kind == TrackKind::Audio { (c.audio.fade_in, c.audio.fade_out) } else { (c.fade_in, c.fade_out) };
    draw_fade(fi, true);
    draw_fade(fo, false);
    // name + badges
    if r.width() > 18.0 {
        let mut label = c.display_name();
        if (c.speed.at(0.0) - 1.0).abs() > 1e-6 || c.speed.is_animated() {
            label = format!("{label}  [{:.0}%]", c.speed.at(0.0) * 100.0);
        }
        if c.reverse {
            label.push_str("  ⟲");
        }
        if !c.effects.is_empty() || !c.audio_effects.is_empty() {
            label.push_str("  fx");
        }
        let tp = p.with_clip_rect(r.intersect(p.clip_rect()));
        tp.text(Pos2::new(r.left() + 5.0, r.top() + 2.0), Align2::LEFT_TOP, label, FontId::proportional(11.0), theme::TEXT);
    }
    // keyframe diamonds of the selected clip
    if selected {
        let mut keys: Vec<f64> = vec![];
        for prop in Transform::PROPS {
            let mut tf = c.transform.clone();
            if let Some(a) = tf.prop_mut(prop) {
                keys.extend(a.keys().iter().map(|k| k.t));
            }
        }
        keys.extend(c.audio.volume_db.keys().iter().map(|k| k.t));
        keys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        keys.dedup_by(|a, b| (*a - *b).abs() < 1.0 / fps);
        for k in keys {
            let x = geo.x(c.start + k);
            let y = r.bottom() - 5.0;
            let d = vec![Pos2::new(x, y - 4.0), Pos2::new(x + 4.0, y), Pos2::new(x, y + 4.0), Pos2::new(x - 4.0, y)];
            p.add(egui::Shape::convex_polygon(d, theme::KEYFRAME, Stroke::new(1.0, Color32::BLACK)));
        }
    }
    let stroke = if selected { Stroke::new(2.0, theme::SELECT) } else { Stroke::new(1.0, Color32::from_black_alpha(140)) };
    p.rect_stroke(r, CornerRadius::same(4), stroke, StrokeKind::Inside);
    if c.group_id.is_some() {
        p.circle_filled(Pos2::new(r.right() - 6.0, r.top() + 6.0), 2.5, Color32::WHITE);
    }
}

fn clip_color(_sh: &Shared, tr: &Track, c: &Clip) -> Color32 {
    if let Some(l) = c.label_color {
        return theme::c32(l);
    }
    match (tr.kind, c.kind) {
        (TrackKind::Audio, _) => theme::CLIP_AUDIO,
        (_, ClipKind::Text) => theme::CLIP_TEXT,
        (_, ClipKind::Adjustment) => theme::CLIP_ADJUST,
        (_, ClipKind::Solid) => theme::CLIP_SOLID,
        (_, ClipKind::Sequence) => theme::CLIP_NESTED,
        (_, ClipKind::Multicam) => theme::CLIP_NESTED,
        _ => theme::CLIP_VIDEO,
    }
}

// -------------------------------------------------------------------- track headers

fn track_header(ui: &mut egui::Ui, painter: &egui::Painter, sh: &mut Shared, row: &Row, rect: Rect, seq: &Sequence) {
    let tr = &seq.tracks[row.track_index];
    let hr = Rect::from_min_size(Pos2::new(rect.left(), row.y0), Vec2::new(HEADER_W, row.h));
    if hr.bottom() < rect.top() + RULER_H || hr.top() > rect.bottom() {
        return;
    }
    painter.rect_filled(hr.shrink(1.0), CornerRadius::same(3), theme::HEADER);
    let tag = if tr.kind == TrackKind::Video { theme::CLIP_VIDEO } else { theme::CLIP_AUDIO };
    painter.rect_filled(Rect::from_min_size(hr.min + Vec2::new(1.0, 1.0), Vec2::new(4.0, hr.height() - 2.0)), 0.0, tag);
    painter.text(hr.left_top() + Vec2::new(10.0, 4.0), Align2::LEFT_TOP, &tr.name, FontId::proportional(12.0), theme::TEXT);

    // toggle buttons
    let id = tr.id.clone();
    let mut bx = hr.left() + 10.0;
    let by = hr.top() + (row.h - 18.0).min(22.0).max(2.0);
    let mut button = |label: &str, on: bool, tip: &str| -> bool {
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(22.0, 16.0));
        bx += 25.0;
        if !rect.contains(br.center()) {
            return false;
        }
        let r = ui.interact(br, ui.id().with((&id, label)), Sense::click()).on_hover_text(tip);
        let col = if on { theme::ACCENT } else { theme::BUTTON };
        painter.rect_filled(br, CornerRadius::same(3), if r.hovered() { col.gamma_multiply(1.3) } else { col });
        painter.text(br.center(), Align2::CENTER_CENTER, label, FontId::proportional(10.0), theme::TEXT);
        r.clicked()
    };
    let is_video = tr.kind == TrackKind::Video;
    let (muted, solo, locked, hidden) = (tr.muted, tr.solo, tr.locked, tr.hidden);
    let mut change: Option<(&str, fn(&mut Track))> = None;
    if is_video {
        if button("👁", !hidden, "Mostrar/ocultar track") {
            change = Some(("Visibilidade da track", |t| t.hidden = !t.hidden));
        }
    } else {
        if button("M", muted, "Mudo") {
            change = Some(("Mudo", |t| t.muted = !t.muted));
        }
        if button("S", solo, "Solo") {
            change = Some(("Solo", |t| t.solo = !t.solo));
        }
    }
    if button("🔒", locked, "Travar track") {
        change = Some(("Travar track", |t| t.locked = !t.locked));
    }
    if let Some((label, f)) = change {
        sh.doc.edit(label, |p| {
            if let Some(t) = p.seq_mut().track_mut(&id) {
                f(t);
            }
        });
    }
    // header context menu / rename / remove
    let hresp = ui.interact(Rect::from_min_size(hr.min, Vec2::new(HEADER_W, 18.0)), ui.id().with(("hdr", &id)), Sense::click());
    if hresp.clicked() {
        sh.st.selected_track = Some(id.clone());
    }
    hresp.context_menu(|ui| {
        let mut name = tr.name.clone();
        ui.horizontal(|ui| {
            ui.label("Nome");
            if ui.text_edit_singleline(&mut name).lost_focus() && name != tr.name {
                let nid = id.clone();
                sh.doc.edit("Renomear track", |p| {
                    if let Some(t) = p.seq_mut().track_mut(&nid) {
                        t.name = name.clone();
                    }
                });
            }
        });
        ui.horizontal(|ui| {
            ui.label("Altura");
            for (lbl, h) in [("P", 36.0), ("M", 56.0), ("G", 90.0)] {
                if ui.button(lbl).clicked() {
                    let nid = id.clone();
                    sh.doc.edit("Altura da track", |p| {
                        if let Some(t) = p.seq_mut().track_mut(&nid) {
                            t.height = h;
                        }
                    });
                }
            }
        });
        if ui.button("Remover track").clicked() {
            let nid = id.clone();
            sh.doc.edit("Remover track", |p| {
                p.seq_mut().remove_track(&nid);
            });
            ui.close();
        }
    });
}

// -------------------------------------------------------------------- drags

#[allow(clippy::too_many_arguments)]
fn apply_drag(sh: &mut Shared, op: &DragOp, p: Pos2, geo: &Geo, rows: &[Row], snap_tol: f64, no_snap: bool, rect: Rect) {
    let snapping = sh.st.snapping && !no_snap;
    match op {
        DragOp::Scrub => {
            let mut t = geo.t(p.x).max(0.0);
            if snapping {
                let targets = sh.doc.project.seq().snap_targets(&HashSet::new());
                t = snap_time(t, &targets, snap_tol).0;
            }
            sh.seek(t);
        }
        DragOp::Pan { start, scroll_t } => {
            sh.st.scroll_t = (scroll_t - ((p.x - start.x) / geo.pps) as f64).max(0.0);
        }
        DragOp::Marquee { .. } => {}
        DragOp::Move { ids, origin, start, start_row, anchor_t, anchor_end } => {
            let mut dt = ((p.x - start.x) / geo.pps) as f64;
            if snapping {
                let excl: HashSet<String> = ids.iter().cloned().collect();
                let mut targets = origin.seq().snap_targets(&excl);
                targets.push(sh.st.playhead);
                let (s1, h1) = snap_time(anchor_t + dt, &targets, snap_tol);
                let (s2, h2) = snap_time(anchor_end + dt, &targets, snap_tol);
                if h1.is_some() {
                    dt = s1 - anchor_t;
                } else if h2.is_some() {
                    dt = s2 - anchor_end;
                }
            }
            let fps = origin.seq().fps;
            dt = (dt * fps).round() / fps;
            let cur_row = rows.iter().position(|r| p.y >= r.y0 && p.y < r.y0 + r.h).unwrap_or(*start_row);
            // rows run top->bottom; for video "up" = smaller row index
            let start_track = rows[*start_row].track_index;
            let kind = origin.seq().tracks[start_track].kind;
            let dtrack = if cur_row == *start_row || origin.seq().tracks[rows[cur_row].track_index].kind != kind {
                0
            } else {
                let same: Vec<usize> = rows.iter().filter(|r| origin.seq().tracks[r.track_index].kind == kind).map(|r| r.track_index).collect();
                let a = same.iter().position(|&i| i == start_track).unwrap() as i32;
                let b = same.iter().position(|&i| i == rows[cur_row].track_index).unwrap() as i32;
                // video rows are listed top (highest) first: moving up in the UI = higher track
                if kind == TrackKind::Video { a - b } else { a - b }
            };
            let dtrack = if kind == TrackKind::Video { dtrack } else { -dtrack };
            let mut pr = origin.clone();
            pr.seq_mut().move_clips(ids, dt, dtrack);
            sh.doc.project = pr;
            sh.doc.touch();
            let _ = rect;
        }
        DragOp::TrimStart { id, origin, ripple, start_t } => {
            let mut t = geo.t(p.x);
            if snapping {
                let mut targets = origin.seq().snap_targets(&[id.clone()].into_iter().collect());
                targets.push(sh.st.playhead);
                t = snap_time(t, &targets, snap_tol).0;
            }
            let t = origin.seq().snap(t);
            let mut pr = origin.clone();
            let media = pr.media.clone();
            pr.seq_mut().trim_start(id, t, &media, *ripple);
            sh.doc.project = pr;
            sh.doc.touch();
            let _ = start_t;
        }
        DragOp::TrimEnd { id, origin, ripple, start_t } => {
            let mut t = geo.t(p.x);
            if snapping {
                let mut targets = origin.seq().snap_targets(&[id.clone()].into_iter().collect());
                targets.push(sh.st.playhead);
                t = snap_time(t, &targets, snap_tol).0;
            }
            let t = origin.seq().snap(t);
            let mut pr = origin.clone();
            let media = pr.media.clone();
            pr.seq_mut().trim_end(id, t, &media, *ripple);
            sh.doc.project = pr;
            sh.doc.touch();
            let _ = start_t;
        }
        DragOp::Roll { left, right, origin } => {
            let t = origin.seq().snap(geo.t(p.x));
            let mut pr = origin.clone();
            let media = pr.media.clone();
            pr.seq_mut().roll(left, right, t, &media);
            sh.doc.project = pr;
            sh.doc.touch();
        }
        DragOp::Slip { id, origin, start } => {
            let dt = ((p.x - start.x) / geo.pps) as f64;
            let mut pr = origin.clone();
            let media = pr.media.clone();
            pr.seq_mut().slip(id, -dt, &media);
            sh.doc.project = pr;
            sh.doc.touch();
        }
        DragOp::Slide { id, origin, start } => {
            let fps = origin.seq().fps;
            let dt = (((p.x - start.x) / geo.pps) as f64 * fps).round() / fps;
            let mut pr = origin.clone();
            let media = pr.media.clone();
            pr.seq_mut().slide(id, dt, &media);
            sh.doc.project = pr;
            sh.doc.touch();
        }
    }
}

// -------------------------------------------------------------------- context menu

pub fn clip_menu(ui: &mut egui::Ui, sh: &mut Shared) {
    use crate::actions as a;
    if ui.button("Dividir no playhead (S)").clicked() {
        a::split_at_playhead(sh);
        ui.close();
    }
    if ui.button("Excluir (Del)").clicked() {
        a::delete_selection(sh, false);
        ui.close();
    }
    if ui.button("Excluir com ripple (Shift+Del)").clicked() {
        a::delete_selection(sh, true);
        ui.close();
    }
    ui.separator();
    if ui.button("Copiar (Ctrl+C)").clicked() {
        a::copy(sh);
        ui.close();
    }
    if ui.button("Duplicar (Ctrl+D)").clicked() {
        a::duplicate(sh);
        ui.close();
    }
    ui.separator();
    if ui.button("Agrupar (Ctrl+G)").clicked() {
        a::group(sh, true);
        ui.close();
    }
    if ui.button("Desagrupar (Ctrl+Shift+G)").clicked() {
        a::group(sh, false);
        ui.close();
    }
    if ui.button("Vincular áudio/vídeo").clicked() {
        a::link(sh, true);
        ui.close();
    }
    if ui.button("Desvincular áudio/vídeo").clicked() {
        a::link(sh, false);
        ui.close();
    }
    ui.separator();
    ui.menu_button("Velocidade", |ui| {
        for (lbl, s) in [("25%", 0.25), ("50%", 0.5), ("75%", 0.75), ("100%", 1.0), ("150%", 1.5), ("200%", 2.0), ("400%", 4.0)] {
            if ui.button(lbl).clicked() {
                a::set_speed(sh, s);
                ui.close();
            }
        }
        ui.separator();
        if ui.button("Rampa: lento → rápido").clicked() {
            a::speed_ramp(sh, &[(0.0, 0.5), (1.0, 2.5)]);
            ui.close();
        }
        if ui.button("Rampa: rápido → câmera lenta → rápido").clicked() {
            a::speed_ramp(sh, &[(0.0, 2.0), (0.6, 0.3), (1.4, 0.3), (2.0, 2.0)]);
            ui.close();
        }
    });
    if ui.button("Reverter").clicked() {
        a::reverse(sh);
        ui.close();
    }
    if ui.button("Congelar quadro (2 s)").clicked() {
        a::freeze(sh, 2.0);
        ui.close();
    }
    if ui.button("Ativar/desativar").clicked() {
        a::toggle_enabled(sh);
        ui.close();
    }
    if ui.button("Aninhar em sequência").clicked() {
        a::nest(sh);
        ui.close();
    }
    ui.menu_button("Transição de entrada", |ui| {
        for (id, lbl) in [("cross_dissolve", "Dissolver"), ("dip_black", "Fade pelo preto"), ("wipe", "Wipe"), ("slide", "Deslizar"), ("zoom_in", "Zoom"), ("whip_pan", "Whip pan"), ("glitch", "Glitch")] {
            if ui.button(lbl).clicked() {
                a::set_transition(sh, Some(id), 0.5);
                ui.close();
            }
        }
        ui.separator();
        if ui.button("Remover transição").clicked() {
            a::set_transition(sh, None, 0.0);
            ui.close();
        }
    });
    ui.menu_button("Cor do rótulo", |ui| {
        for (lbl, c) in [("Padrão", None), ("Vermelho", Some([0.85, 0.25, 0.25, 1.0])), ("Laranja", Some([0.9, 0.55, 0.15, 1.0])), ("Verde", Some([0.25, 0.7, 0.35, 1.0])), ("Roxo", Some([0.55, 0.35, 0.85, 1.0])), ("Rosa", Some([0.9, 0.4, 0.7, 1.0]))] {
            if ui.button(lbl).clicked() {
                let ids = sh.st.selected_ids();
                sh.doc.edit("Cor do rótulo", |p| {
                    for id in &ids {
                        if let Some(cl) = p.seq_mut().clip_mut(id) {
                            cl.label_color = c;
                        }
                    }
                });
                ui.close();
            }
        }
    });
}
