//! Media browser: import (files, folders, OS drag & drop), bins, search,
//! filters, tags, metadata, thumbnails, drag to timeline.

use std::path::PathBuf;

use amadeus_core::model::{MediaItem, MediaKind};
use amadeus_core::PlaceMode;
use amadeus_media::{classify_path, FileClass};
use crossbeam_channel::{unbounded, Receiver};
use egui::{Color32, RichText, Sense, Vec2};

use crate::app::Shared;
use crate::theme;
use crate::timeline::MediaDrag;

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub enum KindFilter {
    #[default]
    All,
    Video,
    Audio,
    Image,
}

pub struct ImportBatch {
    pub rx: Receiver<ImportMsg>,
    pub total: usize,
    pub done: usize,
    pub folder: String,
    pub items: Vec<MediaItem>,
    pub errors: Vec<String>,
}

pub enum ImportMsg {
    Item(MediaItem),
    Error(String),
}

/// Start importing paths (directories are scanned recursively) in the background.
pub fn start_import(paths: Vec<PathBuf>, folder: String) -> (ImportBatch, Vec<PathBuf>) {
    let mut files = vec![];
    let mut extras = vec![]; // fonts, luts, subtitles, projects: handled by the app
    fn walk(p: &PathBuf, files: &mut Vec<PathBuf>, extras: &mut Vec<PathBuf>) {
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(p) {
                let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                v.sort();
                for e in v {
                    walk(&e, files, extras);
                }
            }
        } else {
            match classify_path(&p.to_string_lossy()) {
                FileClass::Video | FileClass::Audio | FileClass::Image => files.push(p.clone()),
                FileClass::Font | FileClass::Lut | FileClass::Subtitle | FileClass::Project => extras.push(p.clone()),
                FileClass::Unknown => {}
            }
        }
    }
    for p in &paths {
        walk(p, &mut files, &mut extras);
    }
    let (tx, rx) = unbounded();
    let total = files.len();
    std::thread::Builder::new()
        .name("import".into())
        .spawn(move || {
            use rayon::prelude::*;
            files.par_iter().for_each(|f| {
                let msg = match amadeus_media::probe(&f.to_string_lossy()) {
                    Ok(m) => ImportMsg::Item(m),
                    Err(e) => ImportMsg::Error(format!("{}: {e}", f.display())),
                };
                let _ = tx.send(msg);
            });
        })
        .ok();
    (ImportBatch { rx, total, done: 0, folder, items: vec![], errors: vec![] }, extras)
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    ui.horizontal(|ui| {
        if ui.button("📥 Importar").on_hover_text("Importar arquivos (Ctrl+I)").clicked() {
            sh.import_dialog(false);
        }
        if ui.button("📁 Pasta").on_hover_text("Importar uma pasta inteira").clicked() {
            sh.import_dialog(true);
        }
        if ui.button("➕ Bin").on_hover_text("Nova pasta no projeto").clicked() {
            let n = sh.doc.project.folders.len() + 1;
            let name = format!("Pasta {n}");
            sh.doc.edit("Nova pasta", |p| p.folders.push(name.clone()));
            sh.st.media_folder = name;
        }
    });
    if let Some(b) = &sh.import {
        ui.add(egui::ProgressBar::new(b.done as f32 / b.total.max(1) as f32).text(format!("Importando {}/{}", b.done, b.total)));
    }
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(&mut sh.st.media_search).hint_text("🔍 Buscar nome ou tag").desired_width(ui.available_width() - 4.0));
    });
    ui.horizontal(|ui| {
        for (f, l) in [(KindFilter::All, "Tudo"), (KindFilter::Video, "Vídeo"), (KindFilter::Audio, "Áudio"), (KindFilter::Image, "Imagem")] {
            if ui.selectable_label(sh.media_filter == f, l).clicked() {
                sh.media_filter = f;
            }
        }
        ui.separator();
        ui.toggle_value(&mut sh.media_grid, "▦").on_hover_text("Grade / lista");
    });
    // bins
    ui.horizontal_wrapped(|ui| {
        if ui.selectable_label(sh.st.media_folder.is_empty(), "Todas").clicked() {
            sh.st.media_folder.clear();
        }
        let folders = sh.doc.project.folders.clone();
        for f in folders {
            let r = ui.selectable_label(sh.st.media_folder == f, format!("📁 {f}"));
            if r.clicked() {
                sh.st.media_folder = f.clone();
            }
            // drop media on a bin to move it
            if r.hovered() && ui.input(|i| i.pointer.any_released()) {
                if let Some(p) = egui::DragAndDrop::take_payload::<MediaDrag>(ui.ctx()) {
                    let ids = p.0.clone();
                    let ff = f.clone();
                    sh.doc.edit("Mover para pasta", |pr| {
                        for id in &ids {
                            if let Some(m) = pr.media.get_mut(id) {
                                m.folder = ff.clone();
                            }
                        }
                    });
                }
            }
            r.context_menu(|ui| {
                if ui.button("Excluir pasta (mantém a mídia)").clicked() {
                    let ff = f.clone();
                    sh.doc.edit("Excluir pasta", |pr| {
                        pr.folders.retain(|x| *x != ff);
                        for m in pr.media.values_mut() {
                            if m.folder == ff {
                                m.folder.clear();
                            }
                        }
                    });
                    ui.close();
                }
            });
        }
    });
    ui.separator();

    let q = sh.st.media_search.to_lowercase();
    let mut items: Vec<MediaItem> = sh
        .doc
        .project
        .media
        .values()
        .filter(|m| sh.st.media_folder.is_empty() || m.folder == sh.st.media_folder)
        .filter(|m| match sh.media_filter {
            KindFilter::All => true,
            KindFilter::Video => m.kind == MediaKind::Video,
            KindFilter::Audio => m.kind == MediaKind::Audio,
            KindFilter::Image => m.kind == MediaKind::Image,
        })
        .filter(|m| q.is_empty() || m.name.to_lowercase().contains(&q) || m.tags.iter().any(|t| t.to_lowercase().contains(&q)))
        .cloned()
        .collect();
    items.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));

    if items.is_empty() {
        ui.add_space(20.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new("Arraste arquivos para cá\nou clique em Importar").color(theme::TEXT_DIM));
        });
        return;
    }

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if sh.media_grid {
            let cell = Vec2::new(132.0, 104.0);
            let cols = ((ui.available_width() / (cell.x + 6.0)).floor() as usize).max(1);
            egui::Grid::new("media_grid").spacing(Vec2::splat(6.0)).show(ui, |ui| {
                for (i, m) in items.iter().enumerate() {
                    media_cell(ui, sh, m, cell);
                    if (i + 1) % cols == 0 {
                        ui.end_row();
                    }
                }
            });
        } else {
            for m in &items {
                media_cell(ui, sh, m, Vec2::new(ui.available_width(), 40.0));
            }
        }
    });
}

fn media_cell(ui: &mut egui::Ui, sh: &mut Shared, m: &MediaItem, size: Vec2) {
    let selected = sh.st.media_selection.contains(&m.id);
    let id = ui.id().with(("media", &m.id));
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, if selected { theme::ACCENT.gamma_multiply(0.35) } else { theme::HEADER });
    let grid = size.y > 60.0;
    let thumb_rect = if grid {
        egui::Rect::from_min_size(rect.min + Vec2::new(4.0, 4.0), Vec2::new(size.x - 8.0, size.y - 26.0))
    } else {
        egui::Rect::from_min_size(rect.min + Vec2::new(3.0, 3.0), Vec2::new(60.0, size.y - 6.0))
    };
    painter.rect_filled(thumb_rect, 3.0, theme::BG_DARK);
    if m.kind != MediaKind::Audio {
        let t = (m.duration * 0.1).min(5.0);
        if let Some(tex) = sh.thumbs.get(ui.ctx(), &sh.pool, m, t, thumb_rect.height() as u32) {
            let s = tex.size_vec2();
            let k = (thumb_rect.width() / s.x).min(thumb_rect.height() / s.y);
            let r = egui::Rect::from_center_size(thumb_rect.center(), s * k);
            painter.image(tex.id(), r, egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0)), Color32::WHITE);
        } else if m.kind == MediaKind::Video && !amadeus_media::HAS_FFMPEG {
            painter.text(thumb_rect.center(), egui::Align2::CENTER_CENTER, "🎞", egui::FontId::proportional(22.0), theme::TEXT_DIM);
        }
    } else if let Some(pk) = sh.pool.peaks(m) {
        let n = thumb_rect.width() as usize;
        for i in 0..n {
            let a = m.duration * i as f64 / n as f64;
            let b = m.duration * (i + 1) as f64 / n as f64;
            let (lo, hi) = pk.range(a, b);
            let x = thumb_rect.left() + i as f32;
            let c = thumb_rect.center().y;
            let h = thumb_rect.height() * 0.45;
            painter.line_segment([egui::pos2(x, c - hi * h), egui::pos2(x, c - lo * h)], egui::Stroke::new(1.0, theme::CLIP_AUDIO));
        }
    } else {
        painter.text(thumb_rect.center(), egui::Align2::CENTER_CENTER, "♪", egui::FontId::proportional(22.0), theme::TEXT_DIM);
    }
    let icon = match m.kind {
        MediaKind::Video => "🎞",
        MediaKind::Audio => "♪",
        MediaKind::Image => "🖼",
    };
    let name = if m.offline { format!("⚠ {}", m.name) } else { m.name.clone() };
    let text_pos = if grid { egui::pos2(rect.left() + 5.0, rect.bottom() - 20.0) } else { egui::pos2(thumb_rect.right() + 8.0, rect.top() + 4.0) };
    let tp = ui.painter_at(rect);
    tp.text(text_pos, egui::Align2::LEFT_TOP, format!("{icon} {name}"), egui::FontId::proportional(11.0), if m.offline { theme::SELECT } else { theme::TEXT });
    if m.duration > 0.0 {
        let dur = amadeus_core::model::timecode(m.duration, if m.fps > 0.0 { m.fps } else { 30.0 });
        let pos = if grid { thumb_rect.right_bottom() - Vec2::new(3.0, 3.0) } else { egui::pos2(thumb_rect.right() + 8.0, rect.bottom() - 4.0) };
        let al = if grid { egui::Align2::RIGHT_BOTTOM } else { egui::Align2::LEFT_BOTTOM };
        tp.text(pos, al, dur, egui::FontId::monospace(9.0), theme::TEXT_DIM);
    }

    let resp = resp.on_hover_ui(|ui| {
        ui.label(RichText::new(&m.name).strong());
        ui.label(&m.path);
        if m.width > 0 {
            ui.label(format!("{}×{}  {:.3} fps", m.width, m.height, m.fps));
        }
        if m.has_audio {
            ui.label(format!("Áudio: {} canais, {} Hz", m.audio_channels, m.sample_rate));
        }
        ui.label(format!("Codec: {}   Tamanho: {:.1} MB", m.codec, m.size_bytes as f64 / 1e6));
        if !m.tags.is_empty() {
            ui.label(format!("Tags: {}", m.tags.join(", ")));
        }
    });
    if resp.clicked() {
        let mods = ui.input(|i| i.modifiers);
        if !(mods.ctrl || mods.shift) {
            sh.st.media_selection.clear();
        }
        if !sh.st.media_selection.remove(&m.id) {
            sh.st.media_selection.insert(m.id.clone());
        }
    }
    if resp.double_clicked() {
        let t = sh.st.playhead;
        let mid = m.id.clone();
        sh.doc.edit("Inserir mídia", |p| {
            p.insert_media(&mid, t, None, PlaceMode::Overwrite);
        });
    }
    if resp.drag_started() {
        let ids: Vec<String> = if selected { sh.st.media_selection.iter().cloned().collect() } else { vec![m.id.clone()] };
        egui::DragAndDrop::set_payload(ui.ctx(), MediaDrag(ids));
    }
    if resp.dragged() {
        if let Some(p) = ui.ctx().pointer_hover_pos() {
            egui::Area::new(id.with("drag")).fixed_pos(p + Vec2::new(10.0, 10.0)).order(egui::Order::Tooltip).show(ui.ctx(), |ui| {
                ui.label(RichText::new(format!("{icon} {}", m.name)).background_color(theme::HEADER));
            });
        }
    }
    resp.context_menu(|ui| {
        if ui.button("Inserir no playhead").clicked() {
            let t = sh.st.playhead;
            let mid = m.id.clone();
            sh.doc.edit("Inserir mídia", |p| {
                p.insert_media(&mid, t, None, PlaceMode::Overwrite);
            });
            ui.close();
        }
        if ui.button("Inserir com ripple no playhead").clicked() {
            let t = sh.st.playhead;
            let mid = m.id.clone();
            sh.doc.edit("Inserir mídia", |p| {
                p.insert_media(&mid, t, None, PlaceMode::Insert);
            });
            ui.close();
        }
        ui.menu_button("Mover para pasta", |ui| {
            let mut folders = vec![String::new()];
            folders.extend(sh.doc.project.folders.clone());
            for f in folders {
                if ui.button(if f.is_empty() { "(raiz)".to_string() } else { f.clone() }).clicked() {
                    let mid = m.id.clone();
                    sh.doc.edit("Mover para pasta", |p| {
                        if let Some(x) = p.media.get_mut(&mid) {
                            x.folder = f.clone();
                        }
                    });
                    ui.close();
                }
            }
        });
        let mut tags = m.tags.join(", ");
        ui.horizontal(|ui| {
            ui.label("Tags");
            if ui.text_edit_singleline(&mut tags).lost_focus() {
                let mid = m.id.clone();
                let list: Vec<String> = tags.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                sh.doc.edit("Tags", |p| {
                    if let Some(x) = p.media.get_mut(&mid) {
                        x.tags = list.clone();
                    }
                });
            }
        });
        if m.offline && ui.button("Reconectar…").clicked() {
            if let Some(f) = rfd::FileDialog::new().set_title("Localizar arquivo").pick_file() {
                let mid = m.id.clone();
                if sh.doc.relink_one(&mid, &f) {
                    sh.pool.invalidate(&f.to_string_lossy());
                }
            }
            ui.close();
        }
        if ui.button("Mostrar no Explorer").clicked() {
            let _ = std::process::Command::new("explorer").arg(format!("/select,{}", m.path)).spawn();
            ui.close();
        }
        ui.separator();
        let used = sh.doc.project.sequences.iter().any(|s| s.all_clips().any(|(_, c)| c.media_id.as_deref() == Some(m.id.as_str())));
        if ui.add_enabled(!used, egui::Button::new("Remover do projeto")).on_disabled_hover_text("Em uso na timeline").clicked() {
            let mid = m.id.clone();
            sh.doc.edit("Remover mídia", |p| {
                p.media.remove(&mid);
            });
            ui.close();
        }
    });
}
