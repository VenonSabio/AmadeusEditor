//! Templates panel: browse by category with live-rendered previews, fill in
//! the fields, insert at the playhead; save the selection as a template,
//! import/export `.amtpl` files.

use std::collections::HashMap;

use amadeus_core::model::Project;
use egui::RichText;

use crate::app::Shared;
use crate::templates::{self, Template};
use crate::theme;

pub struct TemplatesState {
    lib: Vec<Template>,
    loaded: bool,
    category: String,
    search: String,
    selected: Option<usize>,
    values: Vec<(String, String)>,
    thumbs: HashMap<String, egui::TextureHandle>,
    comp: amadeus_render::Compositor,
    new_name: String,
}

impl Default for TemplatesState {
    fn default() -> Self {
        TemplatesState {
            lib: vec![],
            loaded: false,
            category: "Todos".into(),
            search: String::new(),
            selected: None,
            values: vec![],
            thumbs: HashMap::new(),
            comp: amadeus_render::Compositor::new(),
            new_name: String::new(),
        }
    }
}

impl TemplatesState {
    fn reload(&mut self) {
        self.lib = templates::library();
        self.loaded = true;
        self.thumbs.clear();
        self.selected = None;
    }
}

const TW: u32 = 192;

/// Render a template on its own (black background) at the middle of its duration.
fn preview_rgba(comp: &amadeus_render::Compositor, pool: &amadeus_media::MediaPool, t: &Template) -> (u32, u32, Vec<u8>) {
    let th = ((TW as f64) * t.height as f64 / t.width.max(1) as f64).round().max(8.0) as u32;
    let mut p = Project::new("tpl", t.width, t.height, 30.0);
    p.seq_mut().background = [0.09, 0.09, 0.11, 1.0];
    t.insert(&mut p, &t.defaults(), 0.0);
    let id = p.active_sequence.clone();
    let img = comp.render(&p, &id, (t.duration * 0.55).min(t.duration - 0.05).max(0.0), TW, th, pool);
    (TW, th, img.to_rgba8())
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    if !sh.templates.loaded {
        sh.templates.reload();
    }
    let ts = &mut sh.templates;
    let mut cats: Vec<String> = vec!["Todos".into()];
    for t in &ts.lib {
        if !cats.contains(&t.category) {
            cats.push(t.category.clone());
        }
    }
    ui.horizontal_wrapped(|ui| {
        for c in &cats {
            if ui.selectable_label(ts.category == *c, c).clicked() {
                ts.category = c.clone();
            }
        }
    });
    ui.add(egui::TextEdit::singleline(&mut ts.search).hint_text("🔍 Buscar templates").desired_width(f32::INFINITY));
    let q = ts.search.to_lowercase();
    let visible: Vec<usize> = ts
        .lib
        .iter()
        .enumerate()
        .filter(|(_, t)| (ts.category == "Todos" || t.category == ts.category) && (q.is_empty() || t.name.to_lowercase().contains(&q) || t.description.to_lowercase().contains(&q)))
        .map(|(i, _)| i)
        .collect();

    // at most one new preview per frame keeps the UI responsive
    let mut rendered_one = false;
    let avail = ui.available_height();
    let detail_h = if ts.selected.is_some() { 230.0 } else { 70.0 };
    egui::ScrollArea::vertical().max_height((avail - detail_h).max(120.0)).auto_shrink([false, false]).show(ui, |ui| {
        let aw = ui.available_width() - 4.0;
        let cols = ((aw / 130.0).floor() as usize).clamp(2, 8);
        let cw = (aw - 8.0 * (cols as f32 - 1.0)) / cols as f32;
        #[allow(non_snake_case)]
        let CW = cw.max(60.0);
        let ch = CW * 9.0 / 16.0;
        for row in visible.chunks(cols) {
            ui.horizontal(|ui| {
                for &i in row {
                    let t = &ts.lib[i];
                    let key = format!("{}|{}", t.category, t.name);
                    if !ts.thumbs.contains_key(&key) && !rendered_one {
                        rendered_one = true;
                        let (w, h, px) = preview_rgba(&ts.comp, &sh.pool, t);
                        let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
                        ts.thumbs.insert(key.clone(), ui.ctx().load_texture(format!("tpl:{key}"), img, egui::TextureOptions::LINEAR));
                    }
                    let selected = ts.selected == Some(i);
                    let (rect, resp) = ui.allocate_exact_size(egui::vec2(CW, ch + 18.0), egui::Sense::click());
                    let box_r = egui::Rect::from_min_size(rect.min, egui::vec2(CW, ch));
                    let p = ui.painter_at(rect);
                    p.rect_filled(box_r, 3.0, theme::BG_DARK);
                    if let Some(tex) = ts.thumbs.get(&key) {
                        let [tw, th] = [tex.size()[0] as f32, tex.size()[1] as f32];
                        let k = (CW / tw).min(ch / th);
                        let img_r = egui::Rect::from_center_size(box_r.center(), egui::vec2(tw * k, th * k));
                        p.image(tex.id(), img_r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                    } else {
                        p.text(box_r.center(), egui::Align2::CENTER_CENTER, "…", egui::FontId::proportional(14.0), theme::TEXT_DIM);
                    }
                    if selected || resp.hovered() {
                        p.rect_stroke(box_r, 3.0, egui::Stroke::new(if selected { 2.0 } else { 1.0 }, if selected { theme::ACCENT } else { theme::TEXT_DIM }), egui::StrokeKind::Inside);
                    }
                    let name: String = if t.name.chars().count() > 24 { t.name.chars().take(23).collect::<String>() + "…" } else { t.name.clone() };
                    p.text(egui::pos2(rect.left() + 2.0, box_r.bottom() + 3.0), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(11.5), theme::TEXT);
                    let resp = resp.on_hover_text(&t.description);
                    if resp.clicked() {
                        ts.selected = Some(i);
                        ts.values = t.defaults();
                    }
                }
            });
            ui.add_space(4.0);
        }
    });
    if rendered_one {
        ui.ctx().request_repaint();
    }

    ui.separator();
    let mut insert = false;
    let mut export = false;
    let mut delete = false;
    if let Some(i) = ts.selected.filter(|&i| i < ts.lib.len()) {
        let t = &ts.lib[i];
        ui.label(RichText::new(&t.name).strong());
        ui.label(RichText::new(format!("{} · {:.1} s · {}×{}", t.category, t.duration, t.width, t.height)).small().color(theme::TEXT_DIM));
        egui::Grid::new("tpl_fields").num_columns(2).show(ui, |ui| {
            for (k, v) in ts.values.iter_mut() {
                let label = t.fields.iter().find(|f| f.key == *k).map(|f| f.label.clone()).unwrap_or_else(|| k.clone());
                ui.label(label);
                ui.add(egui::TextEdit::singleline(v).desired_width(220.0));
                ui.end_row();
            }
        });
        ui.horizontal(|ui| {
            insert = ui.button(RichText::new("➕ Inserir no playhead").strong()).clicked();
            export = ui.button("Exportar .amtpl").clicked();
            if !t.builtin && t.file.is_some() {
                delete = ui.button("🗑").on_hover_text("Apagar este template").clicked();
            }
        });
    }
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(&mut ts.new_name).hint_text("Nome do novo template").desired_width(150.0));
        let can = !sh.st.selection.is_empty();
        if ui.add_enabled(can, egui::Button::new("Salvar seleção como template")).on_disabled_hover_text("Selecione clipes de vídeo/texto na timeline").clicked() {
            let ids = sh.st.selected_ids();
            let name = if ts.new_name.trim().is_empty() { "Meu template".to_string() } else { ts.new_name.trim().to_string() };
            match Template::from_selection(&sh.doc.project, &ids, &name) {
                Some(t) if t.uses_media() => sh.st.status = "Templates guardam textos, formas e camadas de ajuste — clipes de mídia não são incluídos".into(),
                Some(t) => {
                    let file = templates::user_dir().join(format!("{}.{}", sanitize(&name), templates::EXT));
                    match t.save(&file) {
                        Ok(_) => {
                            sh.st.status = format!("Template salvo em {}", file.display());
                            ts.new_name.clear();
                            ts.reload();
                        }
                        Err(e) => sh.st.status = format!("Erro ao salvar template: {e}"),
                    }
                }
                None => sh.st.status = "A seleção não tem clipes de vídeo".into(),
            }
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Importar .amtpl").clicked() {
            if let Some(files) = rfd::FileDialog::new().add_filter("Template Amadeus", &[templates::EXT]).pick_files() {
                let mut n = 0;
                for f in files {
                    if Template::load(&f).is_ok() {
                        if let Some(name) = f.file_name() {
                            if std::fs::copy(&f, templates::user_dir().join(name)).is_ok() {
                                n += 1;
                            }
                        }
                    }
                }
                sh.st.status = format!("{n} template(s) importado(s)");
                ts.reload();
            }
        }
        if ui.button("Abrir pasta").clicked() {
            let _ = std::process::Command::new("explorer").arg(templates::user_dir()).spawn();
        }
        if ui.button("↻").on_hover_text("Recarregar").clicked() {
            ts.reload();
        }
    });

    if let Some(i) = ts.selected.filter(|&i| i < ts.lib.len()) {
        if insert {
            let t = ts.lib[i].clone();
            let values = ts.values.clone();
            let at = sh.st.playhead;
            let mut ids = vec![];
            sh.doc.edit(&format!("Template: {}", t.name), |p| ids = t.insert(p, &values, at));
            sh.st.selection = ids.into_iter().collect();
            sh.st.status = format!("Template \"{}\" inserido — tudo é editável", t.name);
        }
        if export {
            let t = &ts.lib[i];
            if let Some(f) = rfd::FileDialog::new().set_file_name(format!("{}.{}", sanitize(&t.name), templates::EXT)).add_filter("Template Amadeus", &[templates::EXT]).save_file() {
                sh.st.status = match t.save(&f) {
                    Ok(_) => format!("Exportado: {}", f.display()),
                    Err(e) => format!("Erro: {e}"),
                };
            }
        }
        if delete {
            if let Some(f) = &ts.lib[i].file {
                let _ = std::fs::remove_file(f);
            }
            ts.reload();
        }
    }
}

fn sanitize(name: &str) -> String {
    name.chars().map(|c| if "\\/:*?\"<>|".contains(c) { '_' } else { c }).collect()
}
