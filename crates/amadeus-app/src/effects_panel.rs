//! Effects & transitions library: browse by category, search, drag onto the
//! inspector or apply to the selection, save/apply effect presets.

use amadeus_core::model::{TrackKind, Transition};
use egui::RichText;

use crate::app::Shared;
use crate::theme;

/// Drag payload: effect id.
#[derive(Clone, Debug)]
pub struct EffectDrag(pub String);

pub fn show(ui: &mut egui::Ui, sh: &mut Shared, search: &mut String) {
    ui.add(egui::TextEdit::singleline(search).hint_text("🔍 Buscar efeitos").desired_width(f32::INFINITY));
    let q = search.to_lowercase();
    let sel = sh.st.selected_ids();
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        // ---------------- video + audio effects grouped by category
        let mut cats: std::collections::BTreeMap<String, Vec<(String, String)>> = Default::default();
        for (id, s) in sh.all_effect_schemas() {
            if !q.is_empty() && !s.label.to_lowercase().contains(&q) && !id.contains(&q) && !s.category.to_lowercase().contains(&q) {
                continue;
            }
            cats.entry(s.category.clone()).or_default().push((id, s.label.clone()));
        }
        for (cat, list) in cats {
            egui::CollapsingHeader::new(RichText::new(format!("{cat} ({})", list.len())).strong()).default_open(!q.is_empty()).show(ui, |ui| {
                for (id, label) in list {
                    let r = ui.add(egui::Button::new(&label).sense(egui::Sense::click_and_drag()).min_size(egui::vec2(ui.available_width(), 0.0)));
                    if r.drag_started() {
                        egui::DragAndDrop::set_payload(ui.ctx(), EffectDrag(id.clone()));
                    }
                    if r.clicked() || r.double_clicked() {
                        apply_effect(sh, &id, &sel);
                    }
                    r.on_hover_text("Clique para aplicar aos clipes selecionados, ou arraste para o Inspector");
                }
            });
        }

        // ---------------- transitions
        let trans = sh.transition_list();
        let tl: Vec<_> = trans.into_iter().filter(|(id, l, _)| q.is_empty() || l.to_lowercase().contains(&q) || id.contains(&q)).collect();
        if !tl.is_empty() {
            egui::CollapsingHeader::new(RichText::new(format!("Transições ({})", tl.len())).strong()).default_open(!q.is_empty()).show(ui, |ui| {
                ui.label(RichText::new("Aplicada no início do clipe selecionado (com o clipe anterior da track)").color(theme::TEXT_DIM).small());
                for (id, label, cat) in tl {
                    if ui.add(egui::Button::new(format!("{label}  ·  {cat}")).min_size(egui::vec2(ui.available_width(), 0.0))).clicked() {
                        let ids = sel.clone();
                        sh.doc.edit("Transição", |p| {
                            for cid in &ids {
                                if let Some(c) = p.seq_mut().clip_mut(cid) {
                                    c.transition_in = Some(Transition { kind: id.clone(), duration: 0.6f64.min(c.duration), params: Default::default() });
                                }
                            }
                        });
                    }
                }
            });
        }

        // ---------------- presets
        egui::CollapsingHeader::new(RichText::new("Presets de efeitos").strong()).default_open(false).show(ui, |ui| {
            let builtin = sh.builtin_presets();
            for (name, fx) in builtin.into_iter().chain(sh.doc.project.effect_presets.clone()) {
                if ui.button(&name).clicked() {
                    let ids = sel.clone();
                    sh.doc.edit("Aplicar preset", |p| {
                        let seq = p.seq_mut();
                        for cid in &ids {
                            let is_audio = seq.locate(cid).map(|(t, _)| seq.tracks[t].kind == TrackKind::Audio).unwrap_or(false);
                            if let Some(c) = seq.clip_mut(cid) {
                                for e in &fx {
                                    let mut e = e.clone();
                                    e.id = amadeus_core::model::new_id("fx");
                                    if e.kind.starts_with("audio.") == is_audio {
                                        if is_audio { c.audio_effects.push(e) } else { c.effects.push(e) }
                                    }
                                }
                            }
                        }
                    });
                }
            }
            ui.separator();
            if ui.button("Salvar efeitos do clipe como preset").clicked() {
                if let Some(c) = sel.first().and_then(|id| sh.doc.project.seq().clip(id)).cloned() {
                    let mut fx = c.effects.clone();
                    fx.extend(c.audio_effects.clone());
                    if !fx.is_empty() {
                        let name = format!("Meu preset {}", sh.doc.project.effect_presets.len() + 1);
                        sh.doc.edit("Salvar preset", |p| {
                            p.effect_presets.insert(name.clone(), fx.clone());
                        });
                        sh.status(format!("Preset \"{name}\" salvo"));
                    }
                }
            }
        });
    });
}

pub fn apply_effect(sh: &mut Shared, id: &str, sel: &[String]) {
    if sel.is_empty() {
        sh.status("Selecione um clipe para aplicar o efeito".into());
        return;
    }
    let is_audio_fx = id.starts_with("audio.");
    let mut applied = 0;
    let mut fx_list = vec![];
    for _ in sel {
        if let Some(e) = sh.new_effect(id) {
            fx_list.push(e);
        }
    }
    sh.doc.edit("Aplicar efeito", |p| {
        let seq = p.seq_mut();
        for (cid, e) in sel.iter().zip(fx_list) {
            let is_audio = seq.locate(cid).map(|(t, _)| seq.tracks[t].kind == TrackKind::Audio).unwrap_or(false);
            if is_audio != is_audio_fx {
                continue;
            }
            if let Some(c) = seq.clip_mut(cid) {
                if is_audio { c.audio_effects.push(e) } else { c.effects.push(e) }
                applied += 1;
            }
        }
    });
    if applied == 0 {
        sh.status(if is_audio_fx { "Efeito de áudio: selecione um clipe de áudio".into() } else { "Efeito de vídeo: selecione um clipe de vídeo".into() });
    }
}
