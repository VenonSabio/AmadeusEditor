//! Inspector: properties of the selected clip with keyframe controls.
//!
//! Widgets edit a copy of the clip; changes are written back through
//! `Shared::live_edit`, which groups a whole drag (or typing burst) into one
//! undo step.

use amadeus_core::model::*;
use amadeus_core::{Anim, Interp};
use egui::{Color32, RichText};

use crate::app::Shared;
use crate::theme;

/// Keyframable number row. Returns true when changed.
pub fn anim_f64(ui: &mut egui::Ui, label: &str, a: &mut Anim<f64>, local: f64, range: std::ops::RangeInclusive<f64>, speed: f64, suffix: &str) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        // keyframe toggle
        let has_key = a.has_key_at(local, 1e-3);
        let animated = a.is_animated();
        let diamond = if has_key { "◆" } else { "◇" };
        let col = if animated { theme::KEYFRAME } else { theme::TEXT_DIM };
        if ui.add(egui::Button::new(RichText::new(diamond).color(col)).frame(false)).on_hover_text("Adicionar/remover keyframe no playhead").clicked() {
            if has_key {
                a.remove_key(local);
            } else {
                let v = a.at(local);
                a.set_key(local, v, Interp::Linear);
            }
            changed = true;
        }
        if animated {
            let keys: Vec<f64> = a.keys().iter().map(|k| k.t).collect();
            if ui.small_button("◀").on_hover_text("Keyframe anterior").clicked() {
                if let Some(k) = keys.iter().rev().find(|&&k| k < local - 1e-4) {
                    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new("seek_local"), *k));
                }
            }
            if ui.small_button("▶").on_hover_text("Próximo keyframe").clicked() {
                if let Some(k) = keys.iter().find(|&&k| k > local + 1e-4) {
                    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new("seek_local"), *k));
                }
            }
        }
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("↺").on_hover_text("Redefinir").clicked() {
                let d = if label.contains("Escala") || label.contains("Opacidade") { 1.0 } else { 0.0 };
                *a = Anim::Const(d);
                changed = true;
            }
            let mut v = a.at(local);
            let r = ui.add(egui::DragValue::new(&mut v).range(range).speed(speed).suffix(suffix).max_decimals(3));
            if r.changed() {
                a.set(local, v);
                changed = true;
            }
            if animated {
                // interpolation of the key at/just before the playhead
                if let Anim::Keys { kf } = a {
                    if let Some(k) = kf.iter_mut().rev().find(|k| k.t <= local + 1e-4) {
                        let mut i = k.i;
                        egui::ComboBox::from_id_salt(("interp", label)).selected_text(i.label()).width(70.0).show_ui(ui, |ui| {
                            for opt in Interp::ALL {
                                ui.selectable_value(&mut i, opt, opt.label());
                            }
                        });
                        if i != k.i {
                            k.i = i;
                            changed = true;
                        }
                    }
                }
            }
        });
    });
    changed
}

pub fn color_edit(ui: &mut egui::Ui, label: &str, c: &mut Color) -> bool {
    let mut col = theme::c32(*c);
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        if ui.color_edit_button_srgba(&mut col).changed() {
            *c = theme::from_c32(col);
            changed = true;
        }
    });
    changed
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    let sel = sh.st.selected_ids();
    if sel.is_empty() {
        sequence_settings(ui, sh);
        return;
    }
    // first selected clip
    let seq = sh.doc.project.seq();
    let Some((ti, ci)) = sel.iter().find_map(|id| seq.locate(id)) else {
        sequence_settings(ui, sh);
        return;
    };
    let track_kind = seq.tracks[ti].kind;
    let orig = seq.tracks[ti].clips[ci].clone();
    let fps = seq.fps;
    let mut c = orig.clone();
    let local = (sh.st.playhead - c.start).clamp(0.0, c.duration);

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(match c.kind {
                ClipKind::Text => "T",
                ClipKind::Solid => "■",
                ClipKind::Adjustment => "◐",
                ClipKind::Sequence => "⧉",
                ClipKind::Multicam => "🎥",
                ClipKind::Media => if track_kind == TrackKind::Audio { "♪" } else { "🎞" },
            }).size(16.0));
            let hint = c.display_name();
            ui.add(egui::TextEdit::singleline(&mut c.name).hint_text(hint));
        });
        if sel.len() > 1 {
            ui.label(RichText::new(format!("{} clipes selecionados (editando o primeiro)", sel.len())).color(theme::TEXT_DIM));
        }
        ui.checkbox(&mut c.enabled, "Ativado");

        egui::CollapsingHeader::new("Tempo").default_open(false).show(ui, |ui| {
            ui.label(format!("Início: {}   Duração: {}", timecode(c.start, fps), timecode(c.duration, fps)));
            if c.kind == ClipKind::Media {
                ui.label(format!("Entrada na fonte: {}", timecode(c.source_in, fps)));
            }
            let mut sp = c.speed.at(local) * 100.0;
            ui.horizontal(|ui| {
                ui.label("Velocidade");
                if ui.add(egui::DragValue::new(&mut sp).range(1.0..=10000.0).suffix(" %").speed(1.0)).changed() && !c.speed.is_animated() {
                    let ids = vec![c.id.clone()];
                    let s = sp / 100.0;
                    sh.doc.edit("Velocidade", |p| {
                        for id in &ids {
                            p.seq_mut().set_speed(id, s, true);
                        }
                    });
                }
                if c.speed.is_animated() {
                    ui.label(RichText::new("(rampa)").color(theme::KEYFRAME));
                }
            });
            ui.checkbox(&mut c.reverse, "Reverter");
        });

        if track_kind == TrackKind::Video {
            egui::CollapsingHeader::new("Transformação").default_open(true).show(ui, |ui| {
                let tf = &mut c.transform;
                let mut ch = false;
                ch |= anim_f64(ui, "Posição X", &mut tf.x, local, -20000.0..=20000.0, 1.0, " px");
                ch |= anim_f64(ui, "Posição Y", &mut tf.y, local, -20000.0..=20000.0, 1.0, " px");
                ch |= anim_f64(ui, "Escala", &mut tf.scale, local, 0.0..=50.0, 0.005, "");
                ch |= anim_f64(ui, "Escala X", &mut tf.scale_x, local, -50.0..=50.0, 0.005, "");
                ch |= anim_f64(ui, "Escala Y", &mut tf.scale_y, local, -50.0..=50.0, 0.005, "");
                ch |= anim_f64(ui, "Rotação", &mut tf.rotation, local, -36000.0..=36000.0, 0.5, "°");
                ch |= anim_f64(ui, "Âncora X", &mut tf.anchor_x, local, -20000.0..=20000.0, 1.0, " px");
                ch |= anim_f64(ui, "Âncora Y", &mut tf.anchor_y, local, -20000.0..=20000.0, 1.0, " px");
                ch |= anim_f64(ui, "Opacidade", &mut tf.opacity, local, 0.0..=1.0, 0.005, "");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut tf.flip_h, "Espelhar H");
                    ui.checkbox(&mut tf.flip_v, "Espelhar V");
                });
                let _ = ch;
            });
            egui::CollapsingHeader::new("Recorte").default_open(false).show(ui, |ui| {
                let tf = &mut c.transform;
                anim_f64(ui, "Esquerda", &mut tf.crop_l, local, 0.0..=1.0, 0.002, "");
                anim_f64(ui, "Direita", &mut tf.crop_r, local, 0.0..=1.0, 0.002, "");
                anim_f64(ui, "Topo", &mut tf.crop_t, local, 0.0..=1.0, 0.002, "");
                anim_f64(ui, "Base", &mut tf.crop_b, local, 0.0..=1.0, 0.002, "");
            });
            egui::CollapsingHeader::new("Composição").default_open(true).show(ui, |ui| {
                egui::ComboBox::from_label("Modo de mesclagem").selected_text(c.blend.label()).show_ui(ui, |ui| {
                    for b in BlendMode::ALL {
                        ui.selectable_value(&mut c.blend, b, b.label());
                    }
                });
                egui::ComboBox::from_label("Ajuste ao quadro").selected_text(match c.fit {
                    Fit::Fit => "Ajustar",
                    Fit::Fill => "Preencher",
                    Fit::Stretch => "Esticar",
                    Fit::None => "Tamanho original",
                }).show_ui(ui, |ui| {
                    ui.selectable_value(&mut c.fit, Fit::Fit, "Ajustar");
                    ui.selectable_value(&mut c.fit, Fit::Fill, "Preencher");
                    ui.selectable_value(&mut c.fit, Fit::Stretch, "Esticar");
                    ui.selectable_value(&mut c.fit, Fit::None, "Tamanho original");
                });
                ui.horizontal(|ui| {
                    ui.label("Fade in");
                    ui.add(egui::DragValue::new(&mut c.fade_in).range(0.0..=c.duration).speed(0.01).suffix(" s"));
                    ui.label("Fade out");
                    ui.add(egui::DragValue::new(&mut c.fade_out).range(0.0..=c.duration).speed(0.01).suffix(" s"));
                });
                if let Some(tn) = &mut c.transition_in {
                    ui.horizontal(|ui| {
                        ui.label(format!("Transição: {}", tn.kind));
                        ui.add(egui::DragValue::new(&mut tn.duration).range(0.04..=10.0).speed(0.01).suffix(" s"));
                    });
                }
            });
            if c.kind == ClipKind::Solid {
                color_edit(ui, "Cor", &mut c.color);
            }
            if let Some(ts) = c.text.as_mut() {
                text_editor(ui, sh, ts, local);
            }
            if let Some(mc) = c.multicam.as_mut() {
                egui::CollapsingHeader::new("Multicâmera").default_open(true).show(ui, |ui| {
                    let active = mc.active.at(local);
                    ui.horizontal_wrapped(|ui| {
                        for (i, a) in mc.angles.iter().enumerate() {
                            let name = sh.doc.project.media.get(&a.media_id).map(|m| m.name.clone()).unwrap_or_default();
                            if ui.selectable_label(active == i as i64, format!("{} {}", i + 1, name)).on_hover_text("Cortar para este ângulo no playhead").clicked() {
                                mc.active.set_key(local, i as i64, Interp::Hold);
                            }
                        }
                    });
                    ui.add(egui::Slider::new(&mut mc.audio_angle, 0..=mc.angles.len().saturating_sub(1)).text("Ângulo do áudio"));
                });
            }
        } else {
            egui::CollapsingHeader::new("Áudio").default_open(true).show(ui, |ui| {
                anim_f64(ui, "Volume", &mut c.audio.volume_db, local, -96.0..=24.0, 0.1, " dB");
                anim_f64(ui, "Pan", &mut c.audio.pan, local, -1.0..=1.0, 0.01, "");
                ui.horizontal(|ui| {
                    ui.label("Fade in");
                    ui.add(egui::DragValue::new(&mut c.audio.fade_in).range(0.0..=c.duration).speed(0.01).suffix(" s"));
                    ui.label("Fade out");
                    ui.add(egui::DragValue::new(&mut c.audio.fade_out).range(0.0..=c.duration).speed(0.01).suffix(" s"));
                });
                ui.checkbox(&mut c.audio.mute, "Mudo");
                ui.checkbox(&mut c.audio.preserve_pitch, "Preservar tom ao mudar velocidade");
            });
        }

        effects_stack(ui, sh, &mut c, track_kind, local);
    });

    // seek requests from keyframe navigation
    if let Some(k) = ui.ctx().data_mut(|d| d.remove_temp::<f64>(egui::Id::new("seek_local"))) {
        sh.seek(orig.start + k);
    }
    if c != orig {
        let id = c.id.clone();
        sh.live_edit("Propriedades do clipe", move |p| {
            if let Some(x) = p.seq_mut().clip_mut(&id) {
                *x = c;
            }
        });
    }
}

fn text_editor(ui: &mut egui::Ui, sh: &mut Shared, ts: &mut TextStyle, local: f64) {
    egui::CollapsingHeader::new("Texto").default_open(true).show(ui, |ui| {
        ui.add(egui::TextEdit::multiline(&mut ts.text).desired_rows(3).desired_width(f32::INFINITY));
        ui.horizontal(|ui| {
            ui.label("Fonte");
            let fonts = sh.font_families();
            egui::ComboBox::from_id_salt("font_family").selected_text(&ts.font_family).height(400.0).show_ui(ui, |ui| {
                for f in fonts.iter() {
                    if ui.selectable_label(ts.font_family == *f, f).clicked() {
                        ts.font_family = f.clone();
                        ts.font_file = None;
                    }
                }
            });
            if ui.button("Importar…").on_hover_text("Importar fonte TTF/OTF").clicked() {
                if let Some(f) = rfd::FileDialog::new().add_filter("Fontes", &["ttf", "otf", "ttc"]).pick_file() {
                    let path = f.to_string_lossy().to_string();
                    ts.font_file = Some(path.clone());
                    ts.font_family = f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    sh.register_font(&path);
                }
            }
        });
        anim_f64(ui, "Tamanho", &mut ts.size, local, 1.0..=2000.0, 0.5, " px");
        ui.horizontal(|ui| {
            ui.toggle_value(&mut ts.bold, RichText::new("B").strong());
            ui.toggle_value(&mut ts.italic, RichText::new("I").italics());
            ui.toggle_value(&mut ts.underline, RichText::new("U").underline());
            ui.toggle_value(&mut ts.uppercase, "AA");
            ui.separator();
            ui.selectable_value(&mut ts.align, Align::Left, "⬅");
            ui.selectable_value(&mut ts.align, Align::Center, "↔");
            ui.selectable_value(&mut ts.align, Align::Right, "➡");
        });
        let mut col = ts.color.at(local);
        if color_edit(ui, "Cor", &mut col) {
            ts.color.set(local, col);
        }
        ui.horizontal(|ui| {
            ui.label("Tracking");
            ui.add(egui::DragValue::new(&mut ts.tracking).range(-200.0..=1000.0));
            ui.label("Entrelinha");
            ui.add(egui::DragValue::new(&mut ts.line_spacing).range(0.5..=4.0).speed(0.01));
        });
        ui.horizontal(|ui| {
            ui.label("Largura da caixa");
            ui.add(egui::DragValue::new(&mut ts.box_width).range(0.0..=8000.0).suffix(" px"));
        });
        ui.horizontal(|ui| {
            ui.label("Contorno");
            ui.add(egui::DragValue::new(&mut ts.stroke_width).range(0.0..=100.0).speed(0.2));
            color_edit(ui, "", &mut ts.stroke_color);
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut ts.shadow.enabled, "Sombra");
            color_edit(ui, "", &mut ts.shadow.color);
            ui.add(egui::DragValue::new(&mut ts.shadow.dx).prefix("x "));
            ui.add(egui::DragValue::new(&mut ts.shadow.dy).prefix("y "));
            ui.add(egui::DragValue::new(&mut ts.shadow.blur).range(0.0..=100.0).prefix("blur "));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut ts.glow.enabled, "Brilho");
            color_edit(ui, "", &mut ts.glow.color);
            ui.add(egui::DragValue::new(&mut ts.glow.radius).range(0.0..=200.0).prefix("raio "));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut ts.gradient.enabled, "Gradiente");
            color_edit(ui, "", &mut ts.gradient.color2);
            ui.add(egui::DragValue::new(&mut ts.gradient.angle).range(0.0..=360.0).suffix("°"));
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut ts.background.enabled, "Fundo");
            color_edit(ui, "", &mut ts.background.color);
            ui.add(egui::DragValue::new(&mut ts.background.padding).range(0.0..=300.0).prefix("margem "));
            ui.add(egui::DragValue::new(&mut ts.background.radius).range(0.0..=300.0).prefix("raio "));
        });
        let anims = [("none", "Nenhuma"), ("fade", "Fade"), ("slide_up", "Subir"), ("slide_down", "Descer"), ("slide_left", "Esquerda"), ("slide_right", "Direita"), ("pop", "Pop"), ("zoom", "Zoom"), ("typewriter", "Máquina de escrever"), ("words", "Palavra a palavra"), ("blur", "Desfoque"), ("bounce", "Quique")];
        for (lbl, an) in [("Entrada", &mut ts.anim_in), ("Saída", &mut ts.anim_out)] {
            ui.horizontal(|ui| {
                ui.label(lbl);
                let cur = anims.iter().find(|a| a.0 == an.kind).map(|a| a.1).unwrap_or("?");
                egui::ComboBox::from_id_salt(("anim", lbl)).selected_text(cur).show_ui(ui, |ui| {
                    for (id, l) in anims {
                        if ui.selectable_label(an.kind == id, l).clicked() {
                            an.kind = id.into();
                        }
                    }
                });
                ui.add(egui::DragValue::new(&mut an.duration).range(0.05..=5.0).speed(0.01).suffix(" s"));
            });
        }
        if ts.words.is_some() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut ts.highlight.enabled, "Destacar palavra falada");
                color_edit(ui, "", &mut ts.highlight.color);
            });
        }
    });
}

fn effects_stack(ui: &mut egui::Ui, sh: &mut Shared, c: &mut Clip, kind: TrackKind, local: f64) {
    let list = if kind == TrackKind::Audio { &mut c.audio_effects } else { &mut c.effects };
    egui::CollapsingHeader::new(format!("Efeitos ({})", list.len())).default_open(true).show(ui, |ui| {
        if list.is_empty() {
            ui.label(RichText::new("Arraste efeitos da biblioteca ou use o painel Efeitos").color(theme::TEXT_DIM));
        }
        let mut remove = None;
        let mut swap = None;
        let n = list.len();
        for (i, e) in list.iter_mut().enumerate() {
            let schema = sh.effect_schema(&e.kind);
            let title = schema.as_ref().map(|s| s.label.clone()).unwrap_or_else(|| e.kind.clone());
            egui::CollapsingHeader::new(RichText::new(&title).color(if e.enabled { theme::TEXT } else { theme::TEXT_DIM })).id_salt(&e.id).default_open(true).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut e.enabled, "Ativo");
                    if ui.add_enabled(i > 0, egui::Button::new("▲").small()).clicked() {
                        swap = Some((i, i - 1));
                    }
                    if ui.add_enabled(i + 1 < n, egui::Button::new("▼").small()).clicked() {
                        swap = Some((i, i + 1));
                    }
                    if ui.small_button("🗑").clicked() {
                        remove = Some(i);
                    }
                });
                crate::params_ui::params_editor(ui, &e.id, &mut e.params, schema.as_ref(), local);
            });
        }
        if let Some(i) = remove {
            list.remove(i);
        }
        if let Some((a, b)) = swap {
            list.swap(a, b);
        }
    });
    // drop effect from library
    if let Some(p) = egui::DragAndDrop::payload::<crate::effects_panel::EffectDrag>(ui.ctx()) {
        if ui.ui_contains_pointer() {
            ui.label(RichText::new(format!("Soltar para adicionar: {}", p.0)).color(theme::ACCENT));
            if ui.input(|i| i.pointer.any_released()) {
                if let Some(e) = sh.new_effect(&p.0) {
                    if e.kind.starts_with("audio.") == (kind == TrackKind::Audio) {
                        list_push(c, kind, e);
                    }
                }
                egui::DragAndDrop::clear_payload(ui.ctx());
            }
        }
    }
    let _ = Color32::WHITE;
}

fn list_push(c: &mut Clip, kind: TrackKind, e: Effect) {
    if kind == TrackKind::Audio {
        c.audio_effects.push(e)
    } else {
        c.effects.push(e)
    }
}

fn sequence_settings(ui: &mut egui::Ui, sh: &mut Shared) {
    let seq = sh.doc.project.seq().clone();
    ui.heading(&seq.name);
    ui.label(RichText::new("Nenhum clipe selecionado — configurações da sequência").color(theme::TEXT_DIM));
    let mut s = seq.clone();
    egui::Grid::new("seq_settings").num_columns(2).show(ui, |ui| {
        ui.label("Nome");
        ui.text_edit_singleline(&mut s.name);
        ui.end_row();
        ui.label("Resolução");
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut s.width).range(16..=16384));
            ui.label("×");
            ui.add(egui::DragValue::new(&mut s.height).range(16..=16384));
        });
        ui.end_row();
        ui.label("Predefinição");
        egui::ComboBox::from_id_salt("res_preset").selected_text("Escolher…").show_ui(ui, |ui| {
            for (l, w, h) in [("1080p 16:9", 1920, 1080), ("4K UHD", 3840, 2160), ("1440p", 2560, 1440), ("720p", 1280, 720), ("Vertical 9:16 (Shorts/Reels/TikTok)", 1080, 1920), ("Quadrado 1:1", 1080, 1080), ("Retrato 4:5", 1080, 1350), ("Cinema 2.39:1", 2560, 1072)] {
                if ui.button(l).clicked() {
                    s.width = w;
                    s.height = h;
                }
            }
        });
        ui.end_row();
        ui.label("Quadros/s");
        egui::ComboBox::from_id_salt("fps").selected_text(format!("{}", s.fps)).show_ui(ui, |ui| {
            for f in [23.976, 24.0, 25.0, 29.97, 30.0, 48.0, 50.0, 59.94, 60.0, 120.0] {
                ui.selectable_value(&mut s.fps, f, format!("{f}"));
            }
        });
        ui.end_row();
        ui.label("Taxa de amostragem");
        egui::ComboBox::from_id_salt("sr").selected_text(format!("{} Hz", s.sample_rate)).show_ui(ui, |ui| {
            for r in [44100u32, 48000, 96000] {
                ui.selectable_value(&mut s.sample_rate, r, format!("{r} Hz"));
            }
        });
        ui.end_row();
        ui.label("Fundo");
        color_edit(ui, "", &mut s.background);
        ui.end_row();
        ui.label("Volume master");
        ui.add(egui::Slider::new(&mut s.master_volume_db, -60.0..=12.0).suffix(" dB"));
        ui.end_row();
    });
    if s != seq {
        sh.live_edit("Configurações da sequência", move |p| *p.seq_mut() = s);
    }
}
