//! Generic parameter editor driven by effect schemas (video and audio).

use amadeus_core::model::{Param, Params};
use amadeus_core::{Anim, Interp};
use amadeus_render::{ParamDef, ParamKind};
use egui::{Pos2, Rect, Sense, Stroke, Vec2};

use crate::app::EffectSchema;
use crate::inspector::anim_f64;
use crate::theme;

pub fn params_editor(ui: &mut egui::Ui, salt: &str, params: &mut Params, schema: Option<&EffectSchema>, local: f64) {
    let defs: Vec<ParamDef> = match schema {
        Some(s) => s.params.clone(),
        None => params
            .iter()
            .map(|(k, p)| ParamDef {
                key: k.clone(),
                label: k.clone(),
                kind: match p {
                    Param::Num(a) => ParamKind::Num { min: -1e6, max: 1e6, default: a.at(0.0), step: 0.01 },
                    Param::Color(_) => ParamKind::Color { default: [1.0; 4] },
                    Param::Vec2(_) => ParamKind::Vec2 { default: [0.0; 2] },
                    Param::Bool(b) => ParamKind::Bool { default: *b },
                    Param::Text(s) => ParamKind::Text { default: s.clone() },
                    Param::Curve(_) => ParamKind::Curve,
                },
            })
            .collect(),
    };
    for d in defs {
        let p = params.entry(d.key.clone()).or_insert_with(|| d.default_param());
        match (&d.kind, p) {
            (ParamKind::Num { min, max, step, .. }, Param::Num(a)) => {
                anim_f64(ui, &d.label, a, local, *min..=*max, *step, "");
            }
            (ParamKind::Color { .. }, Param::Color(a)) => {
                ui.horizontal(|ui| {
                    let has_key = a.has_key_at(local, 1e-3);
                    if ui.add(egui::Button::new(if has_key { "◆" } else { "◇" }).frame(false)).clicked() {
                        if has_key {
                            a.remove_key(local);
                        } else {
                            let v = a.at(local);
                            a.set_key(local, v, Interp::Linear);
                        }
                    }
                    ui.label(&d.label);
                    let mut c = theme::c32(a.at(local));
                    if ui.color_edit_button_srgba(&mut c).changed() {
                        a.set(local, theme::from_c32(c));
                    }
                });
            }
            (ParamKind::Vec2 { .. }, Param::Vec2(a)) => {
                ui.horizontal(|ui| {
                    ui.label(&d.label);
                    let mut v = a.at(local);
                    let r1 = ui.add(egui::DragValue::new(&mut v[0]).speed(0.005).prefix("x "));
                    let r2 = ui.add(egui::DragValue::new(&mut v[1]).speed(0.005).prefix("y "));
                    if r1.changed() || r2.changed() {
                        a.set(local, v);
                    }
                    let has_key = a.has_key_at(local, 1e-3);
                    if ui.add(egui::Button::new(if has_key { "◆" } else { "◇" }).frame(false)).clicked() {
                        if has_key {
                            a.remove_key(local)
                        } else {
                            a.set_key(local, v, Interp::Linear)
                        }
                    }
                });
            }
            (ParamKind::Bool { .. }, Param::Bool(b)) => {
                ui.checkbox(b, &d.label);
            }
            (ParamKind::Choice { options, .. }, Param::Text(s)) => {
                let cur = options.iter().find(|o| o.0 == *s).map(|o| o.1.clone()).unwrap_or_else(|| s.clone());
                egui::ComboBox::from_id_salt((salt, &d.key)).selected_text(cur).show_ui(ui, |ui| {
                    for (v, l) in options {
                        ui.selectable_value(s, v.clone(), l);
                    }
                });
                ui.label(&d.label);
            }
            (ParamKind::Text { .. }, Param::Text(s)) => {
                ui.horizontal(|ui| {
                    ui.label(&d.label);
                    ui.text_edit_singleline(s);
                });
            }
            (ParamKind::File { exts }, Param::Text(s)) => {
                ui.horizontal(|ui| {
                    ui.label(&d.label);
                    let name = std::path::Path::new(s.as_str()).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| "(nenhum)".into());
                    ui.label(name);
                    if ui.button("…").clicked() {
                        let ex: Vec<&str> = exts.iter().map(|s| s.as_str()).collect();
                        if let Some(f) = rfd::FileDialog::new().add_filter(&d.label, &ex).pick_file() {
                            *s = f.to_string_lossy().to_string();
                        }
                    }
                });
            }
            (ParamKind::Curve, Param::Curve(pts)) => {
                ui.label(&d.label);
                curve_editor(ui, (salt, &d.key), pts);
            }
            (_, p) => {
                // type mismatch (old project): reset to default
                *p = d.default_param();
            }
        }
    }
    let _ = Anim::Const(0.0f64);
}

/// Small curve editor: drag points, double-click to add, right-click to remove.
pub fn curve_editor(ui: &mut egui::Ui, salt: impl std::hash::Hash + std::fmt::Debug, pts: &mut Vec<[f32; 2]>) {
    let size = Vec2::new(ui.available_width().min(220.0), 160.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, theme::BG_DARK);
    for i in 1..4 {
        let f = i as f32 / 4.0;
        painter.line_segment([Pos2::new(rect.left() + f * rect.width(), rect.top()), Pos2::new(rect.left() + f * rect.width(), rect.bottom())], Stroke::new(1.0, theme::BORDER));
        painter.line_segment([Pos2::new(rect.left(), rect.top() + f * rect.height()), Pos2::new(rect.right(), rect.top() + f * rect.height())], Stroke::new(1.0, theme::BORDER));
    }
    let to_screen = |p: [f32; 2]| Pos2::new(rect.left() + p[0] * rect.width(), rect.bottom() - p[1] * rect.height());
    let from_screen = |p: Pos2| [((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0), ((rect.bottom() - p.y) / rect.height()).clamp(0.0, 1.0)];
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
    // polyline through points (linear preview; render uses a monotone spline)
    let line: Vec<Pos2> = pts.iter().map(|p| to_screen(*p)).collect();
    painter.add(egui::Shape::line(line, Stroke::new(1.5, theme::TEXT)));
    let id = ui.id().with(salt);
    let mut dragging: Option<usize> = ui.ctx().data(|d| d.get_temp(id));
    if resp.drag_started() {
        if let Some(pp) = resp.interact_pointer_pos() {
            dragging = pts.iter().position(|p| to_screen(*p).distance(pp) < 8.0);
        }
    }
    if let (Some(i), Some(pp)) = (dragging, resp.interact_pointer_pos()) {
        if resp.dragged() {
            let mut np = from_screen(pp);
            // keep endpoints at x=0/x=1
            if i == 0 {
                np[0] = 0.0;
            } else if i == pts.len() - 1 {
                np[0] = 1.0;
            }
            pts[i] = np;
        }
    }
    if resp.drag_stopped() {
        dragging = None;
    }
    if resp.double_clicked() {
        if let Some(pp) = resp.interact_pointer_pos() {
            pts.push(from_screen(pp));
        }
    }
    if resp.secondary_clicked() {
        if let Some(pp) = resp.interact_pointer_pos() {
            if let Some(i) = pts.iter().position(|p| to_screen(*p).distance(pp) < 8.0) {
                if i != 0 && i != pts.len() - 1 {
                    pts.remove(i);
                }
            }
        }
    }
    ui.ctx().data_mut(|d| d.insert_temp(id, dragging));
    for p in pts.iter() {
        painter.circle_filled(to_screen(*p), 4.0, theme::KEYFRAME);
    }
    let _ = Rect::NOTHING;
}
