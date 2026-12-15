//! Audio mixer: one strip per audio track + master, with live meters.

use amadeus_core::model::TrackKind;
use egui::{Color32, Pos2, Rect, RichText, Sense, Vec2};

use crate::app::Shared;
use crate::theme;

fn db_to_frac(db: f32) -> f32 {
    ((db + 60.0) / 66.0).clamp(0.0, 1.0)
}

fn meter(ui: &mut egui::Ui, peak: [f32; 2], rms: [f32; 2], h: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(22.0, h), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 2.0, theme::BG_DARK);
    for ch in 0..2 {
        let x0 = rect.left() + 2.0 + ch as f32 * 10.0;
        let bar = |v: f32| Rect::from_min_max(Pos2::new(x0, rect.bottom() - (rect.height() - 4.0) * db_to_frac(v) - 2.0), Pos2::new(x0 + 8.0, rect.bottom() - 2.0));
        let col = if peak[ch] > -0.5 { Color32::from_rgb(235, 60, 60) } else if peak[ch] > -9.0 { Color32::from_rgb(230, 200, 60) } else { Color32::from_rgb(70, 200, 110) };
        p.rect_filled(bar(rms[ch]), 1.0, col.gamma_multiply(0.6));
        let pk = bar(peak[ch]);
        p.line_segment([Pos2::new(x0, pk.top()), Pos2::new(x0 + 8.0, pk.top())], egui::Stroke::new(2.0, col));
    }
    // 0 dB tick
    let y0 = rect.bottom() - (rect.height() - 4.0) * db_to_frac(0.0) - 2.0;
    p.line_segment([Pos2::new(rect.left(), y0), Pos2::new(rect.right(), y0)], egui::Stroke::new(1.0, theme::TEXT_DIM));
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    let meters = sh.player.as_ref().map(|p| p.meters());
    if sh.st.playing {
        ui.ctx().request_repaint();
    }
    let seq = sh.doc.project.seq().clone();
    let h = (ui.available_height() - 120.0).clamp(80.0, 400.0);
    let mut new_seq = seq.clone();
    egui::ScrollArea::horizontal().auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            for (ti, tr) in seq.tracks.iter().enumerate() {
                if tr.kind != TrackKind::Audio {
                    continue;
                }
                let t = &mut new_seq.tracks[ti];
                ui.group(|ui| {
                    ui.set_width(92.0);
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new(&tr.name).strong());
                        ui.horizontal(|ui| {
                            ui.add(egui::Slider::new(&mut t.volume_db, -60.0..=12.0).vertical().show_value(false).trailing_fill(true)).on_hover_text("Volume da track (dB)");
                            let m = meters.as_ref().and_then(|m| m.tracks.iter().find(|x| x.track_id == tr.id)).map(|x| x.meter.clone());
                            let (pk, rm) = m.map(|m| (m.peak_db, m.rms_db)).unwrap_or(([-120.0; 2], [-120.0; 2]));
                            meter(ui, pk, rm, h);
                        });
                        ui.add(egui::DragValue::new(&mut t.volume_db).range(-60.0..=12.0).speed(0.1).suffix(" dB").max_decimals(1));
                        ui.add(egui::Slider::new(&mut t.pan, -1.0..=1.0).show_value(false)).on_hover_text("Pan");
                        ui.horizontal(|ui| {
                            ui.toggle_value(&mut t.muted, "M").on_hover_text("Mudo");
                            ui.toggle_value(&mut t.solo, "S").on_hover_text("Solo");
                        });
                        let nfx = tr.effects.len();
                        ui.label(RichText::new(format!("{nfx} efeito(s)")).small().color(theme::TEXT_DIM));
                    });
                });
            }
            ui.separator();
            ui.group(|ui| {
                ui.set_width(100.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("MASTER").strong().color(theme::ACCENT));
                    ui.horizontal(|ui| {
                        ui.add(egui::Slider::new(&mut new_seq.master_volume_db, -60.0..=12.0).vertical().show_value(false).trailing_fill(true));
                        let (pk, rm) = meters.as_ref().map(|m| (m.master.peak_db, m.master.rms_db)).unwrap_or(([-120.0; 2], [-120.0; 2]));
                        meter(ui, pk, rm, h);
                    });
                    ui.add(egui::DragValue::new(&mut new_seq.master_volume_db).range(-60.0..=12.0).speed(0.1).suffix(" dB").max_decimals(1));
                    if let Some(p) = &sh.player {
                        ui.label(RichText::new(p.output_device_name().unwrap_or_else(|| "sem dispositivo".into())).small().color(theme::TEXT_DIM));
                        ui.label(RichText::new(format!("{} Hz", p.sample_rate())).small().color(theme::TEXT_DIM));
                    }
                });
            });
        });
    });
    if new_seq != seq {
        sh.live_edit("Mixer", move |p| *p.seq_mut() = new_seq);
    }
}
