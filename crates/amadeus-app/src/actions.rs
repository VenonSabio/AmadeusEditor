//! Editing commands shared by menus, shortcuts, the command palette and the AI.

use amadeus_core::edit::PlaceMode;
use amadeus_core::model::*;
use amadeus_core::{Anim, Interp};

use crate::app::Shared;

pub fn split_at_playhead(sh: &mut Shared) {
    let t = sh.doc.project.seq().snap(sh.st.playhead);
    let sel = sh.st.selected_ids();
    let n = sh.doc.edit("Dividir", |p| {
        let seq = p.seq_mut();
        if sel.is_empty() {
            seq.split_all(t, None).len()
        } else {
            let ids = seq.expand_selection(&sel);
            seq.split_all(t, Some(&ids)).len()
        }
    });
    sh.status(if n > 0 { format!("{n} clipe(s) dividido(s)") } else { "Nada para dividir no playhead".into() });
}

pub fn delete_selection(sh: &mut Shared, ripple: bool) {
    let sel = sh.st.selected_ids();
    if sel.is_empty() {
        return;
    }
    let n = sh.doc.edit(if ripple { "Excluir com ripple" } else { "Excluir" }, |p| {
        let seq = p.seq_mut();
        let ids = seq.expand_selection(&sel);
        if ripple {
            seq.ripple_delete(&ids, false)
        } else {
            seq.delete(&ids)
        }
    });
    sh.st.selection.clear();
    sh.status(format!("{n} clipe(s) removido(s)"));
}

pub fn copy(sh: &mut Shared) {
    let seq = sh.doc.project.seq();
    let ids = seq.expand_selection(&sh.st.selected_ids());
    sh.st.clipboard = ids.iter().filter_map(|id| seq.locate(id).map(|(t, c)| (t, seq.tracks[t].clips[c].clone()))).collect();
    sh.status(format!("{} clipe(s) copiado(s)", sh.st.clipboard.len()));
}

pub fn cut(sh: &mut Shared) {
    copy(sh);
    delete_selection(sh, false);
}

pub fn paste(sh: &mut Shared) {
    if sh.st.clipboard.is_empty() {
        return;
    }
    let t = sh.st.playhead;
    let clips = sh.st.clipboard.clone();
    let s0 = clips.iter().map(|c| c.1.start).fold(f64::INFINITY, f64::min);
    let ids = sh.doc.edit("Colar", |p| {
        let seq = p.seq_mut();
        let mut out = vec![];
        let mut relink = std::collections::HashMap::new();
        for (ti, mut c) in clips {
            c.fresh_ids();
            if let Some(l) = c.link_id.clone() {
                c.link_id = Some(relink.entry(l).or_insert_with(|| new_id("l")).clone());
            }
            c.start = c.start - s0 + t;
            let ti = ti.min(seq.tracks.len() - 1);
            if let Some(id) = seq.place(ti, c, PlaceMode::Overwrite) {
                out.push(id);
            }
        }
        out
    });
    sh.st.selection = ids.into_iter().collect();
}

pub fn duplicate(sh: &mut Shared) {
    let sel = sh.st.selected_ids();
    let new = sh.doc.edit("Duplicar", |p| p.seq_mut().duplicate(&sel));
    sh.st.selection = new.into_iter().collect();
}

pub fn group(sh: &mut Shared, on: bool) {
    let sel = sh.st.selected_ids();
    sh.doc.edit(if on { "Agrupar" } else { "Desagrupar" }, |p| {
        if on {
            p.seq_mut().group(&sel);
        } else {
            p.seq_mut().ungroup(&sel);
        }
    });
}

pub fn link(sh: &mut Shared, on: bool) {
    let sel = sh.st.selected_ids();
    sh.doc.edit(if on { "Vincular" } else { "Desvincular" }, |p| {
        if on {
            p.seq_mut().link(&sel);
        } else {
            p.seq_mut().unlink(&sel);
        }
    });
}

pub fn set_speed(sh: &mut Shared, s: f64) {
    let sel = sh.st.selected_ids();
    sh.doc.edit("Velocidade", |p| {
        let seq = p.seq_mut();
        for id in seq.expand_selection(&sel) {
            seq.set_speed(&id, s, true);
        }
    });
}

pub fn speed_ramp(sh: &mut Shared, keys: &[(f64, f64)]) {
    let sel = sh.st.selected_ids();
    let keys: Vec<(f64, f64, Interp)> = keys.iter().map(|&(t, v)| (t, v, Interp::Ease)).collect();
    sh.doc.edit("Rampa de velocidade", |p| {
        for id in &sel {
            p.seq_mut().set_speed_ramp(id, &keys);
        }
    });
}

pub fn reverse(sh: &mut Shared) {
    let sel = sh.st.selected_ids();
    sh.doc.edit("Reverter", |p| {
        let seq = p.seq_mut();
        for id in seq.expand_selection(&sel) {
            seq.reverse_clip(&id);
        }
    });
}

pub fn freeze(sh: &mut Shared, dur: f64) {
    let t = sh.st.playhead;
    let sel = sh.st.selected_ids();
    let r = sh.doc.edit("Congelar quadro", |p| {
        let seq = p.seq_mut();
        let id = sel.iter().find(|id| seq.clip(id).map(|c| c.contains(t)).unwrap_or(false)).cloned();
        id.and_then(|id| seq.freeze_frame(&id, t, dur))
    });
    if r.is_none() {
        sh.status("Posicione o playhead sobre o clipe selecionado".into());
    }
}

pub fn toggle_enabled(sh: &mut Shared) {
    let sel = sh.st.selected_ids();
    sh.doc.edit("Ativar/desativar", |p| {
        for id in &sel {
            if let Some(c) = p.seq_mut().clip_mut(id) {
                c.enabled = !c.enabled;
            }
        }
    });
}

pub fn nest(sh: &mut Shared) {
    let sel = sh.st.selected_ids();
    if let Some(id) = sh.doc.edit("Aninhar", |p| p.nest(&sel)) {
        sh.st.selection = [id].into_iter().collect();
    }
}

pub fn set_transition(sh: &mut Shared, kind: Option<&str>, dur: f64) {
    let sel = sh.st.selected_ids();
    sh.doc.edit("Transição", |p| {
        for id in &sel {
            if let Some(c) = p.seq_mut().clip_mut(id) {
                c.transition_in = kind.map(|k| Transition { kind: k.into(), duration: dur.min(c.duration), params: Default::default() });
            }
        }
    });
}

pub fn add_text(sh: &mut Shared, text: &str) {
    let t = sh.st.playhead;
    let id = sh.doc.edit("Adicionar texto", |p| {
        let seq = p.seq_mut();
        let ti = seq.free_track_or_new(TrackKind::Video, t, t + 5.0);
        seq.place(ti, Clip::text(text, t, 5.0), PlaceMode::Overwrite)
    });
    if let Some(id) = id {
        sh.st.selection = [id].into_iter().collect();
    }
}

pub fn add_solid(sh: &mut Shared, color: Color) {
    let t = sh.st.playhead;
    sh.doc.edit("Cor sólida", |p| {
        let seq = p.seq_mut();
        let ti = seq.free_track_or_new(TrackKind::Video, t, t + 5.0);
        seq.place(ti, Clip::solid(color, t, 5.0), PlaceMode::Overwrite);
    });
}

pub fn add_adjustment(sh: &mut Shared) {
    let t = sh.st.playhead;
    sh.doc.edit("Camada de ajuste", |p| {
        let seq = p.seq_mut();
        let ti = seq.free_track_or_new(TrackKind::Video, t, t + 5.0);
        seq.place(ti, Clip::adjustment(t, 5.0), PlaceMode::Overwrite);
    });
}

pub fn add_marker(sh: &mut Shared) {
    let t = sh.st.playhead;
    sh.doc.edit("Marcador", |p| p.seq_mut().add_marker(t, ""));
}

pub fn set_in(sh: &mut Shared) {
    let t = sh.st.playhead;
    sh.doc.edit("Ponto de entrada", |p| p.seq_mut().in_point = Some(t));
}

pub fn set_out(sh: &mut Shared) {
    let t = sh.st.playhead;
    sh.doc.edit("Ponto de saída", |p| p.seq_mut().out_point = Some(t));
}

pub fn clear_in_out(sh: &mut Shared) {
    sh.doc.edit("Limpar entrada/saída", |p| {
        p.seq_mut().in_point = None;
        p.seq_mut().out_point = None;
    });
}

pub fn step_frames(sh: &mut Shared, n: i64) {
    let fd = sh.doc.project.seq().frame_dur();
    let t = (sh.doc.project.seq().snap(sh.st.playhead) + n as f64 * fd).max(0.0);
    sh.seek(t);
}

/// Jump to the previous/next edit point (clip edge or marker).
pub fn jump_edit(sh: &mut Shared, forward: bool) {
    let seq = sh.doc.project.seq();
    let mut pts = seq.snap_targets(&Default::default());
    pts.push(seq.duration());
    let t = sh.st.playhead;
    let target = if forward {
        pts.into_iter().filter(|&x| x > t + 1e-6).fold(f64::INFINITY, f64::min)
    } else {
        pts.into_iter().filter(|&x| x < t - 1e-6).fold(f64::NEG_INFINITY, f64::max)
    };
    if target.is_finite() {
        sh.seek(target.max(0.0));
    }
}

pub fn select_all(sh: &mut Shared) {
    sh.st.selection = sh.doc.project.seq().all_clips().map(|(_, c)| c.id.clone()).collect();
}

/// Set a transform property keyframe on the selected clips at the playhead.
pub fn add_transform_key(sh: &mut Shared, prop: &str) {
    let t = sh.st.playhead;
    let sel = sh.st.selected_ids();
    sh.doc.edit("Keyframe", |p| {
        for id in &sel {
            if let Some(c) = p.seq_mut().clip_mut(id) {
                let local = t - c.start;
                if let Some(a) = c.transform.prop_mut(prop) {
                    let v = a.at(local);
                    a.set_key(local, v, Interp::Linear);
                }
            }
        }
    });
}

pub fn fade_selected(sh: &mut Shared, dur: f64) {
    let sel = sh.st.selected_ids();
    sh.doc.edit("Fade", |p| {
        let seq = p.seq_mut();
        for id in seq.expand_selection(&sel) {
            let is_audio = seq.locate(&id).map(|(t, _)| seq.tracks[t].kind == TrackKind::Audio).unwrap_or(false);
            if let Some(c) = seq.clip_mut(&id) {
                let d = dur.min(c.duration / 2.0);
                if is_audio {
                    c.audio.fade_in = d;
                    c.audio.fade_out = d;
                } else {
                    c.fade_in = d;
                    c.fade_out = d;
                }
            }
        }
    });
}

#[allow(dead_code)]
pub fn reset_transform(sh: &mut Shared) {
    let sel = sh.st.selected_ids();
    sh.doc.edit("Redefinir transformação", |p| {
        for id in &sel {
            if let Some(c) = p.seq_mut().clip_mut(id) {
                c.transform = Transform::default();
                c.speed = Anim::Const(c.speed.at(0.0));
            }
        }
    });
}
