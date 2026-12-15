//! Example project built in code: used by `--demo`, by the snapshot test and
//! as a starting point for new users. Uses only generated content plus
//! optional Windows wallpapers, so it works on any machine.

use amadeus_core::model::*;
use amadeus_core::{Anim, Interp, PlaceMode};

pub fn demo_project() -> Project {
    let mut p = Project::new("Demo Amadeus", 1920, 1080, 30.0);
    // optional real image from the system
    let mut img_id = None;
    for cand in ["C:/Windows/Web/Wallpaper/ThemeA/img20.jpg", "C:/Windows/Web/Wallpaper/Spotlight/img14.jpg", "C:/Windows/Web/Wallpaper/Windows/img0.jpg"] {
        if std::path::Path::new(cand).exists() {
            if let Ok(m) = amadeus_media::probe(cand) {
                img_id = Some(p.add_media(m));
                break;
            }
        }
    }
    let seq = p.seq_mut();
    // V1: background
    let mut bg = Clip::solid([0.05, 0.06, 0.10, 1.0], 0.0, 10.0);
    bg.name = "Fundo".into();
    seq.place(0, bg, PlaceMode::Overwrite);
    // V2: picture with a slow push-in (keyframed scale) + vignette
    if let Some(id) = &img_id {
        let mut c = Clip::media(id, "Imagem", 1.0, 8.0, 0.0);
        c.fit = Fit::Fill;
        c.transform.scale = Anim::Const(1.0);
        c.transform.scale.set_key(0.0, 1.0, Interp::Ease);
        c.transform.scale.set_key(8.0, 1.15, Interp::Ease);
        c.transition_in = Some(Transition { kind: "cross_dissolve".into(), duration: 1.0, params: Default::default() });
        if let Some(e) = amadeus_render::new_effect("vignette") {
            c.effects.push(e);
        }
        seq.place(1, c, PlaceMode::Overwrite);
    }
    // V3: title
    let mut t = Clip::text("AMADEUS EDITOR", 0.5, 4.0);
    if let Some(ts) = t.text.as_mut() {
        ts.size = Anim::Const(150.0);
        ts.bold = true;
        ts.color = Anim::Const([1.0, 1.0, 1.0, 1.0]);
        ts.stroke_width = 6.0;
        ts.stroke_color = [0.84, 0.23, 0.31, 1.0];
        ts.shadow.enabled = true;
        ts.anim_in = TextAnim { kind: "pop".into(), duration: 0.5 };
        ts.anim_out = TextAnim { kind: "fade".into(), duration: 0.4 };
    }
    t.transform.y = Anim::Const(-80.0);
    seq.place(2, t, PlaceMode::Overwrite);
    let mut s = Clip::text("criado por VenonSabio (Caio Nazareth)", 1.0, 3.5);
    if let Some(ts) = s.text.as_mut() {
        ts.size = Anim::Const(52.0);
        ts.color = Anim::Const([0.9, 0.9, 0.95, 1.0]);
        ts.background.enabled = true;
        ts.background.color = [0.84, 0.23, 0.31, 0.85];
        ts.background.padding = 18.0;
        ts.background.radius = 10.0;
        ts.anim_in = TextAnim { kind: "slide_up".into(), duration: 0.5 };
    }
    s.transform.y = Anim::Const(90.0);
    let ti = seq.free_track_or_new(TrackKind::Video, 1.0, 4.5);
    seq.place(ti, s, PlaceMode::Overwrite);
    // closing card
    let mut end = Clip::text("Livre · Código aberto · Feito em Rust", 6.0, 4.0);
    if let Some(ts) = end.text.as_mut() {
        ts.size = Anim::Const(72.0);
        ts.anim_in = TextAnim { kind: "words".into(), duration: 1.0 };
        ts.glow.enabled = true;
    }
    end.transition_in = Some(Transition { kind: "dip_black".into(), duration: 0.5, params: Default::default() });
    seq.place(2, end, PlaceMode::Overwrite);
    seq.markers.push(Marker { t: 6.0, name: "Final".into(), color: [0.9, 0.7, 0.2, 1.0], duration: 0.0 });
    p
}
