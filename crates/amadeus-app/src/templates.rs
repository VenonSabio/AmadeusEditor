//! Template library. A template is a small, fully editable set of clips
//! (texts, shapes made of solids + masks, adjustment layers with effects)
//! with fill-in fields like `{titulo}`. Templates are plain JSON files
//! (`.amtpl`) so they can be created, shared, imported and exported.

use std::path::{Path, PathBuf};

use amadeus_core::model::*;
use amadeus_core::{Anim, Interp};
use serde::{Deserialize, Serialize};

pub const EXT: &str = "amtpl";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Field {
    pub key: String,
    pub label: String,
    pub default: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Template {
    pub name: String,
    pub category: String,
    #[serde(default)]
    pub description: String,
    /// design resolution; inserted templates are scaled to the sequence
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    #[serde(default)]
    pub fields: Vec<Field>,
    /// video layers, bottom to top; clip times are relative to the template start
    pub layers: Vec<Vec<Clip>>,
    #[serde(default)]
    pub author: String,
    #[serde(skip)]
    pub builtin: bool,
    #[serde(skip)]
    pub file: Option<PathBuf>,
}

impl Template {
    pub fn defaults(&self) -> Vec<(String, String)> {
        self.fields.iter().map(|f| (f.key.clone(), f.default.clone())).collect()
    }

    /// Clips ready for the sequence: fields filled, scaled to `w`×`h`, shifted to `t`.
    pub fn instantiate(&self, values: &[(String, String)], w: u32, h: u32, t: f64) -> Vec<Vec<Clip>> {
        let k = (h as f64 / self.height.max(1) as f64).min(w as f64 / self.width.max(1) as f64);
        let group = new_id("g");
        self.layers
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .map(|c| {
                        let mut c = c.clone();
                        c.id = new_id("c");
                        c.start += t;
                        c.group_id = Some(group.clone());
                        scale_anim(&mut c.transform.x, k);
                        scale_anim(&mut c.transform.y, k);
                        scale_anim(&mut c.transform.anchor_x, k);
                        scale_anim(&mut c.transform.anchor_y, k);
                        if let Some(ts) = c.text.as_mut() {
                            scale_anim(&mut ts.size, k);
                            ts.stroke_width *= k;
                            ts.box_width *= k;
                            ts.shadow.dx *= k;
                            ts.shadow.dy *= k;
                            ts.shadow.blur *= k;
                            ts.glow.radius *= k;
                            ts.background.padding *= k;
                            ts.background.radius *= k;
                            for (key, v) in values {
                                ts.text = ts.text.replace(&format!("{{{key}}}"), v);
                            }
                            c.name = ts.text.chars().take(32).collect();
                        }
                        c
                    })
                    .collect()
            })
            .collect()
    }

    /// Put the template on free video tracks at `t` (one undo step is up to the caller).
    pub fn insert(&self, project: &mut Project, values: &[(String, String)], t: f64) -> Vec<String> {
        let (w, h) = (project.seq().width, project.seq().height);
        let layers = self.instantiate(values, w, h, t);
        let seq = project.seq_mut();
        let mut ids = vec![];
        let mut min_track = 0usize;
        for layer in layers {
            if layer.is_empty() {
                continue;
            }
            let t0 = layer.iter().map(|c| c.start).fold(f64::MAX, f64::min);
            let t1 = layer.iter().map(|c| c.end()).fold(0.0, f64::max);
            // stack layers upwards so the template keeps its order
            let mut ti = seq.free_track_or_new(TrackKind::Video, t0, t1);
            let vids: Vec<usize> = seq.tracks.iter().enumerate().filter(|(_, tr)| tr.kind == TrackKind::Video).map(|(i, _)| i).collect();
            if ti < min_track {
                ti = vids.iter().copied().find(|&i| i >= min_track && seq.tracks[i].clips_in(t0, t1).next().is_none() && !seq.tracks[i].locked).unwrap_or_else(|| {
                    seq.add_track(TrackKind::Video);
                    seq.tracks.iter().rposition(|tr| tr.kind == TrackKind::Video).unwrap()
                });
            }
            for c in layer {
                if let Some(id) = seq.place(ti, c, amadeus_core::PlaceMode::Overwrite) {
                    ids.push(id);
                }
            }
            min_track = ti + 1;
        }
        ids
    }

    /// Template from clips of the active sequence (times made relative).
    pub fn from_selection(project: &Project, ids: &[String], name: &str) -> Option<Template> {
        let seq = project.seq();
        let mut by_track: std::collections::BTreeMap<usize, Vec<Clip>> = Default::default();
        for id in ids {
            if let Some((ti, ci)) = seq.locate(id) {
                if seq.tracks[ti].kind == TrackKind::Video {
                    by_track.entry(ti).or_default().push(seq.tracks[ti].clips[ci].clone());
                }
            }
        }
        if by_track.is_empty() {
            return None;
        }
        let t0 = by_track.values().flatten().map(|c| c.start).fold(f64::MAX, f64::min);
        let t1 = by_track.values().flatten().map(|c| c.end()).fold(0.0, f64::max);
        let mut fields = vec![];
        let layers: Vec<Vec<Clip>> = by_track
            .into_values()
            .map(|cl| {
                cl.into_iter()
                    .map(|mut c| {
                        c.start -= t0;
                        c.group_id = None;
                        c.link_id = None;
                        if let Some(ts) = c.text.as_mut() {
                            let key = format!("texto{}", fields.len() + 1);
                            fields.push(Field { key: key.clone(), label: format!("Texto {}", fields.len() + 1), default: ts.text.clone() });
                            ts.text = format!("{{{key}}}");
                        }
                        c
                    })
                    .collect()
            })
            .collect();
        Some(Template {
            name: name.into(),
            category: "Meus templates".into(),
            description: "Criado a partir de uma seleção".into(),
            width: seq.width,
            height: seq.height,
            duration: t1 - t0,
            fields,
            layers,
            author: String::new(),
            builtin: false,
            file: None,
        })
    }

    /// Templates that use media files cannot travel without them.
    pub fn uses_media(&self) -> bool {
        self.layers.iter().flatten().any(|c| c.media_id.is_some())
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> anyhow::Result<Template> {
        let mut t: Template = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        t.file = Some(path.to_path_buf());
        Ok(t)
    }
}

fn scale_anim(a: &mut Anim<f64>, k: f64) {
    match a {
        Anim::Const(v) => *v *= k,
        Anim::Keys { kf } => {
            for key in kf {
                key.v *= k;
            }
        }
    }
}

pub fn user_dir() -> PathBuf {
    let d = amadeus_core::document::app_data_dir().join("templates");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Built-ins + every `.amtpl` in the user folder.
pub fn library() -> Vec<Template> {
    let mut v = builtin();
    if let Ok(rd) = std::fs::read_dir(user_dir()) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map(|x| x == EXT).unwrap_or(false) {
                match Template::load(&p) {
                    Ok(t) => v.push(t),
                    Err(err) => log::warn!("template {}: {err}", p.display()),
                }
            }
        }
    }
    v
}

// ------------------------------------------------------------------ builders

const W: f64 = 1920.0;
const H: f64 = 1080.0;
const RED: Color = [0.84, 0.23, 0.31, 1.0];
const WHITE: Color = [1.0, 1.0, 1.0, 1.0];
const BLACK: Color = [0.0, 0.0, 0.0, 1.0];
const YELLOW: Color = [1.0, 0.86, 0.1, 1.0];
const CYAN: Color = [0.2, 0.85, 1.0, 1.0];

fn n(v: f64) -> Param {
    Param::Num(Anim::Const(v))
}
fn v2(x: f64, y: f64) -> Param {
    Param::Vec2(Anim::Const([x, y]))
}
fn txt(s: &str) -> Param {
    Param::Text(s.into())
}
fn col(c: Color) -> Param {
    Param::Color(Anim::Const(c))
}

fn fx(id: &str, params: &[(&str, Param)]) -> Effect {
    let mut e = amadeus_render::new_effect(id).unwrap_or_else(|| Effect::new(id));
    for (k, p) in params {
        e.params.insert((*k).to_string(), p.clone());
    }
    e
}

struct T(Clip);

impl T {
    fn new(text: &str, start: f64, dur: f64, size: f64) -> T {
        let mut c = Clip::text(text, start, dur);
        if let Some(ts) = c.text.as_mut() {
            ts.size = Anim::Const(size);
            ts.font_family = "Segoe UI".into();
        }
        T(c)
    }
    fn st(&mut self) -> &mut TextStyle {
        self.0.text.as_mut().unwrap()
    }
    fn bold(mut self) -> T {
        self.st().bold = true;
        self
    }
    fn upper(mut self) -> T {
        self.st().uppercase = true;
        self
    }
    fn color(mut self, c: Color) -> T {
        self.st().color = Anim::Const(c);
        self
    }
    fn font(mut self, f: &str) -> T {
        self.st().font_family = f.into();
        self
    }
    fn pos(mut self, x: f64, y: f64) -> T {
        self.0.transform.x = Anim::Const(x);
        self.0.transform.y = Anim::Const(y);
        self
    }
    fn align(mut self, a: Align) -> T {
        self.st().align = a;
        self
    }
    fn stroke(mut self, w: f64, c: Color) -> T {
        self.st().stroke_width = w;
        self.st().stroke_color = c;
        self
    }
    fn shadow(mut self) -> T {
        let s = self.st();
        s.shadow.enabled = true;
        s.shadow.color = [0.0, 0.0, 0.0, 0.7];
        s.shadow.dx = 4.0;
        s.shadow.dy = 6.0;
        s.shadow.blur = 10.0;
        self
    }
    fn glow(mut self, c: Color, r: f64) -> T {
        let s = self.st();
        s.glow.enabled = true;
        s.glow.color = c;
        s.glow.radius = r;
        self
    }
    fn bg(mut self, c: Color, pad: f64, radius: f64) -> T {
        let s = self.st();
        s.background.enabled = true;
        s.background.color = c;
        s.background.padding = pad;
        s.background.radius = radius;
        self
    }
    fn gradient(mut self, c2: Color, angle: f64) -> T {
        let s = self.st();
        s.gradient.enabled = true;
        s.gradient.color2 = c2;
        s.gradient.angle = angle;
        self
    }
    fn tracking(mut self, v: f64) -> T {
        self.st().tracking = v;
        self
    }
    fn anim(mut self, ain: &str, din: f64, aout: &str, dout: f64) -> T {
        let s = self.st();
        s.anim_in = TextAnim { kind: ain.into(), duration: din };
        s.anim_out = TextAnim { kind: aout.into(), duration: dout };
        self
    }
    fn fx(mut self, e: Effect) -> T {
        self.0.effects.push(e);
        self
    }
    fn c(self) -> Clip {
        self.0
    }
}

/// A rectangle (solid + rectangular mask). Coordinates are normalized 0..1.
fn rect(start: f64, dur: f64, color: Color, cx: f64, cy: f64, w: f64, h: f64, round: f64) -> Clip {
    let mut c = Clip::solid(color, start, dur);
    c.name = "Forma".into();
    c.effects.push(fx("mask_rect", &[("center", v2(cx, cy)), ("size", v2(w, h)), ("roundness", n(round)), ("feather", n(0.0))]));
    c
}

/// Rectangle whose width grows from 0 (wipe-in), anchored on the left edge.
fn bar_in(start: f64, dur: f64, color: Color, left: f64, cy: f64, w: f64, h: f64, grow: f64) -> Clip {
    let mut c = Clip::solid(color, start, dur);
    c.name = "Barra".into();
    let mut size: Anim<[f64; 2]> = Anim::Const([0.0, h]);
    size.set_key(0.0, [0.0, h], Interp::EaseOut);
    size.set_key(grow, [w, h], Interp::EaseOut);
    let mut center: Anim<[f64; 2]> = Anim::Const([left, cy]);
    center.set_key(0.0, [left, cy], Interp::EaseOut);
    center.set_key(grow, [left + w / 2.0, cy], Interp::EaseOut);
    c.effects.push(fx("mask_rect", &[("center", Param::Vec2(center)), ("size", Param::Vec2(size)), ("feather", n(0.0))]));
    c.fade_out = 0.25;
    c
}

fn ellipse(start: f64, dur: f64, color: Color, cx: f64, cy: f64, w: f64, h: f64) -> Clip {
    let mut c = Clip::solid(color, start, dur);
    c.name = "Círculo".into();
    c.effects.push(fx("mask_ellipse", &[("center", v2(cx, cy)), ("size", v2(w, h)), ("feather", n(1.0))]));
    c
}

fn adjust(start: f64, dur: f64, name: &str, effects: Vec<Effect>) -> Clip {
    let mut c = Clip::adjustment(start, dur);
    c.name = name.into();
    c.effects = effects;
    c
}

fn field(key: &str, label: &str, default: &str) -> Field {
    Field { key: key.into(), label: label.into(), default: default.into() }
}

fn tpl(name: &str, cat: &str, desc: &str, dur: f64, fields: Vec<Field>, layers: Vec<Vec<Clip>>) -> Template {
    tpl_sized(name, cat, desc, W as u32, H as u32, dur, fields, layers)
}

#[allow(clippy::too_many_arguments)]
fn tpl_sized(name: &str, cat: &str, desc: &str, w: u32, h: u32, dur: f64, fields: Vec<Field>, layers: Vec<Vec<Clip>>) -> Template {
    Template { name: name.into(), category: cat.into(), description: desc.into(), width: w, height: h, duration: dur, fields, layers, author: "VenonSabio (Caio Nazareth)".into(), builtin: true, file: None }
}

pub fn builtin() -> Vec<Template> {
    let mut v = vec![];
    let _ = (W, BLACK);

    // ---------------------------------------------------------------- YouTube
    v.push(tpl(
        "Intro do canal",
        "YouTube",
        "Fundo escuro, nome do canal com pop, slogan subindo e brilho",
        5.0,
        vec![field("canal", "Nome do canal", "MEU CANAL"), field("slogan", "Slogan", "vídeos novos toda semana")],
        vec![
            vec![{
                let mut c = Clip::solid([0.04, 0.05, 0.09, 1.0], 0.0, 5.0);
                c.name = "Fundo".into();
                c.effects.push(fx("light_leaks", &[("intensity", n(0.35))]));
                c.fade_out = 0.4;
                c
            }],
            vec![bar_in(0.4, 4.6, RED, 0.3, 0.6, 0.4, 0.008, 0.5)],
            vec![T::new("{canal}", 0.2, 4.8, 150.0).bold().upper().pos(0.0, -40.0).color(WHITE).glow(RED, 30.0).shadow().anim("pop", 0.5, "fade", 0.4).c()],
            vec![T::new("{slogan}", 0.7, 4.3, 46.0).pos(0.0, 110.0).color([0.85, 0.85, 0.9, 1.0]).tracking(4.0).anim("slide_up", 0.5, "fade", 0.4).c()],
        ],
    ));
    v.push(tpl(
        "Outro / tela final",
        "YouTube",
        "Espaços para 2 vídeos recomendados + botão de inscrição (20 s, padrão do YouTube)",
        20.0,
        vec![field("chamada", "Chamada", "ASSISTA TAMBÉM"), field("canal", "Canal", "@meucanal")],
        vec![
            vec![{
                let mut c = Clip::solid([0.06, 0.06, 0.1, 1.0], 0.0, 20.0);
                c.name = "Fundo".into();
                c.effects.push(fx("vignette", &[("amount", n(0.5))]));
                c
            }],
            vec![rect(0.3, 19.7, [1.0, 1.0, 1.0, 0.12], 0.3, 0.5, 0.33, 0.33, 0.06)],
            vec![rect(0.5, 19.5, [1.0, 1.0, 1.0, 0.12], 0.7, 0.5, 0.33, 0.33, 0.06)],
            vec![T::new("{chamada}", 0.2, 19.8, 72.0).bold().pos(0.0, -400.0).color(WHITE).anim("slide_down", 0.4, "fade", 0.3).c()],
            vec![ellipse(0.8, 19.2, RED, 0.5, 0.86, 0.09, 0.16), T::new("{canal}", 0.9, 19.1, 40.0).pos(0.0, 440.0).color(WHITE).anim("fade", 0.4, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Botão Inscreva-se animado",
        "YouTube",
        "Botão vermelho que entra com pop e muda para INSCRITO",
        4.0,
        vec![field("antes", "Texto do botão", "INSCREVA-SE"), field("depois", "Depois do clique", "INSCRITO ✔")],
        vec![
            vec![rect(0.0, 2.0, RED, 0.5, 0.82, 0.22, 0.09, 0.4), rect(2.0, 2.0, [0.35, 0.35, 0.38, 1.0], 0.5, 0.82, 0.22, 0.09, 0.4)],
            vec![T::new("{antes}", 0.0, 2.0, 44.0).bold().pos(0.0, 345.0).color(WHITE).anim("pop", 0.35, "none", 0.1).c(), T::new("{depois}", 2.0, 2.0, 44.0).bold().pos(0.0, 345.0).color(WHITE).anim("pop", 0.25, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Gostei + Inscreva-se",
        "YouTube",
        "Duas pílulas lado a lado com ícones",
        4.0,
        vec![field("a", "Primeiro", "👍 GOSTEI"), field("b", "Segundo", "🔔 INSCREVA-SE")],
        vec![vec![
            T::new("{a}", 0.0, 4.0, 46.0).bold().pos(-230.0, 380.0).color(WHITE).bg([0.15, 0.15, 0.18, 0.9], 22.0, 40.0).anim("slide_up", 0.4, "fade", 0.3).c(),
        ], vec![
            T::new("{b}", 0.25, 3.75, 46.0).bold().pos(230.0, 380.0).color(WHITE).bg(RED, 22.0, 40.0).anim("slide_up", 0.4, "fade", 0.3).c(),
        ]],
    ));
    v.push(tpl(
        "Lower third moderno",
        "YouTube",
        "Barra vermelha que desliza + nome e cargo",
        6.0,
        vec![field("nome", "Nome", "Caio Nazareth"), field("cargo", "Descrição", "Criador do Amadeus Editor")],
        vec![
            vec![bar_in(0.0, 6.0, [0.08, 0.08, 0.1, 0.92], 0.05, 0.82, 0.36, 0.13, 0.45)],
            vec![bar_in(0.1, 5.9, RED, 0.05, 0.765, 0.012, 0.13, 0.2)],
            vec![T::new("{nome}", 0.35, 5.65, 54.0).bold().align(Align::Left).pos(-760.0, 325.0).color(WHITE).anim("slide_right", 0.4, "fade", 0.3).c()],
            vec![T::new("{cargo}", 0.5, 5.5, 32.0).align(Align::Left).pos(-760.0, 385.0).color([0.8, 0.8, 0.85, 1.0]).anim("slide_right", 0.4, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Thumbnail: texto gigante",
        "YouTube",
        "Composição de miniatura: título amarelo com contorno, faixa e destaque (exporte 1 quadro em PNG)",
        5.0,
        vec![field("titulo", "Título", "ISSO MUDOU TUDO"), field("faixa", "Faixa", "NOVO!")],
        vec![
            vec![adjust(0.0, 5.0, "Contraste da thumb", vec![fx("color_correct", &[("contrast", n(0.25)), ("saturation", n(0.35))]), fx("vignette", &[("amount", n(0.45))])])],
            vec![T::new("{titulo}", 0.0, 5.0, 150.0).bold().upper().pos(-380.0, 270.0).align(Align::Left).color(YELLOW).stroke(14.0, BLACK).shadow().c()],
            vec![T::new("{faixa}", 0.0, 5.0, 70.0).bold().pos(700.0, -420.0).color(WHITE).bg(RED, 20.0, 8.0).c()],
        ],
    ));

    // ---------------------------------------------------------------- Gaming
    v.push(tpl(
        "Impacto (shake + flash)",
        "Gaming",
        "Camada de ajuste: tremida, aberração cromática e flash branco no acerto",
        1.0,
        vec![],
        vec![
            vec![adjust(0.0, 1.0, "Impacto", vec![fx("camera_shake", &[("amplitude", n(28.0)), ("frequency", n(14.0)), ("rotation", n(2.0))]), fx("chromatic_aberration", &[]), fx("zoom_pulse", &[("amount", n(0.12)), ("bpm", n(60.0)), ("decay", n(8.0))])])],
            vec![{
                let mut c = Clip::solid(WHITE, 0.0, 0.25);
                c.name = "Flash".into();
                c.transform.opacity = Anim::Const(0.8);
                c.fade_out = 0.22;
                c
            }],
        ],
    ));
    v.push(tpl(
        "Contador de kills",
        "Gaming",
        "Texto de abate com pop e brilho, para montagens",
        2.0,
        vec![field("texto", "Texto", "DOUBLE KILL"), field("n", "Número", "x2")],
        vec![
            vec![T::new("{texto}", 0.0, 2.0, 96.0).bold().upper().font("Impact").pos(0.0, -260.0).color(WHITE).stroke(6.0, BLACK).glow(RED, 25.0).anim("pop", 0.25, "fade", 0.3).c()],
            vec![T::new("{n}", 0.1, 1.9, 140.0).bold().font("Impact").pos(0.0, -110.0).color(YELLOW).stroke(8.0, BLACK).anim("zoom", 0.25, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Velocity / zoom na batida",
        "Gaming",
        "Pulsos de zoom e brilho no ritmo (ajuste o BPM no efeito)",
        8.0,
        vec![],
        vec![vec![adjust(0.0, 8.0, "Velocity", vec![fx("zoom_pulse", &[("amount", n(0.1)), ("bpm", n(128.0))]), fx("directional_blur", &[]), fx("color_correct", &[("contrast", n(0.2)), ("saturation", n(0.25))])])]],
    ));
    v.push(tpl(
        "Highlight cinematográfico de jogo",
        "Gaming",
        "Barras pretas, look frio e título da jogada",
        6.0,
        vec![field("jogada", "Jogada", "CLUTCH 1v4")],
        vec![
            vec![adjust(0.0, 6.0, "Look", vec![fx("color_correct", &[("temperature", n(-0.2)), ("contrast", n(0.2))]), fx("letterbox", &[("aspect", n(2.39))]), fx("film_grain", &[("amount", n(0.04))])])],
            vec![T::new("{jogada}", 0.3, 5.7, 84.0).bold().upper().tracking(18.0).pos(0.0, 0.0).color(WHITE).anim("blur", 0.8, "fade", 0.6).c()],
        ],
    ));
    v.push(tpl(
        "Legenda gamer",
        "Gaming",
        "Texto grande, contorno grosso, palavra por palavra",
        3.0,
        vec![field("fala", "Frase", "NÃO ACREDITO NISSO")],
        vec![vec![T::new("{fala}", 0.0, 3.0, 88.0).bold().upper().font("Impact").pos(0.0, 330.0).color(WHITE).stroke(10.0, BLACK).anim("words", 0.8, "none", 0.1).c()]],
    ));

    // ---------------------------------------------------------------- Shorts (9:16)
    let sv = |name: &str, desc: &str, dur: f64, fields: Vec<Field>, layers: Vec<Vec<Clip>>| tpl_sized(name, "TikTok / Reels / Shorts", desc, 1080, 1920, dur, fields, layers);
    v.push(sv(
        "Gancho dos 3 primeiros segundos",
        "Título enorme no topo com fundo e pop — prende a atenção no início",
        3.0,
        vec![field("gancho", "Gancho", "VOCÊ NÃO VAI ACREDITAR")],
        vec![vec![T::new("{gancho}", 0.0, 3.0, 92.0).bold().upper().pos(0.0, -620.0).color(WHITE).bg(RED, 24.0, 18.0).anim("pop", 0.3, "fade", 0.25).c()]],
    ));
    v.push(sv(
        "Legenda dinâmica (estilo viral)",
        "Branco com contorno, palavra falada em amarelo",
        4.0,
        vec![field("frase", "Frase", "isso é o que ninguém te conta")],
        vec![vec![{
            let mut c = T::new("{frase}", 0.0, 4.0, 82.0).bold().upper().pos(0.0, 420.0).color(WHITE).stroke(9.0, BLACK).shadow().anim("pop", 0.2, "none", 0.1).c();
            if let Some(ts) = c.text.as_mut() {
                ts.box_width = 900.0;
            }
            c
        }]],
    ));
    v.push(sv(
        "Zoom cut",
        "Camada de ajuste com punch-in de 15% e leve tremida",
        1.5,
        vec![],
        vec![vec![{
            let mut c = adjust(0.0, 1.5, "Zoom cut", vec![fx("camera_shake", &[("amplitude", n(6.0)), ("frequency", n(8.0))])]);
            c.transform.scale = Anim::Const(1.15);
            c
        }]],
    ));
    v.push(sv(
        "Parte 1 / Parte 2",
        "Selo de série no canto para conteúdos divididos",
        5.0,
        vec![field("parte", "Texto", "PARTE 1")],
        vec![vec![T::new("{parte}", 0.0, 5.0, 60.0).bold().pos(330.0, -800.0).color(BLACK).bg(YELLOW, 18.0, 12.0).anim("slide_left", 0.3, "fade", 0.3).c()]],
    ));
    v.push(sv(
        "Storytelling: título + contexto",
        "Título no topo, contexto embaixo, fundo desfocado do próprio vídeo",
        6.0,
        vec![field("titulo", "Título", "A HISTÓRIA REAL"), field("contexto", "Contexto", "o que aconteceu em 1999")],
        vec![
            vec![adjust(0.0, 6.0, "Fundo", vec![fx("color_correct", &[("exposure", n(-0.4))])])],
            vec![T::new("{titulo}", 0.0, 6.0, 96.0).bold().upper().pos(0.0, -650.0).color(WHITE).stroke(6.0, BLACK).anim("slide_down", 0.4, "fade", 0.3).c()],
            vec![T::new("{contexto}", 0.3, 5.7, 54.0).pos(0.0, 700.0).color([0.95, 0.95, 0.95, 1.0]).bg([0.0, 0.0, 0.0, 0.6], 16.0, 10.0).anim("fade", 0.5, "fade", 0.3).c()],
        ],
    ));

    // ---------------------------------------------------------------- Cinematográfico
    v.push(tpl(
        "Letterbox 2.39:1 + film look",
        "Cinematográfico",
        "Barras de cinema, curva de filme, granulação e vinheta",
        10.0,
        vec![],
        vec![vec![adjust(0.0, 10.0, "Cinema", vec![fx("film_look", &[]), fx("film_grain", &[("amount", n(0.05))]), fx("vignette", &[("amount", n(0.35))]), fx("letterbox", &[("aspect", n(2.39))])])]],
    ));
    v.push(tpl(
        "Teal & orange",
        "Cinematográfico",
        "Grade de cor clássica de blockbuster",
        10.0,
        vec![],
        vec![vec![adjust(0.0, 10.0, "Teal & orange", vec![fx("color_balance", &[]), fx("color_correct", &[("contrast", n(0.15)), ("temperature", n(0.08)), ("saturation", n(0.1))])])]],
    ));
    v.push(tpl(
        "Título de cinema",
        "Cinematográfico",
        "Título espaçado que surge do desfoque, com subtítulo",
        6.0,
        vec![field("titulo", "Título", "AMADEUS"), field("sub", "Subtítulo", "uma história de VenonSabio")],
        vec![
            vec![T::new("{titulo}", 0.0, 6.0, 120.0).font("Georgia").tracking(40.0).upper().color([0.95, 0.92, 0.85, 1.0]).anim("blur", 1.5, "fade", 1.0).c()],
            vec![T::new("{sub}", 1.0, 5.0, 34.0).font("Georgia").italic_off().tracking(6.0).pos(0.0, 110.0).color([0.75, 0.72, 0.66, 1.0]).anim("fade", 1.0, "fade", 1.0).c()],
        ],
    ));
    v.push(tpl(
        "Transição de filme (queima de luz)",
        "Cinematográfico",
        "Vazamento de luz + flash suave para passar de uma cena a outra",
        1.2,
        vec![],
        vec![vec![adjust(0.0, 1.2, "Light leak", vec![fx("light_leaks", &[("intensity", n(0.9))]), fx("glow", &[("intensity", n(0.6))])])]],
    ));

    // ---------------------------------------------------------------- Marketing
    v.push(tpl(
        "Vitrine de produto",
        "Marketing",
        "Nome do produto, preço em destaque e chamada para ação",
        6.0,
        vec![field("produto", "Produto", "Fone Pro X"), field("preco", "Preço", "R$ 199"), field("cta", "Chamada", "COMPRE AGORA")],
        vec![
            vec![bar_in(0.0, 6.0, [0.05, 0.05, 0.07, 0.85], 0.55, 0.5, 0.42, 0.62, 0.4)],
            vec![T::new("{produto}", 0.3, 5.7, 84.0).bold().align(Align::Left).pos(170.0, -160.0).color(WHITE).anim("slide_left", 0.4, "fade", 0.3).c()],
            vec![T::new("{preco}", 0.6, 5.4, 120.0).bold().align(Align::Left).pos(170.0, 0.0).color(YELLOW).anim("pop", 0.35, "fade", 0.3).c()],
            vec![T::new("{cta}", 0.9, 5.1, 44.0).bold().align(Align::Left).pos(170.0, 160.0).color(WHITE).bg(RED, 20.0, 30.0).anim("slide_up", 0.35, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Faixa de promoção",
        "Marketing",
        "Faixa diagonal de desconto",
        5.0,
        vec![field("promo", "Texto", "-50% SÓ HOJE")],
        vec![
            vec![{
                let mut c = rect(0.0, 5.0, RED, 0.5, 0.5, 1.4, 0.14, 0.0);
                c.transform.rotation = Anim::Const(-8.0);
                c.fade_in = 0.2;
                c
            }],
            vec![{
                let mut c = T::new("{promo}", 0.1, 4.9, 96.0).bold().upper().color(WHITE).anim("zoom", 0.3, "fade", 0.3).c();
                c.transform.rotation = Anim::Const(-8.0);
                c
            }],
        ],
    ));
    v.push(tpl(
        "Anúncio: 3 benefícios",
        "Marketing",
        "Três frases que entram em sequência",
        7.0,
        vec![field("b1", "Benefício 1", "✔ Entrega grátis"), field("b2", "Benefício 2", "✔ 12x sem juros"), field("b3", "Benefício 3", "✔ Garantia de 1 ano")],
        vec![
            vec![T::new("{b1}", 0.3, 6.7, 64.0).bold().align(Align::Left).pos(-620.0, -140.0).color(WHITE).shadow().anim("slide_right", 0.35, "fade", 0.3).c()],
            vec![T::new("{b2}", 1.0, 6.0, 64.0).bold().align(Align::Left).pos(-620.0, 0.0).color(WHITE).shadow().anim("slide_right", 0.35, "fade", 0.3).c()],
            vec![T::new("{b3}", 1.7, 5.3, 64.0).bold().align(Align::Left).pos(-620.0, 140.0).color(WHITE).shadow().anim("slide_right", 0.35, "fade", 0.3).c()],
        ],
    ));

    // ---------------------------------------------------------------- Motion graphics
    v.push(tpl(
        "Tipografia animada",
        "Motion Graphics",
        "Três palavras que entram uma de cada vez com estilos diferentes",
        5.0,
        vec![field("p1", "Palavra 1", "CRIE"), field("p2", "Palavra 2", "EDITE"), field("p3", "Palavra 3", "PUBLIQUE")],
        vec![
            vec![T::new("{p1}", 0.0, 5.0, 130.0).bold().pos(0.0, -170.0).color(WHITE).anim("slide_left", 0.35, "fade", 0.3).c()],
            vec![T::new("{p2}", 0.5, 4.5, 130.0).bold().pos(0.0, 0.0).color(RED).anim("zoom", 0.35, "fade", 0.3).c()],
            vec![T::new("{p3}", 1.0, 4.0, 130.0).bold().pos(0.0, 170.0).gradient(CYAN, 0.0).color(WHITE).anim("bounce", 0.6, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Revelação de logo",
        "Motion Graphics",
        "Círculo que cresce, flash e nome da marca",
        4.0,
        vec![field("marca", "Marca", "AMADEUS")],
        vec![
            vec![{
                let mut c = Clip::solid(RED, 0.0, 4.0);
                c.name = "Círculo".into();
                let mut size: Anim<[f64; 2]> = Anim::Const([0.0, 0.0]);
                size.set_key(0.0, [0.0, 0.0], Interp::EaseOut);
                size.set_key(0.7, [0.3, 0.533], Interp::EaseOut);
                c.effects.push(fx("mask_ellipse", &[("center", v2(0.5, 0.5)), ("size", Param::Vec2(size)), ("feather", n(1.0))]));
                c.fade_out = 0.3;
                c
            }],
            vec![T::new("{marca}", 0.6, 3.4, 110.0).bold().tracking(12.0).color(WHITE).glow(WHITE, 20.0).anim("zoom", 0.4, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "HUD futurista",
        "Motion Graphics",
        "Cantos de mira, linhas e texto de status em ciano",
        6.0,
        vec![field("status", "Status", "ALVO DETECTADO"), field("dado", "Dado", "DIST 128m · ALT 42m")],
        vec![
            vec![
                rect(0.0, 6.0, CYAN, 0.2, 0.15, 0.06, 0.006, 0.0),
            ],
            vec![rect(0.0, 6.0, CYAN, 0.8, 0.85, 0.06, 0.006, 0.0)],
            vec![ellipse(0.0, 6.0, [0.2, 0.85, 1.0, 0.25], 0.5, 0.5, 0.18, 0.32)],
            vec![T::new("{status}", 0.2, 5.8, 40.0).bold().tracking(8.0).font("Consolas").pos(0.0, -250.0).color(CYAN).glow(CYAN, 12.0).anim("typewriter", 0.8, "fade", 0.3).c()],
            vec![T::new("{dado}", 0.6, 5.4, 30.0).font("Consolas").pos(0.0, 250.0).color(CYAN).anim("typewriter", 0.8, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Infográfico de barras",
        "Motion Graphics",
        "Três barras que crescem com rótulos (edite as larguras no Inspector)",
        6.0,
        vec![field("a", "Barra 1", "Brasil 72%"), field("b", "Barra 2", "Portugal 54%"), field("c", "Barra 3", "Outros 31%")],
        vec![
            vec![bar_in(0.0, 6.0, RED, 0.25, 0.38, 0.5, 0.07, 0.8)],
            vec![bar_in(0.2, 5.8, [0.95, 0.6, 0.2, 1.0], 0.25, 0.5, 0.38, 0.07, 0.8)],
            vec![bar_in(0.4, 5.6, CYAN, 0.25, 0.62, 0.22, 0.07, 0.8)],
            vec![
                T::new("{a}", 0.6, 5.4, 40.0).bold().align(Align::Right).pos(-520.0, -130.0).color(WHITE).anim("fade", 0.3, "fade", 0.3).c(),
            ],
            vec![T::new("{b}", 0.8, 5.2, 40.0).bold().align(Align::Right).pos(-520.0, 0.0).color(WHITE).anim("fade", 0.3, "fade", 0.3).c()],
            vec![T::new("{c}", 1.0, 5.0, 40.0).bold().align(Align::Right).pos(-520.0, 130.0).color(WHITE).anim("fade", 0.3, "fade", 0.3).c()],
        ],
    ));
    v.push(tpl(
        "Partículas de neve",
        "Motion Graphics",
        "Camada de partículas suaves sobre o vídeo",
        10.0,
        vec![],
        vec![vec![adjust(0.0, 10.0, "Neve", vec![fx("particles", &[("kind", txt("snow")), ("count", n(250.0))])])]],
    ));
    let _ = col;
    // drop empty placeholder clips used while laying out
    for t in &mut v {
        for l in &mut t.layers {
            l.retain(|c| c.duration > 0.0);
        }
        t.layers.retain(|l| !l.is_empty());
    }
    v
}

trait ItalicOff {
    fn italic_off(self) -> Self;
}
impl ItalicOff for T {
    fn italic_off(mut self) -> T {
        self.st().italic = false;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_valid_and_insert_cleanly() {
        let lib = builtin();
        assert!(lib.len() >= 25, "{} templates", lib.len());
        let cats: std::collections::BTreeSet<_> = lib.iter().map(|t| t.category.clone()).collect();
        for c in ["YouTube", "Gaming", "TikTok / Reels / Shorts", "Cinematográfico", "Marketing", "Motion Graphics"] {
            assert!(cats.contains(c), "missing category {c}");
        }
        for t in &lib {
            // every effect exists in the registry
            for c in t.layers.iter().flatten() {
                for e in &c.effects {
                    assert!(amadeus_render::effect_def(&e.kind).is_some(), "{}: unknown effect {}", t.name, e.kind);
                }
                assert!(c.end() <= t.duration + 1e-6, "{}: clip past the end", t.name);
            }
            // every {field} is declared
            for c in t.layers.iter().flatten() {
                if let Some(ts) = &c.text {
                    for f in ts.text.split('{').skip(1) {
                        let key = f.split('}').next().unwrap();
                        assert!(t.fields.iter().any(|x| x.key == key), "{}: undeclared field {key}", t.name);
                    }
                }
            }
            let mut p = Project::new("p", 1920, 1080, 30.0);
            let ids = t.insert(&mut p, &t.defaults(), 2.0);
            assert_eq!(ids.len(), t.layers.iter().map(|l| l.len()).sum::<usize>(), "{}", t.name);
            p.seq().check().unwrap();
            // no placeholder left
            for (_, c) in p.seq().all_clips() {
                if let Some(ts) = &c.text {
                    assert!(!ts.text.contains('{'), "{}: {}", t.name, ts.text);
                }
            }
            // renders without panicking
            let comp = amadeus_render::Compositor::new();
            let pool = amadeus_media::MediaPool::default();
            let img = comp.render(&p, &p.active_sequence.clone(), 2.0 + t.duration * 0.5, 160, 90, &pool);
            assert_eq!((img.width, img.height), (160, 90));
        }
    }

    #[test]
    fn scaling_follows_sequence_height() {
        let t = builtin().into_iter().find(|t| t.name == "Lower third moderno").unwrap();
        let layers = t.instantiate(&t.defaults(), 1280, 720, 0.0);
        let txt = layers.iter().flatten().find(|c| c.text.is_some()).unwrap();
        let size = txt.text.as_ref().unwrap().size.at(0.0);
        assert!((size - 54.0 * 720.0 / 1080.0).abs() < 1e-6);
        assert!((txt.transform.x.at(0.0) - (-760.0 * 720.0 / 1080.0)).abs() < 1e-6);
    }

    #[test]
    fn selection_roundtrip_through_file() {
        let t = builtin().into_iter().find(|t| t.name == "Tipografia animada").unwrap();
        let mut p = Project::new("p", 1920, 1080, 30.0);
        let ids = t.insert(&mut p, &t.defaults(), 3.0);
        let mine = Template::from_selection(&p, &ids, "Meu").unwrap();
        assert_eq!(mine.fields.len(), 3);
        assert!((mine.duration - 5.0).abs() < 1e-6);
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x.amtpl");
        mine.save(&f).unwrap();
        let back = Template::load(&f).unwrap();
        assert_eq!(back.layers, mine.layers);
        let mut p2 = Project::new("p2", 1080, 1920, 30.0);
        back.insert(&mut p2, &[("texto1".into(), "OLÁ".into())], 0.0);
        assert!(p2.seq().all_clips().any(|(_, c)| c.text.as_ref().map(|t| t.text == "OLÁ").unwrap_or(false)));
        p2.seq().check().unwrap();
    }
}
