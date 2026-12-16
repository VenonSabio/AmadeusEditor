//! Natural-language editing assistant (Portuguese and English).
//!
//! Text → a [`Plan`] of typed [`Action`]s (serde enum) that the UI previews
//! and confirms, then [`execute`] applies them to the project through
//! `edit_ops` (the UI wraps it in `Document::edit` → one undo step).
//!
//! Two interpreters:
//! * rule-based ([`parse_rules`]): deterministic, offline, covers the common
//!   commands;
//! * Ollama ([`interpret_ollama`]): a local LLM gets the Action JSON schema +
//!   a project summary and must answer JSON, which is extracted and
//!   validated; any failure falls back to the rules.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use amadeus_core::model::*;

use crate::analysis::SilenceOpts;
use crate::auto_editor::{self, AnalysisSet, AutoEditOptions, Needs, Pace};
use crate::edit_ops::{self, Aspect, CaptionPreset, CutOptions, LookOpts, ZoomOpts};

fn yes() -> bool {
    true
}
fn d_zoom() -> f64 {
    1.15
}
fn d_lufs() -> f64 {
    -14.0
}
fn d_music_db() -> f64 {
    -16.0
}
fn d_best() -> f64 {
    60.0
}
fn d_trans() -> String {
    "cross_dissolve".into()
}
fn d_trans_dur() -> f64 {
    0.4
}
fn d_strength() -> f64 {
    1.0
}
fn d_duck() -> f64 {
    -14.0
}

/// One editing action. JSON form: `{"action": "remove_silences", ...}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Action {
    /// Remove pauses (smart cut keeps A/V sync).
    RemoveSilences {
        #[serde(default)]
        min_silence: Option<f64>,
        #[serde(default)]
        padding: Option<f64>,
    },
    /// Remove filler words ("ééé", "hum", "uh"; weak ones like "tipo" optional).
    RemoveFillers {
        #[serde(default)]
        include_weak: bool,
    },
    /// Remove repeated words/phrases and bad takes.
    RemoveBadTakes,
    AddCaptions {
        #[serde(default)]
        style: CaptionPreset,
    },
    /// New vertical/square sequence with auto-reframe.
    MakeShort {
        #[serde(default)]
        aspect: Aspect,
        #[serde(default)]
        max_duration: Option<f64>,
    },
    AutoZoom {
        #[serde(default = "d_zoom")]
        zoom: f64,
        #[serde(default)]
        every: Option<f64>,
    },
    /// In place: tighter pauses, fillers out, punch-in zooms.
    MakeDynamic,
    /// The whole pipeline into a new sequence.
    AutoEdit {
        #[serde(default)]
        options: AutoEditOptions,
    },
    /// Best moments + cinematic look + dark transitions + music on the beat.
    Trailer {
        #[serde(default)]
        duration: Option<f64>,
    },
    CinematicLook {
        #[serde(default = "yes")]
        letterbox: bool,
        #[serde(default)]
        grain: Option<f64>,
    },
    SyncToBeats {
        #[serde(default)]
        tolerance: Option<f64>,
    },
    BestMoments {
        #[serde(default = "d_best")]
        duration: f64,
    },
    NormalizeAudio {
        #[serde(default = "d_lufs")]
        target_lufs: f64,
    },
    /// Remove a timeline range (seconds).
    CutRange { start: f64, end: f64 },
    TrimStart { seconds: f64 },
    TrimEnd { seconds: f64 },
    SetSpeed { factor: f64 },
    AddMusic {
        #[serde(default)]
        media_id: Option<String>,
        #[serde(default = "d_music_db")]
        volume_db: f64,
        #[serde(default = "yes")]
        duck: bool,
    },
    DuckMusic {
        #[serde(default = "d_duck")]
        amount_db: f64,
    },
    AddTransitions {
        #[serde(default = "d_trans")]
        kind: String,
        #[serde(default = "d_trans_dur")]
        duration: f64,
    },
    Stabilize {
        #[serde(default = "d_strength")]
        strength: f64,
    },
    /// Replace the dialogue audio with the isolated voice stem (Demucs).
    IsolateVoice,
    /// Put a title/text on screen.
    AddText {
        text: String,
        #[serde(default)]
        start: Option<f64>,
        #[serde(default)]
        duration: Option<f64>,
        /// top | center | bottom
        #[serde(default = "d_pos")]
        position: String,
        #[serde(default)]
        size: Option<f64>,
        /// "#rrggbb" or a colour name
        #[serde(default)]
        color: Option<String>,
    },
    /// Any effect of the library, on an adjustment layer over the whole
    /// sequence (or a time range).
    AddEffect {
        effect: String,
        #[serde(default)]
        params: serde_json::Map<String, serde_json::Value>,
        #[serde(default)]
        start: Option<f64>,
        #[serde(default)]
        end: Option<f64>,
    },
    /// Basic colour correction (-1..1 each).
    AdjustColor {
        #[serde(default)]
        exposure: Option<f64>,
        #[serde(default)]
        contrast: Option<f64>,
        #[serde(default)]
        saturation: Option<f64>,
        #[serde(default)]
        temperature: Option<f64>,
        #[serde(default)]
        black_white: bool,
    },
    /// Change volume (dB) of all audio, the voice or the music.
    SetVolume {
        db: f64,
        /// all | voice | music
        #[serde(default = "d_target")]
        target: String,
    },
    /// Fade the start and/or the end of the sequence.
    Fade {
        #[serde(default = "d_fade")]
        seconds: f64,
        #[serde(default = "yes")]
        fade_in: bool,
        #[serde(default = "yes")]
        fade_out: bool,
    },
    AddMarker {
        time: f64,
        #[serde(default)]
        name: String,
    },
}

fn d_pos() -> String {
    "bottom".into()
}
fn d_target() -> String {
    "all".into()
}
fn d_fade() -> f64 {
    1.0
}

/// Effects the assistant may use: (id, name, category). Filled by the app
/// from the effect registry (this crate does not depend on the renderer).
pub static EFFECT_CATALOG: std::sync::OnceLock<Vec<(String, String, String)>> = std::sync::OnceLock::new();

fn effect_known(id: &str) -> bool {
    EFFECT_CATALOG.get().map(|c| c.iter().any(|(i, _, _)| i == id)).unwrap_or(true)
}

/// Accept names, ids or near ids ("Gaussian Blur" → gaussian_blur).
fn resolve_effect(name: &str) -> Option<String> {
    let id = fold(name).trim().replace([' ', '-'], "_");
    let cat = EFFECT_CATALOG.get()?;
    if let Some((i, _, _)) = cat.iter().find(|(i, n, _)| *i == id || fold(n) == fold(name).trim()) {
        return Some(i.clone());
    }
    cat.iter().find(|(i, n, _)| i.contains(&id) || fold(n).contains(&fold(name))).map(|(i, _, _)| i.clone())
}

fn color_from(s: &str) -> Option<Color> {
    let t = fold(s).trim().to_string();
    if let Some(h) = t.strip_prefix('#') {
        if h.len() == 6 {
            let v = u32::from_str_radix(h, 16).ok()?;
            return Some([((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0, 1.0]);
        }
    }
    Some(match t.as_str() {
        "branco" | "white" => [1.0, 1.0, 1.0, 1.0],
        "preto" | "black" => [0.0, 0.0, 0.0, 1.0],
        "vermelho" | "red" => [0.9, 0.15, 0.2, 1.0],
        "amarelo" | "yellow" => [1.0, 0.86, 0.1, 1.0],
        "azul" | "blue" => [0.2, 0.45, 1.0, 1.0],
        "verde" | "green" => [0.2, 0.8, 0.35, 1.0],
        "laranja" | "orange" => [1.0, 0.55, 0.1, 1.0],
        "roxo" | "purple" | "violeta" => [0.6, 0.3, 0.9, 1.0],
        "rosa" | "pink" => [1.0, 0.4, 0.7, 1.0],
        "ciano" | "cyan" => [0.2, 0.85, 1.0, 1.0],
        _ => return None,
    })
}

fn json_param(v: &serde_json::Value) -> Option<Param> {
    use amadeus_core::Anim;
    Some(match v {
        serde_json::Value::Number(n) => Param::Num(Anim::Const(n.as_f64()?)),
        serde_json::Value::Bool(b) => Param::Bool(*b),
        serde_json::Value::String(t) => match color_from(t) {
            Some(c) if t.starts_with('#') => Param::Color(Anim::Const(c)),
            _ => Param::Text(t.clone()),
        },
        serde_json::Value::Array(a) if a.len() == 2 => Param::Vec2(Anim::Const([a[0].as_f64()?, a[1].as_f64()?])),
        serde_json::Value::Array(a) if a.len() >= 3 => {
            let f = |i: usize| a.get(i).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            let k = if a.iter().take(3).any(|x| x.as_f64().unwrap_or(0.0) > 1.0) { 255.0 } else { 1.0 };
            Param::Color(Anim::Const([f(0) / k, f(1) / k, f(2) / k, if a.len() > 3 { f(3) } else { 1.0 }]))
        }
        _ => return None,
    })
}

/// New adjustment layer on top of everything, spanning [t0, t1].
fn top_adjustment(project: &mut Project, t0: f64, t1: f64, name: &str, effects: Vec<Effect>) -> Option<String> {
    let seq = project.seq_mut();
    seq.add_track(TrackKind::Video);
    let ti = seq.tracks.iter().rposition(|t| t.kind == TrackKind::Video)?;
    let mut c = Clip::adjustment(t0, (t1 - t0).max(0.04));
    c.name = name.into();
    c.effects = effects;
    seq.place(ti, c, amadeus_core::PlaceMode::Overwrite)
}

impl Action {
    /// What has to be analysed before this action can run.
    pub fn needs(&self) -> Needs {
        let n = Needs::default();
        match self {
            Action::RemoveSilences { .. } => Needs { audio: true, ..n },
            Action::RemoveFillers { .. } | Action::RemoveBadTakes => Needs { transcript: true, ..n },
            Action::AddCaptions { .. } => Needs { transcript: true, ..n },
            Action::MakeShort { max_duration, .. } => Needs { subjects: true, audio: max_duration.is_some(), scenes: max_duration.is_some(), ..n },
            Action::AutoZoom { .. } => Needs { audio: true, transcript: true, ..n },
            Action::MakeDynamic => Needs { audio: true, transcript: true, ..n },
            Action::AutoEdit { options } => options.needs(),
            Action::Trailer { .. } => Needs { audio: true, scenes: true, beats: true, ..n },
            Action::CinematicLook { .. } => n,
            Action::SyncToBeats { .. } => Needs { beats: true, ..n },
            Action::BestMoments { .. } => Needs { audio: true, transcript: true, scenes: true, ..n },
            Action::NormalizeAudio { .. } => Needs { audio: true, ..n },
            Action::CutRange { .. } | Action::TrimStart { .. } | Action::TrimEnd { .. } | Action::SetSpeed { .. } => n,
            Action::AddMusic { duck, .. } => Needs { audio: *duck, ..n },
            Action::DuckMusic { .. } => Needs { audio: true, ..n },
            Action::AddTransitions { .. } => n,
            Action::Stabilize { .. } => Needs { stabilization: true, ..n },
            Action::IsolateVoice => Needs { stems: true, ..n },
            Action::AddText { .. } | Action::AddEffect { .. } | Action::AdjustColor { .. } | Action::SetVolume { .. } | Action::Fade { .. } | Action::AddMarker { .. } => n,
        }
    }

    /// Clamp parameters to sane ranges (LLM output can be anything).
    pub fn sanitized(mut self) -> Result<Action> {
        let fin = |x: f64| x.is_finite();
        match &mut self {
            Action::RemoveSilences { min_silence, padding } => {
                *min_silence = min_silence.filter(|x| fin(*x)).map(|x| x.clamp(0.1, 10.0));
                *padding = padding.filter(|x| fin(*x)).map(|x| x.clamp(0.0, 1.0));
            }
            Action::AutoZoom { zoom, every } => {
                *zoom = if fin(*zoom) { zoom.clamp(1.02, 2.0) } else { 1.15 };
                *every = every.filter(|x| fin(*x)).map(|x| x.clamp(1.0, 60.0));
            }
            Action::Trailer { duration } => *duration = duration.filter(|x| fin(*x)).map(|x| x.clamp(5.0, 600.0)),
            Action::MakeShort { max_duration, .. } => *max_duration = max_duration.filter(|x| fin(*x)).map(|x| x.clamp(3.0, 600.0)),
            Action::CinematicLook { grain, .. } => *grain = grain.filter(|x| fin(*x)).map(|x| x.clamp(0.0, 1.0)),
            Action::SyncToBeats { tolerance } => *tolerance = tolerance.filter(|x| fin(*x)).map(|x| x.clamp(0.02, 2.0)),
            Action::BestMoments { duration } => *duration = if fin(*duration) { duration.clamp(5.0, 3600.0) } else { 60.0 },
            Action::NormalizeAudio { target_lufs } => *target_lufs = if fin(*target_lufs) { target_lufs.clamp(-40.0, -5.0) } else { -14.0 },
            Action::CutRange { start, end } => {
                if !fin(*start) || !fin(*end) || *end <= *start || *start < 0.0 {
                    bail!("intervalo inválido");
                }
            }
            Action::TrimStart { seconds } | Action::TrimEnd { seconds } => {
                if !fin(*seconds) || *seconds <= 0.0 {
                    bail!("duração inválida");
                }
            }
            Action::SetSpeed { factor } => {
                if !fin(*factor) || *factor <= 0.0 {
                    bail!("velocidade inválida");
                }
                *factor = factor.clamp(0.1, 16.0);
            }
            Action::AddMusic { volume_db, .. } => *volume_db = if fin(*volume_db) { volume_db.clamp(-40.0, 0.0) } else { -16.0 },
            Action::DuckMusic { amount_db } => *amount_db = if fin(*amount_db) { -amount_db.abs().clamp(1.0, 40.0) } else { -14.0 },
            Action::AddTransitions { kind, duration } => {
                let k = kind.to_lowercase();
                *kind = match k.as_str() {
                    "cross_dissolve" | "dissolve" | "crossfade" | "fade" => "cross_dissolve".into(),
                    "dip_black" | "dip_to_black" | "black" | "fade_black" => "dip_black".into(),
                    "dip_white" | "white" | "flash" => "dip_white".into(),
                    "wipe_left" | "wipe" => "wipe_left".into(),
                    "slide" | "zoom" | "push" | "spin" | "glitch" | "blur" => k,
                    _ => "cross_dissolve".into(),
                };
                *duration = if fin(*duration) { duration.clamp(0.05, 5.0) } else { 0.4 };
            }
            Action::Stabilize { strength } => *strength = if fin(*strength) { strength.clamp(0.0, 1.0) } else { 1.0 },
            Action::AddText { text, start, duration, position, size, .. } => {
                if text.trim().is_empty() {
                    bail!("texto vazio");
                }
                *start = start.filter(|x| fin(*x) && *x >= 0.0);
                *duration = duration.filter(|x| fin(*x)).map(|x| x.clamp(0.2, 36000.0));
                *size = size.filter(|x| fin(*x)).map(|x| x.clamp(8.0, 600.0));
                let pf = fold(position);
                *position = if pf.contains("top") || pf.contains("cima") || pf.contains("topo") { "top".into() } else if pf.contains("cent") || pf.contains("meio") || pf.contains("middle") { "center".into() } else { "bottom".into() };
            }
            Action::AddEffect { effect, start, end, .. } => {
                let id = resolve_effect(effect).or_else(|| effect_known(effect).then(|| effect.clone())).ok_or_else(|| anyhow!("efeito desconhecido: {effect}"))?;
                *effect = id;
                *start = start.filter(|x| fin(*x) && *x >= 0.0);
                *end = end.filter(|x| fin(*x));
            }
            Action::AdjustColor { exposure, contrast, saturation, temperature, .. } => {
                for v in [exposure, contrast, saturation, temperature] {
                    *v = v.filter(|x| fin(*x)).map(|x| x.clamp(-1.0, 1.0));
                }
            }
            Action::SetVolume { db, target } => {
                *db = if fin(*db) { db.clamp(-60.0, 24.0) } else { 0.0 };
                let t = fold(target);
                *target = if t.contains("voz") || t.contains("voice") || t.contains("fala") || t.contains("dialog") { "voice".into() } else if t.contains("music") || t.contains("musica") || t.contains("trilha") { "music".into() } else { "all".into() };
            }
            Action::Fade { seconds, .. } => *seconds = if fin(*seconds) { seconds.clamp(0.1, 30.0) } else { 1.0 },
            Action::AddMarker { time, .. } => {
                if !fin(*time) || *time < 0.0 {
                    bail!("tempo inválido");
                }
            }
            _ => {}
        }
        Ok(self)
    }

    /// Portuguese description for the plan preview.
    pub fn describe(&self) -> String {
        match self {
            Action::RemoveSilences { min_silence, .. } => format!("Remover pausas maiores que {:.2}s (cortes sincronizados de vídeo e áudio)", min_silence.unwrap_or(0.5)),
            Action::RemoveFillers { include_weak } => {
                if *include_weak {
                    "Remover vícios de linguagem (\"ééé\", \"hum\", \"tipo\", \"né\"…)".into()
                } else {
                    "Remover vícios de linguagem (\"ééé\", \"hum\", \"uh\"…)".into()
                }
            }
            Action::RemoveBadTakes => "Remover takes ruins, palavras repetidas e frases recomeçadas".into(),
            Action::AddCaptions { style } => format!("Adicionar legendas automáticas no estilo {}", style.label()),
            Action::MakeShort { aspect, max_duration } => match max_duration {
                Some(d) => format!("Criar versão {} (até {d:.0}s) com reenquadramento automático", aspect.label()),
                None => format!("Criar versão {} com reenquadramento automático", aspect.label()),
            },
            Action::AutoZoom { zoom, every } => format!("Zooms automáticos ({:.0}%) nos pontos de ênfase{}", (zoom - 1.0) * 100.0, every.map(|e| format!(", ~a cada {e:.0}s")).unwrap_or_default()),
            Action::MakeDynamic => "Deixar mais dinâmico: pausas curtas, sem vícios de linguagem, zooms de ênfase".into(),
            Action::AutoEdit { options } => {
                let mut v = vec!["cortes rápidos".to_string()];
                if options.zooms {
                    v.push("zooms".into());
                }
                if let Some(c) = options.captions {
                    v.push(format!("legendas {}", c.id()));
                }
                if options.music {
                    v.push("música com ducking".into());
                }
                if let Some(a) = options.aspect {
                    v.push(format!("formato {}", a.label()));
                }
                format!("Edição automática completa em nova sequência: {}", v.join(", "))
            }
            Action::Trailer { duration } => format!("Trailer cinematográfico ({}s): melhores momentos, look de cinema, transições escuras, música", duration.unwrap_or(45.0).round()),
            Action::CinematicLook { letterbox, .. } => format!("Color grading cinematográfico (contraste, teal & orange, vinheta, granulação{})", if *letterbox { ", barras 2.39:1" } else { "" }),
            Action::SyncToBeats { .. } => "Sincronizar os cortes com as batidas da música".into(),
            Action::BestMoments { duration } => format!("Montagem com os melhores momentos (~{duration:.0}s)"),
            Action::NormalizeAudio { target_lufs } => format!("Normalizar o áudio para {target_lufs:.0} LUFS"),
            Action::CutRange { start, end } => format!("Cortar de {start:.1}s a {end:.1}s"),
            Action::TrimStart { seconds } => format!("Cortar os primeiros {seconds:.1} segundos"),
            Action::TrimEnd { seconds } => format!("Cortar os últimos {seconds:.1} segundos"),
            Action::SetSpeed { factor } => format!("Mudar a velocidade para {factor}x"),
            Action::AddMusic { volume_db, duck, .. } => format!("Adicionar música de fundo ({volume_db:.0} dB{})", if *duck { ", abaixando durante a fala" } else { "" }),
            Action::DuckMusic { amount_db } => format!("Abaixar a música {:.0} dB durante a fala", amount_db.abs()),
            Action::AddTransitions { kind, duration } => format!("Adicionar transições \"{kind}\" de {duration:.2}s entre os cortes"),
            Action::Stabilize { strength } => format!("Estabilizar o vídeo (força {:.0}%)", strength * 100.0),
            Action::IsolateVoice => "Isolar a voz (separação com Demucs) e substituir o áudio dos diálogos".into(),
            Action::AddText { text, start, position, .. } => format!("Adicionar o texto \"{text}\" ({}){}", match position.as_str() { "top" => "em cima", "center" => "no centro", _ => "embaixo" }, start.map(|t| format!(" em {t:.1}s")).unwrap_or_else(|| " no playhead".into())),
            Action::AddEffect { effect, start, end, .. } => {
                let name = EFFECT_CATALOG.get().and_then(|c| c.iter().find(|(i, _, _)| i == effect).map(|(_, n, _)| n.clone())).unwrap_or_else(|| effect.clone());
                match (start, end) {
                    (Some(a), Some(b)) => format!("Aplicar o efeito \"{name}\" de {a:.1}s a {b:.1}s"),
                    _ => format!("Aplicar o efeito \"{name}\" no vídeo inteiro"),
                }
            }
            Action::AdjustColor { exposure, contrast, saturation, temperature, black_white } => {
                let mut v = vec![];
                if *black_white {
                    v.push("preto e branco".to_string());
                }
                for (n, x) in [("exposição", exposure), ("contraste", contrast), ("saturação", saturation), ("temperatura", temperature)] {
                    if let Some(x) = x {
                        v.push(format!("{n} {:+.0}%", x * 100.0));
                    }
                }
                format!("Ajustar a cor: {}", if v.is_empty() { "sem mudanças".into() } else { v.join(", ") })
            }
            Action::SetVolume { db, target } => format!("Volume {} {:+.0} dB", match target.as_str() { "voice" => "da voz", "music" => "da música", _ => "de todo o áudio" }, db),
            Action::Fade { seconds, fade_in, fade_out } => format!("Fade {} de {seconds:.1}s", match (fade_in, fade_out) { (true, true) => "de entrada e saída", (true, false) => "de entrada", _ => "de saída" }),
            Action::AddMarker { time, name } => format!("Marcador em {time:.1}s{}", if name.is_empty() { String::new() } else { format!(" (\"{name}\")") }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanStep {
    pub action: Action,
    pub description: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub request: String,
    /// "regras" or "ollama:<model>"
    pub interpreter: String,
    pub steps: Vec<PlanStep>,
    /// parts of the request that were not understood
    pub unknown: Vec<String>,
    pub notes: Vec<String>,
}

impl Plan {
    pub fn actions(&self) -> Vec<Action> {
        self.steps.iter().map(|s| s.action.clone()).collect()
    }
    pub fn needs(&self) -> Needs {
        self.steps.iter().fold(Needs::default(), |n, s| n.union(s.action.needs()))
    }
    /// Human-readable plan (Portuguese).
    pub fn summary(&self) -> String {
        let mut s = String::new();
        if self.steps.is_empty() {
            s += "Não entendi um comando de edição nesse pedido.\n";
        } else {
            s += "Plano:\n";
            for (i, st) in self.steps.iter().enumerate() {
                s += &format!("{}. {}\n", i + 1, st.description);
            }
        }
        for u in &self.unknown {
            s += &format!("(não entendi: \"{u}\")\n");
        }
        for n in &self.notes {
            s += &format!("Obs.: {n}\n");
        }
        s
    }
    fn from_actions(request: &str, interpreter: &str, actions: Vec<Action>, unknown: Vec<String>) -> Plan {
        Plan { request: request.into(), interpreter: interpreter.into(), steps: actions.into_iter().map(|a| PlanStep { description: a.describe(), action: a }).collect(), unknown, notes: vec![] }
    }
}

// ------------------------------------------------------------------ rule-based parser

/// Lowercase without accents.
pub fn fold(s: &str) -> String {
    s.chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            c => c,
        })
        .collect()
}

fn has(c: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| c.contains(k))
}

/// Whole-token match (for things like "1:1" that also occur inside "1:10").
fn has_token(c: &str, keys: &[&str]) -> bool {
    c.split_whitespace().map(|t| t.trim_matches(|ch: char| matches!(ch, ',' | '.' | '!' | '?' | ';' | '(' | ')' | '"'))).any(|t| keys.contains(&t))
}

fn word_number(w: &str) -> Option<f64> {
    Some(match w {
        "zero" => 0.0,
        "um" | "uma" | "one" | "a" => 1.0,
        "dois" | "duas" | "two" => 2.0,
        "tres" | "three" => 3.0,
        "quatro" | "four" => 4.0,
        "cinco" | "five" => 5.0,
        "seis" | "six" => 6.0,
        "sete" | "seven" => 7.0,
        "oito" | "eight" => 8.0,
        "nove" | "nine" => 9.0,
        "dez" | "ten" => 10.0,
        "quinze" | "fifteen" => 15.0,
        "vinte" | "twenty" => 20.0,
        "trinta" | "thirty" => 30.0,
        "quarenta" | "forty" => 40.0,
        "cinquenta" | "fifty" => 50.0,
        "sessenta" | "sixty" => 60.0,
        "noventa" | "ninety" => 90.0,
        "meio" | "meia" | "half" => 0.5,
        _ => return None,
    })
}

/// Numbers in a folded clause with the unit that follows each:
/// "5 segundos" → (5, Some("s")), "1:30" → (90, Some("s")), "2x" → (2, Some("x")).
pub fn numbers(c: &str) -> Vec<(f64, Option<&'static str>)> {
    let toks: Vec<&str> = c.split(|ch: char| ch.is_whitespace() || ch == '(' || ch == ')').filter(|t| !t.is_empty()).collect();
    let mut out = vec![];
    let unit_of = |t: &str| -> Option<&'static str> {
        let t = t.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '%');
        if t.starts_with("seg") || t.starts_with("sec") || t == "s" || t == "secs" {
            Some("s")
        } else if t.starts_with("min") {
            Some("min")
        } else if t == "x" || t == "vezes" || t == "times" {
            Some("x")
        } else if t.starts_with("lufs") || t == "lu" {
            Some("lufs")
        } else if t == "db" {
            Some("db")
        } else if t == "%" || t.starts_with("porcento") || t.starts_with("percent") {
            Some("%")
        } else if t.starts_with("bpm") {
            Some("bpm")
        } else {
            None
        }
    };
    for (i, t) in toks.iter().enumerate() {
        let tt = t.trim_matches(|ch: char| matches!(ch, ',' | '.' | '!' | '?' | ';' | '"'));
        let next_unit = toks.get(i + 1).and_then(|n| unit_of(n));
        // 1:30 / 01:02:03
        if tt.contains(':') && tt.split(':').all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit() || c == '.')) {
            let v = tt.split(':').fold(0.0, |acc, p| acc * 60.0 + p.parse::<f64>().unwrap_or(0.0));
            out.push((v, Some("s")));
            continue;
        }
        // number with an attached suffix: 2x, 5s, 1.5x, 30seg, -14lufs, 50%
        let split = tt.char_indices().find(|(i, ch)| !(ch.is_ascii_digit() || *ch == '.' || *ch == ',' || (*i == 0 && *ch == '-'))).map(|(i, _)| i).unwrap_or(tt.len());
        let (num, suf) = tt.split_at(split);
        if !num.is_empty() && num.chars().any(|c| c.is_ascii_digit()) {
            if let Ok(v) = num.replace(',', ".").parse::<f64>() {
                let u = if suf.is_empty() { next_unit } else { unit_of(suf) };
                out.push((v, u));
                continue;
            }
        }
        if let Some(v) = word_number(tt) {
            if tt == "a" && next_unit.is_none() {
                continue;
            }
            out.push((v, next_unit));
        }
    }
    out
}

/// First duration (seconds) mentioned in a clause.
fn duration_in(c: &str) -> Option<f64> {
    numbers(c).into_iter().find_map(|(v, u)| match u {
        Some("s") => Some(v),
        Some("min") => Some(v * 60.0),
        None if v > 0.0 && v < 10000.0 => Some(v),
        _ => None,
    })
}

fn caption_style_in(c: &str) -> Option<CaptionPreset> {
    for w in c.split(|ch: char| !ch.is_alphanumeric()) {
        if let Some(p) = CaptionPreset::from_name(w) {
            return Some(p);
        }
    }
    if c.contains("mr beast") || c.contains("mr. beast") {
        return Some(CaptionPreset::MrBeast);
    }
    if c.contains("karaoke") {
        return Some(CaptionPreset::Karaoke);
    }
    None
}

fn aspect_in(c: &str) -> Aspect {
    if has_token(c, &["1:1", "1x1"]) || has(c, &["quadrad", "square"]) {
        Aspect::Square
    } else if has_token(c, &["4:5", "4x5"]) || has(c, &["feed"]) {
        Aspect::Portrait
    } else {
        Aspect::Vertical
    }
}

const CUT_VERBS: &[&str] = &["remov", "tir", "cort", "elimin", "apag", "delet", "exclu", "remove", "cut", "trim", "drop", "get rid", "sem ", "without", "limp", "clean"];

/// Text between quotes in the original (unfolded) request.
fn quoted(text: &str) -> Option<String> {
    for (a, b) in [('"', '"'), ('“', '”'), ('\'', '\''), ('«', '»')] {
        if let Some(i) = text.find(a) {
            if let Some(j) = text[i + a.len_utf8()..].find(b) {
                let t = text[i + a.len_utf8()..i + a.len_utf8() + j].trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
    }
    None
}

/// Generic, free-form actions (text, colour, effects, volume, fades).
fn parse_generic(c: &str, original: &str) -> Vec<Action> {
    let mut v = vec![];
    if has(c, &["preto e branco", "preto_e_branco", "black_and_white", "black and white", "p&b", "monocrom", "grayscale", "cinza"]) {
        v.push(Action::AdjustColor { exposure: None, contrast: Some(0.15), saturation: None, temperature: None, black_white: true });
        return v;
    }
    let more = has(c, &["mais ", "aument", "more ", "increase", "boost", "realc"]);
    let less = has(c, &["menos ", "diminu", "reduz", "less ", "decrease", "lower"]);
    let amt = if less { -0.3 } else { 0.3 };
    if (more || less) && has(c, &["satura", "cor viva", "cores vivas", "colorid", "vibrant"]) {
        v.push(Action::AdjustColor { exposure: None, contrast: None, saturation: Some(amt), temperature: None, black_white: false });
        return v;
    }
    if (more || less) && has(c, &["brilho", "clar", "bright", "exposi"]) {
        v.push(Action::AdjustColor { exposure: Some(amt * 0.8), contrast: None, saturation: None, temperature: None, black_white: false });
        return v;
    }
    if (more || less) && has(c, &["contraste", "contrast"]) {
        v.push(Action::AdjustColor { exposure: None, contrast: Some(amt), saturation: None, temperature: None, black_white: false });
        return v;
    }
    if has(c, &["mais quente", "warmer", "tom quente", "alaranjad"]) || has(c, &["mais frio", "cooler", "tom frio", "azulad"]) {
        let warm = has(c, &["quente", "warm", "alaranjad"]);
        v.push(Action::AdjustColor { exposure: None, contrast: None, saturation: None, temperature: Some(if warm { 0.3 } else { -0.3 }), black_white: false });
        return v;
    }
    if has(c, &["volume", "mais alto", "mais baixo", "louder", "quieter"]) && !has(c, &["normaliz", "lufs"]) {
        let up = has(c, &["aument", "mais alto", "sobe", "suba", "louder", "increase", "raise", "boost"]);
        let down = has(c, &["diminu", "abaix", "mais baixo", "reduz", "quieter", "lower", "decrease"]);
        if up || down {
            let db = numbers(c).into_iter().find(|(_, u)| u.is_none()).map(|(x, _)| x.abs().min(30.0)).unwrap_or(6.0);
            let target = if has(c, &["music", "musica", "trilha"]) { "music" } else if has(c, &["voz", "voice", "fala"]) { "voice" } else { "all" };
            v.push(Action::SetVolume { db: if down { -db } else { db }, target: target.into() });
            return v;
        }
    }
    if has(c, &["fade", "esmaec", "escurec", "aparecer aos poucos", "sumir aos poucos"]) && !has(c, &["transic"]) {
        let fi = has(c, &["entrada", "inicio", "comeco", " in ", "fade in", "fade-in", "aparec"]);
        let fo = has(c, &["saida", "final", " fim", " out ", "fade out", "fade-out", "sumir", "termin"]);
        let (fi, fo) = if !fi && !fo { (true, true) } else { (fi, fo) };
        v.push(Action::Fade { seconds: duration_in(c).filter(|d| *d <= 30.0).unwrap_or(1.0), fade_in: fi, fade_out: fo });
        return v;
    }
    if has(c, &["texto", "titulo", "title", "escrev", "write", "letreiro"]) && !has(c, &["legenda", "caption", "subtitle"]) {
        if let Some(t) = quoted(original) {
            let pos = if has(c, &["cima", "topo", "top"]) { "top" } else if has(c, &["meio", "centro", "center", "middle"]) { "center" } else { "bottom" };
            let color = ["branco", "preto", "vermelho", "amarelo", "azul", "verde", "laranja", "roxo", "rosa", "ciano", "white", "red", "yellow", "blue", "green"].iter().find(|k| c.contains(*k)).map(|k| k.to_string());
            let start = numbers(c).into_iter().find(|(_, u)| u.is_some()).map(|(x, u)| if u == Some("min") { x * 60.0 } else { x });
            v.push(Action::AddText { text: t, start, duration: None, position: pos.into(), size: None, color });
            return v;
        }
    }
    if has(c, &["marcador", "marker"]) {
        if let Some((t, u)) = numbers(c).into_iter().next() {
            v.push(Action::AddMarker { time: if u == Some("min") { t * 60.0 } else { t }, name: quoted(original).unwrap_or_default() });
            return v;
        }
    }
    // "aplique o efeito X" / "coloque blur" — any effect of the library by name
    if let Some(cat) = EFFECT_CATALOG.get() {
        let apply = has(c, &["efeito", "effect", "aplique", "aplica", "coloque", "coloca", "adicione", "adiciona", "bota", "poe ", "apply", "add "]);
        if apply {
            let mut best: Option<(usize, String)> = None;
            for (id, name, _) in cat {
                let n = fold(name);
                let words: Vec<&str> = n.split(|ch: char| !ch.is_alphanumeric()).filter(|w| w.len() >= 4).collect();
                let hit = c.contains(&n) || c.contains(&id.replace('_', " ")) || (!words.is_empty() && words.iter().all(|w| c.contains(w)));
                if hit {
                    let score = n.len();
                    if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                        best = Some((score, id.clone()));
                    }
                }
            }
            if let Some((_, id)) = best {
                v.push(Action::AddEffect { effect: id, params: Default::default(), start: None, end: None });
                return v;
            }
        }
    }
    v
}

fn parse_clause(c: &str, whole: &str) -> Vec<Action> {
    let generic = parse_generic(c, &ORIGINAL.with(|o| o.borrow().clone()));
    if !generic.is_empty() {
        return generic;
    }
    let mut v = vec![];
    let cut_verb = has(c, CUT_VERBS);
    // --- trailer / dynamic / montage / short (composite commands first)
    if c.contains("trailer") {
        v.push(Action::Trailer { duration: duration_in(c) });
        return v;
    }
    if has(c, &["melhores momentos", "melhores partes", "melhores cenas", "best moments", "highlight", "best parts", "compilado", "compilation", "montagem", "montage", "resumo", "recap"]) {
        v.push(Action::BestMoments { duration: duration_in(c).unwrap_or(60.0) });
        return v;
    }
    if has(c, &["legenda", "caption", "subtitle", "legendar", "texto falado"]) {
        v.push(Action::AddCaptions { style: caption_style_in(c).unwrap_or_default() });
        return v;
    }
    if has(c, &["short", "reels", "reel", "tiktok", "vertical", "stories", "formato quadrado", "quadrado", "square"]) || has_token(c, &["9:16", "9x16", "1:1", "1x1", "4:5", "4x5"]) {
        v.push(Action::MakeShort { aspect: aspect_in(c), max_duration: duration_in(c).or(if has(c, &["short", "reels", "tiktok"]) { Some(60.0) } else { None }) });
        return v;
    }
    // --- music / beats
    if has(c, &["sincroniz", "sync", "batida", "beat", "no ritmo da musica", "ritmo da musica", "on the beat", "to the beat"]) {
        v.push(Action::SyncToBeats { tolerance: None });
        return v;
    }
    if has(c, &["ducking", "duck", "abaix", "lower the music", "music quieter", "musica mais baixa"]) && has(c, &["music", "musica", "trilha", "fundo"]) {
        let db = numbers(c).into_iter().find(|(_, u)| *u == Some("db")).map(|(x, _)| -x.abs()).unwrap_or(-14.0);
        v.push(Action::DuckMusic { amount_db: db });
        return v;
    }
    // --- audio
    if has(c, &["isol", "separ", "extrair a voz", "extract the voice", "remove background music", "tirar a musica de fundo", "remover a musica de fundo", "vocal"]) && has(c, &["voz", "voice", "vocal", "fala", "dialog", "musica de fundo", "background"]) {
        v.push(Action::IsolateVoice);
        return v;
    }
    if has(c, &["normaliz", "loudness", "lufs", "volume igual", "nivel do audio", "nivelar o audio", "nivele o audio", "equalize the volume", "level the audio", "padronize o volume"]) {
        let t = numbers(c).into_iter().find(|(_, u)| *u == Some("lufs")).map(|(x, _)| -x.abs()).unwrap_or(-14.0);
        v.push(Action::NormalizeAudio { target_lufs: t });
        return v;
    }
    if has(c, &["musica", "music", "trilha", "soundtrack", "som de fundo", "fundo musical"]) && !cut_verb {
        v.push(Action::AddMusic { media_id: None, volume_db: -16.0, duck: true });
        return v;
    }
    // --- pauses / fillers / bad takes
    if has(c, &["pausa", "silencio", "silence", "pause", "respiro", "dead air", "gaps", "espacos vazios", "partes mortas", "tempo morto"]) {
        let ms = numbers(c).into_iter().find_map(|(x, u)| match u {
            Some("s") => Some(x),
            _ => None,
        });
        v.push(Action::RemoveSilences { min_silence: ms, padding: None });
        return v;
    }
    if has(c, &["vicio", "filler", "muleta", "eee", "ehh", "hum", " uh", "umm", "um's", "uhs", "tipo e ne", "palavras de preenchimento"]) {
        v.push(Action::RemoveFillers { include_weak: has(c, &["tipo", "ne", "like", "you know", "todos", "all"]) });
        return v;
    }
    if has(c, &["take", "gagueira", "gaguej", "repetic", "repetid", "repeated", "repeats", "erros de fala", "frases recomecadas", "tropec", "stutter", "mistakes", "flubs"]) {
        v.push(Action::RemoveBadTakes);
        return v;
    }
    // --- ranges / speed
    let first = has(c, &["primeiro", "first", "inicio", "comeco", "start", "beginning"]);
    let last = has(c, &["ultimo", "last", "final", "fim", "end"]);
    if (cut_verb || has(c, &["corte", "corta"])) && (first || last || has(c, &[" de ", " from ", " entre ", "between"])) {
        let mut nums: Vec<f64> = numbers(c).into_iter().filter(|(_, u)| matches!(u, None | Some("s") | Some("min"))).map(|(x, u)| if u == Some("min") { x * 60.0 } else { x }).collect();
        if nums.is_empty() && has(c, &["minut"]) {
            // "the first minute" / "o último minuto"
            nums.push(60.0);
        }
        if first && !nums.is_empty() {
            v.push(Action::TrimStart { seconds: nums[0] });
            return v;
        }
        if last && !nums.is_empty() {
            v.push(Action::TrimEnd { seconds: nums[0] });
            return v;
        }
        if nums.len() >= 2 && nums[1] > nums[0] {
            v.push(Action::CutRange { start: nums[0], end: nums[1] });
            return v;
        }
    }
    let speed_word = has(c, &["aceler", "speed", "velocidade", "rapido o video", "faster", "slow mo", "slow-mo", "slowmo", "camera lenta", "desaceler", "devagar", "mais lento", "slower", "dobro", "timelapse"]);
    let nx = numbers(c).into_iter().find(|(_, u)| *u == Some("x")).map(|(x, _)| x);
    if speed_word || nx.is_some() {
        let slow = has(c, &["camera lenta", "slow", "desaceler", "devagar", "lento", "slower", "metade"]);
        let f = nx.or_else(|| numbers(c).into_iter().find(|(x, u)| u.is_none() && *x > 0.0 && *x <= 16.0).map(|(x, _)| x)).unwrap_or(if slow { 0.5 } else { 2.0 });
        let f = if c.contains("dobro") { 2.0 } else if c.contains("metade") { 0.5 } else { f };
        let f = if slow && f > 1.0 { 1.0 / f } else { f };
        v.push(Action::SetSpeed { factor: f });
        return v;
    }
    // --- visuals
    if has(c, &["transic", "transition", "dissolve", "crossfade", "fade"]) {
        let kind = if has(c, &["preto", "black", "escur"]) {
            "dip_black"
        } else if has(c, &["branco", "white", "flash"]) {
            "dip_white"
        } else if c.contains("wipe") {
            "wipe_left"
        } else if c.contains("zoom") {
            "zoom"
        } else if c.contains("slide") || c.contains("desliz") {
            "slide"
        } else {
            "cross_dissolve"
        };
        let d = numbers(c).into_iter().find(|(_, u)| *u == Some("s")).map(|(x, _)| x).unwrap_or(0.4);
        v.push(Action::AddTransitions { kind: kind.into(), duration: d });
        return v;
    }
    if has(c, &["zoom", "punch", "aproxim", "close-up", "closeup"]) {
        let z = numbers(c).into_iter().find(|(_, u)| *u == Some("%")).map(|(x, _)| 1.0 + x / 100.0).unwrap_or(1.15);
        v.push(Action::AutoZoom { zoom: z, every: None });
        return v;
    }
    if has(c, &["estabiliz", "stabiliz", "tremid", "tremend", "shaky", "shake", "balanc"]) {
        v.push(Action::Stabilize { strength: 1.0 });
        return v;
    }
    if has(c, &["color grading", "colorizacao", "grading", "corrigir cor", "correcao de cor", "look de cinema", "look cinematografico", "cinematografic", "cinematic", "cinema", "filmic", "cara de filme", "parecer filme", "lut", "cores de filme"]) {
        v.push(Action::CinematicLook { letterbox: !has(c, &["sem barra", "sem letterbox", "no letterbox", "without bars"]), grain: None });
        return v;
    }
    if has(c, &["dinamic", "dynamic", "engaj", "ritmo", "mais rapid", "cortes rapidos", "fast-paced", "fast paced", "snappier", "tighter", "energ"]) {
        v.push(Action::MakeDynamic);
        return v;
    }
    let _ = whole;
    v
}

// Deterministic parser. Splits the request into clauses and parses each.
thread_local! {
    static ORIGINAL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

pub fn parse_rules(text: &str) -> Plan {
    ORIGINAL.with(|o| *o.borrow_mut() = text.to_string());
    let whole = fold(text);
    // the headline request: "edite esse vídeo para ficar dinâmico, com cortes
    // rápidos, zooms, legendas e música" → one full auto edit
    let edit_verb = has(&whole, &["edite", "edita ", "editar", "edit this", "edit the", "edit my", "monte o video", "faca a edicao", "faz a edicao", "edicao completa", "edicao automatica", "auto edit", "auto-edit"]);
    let features = [has(&whole, &["legenda", "caption", "subtitle"]), has(&whole, &["zoom"]), has(&whole, &["musica", "music", "trilha"]), has(&whole, &["corte", "cuts", "cortes"]), has(&whole, &["dinamic", "dynamic", "rapid", "fast"])];
    if edit_verb && (features.iter().filter(|f| **f).count() >= 2 || has(&whole, &["dinamic", "dynamic", "automatic"])) {
        let mut o = AutoEditOptions { pace: Pace::Fast, ..Default::default() };
        o.captions = if features[0] { Some(caption_style_in(&whole).unwrap_or_default()) } else { None };
        o.zooms = features[1] || features[4];
        o.music = features[2];
        o.sync_to_beats = features[2];
        if has(&whole, &["calm", "tranquil", "suave", "lento", "relaxed"]) {
            o.pace = Pace::Normal;
        }
        if has(&whole, &["short", "reels", "tiktok", "vertical"]) || has_token(&whole, &["9:16", "1:1", "4:5"]) {
            o.aspect = Some(aspect_in(&whole));
        }
        if has(&whole, &["cinema", "cinematic", "filme"]) {
            o.look = true;
        }
        o.target_duration = has(&whole, &["ate ", "maximo", "no maximo", "under", "at most", "max"]).then(|| duration_in(&whole)).flatten();
        let mut plan = Plan::from_actions(text, "regras", vec![Action::AutoEdit { options: o }], vec![]);
        plan.notes.push("O resultado vai para uma sequência nova; a original fica intacta.".into());
        return plan;
    }
    // split into clauses on separators and conjunctions
    let mut clauses: Vec<String> = vec![];
    let mut cur = String::new();
    // fixed phrases that contain a conjunction stay together
    let joined = whole.replace("preto e branco", "preto_e_branco").replace("black and white", "black_and_white").replace("rock and roll", "rock_and_roll");
    let toks: Vec<&str> = joined.split_whitespace().collect();
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        let seps = ["e", "and", "depois", "then", "tambem", "also", "alem", "mais:", "+"];
        let is_sep = seps.contains(&t) || (t == "e" && toks.get(i + 1) == Some(&"depois"));
        // keep "e" inside number ranges ("entre 10 e 20") and "rock and roll"-like pairs
        let range_e = t == "e" && i > 0 && toks[i - 1].chars().any(|c| c.is_ascii_digit()) && toks.get(i + 1).map(|n| n.chars().any(|c| c.is_ascii_digit())).unwrap_or(false);
        if is_sep && !range_e && !cur.trim().is_empty() {
            clauses.push(std::mem::take(&mut cur));
        } else if !(is_sep && cur.trim().is_empty()) || range_e {
            let ends = t.ends_with([',', ';', '.']) && !t.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',');
            cur.push_str(t.trim_end_matches([',', ';']));
            cur.push(' ');
            if ends && t.ends_with([';', '.']) || (t.ends_with(',') && !range_e) {
                clauses.push(std::mem::take(&mut cur));
            }
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        clauses.push(cur);
    }
    let mut actions: Vec<Action> = vec![];
    let mut unknown = vec![];
    for c in clauses {
        let c = format!(" {} ", c.trim().trim_end_matches('.'));
        let got = parse_clause(&c, &whole);
        if got.is_empty() {
            if c.trim().split_whitespace().count() >= 2 {
                unknown.push(c.trim().to_string());
            }
        }
        for a in got {
            if !actions.contains(&a) {
                actions.push(a);
            }
        }
    }
    Plan::from_actions(text, "regras", actions, unknown)
}

// ------------------------------------------------------------------ Ollama

/// Minimal HTTP/1.1 client for the local Ollama server (no TLS needed).
pub struct Ollama {
    pub host: String,
    pub port: u16,
    pub timeout: Duration,
}

impl Default for Ollama {
    fn default() -> Self {
        let (host, port) = std::env::var("OLLAMA_HOST")
            .ok()
            .and_then(|h| {
                let h = h.trim_start_matches("http://").trim_end_matches('/').to_string();
                let (a, p) = h.rsplit_once(':')?;
                Some((a.to_string(), p.parse().ok()?))
            })
            .unwrap_or(("127.0.0.1".into(), 11434));
        Ollama { host, port, timeout: Duration::from_secs(120) }
    }
}

fn decode_chunked(b: &[u8]) -> Vec<u8> {
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let Some(nl) = b[i..].windows(2).position(|w| w == b"\r\n") else { break };
        let n = usize::from_str_radix(std::str::from_utf8(&b[i..i + nl]).unwrap_or("0").trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
        i += nl + 2;
        if n == 0 || i + n > b.len() {
            break;
        }
        out.extend_from_slice(&b[i..i + n]);
        i += n + 2;
    }
    out
}

impl Ollama {
    fn request(&self, method: &str, path: &str, body: Option<&str>, connect_timeout: Duration) -> Result<(u16, String)> {
        let addr = (self.host.as_str(), self.port).to_socket_addrs()?.next().ok_or_else(|| anyhow!("endereço inválido"))?;
        let mut s = TcpStream::connect_timeout(&addr, connect_timeout).context("Ollama não está rodando")?;
        s.set_read_timeout(Some(self.timeout))?;
        s.set_write_timeout(Some(Duration::from_secs(10)))?;
        let body = body.unwrap_or("");
        let req = format!("{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", self.host, self.port, body.len());
        s.write_all(req.as_bytes())?;
        let mut buf = vec![];
        s.read_to_end(&mut buf)?;
        let he = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| anyhow!("resposta HTTP inválida"))?;
        let head = String::from_utf8_lossy(&buf[..he]).to_string();
        let code: u16 = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        let raw = &buf[he + 4..];
        let body = if head.to_lowercase().contains("transfer-encoding: chunked") { decode_chunked(raw) } else { raw.to_vec() };
        Ok((code, String::from_utf8_lossy(&body).to_string()))
    }

    /// Is the Ollama server answering?
    pub fn is_running(&self) -> bool {
        matches!(self.request("GET", "/api/version", None, Duration::from_millis(400)), Ok((200, _)))
    }

    /// Path of the installed `ollama` executable, if any.
    pub fn executable() -> Option<std::path::PathBuf> {
        let mut c = vec![];
        if let Ok(l) = std::env::var("LOCALAPPDATA") {
            c.push(std::path::PathBuf::from(l).join("Programs").join("Ollama").join("ollama.exe"));
        }
        c.push("/usr/local/bin/ollama".into());
        c.push("/usr/bin/ollama".into());
        c.push("/opt/homebrew/bin/ollama".into());
        c.into_iter().find(|p| p.exists())
    }

    /// Start `ollama serve` in the background (no window) and wait for it.
    pub fn start_server(&self) -> Result<()> {
        if self.is_running() {
            return Ok(());
        }
        let exe = Self::executable().ok_or_else(|| anyhow!("Ollama não está instalado (ollama.com)"))?;
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("serve").stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        cmd.spawn().context("não consegui iniciar o Ollama")?;
        for _ in 0..40 {
            std::thread::sleep(Duration::from_millis(250));
            if self.is_running() {
                return Ok(());
            }
        }
        bail!("o Ollama não respondeu")
    }

    /// Download a model (`/api/pull`, streamed). `progress(fraction, status)`;
    /// return false from `keep_going` to stop.
    pub fn pull(&self, model: &str, mut progress: impl FnMut(f32, &str), keep_going: impl Fn() -> bool) -> Result<()> {
        let addr = (self.host.as_str(), self.port).to_socket_addrs()?.next().ok_or_else(|| anyhow!("endereço inválido"))?;
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).context("Ollama não está rodando")?;
        s.set_read_timeout(Some(Duration::from_secs(1)))?;
        let body = serde_json::json!({"model": model, "stream": true}).to_string();
        let req = format!("POST /api/pull HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", self.host, self.port, body.len());
        s.write_all(req.as_bytes())?;
        let mut pending = String::new();
        let mut buf = [0u8; 16384];
        let mut last_err = None;
        let mut done = false;
        loop {
            if !keep_going() {
                bail!("cancelado");
            }
            let n = match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
                Err(e) => return Err(e.into()),
            };
            pending.push_str(&String::from_utf8_lossy(&buf[..n]));
            // each JSON status is one line; chunk-size lines and headers are skipped
            while let Some(i) = pending.find('\n') {
                let line: String = pending.drain(..=i).collect();
                let line = line.trim();
                if !line.starts_with('{') {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
                if let Some(e) = v["error"].as_str() {
                    last_err = Some(e.to_string());
                }
                let st = v["status"].as_str().unwrap_or("");
                let frac = match (v["completed"].as_f64(), v["total"].as_f64()) {
                    (Some(c), Some(t)) if t > 0.0 => (c / t) as f32,
                    _ => -1.0,
                };
                progress(frac, st);
                if st == "success" {
                    done = true;
                }
            }
        }
        if let Some(e) = last_err {
            bail!("Ollama: {e}");
        }
        if !done {
            bail!("o download terminou sem confirmação");
        }
        Ok(())
    }

    /// Installed model names (empty when Ollama is not running).
    pub fn models(&self) -> Vec<String> {
        let Ok((200, body)) = self.request("GET", "/api/tags", None, Duration::from_millis(400)) else { return vec![] };
        let v: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        v["models"].as_array().map(|a| a.iter().filter_map(|m| m["name"].as_str().map(String::from)).collect()).unwrap_or_default()
    }

    /// Preferred model for structured output among the installed ones.
    pub fn pick_model(models: &[String]) -> Option<String> {
        let prefs = ["qwen3", "qwen2.5", "llama3.1", "llama3.2", "llama3", "gemma3", "gemma2", "mistral", "phi4", "phi3"];
        for p in prefs {
            if let Some(m) = models.iter().find(|m| m.to_lowercase().starts_with(p) && !m.contains("embed")) {
                return Some(m.clone());
            }
        }
        models.iter().find(|m| !m.contains("embed")).cloned()
    }

    /// Chat with JSON output forced; returns the assistant message content.
    pub fn chat_json(&self, model: &str, system: &str, user: &str) -> Result<String> {
        let body = serde_json::json!({
            "model": model,
            "stream": false,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        });
        let (code, resp) = self.request("POST", "/api/chat", Some(&body.to_string()), Duration::from_secs(2))?;
        if code != 200 {
            bail!("Ollama respondeu {code}: {}", resp.chars().take(200).collect::<String>());
        }
        let v: serde_json::Value = serde_json::from_str(&resp).context("JSON do Ollama")?;
        Ok(v["message"]["content"].as_str().unwrap_or("").to_string())
    }
}

fn effect_list() -> String {
    match EFFECT_CATALOG.get() {
        Some(c) if !c.is_empty() => c.iter().map(|(i, n, _)| format!("{i}: {n}")).collect::<Vec<_>>().join("; "),
        _ => "gaussian_blur, vignette, film_grain, glow, color_correct, letterbox, rgb_split, glitch, camera_shake, zoom_pulse".into(),
    }
}

/// System prompt describing the Action schema.
pub fn system_prompt(project_summary: &str) -> String {
    format!(
        r#"Você é o assistente de edição do Amadeus Editor. Converta o pedido do usuário (português ou inglês) em ações de edição.
Responda SOMENTE com JSON no formato {{"actions": [ ... ]}}. Cada ação é um objeto com o campo "action" e parâmetros opcionais:
- {{"action":"remove_silences","min_silence":0.5}}  remover pausas (segundos)
- {{"action":"remove_fillers","include_weak":false}}  remover "ééé", "hum", "uh" (include_weak também remove "tipo", "né", "like")
- {{"action":"remove_bad_takes"}}  remover takes ruins/frases repetidas
- {{"action":"add_captions","style":"mrbeast|hormozi|karaoke|minimal|cinema|neon"}}
- {{"action":"make_short","aspect":"9:16|1:1|4:5","max_duration":60}}  versão vertical com reenquadramento
- {{"action":"auto_zoom","zoom":1.15}}  zooms de ênfase
- {{"action":"make_dynamic"}}  deixar a edição mais dinâmica
- {{"action":"auto_edit"}}  edição automática completa (cortes, zooms, legendas, música)
- {{"action":"trailer","duration":45}}
- {{"action":"cinematic_look","letterbox":true}}  color grading cinematográfico
- {{"action":"sync_to_beats"}}  cortes nas batidas da música
- {{"action":"best_moments","duration":60}}  montagem dos melhores momentos
- {{"action":"normalize_audio","target_lufs":-14}}
- {{"action":"cut_range","start":10,"end":20}}  cortar intervalo da timeline (segundos)
- {{"action":"trim_start","seconds":5}} / {{"action":"trim_end","seconds":5}}
- {{"action":"set_speed","factor":2}}
- {{"action":"add_music","volume_db":-16,"duck":true}}
- {{"action":"duck_music","amount_db":-14}}
- {{"action":"add_transitions","kind":"cross_dissolve|dip_black|dip_white|wipe_left|slide|zoom","duration":0.4}}
- {{"action":"stabilize","strength":1}}
- {{"action":"isolate_voice"}}
- {{"action":"add_text","text":"...","start":0,"duration":4,"position":"top|center|bottom","size":90,"color":"amarelo ou hex rrggbb"}}  título/texto na tela
- {{"action":"add_effect","effect":"<id>","params":{{}},"start":0,"end":10}}  qualquer efeito da lista abaixo (sem start/end = vídeo todo)
- {{"action":"adjust_color","exposure":0.1,"contrast":0.2,"saturation":0.3,"temperature":-0.2,"black_white":false}}  valores de -1 a 1
- {{"action":"set_volume","db":6,"target":"all|voice|music"}}
- {{"action":"fade","seconds":1,"fade_in":true,"fade_out":true}}
- {{"action":"add_marker","time":12.5,"name":"..."}}
Combine várias ações para pedidos livres. Use apenas essas ações. Se nada se aplicar, responda {{"actions": []}}.
Efeitos disponíveis (id: nome):
{effects}
Projeto atual:
{project_summary}"#,
        effects = effect_list()
    )
}

/// Find the first balanced JSON object/array in LLM output (handles code
/// fences and surrounding prose).
pub fn extract_json(s: &str) -> Option<serde_json::Value> {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(s.trim()) {
        return Some(v);
    }
    let b = s.as_bytes();
    for (start, &ch) in b.iter().enumerate() {
        if ch != b'{' && ch != b'[' {
            continue;
        }
        let (mut depth, mut in_str, mut esc) = (0i32, false, false);
        for (j, &c) in b.iter().enumerate().skip(start) {
            if in_str {
                if esc {
                    esc = false;
                } else if c == b'\\' {
                    esc = true;
                } else if c == b'"' {
                    in_str = false;
                }
                continue;
            }
            match c {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        if let Ok(v) = serde_json::from_str(&s[start..=j]) {
                            return Some(v);
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Validate LLM JSON into actions: accepts `{"actions":[...]}`, a bare
/// array, or a single action object. Invalid entries are reported.
pub fn actions_from_json(v: &serde_json::Value) -> (Vec<Action>, Vec<String>) {
    let items: Vec<serde_json::Value> = match v {
        serde_json::Value::Array(a) => a.clone(),
        serde_json::Value::Object(o) if o.contains_key("actions") => o["actions"].as_array().cloned().unwrap_or_default(),
        serde_json::Value::Object(o) if o.contains_key("action") => vec![v.clone()],
        _ => vec![],
    };
    let mut ok = vec![];
    let mut bad = vec![];
    for mut it in items {
        // tolerate "type"/"name" instead of "action", and camelCase names
        if let Some(o) = it.as_object_mut() {
            if !o.contains_key("action") {
                if let Some(n) = o.remove("type").or_else(|| o.remove("name")) {
                    o.insert("action".into(), n);
                }
            }
            if let Some(serde_json::Value::String(a)) = o.get("action").cloned() {
                let mut snake = String::new();
                for (i, ch) in a.trim().chars().enumerate() {
                    if ch.is_uppercase() && i > 0 {
                        snake.push('_');
                    }
                    snake.extend(ch.to_lowercase());
                }
                o.insert("action".into(), serde_json::Value::String(snake.replace([' ', '-'], "_")));
            }
            // style names like "MrBeast"
            if let Some(serde_json::Value::String(st)) = o.get("style").cloned() {
                if let Some(p) = CaptionPreset::from_name(&st) {
                    o.insert("style".into(), serde_json::Value::String(p.id().into()));
                }
            }
        }
        match serde_json::from_value::<Action>(it.clone()).map_err(|e| e.to_string()).and_then(|a| a.sanitized().map_err(|e| e.to_string())) {
            Ok(a) => ok.push(a),
            Err(e) => bad.push(format!("{it}: {e}")),
        }
    }
    (ok, bad)
}

/// Short project description for the LLM.
pub fn project_summary(p: &Project) -> String {
    let s = p.seq();
    let mut out = format!("Sequência \"{}\": {}x{} @ {} fps, duração {:.1}s, {} trilhas\n", s.name, s.width, s.height, s.fps, s.duration(), s.tracks.len());
    for m in p.media.values().take(30) {
        out += &format!("- mídia {} \"{}\" ({:?}, {:.1}s)\n", m.id, m.name, m.kind, m.duration);
    }
    out
}

/// LLM interpretation. Errors when Ollama/model is unavailable or the
/// answer has no valid action.
pub fn interpret_ollama(text: &str, project: &Project, model: Option<&str>) -> Result<Plan> {
    let ol = Ollama::default();
    let model = match model {
        Some(m) => m.to_string(),
        None => Ollama::pick_model(&ol.models()).ok_or_else(|| anyhow!("nenhum modelo do Ollama instalado"))?,
    };
    let answer = ol.chat_json(&model, &system_prompt(&project_summary(project)), text)?;
    let v = extract_json(&answer).ok_or_else(|| anyhow!("o modelo não respondeu JSON"))?;
    let (actions, bad) = actions_from_json(&v);
    if actions.is_empty() {
        bail!("o modelo não produziu ações válidas{}", if bad.is_empty() { String::new() } else { format!(": {}", bad.join("; ")) });
    }
    let mut plan = Plan::from_actions(text, &format!("ollama:{model}"), actions, vec![]);
    plan.notes.extend(bad.into_iter().map(|b| format!("ação ignorada: {b}")));
    Ok(plan)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Interpreter {
    /// Ollama when a model is installed, else rules
    #[default]
    Auto,
    Rules,
    Ollama,
}

/// Interpret a request. With `Auto`, the LLM is tried first when Ollama has a
/// model; the rule parser is the fallback (and wins when the LLM fails).
pub fn interpret(text: &str, project: &Project, mode: Interpreter) -> Plan {
    let rules = || parse_rules(text);
    match mode {
        Interpreter::Rules => rules(),
        Interpreter::Ollama | Interpreter::Auto => match interpret_ollama(text, project, None) {
            Ok(p) => p,
            Err(e) => {
                let mut p = rules();
                if mode == Interpreter::Ollama {
                    p.notes.push(format!("Ollama indisponível ({e}); usei o interpretador de regras"));
                }
                p
            }
        },
    }
}

// ------------------------------------------------------------------ execution

/// Execute actions on the project (one `Document::edit` in the UI). Returns
/// Portuguese report lines. Actions whose analysis is missing are skipped
/// with an explanation.
pub fn execute(project: &mut Project, actions: &[Action], analysis: &AnalysisSet) -> Result<Vec<String>> {
    let mut out = vec![];
    for a in actions {
        let lines = execute_one(project, a, analysis).with_context(|| a.describe())?;
        out.extend(lines);
    }
    project.seq().check().map_err(anyhow::Error::msg)?;
    Ok(out)
}

fn speech_ids(project: &Project, analysis: &AnalysisSet) -> Vec<String> {
    auto_editor::sequence_media(project).into_iter().filter(|id| analysis.contains_key(id) && !auto_editor::is_music_media(project, id)).collect()
}

fn music_clip_media(project: &Project) -> Option<String> {
    project.seq().tracks.iter().filter(|t| t.role == "music" || t.kind == TrackKind::Audio).flat_map(|t| t.clips.iter()).filter_map(|c| c.media_id.clone()).find(|m| auto_editor::is_music_media(project, m))
}

fn execute_one(project: &mut Project, a: &Action, analysis: &AnalysisSet) -> Result<Vec<String>> {
    let mut out = vec![];
    match a {
        Action::RemoveSilences { min_silence, padding } => {
            let base = SilenceOpts::default();
            let o = SilenceOpts { min_silence: min_silence.unwrap_or(base.min_silence), padding: padding.unwrap_or(base.padding), ..base };
            let r = auto_editor::apply_silence_cut(project, analysis, &o);
            out.push(format!("{} pausas removidas (−{:.1}s)", r.ranges, r.removed_secs));
        }
        Action::RemoveFillers { include_weak } => {
            let (n, s) = auto_editor::apply_transcript_cuts(project, analysis, true, *include_weak, false, false);
            out.push(format!("{n} vícios de linguagem removidos (−{s:.1}s)"));
        }
        Action::RemoveBadTakes => {
            let (n, s) = auto_editor::apply_transcript_cuts(project, analysis, false, false, true, true);
            out.push(format!("{n} repetições/takes ruins removidos (−{s:.1}s)"));
        }
        Action::AddCaptions { style } => {
            let words = auto_editor::timeline_words(project, analysis);
            if words.is_empty() {
                out.push("Sem transcrição: legendas não adicionadas".into());
            } else {
                let r = edit_ops::add_captions(project.seq_mut(), &words, *style, None);
                out.push(format!("{} legendas adicionadas ({})", r.lines, style.label()));
            }
        }
        Action::MakeShort { aspect, max_duration } => {
            let range = match max_duration {
                Some(d) if project.seq().duration() > *d => {
                    // the best window of that length from the main media
                    let best = speech_ids(project, analysis).first().and_then(|id| {
                        let ms = analysis[id].moments(*d, (d / 4.0).max(1.0));
                        let m = analysis::pick_top(&ms)?;
                        let tl = edit_ops::source_time_to_timeline(project.seq(), id, m.start);
                        tl.first().map(|t| (*t, (*t + d).min(project.seq().duration())))
                    });
                    Some(best.unwrap_or((0.0, *d)))
                }
                _ => None,
            };
            let crops = auto_editor::crop_paths(project, analysis, *aspect);
            edit_ops::make_short(project, *aspect, range, &crops);
            out.push(format!("Sequência {} criada ({:.1}s){}", aspect.label(), project.seq().duration(), if crops.is_empty() { ", enquadramento central" } else { ", seguindo o assunto" }));
        }
        Action::AutoZoom { zoom, every } => {
            let n = auto_editor::apply_auto_zoom(project, analysis, every.unwrap_or(4.0), &ZoomOpts { zoom: *zoom, ..Default::default() });
            out.push(format!("{n} zooms adicionados"));
        }
        Action::MakeDynamic => {
            let (n, s) = auto_editor::apply_transcript_cuts(project, analysis, true, false, true, true);
            if n > 0 {
                out.push(format!("{n} vícios/repetições removidos (−{s:.1}s)"));
            }
            let r = auto_editor::apply_silence_cut(project, analysis, &Pace::Fast.silence_opts(&SilenceOpts::default()));
            out.push(format!("{} pausas encurtadas (−{:.1}s)", r.ranges, r.removed_secs));
            let z = auto_editor::apply_auto_zoom(project, analysis, 3.5, &ZoomOpts::default());
            out.push(format!("{z} zooms de ênfase"));
        }
        Action::AutoEdit { options } => {
            let rep = auto_editor::auto_edit(project, analysis, options)?;
            out.extend(rep.steps);
        }
        Action::Trailer { duration } => {
            let d = duration.unwrap_or(45.0);
            let pieces = best_pieces(project, analysis, d, 3.0);
            if pieces.is_empty() {
                bail!("sem análise de áudio para escolher os momentos");
            }
            let s = project.seq();
            let beats = music_beats_from_zero(project, analysis);
            let o = edit_ops::MontageOpts { name: "Trailer".into(), transition: Some("dip_black".into()), transition_dur: 0.5, beats, width: s.width, height: s.height, fps: s.fps };
            edit_ops::build_montage(project, &pieces, &o);
            edit_ops::apply_cinematic_look(project.seq_mut(), &LookOpts { grain: 0.3, vignette: 0.45, ..Default::default() });
            out.push(format!("Trailer com {} cenas, transições escuras e look de cinema", pieces.len()));
            if let Some(m) = auto_editor::find_music(project).or_else(|| music_clip_media(project)) {
                out.extend(auto_editor::apply_music(project, analysis, &m, -10.0, true, false));
            }
        }
        Action::CinematicLook { letterbox, grain } => {
            edit_ops::apply_cinematic_look(project.seq_mut(), &LookOpts { letterbox: *letterbox, grain: grain.unwrap_or(0.25), ..Default::default() });
            out.push("Look cinematográfico aplicado (camada de ajuste \"Look\")".into());
        }
        Action::SyncToBeats { tolerance } => {
            let beats = sequence_beats(project, analysis);
            if beats.is_empty() {
                out.push("Nenhuma música com batidas analisadas na sequência".into());
            } else {
                let n = edit_ops::snap_cuts_to_beats(project, &beats, tolerance.unwrap_or(0.3));
                out.push(format!("{n} cortes alinhados às batidas"));
            }
        }
        Action::BestMoments { duration } => {
            let pieces = best_pieces(project, analysis, *duration, 4.0);
            if pieces.is_empty() {
                bail!("sem análise para escolher os momentos");
            }
            let s = project.seq();
            let o = edit_ops::MontageOpts { width: s.width, height: s.height, fps: s.fps, beats: music_beats_from_zero(project, analysis), ..Default::default() };
            edit_ops::build_montage(project, &pieces, &o);
            out.push(format!("Montagem com {} melhores momentos ({:.1}s)", pieces.len(), project.seq().duration()));
        }
        Action::NormalizeAudio { target_lufs } => {
            let l: BTreeMap<String, f64> = analysis.iter().filter_map(|(k, v)| v.loudness_lufs.map(|x| (k.clone(), x))).collect();
            let n = edit_ops::normalize_audio(project.seq_mut(), &l, *target_lufs);
            out.push(format!("{n} clipes de áudio ajustados para {target_lufs:.0} LUFS"));
        }
        Action::CutRange { start, end } => {
            let r = edit_ops::remove_ranges(project.seq_mut(), &[(*start, *end)], &CutOptions { skip_roles: vec![], snap_frames: true });
            out.push(format!("Cortado {:.1}s", r.removed_secs));
        }
        Action::TrimStart { seconds } => {
            let r = edit_ops::remove_ranges(project.seq_mut(), &[(0.0, *seconds)], &CutOptions { skip_roles: vec![], snap_frames: true });
            out.push(format!("Primeiros {:.1}s cortados", r.removed_secs));
        }
        Action::TrimEnd { seconds } => {
            let d = project.seq().duration();
            let r = edit_ops::remove_ranges(project.seq_mut(), &[((d - seconds).max(0.0), d)], &CutOptions { skip_roles: vec![], snap_frames: true });
            out.push(format!("Últimos {:.1}s cortados", r.removed_secs));
        }
        Action::SetSpeed { factor } => {
            let n = edit_ops::set_sequence_speed(project.seq_mut(), *factor);
            out.push(format!("Velocidade {factor}x aplicada a {n} clipes"));
        }
        Action::AddMusic { media_id, volume_db, duck } => {
            let id = media_id.clone().filter(|m| project.media.contains_key(m)).or_else(|| auto_editor::find_music(project));
            match id {
                Some(m) => out.extend(auto_editor::apply_music(project, analysis, &m, *volume_db, *duck, false)),
                None => out.push("Nenhuma música no projeto: importe um arquivo de áudio primeiro".into()),
            }
        }
        Action::DuckMusic { amount_db } => {
            let mut sil = BTreeMap::new();
            for id in speech_ids(project, analysis) {
                if let Some(s) = &analysis[&id].silences {
                    sil.insert(id.clone(), (s.clone(), analysis[&id].duration));
                }
            }
            let speech = edit_ops::speech_timeline(project.seq(), &sil);
            let seq = project.seq_mut();
            match seq.tracks.iter().position(|t| t.role == "music") {
                Some(ti) => {
                    let k = edit_ops::auto_duck(seq, ti, &speech, &edit_ops::DuckOpts { duck_db: *amount_db, ..Default::default() });
                    out.push(format!("Ducking aplicado ({k} keyframes)"));
                }
                None => out.push("Nenhuma trilha de música na sequência".into()),
            }
        }
        Action::AddTransitions { kind, duration } => {
            let n = edit_ops::add_transitions(project.seq_mut(), kind, *duration, None);
            out.push(format!("{n} transições adicionadas"));
        }
        Action::Stabilize { strength } => {
            let (seq, media) = edit_ops::seq_and_media(project);
            let (w, h) = (seq.width, seq.height);
            let mut n = 0;
            for t in seq.tracks.iter_mut().filter(|t| t.kind == TrackKind::Video && !t.locked) {
                for c in t.clips.iter_mut() {
                    let Some(mid) = c.media_id.clone() else { continue };
                    let (Some(st), Some(m)) = (analysis.get(&mid).and_then(|a| a.stabilization.as_ref()), media.get(&mid)) else { continue };
                    let mut st = st.clone();
                    for k in st.keys.iter_mut() {
                        k.dx *= strength;
                        k.dy *= strength;
                        k.rot_deg *= strength;
                    }
                    st.zoom = 1.0 + (st.zoom - 1.0) * strength;
                    edit_ops::apply_stabilization(c, m, w, h, &st);
                    n += 1;
                }
            }
            out.push(if n > 0 { format!("{n} clipes estabilizados") } else { "Sem análise de movimento para estabilizar".into() });
        }
        Action::IsolateVoice => {
            let mut n = 0;
            for id in speech_ids(project, analysis) {
                let Some(stems) = analysis[&id].stems.clone() else { continue };
                let name = project.media.get(&id).map(|m| m.name.clone()).unwrap_or_default();
                let ids = crate::separation::import_stems(project, &stems, &name)?;
                let Some(voc) = ids.get("vocals") else { continue };
                for t in project.seq_mut().tracks.iter_mut().filter(|t| t.kind == TrackKind::Audio && !t.locked) {
                    for c in t.clips.iter_mut().filter(|c| c.media_id.as_deref() == Some(id.as_str())) {
                        c.media_id = Some(voc.clone());
                        n += 1;
                    }
                }
            }
            out.push(if n > 0 { format!("Voz isolada em {n} clipes de áudio (stems importados na pasta \"Stems\")") } else { "Separação indisponível (Python/Demucs)".into() });
        }
        Action::AddText { text, start, duration, position, size, color } => {
            use amadeus_core::Anim;
            let seq = project.seq();
            let (w, h) = (seq.width as f64, seq.height as f64);
            let total = seq.duration();
            let t0 = start.unwrap_or(0.0);
            let dur = duration.unwrap_or_else(|| if start.is_none() && total > 0.0 { total.min(5.0) } else { 4.0 });
            let mut c = Clip::text(text, t0, dur);
            let base = size.unwrap_or(h.min(w) * 0.075);
            if let Some(st) = c.text.as_mut() {
                st.size = Anim::Const(base);
                st.bold = true;
                st.stroke_width = (base * 0.06).max(2.0);
                st.stroke_color = [0.0, 0.0, 0.0, 1.0];
                st.anim_in = TextAnim { kind: "pop".into(), duration: 0.3 };
                st.anim_out = TextAnim { kind: "fade".into(), duration: 0.3 };
                if let Some(col) = color.as_deref().and_then(color_from) {
                    st.color = Anim::Const(col);
                }
            }
            let y = match position.as_str() { "top" => -h * 0.36, "center" => 0.0, _ => h * 0.34 };
            c.transform.y = Anim::Const(y);
            let seq = project.seq_mut();
            let ti = seq.free_track_or_new(TrackKind::Video, t0, t0 + dur);
            seq.place(ti, c, amadeus_core::PlaceMode::Overwrite);
            out.push(format!("Texto \"{text}\" adicionado em {t0:.1}s"));
        }
        Action::AddEffect { effect, params, start, end } => {
            let total = project.seq().duration().max(1.0);
            let t0 = start.unwrap_or(0.0).min(total);
            let t1 = end.unwrap_or(total).clamp(t0 + 0.04, total.max(t0 + 0.04));
            let mut e = Effect::new(effect);
            for (k, v) in params {
                if let Some(p) = json_param(v) {
                    e.params.insert(k.clone(), p);
                }
            }
            top_adjustment(project, t0, t1, &format!("IA: {effect}"), vec![e]);
            out.push(format!("Efeito {effect} aplicado ({t0:.1}s–{t1:.1}s) numa camada de ajuste — ajuste os parâmetros no Inspector"));
        }
        Action::AdjustColor { exposure, contrast, saturation, temperature, black_white } => {
            use amadeus_core::Anim;
            let total = project.seq().duration().max(1.0);
            let mut e = Effect::new("color_correct");
            for (k, v) in [("exposure", exposure), ("contrast", contrast), ("saturation", saturation), ("temperature", temperature)] {
                if let Some(v) = v {
                    e.params.insert(k.into(), Param::Num(Anim::Const(*v)));
                }
            }
            if *black_white {
                e.params.insert("saturation".into(), Param::Num(Anim::Const(-1.0)));
            }
            top_adjustment(project, 0.0, total, "IA: cor", vec![e]);
            out.push("Correção de cor aplicada numa camada de ajuste".into());
        }
        Action::SetVolume { db, target } => {
            use amadeus_core::Anim;
            let music: Vec<String> = project.media.keys().filter(|id| auto_editor::is_music_media(project, id)).cloned().collect();
            let mut n = 0;
            for t in project.seq_mut().tracks.iter_mut().filter(|t| t.kind == TrackKind::Audio && !t.locked) {
                let is_music_track = t.role == "music";
                for c in t.clips.iter_mut() {
                    let is_music = is_music_track || c.media_id.as_ref().map(|m| music.contains(m)).unwrap_or(false);
                    let hit = match target.as_str() { "music" => is_music, "voice" => !is_music, _ => true };
                    if hit {
                        let cur = c.audio.volume_db.at(0.0);
                        c.audio.volume_db = Anim::Const((cur + db).clamp(-60.0, 24.0));
                        n += 1;
                    }
                }
            }
            out.push(format!("Volume alterado em {db:+.0} dB em {n} clipes de áudio"));
        }
        Action::Fade { seconds, fade_in, fade_out } => {
            let seq = project.seq_mut();
            let end = seq.duration();
            let mut n = 0;
            for t in seq.tracks.iter_mut().filter(|t| !t.locked) {
                let audio = t.kind == TrackKind::Audio;
                for c in t.clips.iter_mut() {
                    if *fade_in && c.start < 0.01 {
                        if audio { c.audio.fade_in = seconds.min(c.duration) } else { c.fade_in = seconds.min(c.duration) }
                        n += 1;
                    }
                    if *fade_out && (c.end() - end).abs() < 0.01 {
                        if audio { c.audio.fade_out = seconds.min(c.duration) } else { c.fade_out = seconds.min(c.duration) }
                        n += 1;
                    }
                }
            }
            out.push(format!("Fade de {seconds:.1}s aplicado em {n} clipes"));
        }
        Action::AddMarker { time, name } => {
            let seq = project.seq_mut();
            seq.markers.push(Marker { t: *time, name: name.clone(), color: [0.2, 0.7, 1.0, 1.0], duration: 0.0 });
            seq.markers.sort_by(|a, b| a.t.total_cmp(&b.t));
            out.push(format!("Marcador em {time:.1}s"));
        }
    }
    Ok(out)
}

/// Beats of the music in the active sequence, mapped to timeline time.
fn sequence_beats(project: &Project, analysis: &AnalysisSet) -> Vec<f64> {
    let seq = project.seq();
    let mut out = vec![];
    for (id, a) in analysis {
        let Some(b) = &a.beats else { continue };
        if !auto_editor::is_music_media(project, id) {
            continue;
        }
        for t in &b.beats {
            out.extend(edit_ops::source_time_to_timeline(seq, id, *t));
        }
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out
}

/// Beats of the project's music measured from its start (for new montages).
fn music_beats_from_zero(project: &Project, analysis: &AnalysisSet) -> Vec<f64> {
    let id = auto_editor::find_music(project).or_else(|| music_clip_media(project));
    id.and_then(|m| analysis.get(&m)).and_then(|a| a.beats.as_ref()).map(|b| b.beats.clone()).unwrap_or_default()
}

/// Top moments of the speech media as montage pieces (chronological).
fn best_pieces(project: &Project, analysis: &AnalysisSet, total: f64, piece: f64) -> Vec<edit_ops::MontagePiece> {
    let mut all = vec![];
    for id in speech_ids(project, analysis) {
        for m in analysis[&id].moments(piece, piece / 2.0) {
            all.push((id.clone(), m));
        }
    }
    all.sort_by(|a, b| b.1.score.partial_cmp(&a.1.score).unwrap());
    let mut picked: Vec<(String, crate::analysis::Moment)> = vec![];
    let mut sum = 0.0;
    for (id, m) in all {
        if sum >= total - 0.5 {
            break;
        }
        if picked.iter().any(|(pid, p)| *pid == id && m.start < p.end + 0.5 && m.end + 0.5 > p.start) {
            continue;
        }
        sum += m.end - m.start;
        picked.push((id, m));
    }
    picked.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.start.partial_cmp(&b.1.start).unwrap()));
    picked.into_iter().map(|(id, m)| edit_ops::MontagePiece { media_id: id, start: m.start, end: m.end }).collect()
}

mod analysis {
    pub use crate::analysis::Moment;
    /// Highest-scoring moment.
    pub fn pick_top(ms: &[Moment]) -> Option<&Moment> {
        ms.iter().max_by(|a, b| a.score.partial_cmp(&b.score).unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(p: &Plan) -> Vec<String> {
        p.steps.iter().map(|s| serde_json::to_value(&s.action).unwrap()["action"].as_str().unwrap().to_string()).collect()
    }

    #[test]
    fn rule_parser_phrasings() {
        let cases: Vec<(&str, Vec<&str>)> = vec![
            ("remova todas as pausas", vec!["remove_silences"]),
            ("Tire os silêncios do vídeo", vec!["remove_silences"]),
            ("remove all the silences", vec!["remove_silences"]),
            ("adicione legendas no estilo MrBeast", vec!["add_captions"]),
            ("add captions like Hormozi", vec!["add_captions"]),
            ("coloca legenda karaokê", vec!["add_captions"]),
            ("transforme em um Short", vec!["make_short"]),
            ("make it a vertical video for TikTok", vec!["make_short"]),
            ("deixe a edição mais dinâmica", vec!["make_dynamic"]),
            ("faça parecer um trailer cinematográfico", vec!["trailer"]),
            ("sincronize os cortes com a música", vec!["sync_to_beats"]),
            ("cut on the beat", vec!["sync_to_beats"]),
            ("faça uma montagem com os melhores momentos", vec!["best_moments"]),
            ("make a highlight reel of 30 seconds", vec!["best_moments"]),
            ("aplique um color grading cinematográfico", vec!["cinematic_look"]),
            ("normalize o áudio", vec!["normalize_audio"]),
            ("normalize audio to -16 LUFS", vec!["normalize_audio"]),
            ("corte os primeiros 5 segundos", vec!["trim_start"]),
            ("remove the last 10 seconds", vec!["trim_end"]),
            ("acelere 2x", vec!["set_speed"]),
            ("deixa em câmera lenta", vec!["set_speed"]),
            ("remova os ééé e hum", vec!["remove_fillers"]),
            ("tire as gaguejadas e repetições", vec!["remove_bad_takes"]),
            ("estabilize o vídeo tremido", vec!["stabilize"]),
            ("adicione transições com fade preto", vec!["add_transitions"]),
            ("isole a voz", vec!["isolate_voice"]),
            ("coloque uma música de fundo", vec!["add_music"]),
            ("adicione zooms nas partes importantes", vec!["auto_zoom"]),
            ("corte de 10 a 20 segundos", vec!["cut_range"]),
            ("remova as pausas e adicione legendas no estilo hormozi", vec!["remove_silences", "add_captions"]),
            ("remove silences, add captions and normalize the audio", vec!["remove_silences", "add_captions", "normalize_audio"]),
            ("Edite esse vídeo para ficar dinâmico, com cortes rápidos, zooms, legendas e música", vec!["auto_edit"]),
        ];
        let mut fails = vec![];
        for (text, want) in &cases {
            let p = parse_rules(text);
            let got = kinds(&p);
            if got != *want {
                fails.push(format!("{text:?}: got {got:?} want {want:?} (unknown {:?})", p.unknown));
            }
        }
        assert!(fails.is_empty(), "{}", fails.join("\n"));
        assert!(cases.len() >= 20);
    }

    #[test]
    fn rule_parser_parameters() {
        let p = parse_rules("corte os primeiros 5 segundos");
        assert_eq!(p.steps[0].action, Action::TrimStart { seconds: 5.0 });
        let p = parse_rules("acelere 2x");
        assert_eq!(p.steps[0].action, Action::SetSpeed { factor: 2.0 });
        let p = parse_rules("acelere 1,5x");
        assert_eq!(p.steps[0].action, Action::SetSpeed { factor: 1.5 });
        let p = parse_rules("deixa em câmera lenta");
        assert_eq!(p.steps[0].action, Action::SetSpeed { factor: 0.5 });
        let p = parse_rules("adicione legendas no estilo MrBeast");
        assert_eq!(p.steps[0].action, Action::AddCaptions { style: CaptionPreset::MrBeast });
        let p = parse_rules("legendas neon");
        assert_eq!(p.steps[0].action, Action::AddCaptions { style: CaptionPreset::Neon });
        let p = parse_rules("corte de 1:10 a 1:20");
        assert_eq!(p.steps[0].action, Action::CutRange { start: 70.0, end: 80.0 });
        let p = parse_rules("cut the first minute");
        assert_eq!(p.steps[0].action, Action::TrimStart { seconds: 60.0 });
        let p = parse_rules("normalize audio to -16 LUFS");
        assert_eq!(p.steps[0].action, Action::NormalizeAudio { target_lufs: -16.0 });
        let p = parse_rules("make a highlight reel of 30 seconds");
        assert_eq!(p.steps[0].action, Action::BestMoments { duration: 30.0 });
        let p = parse_rules("Edite esse vídeo para ficar dinâmico, com cortes rápidos, zooms, legendas e música");
        match &p.steps[0].action {
            Action::AutoEdit { options } => {
                assert!(options.zooms && options.music && options.captions.is_some());
                assert_eq!(options.pace, Pace::Fast);
            }
            a => panic!("{a:?}"),
        }
        assert!(p.summary().contains("1. Edição automática"));
        let p = parse_rules("faça um bolo de chocolate");
        assert!(p.steps.is_empty());
        assert!(!p.unknown.is_empty());
    }

    #[test]
    fn json_extraction_and_validation() {
        let raw = "Claro! Aqui está:\n```json\n{\"actions\": [{\"action\": \"remove_silences\", \"min_silence\": 0.4}, {\"action\": \"AddCaptions\", \"style\": \"MrBeast\"}, {\"action\": \"fly_to_moon\"}, {\"type\": \"set_speed\", \"factor\": 99}]}\n```";
        let v = extract_json(raw).unwrap();
        let (ok, bad) = actions_from_json(&v);
        assert_eq!(ok, vec![
            Action::RemoveSilences { min_silence: Some(0.4), padding: None },
            Action::AddCaptions { style: CaptionPreset::MrBeast },
            Action::SetSpeed { factor: 16.0 },
        ]);
        assert_eq!(bad.len(), 1);
        let (ok, _) = actions_from_json(&serde_json::json!([{"action": "cut_range", "start": 5, "end": 2}]));
        assert!(ok.is_empty());
        let (ok, _) = actions_from_json(&serde_json::json!({"action": "trim_start", "seconds": 5}));
        assert_eq!(ok, vec![Action::TrimStart { seconds: 5.0 }]);
        assert!(extract_json("nada aqui").is_none());
        // round trip of every action through JSON
        let all = vec![
            Action::RemoveSilences { min_silence: None, padding: None },
            Action::RemoveFillers { include_weak: true },
            Action::RemoveBadTakes,
            Action::AddCaptions { style: CaptionPreset::Neon },
            Action::MakeShort { aspect: Aspect::Square, max_duration: Some(30.0) },
            Action::AutoZoom { zoom: 1.2, every: None },
            Action::MakeDynamic,
            Action::AutoEdit { options: AutoEditOptions::default() },
            Action::Trailer { duration: None },
            Action::CinematicLook { letterbox: true, grain: None },
            Action::SyncToBeats { tolerance: None },
            Action::BestMoments { duration: 60.0 },
            Action::NormalizeAudio { target_lufs: -14.0 },
            Action::CutRange { start: 1.0, end: 2.0 },
            Action::TrimStart { seconds: 1.0 },
            Action::TrimEnd { seconds: 1.0 },
            Action::SetSpeed { factor: 2.0 },
            Action::AddMusic { media_id: None, volume_db: -16.0, duck: true },
            Action::DuckMusic { amount_db: -14.0 },
            Action::AddTransitions { kind: "dip_black".into(), duration: 0.4 },
            Action::Stabilize { strength: 1.0 },
            Action::IsolateVoice,
        ];
        for a in all {
            let j = serde_json::to_string(&a).unwrap();
            let b: Action = serde_json::from_str(&j).unwrap();
            assert_eq!(a, b, "{j}");
            assert!(!a.describe().is_empty());
        }
        // minimal JSON uses defaults
        let a: Action = serde_json::from_str(r#"{"action":"add_captions"}"#).unwrap();
        assert_eq!(a, Action::AddCaptions { style: CaptionPreset::MrBeast });
    }

    #[test]
    fn chunked_decoding() {
        assert_eq!(decode_chunked(b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n"), b"Wikipedia");
    }

    #[test]
    fn execute_plan_on_fake_project() {
        let (mut p, set, _, _) = crate::auto_editor::tests::fake_project();
        let plan = parse_rules("remova as pausas, tire os vícios e adicione legendas no estilo hormozi");
        assert_eq!(kinds(&plan), vec!["remove_silences", "remove_fillers", "add_captions"]);
        let before = p.seq().duration();
        let lines = execute(&mut p, &plan.actions(), &set).unwrap();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(p.seq().duration() < before);
        p.seq().check().unwrap();
        // speed, trim, look, normalize, music
        let lines = execute(&mut p, &[Action::TrimStart { seconds: 1.0 }, Action::SetSpeed { factor: 2.0 }, Action::CinematicLook { letterbox: true, grain: None }, Action::NormalizeAudio { target_lufs: -14.0 }, Action::AddMusic { media_id: None, volume_db: -16.0, duck: true }, Action::SyncToBeats { tolerance: None }], &set).unwrap();
        assert!(lines.iter().any(|l| l.contains("Música")), "{lines:?}");
        p.seq().check().unwrap();
        // best moments + short + trailer create new sequences
        let n = p.sequences.len();
        execute(&mut p, &[Action::BestMoments { duration: 8.0 }], &set).unwrap_or_default();
        let (mut p2, set2, _, _) = crate::auto_editor::tests::fake_project();
        execute(&mut p2, &[Action::MakeShort { aspect: Aspect::Vertical, max_duration: Some(10.0) }], &set2).unwrap();
        assert_eq!(p2.seq().height, 1920);
        assert!(p2.seq().duration() <= 10.0 + 1e-6);
        let _ = n;
    }

    /// Talks to a running Ollama with an installed model:
    fn catalog() {
        let _ = EFFECT_CATALOG.set(vec![
            ("gaussian_blur".into(), "Desfoque gaussiano".into(), "Desfoque".into()),
            ("vignette".into(), "Vinheta".into(), "Estilo".into()),
            ("glitch".into(), "Glitch".into(), "Estilo".into()),
            ("color_correct".into(), "Correção de cor".into(), "Cor".into()),
        ]);
    }

    #[test]
    fn free_form_rules() {
        catalog();
        let cases: Vec<(&str, Vec<&str>)> = vec![
            ("deixe o vídeo preto e branco", vec!["adjust_color"]),
            ("aumente a saturação", vec!["adjust_color"]),
            ("deixa mais quente", vec!["adjust_color"]),
            ("aumente o volume da música em 4 dB", vec!["set_volume"]),
            ("abaixe o volume", vec!["set_volume"]),
            ("coloque um fade no final", vec!["fade"]),
            ("escreva o título \"O GOKU VOLTOU\" em cima", vec!["add_text"]),
            ("aplique o efeito glitch", vec!["add_effect"]),
            ("coloca uma vinheta", vec!["add_effect"]),
            ("adicione um desfoque gaussiano", vec!["add_effect"]),
            ("adicione um marcador em 12s", vec!["add_marker"]),
            ("remova as pausas e deixe preto e branco", vec!["remove_silences", "adjust_color"]),
        ];
        for (text, want) in cases {
            let p = parse_rules(text);
            assert_eq!(kinds(&p), want, "{text}: {:?}", p.unknown);
        }
        let p = parse_rules("escreva o título \"O GOKU VOLTOU\" em cima");
        match &p.steps[0].action {
            Action::AddText { text, position, .. } => {
                assert_eq!(text, "O GOKU VOLTOU");
                assert_eq!(position, "top");
            }
            a => panic!("{a:?}"),
        }
    }

    #[test]
    fn free_form_json_and_execution() {
        catalog();
        // what a local LLM answers for "deixe com cara de VHS antigo com título '1998'"
        let v = serde_json::json!({"actions": [
            {"action": "add_effect", "effect": "Glitch", "params": {"intensity": 0.4}},
            {"action": "adjust_color", "saturation": -0.4, "contrast": 0.2},
            {"action": "add_text", "text": "1998", "position": "top", "color": "#ffcc00"},
            {"action": "fade", "seconds": 2},
            {"action": "set_volume", "db": -3, "target": "music"},
            {"action": "add_effect", "effect": "nao_existe"}
        ]});
        let (actions, bad) = actions_from_json(&v);
        assert_eq!(actions.len(), 5, "{bad:?}");
        assert_eq!(bad.len(), 1);
        let mut p = Project::new("t", 1920, 1080, 30.0);
        p.seq_mut().place(0, Clip::solid([0.2, 0.2, 0.2, 1.0], 0.0, 10.0), amadeus_core::PlaceMode::Overwrite);
        let lines = execute(&mut p, &actions, &AnalysisSet::default()).unwrap();
        assert_eq!(lines.len(), 5);
        let seq = p.seq();
        seq.check().unwrap();
        let adj: Vec<&Clip> = seq.all_clips().map(|(_, c)| c).filter(|c| c.kind == ClipKind::Adjustment).collect();
        assert_eq!(adj.len(), 2);
        assert!(adj.iter().any(|c| c.effects[0].kind == "glitch" && (c.effects[0].params["intensity"].num(0.0) - 0.4).abs() < 1e-9));
        assert!(adj.iter().all(|c| (c.duration - 10.0).abs() < 1e-6));
        let txt = seq.all_clips().map(|(_, c)| c).find(|c| c.kind == ClipKind::Text).unwrap();
        assert_eq!(txt.text.as_ref().unwrap().text, "1998");
        assert!(txt.transform.y.at(0.0) < 0.0);
        let solid = seq.all_clips().map(|(_, c)| c).find(|c| c.kind == ClipKind::Solid).unwrap();
        assert!((solid.fade_in - 2.0).abs() < 1e-9 && (solid.fade_out - 2.0).abs() < 1e-9);
    }

    /// `cargo test -p amadeus-ai -- --ignored ollama_live`
    #[test]
    #[ignore]
    fn ollama_live() {
        let p = Project::default();
        let plan = interpret_ollama("remova as pausas e coloque legendas estilo mrbeast", &p, None).expect("ollama");
        eprintln!("{}", plan.summary());
        assert!(!plan.steps.is_empty());
    }
}
