//! Audio effect registry: parameter schemas (for inspectors, AI and presets)
//! and stateful processors. Every id is prefixed with `audio.`.

use amadeus_core::anim::Anim;
use amadeus_core::model::{Effect, Param, Params, ParamsExt};

mod basic;
mod color;
mod denoise;
mod dynamics;
mod modulation;
mod pitch;
mod space;
mod voice;

pub use basic::{BassBoost, Eq, Gain, Rumble, StereoWidth};
pub use color::{Bitcrusher, Distortion};
pub use denoise::NoiseReduction;
pub use dynamics::{Compressor, DeEsser, Expander, Gate, Limiter};
pub use modulation::{Chorus, Flanger, Phaser};
pub use pitch::PitchShift;
pub use space::{Delay, Reverb};
pub use voice::VoiceEnhance;

/// A stateful audio processor. Buffers are stereo interleaved f32.
pub trait AudioProcessor: Send {
    /// Process `buf` in place. `t_local` is the owner-local time (s) at the
    /// first frame, used to evaluate animated parameters.
    fn process(&mut self, buf: &mut [f32], rate: u32, params: &Params, t_local: f64);
    /// Clear all internal state (delay lines, envelopes, FFT queues).
    fn reset(&mut self);
    /// Processing delay in frames. Valid after `configure`.
    fn latency(&self) -> usize {
        0
    }
    /// Called before `latency()` is queried and before processing starts, so
    /// processors whose latency depends on parameters/rate can size buffers.
    fn configure(&mut self, _rate: u32, _params: &Params, _t: f64) {}
}

#[derive(Clone, Debug, PartialEq)]
pub enum AudioParamKind {
    Num { min: f64, max: f64, default: f64, step: f64, unit: String },
    Bool { default: bool },
    /// options: (value, label); stored as `Param::Text(value)`
    Choice { options: Vec<(String, String)>, default: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioParamDef {
    pub key: String,
    pub label: String,
    pub kind: AudioParamKind,
}

impl AudioParamDef {
    pub fn num(key: &str, label: &str, min: f64, max: f64, default: f64, unit: &str) -> AudioParamDef {
        let step = ((max - min) / 200.0).max(0.001);
        AudioParamDef { key: key.into(), label: label.into(), kind: AudioParamKind::Num { min, max, default, step, unit: unit.into() } }
    }
    pub fn boolean(key: &str, label: &str, default: bool) -> AudioParamDef {
        AudioParamDef { key: key.into(), label: label.into(), kind: AudioParamKind::Bool { default } }
    }
    pub fn choice(key: &str, label: &str, options: &[(&str, &str)], default: &str) -> AudioParamDef {
        AudioParamDef {
            key: key.into(),
            label: label.into(),
            kind: AudioParamKind::Choice {
                options: options.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
                default: default.into(),
            },
        }
    }
    pub fn default_param(&self) -> Param {
        match &self.kind {
            AudioParamKind::Num { default, .. } => Param::Num(Anim::Const(*default)),
            AudioParamKind::Bool { default } => Param::Bool(*default),
            AudioParamKind::Choice { default, .. } => Param::Text(default.clone()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioEffectDef {
    pub id: String,
    pub label: String,
    pub category: String,
    pub params: Vec<AudioParamDef>,
}

fn def(id: &str, label: &str, category: &str, params: Vec<AudioParamDef>) -> AudioEffectDef {
    AudioEffectDef { id: id.into(), label: label.into(), category: category.into(), params }
}

type P = AudioParamDef;

/// All built-in audio effects with their parameter schemas.
pub fn audio_effect_defs() -> Vec<AudioEffectDef> {
    const DYN: &str = "Dinâmica";
    const EQ: &str = "EQ e filtros";
    const SPACE: &str = "Espaço";
    const MOD: &str = "Modulação";
    const DIST: &str = "Distorção";
    const PITCH: &str = "Tom";
    const STEREO: &str = "Estéreo";
    const REST: &str = "Restauração";
    const UTIL: &str = "Utilidade";
    const PRESET: &str = "Predefinições";
    vec![
        def("audio.gain", "Ganho", UTIL, vec![P::num("gain_db", "Ganho", -60.0, 24.0, 0.0, "dB"), P::boolean("invert", "Inverter fase", false)]),
        def(
            "audio.eq",
            "Equalizador paramétrico",
            EQ,
            vec![
                P::boolean("hpf_on", "Passa-altas", false),
                P::num("hpf_freq", "Passa-altas: frequência", 20.0, 1000.0, 80.0, "Hz"),
                P::num("low_freq", "Graves (shelf): frequência", 20.0, 1000.0, 120.0, "Hz"),
                P::num("low_gain", "Graves (shelf): ganho", -24.0, 24.0, 0.0, "dB"),
                P::num("p1_freq", "Banda 1: frequência", 20.0, 20000.0, 250.0, "Hz"),
                P::num("p1_gain", "Banda 1: ganho", -24.0, 24.0, 0.0, "dB"),
                P::num("p1_q", "Banda 1: Q", 0.1, 10.0, 1.0, ""),
                P::num("p2_freq", "Banda 2: frequência", 20.0, 20000.0, 1000.0, "Hz"),
                P::num("p2_gain", "Banda 2: ganho", -24.0, 24.0, 0.0, "dB"),
                P::num("p2_q", "Banda 2: Q", 0.1, 10.0, 1.0, ""),
                P::num("p3_freq", "Banda 3: frequência", 20.0, 20000.0, 4000.0, "Hz"),
                P::num("p3_gain", "Banda 3: ganho", -24.0, 24.0, 0.0, "dB"),
                P::num("p3_q", "Banda 3: Q", 0.1, 10.0, 1.0, ""),
                P::num("high_freq", "Agudos (shelf): frequência", 1000.0, 20000.0, 8000.0, "Hz"),
                P::num("high_gain", "Agudos (shelf): ganho", -24.0, 24.0, 0.0, "dB"),
                P::boolean("lpf_on", "Passa-baixas", false),
                P::num("lpf_freq", "Passa-baixas: frequência", 1000.0, 22000.0, 18000.0, "Hz"),
            ],
        ),
        def(
            "audio.compressor",
            "Compressor",
            DYN,
            vec![
                P::num("threshold", "Limiar", -60.0, 0.0, -18.0, "dB"),
                P::num("ratio", "Razão", 1.0, 20.0, 4.0, ":1"),
                P::num("attack", "Ataque", 0.1, 200.0, 10.0, "ms"),
                P::num("release", "Liberação", 5.0, 2000.0, 120.0, "ms"),
                P::num("knee", "Joelho", 0.0, 24.0, 6.0, "dB"),
                P::num("makeup", "Ganho de compensação", -12.0, 24.0, 0.0, "dB"),
            ],
        ),
        def(
            "audio.limiter",
            "Limitador",
            DYN,
            vec![
                P::num("input", "Ganho de entrada", 0.0, 24.0, 0.0, "dB"),
                P::num("ceiling", "Teto", -24.0, 0.0, -1.0, "dB"),
                P::num("lookahead", "Antecipação", 0.0, 20.0, 5.0, "ms"),
                P::num("release", "Liberação", 5.0, 1000.0, 80.0, "ms"),
            ],
        ),
        def(
            "audio.gate",
            "Noise gate",
            DYN,
            vec![
                P::num("threshold", "Limiar", -90.0, 0.0, -50.0, "dB"),
                P::num("attack", "Ataque", 0.1, 50.0, 1.0, "ms"),
                P::num("hold", "Retenção", 0.0, 500.0, 50.0, "ms"),
                P::num("release", "Liberação", 5.0, 2000.0, 100.0, "ms"),
                P::num("range", "Atenuação", -90.0, 0.0, -80.0, "dB"),
            ],
        ),
        def(
            "audio.expander",
            "Expansor",
            DYN,
            vec![
                P::num("threshold", "Limiar", -80.0, 0.0, -40.0, "dB"),
                P::num("ratio", "Razão", 1.0, 10.0, 2.0, ":1"),
                P::num("attack", "Ataque", 0.1, 100.0, 2.0, "ms"),
                P::num("release", "Liberação", 5.0, 2000.0, 150.0, "ms"),
                P::num("range", "Atenuação máxima", -60.0, 0.0, -30.0, "dB"),
            ],
        ),
        def(
            "audio.deesser",
            "De-esser",
            DYN,
            vec![
                P::num("freq", "Frequência", 2000.0, 12000.0, 6000.0, "Hz"),
                P::num("threshold", "Limiar", -60.0, 0.0, -30.0, "dB"),
                P::num("ratio", "Razão", 1.0, 20.0, 4.0, ":1"),
                P::num("max_reduction", "Redução máxima", 0.0, 24.0, 10.0, "dB"),
            ],
        ),
        def(
            "audio.reverb",
            "Reverberação",
            SPACE,
            vec![
                P::num("size", "Tamanho da sala", 0.0, 1.0, 0.6, ""),
                P::num("damping", "Amortecimento", 0.0, 1.0, 0.5, ""),
                P::num("wet", "Sinal processado", 0.0, 1.0, 0.3, ""),
                P::num("dry", "Sinal original", 0.0, 1.0, 1.0, ""),
                P::num("predelay", "Pré-atraso", 0.0, 200.0, 10.0, "ms"),
                P::num("width", "Largura", 0.0, 1.0, 1.0, ""),
            ],
        ),
        def(
            "audio.delay",
            "Delay / eco",
            SPACE,
            vec![
                P::num("time", "Tempo", 1.0, 2000.0, 350.0, "ms"),
                P::num("feedback", "Realimentação", 0.0, 0.95, 0.4, ""),
                P::num("mix", "Mistura", 0.0, 1.0, 0.3, ""),
                P::boolean("ping_pong", "Pingue-pongue", false),
                P::num("tone", "Tom (passa-baixas)", 500.0, 20000.0, 8000.0, "Hz"),
            ],
        ),
        def(
            "audio.chorus",
            "Chorus",
            MOD,
            vec![
                P::num("rate", "Velocidade", 0.05, 5.0, 0.8, "Hz"),
                P::num("depth", "Profundidade", 0.0, 10.0, 3.0, "ms"),
                P::num("delay", "Atraso", 5.0, 40.0, 15.0, "ms"),
                P::num("mix", "Mistura", 0.0, 1.0, 0.5, ""),
            ],
        ),
        def(
            "audio.flanger",
            "Flanger",
            MOD,
            vec![
                P::num("rate", "Velocidade", 0.05, 5.0, 0.25, "Hz"),
                P::num("depth", "Profundidade", 0.0, 5.0, 2.0, "ms"),
                P::num("delay", "Atraso", 0.1, 10.0, 1.0, "ms"),
                P::num("feedback", "Realimentação", -0.95, 0.95, 0.5, ""),
                P::num("mix", "Mistura", 0.0, 1.0, 0.5, ""),
            ],
        ),
        def(
            "audio.phaser",
            "Phaser",
            MOD,
            vec![
                P::num("rate", "Velocidade", 0.05, 5.0, 0.5, "Hz"),
                P::num("depth", "Profundidade", 0.0, 1.0, 0.7, ""),
                P::num("center", "Frequência central", 200.0, 5000.0, 1000.0, "Hz"),
                P::choice("stages", "Estágios", &[("4", "4"), ("6", "6"), ("8", "8"), ("12", "12")], "6"),
                P::num("feedback", "Realimentação", 0.0, 0.95, 0.5, ""),
                P::num("mix", "Mistura", 0.0, 1.0, 0.5, ""),
            ],
        ),
        def(
            "audio.distortion",
            "Distorção / saturação",
            DIST,
            vec![
                P::choice(
                    "mode",
                    "Tipo",
                    &[("soft", "Saturação suave"), ("hard", "Corte duro"), ("tube", "Válvula"), ("fold", "Dobra de onda")],
                    "soft",
                ),
                P::num("drive", "Drive", 0.0, 48.0, 12.0, "dB"),
                P::num("tone", "Tom", 500.0, 20000.0, 12000.0, "Hz"),
                P::num("mix", "Mistura", 0.0, 1.0, 1.0, ""),
                P::num("output", "Saída", -24.0, 12.0, -6.0, "dB"),
            ],
        ),
        def(
            "audio.bitcrusher",
            "Bitcrusher",
            DIST,
            vec![
                P::num("bits", "Bits", 1.0, 24.0, 8.0, "bits"),
                P::num("downsample", "Redução de amostragem", 1.0, 50.0, 4.0, "x"),
                P::num("mix", "Mistura", 0.0, 1.0, 1.0, ""),
            ],
        ),
        def(
            "audio.pitch_shift",
            "Alterar tom",
            PITCH,
            vec![
                P::num("semitones", "Semitons", -24.0, 24.0, 0.0, "st"),
                P::num("cents", "Centésimos", -100.0, 100.0, 0.0, "ct"),
                P::num("mix", "Mistura", 0.0, 1.0, 1.0, ""),
            ],
        ),
        def(
            "audio.stereo",
            "Largura estéreo / balanço",
            STEREO,
            vec![
                P::num("width", "Largura", 0.0, 2.0, 1.0, ""),
                P::num("balance", "Balanço", -1.0, 1.0, 0.0, ""),
                P::boolean("swap", "Trocar canais", false),
                P::boolean("mono", "Mono", false),
            ],
        ),
        def(
            "audio.bass_boost",
            "Reforço de graves",
            EQ,
            vec![P::num("freq", "Frequência", 40.0, 250.0, 100.0, "Hz"), P::num("gain", "Ganho", 0.0, 18.0, 6.0, "dB")],
        ),
        def("audio.rumble_filter", "Filtro de ronco (passa-altas)", REST, vec![P::num("freq", "Frequência de corte", 20.0, 200.0, 80.0, "Hz")]),
        def(
            "audio.noise_reduction",
            "Redução de ruído",
            REST,
            vec![
                P::num("strength", "Intensidade", 0.0, 1.0, 0.7, ""),
                P::num("reduction", "Redução máxima", 0.0, 48.0, 24.0, "dB"),
                P::num("sensitivity", "Sensibilidade", 0.0, 12.0, 6.0, "dB"),
            ],
        ),
        def(
            "audio.voice_enhance",
            "Realçar voz",
            PRESET,
            vec![
                P::num("amount", "Intensidade", 0.0, 1.0, 0.7, ""),
                P::num("hpf", "Passa-altas", 40.0, 200.0, 90.0, "Hz"),
                P::num("presence", "Presença", 0.0, 10.0, 3.0, "dB"),
                P::num("compression", "Compressão", 0.0, 1.0, 0.6, ""),
                P::boolean("deess", "De-esser", true),
            ],
        ),
    ]
}

/// Schema of one effect.
pub fn audio_effect_def(id: &str) -> Option<AudioEffectDef> {
    audio_effect_defs().into_iter().find(|d| d.id == id)
}

/// New effect instance with all parameters at their defaults.
pub fn new_audio_effect(id: &str) -> Option<Effect> {
    let d = audio_effect_def(id)?;
    let mut e = Effect::new(id);
    for p in &d.params {
        e.params.insert(p.key.clone(), p.default_param());
    }
    Some(e)
}

/// Processor for an effect kind (`Effect::kind`).
pub fn new_processor(kind: &str) -> Option<Box<dyn AudioProcessor>> {
    Some(match kind {
        "audio.gain" => Box::new(Gain::default()),
        "audio.eq" => Box::new(Eq::default()),
        "audio.compressor" => Box::new(Compressor::default()),
        "audio.limiter" => Box::new(Limiter::default()),
        "audio.gate" => Box::new(Gate::default()),
        "audio.expander" => Box::new(Expander::default()),
        "audio.deesser" => Box::new(DeEsser::default()),
        "audio.reverb" => Box::new(Reverb::default()),
        "audio.delay" => Box::new(Delay::default()),
        "audio.chorus" => Box::new(Chorus::default()),
        "audio.flanger" => Box::new(Flanger::default()),
        "audio.phaser" => Box::new(Phaser::default()),
        "audio.distortion" => Box::new(Distortion::default()),
        "audio.bitcrusher" => Box::new(Bitcrusher::default()),
        "audio.pitch_shift" => Box::new(PitchShift::default()),
        "audio.stereo" => Box::new(StereoWidth::default()),
        "audio.bass_boost" => Box::new(BassBoost::default()),
        "audio.rumble_filter" => Box::new(Rumble::default()),
        "audio.noise_reduction" => Box::new(NoiseReduction::default()),
        "audio.voice_enhance" => Box::new(VoiceEnhance::default()),
        _ => return None,
    })
}

/// Whether `kind` is a built-in audio effect with a processor.
pub fn is_audio_effect(kind: &str) -> bool {
    matches!(
        kind,
        "audio.gain"
            | "audio.eq"
            | "audio.compressor"
            | "audio.limiter"
            | "audio.gate"
            | "audio.expander"
            | "audio.deesser"
            | "audio.reverb"
            | "audio.delay"
            | "audio.chorus"
            | "audio.flanger"
            | "audio.phaser"
            | "audio.distortion"
            | "audio.bitcrusher"
            | "audio.pitch_shift"
            | "audio.stereo"
            | "audio.bass_boost"
            | "audio.rumble_filter"
            | "audio.noise_reduction"
            | "audio.voice_enhance"
    )
}

/// Run one effect over a whole buffer with a fresh processor (offline helper).
pub fn apply_effect_offline(effect: &Effect, buf: &mut [f32], rate: u32) -> bool {
    match new_processor(&effect.kind) {
        Some(mut p) => {
            p.configure(rate, &effect.params, 0.0);
            p.process(buf, rate, &effect.params, 0.0);
            true
        }
        None => false,
    }
}

// ---------------------------------------------------------------- param helpers

#[inline]
pub(crate) fn num(p: &Params, k: &str, t: f64, d: f64) -> f64 {
    p.num_or(k, t, d)
}

#[inline]
pub(crate) fn flag(p: &Params, k: &str, d: bool) -> bool {
    p.bool_or(k, d)
}

#[inline]
pub(crate) fn choice<'a>(p: &'a Params, k: &str, d: &'a str) -> &'a str {
    p.text_or(k, d)
}

/// Per-sample one-pole parameter smoother (avoids zipper noise).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Smooth {
    pub v: f64,
    init: bool,
}

impl Default for Smooth {
    fn default() -> Self {
        Smooth { v: 0.0, init: false }
    }
}

impl Smooth {
    #[inline]
    pub fn next(&mut self, target: f64, coef: f64) -> f64 {
        if !self.init {
            self.v = target;
            self.init = true;
        }
        self.v = target + coef * (self.v - target);
        self.v
    }
    pub fn reset(&mut self) {
        self.init = false;
    }
}
