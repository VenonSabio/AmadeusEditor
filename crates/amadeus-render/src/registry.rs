//! Effect / transition registry: parameter schemas + processing functions.
//!
//! Every effect is described by an `EffectDef` (id, Portuguese label,
//! category, parameter definitions) and a processing function. The UI builds
//! inspectors from the schema, the AI and templates refer to effects by id,
//! and plugins add new defs at runtime via `Registry::register_effect`.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use amadeus_core::model::{Effect, Param, Params};
use amadeus_core::Anim;
use parking_lot::RwLock;

use crate::image::Image;

#[derive(Clone, Debug, PartialEq)]
pub enum ParamKind {
    Num { min: f64, max: f64, default: f64, step: f64 },
    Color { default: [f32; 4] },
    Vec2 { default: [f64; 2] },
    Bool { default: bool },
    /// options: (value, label)
    Choice { options: Vec<(String, String)>, default: String },
    Curve,
    Text { default: String },
    /// file path parameter (e.g. LUT); filter = extensions
    File { exts: Vec<String> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParamDef {
    pub key: String,
    pub label: String,
    pub kind: ParamKind,
}

impl ParamDef {
    pub fn num(key: &str, label: &str, min: f64, max: f64, default: f64) -> ParamDef {
        let step = ((max - min) / 200.0).max(0.001);
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::Num { min, max, default, step } }
    }
    pub fn color(key: &str, label: &str, default: [f32; 4]) -> ParamDef {
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::Color { default } }
    }
    pub fn vec2(key: &str, label: &str, default: [f64; 2]) -> ParamDef {
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::Vec2 { default } }
    }
    pub fn boolean(key: &str, label: &str, default: bool) -> ParamDef {
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::Bool { default } }
    }
    pub fn choice(key: &str, label: &str, options: &[(&str, &str)], default: &str) -> ParamDef {
        ParamDef {
            key: key.into(),
            label: label.into(),
            kind: ParamKind::Choice { options: options.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(), default: default.into() },
        }
    }
    pub fn curve(key: &str, label: &str) -> ParamDef {
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::Curve }
    }
    pub fn text(key: &str, label: &str, default: &str) -> ParamDef {
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::Text { default: default.into() } }
    }
    pub fn file(key: &str, label: &str, exts: &[&str]) -> ParamDef {
        ParamDef { key: key.into(), label: label.into(), kind: ParamKind::File { exts: exts.iter().map(|s| s.to_string()).collect() } }
    }

    pub fn default_param(&self) -> Param {
        match &self.kind {
            ParamKind::Num { default, .. } => Param::Num(Anim::Const(*default)),
            ParamKind::Color { default } => Param::Color(Anim::Const(*default)),
            ParamKind::Vec2 { default } => Param::Vec2(Anim::Const(*default)),
            ParamKind::Bool { default } => Param::Bool(*default),
            ParamKind::Choice { default, .. } => Param::Text(default.clone()),
            ParamKind::Curve => Param::Curve(vec![[0.0, 0.0], [1.0, 1.0]]),
            ParamKind::Text { default } => Param::Text(default.clone()),
            ParamKind::File { .. } => Param::Text(String::new()),
        }
    }
}

/// Context handed to effect functions.
pub struct FxContext<'a> {
    /// clip-local time (s) for evaluating animated params
    pub t: f64,
    /// timeline time (s), for time-based procedural effects (grain, glitch)
    pub time: f64,
    /// output scale relative to the sequence size (preview renders at <1);
    /// effects must multiply pixel-sized params (radius, offsets) by it
    pub scale: f32,
    /// sequence frame rate
    pub fps: f64,
    /// stable seed (from the effect id) for random effects
    pub seed: u64,
    pub params: &'a Params,
}

pub type EffectFn = Arc<dyn Fn(&mut Image, &FxContext) + Send + Sync>;

/// Transition function: (outgoing A, incoming B, progress 0..1) -> output.
/// A and B have the output size; A may be fully transparent (no clip before).
pub type TransitionFn = Arc<dyn Fn(&Image, &Image, f32, &FxContext) -> Image + Send + Sync>;

#[derive(Clone)]
pub struct EffectDef {
    pub id: String,
    pub label: String,
    /// e.g. "Desfoque", "Cor", "Estilizar", "Distorção", "Chave", "Luz", "Tempo", "Máscara"
    pub category: String,
    pub params: Vec<ParamDef>,
    pub apply: EffectFn,
    /// effect needs pixels outside the layer bounds (e.g. glow, shadow): the
    /// compositor pads the layer by this many sequence pixels
    pub pad: f32,
}

#[derive(Clone)]
pub struct TransitionDef {
    pub id: String,
    pub label: String,
    pub category: String,
    pub params: Vec<ParamDef>,
    pub apply: TransitionFn,
}

#[derive(Default)]
pub struct Registry {
    pub effects: BTreeMap<String, EffectDef>,
    pub transitions: BTreeMap<String, TransitionDef>,
}

static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();

/// The global registry with all built-in effects and transitions.
pub fn registry() -> &'static RwLock<Registry> {
    REGISTRY.get_or_init(|| {
        let mut r = Registry::default();
        crate::effects::register_builtin(&mut r);
        crate::transitions::register_builtin(&mut r);
        RwLock::new(r)
    })
}

impl Registry {
    pub fn register_effect(&mut self, d: EffectDef) {
        self.effects.insert(d.id.clone(), d);
    }
    pub fn register_transition(&mut self, d: TransitionDef) {
        self.transitions.insert(d.id.clone(), d);
    }
}

/// A new Effect with every parameter at its default.
pub fn new_effect(id: &str) -> Option<Effect> {
    let r = registry().read();
    let d = r.effects.get(id)?;
    let mut e = Effect::new(id);
    for p in &d.params {
        e.params.insert(p.key.clone(), p.default_param());
    }
    Some(e)
}

pub fn effect_def(id: &str) -> Option<EffectDef> {
    registry().read().effects.get(id).cloned()
}

pub fn transition_def(id: &str) -> Option<TransitionDef> {
    registry().read().transitions.get(id).cloned()
}

/// Fill missing params of an effect with defaults (older projects, plugins).
pub fn complete_params(e: &mut Effect) {
    if let Some(d) = effect_def(&e.kind) {
        for p in &d.params {
            e.params.entry(p.key.clone()).or_insert_with(|| p.default_param());
        }
    }
}

/// Stable 64-bit seed from a string id.
pub fn seed_of(id: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in id.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
