//! Glue to the audio engine: effect schemas (mapped onto the render
//! `ParamDef` so one parameter editor serves both) and the playback device.

use amadeus_audio::effects::{audio_effect_def, audio_effect_defs, AudioEffectDef, AudioParamKind};
use amadeus_core::model::Effect;
use amadeus_render::{ParamDef, ParamKind};

use crate::app::EffectSchema;

fn to_schema(d: AudioEffectDef) -> EffectSchema {
    let params = d
        .params
        .into_iter()
        .map(|p| ParamDef {
            key: p.key,
            label: match &p.kind {
                AudioParamKind::Num { unit, .. } if !unit.is_empty() => format!("{} ({unit})", p.label),
                _ => p.label,
            },
            kind: match p.kind {
                AudioParamKind::Num { min, max, default, step, .. } => ParamKind::Num { min, max, default, step },
                AudioParamKind::Bool { default } => ParamKind::Bool { default },
                AudioParamKind::Choice { options, default } => ParamKind::Choice { options, default },
            },
        })
        .collect();
    EffectSchema { label: d.label, category: format!("Áudio · {}", d.category), params }
}

pub fn audio_schema(id: &str) -> Option<EffectSchema> {
    audio_effect_def(id).map(to_schema)
}

pub fn all_audio_schemas() -> Vec<(String, EffectSchema)> {
    audio_effect_defs().into_iter().map(|d| (d.id.clone(), to_schema(d))).collect()
}

pub fn new_audio_effect(id: &str) -> Option<Effect> {
    amadeus_audio::effects::new_audio_effect(id)
}
