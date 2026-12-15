//! Amadeus audio engine.
//!
//! * [`effects`]: registry of `audio.*` effects (schemas + stateful DSP).
//! * [`stretch`]: speed maps, WSOLA time-stretch, streaming pitch shift.
//! * [`mixer`]: timeline mixer (clips -> tracks -> master) with meters.
//! * [`analysis`]: offline loudness, peaks, silence, tempo, auto-ducking.
//! * [`player`]: real-time playback (cpal/WASAPI) with an audio clock.

pub mod analysis;
pub mod dsp;
pub mod effects;
pub mod mixer;
pub mod player;
pub mod stretch;

pub use effects::{
    apply_effect_offline, audio_effect_def, is_audio_effect, audio_effect_defs, new_audio_effect, new_processor, AudioEffectDef, AudioParamDef,
    AudioParamKind, AudioProcessor,
};
pub use mixer::{Meter, MeterSnapshot, Mixer, TrackMeter};
pub use player::Player;

#[cfg(test)]
mod tests;
