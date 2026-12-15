//! Amadeus render engine: compositing, effects, transitions, text, colour,
//! LUTs and video scopes. CPU implementation parallelised with rayon.

pub mod effects;
pub mod image;
pub mod registry;
pub mod transitions;

pub use image::Image;
pub use registry::{effect_def, new_effect, registry, transition_def, EffectDef, FxContext, ParamDef, ParamKind, TransitionDef};
pub mod blur_util;
pub mod text;
pub mod color;
pub mod lut;
pub mod scopes;
pub mod compositor;
pub use compositor::Compositor;
