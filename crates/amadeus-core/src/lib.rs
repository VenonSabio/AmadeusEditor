//! Amadeus Editor core: data model, keyframes, editing operations, undo and
//! project persistence. No I/O-heavy or UI code lives here.

pub mod anim;
pub mod document;
pub mod edit;
pub mod model;

pub use anim::{Anim, Interp, Key};
pub use document::Document;
pub use edit::PlaceMode;
pub use model::*;
