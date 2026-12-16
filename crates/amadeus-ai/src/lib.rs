//! Amadeus AI: analysis, transcription, vision and automatic editing.
//!
//! * [`jobs`] — background jobs (progress, status, cancel) and the on-disk
//!   result cache keyed by file version + parameters.
//! * [`hardware`] — GPU/VRAM/CPU/RAM detection and backend defaults.
//! * [`transcribe`] — faster-whisper sidecar (`tools/ai/transcribe.py`),
//!   word timestamps, heuristic speaker labels.
//! * [`analysis`] — pure-Rust silences, loudness (BS.1770), onsets/BPM,
//!   scene cuts, motion, moment scoring, filler words and bad takes.
//! * [`vision`] — phase-correlation motion, stabilization, NCC tracking,
//!   subject detection (face sidecar / saliency) and reframe paths.
//! * [`separation`] — Demucs sidecar (`tools/ai/separate.py`) for stems.
//! * [`edit_ops`] — project operations (smart cut, captions, zooms, beat
//!   sync, music + ducking, shorts, montages, looks, speed, loudness).
//! * [`auto_editor`] — analysis gathering + the full automatic edit.
//! * [`assistant`] — natural-language commands → typed actions (rules or
//!   Ollama) → executed on the project.
//!
//! Operations are pure functions over `amadeus_core::Project`; the UI wraps
//! them in `Document::edit` so each one is a single undo step.

pub mod analysis;
pub mod assistant;
pub mod auto_editor;
pub mod edit_ops;
pub mod hardware;
pub mod jobs;
pub mod separation;
pub mod sidecar;
pub mod transcribe;
pub mod vision;

pub use assistant::{execute, interpret, parse_rules, Action, Interpreter, Ollama, Plan, EFFECT_CATALOG};
pub use auto_editor::{analyze_media, analyze_project, auto_edit, AnalysisSet, AnalyzeOptions, AutoEditOptions, AutoEditReport, MediaAnalysis, Needs};
pub use edit_ops::{Aspect, CaptionPreset};
pub use jobs::{Job, JobCtx};
pub use transcribe::{Transcript, TranscribeOptions};
