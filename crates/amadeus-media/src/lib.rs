//! Media layer: probing, decoding and caching of video, audio and images.
//!
//! * Images: `image` crate (PNG, JPEG, WebP, BMP, TIFF, GIF, TGA, EXR...) and
//!   `resvg` for SVG.
//! * Audio: Symphonia, pure Rust (MP3, WAV, FLAC, AAC/M4A, OGG/Vorbis, AIFF,
//!   and the audio of MP4/MOV/MKV/WebM files).
//! * Video: FFmpeg (feature `ffmpeg`), hardware decoding when available.
//!
//! `MediaPool` is the shared, thread-safe entry point used by the renderer,
//! the audio mixer, exporters and the UI.

pub mod audio;
pub mod frame;
pub mod image_src;
pub mod pool;
pub mod probe;
pub mod waveform;

#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;

pub use frame::VideoFrame;
pub use pool::{MediaPool, PoolConfig};
pub use probe::{classify_path, probe, FileClass, AUDIO_EXTS, IMAGE_EXTS, SUBTITLE_EXTS, VIDEO_EXTS};
pub use waveform::Peaks;

/// Whether the FFmpeg backend was compiled in.
pub const HAS_FFMPEG: bool = cfg!(feature = "ffmpeg");

/// Cache directory for thumbnails, waveforms and proxies.
pub fn cache_dir() -> std::path::PathBuf {
    let d = amadeus_core::document::app_data_dir().join("cache");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Stable key for a file version (path + size + mtime).
pub fn file_key(path: &str) -> String {
    let meta = std::fs::metadata(path).ok();
    let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let h = blake3::hash(format!("{path}|{size}|{mtime}").as_bytes());
    h.to_hex()[..24].to_string()
}
