//! File classification and probing into `MediaItem`s.

use std::path::Path;

use amadeus_core::model::{MediaItem, MediaKind};
use anyhow::{bail, Result};

pub const VIDEO_EXTS: &[&str] = &[
    "mp4", "mov", "mkv", "avi", "webm", "m4v", "mxf", "mts", "m2ts", "ts", "flv", "wmv", "mpg", "mpeg", "3gp", "ogv", "gifv", "y4m",
];
pub const AUDIO_EXTS: &[&str] = &["mp3", "wav", "flac", "aac", "ogg", "oga", "opus", "m4a", "aif", "aiff", "wma", "caf", "alac"];
pub const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif", "tga", "ico", "qoi", "hdr", "exr", "svg", "svgz"];
pub const SUBTITLE_EXTS: &[&str] = &["srt", "vtt", "ass", "ssa"];
pub const FONT_EXTS: &[&str] = &["ttf", "otf", "ttc", "otc"];
pub const LUT_EXTS: &[&str] = &["cube", "3dl"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileClass {
    Video,
    Audio,
    Image,
    Subtitle,
    Font,
    Lut,
    Project,
    Unknown,
}

pub fn classify_path(path: &str) -> FileClass {
    let ext = Path::new(path).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let e = ext.as_str();
    if VIDEO_EXTS.contains(&e) {
        FileClass::Video
    } else if AUDIO_EXTS.contains(&e) {
        FileClass::Audio
    } else if IMAGE_EXTS.contains(&e) {
        FileClass::Image
    } else if SUBTITLE_EXTS.contains(&e) {
        FileClass::Subtitle
    } else if FONT_EXTS.contains(&e) {
        FileClass::Font
    } else if LUT_EXTS.contains(&e) {
        FileClass::Lut
    } else if e == "amadeus" {
        FileClass::Project
    } else {
        FileClass::Unknown
    }
}

/// Build a MediaItem for a file (does not add it to a project).
pub fn probe(path: &str) -> Result<MediaItem> {
    let p = Path::new(path);
    if !p.exists() {
        bail!("arquivo não encontrado: {path}");
    }
    let mut m = MediaItem {
        path: path.to_string(),
        name: p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default(),
        size_bytes: std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
        ..Default::default()
    };
    match classify_path(path) {
        FileClass::Image => {
            let (w, h) = crate::image_src::image_size(path)?;
            m.kind = MediaKind::Image;
            m.width = w;
            m.height = h;
            m.has_video = true;
            m.duration = 0.0;
            m.codec = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        }
        FileClass::Audio => {
            m.kind = MediaKind::Audio;
            #[cfg(feature = "ffmpeg")]
            if let Ok(i) = crate::ffmpeg::probe(path) {
                m.duration = i.duration;
                m.has_audio = i.has_audio;
                m.audio_channels = i.channels;
                m.sample_rate = i.sample_rate;
                m.codec = i.audio_codec;
                return Ok(m);
            }
            let a = crate::audio::probe_audio(path)?;
            m.has_audio = true;
            m.duration = a.duration;
            m.audio_channels = a.channels;
            m.sample_rate = a.sample_rate;
            m.codec = a.codec;
        }
        FileClass::Video | FileClass::Unknown => {
            m.kind = MediaKind::Video;
            #[cfg(feature = "ffmpeg")]
            {
                let i = crate::ffmpeg::probe(path)?;
                m.duration = i.duration;
                m.width = i.width;
                m.height = i.height;
                m.fps = i.fps;
                m.has_video = i.has_video;
                m.has_audio = i.has_audio;
                m.audio_channels = i.channels;
                m.sample_rate = i.sample_rate;
                m.codec = i.video_codec;
                m.rotation = i.rotation;
                if !m.has_video && m.has_audio {
                    m.kind = MediaKind::Audio;
                }
                return Ok(m);
            }
            #[cfg(not(feature = "ffmpeg"))]
            {
                // Without FFmpeg we can still read the audio of most containers.
                m.has_video = true;
                if let Ok(a) = crate::audio::probe_audio(path) {
                    m.has_audio = true;
                    m.duration = a.duration;
                    m.audio_channels = a.channels;
                    m.sample_rate = a.sample_rate;
                }
                m.codec = "(sem backend de vídeo)".into();
            }
        }
        FileClass::Subtitle | FileClass::Font | FileClass::Lut | FileClass::Project => {
            bail!("não é um arquivo de mídia: {path}")
        }
    }
    Ok(m)
}
