//! amadeus-export: rendering a timeline to files.
//!
//! The app supplies pictures and sound through [`FrameSource`] and
//! [`AudioSource`]; this crate encodes them:
//!
//! * MP4 / MOV / MKV / WebM and audio-only MP3 / M4A / FLAC / Opus through
//!   FFmpeg (feature `ffmpeg`, on by default): H.264, HEVC, AV1, ProRes, VP9,
//!   NVENC when available with automatic fallback to software encoders.
//! * GIF (per-frame NeuQuant palettes + dithering), PNG/JPG sequences
//!   (parallel writes) and WAV natively.
//! * [`RenderQueue`]: background jobs with progress, ETA and cancel.
//! * [`subtitles`]: SRT / WebVTT / ASS read and write.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{bail, Result};

#[cfg(feature = "ffmpeg")]
mod ff;
mod native;
mod queue;
mod settings;
pub mod subtitles;
#[cfg(test)]
mod tests;

pub use native::sequence_path;
pub use queue::{JobInfo, JobSources, JobStatus, RenderQueue};
pub use settings::{estimate_size, presets, AudioCodec, Container, ExportSettings, PixelFormat, Preset, RateControl, VideoCodec};

/// Pictures of the timeline. `frame(t)` returns RGBA8 (straight alpha),
/// `size().0 * size().1 * 4` bytes, for timeline time `t` in seconds.
pub trait FrameSource: Send {
    fn size(&self) -> (u32, u32);
    fn frame(&mut self, t: f64) -> Vec<u8>;
}

/// Sound of the timeline: `frames` stereo frames (interleaved f32) starting
/// at timeline time `t0`, at `rate` Hz.
pub trait AudioSource: Send {
    fn render(&mut self, t0: f64, frames: usize, rate: u32) -> Vec<f32>;
}

/// Error returned when an export is cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("exportação cancelada")
    }
}
impl std::error::Error for Cancelled {}

pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Cancelled>().is_some()
}

pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(Cancelled.into())
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExportProgress {
    /// frames done (samples for audio-only exports)
    pub done: u64,
    pub total: u64,
    pub fraction: f32,
    /// frames per second achieved (0 for audio-only)
    pub fps: f64,
    pub elapsed_secs: f64,
    pub eta_secs: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ExportReport {
    /// files written (one, or every image of a sequence)
    pub outputs: Vec<PathBuf>,
    pub video_encoder: Option<String>,
    pub audio_encoder: Option<String>,
    pub frames: u64,
    pub elapsed_secs: f64,
    pub fps: f64,
}

/// Time plan of one export.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Job {
    pub start: f64,
    pub end: f64,
    pub fps: f64,
    pub frames: u64,
}

impl Job {
    pub fn time_of(&self, i: u64) -> f64 {
        self.start + i as f64 / self.fps
    }
}

pub(crate) struct ProgressTracker<'a> {
    total: u64,
    video: bool,
    t0: Instant,
    last: Option<Instant>,
    cb: &'a mut dyn FnMut(&ExportProgress),
}

impl<'a> ProgressTracker<'a> {
    fn new(total: u64, video: bool, cb: &'a mut dyn FnMut(&ExportProgress)) -> Self {
        ProgressTracker { total, video, t0: Instant::now(), last: None, cb }
    }
    pub fn update(&mut self, done: u64) {
        let now = Instant::now();
        // at most ~30 callbacks per second, plus the final one
        if done < self.total {
            if let Some(l) = self.last {
                if now.duration_since(l).as_secs_f64() < 0.033 {
                    return;
                }
            }
        }
        self.last = Some(now);
        let el = now.duration_since(self.t0).as_secs_f64().max(1e-9);
        let rate = done as f64 / el;
        let p = ExportProgress {
            done,
            total: self.total,
            fraction: if self.total == 0 { 1.0 } else { (done as f64 / self.total as f64).min(1.0) as f32 },
            fps: if self.video { rate } else { 0.0 },
            elapsed_secs: el,
            eta_secs: if rate > 0.0 { self.total.saturating_sub(done) as f64 / rate } else { 0.0 },
        };
        (self.cb)(&p);
    }
    fn elapsed(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

/// Get one frame from the source, checked and resized to (w, h).
pub(crate) fn fetch_frame(src: &mut dyn FrameSource, t: f64, w: u32, h: u32) -> Result<Vec<u8>> {
    let (sw, sh) = src.size();
    let data = src.frame(t);
    if data.len() != (sw as usize * sh as usize * 4) {
        bail!("FrameSource devolveu {} bytes para {sw}x{sh}", data.len());
    }
    if (sw, sh) == (w, h) {
        return Ok(data);
    }
    let img = image::RgbaImage::from_raw(sw, sh, data).expect("size checked");
    let filter = if w < sw && h < sh { image::imageops::FilterType::Triangle } else { image::imageops::FilterType::CatmullRom };
    Ok(image::imageops::resize(&img, w, h, filter).into_raw())
}

struct Silence;
impl AudioSource for Silence {
    fn render(&mut self, _t0: f64, frames: usize, _rate: u32) -> Vec<f32> {
        vec![0.0; frames * 2]
    }
}

/// Encoders usable on this machine (hardware ones are opened once to check
/// the driver/GPU; the result is cached). Native writers are listed as
/// `gif`, `png`, `jpeg`, `wav`.
pub fn available_encoders() -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    #[cfg(feature = "ffmpeg")]
    {
        use amadeus_media::ffmpeg::encoder_available;
        for e in [
            "h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265", "libsvtav1", "prores_ks", "libvpx-vp9", "aac", "libopus", "flac",
            "libmp3lame", "pcm_s16le", "pcm_s24le",
        ] {
            if encoder_available(e) {
                v.push(e.to_string());
            }
        }
    }
    v.extend(["gif", "png", "jpeg", "wav"].map(String::from));
    v
}

/// Render `[range]` of a timeline of `duration` seconds to `output`.
///
/// `video` is required for video containers (ignored for audio-only ones);
/// without `audio` the file has no sound track (audio-only formats get
/// silence). On error or cancel the partial output is deleted; a cancel
/// returns an error for which [`is_cancelled`] is true.
pub fn export(
    settings: &ExportSettings,
    output: &Path,
    duration: f64,
    video: Option<&mut dyn FrameSource>,
    audio: Option<&mut dyn AudioSource>,
    progress: &mut dyn FnMut(&ExportProgress),
    cancel: &AtomicBool,
) -> Result<ExportReport> {
    let s = settings.normalized();
    let (start, end) = s.span(duration);
    if end - start <= 0.0 {
        bail!("intervalo de exportação vazio");
    }
    let job = Job { start, end, fps: s.fps, frames: s.frame_count(duration) };
    let c = s.container;
    if c.has_video() && video.is_none() {
        bail!("{} precisa de vídeo", c.label());
    }
    if let Some(dir) = output.parent() {
        if !dir.as_os_str().is_empty() && !dir.exists() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let mut report = ExportReport::default();
    let mut files: Vec<PathBuf> = Vec::new();
    let audio_total = ((end - start) * s.sample_rate as f64).round() as u64;
    let total = if c.is_audio_only() { audio_total } else { job.frames };
    let mut tr = ProgressTracker::new(total, !c.is_audio_only(), progress);
    let mut silence = Silence;

    let result: Result<u64> = match c {
        Container::Gif => native::export_gif(&s, output, &job, video.unwrap(), &mut tr, cancel),
        Container::PngSeq | Container::JpgSeq => native::export_sequence(&s, output, &job, video.unwrap(), &mut tr, cancel, &mut files),
        Container::Wav => {
            let a: &mut dyn AudioSource = match audio {
                Some(a) => a,
                None => &mut silence,
            };
            native::export_wav(&s, output, &job, a, &mut tr, cancel)
        }
        _ => {
            #[cfg(feature = "ffmpeg")]
            {
                let audio: Option<&mut dyn AudioSource> = match audio {
                    Some(a) => Some(a),
                    None if c.is_audio_only() => Some(&mut silence),
                    None => None,
                };
                ff::export_ffmpeg(&s, output, &job, video, audio, &mut tr, cancel).map(|(v, a, n)| {
                    report.video_encoder = v;
                    report.audio_encoder = a;
                    n
                })
            }
            #[cfg(not(feature = "ffmpeg"))]
            {
                let _ = (video, audio);
                Err(anyhow::anyhow!("{} precisa do FFmpeg (compile com a feature \"ffmpeg\")", c.label()))
            }
        }
    };
    match result {
        Ok(n) => {
            tr.update(total);
            report.frames = if c.is_audio_only() { 0 } else { n };
            report.elapsed_secs = tr.elapsed();
            report.fps = if c.is_audio_only() { 0.0 } else { n as f64 / report.elapsed_secs.max(1e-9) };
            report.outputs = if c.is_image_sequence() { files } else { vec![output.to_path_buf()] };
            if c == Container::Gif {
                report.video_encoder = Some("gif".into());
            } else if c.is_image_sequence() {
                report.video_encoder = Some(c.extension().into());
            } else if c == Container::Wav {
                report.audio_encoder = Some("wav".into());
            }
            Ok(report)
        }
        Err(e) => {
            if c.is_image_sequence() {
                // written frames, including those of an unfinished batch
                for f in &files {
                    let _ = std::fs::remove_file(f);
                }
                for i in files.len() as u64..job.frames {
                    if std::fs::remove_file(sequence_path(output, i, c.extension())).is_err() && i > files.len() as u64 + 256 {
                        break;
                    }
                }
            } else {
                let _ = std::fs::remove_file(output);
            }
            Err(e)
        }
    }
}
