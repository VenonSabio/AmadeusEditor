//! Editing proxies: small H.264 + AAC MP4s with 1 s GOPs and no B-frames,
//! so scrubbing decodes few frames per seek.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{bail, Result};

use super::{encoder_available, probe, AudioEncoderConfig, AudioReader, MediaWriter, VideoDecoder, VideoEncoderConfig};

const PROXY_RATE: u32 = 48000;

fn proxy_video_cfg(encoder: &str, w: u32, h: u32, fps: f64) -> VideoEncoderConfig {
    let gop = fps.round().max(1.0) as u32;
    let mut c = VideoEncoderConfig::new(encoder, w, h, fps);
    c.gop = Some(gop);
    c.max_b_frames = Some(0);
    if encoder.contains("nvenc") {
        c = c.opt("preset", "p3").opt("rc", "vbr").opt("cq", 27).opt("bf", 0);
        c.bitrate_kbps = Some(0);
    } else {
        c = c.opt("preset", "ultrafast").opt("crf", 24).opt("tune", "fastdecode");
    }
    c
}

/// Transcode `src` into a proxy at `dst` (`height` lines, e.g. 540 or 720;
/// never upscaled). Uses NVENC when it opens, else libx264 ultrafast.
/// `progress` gets 0..1; setting `cancel` stops within a frame and removes
/// the partial file.
pub fn make_proxy(src: &str, dst: &str, height: u32, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<()> {
    let info = probe(src)?;
    if !info.has_video {
        bail!("sem vídeo para gerar proxy: {src}");
    }
    let h = (height.min(info.height).max(2) / 2) * 2;
    let w = (((info.width as f64 * h as f64 / info.height.max(1) as f64) / 2.0).round() as u32 * 2).max(2);
    let fps = if info.fps > 0.0 { info.fps } else { 30.0 };
    let duration = if info.duration > 0.0 { info.duration } else { 1.0 / fps };
    let part = format!("{dst}.part");
    let part_path = Path::new(&part);
    let audio_cfg = if info.has_audio { Some(AudioEncoderConfig::new("aac", PROXY_RATE, 2, Some(128))) } else { None };

    let mut writer = None;
    let mut last_err = None;
    for enc in ["h264_nvenc", "libx264"] {
        if !encoder_available(enc) {
            continue;
        }
        match MediaWriter::create(part_path, Some("mp4"), Some(proxy_video_cfg(enc, w, h, fps)), audio_cfg.clone()) {
            Ok(wr) => {
                writer = Some(wr);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let Some(mut writer) = writer else {
        let _ = std::fs::remove_file(part_path);
        return Err(last_err.unwrap_or_else(|| anyhow::anyhow!("nenhum codificador H.264 disponível")));
    };
    let mut audio = if info.has_audio { AudioReader::open(src, PROXY_RATE)? } else { None };
    let mut dec = VideoDecoder::open(src, w, h, true)?;
    let total = ((duration * fps) - 1e-6).ceil().max(1.0) as usize;
    let mut err: Option<anyhow::Error> = None;
    let mut cancelled = false;
    let mut audio_done = 0u64;
    let res = dec.decode_range(0.0, duration, fps, |i, fr| {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            return false;
        }
        if let Err(e) = writer.write_rgba(&fr.data, fr.width, fr.height) {
            err = Some(e);
            return false;
        }
        if let Some(a) = audio.as_mut() {
            let until = (((i + 1) as f64 / fps) * PROXY_RATE as f64).round() as u64;
            let n = until.saturating_sub(audio_done) as usize;
            if n > 0 {
                match a.read(n).and_then(|s| writer.write_audio(&s)) {
                    Ok(()) => audio_done += n as u64,
                    Err(e) => {
                        err = Some(e);
                        return false;
                    }
                }
            }
        }
        progress(((i + 1) as f32 / total as f32).min(1.0));
        true
    });
    let fail = |e: anyhow::Error| -> Result<()> {
        let _ = std::fs::remove_file(&part);
        Err(e)
    };
    if cancelled || cancel.load(Ordering::Relaxed) {
        drop(writer);
        return fail(anyhow::anyhow!("cancelado"));
    }
    if let Err(e) = res {
        drop(writer);
        return fail(e);
    }
    if let Some(e) = err {
        drop(writer);
        return fail(e);
    }
    if let Err(e) = writer.finish() {
        return fail(e);
    }
    let _ = std::fs::remove_file(dst);
    std::fs::rename(&part, dst)?;
    progress(1.0);
    Ok(())
}
