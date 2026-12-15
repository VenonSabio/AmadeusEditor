//! FFmpeg export path: encoder choice with fallback, options per encoder,
//! interleaved video + audio writing.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use amadeus_media::ffmpeg::{encoder_available, AudioEncoderConfig, MediaWriter, VideoEncoderConfig};
use anyhow::{anyhow, bail, Result};

use crate::settings::{ExportSettings, PixelFormat, RateControl, VideoCodec};
use crate::{check_cancel, AudioSource, FrameSource, Job, ProgressTracker};

/// Video encoders to try, best first (NVENC when `hw`, then software).
pub(crate) fn video_encoders(s: &ExportSettings) -> Vec<&'static str> {
    let mut v = vec![];
    if s.hw {
        if let Some(h) = s.video_codec.hardware_encoder() {
            if encoder_available(h) {
                v.push(h);
            }
        }
    }
    let sw = s.video_codec.software_encoder();
    if encoder_available(sw) {
        v.push(sw);
    }
    if s.video_codec == VideoCodec::Av1 && encoder_available("libaom-av1") {
        v.push("libaom-av1");
    }
    v
}

pub(crate) fn video_config(s: &ExportSettings, enc: &str) -> VideoEncoderConfig {
    let mut c = VideoEncoderConfig::new(enc, s.width, s.height, s.fps);
    c.pix_fmt = s.pix_fmt.ffmpeg_name().to_string();
    if s.keyframe_secs > 0.0 && s.video_codec != VideoCodec::Prores {
        c.gop = Some((s.keyframe_secs * s.fps).round().max(1.0) as u32);
    }
    let p = s.preset;
    match enc {
        "libx264" | "libx265" => {
            c = c.opt("preset", p.x264());
            match s.rate {
                RateControl::Crf(q) => c = c.opt("crf", q.clamp(0.0, 51.0)),
                RateControl::BitrateKbps(k) => {
                    c.bitrate_kbps = Some(k);
                    c.max_bitrate_kbps = Some(k + k / 2);
                }
            }
            if enc == "libx265" {
                c = c.opt("x265-params", "log-level=error");
            }
        }
        "h264_nvenc" | "hevc_nvenc" | "av1_nvenc" => {
            c = c.opt("preset", p.nvenc()).opt("tune", "hq").opt("rc", "vbr");
            match s.rate {
                RateControl::Crf(q) => {
                    let max = if enc == "av1_nvenc" { 63.0 } else { 51.0 };
                    c = c.opt("cq", q.clamp(1.0, max).round() as i32);
                    c.bitrate_kbps = Some(0);
                }
                RateControl::BitrateKbps(k) => {
                    c.bitrate_kbps = Some(k);
                    c.max_bitrate_kbps = Some(k + k / 2);
                }
            }
            if enc != "av1_nvenc" {
                c = c.opt("spatial-aq", 1);
            }
        }
        "libsvtav1" => {
            c = c.opt("preset", p.svtav1());
            match s.rate {
                RateControl::Crf(q) => c = c.opt("crf", q.clamp(1.0, 63.0).round() as i32),
                RateControl::BitrateKbps(k) => c.bitrate_kbps = Some(k),
            }
        }
        "libaom-av1" => {
            c = c.opt("cpu-used", 8.min(p.vp9_cpu_used() + 2)).opt("row-mt", 1);
            match s.rate {
                RateControl::Crf(q) => {
                    c = c.opt("crf", q.clamp(0.0, 63.0).round() as i32);
                    c.bitrate_kbps = Some(0);
                }
                RateControl::BitrateKbps(k) => c.bitrate_kbps = Some(k),
            }
        }
        "libvpx-vp9" => {
            let rt = p <= crate::Preset::Superfast;
            c = c.opt("deadline", if rt { "realtime" } else { "good" }).opt("cpu-used", p.vp9_cpu_used()).opt("row-mt", 1).opt("tile-columns", 2);
            match s.rate {
                RateControl::Crf(q) => {
                    c = c.opt("crf", q.clamp(0.0, 63.0).round() as i32);
                    c.bitrate_kbps = Some(0);
                }
                RateControl::BitrateKbps(k) => c.bitrate_kbps = Some(k),
            }
        }
        "prores_ks" => {
            let profile = if s.pix_fmt == PixelFormat::Yuv444p { "4444" } else { "hq" };
            if s.pix_fmt == PixelFormat::Yuv444p {
                c.pix_fmt = "yuv444p10le".into();
            }
            c = c.opt("profile", profile).opt("vendor", "apl0");
        }
        _ => {}
    }
    c
}

pub(crate) fn audio_config(s: &ExportSettings) -> Option<AudioEncoderConfig> {
    let enc = s.audio_codec.encoder()?;
    let lossless = matches!(enc, "flac" | "pcm_s16le" | "pcm_s24le");
    let mut a = AudioEncoderConfig::new(enc, s.sample_rate, s.channels, if lossless { None } else { Some(s.audio_bitrate_kbps) });
    if enc == "libmp3lame" {
        a.options.push(("joint_stereo".into(), "1".into()));
    }
    Some(a)
}

/// Returns (video encoder, audio encoder, frames written).
pub(crate) fn export_ffmpeg(
    s: &ExportSettings,
    out: &Path,
    job: &Job,
    video: Option<&mut dyn FrameSource>,
    audio: Option<&mut dyn AudioSource>,
    tr: &mut ProgressTracker,
    cancel: &AtomicBool,
) -> Result<(Option<String>, Option<String>, u64)> {
    let c = s.container;
    let fmt = c.ffmpeg_format().ok_or_else(|| anyhow!("{} não usa FFmpeg", c.label()))?;
    let video = if c.has_video() { video } else { None };
    let mut audio = if c.has_audio() { audio } else { None };
    let acfg = if audio.is_some() { audio_config(s) } else { None };
    if acfg.is_none() {
        audio = None;
    }
    if let Some(a) = &acfg {
        if !encoder_available(&a.encoder) {
            bail!("codificador de áudio indisponível: {}", a.encoder);
        }
    }
    let encoders: Vec<Option<&str>> = if video.is_some() {
        let v = video_encoders(s);
        if v.is_empty() {
            bail!("nenhum codificador {} disponível", s.video_codec.label());
        }
        v.into_iter().map(Some).collect()
    } else {
        if acfg.is_none() {
            bail!("nada para exportar: sem vídeo e sem áudio");
        }
        vec![None]
    };
    let mut writer = None;
    let mut errors = vec![];
    for enc in &encoders {
        let vcfg = enc.map(|e| video_config(s, e));
        match MediaWriter::create(out, Some(fmt), vcfg, acfg.clone()) {
            Ok(w) => {
                writer = Some(w);
                break;
            }
            Err(e) => {
                log::warn!("export: {} falhou: {e:#}", enc.unwrap_or("áudio"));
                errors.push(format!("{}: {e:#}", enc.unwrap_or("áudio")));
                let _ = std::fs::remove_file(out);
            }
        }
    }
    let Some(mut w) = writer else { bail!("não foi possível abrir o codificador ({})", errors.join("; ")) };
    let rate = w.audio_sample_rate().unwrap_or(s.sample_rate);
    let mut samples_done = 0u64;
    let mut frames = 0u64;
    match video {
        Some(v) => {
            for i in 0..job.frames {
                check_cancel(cancel)?;
                let t = job.time_of(i);
                let (sw, sh) = v.size();
                let data = v.frame(t);
                if data.len() != sw as usize * sh as usize * 4 {
                    bail!("FrameSource devolveu {} bytes para {sw}x{sh}", data.len());
                }
                w.write_rgba(&data, sw, sh)?;
                if let Some(a) = audio.as_mut() {
                    let until = (((i + 1) as f64 / s.fps) * rate as f64).round() as u64;
                    let n = until.saturating_sub(samples_done) as usize;
                    if n > 0 {
                        let buf = a.render(job.start + samples_done as f64 / rate as f64, n, rate);
                        if buf.len() < n * 2 {
                            bail!("AudioSource devolveu {} amostras, esperado {}", buf.len(), n * 2);
                        }
                        w.write_audio(&buf[..n * 2])?;
                        samples_done += n as u64;
                    }
                }
                frames = i + 1;
                tr.update(frames);
            }
        }
        None => {
            let a = audio.ok_or_else(|| anyhow!("sem fonte de áudio"))?;
            let total = ((job.end - job.start) * rate as f64).round() as u64;
            let block = (rate / 10).max(1) as u64;
            while samples_done < total {
                check_cancel(cancel)?;
                let n = block.min(total - samples_done) as usize;
                let buf = a.render(job.start + samples_done as f64 / rate as f64, n, rate);
                if buf.len() < n * 2 {
                    bail!("AudioSource devolveu {} amostras, esperado {}", buf.len(), n * 2);
                }
                w.write_audio(&buf[..n * 2])?;
                samples_done += n as u64;
                tr.update(samples_done);
            }
        }
    }
    let venc = w.video_encoder().map(String::from);
    let aenc = w.audio_encoder().map(String::from);
    w.finish()?;
    Ok((venc, aenc, frames))
}
