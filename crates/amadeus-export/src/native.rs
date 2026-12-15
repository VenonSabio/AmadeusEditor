//! Exporters that need no FFmpeg: GIF, PNG/JPG sequences and WAV.

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::settings::{AudioCodec, Container, ExportSettings};
use crate::{check_cancel, fetch_frame, AudioSource, FrameSource, Job, ProgressTracker};

/// Frames handled per parallel batch.
fn batch_len() -> usize {
    (rayon::current_num_threads() * 2).clamp(4, 64)
}

// ------------------------------------------------------------ GIF

/// Per-frame NeuQuant palette + optional Floyd-Steinberg dithering.
pub(crate) fn quantize(rgba: &[u8], w: usize, h: usize, dither: bool) -> (Vec<u8>, Vec<u8>) {
    // NeuQuant on a subsample is plenty for the palette and much faster
    let nq = color_quant::NeuQuant::new(10, 256, rgba);
    let palette = nq.color_map_rgb();
    let mut idx = vec![0u8; w * h];
    if !dither {
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            idx[i] = nq.index_of(&[px[0], px[1], px[2], 255]) as u8;
        }
        return (palette, idx);
    }
    // error rows (r, g, b) for the current and the next line
    let mut cur = vec![[0f32; 3]; w + 2];
    let mut next = vec![[0f32; 3]; w + 2];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = &rgba[i * 4..i * 4 + 4];
            let e = cur[x + 1];
            let c = [
                (p[0] as f32 + e[0]).clamp(0.0, 255.0),
                (p[1] as f32 + e[1]).clamp(0.0, 255.0),
                (p[2] as f32 + e[2]).clamp(0.0, 255.0),
            ];
            let k = nq.index_of(&[c[0] as u8, c[1] as u8, c[2] as u8, 255]);
            idx[i] = k as u8;
            let q = &palette[k * 3..k * 3 + 3];
            for ch in 0..3 {
                let err = c[ch] - q[ch] as f32;
                cur[x + 2][ch] += err * 7.0 / 16.0;
                next[x][ch] += err * 3.0 / 16.0;
                next[x + 1][ch] += err * 5.0 / 16.0;
                next[x + 2][ch] += err * 1.0 / 16.0;
            }
        }
        std::mem::swap(&mut cur, &mut next);
        next.iter_mut().for_each(|e| *e = [0.0; 3]);
    }
    (palette, idx)
}

pub(crate) fn export_gif(s: &ExportSettings, out: &Path, job: &Job, video: &mut dyn FrameSource, tr: &mut ProgressTracker, cancel: &AtomicBool) -> Result<u64> {
    let (w, h) = (s.width.min(u16::MAX as u32), s.height.min(u16::MAX as u32));
    let file = File::create(out).with_context(|| format!("criar {}", out.display()))?;
    let mut enc = gif::Encoder::new(BufWriter::new(file), w as u16, h as u16, &[])?;
    enc.set_repeat(gif::Repeat::Infinite)?;
    let n = job.frames;
    let mut i = 0u64;
    while i < n {
        let count = (batch_len() as u64).min(n - i);
        let mut batch = Vec::with_capacity(count as usize);
        for k in 0..count {
            check_cancel(cancel)?;
            batch.push(fetch_frame(video, job.time_of(i + k), w, h)?);
        }
        let frames: Vec<gif::Frame<'static>> = batch
            .par_iter()
            .enumerate()
            .map(|(k, rgba)| {
                let fi = i + k as u64;
                let (pal, idx) = quantize(rgba, w as usize, h as usize, s.gif_dither);
                let mut f = gif::Frame::from_palette_pixels(w as u16, h as u16, idx, pal, None);
                // delays in 1/100 s, rounded cumulatively so long GIFs keep time
                let d0 = (fi as f64 * 100.0 / s.fps).round() as u64;
                let d1 = ((fi + 1) as f64 * 100.0 / s.fps).round() as u64;
                f.delay = (d1 - d0).max(2) as u16;
                f
            })
            .collect();
        for f in &frames {
            enc.write_frame(f)?;
        }
        i += count;
        tr.update(i);
    }
    Ok(n)
}

// ------------------------------------------------------------ image sequences

/// `dir/name.png` -> `dir/name_00000.png`, `dir/name_00001.png`...
pub fn sequence_path(out: &Path, index: u64, ext: &str) -> PathBuf {
    let stem = out.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "quadro".into());
    let dir = out.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    dir.join(format!("{stem}_{index:05}.{ext}"))
}

fn save_image(path: &Path, rgba: &[u8], w: u32, h: u32, jpg: bool, quality: u8) -> Result<()> {
    use image::ImageEncoder;
    let f = BufWriter::new(File::create(path).with_context(|| format!("criar {}", path.display()))?);
    if jpg {
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        image::codecs::jpeg::JpegEncoder::new_with_quality(f, quality).write_image(&rgb, w, h, image::ExtendedColorType::Rgb8)?;
    } else {
        image::codecs::png::PngEncoder::new_with_quality(f, image::codecs::png::CompressionType::Fast, image::codecs::png::FilterType::Adaptive)
            .write_image(rgba, w, h, image::ExtendedColorType::Rgba8)?;
    }
    Ok(())
}

pub(crate) fn export_sequence(
    s: &ExportSettings,
    out: &Path,
    job: &Job,
    video: &mut dyn FrameSource,
    tr: &mut ProgressTracker,
    cancel: &AtomicBool,
    files: &mut Vec<PathBuf>,
) -> Result<u64> {
    let jpg = s.container == Container::JpgSeq;
    let ext = if jpg { "jpg" } else { "png" };
    let (w, h) = (s.width, s.height);
    if let Some(dir) = out.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let n = job.frames;
    let mut i = 0u64;
    while i < n {
        let count = (batch_len() as u64).min(n - i);
        let mut batch = Vec::with_capacity(count as usize);
        for k in 0..count {
            check_cancel(cancel)?;
            batch.push((i + k, fetch_frame(video, job.time_of(i + k), w, h)?));
        }
        let written: Vec<PathBuf> = batch
            .par_iter()
            .map(|(fi, rgba)| {
                let p = sequence_path(out, *fi, ext);
                save_image(&p, rgba, w, h, jpg, s.jpeg_quality).map(|_| p)
            })
            .collect::<Result<_>>()?;
        files.extend(written);
        i += count;
        tr.update(i);
    }
    Ok(n)
}

// ------------------------------------------------------------ WAV

pub(crate) fn export_wav(s: &ExportSettings, out: &Path, job: &Job, audio: &mut dyn AudioSource, tr: &mut ProgressTracker, cancel: &AtomicBool) -> Result<u64> {
    let bits = if s.audio_codec == AudioCodec::Pcm24 { 24 } else { 16 };
    let ch = s.channels.clamp(1, 2) as u16;
    let rate = s.sample_rate;
    let spec = hound::WavSpec { channels: ch, sample_rate: rate, bits_per_sample: bits, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(out, spec).with_context(|| format!("criar {}", out.display()))?;
    let total = ((job.end - job.start) * rate as f64).round() as u64;
    let block = (rate / 10).max(1) as u64;
    let scale = if bits == 24 { 8_388_607.0 } else { 32_767.0 };
    let mut done = 0u64;
    while done < total {
        check_cancel(cancel)?;
        let n = block.min(total - done) as usize;
        let s = audio.render(job.start + done as f64 / rate as f64, n, rate);
        if s.len() < n * 2 {
            bail!("AudioSource devolveu {} amostras, esperado {}", s.len(), n * 2);
        }
        for f in s.chunks_exact(2).take(n) {
            if ch == 1 {
                w.write_sample(((f[0] + f[1]) * 0.5).clamp(-1.0, 1.0).mul_add(scale, 0.0).round() as i32)?;
            } else {
                w.write_sample((f[0].clamp(-1.0, 1.0) * scale).round() as i32)?;
                w.write_sample((f[1].clamp(-1.0, 1.0) * scale).round() as i32)?;
            }
        }
        done += n as u64;
        tr.update(done);
    }
    w.finalize()?;
    Ok(done)
}
