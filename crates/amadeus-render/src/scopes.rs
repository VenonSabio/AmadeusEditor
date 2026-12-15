//! Video scopes: histogram, waveform (luma / RGB parade / RGB overlay),
//! vectorscope (with skin-tone line and 75% targets) rendered as RGBA8
//! images, plus luma statistics. Pixels are read as displayed over black
//! (premultiplied colour); big frames are subsampled.

use rayon::prelude::*;

use crate::image::{luma, Image};

/// Default sample budget per scope (pixels).
pub const DEFAULT_SAMPLES: usize = 600_000;

/// Straight RGBA8 scope picture.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopeImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl ScopeImage {
    fn new(width: u32, height: u32) -> ScopeImage {
        let mut data = vec![0u8; (width * height * 4) as usize];
        for p in data.chunks_exact_mut(4) {
            p.copy_from_slice(&[12, 12, 14, 255]);
        }
        ScopeImage { width, height, data }
    }
    fn blend(&mut self, x: i64, y: i64, c: [u8; 3], a: f32) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let i = ((y as u32 * self.width + x as u32) * 4) as usize;
        for k in 0..3 {
            let v = self.data[i + k] as f32;
            self.data[i + k] = (v + (c[k] as f32 - v) * a).round().clamp(0.0, 255.0) as u8;
        }
    }
    fn hline(&mut self, y: i64, c: [u8; 3], a: f32) {
        for x in 0..self.width as i64 {
            self.blend(x, y, c, a);
        }
    }
}

/// Luma statistics of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ScopeStats {
    pub min_luma: f32,
    pub max_luma: f32,
    pub avg_luma: f32,
    /// % of sampled pixels with luma <= 0.5/255 (crushed blacks)
    pub clip_low_pct: f32,
    /// % of sampled pixels with any channel >= 254.5/255 (clipped highlights)
    pub clip_high_pct: f32,
    pub samples: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    pub r: [u32; 256],
    pub g: [u32; 256],
    pub b: [u32; 256],
    pub luma: [u32; 256],
    /// number of pixels counted
    pub total: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Histogram { r: [0; 256], g: [0; 256], b: [0; 256], luma: [0; 256], total: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistogramMode {
    Rgb,
    Luma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveformMode {
    Luma,
    RgbParade,
    RgbOverlay,
}

/// Sampling stride so that at most `max_samples` pixels are read (0 = all).
pub fn stride_for(w: u32, h: u32, max_samples: usize) -> usize {
    let n = w as usize * h as usize;
    if max_samples == 0 || n <= max_samples {
        1
    } else {
        ((n as f64 / max_samples as f64).sqrt().ceil()) as usize
    }
}

#[inline]
fn px_display(img: &Image, x: usize, y: usize) -> [f32; 3] {
    let i = (y * img.width as usize + x) * 4;
    [img.data[i].clamp(0.0, 1.0), img.data[i + 1].clamp(0.0, 1.0), img.data[i + 2].clamp(0.0, 1.0)]
}

#[inline]
fn bin(v: f32) -> usize {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as usize
}

fn sampled_rows(img: &Image, step: usize) -> Vec<usize> {
    (0..img.height as usize).step_by(step).collect()
}

/// Histogram of R, G, B and Rec.709 luma (256 bins).
pub fn histogram(img: &Image, max_samples: usize) -> Histogram {
    if img.is_empty() {
        return Histogram::default();
    }
    let step = stride_for(img.width, img.height, max_samples);
    let w = img.width as usize;
    sampled_rows(img, step)
        .par_iter()
        .fold(Histogram::default, |mut h, &y| {
            for x in (0..w).step_by(step) {
                let c = px_display(img, x, y);
                h.r[bin(c[0])] += 1;
                h.g[bin(c[1])] += 1;
                h.b[bin(c[2])] += 1;
                h.luma[bin(luma(c[0], c[1], c[2]))] += 1;
                h.total += 1;
            }
            h
        })
        .reduce(Histogram::default, |mut a, b| {
            for i in 0..256 {
                a.r[i] += b.r[i];
                a.g[i] += b.g[i];
                a.b[i] += b.b[i];
                a.luma[i] += b.luma[i];
            }
            a.total += b.total;
            a
        })
}

/// Luma min/max/average and clipping percentages.
pub fn stats(img: &Image, max_samples: usize) -> ScopeStats {
    if img.is_empty() {
        return ScopeStats::default();
    }
    let step = stride_for(img.width, img.height, max_samples);
    let w = img.width as usize;
    let (mn, mx, sum, lo, hi, n) = sampled_rows(img, step)
        .par_iter()
        .map(|&y| {
            let mut acc = (f32::MAX, f32::MIN, 0.0f64, 0u64, 0u64, 0u64);
            for x in (0..w).step_by(step) {
                let c = px_display(img, x, y);
                let l = luma(c[0], c[1], c[2]);
                acc.0 = acc.0.min(l);
                acc.1 = acc.1.max(l);
                acc.2 += l as f64;
                if l <= 0.5 / 255.0 {
                    acc.3 += 1;
                }
                if c.iter().any(|&v| v >= 254.5 / 255.0) {
                    acc.4 += 1;
                }
                acc.5 += 1;
            }
            acc
        })
        .reduce(|| (f32::MAX, f32::MIN, 0.0, 0, 0, 0), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2, a.3 + b.3, a.4 + b.4, a.5 + b.5));
    if n == 0 {
        return ScopeStats::default();
    }
    ScopeStats {
        min_luma: mn,
        max_luma: mx,
        avg_luma: (sum / n as f64) as f32,
        clip_low_pct: lo as f32 * 100.0 / n as f32,
        clip_high_pct: hi as f32 * 100.0 / n as f32,
        samples: n,
    }
}

fn graticule_levels(img: &mut ScopeImage, top: i64, bottom: i64) {
    for i in 0..=10 {
        let y = bottom - ((bottom - top) as f32 * i as f32 / 10.0).round() as i64;
        img.hline(y, [90, 90, 90], if i % 5 == 0 { 0.55 } else { 0.25 });
    }
}

/// Draw a histogram (log-free, normalised to the tallest non-edge bin).
pub fn render_histogram(h: &Histogram, width: u32, height: u32, mode: HistogramMode) -> ScopeImage {
    let mut out = ScopeImage::new(width.max(16), height.max(16));
    let (w, hh) = (out.width as usize, out.height as usize);
    let chans: Vec<(&[u32; 256], [u8; 3])> = match mode {
        HistogramMode::Rgb => vec![(&h.r, [240, 60, 60]), (&h.g, [60, 220, 60]), (&h.b, [70, 110, 255])],
        HistogramMode::Luma => vec![(&h.luma, [220, 220, 220])],
    };
    // ignore the extreme bins for scaling so clipped frames still read well
    let peak = chans.iter().flat_map(|(c, _)| c[1..255].iter()).copied().max().unwrap_or(1).max(1) as f32;
    for x in 0..w {
        let bi = x * 255 / (w - 1).max(1);
        for (c, col) in &chans {
            let v = (c[bi] as f32 / peak).min(1.0);
            let top = hh as f32 * (1.0 - v);
            for y in (top as usize)..hh {
                out.blend(x as i64, y as i64, *col, if chans.len() > 1 { 0.45 } else { 0.8 });
            }
        }
    }
    for q in 1..4 {
        let x = (w * q / 4) as i64;
        for y in 0..hh as i64 {
            out.blend(x, y, [90, 90, 90], 0.25);
        }
    }
    out
}

/// Density grid (`gw` x `gh`) of value vs. horizontal position.
fn wave_grid(img: &Image, gw: usize, gh: usize, step: usize, chan: impl Fn([f32; 3]) -> f32 + Sync + Send) -> Vec<u32> {
    let w = img.width as usize;
    sampled_rows(img, step)
        .par_iter()
        .fold(
            || vec![0u32; gw * gh],
            |mut g, &y| {
                for x in (0..w).step_by(step) {
                    let v = chan(px_display(img, x, y)).clamp(0.0, 1.0);
                    let gx = x * gw / w;
                    let gy = ((1.0 - v) * (gh - 1) as f32).round() as usize;
                    g[gy * gw + gx] += 1;
                }
                g
            },
        )
        .reduce(
            || vec![0u32; gw * gh],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        )
}

fn paint_grid(out: &mut ScopeImage, grid: &[u32], gw: usize, gh: usize, x0: usize, col: [u8; 3], samples_per_col: f32) {
    // normalise so that an evenly spread column reads mid-bright
    let norm = (samples_per_col / gh as f32 * 4.0).max(1.0);
    for gy in 0..gh {
        for gx in 0..gw {
            let c = grid[gy * gw + gx];
            if c == 0 {
                continue;
            }
            let a = (1.0 - (-(c as f32) / norm).exp()).clamp(0.08, 1.0);
            out.blend((x0 + gx) as i64, gy as i64, col, a);
        }
    }
}

/// Waveform monitor (0% at the bottom, 100% at the top).
pub fn waveform(img: &Image, width: u32, height: u32, mode: WaveformMode, max_samples: usize) -> ScopeImage {
    let mut out = ScopeImage::new(width.max(16), height.max(16));
    let (w, h) = (out.width as usize, out.height as usize);
    graticule_levels(&mut out, 0, h as i64 - 1);
    if img.is_empty() {
        return out;
    }
    let step = stride_for(img.width, img.height, max_samples);
    let rows = (img.height as usize).div_ceil(step) as f32;
    match mode {
        WaveformMode::Luma => {
            let g = wave_grid(img, w, h, step, |c| luma(c[0], c[1], c[2]));
            let per_col = rows * (img.width as f32 / step as f32) / w as f32;
            paint_grid(&mut out, &g, w, h, 0, [140, 230, 140], per_col);
        }
        WaveformMode::RgbParade => {
            let pw = w / 3;
            let per_col = rows * (img.width as f32 / step as f32) / pw.max(1) as f32;
            for (k, col) in [[240u8, 70, 70], [70, 230, 70], [80, 120, 255]].iter().enumerate() {
                let g = wave_grid(img, pw.max(1), h, step, |c| c[k]);
                paint_grid(&mut out, &g, pw.max(1), h, k * pw, *col, per_col);
            }
            for k in 1..3 {
                for y in 0..h as i64 {
                    out.blend((k * pw) as i64, y, [120, 120, 120], 0.6);
                }
            }
        }
        WaveformMode::RgbOverlay => {
            let per_col = rows * (img.width as f32 / step as f32) / w as f32;
            for (k, col) in [[240u8, 70, 70], [70, 230, 70], [80, 120, 255]].iter().enumerate() {
                let g = wave_grid(img, w, h, step, |c| c[k]);
                paint_grid(&mut out, &g, w, h, 0, *col, per_col);
            }
        }
    }
    out
}

/// BT.709 (Cb, Cr) of a display colour, each in -0.5..0.5.
#[inline]
pub fn cbcr(c: [f32; 3]) -> [f32; 2] {
    let y = luma(c[0], c[1], c[2]);
    [(c[2] - y) / 1.8556, (c[0] - y) / 1.5748]
}

/// Vectorscope position (pixels) of a colour on a `size` x `size` scope;
/// grey maps to the centre, 100% saturation reaches 90% of the radius.
pub fn vectorscope_point(c: [f32; 3], size: u32) -> [f32; 2] {
    let s = size as f32;
    let r = s * 0.5 * 0.9 / 0.5;
    let cc = cbcr(c);
    [s * 0.5 + cc[0] * r, s * 0.5 - cc[1] * r]
}

/// Raw density of the vectorscope (size x size counts).
pub fn vectorscope_density(img: &Image, size: u32, max_samples: usize) -> Vec<u32> {
    let size = size.max(8) as usize;
    if img.is_empty() {
        return vec![0; size * size];
    }
    let step = stride_for(img.width, img.height, max_samples);
    let w = img.width as usize;
    sampled_rows(img, step)
        .par_iter()
        .fold(
            || vec![0u32; size * size],
            |mut g, &y| {
                for x in (0..w).step_by(step) {
                    let p = vectorscope_point(px_display(img, x, y), size as u32);
                    let (gx, gy) = (p[0].floor() as i64, p[1].floor() as i64);
                    if gx >= 0 && gy >= 0 && (gx as usize) < size && (gy as usize) < size {
                        g[gy as usize * size + gx as usize] += 1;
                    }
                }
                g
            },
        )
        .reduce(
            || vec![0u32; size * size],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        )
}

/// Angle (radians, scope space, counter-clockwise from +Cb) of the skin-tone line.
pub const SKIN_LINE_DEG: f32 = 123.0;

/// Vectorscope with graticule, 75% colour-bar targets and the skin-tone line.
pub fn vectorscope(img: &Image, size: u32, max_samples: usize) -> ScopeImage {
    let size = size.max(32);
    let mut out = ScopeImage::new(size, size);
    let s = size as f32;
    let (cx, cy) = (s * 0.5, s * 0.5);
    let rad = s * 0.45;
    // graticule: outer circle, cross, skin line
    let steps = (s * 4.0) as usize;
    for i in 0..steps {
        let a = i as f32 / steps as f32 * std::f32::consts::TAU;
        out.blend((cx + a.cos() * rad) as i64, (cy + a.sin() * rad) as i64, [90, 90, 90], 0.7);
    }
    for i in 0..size as i64 {
        out.blend(i, cy as i64, [60, 60, 60], 0.5);
        out.blend(cx as i64, i, [60, 60, 60], 0.5);
    }
    let sa = SKIN_LINE_DEG.to_radians();
    for i in 0..(rad as i64) {
        let t = i as f32;
        out.blend((cx + sa.cos() * t) as i64, (cy - sa.sin() * t) as i64, [210, 160, 120], 0.6);
    }
    // density
    let g = vectorscope_density(img, size, max_samples);
    let total: u64 = g.iter().map(|&v| v as u64).sum();
    let norm = (total as f32 / (s * s) * 6.0).max(1.0);
    for y in 0..size as usize {
        for x in 0..size as usize {
            let c = g[y * size as usize + x];
            if c == 0 {
                continue;
            }
            // tint each dot by the colour that lands there
            let cb = (x as f32 + 0.5 - cx) / (s * 0.9);
            let cr = (cy - y as f32 - 0.5) / (s * 0.9);
            let yv = 0.6f32;
            let r = yv + 1.5748 * cr;
            let b = yv + 1.8556 * cb;
            let gg = (yv - 0.2126 * r - 0.0722 * b) / 0.7152;
            let col = [(r.clamp(0.0, 1.0) * 255.0) as u8, (gg.clamp(0.0, 1.0) * 255.0) as u8, (b.clamp(0.0, 1.0) * 255.0) as u8];
            let a = (1.0 - (-(c as f32) / norm).exp()).clamp(0.15, 1.0);
            let col = [col[0].saturating_add(60), col[1].saturating_add(60), col[2].saturating_add(60)];
            out.blend(x as i64, y as i64, col, a);
        }
    }
    // 75% targets: small boxes
    for (c, col) in [
        ([0.75, 0.0, 0.0], [255u8, 80, 80]),
        ([0.0, 0.75, 0.0], [80, 255, 80]),
        ([0.0, 0.0, 0.75], [90, 120, 255]),
        ([0.0, 0.75, 0.75], [80, 240, 240]),
        ([0.75, 0.0, 0.75], [240, 80, 240]),
        ([0.75, 0.75, 0.0], [240, 240, 80]),
    ] {
        let p = vectorscope_point(c, size);
        let hs = (s * 0.02).max(2.0) as i64;
        for d in -hs..=hs {
            out.blend(p[0] as i64 + d, p[1] as i64 - hs, col, 0.9);
            out.blend(p[0] as i64 + d, p[1] as i64 + hs, col, 0.9);
            out.blend(p[0] as i64 - hs, p[1] as i64 + d, col, 0.9);
            out.blend(p[0] as i64 + hs, p[1] as i64 + d, col, 0.9);
        }
    }
    out
}
