//! Computer vision in pure Rust: global motion (phase correlation),
//! stabilization paths, region tracking (normalised cross-correlation),
//! subject detection for auto-reframe (face sidecar or a saliency fallback)
//! and smoothed reframe crop paths.
//!
//! Coordinates: analysis frames are small grayscale images; results are
//! returned either in analysis pixels (with the analysis width so callers can
//! scale) or normalised to 0..1 of the source frame.

use std::path::Path;

use anyhow::{Context, Result};
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

use crate::analysis::{gray_small, FrameProvider};
use crate::jobs::JobCtx;
use crate::sidecar;

/// Grayscale float image (0..1).
#[derive(Clone, Debug, PartialEq)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Gray {
    pub fn new(w: usize, h: usize) -> Gray {
        Gray { w, h, data: vec![0.0; w * h] }
    }
    pub fn from_rgba(w: u32, h: u32, rgba: &[u8], max_w: u32) -> Gray {
        let (w, h, data) = gray_small(w, h, rgba, max_w);
        Gray { w, h, data }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }
    /// Bilinear sample with edge clamping.
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (u, v) = (x - x0 as f32, y - y0 as f32);
        let a = self.at(x0, y0) * (1.0 - u) + self.at(x1, y0) * u;
        let b = self.at(x0, y1) * (1.0 - u) + self.at(x1, y1) * u;
        a * (1.0 - v) + b * v
    }
    pub fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Gray {
        let mut g = Gray::new(w, h);
        for y in 0..h {
            g.data[y * w..(y + 1) * w].copy_from_slice(&self.data[(y0 + y) * self.w + x0..(y0 + y) * self.w + x0 + w]);
        }
        g
    }
}

// ------------------------------------------------------------------ FFT / phase correlation

fn fft2d(buf: &mut [Complex32], w: usize, h: usize, inverse: bool, planner: &mut FftPlanner<f32>) {
    let fr = if inverse { planner.plan_fft_inverse(w) } else { planner.plan_fft_forward(w) };
    for row in buf.chunks_exact_mut(w) {
        fr.process(row);
    }
    let fc = if inverse { planner.plan_fft_inverse(h) } else { planner.plan_fft_forward(h) };
    let mut col = vec![Complex32::new(0.0, 0.0); h];
    for x in 0..w {
        for y in 0..h {
            col[y] = buf[y * w + x];
        }
        fc.process(&mut col);
        for y in 0..h {
            buf[y * w + x] = col[y];
        }
    }
}

fn windowed(g: &Gray) -> Vec<Complex32> {
    let m = g.data.iter().sum::<f32>() / g.data.len().max(1) as f32;
    let hx: Vec<f32> = (0..g.w).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (g.w - 1).max(1) as f32).cos()).collect();
    let hy: Vec<f32> = (0..g.h).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (g.h - 1).max(1) as f32).cos()).collect();
    let mut out = Vec::with_capacity(g.data.len());
    for y in 0..g.h {
        for x in 0..g.w {
            out.push(Complex32::new((g.at(x, y) - m) * hx[x] * hy[y], 0.0));
        }
    }
    out
}

/// Translation of `b` relative to `a` (content moved by (dx, dy) pixels:
/// b(x, y) ≈ a(x − dx, y − dy)), with sub-pixel refinement, plus the
/// normalised peak response (≈1 for a perfect match, ≈0 for noise).
pub fn phase_correlate(a: &Gray, b: &Gray) -> (f32, f32, f32) {
    assert_eq!((a.w, a.h), (b.w, b.h));
    let (w, h) = (a.w, a.h);
    let mut planner = FftPlanner::<f32>::new();
    let mut fa = windowed(a);
    let mut fb = windowed(b);
    fft2d(&mut fa, w, h, false, &mut planner);
    fft2d(&mut fb, w, h, false, &mut planner);
    let mut r: Vec<Complex32> = fa
        .iter()
        .zip(&fb)
        .map(|(x, y)| {
            let c = y * x.conj();
            let n = c.norm();
            if n > 1e-9 {
                c / n
            } else {
                Complex32::new(0.0, 0.0)
            }
        })
        .collect();
    fft2d(&mut r, w, h, true, &mut planner);
    let n = (w * h) as f32;
    let re: Vec<f32> = r.iter().map(|c| c.re / n).collect();
    let (mut bi, mut bv) = (0usize, f32::MIN);
    for (i, v) in re.iter().enumerate() {
        if *v > bv {
            bv = *v;
            bi = i;
        }
    }
    let (px, py) = (bi % w, bi / w);
    let get = |x: isize, y: isize| re[(y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize];
    let sub = |m: f32, c: f32, p: f32| {
        let d = m - 2.0 * c + p;
        if d.abs() > 1e-9 {
            (0.5 * (m - p) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    };
    let (xi, yi) = (px as isize, py as isize);
    let ox = sub(get(xi - 1, yi), bv, get(xi + 1, yi));
    let oy = sub(get(xi, yi - 1), bv, get(xi, yi + 1));
    let mut dx = px as f32 + ox;
    let mut dy = py as f32 + oy;
    if dx > w as f32 / 2.0 {
        dx -= w as f32;
    }
    if dy > h as f32 / 2.0 {
        dy -= h as f32;
    }
    (dx, dy, bv)
}

/// Frame-to-frame motion (similarity transform).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Motion {
    pub dx: f32,
    pub dy: f32,
    /// radians, clockwise in image coordinates (y down)
    pub angle: f32,
    pub scale: f32,
    pub confidence: f32,
}

/// Similarity motion from `a` to `b`: global phase correlation for the
/// translation, then the four quadrants' shifts fitted to rotation + scale.
pub fn estimate_motion(a: &Gray, b: &Gray) -> Motion {
    let (dx, dy, conf) = phase_correlate(a, b);
    let (qw, qh) = (a.w / 2, a.h / 2);
    if qw < 16 || qh < 16 {
        return Motion { dx, dy, angle: 0.0, scale: 1.0, confidence: conf };
    }
    let mut pts = vec![];
    for (qx, qy) in [(0, 0), (qw, 0), (0, qh), (qw, qh)] {
        let (sx, sy, c) = phase_correlate(&a.crop(qx, qy, qw, qh), &b.crop(qx, qy, qw, qh));
        // quadrant centre relative to the image centre
        let px = qx as f32 + qw as f32 / 2.0 - a.w as f32 / 2.0;
        let py = qy as f32 + qh as f32 / 2.0 - a.h as f32 / 2.0;
        pts.push((px, py, sx, sy, c.max(0.0)));
    }
    let wsum: f32 = pts.iter().map(|p| p.4).sum();
    if wsum < 0.2 {
        return Motion { dx, dy, angle: 0.0, scale: 1.0, confidence: conf };
    }
    // p' = [a -b; b a] p + t, points are centred so t = weighted mean of p'
    let (mut tx, mut ty) = (0.0, 0.0);
    for p in &pts {
        tx += p.4 * (p.0 + p.2);
        ty += p.4 * (p.1 + p.3);
    }
    tx /= wsum;
    ty /= wsum;
    let (mut num_a, mut num_b, mut den) = (0.0f32, 0.0f32, 0.0f32);
    for p in &pts {
        let (x, y) = (p.0, p.1);
        let (xp, yp) = (p.0 + p.2 - tx, p.1 + p.3 - ty);
        num_a += p.4 * (x * xp + y * yp);
        num_b += p.4 * (x * yp - y * xp);
        den += p.4 * (x * x + y * y);
    }
    let (ca, cb) = (num_a / den, num_b / den);
    let scale = (ca * ca + cb * cb).sqrt();
    let angle = cb.atan2(ca);
    // only trust rotation/scale when it is small and consistent
    if (scale - 1.0).abs() > 0.2 || angle.abs() > 0.2 {
        return Motion { dx, dy, angle: 0.0, scale: 1.0, confidence: conf };
    }
    Motion { dx, dy, angle, scale, confidence: conf }
}

// ------------------------------------------------------------------ stabilization

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraSample {
    pub t: f64,
    /// cumulative content displacement (analysis px)
    pub x: f64,
    pub y: f64,
    /// cumulative rotation (rad) and scale
    pub a: f64,
    pub s: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraPath {
    /// analysis frame size the pixel values refer to
    pub width: u32,
    pub height: u32,
    pub samples: Vec<CameraSample>,
}

/// Cumulative camera path over [t0, t1) sampled every `step` seconds.
pub fn estimate_camera_path(p: &mut dyn FrameProvider, t0: f64, t1: f64, step: f64, max_w: u32, progress: &mut dyn FnMut(f32) -> bool) -> CameraPath {
    let mut path = CameraPath { width: 0, height: 0, samples: vec![] };
    let mut prev: Option<Gray> = None;
    let (mut x, mut y, mut a, mut s) = (0.0f64, 0.0f64, 0.0f64, 1.0f64);
    let n = ((t1 - t0) / step).ceil().max(1.0) as usize;
    for k in 0..n {
        let t = t0 + k as f64 * step;
        let Some((w, h, d)) = p.frame(t) else { break };
        let g = Gray::from_rgba(w, h, &d, max_w);
        if let Some(pg) = &prev {
            if pg.w == g.w && pg.h == g.h {
                let m = estimate_motion(pg, &g);
                if m.confidence > 0.03 {
                    x += m.dx as f64;
                    y += m.dy as f64;
                    a += m.angle as f64;
                    s *= m.scale as f64;
                }
            }
        } else {
            path.width = g.w as u32;
            path.height = g.h as u32;
        }
        path.samples.push(CameraSample { t, x, y, a, s });
        prev = Some(g);
        if !progress(k as f32 / n as f32) {
            break;
        }
    }
    path
}

fn gaussian_smooth(v: &[f64], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || v.len() < 3 {
        return v.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f64> = (-r..=r).map(|i| (-(i as f64).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    (0..v.len() as isize)
        .map(|i| {
            let (mut s, mut ws) = (0.0, 0.0);
            for (j, kw) in (-r..=r).zip(&k) {
                // mirror at the edges keeps the path end points in place
                let mut idx = i + j;
                if idx < 0 {
                    idx = -idx;
                }
                if idx >= v.len() as isize {
                    idx = 2 * (v.len() as isize - 1) - idx;
                }
                let idx = idx.clamp(0, v.len() as isize - 1) as usize;
                s += kw * v[idx];
                ws += kw;
            }
            s / ws
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StabKey {
    pub t: f64,
    /// correction to apply to the frame (analysis px / degrees / factor)
    pub dx: f64,
    pub dy: f64,
    pub rot_deg: f64,
    pub scale: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stabilization {
    pub width: u32,
    pub height: u32,
    pub keys: Vec<StabKey>,
    /// constant zoom that hides the moving borders
    pub zoom: f64,
}

/// Corrections that move the frame from the raw path onto a smoothed path.
/// `smooth_secs` is the Gaussian sigma in seconds; `strength` 0..1 blends
/// between no correction and full smoothing.
pub fn stabilize(path: &CameraPath, smooth_secs: f64, strength: f64) -> Stabilization {
    let n = path.samples.len();
    if n < 2 {
        return Stabilization { width: path.width, height: path.height, keys: vec![], zoom: 1.0 };
    }
    let step = (path.samples[n - 1].t - path.samples[0].t) / (n - 1) as f64;
    let sigma = smooth_secs / step.max(1e-6);
    let col = |f: fn(&CameraSample) -> f64| path.samples.iter().map(f).collect::<Vec<f64>>();
    let (xs, ys, as_, ss) = (col(|s| s.x), col(|s| s.y), col(|s| s.a), col(|s| s.s.ln()));
    let (sx, sy, sa, sl) = (gaussian_smooth(&xs, sigma), gaussian_smooth(&ys, sigma), gaussian_smooth(&as_, sigma), gaussian_smooth(&ss, sigma));
    let st = strength.clamp(0.0, 1.0);
    let mut keys = vec![];
    let (mut mx, mut my, mut ma) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let k = StabKey {
            t: path.samples[i].t,
            dx: st * (sx[i] - xs[i]),
            dy: st * (sy[i] - ys[i]),
            rot_deg: st * (sa[i] - as_[i]).to_degrees(),
            scale: (st * (sl[i] - ss[i])).exp(),
        };
        mx = mx.max(k.dx.abs());
        my = my.max(k.dy.abs());
        ma = ma.max(k.rot_deg.abs().to_radians());
        keys.push(k);
    }
    let (w, h) = (path.width.max(1) as f64, path.height.max(1) as f64);
    // zoom so that the largest shift and rotation never reveal the border
    let zoom = (1.0 + 2.0 * (mx / w).max(my / h) + ma * (w / h).max(h / w)).min(1.5);
    Stabilization { width: path.width, height: path.height, keys, zoom }
}

// ------------------------------------------------------------------ tracking (NCC)

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackOpts {
    pub step: f64,
    /// search radius in analysis pixels per step
    pub search: usize,
    pub max_w: u32,
    /// template blend factor when the match is good
    pub update_rate: f32,
    /// below this NCC score the target counts as lost (position held)
    pub min_score: f32,
}

impl Default for TrackOpts {
    fn default() -> Self {
        TrackOpts { step: 1.0 / 30.0, search: 24, max_w: 320, update_rate: 0.15, min_score: 0.5 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackPoint {
    pub t: f64,
    /// region centre, normalised 0..1 of the source frame
    pub x: f64,
    pub y: f64,
    pub score: f32,
}

/// Zero-mean normalised cross-correlation of `tmpl` placed at (x0, y0).
pub fn ncc(img: &Gray, tmpl: &Gray, x0: usize, y0: usize) -> f32 {
    let n = (tmpl.w * tmpl.h) as f32;
    let (mut si, mut sii, mut sit) = (0.0f32, 0.0f32, 0.0f32);
    let mt = tmpl.data.iter().sum::<f32>() / n;
    let mut stt = 0.0f32;
    for y in 0..tmpl.h {
        let row = &img.data[(y0 + y) * img.w + x0..(y0 + y) * img.w + x0 + tmpl.w];
        let tr = &tmpl.data[y * tmpl.w..(y + 1) * tmpl.w];
        for (i, t) in row.iter().zip(tr) {
            let tc = t - mt;
            si += i;
            sii += i * i;
            sit += i * tc;
            stt += tc * tc;
        }
    }
    let vi = sii - si * si / n;
    let den = (vi * stt).sqrt();
    if den < 1e-6 {
        0.0
    } else {
        sit / den
    }
}

/// Best NCC match of `tmpl` around centre (cx, cy) ± `r`; returns the
/// sub-pixel centre and score.
pub fn match_template(img: &Gray, tmpl: &Gray, cx: f32, cy: f32, r: usize) -> (f32, f32, f32) {
    let (hw, hh) = (tmpl.w as isize / 2, tmpl.h as isize / 2);
    let max_x = img.w as isize - tmpl.w as isize;
    let max_y = img.h as isize - tmpl.h as isize;
    let x_lo = ((cx.round() as isize - hw) - r as isize).clamp(0, max_x.max(0));
    let x_hi = ((cx.round() as isize - hw) + r as isize).clamp(0, max_x.max(0));
    let y_lo = ((cy.round() as isize - hh) - r as isize).clamp(0, max_y.max(0));
    let y_hi = ((cy.round() as isize - hh) + r as isize).clamp(0, max_y.max(0));
    let ww = (x_hi - x_lo + 1) as usize;
    let hh2 = (y_hi - y_lo + 1) as usize;
    let mut scores = vec![f32::MIN; ww * hh2];
    let mut best = (0usize, 0usize, f32::MIN);
    for (j, y) in (y_lo..=y_hi).enumerate() {
        for (i, x) in (x_lo..=x_hi).enumerate() {
            let s = ncc(img, tmpl, x as usize, y as usize);
            scores[j * ww + i] = s;
            if s > best.2 {
                best = (i, j, s);
            }
        }
    }
    let (bi, bj, bs) = best;
    let sub = |m: f32, c: f32, p: f32| {
        let d = m - 2.0 * c + p;
        if d.abs() > 1e-9 && m > f32::MIN && p > f32::MIN {
            (0.5 * (m - p) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    };
    let ox = if bi > 0 && bi + 1 < ww { sub(scores[bj * ww + bi - 1], bs, scores[bj * ww + bi + 1]) } else { 0.0 };
    let oy = if bj > 0 && bj + 1 < hh2 { sub(scores[(bj - 1) * ww + bi], bs, scores[(bj + 1) * ww + bi]) } else { 0.0 };
    ((x_lo + bi as isize) as f32 + ox + hw as f32, (y_lo + bj as isize) as f32 + oy + hh as f32, bs)
}

/// Track a region. `rect` = (centre x, centre y, width, height), normalised
/// 0..1 of the source frame at `t0`.
pub fn track_region(p: &mut dyn FrameProvider, t0: f64, t1: f64, rect: (f64, f64, f64, f64), o: &TrackOpts, progress: &mut dyn FnMut(f32) -> bool) -> Vec<TrackPoint> {
    let mut out = vec![];
    let Some((w, h, d)) = p.frame(t0) else { return out };
    let g = Gray::from_rgba(w, h, &d, o.max_w);
    let tw = ((rect.2 * g.w as f64).round() as usize).clamp(4, g.w - 1);
    let th = ((rect.3 * g.h as f64).round() as usize).clamp(4, g.h - 1);
    let mut cx = (rect.0 * g.w as f64) as f32;
    let mut cy = (rect.1 * g.h as f64) as f32;
    let tx0 = ((cx as isize) - tw as isize / 2).clamp(0, (g.w - tw) as isize) as usize;
    let ty0 = ((cy as isize) - th as isize / 2).clamp(0, (g.h - th) as isize) as usize;
    let mut tmpl = g.crop(tx0, ty0, tw, th);
    let (gw, gh) = (g.w as f64, g.h as f64);
    out.push(TrackPoint { t: t0, x: rect.0, y: rect.1, score: 1.0 });
    let n = ((t1 - t0) / o.step).ceil().max(1.0) as usize;
    for k in 1..n {
        let t = t0 + k as f64 * o.step;
        let Some((w, h, d)) = p.frame(t) else { break };
        let g = Gray::from_rgba(w, h, &d, o.max_w);
        if g.w as f64 != gw || g.h as f64 != gh {
            break;
        }
        let (nx, ny, s) = match_template(&g, &tmpl, cx, cy, o.search);
        if s >= o.min_score {
            cx = nx;
            cy = ny;
            if s > 0.8 && o.update_rate > 0.0 {
                let x0 = ((cx.round() as isize) - tw as isize / 2).clamp(0, (g.w - tw) as isize) as usize;
                let y0 = ((cy.round() as isize) - th as isize / 2).clamp(0, (g.h - th) as isize) as usize;
                let cur = g.crop(x0, y0, tw, th);
                for (a, b) in tmpl.data.iter_mut().zip(&cur.data) {
                    *a = *a * (1.0 - o.update_rate) + b * o.update_rate;
                }
            }
        }
        out.push(TrackPoint { t, x: cx as f64 / gw, y: cy as f64 / gh, score: s });
        if !progress(k as f32 / n as f32) {
            break;
        }
    }
    out
}

// ------------------------------------------------------------------ subjects / auto-reframe

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubjectPoint {
    pub t: f64,
    /// subject centre, normalised 0..1
    pub cx: f64,
    pub cy: f64,
    pub conf: f32,
    /// "face" (sidecar) or "saliency" (fallback)
    pub source: String,
}

fn is_skin(r: f32, g: f32, b: f32) -> bool {
    // YCbCr skin box (Chai & Ngan), widely used and tone-inclusive enough as a hint
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    y > 40.0 && (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr)
}

/// Pure-Rust saliency centroid: motion vs. the previous frame + local
/// contrast + skin-tone hint. Returns (cx, cy, confidence) normalised.
pub fn saliency_centroid(prev: Option<&Gray>, w: u32, h: u32, rgba: &[u8], max_w: u32) -> ((f64, f64, f32), Gray) {
    let g = Gray::from_rgba(w, h, rgba, max_w);
    let f = (w as usize / g.w).max(1);
    let mut wmap = vec![0.0f32; g.w * g.h];
    for y in 0..g.h {
        for x in 0..g.w {
            let c = g.at(x, y);
            // contrast vs the 3x3 neighbourhood
            let mut m = 0.0;
            let mut k = 0.0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < g.w && (yy as usize) < g.h {
                        m += g.at(xx as usize, yy as usize);
                        k += 1.0;
                    }
                }
            }
            let contrast = (c - m / k).abs() * 4.0;
            let motion = prev.filter(|p| p.w == g.w && p.h == g.h).map(|p| (c - p.at(x, y)).abs() * 6.0).unwrap_or(0.0);
            let i = ((y * f).min(h as usize - 1) * w as usize + (x * f).min(w as usize - 1)) * 4;
            let skin = if is_skin(rgba[i] as f32, rgba[i + 1] as f32, rgba[i + 2] as f32) { 0.6 } else { 0.0 };
            wmap[y * g.w + x] = contrast + motion + skin;
        }
    }
    // centre bias: subjects are usually near the middle
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    let mx = wmap.iter().cloned().fold(0.0f32, f32::max);
    let thr = mx * 0.35;
    for y in 0..g.h {
        for x in 0..g.w {
            let v = wmap[y * g.w + x];
            if v > thr {
                let nx = (x as f64 + 0.5) / g.w as f64;
                let ny = (y as f64 + 0.5) / g.h as f64;
                let bias = 1.0 - 0.5 * ((nx - 0.5).powi(2) + (ny - 0.5).powi(2));
                let wv = (v - thr) as f64 * bias;
                sx += wv * nx;
                sy += wv * ny;
                sw += wv;
            }
        }
    }
    let res = if sw > 1e-6 { (sx / sw, sy / sw, (mx / 2.0).min(1.0)) } else { (0.5, 0.5, 0.0) };
    (res, g)
}

/// Subject path with the saliency fallback.
pub fn saliency_path(p: &mut dyn FrameProvider, t0: f64, t1: f64, step: f64, progress: &mut dyn FnMut(f32) -> bool) -> Vec<SubjectPoint> {
    let mut out = vec![];
    let mut prev: Option<Gray> = None;
    let n = ((t1 - t0) / step).ceil().max(1.0) as usize;
    for k in 0..n {
        let t = t0 + k as f64 * step;
        let Some((w, h, d)) = p.frame(t) else { break };
        let ((cx, cy, c), g) = saliency_centroid(prev.as_ref(), w, h, &d, 96);
        out.push(SubjectPoint { t, cx, cy, conf: c, source: "saliency".into() });
        prev = Some(g);
        if !progress(k as f32 / n as f32) {
            break;
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceBox {
    /// normalised box: left, top, width, height
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceFrame {
    pub t: f64,
    pub faces: Vec<FaceBox>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceResult {
    pub detector: String,
    pub frames: Vec<FaceFrame>,
}

/// Face detection through `tools/ai/faces.py` (mediapipe, OpenCV Haar
/// fallback). The sidecar decodes the video itself with OpenCV.
pub fn detect_faces_sidecar(video_path: &str, step: f64, python: Option<&Path>, ctx: &JobCtx) -> Result<FaceResult> {
    let params = format!("faces|{step:.3}");
    crate::jobs::cached("faces", video_path, &params, || {
        let py = sidecar::find_python(python).ok_or_else(|| anyhow::anyhow!("Python 3 não encontrado"))?;
        let script = sidecar::script_path("faces.py")?;
        let out = sidecar::temp_path("faces", "json");
        let args = vec!["--video".to_string(), video_path.to_string(), "--out".into(), out.display().to_string(), "--step".into(), format!("{step}")];
        sidecar::run_script(&py, &script, &args, ctx, 0.0, 1.0)?;
        let s = std::fs::read_to_string(&out).context("ler resultado de rostos")?;
        let _ = std::fs::remove_file(&out);
        Ok(serde_json::from_str::<FaceResult>(&s)?)
    })
}

/// Subject points from face detections: the largest face (weighted by score),
/// frames without faces are skipped.
pub fn subjects_from_faces(r: &FaceResult) -> Vec<SubjectPoint> {
    r.frames
        .iter()
        .filter_map(|f| {
            let b = f.faces.iter().max_by(|a, b| (a.w * a.h * a.score as f64).partial_cmp(&(b.w * b.h * b.score as f64)).unwrap())?;
            // aim a bit below the face centre to keep the head in the upper third
            Some(SubjectPoint { t: f.t, cx: b.x + b.w / 2.0, cy: (b.y + b.h * 0.8).min(1.0), conf: b.score, source: "face".into() })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReframeOpts {
    /// Gaussian smoothing sigma (s)
    pub smooth_secs: f64,
    /// subject movements smaller than this (fraction of the frame) are ignored
    pub dead_zone: f64,
    /// maximum pan speed (fraction of the source width per second)
    pub max_speed: f64,
    /// output sampling step (s)
    pub step: f64,
}

impl Default for ReframeOpts {
    fn default() -> Self {
        ReframeOpts { smooth_secs: 0.6, dead_zone: 0.06, max_speed: 0.35, step: 0.25 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropKey {
    pub t: f64,
    /// crop centre, normalised 0..1 of the source
    pub cx: f64,
    pub cy: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropPath {
    /// crop size as a fraction of the source (≤ 1)
    pub crop_w: f64,
    pub crop_h: f64,
    pub keys: Vec<CropKey>,
}

/// Crop size (fraction of the source) for a target aspect (w/h).
pub fn crop_fraction(src_w: f64, src_h: f64, dst_aspect: f64) -> (f64, f64) {
    let src_aspect = src_w / src_h;
    if dst_aspect < src_aspect {
        (dst_aspect / src_aspect, 1.0)
    } else {
        (1.0, src_aspect / dst_aspect)
    }
}

fn resample_points(points: &[SubjectPoint], t0: f64, t1: f64, step: f64, get: fn(&SubjectPoint) -> f64) -> Vec<(f64, f64)> {
    let mut out = vec![];
    let mut t = t0;
    while t <= t1 + 1e-9 {
        let v = if points.is_empty() {
            0.5
        } else {
            let i = points.partition_point(|p| p.t < t);
            if i == 0 {
                get(&points[0])
            } else if i >= points.len() {
                get(&points[points.len() - 1])
            } else {
                let (a, b) = (&points[i - 1], &points[i]);
                let u = ((t - a.t) / (b.t - a.t).max(1e-9)).clamp(0.0, 1.0);
                get(a) * (1.0 - u) + get(b) * u
            }
        };
        out.push((t, v));
        t += step;
    }
    out
}

fn smooth_axis(v: &[(f64, f64)], o: &ReframeOpts, lo: f64, hi: f64) -> Vec<f64> {
    if v.is_empty() {
        return vec![];
    }
    // dead zone (hysteresis): hold the camera until the subject leaves the zone
    let mut held = Vec::with_capacity(v.len());
    let mut cur = v[0].1;
    for (_, x) in v {
        if (x - cur).abs() > o.dead_zone {
            cur = x - o.dead_zone * (x - cur).signum() * 0.5;
        }
        held.push(cur);
    }
    let sm = gaussian_smooth(&held, o.smooth_secs / o.step);
    // speed limit
    let maxd = o.max_speed * o.step;
    let mut out = Vec::with_capacity(sm.len());
    let mut p = sm[0].clamp(lo, hi);
    for x in sm {
        let x = x.clamp(lo, hi);
        p += (x - p).clamp(-maxd, maxd);
        out.push(p);
    }
    out
}

/// Smoothed crop path following the subject, clamped so the crop stays inside
/// the source frame.
pub fn reframe_path(points: &[SubjectPoint], t0: f64, t1: f64, src_w: f64, src_h: f64, dst_aspect: f64, o: &ReframeOpts) -> CropPath {
    let (cw, ch) = crop_fraction(src_w, src_h, dst_aspect);
    let mut pts: Vec<SubjectPoint> = points.iter().filter(|p| p.conf > 0.05).cloned().collect();
    pts.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
    let xs = resample_points(&pts, t0, t1, o.step, |p| p.cx);
    let ys = resample_points(&pts, t0, t1, o.step, |p| p.cy);
    let sx = smooth_axis(&xs, o, cw / 2.0, 1.0 - cw / 2.0);
    let sy = smooth_axis(&ys, o, ch / 2.0, 1.0 - ch / 2.0);
    let keys = xs.iter().zip(sx.iter().zip(&sy)).map(|((t, _), (x, y))| CropKey { t: *t, cx: *x, cy: *y }).collect();
    CropPath { crop_w: cw, crop_h: ch, keys }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::FnFrames;

    fn lattice(ix: i64, iy: i64) -> f64 {
        let mut h = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (iy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 29;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 32;
        (h % 10_000) as f64 / 10_000.0
    }

    /// Broadband "value noise" texture (random lattice, bilinear), defined at
    /// any real coordinate so sub-pixel shifts are exact.
    fn texture(x: f64, y: f64) -> f32 {
        let s = 2.0; // lattice spacing in pixels
        let (fx, fy) = (x / s, y / s);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (u, v) = (fx - x0, fy - y0);
        let (ix, iy) = (x0 as i64, y0 as i64);
        let a = lattice(ix, iy) * (1.0 - u) + lattice(ix + 1, iy) * u;
        let b = lattice(ix, iy + 1) * (1.0 - u) + lattice(ix + 1, iy + 1) * u;
        (0.25 + 0.5 * (a * (1.0 - v) + b * v)) as f32
    }

    fn img(w: usize, h: usize, sx: f64, sy: f64) -> Gray {
        let mut g = Gray::new(w, h);
        for y in 0..h {
            for x in 0..w {
                g.data[y * w + x] = texture(x as f64 - sx, y as f64 - sy);
            }
        }
        g
    }

    #[test]
    fn phase_correlation_recovers_shift() {
        let a = img(128, 96, 0.0, 0.0);
        for (sx, sy) in [(7.0, -4.0), (3.4, 2.6), (-11.0, 5.5)] {
            let b = img(128, 96, sx, sy);
            let (dx, dy, r) = phase_correlate(&a, &b);
            assert!((dx as f64 - sx).abs() < 0.5 && (dy as f64 - sy).abs() < 0.5, "want ({sx},{sy}) got ({dx},{dy})");
            assert!(r > 0.1);
        }
    }

    #[test]
    fn motion_estimates_rotation() {
        let (w, h) = (160usize, 120usize);
        let ang = 1.5f64.to_radians();
        let a = img(w, h, 0.0, 0.0);
        let mut b = Gray::new(w, h);
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        for y in 0..h {
            for x in 0..w {
                // b = a rotated by +ang around the centre
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                let (sx, sy) = (dx * ang.cos() + dy * ang.sin(), -dx * ang.sin() + dy * ang.cos());
                b.data[y * w + x] = texture(sx + cx, sy + cy);
            }
        }
        let m = estimate_motion(&a, &b);
        assert!((m.angle as f64 - ang).abs() < 0.4f64.to_radians(), "angle {} want {}", m.angle.to_degrees(), ang.to_degrees());
        assert!((m.scale - 1.0).abs() < 0.02);
    }

    fn rgba_of(g: &Gray) -> Vec<u8> {
        g.data.iter().flat_map(|v| {
            let c = (v * 255.0).clamp(0.0, 255.0) as u8;
            [c, c, c, 255]
        }).collect()
    }

    #[test]
    fn stabilization_cancels_jitter() {
        let jitter = |k: usize| -> (f64, f64) { (((k * 7919) % 13) as f64 - 6.0, ((k * 104729) % 9) as f64 - 4.0) };
        let mut p = FnFrames(|t: f64| {
            let k = (t * 30.0).round() as usize;
            let (jx, jy) = jitter(k);
            let g = img(160, 120, jx, jy);
            Some((160, 120, rgba_of(&g)))
        });
        let path = estimate_camera_path(&mut p, 0.0, 2.0, 1.0 / 30.0, 160, &mut |_| true);
        assert_eq!(path.samples.len(), 60);
        // cumulative path equals the jitter relative to frame 0
        let (j0x, j0y) = jitter(0);
        for (k, s) in path.samples.iter().enumerate() {
            let (jx, jy) = jitter(k);
            assert!((s.x - (jx - j0x)).abs() < 0.75 && (s.y - (jy - j0y)).abs() < 0.75, "k={k} {s:?}");
        }
        let st = stabilize(&path, 1.0, 1.0);
        // corrected position = raw + correction should be smooth (small frame-to-frame change)
        let corrected: Vec<f64> = path.samples.iter().zip(&st.keys).map(|(s, k)| s.x + k.dx).collect();
        let max_step = corrected.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
        assert!(max_step < 0.8, "max step {max_step}");
        assert!(st.zoom > 1.0 && st.zoom < 1.5);
    }

    #[test]
    fn ncc_tracks_moving_square() {
        let (w, h) = (160u32, 120u32);
        let pos = |t: f64| (30.0 + 60.0 * t, 40.0 + 25.0 * t);
        let mut p = FnFrames(move |t: f64| {
            let (px, py) = pos(t);
            let mut d = vec![0u8; (w * h * 4) as usize];
            let mut seed = 99u64;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let mut v = 60 + (seed % 40) as u8;
                    if (x as f64) >= px - 8.0 && (x as f64) < px + 8.0 && (y as f64) >= py - 8.0 && (y as f64) < py + 8.0 {
                        v = 230 - ((x + y) % 5) as u8 * 10;
                    }
                    let i = (y * w as usize + x) * 4;
                    d[i] = v;
                    d[i + 1] = v;
                    d[i + 2] = v;
                    d[i + 3] = 255;
                }
            }
            Some((w, h, d))
        });
        let (x0, y0) = pos(0.0);
        let rect = (x0 / w as f64, y0 / h as f64, 24.0 / w as f64, 24.0 / h as f64);
        let tr = track_region(&mut p, 0.0, 1.0, rect, &TrackOpts { max_w: 160, ..Default::default() }, &mut |_| true);
        assert!(tr.len() >= 29);
        for tp in &tr {
            let (ex, ey) = pos(tp.t);
            let (gx, gy) = (tp.x * w as f64, tp.y * h as f64);
            assert!((gx - ex).abs() < 1.5 && (gy - ey).abs() < 1.5, "t={} got ({gx},{gy}) want ({ex},{ey})", tp.t);
        }
    }

    #[test]
    fn saliency_finds_moving_bright_object() {
        let mk = |x0: usize| {
            let (w, h) = (192u32, 108u32);
            let mut d = vec![20u8; (w * h * 4) as usize];
            for y in 40..70 {
                for x in x0..x0 + 20 {
                    let i = (y * w as usize + x) * 4;
                    d[i] = 250;
                    d[i + 1] = 250;
                    d[i + 2] = 250;
                }
            }
            (w, h, d)
        };
        let (w, h, d0) = mk(130);
        let (_, g0) = saliency_centroid(None, w, h, &d0, 96);
        let (_, _, d1) = mk(134);
        let ((cx, cy, conf), _) = saliency_centroid(Some(&g0), w, h, &d1, 96);
        assert!(cx > 0.65 && cx < 0.85, "cx {cx}");
        assert!(cy > 0.3 && cy < 0.7, "cy {cy}");
        assert!(conf > 0.0);
    }

    #[test]
    fn reframe_follows_and_clamps() {
        // subject walks from 0.2 to 0.9 over 4 s in a 16:9 frame
        let pts: Vec<SubjectPoint> = (0..=40).map(|i| SubjectPoint { t: i as f64 * 0.1, cx: 0.2 + 0.7 * i as f64 / 40.0, cy: 0.5, conf: 1.0, source: "face".into() }).collect();
        let cp = reframe_path(&pts, 0.0, 6.0, 1920.0, 1080.0, 9.0 / 16.0, &ReframeOpts::default());
        assert!((cp.crop_w - 0.31640625).abs() < 1e-6);
        assert_eq!(cp.crop_h, 1.0);
        let lo = cp.crop_w / 2.0;
        for k in &cp.keys {
            assert!(k.cx >= lo - 1e-9 && k.cx <= 1.0 - lo + 1e-9);
        }
        assert!(cp.keys.first().unwrap().cx < 0.3);
        assert!(cp.keys.last().unwrap().cx > 0.8);
        // speed limit respected
        for w in cp.keys.windows(2) {
            assert!((w[1].cx - w[0].cx).abs() <= 0.35 * 0.25 + 1e-9);
        }
    }
}
