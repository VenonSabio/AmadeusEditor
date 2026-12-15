//! Colour maths used by the colour effects and the Color page.
//!
//! All functions work on straight (unpremultiplied) sRGB-encoded values
//! 0..1. Exposure and white balance are done in linear light; contrast,
//! curves and wheels in the encoded (perceptual) domain, like most NLEs.
//! `apply_straight` runs a colour function over a premultiplied `Image`.

use rayon::prelude::*;

use crate::image::{luma, Image};

// ------------------------------------------------------------ transfer

#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn luma3(c: [f32; 3]) -> f32 {
    luma(c[0], c[1], c[2])
}

/// Run `f` on the straight colour of every visible pixel of a premultiplied image.
pub fn apply_straight(img: &mut Image, f: impl Fn([f32; 3]) -> [f32; 3] + Sync + Send) {
    img.data.par_chunks_exact_mut(4).for_each(|p| {
        let a = p[3];
        if a <= 1e-6 {
            return;
        }
        let inv = 1.0 / a;
        let o = f([p[0] * inv, p[1] * inv, p[2] * inv]);
        p[0] = o[0].clamp(0.0, 1.0) * a;
        p[1] = o[1].clamp(0.0, 1.0) * a;
        p[2] = o[2].clamp(0.0, 1.0) * a;
    });
}

/// Blend a straight colour toward the processed one (0 = original).
#[inline]
pub fn blend(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

// ------------------------------------------------------------ HSL / HSV

/// RGB -> (hue degrees 0..360, saturation 0..1, lightness 0..1)
pub fn rgb_to_hsl(c: [f32; 3]) -> [f32; 3] {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let l = (max + min) * 0.5;
    let d = max - min;
    if d < 1e-7 {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 { d / (2.0 - max - min).max(1e-7) } else { d / (max + min).max(1e-7) };
    let h = if max == c[0] {
        (c[1] - c[2]) / d + if c[1] < c[2] { 6.0 } else { 0.0 }
    } else if max == c[1] {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    };
    [h * 60.0, s.clamp(0.0, 1.0), l]
}

fn hue2rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        p + (q - p) * 6.0 * t
    } else if t < 0.5 {
        q
    } else if t < 2.0 / 3.0 {
        p + (q - p) * (2.0 / 3.0 - t) * 6.0
    } else {
        p
    }
}

pub fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let (h, s, l) = (hsl[0].rem_euclid(360.0) / 360.0, hsl[1].clamp(0.0, 1.0), hsl[2]);
    if s <= 1e-7 {
        return [l, l, l];
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    [hue2rgb(p, q, h + 1.0 / 3.0), hue2rgb(p, q, h), hue2rgb(p, q, h - 1.0 / 3.0)]
}

/// Saturation as max-min (used by vibrance and qualifiers).
#[inline]
pub fn chroma(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// Change saturation keeping Rec.709 luma.
#[inline]
pub fn saturate(c: [f32; 3], s: f32) -> [f32; 3] {
    let l = luma3(c);
    [l + (c[0] - l) * s, l + (c[1] - l) * s, l + (c[2] - l) * s]
}

/// Luminance-preserving hue rotation (degrees).
pub fn hue_rotate(c: [f32; 3], deg: f32) -> [f32; 3] {
    let (s, co) = deg.to_radians().sin_cos();
    let m = [
        [0.213 + co * 0.787 - s * 0.213, 0.715 - co * 0.715 - s * 0.715, 0.072 - co * 0.072 + s * 0.928],
        [0.213 - co * 0.213 + s * 0.143, 0.715 + co * 0.285 + s * 0.140, 0.072 - co * 0.072 - s * 0.283],
        [0.213 - co * 0.213 - s * 0.787, 0.715 - co * 0.715 + s * 0.715, 0.072 + co * 0.928 + s * 0.072],
    ];
    mat3(&m, c)
}

#[inline]
pub fn mat3(m: &[[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
        m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
        m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2],
    ]
}

/// Colour of a hue (degrees) at full saturation, used by colour wheels.
pub fn hue_color(deg: f32) -> [f32; 3] {
    hsl_to_rgb([deg, 1.0, 0.5])
}

/// Colour wheel position (x, y in -1..1; angle = hue, length = strength) to a
/// zero-mean RGB offset.
pub fn wheel_offset(v: [f32; 2]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1]).sqrt().min(1.0);
    if len < 1e-6 {
        return [0.0; 3];
    }
    let hue = v[1].atan2(v[0]).to_degrees();
    let c = hue_color(hue);
    let m = (c[0] + c[1] + c[2]) / 3.0;
    [(c[0] - m) * len, (c[1] - m) * len, (c[2] - m) * len]
}

// ------------------------------------------------------------ white balance

/// Linear-light RGB gains for temperature (-1 cold .. +1 warm) and tint
/// (-1 green .. +1 magenta). Gains are normalised to keep luma.
pub fn temp_tint_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let t = temperature.clamp(-1.0, 1.0) * 0.35;
    let g = tint.clamp(-1.0, 1.0) * 0.25;
    let gains = [(1.0 + t) * (1.0 + g * 0.5), 1.0 - g, (1.0 - t) * (1.0 + g * 0.5)];
    let l = luma(gains[0], gains[1], gains[2]);
    [gains[0] / l, gains[1] / l, gains[2] / l]
}

/// Linear gains that make `neutral` (straight sRGB) grey.
pub fn neutral_gains(neutral: [f32; 3]) -> [f32; 3] {
    let lin = [srgb_to_linear(neutral[0]).max(1e-4), srgb_to_linear(neutral[1]).max(1e-4), srgb_to_linear(neutral[2]).max(1e-4)];
    let l = luma(lin[0], lin[1], lin[2]);
    [l / lin[0], l / lin[1], l / lin[2]]
}

// ------------------------------------------------------------ color correct

/// Primary colour correction (all neutral at `Default`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorCorrect {
    /// stops (EV), linear light
    pub exposure: f32,
    /// -1..1 (0 = none)
    pub contrast: f32,
    /// contrast pivot 0..1 (default 0.435 ≈ 18% grey in sRGB)
    pub pivot: f32,
    /// multiplier (1 = none)
    pub saturation: f32,
    /// -1..1, boosts low-saturation colours more
    pub vibrance: f32,
    /// -1..1
    pub temperature: f32,
    /// -1..1
    pub tint: f32,
    /// -1..1
    pub highlights: f32,
    /// -1..1
    pub shadows: f32,
    /// -1..1 (white point)
    pub whites: f32,
    /// -1..1 (black point; positive lifts/fades blacks)
    pub blacks: f32,
}

impl Default for ColorCorrect {
    fn default() -> Self {
        ColorCorrect {
            exposure: 0.0,
            contrast: 0.0,
            pivot: 0.435,
            saturation: 1.0,
            vibrance: 0.0,
            temperature: 0.0,
            tint: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
        }
    }
}

impl ColorCorrect {
    pub fn is_identity(&self) -> bool {
        let d = ColorCorrect { pivot: self.pivot, ..Default::default() };
        *self == d
    }

    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let mut c = c;
        // exposure + white balance in linear light
        if self.exposure != 0.0 || self.temperature != 0.0 || self.tint != 0.0 {
            let g = temp_tint_gains(self.temperature, self.tint);
            let e = 2f32.powf(self.exposure);
            for k in 0..3 {
                c[k] = linear_to_srgb((srgb_to_linear(c[k].max(0.0)) * e * g[k]).max(0.0));
            }
        }
        // contrast around pivot
        if self.contrast != 0.0 {
            let f = if self.contrast >= 0.0 { 1.0 + self.contrast * 2.0 } else { 1.0 + self.contrast };
            for v in &mut c {
                *v = (*v - self.pivot) * f + self.pivot;
            }
        }
        // shadows / highlights: tonal gains through luma masks
        if self.shadows != 0.0 || self.highlights != 0.0 {
            let l = luma3(c).clamp(0.0, 1.0);
            let ws = (1.0 - l).powi(2) * if self.shadows > 0.0 { l.sqrt() } else { l };
            let wh = l * l * if self.highlights > 0.0 { 1.0 - l } else { l };
            let target = l + self.shadows * 0.6 * ws + self.highlights * 0.6 * wh;
            if l > 1e-4 {
                let k = target / l;
                for v in &mut c {
                    *v *= k;
                }
            } else {
                for v in &mut c {
                    *v += target - l;
                }
            }
        }
        // whites / blacks: levels
        if self.whites != 0.0 || self.blacks != 0.0 {
            let w = 1.0 - self.whites * 0.25;
            let b = -self.blacks * 0.15;
            let r = (w - b).max(1e-3);
            for v in &mut c {
                *v = (*v - b) / r;
            }
        }
        // saturation + vibrance
        if self.saturation != 1.0 || self.vibrance != 0.0 {
            let s = chroma(c).clamp(0.0, 1.0);
            let amt = self.saturation * (1.0 + self.vibrance * (1.0 - s));
            c = saturate(c, amt.max(0.0));
        }
        c
    }

    pub fn apply_image(&self, img: &mut Image) {
        if self.is_identity() {
            return;
        }
        let s = *self;
        apply_straight(img, move |c| s.apply(c));
    }
}

// ------------------------------------------------------------ lift/gamma/gain

/// Colour wheels: each wheel = zero-mean RGB offset (see `wheel_offset`) + master.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct LiftGammaGain {
    pub lift: [f32; 3],
    pub lift_master: f32,
    pub gamma: [f32; 3],
    pub gamma_master: f32,
    pub gain: [f32; 3],
    pub gain_master: f32,
    pub offset: [f32; 3],
    pub offset_master: f32,
}

impl LiftGammaGain {
    pub fn is_identity(&self) -> bool {
        *self == LiftGammaGain::default()
    }

    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let mut o = [0.0; 3];
        for k in 0..3 {
            let lift = (self.lift[k] + self.lift_master) * 0.5;
            let gamma = self.gamma[k] + self.gamma_master;
            let gain = 1.0 + self.gain[k] + self.gain_master;
            let off = (self.offset[k] + self.offset_master) * 0.25;
            let mut v = c[k] + off;
            v = v + lift * (1.0 - v);
            v = v.max(0.0).powf(2f32.powf(-gamma));
            o[k] = v * gain;
        }
        o
    }
}

// ------------------------------------------------------------ curves

/// A monotone cubic (Fritsch–Carlson) curve sampled into a lookup table.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveLut {
    pub table: Vec<f32>,
    pub identity: bool,
}

pub const CURVE_TABLE: usize = 1024;

fn is_identity_points(p: &[[f32; 2]]) -> bool {
    p.iter().all(|q| (q[0] - q[1]).abs() < 1e-6)
}

impl CurveLut {
    pub fn identity() -> CurveLut {
        CurveLut { table: (0..CURVE_TABLE).map(|i| i as f32 / (CURVE_TABLE - 1) as f32).collect(), identity: true }
    }

    /// Points (x, y) in 0..1, any order; fewer than 2 points = identity.
    pub fn from_points(points: &[[f32; 2]]) -> CurveLut {
        let mut p: Vec<[f32; 2]> =
            points.iter().filter(|q| q[0].is_finite() && q[1].is_finite()).map(|q| [q[0].clamp(0.0, 1.0), q[1].clamp(0.0, 1.0)]).collect();
        p.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6);
        if p.len() < 2 || (is_identity_points(&p) && p[0][0] == 0.0 && p[p.len() - 1][0] == 1.0) {
            return CurveLut::identity();
        }
        let n = p.len();
        let xs: Vec<f32> = p.iter().map(|q| q[0]).collect();
        let ys: Vec<f32> = p.iter().map(|q| q[1]).collect();
        let mut d = vec![0.0f32; n - 1];
        for i in 0..n - 1 {
            d[i] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]);
        }
        let mut m = vec![0.0f32; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { (d[i - 1] + d[i]) * 0.5 };
        }
        for i in 0..n - 1 {
            if d[i].abs() < 1e-9 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }
            let a = m[i] / d[i];
            let b = m[i + 1] / d[i];
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
        let eval = |x: f32| -> f32 {
            if x <= xs[0] {
                return ys[0];
            }
            if x >= xs[n - 1] {
                return ys[n - 1];
            }
            let mut i = 0;
            while i < n - 2 && x > xs[i + 1] {
                i += 1;
            }
            let h = xs[i + 1] - xs[i];
            let t = (x - xs[i]) / h;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            h00 * ys[i] + h10 * h * m[i] + h01 * ys[i + 1] + h11 * h * m[i + 1]
        };
        let table = (0..CURVE_TABLE).map(|i| eval(i as f32 / (CURVE_TABLE - 1) as f32).clamp(0.0, 1.0)).collect();
        CurveLut { table, identity: false }
    }

    #[inline]
    pub fn eval(&self, v: f32) -> f32 {
        if self.identity {
            return v;
        }
        let x = v.clamp(0.0, 1.0) * (CURVE_TABLE - 1) as f32;
        let i = (x as usize).min(CURVE_TABLE - 2);
        let f = x - i as f32;
        self.table[i] + (self.table[i + 1] - self.table[i]) * f
    }
}

/// Master + per-channel curves.
#[derive(Clone, Debug, PartialEq)]
pub struct Curves {
    pub master: CurveLut,
    pub r: CurveLut,
    pub g: CurveLut,
    pub b: CurveLut,
}

impl Default for Curves {
    fn default() -> Self {
        Curves { master: CurveLut::identity(), r: CurveLut::identity(), g: CurveLut::identity(), b: CurveLut::identity() }
    }
}

impl Curves {
    pub fn is_identity(&self) -> bool {
        self.master.identity && self.r.identity && self.g.identity && self.b.identity
    }
    #[inline]
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        [self.r.eval(self.master.eval(c[0])), self.g.eval(self.master.eval(c[1])), self.b.eval(self.master.eval(c[2]))]
    }
}

// ------------------------------------------------------------ HSL adjust

/// Hue range qualifier (degrees) with soft edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueRange {
    pub center: f32,
    pub width: f32,
    pub softness: f32,
}

impl HueRange {
    /// 0..1 weight of a colour (grey pixels get 0).
    pub fn weight(&self, c: [f32; 3]) -> f32 {
        let hsl = rgb_to_hsl(c);
        let d = ((hsl[0] - self.center + 540.0).rem_euclid(360.0) - 180.0).abs();
        let half = self.width * 0.5;
        let w = 1.0 - smooth(half, half + self.softness.max(0.01), d);
        // fade out on near-grey pixels where hue is meaningless
        w * smooth(0.0, 0.08, chroma(c))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct HslAdjust {
    /// degrees
    pub hue: f32,
    /// -1..1
    pub saturation: f32,
    /// -1..1
    pub lightness: f32,
    pub range: Option<HueRange>,
}

impl HslAdjust {
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let w = self.range.map(|r| r.weight(c)).unwrap_or(1.0);
        if w <= 0.0 {
            return c;
        }
        let mut o = c;
        if self.hue != 0.0 {
            o = hue_rotate(o, self.hue);
        }
        if self.saturation != 0.0 {
            o = saturate(o, 1.0 + self.saturation);
        }
        if self.lightness != 0.0 {
            let l = self.lightness;
            for v in &mut o {
                *v = if l > 0.0 { *v + (1.0 - *v) * l } else { *v * (1.0 + l) };
            }
        }
        blend(c, o, w)
    }
}

// ------------------------------------------------------------ misc

/// Photoshop-like colour balance: per tonal range shifts on the
/// cyan-red, magenta-green and yellow-blue axes (-1..1).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ColorBalance {
    pub shadows: [f32; 3],
    pub midtones: [f32; 3],
    pub highlights: [f32; 3],
    pub preserve_luminosity: bool,
}

impl ColorBalance {
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let l = luma3(c).clamp(0.0, 1.0);
        let ws = (1.0 - l * 2.0).clamp(0.0, 1.0).powf(0.8);
        let wh = (l * 2.0 - 1.0).clamp(0.0, 1.0).powf(0.8);
        let wm = (1.0 - ws - wh).max(0.0);
        let mut o = c;
        for k in 0..3 {
            let s = self.shadows[k] * ws + self.midtones[k] * wm + self.highlights[k] * wh;
            o[k] += s * 0.25;
        }
        if self.preserve_luminosity {
            let nl = luma3(o);
            let d = l - nl;
            o = [o[0] + d, o[1] + d, o[2] + d];
        }
        o
    }
}

/// Per-channel low/high percentiles (0..1) of an image's visible pixels;
/// returns ([lo r,g,b,luma], [hi r,g,b,luma]).
pub fn percentiles(img: &Image, low: f32, high: f32) -> ([f32; 4], [f32; 4]) {
    const B: usize = 1024;
    let step = (((img.width as usize * img.height as usize) / 400_000) as f64).sqrt().ceil().max(1.0) as usize;
    let w = img.width as usize;
    let rows: Vec<usize> = (0..img.height as usize).step_by(step).collect();
    let hist = rows
        .par_iter()
        .fold(
            || vec![0u32; B * 4],
            |mut h, &y| {
                for x in (0..w).step_by(step) {
                    let i = (y * w + x) * 4;
                    let a = img.data[i + 3];
                    if a <= 1e-4 {
                        continue;
                    }
                    let c = [img.data[i] / a, img.data[i + 1] / a, img.data[i + 2] / a];
                    let l = luma3(c);
                    for (k, v) in [c[0], c[1], c[2], l].iter().enumerate() {
                        let bi = ((v.clamp(0.0, 1.0)) * (B - 1) as f32) as usize;
                        h[k * B + bi] += 1;
                    }
                }
                h
            },
        )
        .reduce(
            || vec![0u32; B * 4],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let mut lo = [0.0; 4];
    let mut hi = [1.0; 4];
    for k in 0..4 {
        let h = &hist[k * B..(k + 1) * B];
        let total: u64 = h.iter().map(|&v| v as u64).sum();
        if total == 0 {
            continue;
        }
        let (tl, th) = ((total as f64 * low as f64) as u64, (total as f64 * high as f64) as u64);
        let mut acc = 0u64;
        let mut found_lo = false;
        for (i, &v) in h.iter().enumerate() {
            acc += v as u64;
            if !found_lo && acc > tl {
                lo[k] = i as f32 / (B - 1) as f32;
                found_lo = true;
            }
            if acc >= th.max(1) {
                hi[k] = i as f32 / (B - 1) as f32;
                break;
            }
        }
    }
    (lo, hi)
}

/// A full grade (as built by the Color page): primaries, wheels, curves, HSL
/// and an optional LUT, applied in that order.
#[derive(Clone, Default)]
pub struct Grade {
    pub primaries: ColorCorrect,
    pub wheels: LiftGammaGain,
    pub curves: Curves,
    pub hsl: Vec<HslAdjust>,
    pub lut: Option<(std::sync::Arc<crate::lut::Lut>, f32)>,
}

impl Grade {
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let mut c = self.primaries.apply(c);
        if !self.wheels.is_identity() {
            c = self.wheels.apply(c);
        }
        if !self.curves.is_identity() {
            c = self.curves.apply([c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
        }
        for h in &self.hsl {
            c = h.apply(c);
        }
        if let Some((lut, k)) = &self.lut {
            let l = lut.apply(c, crate::lut::LutInterp::Tetrahedral);
            c = blend(c, l, *k);
        }
        c
    }

    pub fn apply_image(&self, img: &mut Image) {
        apply_straight(img, |c| self.apply(c));
    }
}
