//! Low-level DSP building blocks shared by the effects, the mixer and the
//! analysis code: dB helpers, RBJ biquads, delay lines, envelope followers and
//! a windowed-sinc interpolation table.

use std::f64::consts::PI;
use std::sync::OnceLock;

/// Smallest level reported by meters / analysis (dBFS).
pub const MIN_DB: f64 = -144.0;

#[inline]
pub fn db_to_lin(db: f64) -> f64 {
    if db <= MIN_DB { 0.0 } else { 10f64.powf(db / 20.0) }
}

#[inline]
pub fn lin_to_db(x: f64) -> f64 {
    if x <= 1e-12 { MIN_DB } else { (20.0 * x.log10()).max(MIN_DB) }
}

/// One-pole smoothing coefficient for a time constant in milliseconds.
#[inline]
pub fn time_coef(ms: f64, rate: u32) -> f64 {
    let n = ms.max(0.001) * 0.001 * rate as f64;
    (-1.0 / n).exp()
}

/// Constant-power pan law, normalised to unity at the centre:
/// `gl = sqrt(2)·cos(θ)`, `gr = sqrt(2)·sin(θ)`, `θ = (pan+1)·π/4`.
/// gl² + gr² = 2 for every pan value; hard left gives +3 dB on L and silence on R.
#[inline]
pub fn pan_gains(pan: f64) -> (f64, f64) {
    let p = pan.clamp(-1.0, 1.0);
    let th = (p + 1.0) * PI * 0.25;
    (std::f64::consts::SQRT_2 * th.cos(), std::f64::consts::SQRT_2 * th.sin())
}

/// Equal-power fade curve: 0 -> 0, 1 -> 1, sin(x·π/2).
#[inline]
pub fn equal_power(x: f64) -> f64 {
    (x.clamp(0.0, 1.0) * PI * 0.5).sin()
}

// ------------------------------------------------------------------ biquad

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BiquadKind {
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
    Allpass,
    Peaking,
    LowShelf,
    HighShelf,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Coefs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Coefs {
    pub const IDENTITY: Coefs = Coefs { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    /// RBJ "Audio EQ Cookbook" designs. `q` is the quality factor (for shelves
    /// it is used as Q too; 0.707 gives the classic Butterworth-like shelf).
    pub fn design(kind: BiquadKind, rate: u32, freq: f64, q: f64, gain_db: f64) -> Coefs {
        let fs = rate as f64;
        let f = freq.clamp(1.0, fs * 0.4999);
        let q = q.max(0.01);
        let w0 = 2.0 * PI * f / fs;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let a = 10f64.powf(gain_db / 40.0);
        let (b0, b1, b2, a0, a1, a2) = match kind {
            BiquadKind::Lowpass => ((1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
            BiquadKind::Highpass => ((1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
            BiquadKind::Bandpass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
            BiquadKind::Notch => (1.0, -2.0 * cw, 1.0, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
            BiquadKind::Allpass => (1.0 - alpha, -2.0 * cw, 1.0 + alpha, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
            BiquadKind::Peaking => (1.0 + alpha * a, -2.0 * cw, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cw, 1.0 - alpha / a),
            BiquadKind::LowShelf => {
                let s = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cw + s),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cw),
                    a * ((a + 1.0) - (a - 1.0) * cw - s),
                    (a + 1.0) + (a - 1.0) * cw + s,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cw),
                    (a + 1.0) + (a - 1.0) * cw - s,
                )
            }
            BiquadKind::HighShelf => {
                let s = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cw + s),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cw),
                    a * ((a + 1.0) + (a - 1.0) * cw - s),
                    (a + 1.0) - (a - 1.0) * cw + s,
                    2.0 * ((a - 1.0) - (a + 1.0) * cw),
                    (a + 1.0) - (a - 1.0) * cw - s,
                )
            }
        };
        Coefs { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    /// Magnitude response (linear) at `freq`.
    pub fn magnitude(&self, freq: f64, rate: u32) -> f64 {
        let w = 2.0 * PI * freq / rate as f64;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt()
    }
}

/// Stereo biquad (transposed direct form II, f64 state). Coefficients are only
/// recomputed when the design parameters change.
#[derive(Clone, Debug)]
pub struct Biquad {
    pub c: Coefs,
    z1: [f64; 2],
    z2: [f64; 2],
    key: (u8, u32, f64, f64, f64),
}

impl Default for Biquad {
    fn default() -> Self {
        Biquad { c: Coefs::IDENTITY, z1: [0.0; 2], z2: [0.0; 2], key: (255, 0, -1.0, -1.0, -1.0) }
    }
}

impl Biquad {
    pub fn set(&mut self, kind: BiquadKind, rate: u32, freq: f64, q: f64, gain_db: f64) {
        let key = (kind as u8, rate, freq, q, gain_db);
        if key != self.key {
            self.key = key;
            self.c = Coefs::design(kind, rate, freq, q, gain_db);
        }
    }

    pub fn set_identity(&mut self) {
        self.c = Coefs::IDENTITY;
        self.key = (254, 0, 0.0, 0.0, 0.0);
    }

    #[inline]
    pub fn tick(&mut self, ch: usize, x: f64) -> f64 {
        let c = &self.c;
        let y = c.b0 * x + self.z1[ch];
        self.z1[ch] = c.b1 * x - c.a1 * y + self.z2[ch];
        self.z2[ch] = c.b2 * x - c.a2 * y;
        y
    }

    /// Process a stereo interleaved buffer in place.
    pub fn process(&mut self, buf: &mut [f32]) {
        for fr in buf.chunks_exact_mut(2) {
            fr[0] = self.tick(0, fr[0] as f64) as f32;
            fr[1] = self.tick(1, fr[1] as f64) as f32;
        }
    }

    pub fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }
}

// ------------------------------------------------------------------ delay line

/// Stereo delay line with fractional (cubic) reads. Capacity fixed at creation
/// or `ensure`; never allocates while processing.
#[derive(Clone, Debug, Default)]
pub struct DelayLine {
    buf: Vec<[f32; 2]>,
    w: usize,
}

impl DelayLine {
    pub fn new(cap: usize) -> Self {
        DelayLine { buf: vec![[0.0; 2]; cap.max(4)], w: 0 }
    }
    /// Make sure at least `cap` samples of history fit (reallocates only when growing).
    pub fn ensure(&mut self, cap: usize) {
        if self.buf.len() < cap.max(4) {
            *self = DelayLine::new(cap.max(4).next_power_of_two());
        }
    }
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    pub fn reset(&mut self) {
        for v in self.buf.iter_mut() {
            *v = [0.0; 2];
        }
        self.w = 0;
    }
    #[inline]
    pub fn push(&mut self, s: [f32; 2]) {
        self.buf[self.w] = s;
        self.w += 1;
        if self.w == self.buf.len() {
            self.w = 0;
        }
    }
    /// Sample written `d` pushes ago (d = 1 is the latest).
    #[inline]
    pub fn tap(&self, d: usize) -> [f32; 2] {
        let n = self.buf.len();
        let d = d.clamp(1, n);
        self.buf[(self.w + n - d) % n]
    }
    #[inline]
    pub fn tap_ch(&self, ch: usize, d: usize) -> f32 {
        self.tap(d)[ch]
    }
    /// Fractional delay `d` (>= 1) with 4-point cubic interpolation, one channel.
    #[inline]
    pub fn read_frac(&self, ch: usize, d: f64) -> f32 {
        let n = self.buf.len();
        let d = d.clamp(1.0, (n - 3) as f64);
        let i = d.floor() as usize;
        let f = (d - i as f64) as f32;
        let ym1 = self.tap_ch(ch, i.max(2) - 1);
        let y0 = self.tap_ch(ch, i);
        let y1 = self.tap_ch(ch, i + 1);
        let y2 = self.tap_ch(ch, i + 2);
        hermite(ym1, y0, y1, y2, f)
    }
}

/// 4-point, 3rd-order Hermite interpolation between y0 (f=0) and y1 (f=1).
#[inline]
pub fn hermite(ym1: f32, y0: f32, y1: f32, y2: f32, f: f32) -> f32 {
    let c0 = y0;
    let c1 = 0.5 * (y1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    ((c3 * f + c2) * f + c1) * f + c0
}

// ------------------------------------------------------------------ envelope

/// Attack/release envelope follower on a linear level.
#[derive(Clone, Copy, Debug, Default)]
pub struct Envelope {
    pub value: f64,
    att: f64,
    rel: f64,
}

impl Envelope {
    pub fn set(&mut self, attack_ms: f64, release_ms: f64, rate: u32) {
        self.att = time_coef(attack_ms, rate);
        self.rel = time_coef(release_ms, rate);
    }
    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let c = if x > self.value { self.att } else { self.rel };
        self.value = x + c * (self.value - x);
        self.value
    }
    pub fn reset(&mut self) {
        self.value = 0.0;
    }
}

/// DC blocker (one-pole high-pass at ~10 Hz).
#[derive(Clone, Copy, Debug, Default)]
pub struct DcBlock {
    x1: [f64; 2],
    y1: [f64; 2],
}

impl DcBlock {
    #[inline]
    pub fn tick(&mut self, ch: usize, x: f64, rate: u32) -> f64 {
        let r = 1.0 - (2.0 * PI * 10.0 / rate as f64);
        let y = x - self.x1[ch] + r * self.y1[ch];
        self.x1[ch] = x;
        self.y1[ch] = y;
        y
    }
    pub fn reset(&mut self) {
        *self = DcBlock::default();
    }
}

// ------------------------------------------------------------------ sinc table

/// Zero crossings on each side of the interpolation kernel at cutoff 1.
pub const SINC_ZC: usize = 16;
const SINC_RES: usize = 512;

/// Blackman-windowed sinc sampled at SINC_RES points per zero crossing.
fn sinc_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        let n = SINC_ZC * SINC_RES + 2;
        (0..n)
            .map(|i| {
                let x = i as f64 / SINC_RES as f64;
                if x >= SINC_ZC as f64 {
                    return 0.0;
                }
                let s = if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let u = 0.5 + 0.5 * x / SINC_ZC as f64; // 0.5..1 => right half of the window
                let w = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
                (s * w) as f32
            })
            .collect()
    })
}

/// Band-limited interpolator: kernel `cutoff·h(cutoff·x)` where `h` is the
/// windowed sinc. `cutoff` < 1 widens the kernel for anti-aliased decimation.
#[derive(Clone, Copy)]
pub struct SincInterp {
    table: &'static [f32],
}

impl Default for SincInterp {
    fn default() -> Self {
        SincInterp { table: sinc_table() }
    }
}

impl SincInterp {
    /// Radius (in input samples) of the kernel for a cutoff.
    #[inline]
    pub fn radius(cutoff: f64) -> usize {
        (SINC_ZC as f64 / cutoff.clamp(0.0625, 1.0)).ceil() as usize + 1
    }

    #[inline]
    fn h(&self, y: f64) -> f32 {
        let y = y.abs() * SINC_RES as f64;
        let i = y as usize;
        if i + 1 >= self.table.len() {
            return 0.0;
        }
        let f = (y - i as f64) as f32;
        self.table[i] + (self.table[i + 1] - self.table[i]) * f
    }

    /// Interpolate stereo `src` (interleaved) at fractional frame position `pos`.
    /// Frames outside `src` count as silence.
    #[inline]
    pub fn sample(&self, src: &[f32], pos: f64, cutoff: f64) -> [f32; 2] {
        let frames = (src.len() / 2) as isize;
        let c = cutoff.clamp(0.0625, 1.0);
        let r = Self::radius(c) as isize;
        let base = pos.floor() as isize;
        let mut acc = [0.0f32; 2];
        let mut wsum = 0.0f32;
        let lo = (base - r + 1).max(0);
        let hi = (base + r).min(frames - 1);
        let mut i = base - r + 1;
        while i <= base + r {
            let w = self.h((pos - i as f64) * c);
            wsum += w;
            if i >= lo && i <= hi {
                let k = i as usize * 2;
                acc[0] += src[k] * w;
                acc[1] += src[k + 1] * w;
            }
            i += 1;
        }
        // normalise the DC gain (removes table ripple at low cutoffs)
        if wsum.abs() > 1e-6 {
            acc[0] /= wsum;
            acc[1] /= wsum;
        }
        acc
    }
}

/// Peak and RMS (linear) per channel of a stereo interleaved block.
pub fn peak_rms(buf: &[f32]) -> ([f32; 2], [f32; 2]) {
    let mut pk = [0.0f32; 2];
    let mut ss = [0.0f64; 2];
    for fr in buf.chunks_exact(2) {
        for c in 0..2 {
            let v = fr[c];
            pk[c] = pk[c].max(v.abs());
            ss[c] += (v as f64) * (v as f64);
        }
    }
    let n = (buf.len() / 2).max(1) as f64;
    (pk, [(ss[0] / n).sqrt() as f32, (ss[1] / n).sqrt() as f32])
}

/// FNV-1a hash for stable state keys (no allocation).
#[inline]
pub fn hash_str(seed: u64, s: &str) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pan_law_constant_power() {
        for i in 0..=20 {
            let p = -1.0 + i as f64 * 0.1;
            let (l, r) = pan_gains(p);
            assert!((l * l + r * r - 2.0).abs() < 1e-9);
        }
        let (l, r) = pan_gains(0.0);
        assert!((l - 1.0).abs() < 1e-12 && (r - 1.0).abs() < 1e-12);
        let (l, r) = pan_gains(-1.0);
        assert!((l - std::f64::consts::SQRT_2).abs() < 1e-12 && r.abs() < 1e-12);
    }

    #[test]
    fn sinc_interp_reproduces_samples() {
        let src: Vec<f32> = (0..400).flat_map(|i| {
            let v = (i as f32 * 0.05).sin();
            [v, -v]
        }).collect();
        let s = SincInterp::default();
        for &p in &[100.0, 150.25, 200.5, 250.75] {
            let v = s.sample(&src, p, 1.0);
            let e = (p as f32 * 0.05).sin();
            assert!((v[0] - e).abs() < 2e-3, "{p}: {} vs {e}", v[0]);
            assert!((v[1] + e).abs() < 2e-3);
        }
    }
}
