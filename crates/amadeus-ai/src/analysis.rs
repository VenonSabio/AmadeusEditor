//! Pure-Rust media analysis: silences, loudness, onsets/beats/BPM, scene cuts,
//! motion, "interesting moment" scoring, filler words and bad takes.
//!
//! Everything here works on plain sample/frame data so it is unit-tested on
//! synthetic signals. Times are seconds in the analysed signal (media source
//! time when fed from `MediaPool`).

use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

use crate::transcribe::{Transcript, WordT};

/// [start, end) in seconds.
pub type Span = (f64, f64);

// ------------------------------------------------------------------ spans

/// Sort and merge overlapping/touching spans (gaps ≤ `join` are merged).
pub fn merge_spans(mut v: Vec<Span>, join: f64) -> Vec<Span> {
    v.retain(|s| s.1 > s.0);
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut out: Vec<Span> = vec![];
    for s in v {
        if let Some(l) = out.last_mut() {
            if s.0 <= l.1 + join {
                l.1 = l.1.max(s.1);
                continue;
            }
        }
        out.push(s);
    }
    out
}

/// Complement of merged spans within [0, dur).
pub fn invert_spans(spans: &[Span], dur: f64) -> Vec<Span> {
    let mut out = vec![];
    let mut t = 0.0;
    for s in merge_spans(spans.to_vec(), 0.0) {
        if s.0 > t {
            out.push((t, s.0.min(dur)));
        }
        t = t.max(s.1);
    }
    if t < dur {
        out.push((t, dur));
    }
    out.retain(|s| s.1 > s.0 + 1e-9);
    out
}

pub fn total_len(spans: &[Span]) -> f64 {
    spans.iter().map(|s| s.1 - s.0).sum()
}

/// Overlap length of a span with a set of spans.
pub fn overlap(s: Span, set: &[Span]) -> f64 {
    set.iter().map(|o| (s.1.min(o.1) - s.0.max(o.0)).max(0.0)).sum()
}

// ------------------------------------------------------------------ audio basics

pub fn to_mono(stereo: &[f32]) -> Vec<f32> {
    stereo.chunks_exact(2).map(|c| 0.5 * (c[0] + c[1])).collect()
}

pub fn db(x: f64) -> f64 {
    10.0 * (x + 1e-12).log10()
}

/// RMS in dBFS per hop (non-overlapping windows of `hop` seconds).
pub fn rms_db(mono: &[f32], rate: u32, hop: f64) -> Vec<f32> {
    let n = ((hop * rate as f64).round() as usize).max(1);
    mono.chunks(n).map(|c| db(c.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / c.len() as f64) as f32).collect()
}

fn percentile(v: &[f32], p: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * p).round() as usize]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SilenceOpts {
    /// dBFS below which audio counts as silence (used when `auto` is off)
    pub threshold_db: f32,
    /// derive the threshold from the noise floor / speech level of the file
    pub auto: bool,
    /// shortest pause that is removed (s)
    pub min_silence: f64,
    /// audio kept on each side of a removed pause (s)
    pub padding: f64,
    /// analysis hop (s)
    pub hop: f64,
}

impl Default for SilenceOpts {
    fn default() -> Self {
        SilenceOpts { threshold_db: -40.0, auto: true, min_silence: 0.5, padding: 0.12, hop: 0.01 }
    }
}

/// Threshold actually used for a loudness profile.
pub fn silence_threshold(levels: &[f32], o: &SilenceOpts) -> f32 {
    if !o.auto {
        return o.threshold_db;
    }
    let floor = percentile(levels, 0.10).max(-90.0);
    let speech = percentile(levels, 0.90);
    if speech - floor < 6.0 {
        // no dynamic range: only digital silence counts
        return o.threshold_db.min(floor - 1.0);
    }
    (floor + 0.3 * (speech - floor)).clamp(-60.0, -20.0)
}

/// Silent ranges (already shrunk by `padding` on edges that touch sound).
pub fn detect_silences(mono: &[f32], rate: u32, o: &SilenceOpts) -> Vec<Span> {
    let lv = rms_db(mono, rate, o.hop);
    silences_from_levels(&lv, o.hop, mono.len() as f64 / rate as f64, o)
}

pub fn silences_from_levels(lv: &[f32], hop: f64, dur: f64, o: &SilenceOpts) -> Vec<Span> {
    let thr = silence_threshold(lv, o);
    let mut out = vec![];
    let mut i = 0;
    while i < lv.len() {
        if lv[i] < thr {
            let j0 = i;
            while i < lv.len() && lv[i] < thr {
                i += 1;
            }
            let (a, b) = (j0 as f64 * hop, (i as f64 * hop).min(dur));
            if b - a >= o.min_silence {
                let a2 = if j0 == 0 { a } else { a + o.padding };
                let b2 = if i >= lv.len() { b } else { b - o.padding };
                if b2 - a2 > 0.05 {
                    out.push((a2, b2));
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

// ------------------------------------------------------------------ loudness (BS.1770)

struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}
impl Biquad {
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

fn k_weighting(rate: u32) -> (Biquad, Biquad) {
    let fs = rate as f64;
    let (f0, g, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b: [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        z: [0.0; 2],
    };
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let d = 1.0 + k / q + k * k;
    let hp = Biquad { b: [1.0, -2.0, 1.0], a: [2.0 * (k * k - 1.0) / d, (1.0 - k / q + k * k) / d], z: [0.0; 2] };
    (shelf, hp)
}

/// Streaming BS.1770-4 loudness meter (K-weighting, 400 ms blocks with 75 %
/// overlap, absolute −70 LUFS and relative −10 LU gates).
pub struct LoudnessMeter {
    filters: [(Biquad, Biquad); 2],
    sub_len: usize,
    sub_acc: f64,
    sub_n: usize,
    subs: Vec<f64>,
}

impl LoudnessMeter {
    pub fn new(rate: u32) -> LoudnessMeter {
        LoudnessMeter { filters: [k_weighting(rate), k_weighting(rate)], sub_len: ((0.1 * rate as f64) as usize).max(1), sub_acc: 0.0, sub_n: 0, subs: vec![] }
    }
    /// Feed interleaved stereo samples.
    pub fn push(&mut self, stereo: &[f32]) {
        for fr in stereo.chunks_exact(2) {
            let mut e = 0.0;
            for ch in 0..2 {
                let (s, h) = &mut self.filters[ch];
                let y = h.run(s.run(fr[ch] as f64));
                e += y * y;
            }
            self.sub_acc += e;
            self.sub_n += 1;
            if self.sub_n == self.sub_len {
                self.subs.push(self.sub_acc / self.sub_len as f64);
                self.sub_acc = 0.0;
                self.sub_n = 0;
            }
        }
    }
    /// Integrated loudness in LUFS (None for silence or < 400 ms).
    pub fn integrated(&self) -> Option<f64> {
        if self.subs.len() < 4 {
            return None;
        }
        let z: Vec<f64> = self.subs.windows(4).map(|w| w.iter().sum::<f64>() / 4.0).collect();
        let l = |e: f64| -0.691 + 10.0 * e.max(1e-20).log10();
        let abs: Vec<f64> = z.into_iter().filter(|e| l(*e) > -70.0).collect();
        if abs.is_empty() {
            return None;
        }
        let rel = l(abs.iter().sum::<f64>() / abs.len() as f64) - 10.0;
        let g: Vec<f64> = abs.into_iter().filter(|e| l(*e) > rel).collect();
        if g.is_empty() {
            return None;
        }
        Some(l(g.iter().sum::<f64>() / g.len() as f64))
    }
}

/// Integrated loudness (LUFS) of interleaved stereo. None for silence.
pub fn integrated_lufs(stereo: &[f32], rate: u32) -> Option<f64> {
    let mut m = LoudnessMeter::new(rate);
    m.push(stereo);
    m.integrated()
}

// ------------------------------------------------------------------ spectral features

/// Frame-level audio features on a fixed hop.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioFeatures {
    pub hop: f64,
    pub rms_db: Vec<f32>,
    /// spectral flatness 0..1 (noise-like = high)
    pub flatness: Vec<f32>,
    /// onset strength (spectral flux, half-wave rectified, normalised)
    pub flux: Vec<f32>,
}

impl AudioFeatures {
    pub fn duration(&self) -> f64 {
        self.rms_db.len() as f64 * self.hop
    }
    pub fn index(&self, t: f64) -> usize {
        ((t / self.hop).floor().max(0.0) as usize).min(self.rms_db.len().saturating_sub(1))
    }
}

/// STFT features with a 2048-sample Hann window (scaled to the rate) and
/// `hop` seconds between frames.
pub fn audio_features(mono: &[f32], rate: u32, hop: f64) -> AudioFeatures {
    let n = if rate >= 32000 { 2048 } else { 1024 };
    let h = ((hop * rate as f64).round() as usize).max(1);
    let frames = mono.len() / h;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let win: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
    let bins = n / 2;
    let mut prev = vec![0.0f32; bins];
    let mut f = AudioFeatures { hop: h as f64 / rate as f64, rms_db: Vec::with_capacity(frames), flatness: Vec::with_capacity(frames), flux: Vec::with_capacity(frames) };
    let mut buf = vec![Complex32::new(0.0, 0.0); n];
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    for k in 0..frames {
        let c = k * h + h / 2; // centre of the hop
        let s0 = c as isize - n as isize / 2;
        let mut e = 0.0f64;
        for i in 0..n {
            let idx = s0 + i as isize;
            let x = if idx >= 0 && (idx as usize) < mono.len() { mono[idx as usize] } else { 0.0 };
            buf[i] = Complex32::new(x * win[i], 0.0);
        }
        let hs = (k * h).min(mono.len());
        let he = (k * h + h).min(mono.len());
        for x in &mono[hs..he] {
            e += (*x as f64).powi(2);
        }
        f.rms_db.push(db(e / (he - hs).max(1) as f64) as f32);
        fft.process_with_scratch(&mut buf, &mut scratch);
        let mut flux = 0.0f32;
        let (mut lsum, mut asum) = (0.0f64, 0.0f64);
        for b in 1..bins {
            let m = buf[b].norm();
            let lm = (1.0 + 100.0 * m).ln();
            flux += (lm - prev[b]).max(0.0);
            prev[b] = lm;
            let p = (m as f64).powi(2) + 1e-12;
            lsum += p.ln();
            asum += p;
        }
        let nb = (bins - 1) as f64;
        f.flatness.push(((lsum / nb).exp() / (asum / nb)) as f32);
        f.flux.push(flux);
    }
    // normalise flux: subtract a local mean (0.1 s), rectify, scale to max 1
    let w = ((0.1 / f.hop).round() as usize).max(1);
    let fl = &f.flux;
    let mut pre = vec![0.0f64; fl.len() + 1];
    for i in 0..fl.len() {
        pre[i + 1] = pre[i] + fl[i] as f64;
    }
    let mut out: Vec<f32> = (0..fl.len())
        .map(|i| {
            let a = i.saturating_sub(w);
            let b = (i + w + 1).min(fl.len());
            let m = (pre[b] - pre[a]) / (b - a) as f64;
            (fl[i] as f64 - m).max(0.0) as f32
        })
        .collect();
    let mx = out.iter().cloned().fold(0.0f32, f32::max);
    if mx > 0.0 {
        out.iter_mut().for_each(|x| *x /= mx);
    }
    f.flux = out;
    f
}

// ------------------------------------------------------------------ onsets, beats, BPM

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BeatInfo {
    pub bpm: f64,
    /// beat times (s)
    pub beats: Vec<f64>,
    /// onset times (s)
    pub onsets: Vec<f64>,
    /// 0..1 strength of the periodicity (low = no clear beat)
    pub confidence: f64,
}

impl BeatInfo {
    /// Nearest beat to t within `tol`.
    pub fn nearest(&self, t: f64, tol: f64) -> Option<f64> {
        let i = self.beats.partition_point(|b| *b < t);
        [i.checked_sub(1), Some(i)].into_iter().flatten().filter_map(|j| self.beats.get(j)).copied().filter(|b| (b - t).abs() <= tol).min_by(|a, b| (a - t).abs().partial_cmp(&(b - t).abs()).unwrap())
    }
}

/// Peak-pick onsets from a normalised onset envelope.
pub fn pick_onsets(env: &[f32], hop: f64) -> Vec<f64> {
    let w = ((0.5 / hop) as usize).max(1);
    let gap = ((0.05 / hop) as usize).max(1);
    let mut out = vec![];
    let mut last: Option<usize> = None;
    for i in 1..env.len().saturating_sub(1) {
        if env[i] < env[i - 1] || env[i] < env[i + 1] || env[i] < 0.05 {
            continue;
        }
        let a = i.saturating_sub(w);
        let b = (i + w).min(env.len());
        let m = env[a..b].iter().sum::<f32>() / (b - a) as f32;
        let sd = (env[a..b].iter().map(|x| (x - m).powi(2)).sum::<f32>() / (b - a) as f32).sqrt();
        if env[i] > m + 1.0 * sd && last.map(|l| i - l >= gap).unwrap_or(true) {
            out.push(i as f64 * hop);
            last = Some(i);
        }
    }
    out
}

fn interp(env: &[f32], x: f64) -> f32 {
    if x < 0.0 {
        return 0.0;
    }
    let i = x.floor() as usize;
    if i + 1 >= env.len() {
        return *env.last().unwrap_or(&0.0);
    }
    let u = (x - i as f64) as f32;
    env[i] * (1.0 - u) + env[i + 1] * u
}

/// Tempo + beat grid from an onset envelope (autocorrelation with a
/// log-Gaussian tempo prior around 120 BPM, then the best grid phase).
pub fn beats_from_envelope(env: &[f32], hop: f64) -> BeatInfo {
    let onsets = pick_onsets(env, hop);
    let n = env.len();
    if n < 16 {
        return BeatInfo { onsets, ..Default::default() };
    }
    let mean = env.iter().sum::<f32>() / n as f32;
    let e: Vec<f32> = env.iter().map(|x| x - mean).collect();
    let lag_of = |bpm: f64| 60.0 / bpm / hop;
    let (lmin, lmax) = (lag_of(200.0).floor() as usize, (lag_of(55.0).ceil() as usize).min(n - 1));
    let r0: f64 = e.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().max(1e-12);
    let ac: Vec<f64> = (0..=lmax + 1)
        .map(|l| if l >= n { 0.0 } else { e[..n - l].iter().zip(&e[l..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / r0 })
        .collect();
    let mut best = (0usize, f64::MIN);
    for l in lmin.max(1)..=lmax {
        let bpm = 60.0 / (l as f64 * hop);
        let prior = (-0.5 * ((bpm / 120.0).log2() / 0.9).powi(2)).exp();
        // reward lags whose double also correlates (metrical consistency)
        let s = ac[l] + 0.5 * ac.get(2 * l).copied().unwrap_or(0.0);
        let s = s * (0.3 + 0.7 * prior);
        if ac[l] >= ac[l - 1] && ac[l] >= ac[l + 1] && s > best.1 {
            best = (l, s);
        }
    }
    if best.0 == 0 {
        return BeatInfo { onsets, ..Default::default() };
    }
    let l = best.0;
    // parabolic refinement of the lag
    let (a, b, c) = (ac[l - 1], ac[l], ac[l + 1]);
    let den = a - 2.0 * b + c;
    let lag = if den.abs() > 1e-12 { l as f64 + 0.5 * (a - c) / den } else { l as f64 };
    let confidence = ac[l].clamp(0.0, 1.0);
    // phase: maximise the envelope sum over the grid
    let steps = (lag.ceil() as usize).max(1) * 4;
    let mut bp = (0.0, f32::MIN);
    for k in 0..steps {
        let ph = k as f64 * lag / steps as f64;
        let mut s = 0.0f32;
        let mut x = ph;
        while x < n as f64 {
            s += interp(env, x);
            x += lag;
        }
        if s > bp.1 {
            bp = (ph, s);
        }
    }
    // beats on the grid, each nudged to the local envelope max (±8 % of a beat)
    let r = (lag * 0.08).round() as isize;
    let mut beats = vec![];
    let mut x = bp.0;
    while x < n as f64 {
        let c = x.round() as isize;
        let mut bi = c;
        let mut bv = f32::MIN;
        for j in (c - r).max(0)..=(c + r).min(n as isize - 1) {
            if env[j as usize] > bv {
                bv = env[j as usize];
                bi = j;
            }
        }
        let t = if bv > 0.1 { bi as f64 * hop } else { x * hop };
        beats.push(t);
        x += lag;
    }
    BeatInfo { bpm: 60.0 / (lag * hop), beats, onsets, confidence }
}

/// Beats/BPM of a mono signal.
pub fn detect_beats(mono: &[f32], rate: u32) -> BeatInfo {
    let f = audio_features(mono, rate, 0.01);
    beats_from_envelope(&f.flux, f.hop)
}

// ------------------------------------------------------------------ frames

/// Source of decoded frames (RGBA8, width, height).
pub trait FrameProvider {
    fn frame(&mut self, t: f64) -> Option<(u32, u32, Vec<u8>)>;
}

/// `FrameProvider` over a `MediaPool` video/image item, decoding at a small size.
pub struct PoolFrames {
    pub pool: Arc<amadeus_media::MediaPool>,
    pub media: amadeus_core::MediaItem,
    pub max: (u32, u32),
}

impl PoolFrames {
    pub fn new(pool: Arc<amadeus_media::MediaPool>, media: amadeus_core::MediaItem, max_w: u32) -> PoolFrames {
        let max_h = if media.width > 0 { (max_w as f64 * media.height as f64 / media.width as f64).round() as u32 } else { max_w };
        PoolFrames { pool, media, max: (max_w, max_h.max(1)) }
    }
}

impl FrameProvider for PoolFrames {
    fn frame(&mut self, t: f64) -> Option<(u32, u32, Vec<u8>)> {
        self.pool.video_frame(&self.media, t, Some(self.max)).map(|f| (f.width, f.height, f.data.clone()))
    }
}

/// Closure adapter.
pub struct FnFrames<F: FnMut(f64) -> Option<(u32, u32, Vec<u8>)>>(pub F);
impl<F: FnMut(f64) -> Option<(u32, u32, Vec<u8>)>> FrameProvider for FnFrames<F> {
    fn frame(&mut self, t: f64) -> Option<(u32, u32, Vec<u8>)> {
        (self.0)(t)
    }
}

/// HSV histogram (16 hue × 4 sat × 4 val), normalised to sum 1.
pub fn hsv_histogram(w: u32, h: u32, rgba: &[u8]) -> Vec<f32> {
    let mut hist = vec![0.0f32; 256];
    let n = (w * h) as usize;
    let stride = (n / 20000).max(1);
    let mut cnt = 0.0;
    for i in (0..n).step_by(stride) {
        let (r, g, b) = (rgba[i * 4] as f32 / 255.0, rgba[i * 4 + 1] as f32 / 255.0, rgba[i * 4 + 2] as f32 / 255.0);
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let d = mx - mn;
        let hue = if d < 1e-6 {
            0.0
        } else if mx == r {
            ((g - b) / d).rem_euclid(6.0)
        } else if mx == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        } / 6.0;
        let s = if mx > 0.0 { d / mx } else { 0.0 };
        // soft (trilinear) binning so small brightness changes near a bin
        // edge do not flip the whole histogram; hue wraps around
        let soft = |x: f32, n: usize, wrap: bool| -> [(usize, f32); 2] {
            let p = x * n as f32 - 0.5;
            let i0 = p.floor();
            let u = p - i0;
            let fix = |i: i32| -> usize {
                if wrap {
                    i.rem_euclid(n as i32) as usize
                } else {
                    i.clamp(0, n as i32 - 1) as usize
                }
            };
            [(fix(i0 as i32), 1.0 - u), (fix(i0 as i32 + 1), u)]
        };
        for (hb, hw) in soft(hue, 16, true) {
            for (sb, sw) in soft(s, 4, false) {
                for (vb, vw) in soft(mx, 4, false) {
                    hist[hb * 16 + sb * 4 + vb] += hw * sw * vw;
                }
            }
        }
        cnt += 1.0;
    }
    if cnt > 0.0 {
        hist.iter_mut().for_each(|x| *x /= cnt);
    }
    hist
}

/// 1 − histogram intersection (0 = identical, 1 = disjoint).
pub fn hist_distance(a: &[f32], b: &[f32]) -> f32 {
    1.0 - a.iter().zip(b).map(|(x, y)| x.min(*y)).sum::<f32>()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneOpts {
    /// sampling step (s)
    pub step: f64,
    /// minimum shot length (s)
    pub min_scene: f64,
    /// absolute minimum histogram distance for a cut
    pub min_threshold: f32,
    /// adaptive factor: cut if d > mean + k·std of the recent distances
    pub k: f32,
    /// number of recent distances in the adaptive window
    pub window: usize,
    /// bisection refinements of each cut time
    pub refine: u32,
}

impl Default for SceneOpts {
    fn default() -> Self {
        SceneOpts { step: 0.1, min_scene: 0.6, min_threshold: 0.3, k: 4.0, window: 24, refine: 4 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneCut {
    pub t: f64,
    pub score: f32,
}

/// Scene cuts in [t0, t1) using HSV histogram distances with an adaptive
/// threshold. `progress` receives 0..1; return false from it to stop.
pub fn detect_scenes(p: &mut dyn FrameProvider, t0: f64, t1: f64, o: &SceneOpts, progress: &mut dyn FnMut(f32) -> bool) -> Vec<SceneCut> {
    let mut cuts: Vec<SceneCut> = vec![];
    let hist_at = |p: &mut dyn FrameProvider, t: f64| p.frame(t).map(|(w, h, d)| hsv_histogram(w, h, &d));
    let Some(mut prev) = hist_at(p, t0) else { return cuts };
    let mut recent: Vec<f32> = vec![];
    let mut t_prev = t0;
    let mut last_cut = t0;
    let steps = ((t1 - t0) / o.step).ceil().max(1.0) as usize;
    for k in 1..=steps {
        let t = (t0 + k as f64 * o.step).min(t1 - 1e-3);
        if t <= t_prev {
            break;
        }
        let Some(cur) = hist_at(p, t) else { break };
        let d = hist_distance(&prev, &cur);
        let (m, sd) = if recent.len() >= 3 {
            let m = recent.iter().sum::<f32>() / recent.len() as f32;
            (m, (recent.iter().map(|x| (x - m).powi(2)).sum::<f32>() / recent.len() as f32).sqrt())
        } else {
            (0.0, 0.0)
        };
        let thr = o.min_threshold.max(m + o.k * sd);
        if d > thr && t - last_cut >= o.min_scene {
            // refine between t_prev and t
            let (mut a, mut b) = (t_prev, t);
            for _ in 0..o.refine {
                let mid = 0.5 * (a + b);
                match hist_at(p, mid) {
                    Some(hm) => {
                        if hist_distance(&prev, &hm) < hist_distance(&hm, &cur) {
                            a = mid
                        } else {
                            b = mid
                        }
                    }
                    None => break,
                }
            }
            cuts.push(SceneCut { t: b, score: d });
            last_cut = b;
            recent.clear();
        } else {
            recent.push(d);
            if recent.len() > o.window {
                recent.remove(0);
            }
        }
        prev = cur;
        t_prev = t;
        if !progress(k as f32 / steps as f32) {
            break;
        }
    }
    cuts
}

/// Downscaled grayscale (luma) of an RGBA frame with width ≤ `max_w`.
pub fn gray_small(w: u32, h: u32, rgba: &[u8], max_w: u32) -> (usize, usize, Vec<f32>) {
    let f = ((w as f64 / max_w as f64).ceil() as usize).max(1);
    let (ow, oh) = (w as usize / f, h as usize / f);
    let mut out = vec![0.0f32; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let mut s = 0.0;
            for dy in 0..f {
                for dx in 0..f {
                    let i = ((y * f + dy) * w as usize + x * f + dx) * 4;
                    s += 0.299 * rgba[i] as f32 + 0.587 * rgba[i + 1] as f32 + 0.114 * rgba[i + 2] as f32;
                }
            }
            out[y * ow + x] = s / (f * f) as f32 / 255.0;
        }
    }
    (ow, oh, out)
}

/// Mean absolute frame difference (0..1) sampled every `step` seconds.
pub fn motion_profile(p: &mut dyn FrameProvider, t0: f64, t1: f64, step: f64) -> Vec<(f64, f32)> {
    let mut out = vec![];
    let mut prev: Option<Vec<f32>> = None;
    let mut t = t0;
    while t < t1 {
        if let Some((w, h, d)) = p.frame(t) {
            let (_, _, g) = gray_small(w, h, &d, 96);
            if let Some(pg) = &prev {
                if pg.len() == g.len() {
                    let m = pg.iter().zip(&g).map(|(a, b)| (a - b).abs()).sum::<f32>() / g.len().max(1) as f32;
                    out.push((t, m));
                }
            }
            prev = Some(g);
        }
        t += step;
    }
    out
}

/// Ranges where motion stays below `thr` for at least `min_dur` seconds.
pub fn static_ranges(profile: &[(f64, f32)], thr: f32, min_dur: f64) -> Vec<Span> {
    let mut out = vec![];
    let mut start: Option<f64> = None;
    let step = if profile.len() > 1 { profile[1].0 - profile[0].0 } else { 0.0 };
    for (t, m) in profile {
        if *m < thr {
            start.get_or_insert(*t - step);
        } else if let Some(s) = start.take() {
            if t - step - s >= min_dur {
                out.push((s, t - step));
            }
        }
    }
    if let (Some(s), Some(last)) = (start, profile.last()) {
        if last.0 - s >= min_dur {
            out.push((s, last.0));
        }
    }
    out
}

// ------------------------------------------------------------------ moments

/// HEURISTIC burst detector for laughter/applause-like events: loud,
/// noise-like (high spectral flatness) or strongly amplitude-modulated
/// stretches outside normal speech level.
pub fn detect_bursts(f: &AudioFeatures) -> Vec<Span> {
    if f.rms_db.is_empty() {
        return vec![];
    }
    let med = percentile(&f.rms_db, 0.5);
    let loud = percentile(&f.rms_db, 0.9);
    let thr = (med + 0.6 * (loud - med)).max(-45.0);
    let w = ((0.5 / f.hop) as usize).max(2);
    let mut flags = vec![false; f.rms_db.len()];
    for i in 0..f.rms_db.len() {
        let a = i.saturating_sub(w / 2);
        let b = (i + w / 2).min(f.rms_db.len());
        let lv = &f.rms_db[a..b];
        let m = lv.iter().sum::<f32>() / lv.len() as f32;
        let flat = f.flatness[a..b].iter().sum::<f32>() / lv.len() as f32;
        let sd = (lv.iter().map(|x| (x - m).powi(2)).sum::<f32>() / lv.len() as f32).sqrt();
        flags[i] = m > thr && (flat > 0.3 || sd > 6.0);
    }
    let mut out = vec![];
    let mut i = 0;
    while i < flags.len() {
        if flags[i] {
            let s = i;
            while i < flags.len() && flags[i] {
                i += 1;
            }
            let span = (s as f64 * f.hop, i as f64 * f.hop);
            if span.1 - span.0 >= 0.4 {
                out.push(span);
            }
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moment {
    pub start: f64,
    pub end: f64,
    pub score: f64,
    /// short Portuguese reasons ("energia alta", "fala densa", ...)
    pub reasons: Vec<String>,
}

/// Inputs for moment scoring (all optional except the duration).
#[derive(Default)]
pub struct MomentInputs<'a> {
    pub duration: f64,
    pub features: Option<&'a AudioFeatures>,
    pub words: &'a [WordT],
    pub scene_cuts: &'a [f64],
    pub bursts: &'a [Span],
    /// spans that must not be picked (e.g. long silences)
    pub avoid: &'a [Span],
}

fn zscores(v: &[f64]) -> Vec<f64> {
    let n = v.len().max(1) as f64;
    let m = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
    v.iter().map(|x| (x - m) / sd).collect()
}

/// Score sliding windows of `window` seconds every `hop` seconds:
/// audio energy peaks + speech density + scene changes + bursts.
pub fn score_moments(inp: &MomentInputs, window: f64, hop: f64) -> Vec<Moment> {
    let mut starts = vec![];
    let mut t = 0.0;
    while t + window <= inp.duration + 1e-9 || (starts.is_empty() && inp.duration > 0.0) {
        starts.push(t);
        t += hop;
        if t + window > inp.duration && !starts.is_empty() {
            break;
        }
    }
    let wins: Vec<Span> = starts.iter().map(|s| (*s, (s + window).min(inp.duration))).collect();
    let energy: Vec<f64> = wins
        .iter()
        .map(|w| match inp.features {
            Some(f) if !f.rms_db.is_empty() => {
                let (a, b) = (f.index(w.0), f.index(w.1).max(f.index(w.0) + 1));
                let s = &f.rms_db[a..b.min(f.rms_db.len())];
                // power mean → peaks count more than averages
                let p = s.iter().map(|x| 10f64.powf(*x as f64 / 10.0)).sum::<f64>() / s.len().max(1) as f64;
                db(p)
            }
            _ => 0.0,
        })
        .collect();
    let speech: Vec<f64> = wins.iter().map(|w| inp.words.iter().filter(|x| x.start >= w.0 && x.end <= w.1).count() as f64 / (w.1 - w.0).max(1e-3)).collect();
    let scenes: Vec<f64> = wins.iter().map(|w| inp.scene_cuts.iter().filter(|t| **t >= w.0 && **t < w.1).count() as f64).collect();
    let bursts: Vec<f64> = wins.iter().map(|w| overlap(*w, inp.bursts)).collect();
    let (ez, sz, cz) = (zscores(&energy), zscores(&speech), zscores(&scenes));
    wins.iter()
        .enumerate()
        .map(|(i, w)| {
            let mut reasons = vec![];
            let mut score = 1.0 * ez[i] + 0.8 * sz[i] + 0.4 * cz[i] + 1.5 * bursts[i].min(2.0);
            if ez[i] > 1.0 {
                reasons.push("energia alta".to_string());
            }
            if sz[i] > 1.0 {
                reasons.push("fala densa".to_string());
            }
            if scenes[i] > 0.0 && cz[i] > 0.5 {
                reasons.push("muitas mudanças de cena".to_string());
            }
            if bursts[i] > 0.0 {
                reasons.push("risada/aplauso (heurística)".to_string());
            }
            let silent = overlap(*w, inp.avoid) / (w.1 - w.0).max(1e-9);
            score -= 3.0 * silent;
            Moment { start: w.0, end: w.1, score, reasons }
        })
        .collect()
}

/// Best non-overlapping moments, at most `n` and at most `max_total` seconds,
/// returned in chronological order.
pub fn pick_top_moments(moments: &[Moment], n: usize, min_gap: f64, max_total: f64) -> Vec<Moment> {
    let mut sorted: Vec<&Moment> = moments.iter().collect();
    sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut out: Vec<Moment> = vec![];
    let mut total = 0.0;
    for m in sorted {
        if out.len() >= n {
            break;
        }
        if out.iter().any(|o| m.start < o.end + min_gap && m.end + min_gap > o.start) {
            continue;
        }
        let len = m.end - m.start;
        if total + len > max_total + 1e-9 {
            continue;
        }
        total += len;
        out.push(m.clone());
    }
    out.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    out
}

// ------------------------------------------------------------------ transcript cleanup

/// A range to remove from the source, with a Portuguese reason.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutSpan {
    pub start: f64,
    pub end: f64,
    pub reason: String,
}

/// Lowercase, punctuation stripped (accents kept).
pub fn norm_word(w: &str) -> String {
    w.trim().trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-').trim_end_matches('-').to_lowercase()
}

const FILLERS_STRONG: &[&str] = &[
    "éé", "ééé", "éh", "ehh", "eh", "ãh", "ah", "ahn", "hã", "hãn", "han", "hum", "humm", "hmm", "hm", "mmm", "uhm", "uh", "uhh", "um", "umm", "er", "erm", "ã", "ãã", "aham",
];
const FILLERS_WEAK: &[&str] = &["tipo", "né", "like", "basically", "literally", "sabe", "assim", "então"];
const FILLER_BIGRAMS: &[(&str, &str)] = &[("you", "know"), ("i", "mean"), ("tipo", "assim"), ("sabe", "né"), ("kind", "of"), ("sort", "of")];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FillerHit {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// strong = almost certainly a filler ("ééé", "uh"); weak = often a
    /// filler but also a real word ("tipo", "like")
    pub strong: bool,
}

fn is_elongated_e(w: &str) -> bool {
    let cs: Vec<char> = w.chars().collect();
    cs.len() >= 2 && cs.iter().all(|c| matches!(c, 'é' | 'e' | 'h')) && cs[0] != 'h' && cs.iter().filter(|c| **c == 'é').count() >= 1
}

/// Filler words (PT + EN). `lang` is the transcript language ("pt", "en",
/// "" = unknown). A lone "é" only counts when it stands between pauses
/// (≥ 0.25 s) because it is also the verb "is"; "um" is only a filler in
/// English (in Portuguese it is the article "a/one").
pub fn find_fillers(words: &[WordT], include_weak: bool, lang: &str) -> Vec<FillerHit> {
    let english = lang.starts_with("en");
    let portuguese = lang.starts_with("pt") || lang.is_empty();
    let n: Vec<String> = words.iter().map(|w| norm_word(&w.word)).collect();
    let mut out = vec![];
    let mut i = 0;
    while i < words.len() {
        let w = &n[i];
        if i + 1 < words.len() && include_weak && FILLER_BIGRAMS.iter().any(|(a, b)| a == w && *b == n[i + 1]) {
            out.push(FillerHit { start: words[i].start, end: words[i + 1].end, text: format!("{} {}", words[i].word.trim(), words[i + 1].word.trim()), strong: false });
            i += 2;
            continue;
        }
        let gap_before = if i == 0 { 1.0 } else { words[i].start - words[i - 1].end };
        let gap_after = if i + 1 >= words.len() { 1.0 } else { words[i + 1].start - words[i].end };
        let ambiguous = matches!(w.as_str(), "um" | "umm" | "er") && !english;
        let strong = (FILLERS_STRONG.contains(&w.as_str()) && !ambiguous)
            || is_elongated_e(w)
            || (portuguese && w == "é" && gap_before >= 0.25 && gap_after >= 0.25)
            || (portuguese && w == "e" && words[i].end - words[i].start > 0.6);
        let pt_only = matches!(w.as_str(), "tipo" | "né" | "sabe" | "assim" | "então");
        let en_only = matches!(w.as_str(), "like" | "basically" | "literally");
        let weak = !strong && FILLERS_WEAK.contains(&w.as_str()) && !(pt_only && english) && !(en_only && portuguese && !lang.is_empty());
        if strong || (weak && include_weak) {
            out.push(FillerHit { start: words[i].start, end: words[i].end, text: words[i].word.trim().to_string(), strong });
        }
        i += 1;
    }
    out
}

/// Repeated words ("eu eu"), restarted phrases ("eu fui no, eu fui no
/// mercado") and cut-off words ("merc- mercado"): returns the first attempt.
pub fn find_repeats(words: &[WordT]) -> Vec<CutSpan> {
    let n: Vec<String> = words.iter().map(|w| norm_word(&w.word)).collect();
    let mut out = vec![];
    let mut i = 0;
    'outer: while i < words.len() {
        // phrase restarts, longest first
        for len in (1..=5).rev() {
            if i + 2 * len > words.len() {
                continue;
            }
            if (0..len).all(|k| !n[i + k].is_empty() && n[i + k] == n[i + len + k]) {
                let gap = words[i + len].start - words[i + len - 1].end;
                // "...derrubar ele. Ele não perde" is not a stutter
                let sentence_break = words[i + len - 1].word.trim_end().ends_with(['.', '!', '?']);
                if gap < 1.5 && !sentence_break {
                    out.push(CutSpan {
                        start: words[i].start,
                        end: words[i + len].start,
                        reason: if len == 1 { format!("palavra repetida \"{}\"", n[i]) } else { format!("frase recomeçada \"{}\"", n[i..i + len].join(" ")) },
                    });
                    i += len;
                    continue 'outer;
                }
            }
        }
        // cut-off word: "merc-" followed by a word starting with it
        let raw = words[i].word.trim();
        if raw.ends_with('-') && i + 1 < words.len() && n[i].len() >= 2 && n[i + 1].starts_with(&n[i]) {
            out.push(CutSpan { start: words[i].start, end: words[i + 1].start, reason: format!("palavra cortada \"{raw}\"") });
        }
        i += 1;
    }
    out
}

fn lcs(a: &[String], b: &[String]) -> usize {
    let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            dp[i][j] = if a[i - 1] == b[j - 1] { dp[i - 1][j - 1] + 1 } else { dp[i - 1][j].max(dp[i][j - 1]) };
        }
    }
    dp[a.len()][b.len()]
}

/// Bad takes: a segment that is (mostly) repeated by one of the next two
/// segments within 20 s — the earlier attempt is cut, up to the retake.
pub fn find_bad_takes(t: &Transcript) -> Vec<CutSpan> {
    let segs: Vec<Vec<String>> = t.segments.iter().map(|s| s.text.split_whitespace().map(norm_word).filter(|w| !w.is_empty()).collect()).collect();
    let mut out = vec![];
    let mut i = 0;
    while i < segs.len() {
        let mut hit = None;
        if segs[i].len() >= 3 {
            for j in i + 1..(i + 3).min(segs.len()) {
                if t.segments[j].start - t.segments[i].end > 20.0 {
                    break;
                }
                let k = segs[i].len().min(segs[j].len());
                let prefix = &segs[j][..k.min(segs[j].len())];
                let sim = lcs(&segs[i], prefix) as f64 / segs[i].len() as f64;
                if sim >= 0.6 && k >= 3 {
                    hit = Some(j);
                    break;
                }
            }
        }
        if let Some(j) = hit {
            out.push(CutSpan { start: t.segments[i].start, end: t.segments[j].start, reason: format!("take ruim (repetido depois): \"{}\"", t.segments[i].text.trim()) });
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcribe::Segment;

    fn noise(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed % 20000) as f32 / 10000.0 - 1.0
    }

    #[test]
    fn spans_helpers() {
        let m = merge_spans(vec![(3.0, 4.0), (0.0, 1.0), (0.5, 2.0)], 0.0);
        assert_eq!(m, vec![(0.0, 2.0), (3.0, 4.0)]);
        assert_eq!(invert_spans(&m, 5.0), vec![(2.0, 3.0), (4.0, 5.0)]);
    }

    #[test]
    fn silence_ranges() {
        let rate = 16000;
        let mut s = vec![];
        let mut seed = 7u64;
        // 1 s tone, 1 s silence (low noise), 1 s tone, 0.3 s silence, 1 s tone
        for (dur, loud) in [(1.0, true), (1.0, false), (1.0, true), (0.3, false), (1.0, true)] {
            for i in 0..(dur * rate as f64) as usize {
                let v = if loud { 0.3 * (i as f32 * 0.05).sin() } else { 0.0005 * noise(&mut seed) };
                s.push(v);
            }
        }
        let o = SilenceOpts::default();
        let sil = detect_silences(&s, rate, &o);
        assert_eq!(sil.len(), 1, "{sil:?}");
        assert!((sil[0].0 - (1.0 + o.padding)).abs() < 0.02, "{sil:?}");
        assert!((sil[0].1 - (2.0 - o.padding)).abs() < 0.02, "{sil:?}");
    }

    #[test]
    fn loudness_of_sine() {
        let rate = 48000;
        let a = 0.1f32;
        let st: Vec<f32> = (0..rate as usize * 3).flat_map(|i| {
            let v = a * (2.0 * std::f32::consts::PI * 997.0 * i as f32 / rate as f32).sin();
            [v, v]
        }).collect();
        let l = integrated_lufs(&st, rate).unwrap();
        // stereo sine of peak A ≈ 20·log10(A) LUFS
        assert!((l - (-20.0)).abs() < 0.5, "{l}");
        assert!(integrated_lufs(&vec![0.0; 96000 * 2], rate).is_none());
    }

    fn click_track(bpm: f64, secs: f64, rate: u32) -> Vec<f32> {
        let mut s = vec![0.0f32; (secs * rate as f64) as usize];
        let period = 60.0 / bpm;
        let mut seed = 3u64;
        let mut t = 0.25;
        while t < secs {
            let i0 = (t * rate as f64) as usize;
            for k in 0..(0.03 * rate as f64) as usize {
                if i0 + k < s.len() {
                    s[i0 + k] += 0.8 * noise(&mut seed) * (-(k as f32) / (0.006 * rate as f32)).exp();
                }
            }
            t += period;
        }
        s
    }

    #[test]
    fn bpm_of_click_track() {
        for bpm in [120.0, 95.0, 140.0] {
            let rate = 22050;
            let s = click_track(bpm, 20.0, rate);
            let b = detect_beats(&s, rate);
            assert!((b.bpm - bpm).abs() < 1.5, "want {bpm} got {}", b.bpm);
            // beats line up with clicks
            let period = 60.0 / bpm;
            for bt in b.beats.iter().skip(2).take(10) {
                let ph = ((bt - 0.25) / period).fract();
                let d = ph.min(1.0 - ph) * period;
                assert!(d < 0.03, "beat {bt} off by {d}");
            }
            assert!(b.onsets.len() as f64 >= 20.0 * bpm / 60.0 * 0.8);
        }
    }

    fn solid(c: [u8; 3]) -> (u32, u32, Vec<u8>) {
        let mut d = vec![0u8; 32 * 18 * 4];
        let mut seed = 11u64;
        for p in d.chunks_exact_mut(4) {
            let j = (noise(&mut seed) * 6.0) as i32;
            p[0] = (c[0] as i32 + j).clamp(0, 255) as u8;
            p[1] = (c[1] as i32 + j).clamp(0, 255) as u8;
            p[2] = (c[2] as i32 + j).clamp(0, 255) as u8;
            p[3] = 255;
        }
        (32, 18, d)
    }

    #[test]
    fn scene_cuts_on_colour_changes() {
        // red until 2.0, green until 3.7, blue after; small brightness flicker
        let mut p = FnFrames(|t: f64| {
            let f = (t * 7.0).sin() * 10.0;
            let base = if t < 2.0 { [200.0, 30.0, 30.0] } else if t < 3.7 { [30.0, 190.0, 40.0] } else { [20.0, 40.0, 200.0] };
            Some(solid([(base[0] + f) as u8, (base[1] + f) as u8, (base[2] + f) as u8]))
        });
        let cuts = detect_scenes(&mut p, 0.0, 6.0, &SceneOpts::default(), &mut |_| true);
        assert_eq!(cuts.len(), 2, "{cuts:?}");
        assert!((cuts[0].t - 2.0).abs() < 0.02, "{cuts:?}");
        assert!((cuts[1].t - 3.7).abs() < 0.02, "{cuts:?}");
    }

    #[test]
    fn motion_and_static() {
        let mut p = FnFrames(|t: f64| {
            let mut d = vec![0u8; 64 * 36 * 4];
            // square moves only between 1 s and 2 s
            let x0 = if t < 1.0 { 5.0 } else if t < 2.0 { 5.0 + (t - 1.0) * 40.0 } else { 45.0 } as usize;
            for y in 10..20 {
                for x in x0..x0 + 10 {
                    let i = (y * 64 + x) * 4;
                    d[i] = 255;
                    d[i + 1] = 255;
                    d[i + 2] = 255;
                }
            }
            Some((64, 36, d))
        });
        let prof = motion_profile(&mut p, 0.0, 3.0, 0.1);
        let st = static_ranges(&prof, 0.002, 0.5);
        assert_eq!(st.len(), 2, "{st:?}");
        assert!(st[0].1 <= 1.05 && st[1].0 >= 1.95, "{st:?}");
    }

    fn w(s: f64, e: f64, t: &str) -> WordT {
        WordT { start: s, end: e, word: t.into(), prob: 1.0 }
    }

    #[test]
    fn fillers_pt_en() {
        let words = vec![
            w(0.0, 0.3, "Então"),
            w(0.35, 0.8, "ééé,"),
            w(0.9, 1.1, "isso"),
            w(1.15, 1.3, "é"),
            w(1.35, 1.6, "legal,"),
            w(2.0, 2.2, "tipo,"),
            w(2.6, 2.8, "é"),
            w(3.2, 3.4, "uh"),
            w(3.5, 3.7, "you"),
            w(3.75, 3.9, "know"),
            w(4.0, 4.2, "Hum..."),
        ];
        let strong = find_fillers(&words, false, "pt");
        let t: Vec<&str> = strong.iter().map(|h| h.text.as_str()).collect();
        assert_eq!(t, vec!["ééé,", "é", "uh", "Hum..."]);
        // the verb "é" at 1.15 is kept, the isolated one at 2.6 is a filler
        assert!((strong[1].start - 2.6).abs() < 1e-9);
        let all = find_fillers(&words, true, "pt");
        assert!(all.iter().any(|h| h.text == "tipo,"));
        assert!(all.iter().any(|h| h.text == "you know"));
        assert!(all.iter().any(|h| h.text == "Então"));
        // "um" is the Portuguese article, an English filler
        let um = vec![w(0.0, 0.2, "um"), w(0.3, 0.6, "gato")];
        assert!(find_fillers(&um, false, "pt").is_empty());
        assert_eq!(find_fillers(&um, false, "en").len(), 1);
        // repeated word across a sentence break is not a stutter
        let r = find_repeats(&[w(0.0, 0.2, "ele."), w(0.3, 0.5, "Ele"), w(0.6, 0.8, "não")]);
        assert!(r.is_empty());
    }

    #[test]
    fn repeats_and_bad_takes() {
        let words = vec![
            w(0.0, 0.2, "eu"),
            w(0.25, 0.4, "eu"),
            w(0.45, 0.6, "fui"),
            w(0.65, 0.8, "no,"),
            w(1.0, 1.2, "fui"),
            w(1.25, 1.4, "no"),
            w(1.45, 1.9, "merc-"),
            w(2.0, 2.5, "mercado"),
        ];
        let r = find_repeats(&words);
        assert_eq!(r.len(), 3, "{r:?}");
        assert_eq!((r[0].start, r[0].end), (0.0, 0.25));
        assert_eq!((r[1].start, r[1].end), (0.45, 1.0));
        assert_eq!((r[2].start, r[2].end), (1.45, 2.0));

        let seg = |s: f64, e: f64, t: &str| Segment { start: s, end: e, text: t.into(), words: vec![], speaker: None };
        let t = Transcript {
            language: "pt".into(),
            segments: vec![
                seg(0.0, 2.0, "Olá pessoal, hoje vamos falar"),
                seg(2.5, 3.0, "não, peraí"),
                seg(3.5, 6.0, "Olá pessoal, hoje vamos falar de Rust"),
                seg(6.5, 8.0, "É uma linguagem rápida"),
            ],
            engine: String::new(),
        };
        let b = find_bad_takes(&t);
        assert_eq!(b.len(), 1, "{b:?}");
        assert_eq!((b[0].start, b[0].end), (0.0, 3.5));
    }

    #[test]
    fn moments_prefer_energy_and_bursts() {
        let rate = 16000;
        let mut s = vec![];
        let mut seed = 5u64;
        for sec in 0..30 {
            for i in 0..rate as usize {
                let v = if (20..23).contains(&sec) { 0.6 * noise(&mut seed) } else { 0.05 * (i as f32 * 0.07).sin() };
                s.push(v);
            }
        }
        let f = audio_features(&s, rate, 0.02);
        let bursts = detect_bursts(&f);
        assert!(bursts.iter().any(|b| b.0 >= 19.5 && b.1 <= 23.5), "{bursts:?}");
        let ms = score_moments(&MomentInputs { duration: 30.0, features: Some(&f), bursts: &bursts, ..Default::default() }, 4.0, 1.0);
        let top = pick_top_moments(&ms, 1, 0.0, 10.0);
        assert!(top[0].start >= 17.0 && top[0].start <= 22.0, "{top:?}");
    }
}
