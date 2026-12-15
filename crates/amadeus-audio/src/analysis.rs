//! Offline analysis on stereo interleaved `&[f32]` buffers.
//!
//! * Loudness per ITU-R BS.1770-4 / EBU R128: K-weighting (coefficients
//!   derived for any sample rate), momentary (400 ms), short-term (3 s),
//!   gated integrated loudness and loudness range (EBU Tech 3342).
//! * Sample peak, true peak (4x oversampling), clipping ranges.
//! * Silence detection, RMS envelope.
//! * Onsets (spectral flux) and tempo/beat estimation.
//! * Auto-ducking keyframes for music under speech.

use std::f64::consts::PI;

use realfft::RealFftPlanner;

use crate::dsp::{lin_to_db, Coefs};

fn frames(samples: &[f32]) -> usize {
    samples.len() / 2
}

// ---------------------------------------------------------------- K-weighting

/// The two BS.1770 pre-filter stages for `rate` (exact at 48 kHz, bilinear
/// re-derivation elsewhere, as in libebur128).
pub fn k_weighting(rate: u32) -> [Coefs; 2] {
    let fs = rate as f64;
    // stage 1: high shelf
    let f0 = 1681.974450955533;
    let g = 3.999843853973347;
    let q = 0.7071752369554196;
    let k = (PI * f0 / fs).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let s1 = Coefs {
        b0: (vh + vb * k / q + k * k) / a0,
        b1: 2.0 * (k * k - vh) / a0,
        b2: (vh - vb * k / q + k * k) / a0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / q + k * k) / a0,
    };
    // stage 2: RLB high-pass
    let f0 = 38.13547087602444;
    let q = 0.5003270373238773;
    let k = (PI * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let s2 = Coefs { b0: 1.0, b1: -2.0, b2: 1.0, a1: 2.0 * (k * k - 1.0) / a0, a2: (1.0 - k / q + k * k) / a0 };
    [s1, s2]
}

/// K-weighted squared samples summed over channels, per frame.
fn weighted_power(samples: &[f32], rate: u32) -> Vec<f64> {
    let st = k_weighting(rate);
    let n = frames(samples);
    let mut out = vec![0.0f64; n];
    for ch in 0..2 {
        let mut z = [[0.0f64; 2]; 2];
        for i in 0..n {
            let mut x = samples[i * 2 + ch] as f64;
            for (s, c) in st.iter().enumerate() {
                let y = c.b0 * x + z[s][0];
                z[s][0] = c.b1 * x - c.a1 * y + z[s][1];
                z[s][1] = c.b2 * x - c.a2 * y;
                x = y;
            }
            out[i] += x * x;
        }
    }
    out
}

fn block_loudness(ms: f64) -> f64 {
    if ms <= 0.0 { f64::NEG_INFINITY } else { -0.691 + 10.0 * ms.log10() }
}

/// Mean-square (channel-summed) of windows `win` frames long every `step` frames.
fn windowed_ms(power: &[f64], win: usize, step: usize) -> Vec<f64> {
    let n = power.len();
    if n < win || win == 0 {
        return vec![];
    }
    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + power[i];
    }
    let mut v = Vec::new();
    let mut s = 0;
    while s + win <= n {
        v.push((prefix[s + win] - prefix[s]) / win as f64);
        s += step;
    }
    v
}

/// Momentary loudness (400 ms window) every 100 ms, LUFS.
pub fn momentary_lufs(samples: &[f32], rate: u32) -> Vec<f64> {
    let p = weighted_power(samples, rate);
    windowed_ms(&p, (rate as f64 * 0.4) as usize, (rate as f64 * 0.1) as usize).into_iter().map(block_loudness).collect()
}

/// Short-term loudness (3 s window) every 100 ms, LUFS.
pub fn short_term_lufs(samples: &[f32], rate: u32) -> Vec<f64> {
    let p = weighted_power(samples, rate);
    windowed_ms(&p, rate as usize * 3, (rate as f64 * 0.1) as usize).into_iter().map(block_loudness).collect()
}

fn gated_integrated(blocks: &[f64]) -> f64 {
    let abs: Vec<f64> = blocks.iter().copied().filter(|&z| block_loudness(z) > -70.0).collect();
    if abs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let rel = block_loudness(abs.iter().sum::<f64>() / abs.len() as f64) - 10.0;
    let gated: Vec<f64> = abs.into_iter().filter(|&z| block_loudness(z) > rel).collect();
    if gated.is_empty() {
        return f64::NEG_INFINITY;
    }
    block_loudness(gated.iter().sum::<f64>() / gated.len() as f64)
}

/// Gated integrated loudness (LUFS). -inf for silence or < 400 ms of audio.
pub fn integrated_lufs(samples: &[f32], rate: u32) -> f64 {
    let p = weighted_power(samples, rate);
    let blocks = windowed_ms(&p, (rate as f64 * 0.4) as usize, (rate as f64 * 0.1) as usize);
    gated_integrated(&blocks)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Loudness {
    /// LUFS (gated)
    pub integrated: f64,
    pub momentary_max: f64,
    pub short_term_max: f64,
    /// loudness range, LU (EBU Tech 3342)
    pub range: f64,
    pub sample_peak_db: f64,
    pub true_peak_db: f64,
}

/// Full EBU R128 report.
pub fn loudness(samples: &[f32], rate: u32) -> Loudness {
    let p = weighted_power(samples, rate);
    let step = (rate as f64 * 0.1) as usize;
    let mom = windowed_ms(&p, (rate as f64 * 0.4) as usize, step);
    let st = windowed_ms(&p, rate as usize * 3, step);
    let integrated = gated_integrated(&mom);
    let momentary_max = mom.iter().map(|&z| block_loudness(z)).fold(f64::NEG_INFINITY, f64::max);
    let short_term_max = st.iter().map(|&z| block_loudness(z)).fold(f64::NEG_INFINITY, f64::max);
    // LRA: short-term values, absolute gate -70, relative gate -20 LU, 10th..95th percentile
    let mut range = 0.0;
    let abs: Vec<f64> = st.iter().copied().filter(|&z| block_loudness(z) > -70.0).collect();
    if !abs.is_empty() {
        let rel = block_loudness(abs.iter().sum::<f64>() / abs.len() as f64) - 20.0;
        let mut l: Vec<f64> = abs.into_iter().map(block_loudness).filter(|&v| v > rel).collect();
        if l.len() > 1 {
            l.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |q: f64| l[((l.len() - 1) as f64 * q).round() as usize];
            range = pct(0.95) - pct(0.10);
        }
    }
    Loudness {
        integrated,
        momentary_max,
        short_term_max,
        range,
        sample_peak_db: lin_to_db(sample_peak(samples) as f64),
        true_peak_db: lin_to_db(true_peak(samples, rate) as f64),
    }
}

/// Gain (dB) that brings the integrated loudness to `target_lufs`
/// (0 for silence).
pub fn normalize_gain(samples: &[f32], rate: u32, target_lufs: f64) -> f64 {
    let l = integrated_lufs(samples, rate);
    if l.is_finite() { target_lufs - l } else { 0.0 }
}

/// Like `normalize_gain`, but never lets the true peak exceed `max_true_peak_db`.
pub fn normalize_gain_peak_limited(samples: &[f32], rate: u32, target_lufs: f64, max_true_peak_db: f64) -> f64 {
    let g = normalize_gain(samples, rate, target_lufs);
    let tp = lin_to_db(true_peak(samples, rate) as f64);
    g.min(max_true_peak_db - tp)
}

// ---------------------------------------------------------------- peaks

pub fn sample_peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

const TP_TAPS: usize = 48;

/// True peak (linear) by 4x band-limited oversampling (BS.1770 annex 2).
pub fn true_peak(samples: &[f32], _rate: u32) -> f32 {
    // polyphase windowed-sinc interpolator, 4 phases x 48 taps
    let mut phases = [[0.0f32; TP_TAPS]; 4];
    for (ph, row) in phases.iter_mut().enumerate() {
        for (k, c) in row.iter_mut().enumerate() {
            let x = (k as f64 - (TP_TAPS / 2) as f64 + 1.0) - ph as f64 / 4.0;
            let s = if x.abs() < 1e-12 { 1.0 } else { (PI * x).sin() / (PI * x) };
            let u = (k as f64 * 4.0 + 4.0 - ph as f64) / (TP_TAPS as f64 * 4.0);
            let w = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
            *c = (s * w) as f32;
        }
    }
    let n = frames(samples);
    let mut peak = sample_peak(samples);
    for ch in 0..2 {
        for i in 0..n {
            for row in phases.iter().skip(1) {
                let mut acc = 0.0f32;
                for (k, c) in row.iter().enumerate() {
                    let idx = i as isize + k as isize - (TP_TAPS / 2) as isize + 1;
                    if idx >= 0 && (idx as usize) < n {
                        acc += samples[idx as usize * 2 + ch] * c;
                    }
                }
                peak = peak.max(acc.abs());
            }
        }
    }
    peak
}

/// Time ranges (s) where any channel sits at or above `level` (e.g. 0.999)
/// for at least 2 consecutive samples; ranges closer than 10 ms are merged.
pub fn clipping_ranges(samples: &[f32], rate: u32, level: f32) -> Vec<(f64, f64)> {
    let n = frames(samples);
    let mut out: Vec<(f64, f64)> = vec![];
    let mut run = 0usize;
    let merge = rate as f64 * 0.01;
    for i in 0..=n {
        let hot = i < n && (samples[i * 2].abs() >= level || samples[i * 2 + 1].abs() >= level);
        if hot {
            run += 1;
        } else {
            if run >= 2 {
                let (a, b) = ((i - run) as f64, i as f64);
                match out.last_mut() {
                    Some(l) if a - l.1 * rate as f64 <= merge => l.1 = b / rate as f64,
                    _ => out.push((a / rate as f64, b / rate as f64)),
                }
            }
            run = 0;
        }
    }
    out
}

// ---------------------------------------------------------------- silence / envelope

/// Linear RMS (channels averaged) of consecutive windows of `window_s`.
pub fn rms_envelope(samples: &[f32], rate: u32, window_s: f64) -> Vec<f32> {
    let w = ((window_s * rate as f64).round() as usize).max(1);
    let n = frames(samples);
    let mut out = Vec::with_capacity(n / w + 1);
    let mut i = 0;
    while i < n {
        let e = (i + w).min(n);
        let mut s = 0.0f64;
        for k in i..e {
            let (l, r) = (samples[k * 2] as f64, samples[k * 2 + 1] as f64);
            s += 0.5 * (l * l + r * r);
        }
        out.push((s / (e - i) as f64).sqrt() as f32);
        i = e;
    }
    out
}

/// Silent ranges (s): 10 ms RMS frames below `threshold_db` for at least
/// `min_duration`, shrunk by `padding` on every side that touches sound.
pub fn silence_ranges(samples: &[f32], rate: u32, threshold_db: f64, min_duration: f64, padding: f64) -> Vec<(f64, f64)> {
    let hop = 0.01;
    let env = rms_envelope(samples, rate, hop);
    let total = frames(samples) as f64 / rate as f64;
    let mut out = vec![];
    let mut i = 0;
    while i < env.len() {
        if lin_to_db(env[i] as f64) < threshold_db {
            let s = i;
            while i < env.len() && lin_to_db(env[i] as f64) < threshold_db {
                i += 1;
            }
            let a = s as f64 * hop;
            let b = (i as f64 * hop).min(total);
            if b - a >= min_duration {
                let a2 = if s == 0 { a } else { a + padding };
                let b2 = if i >= env.len() { b } else { b - padding };
                if b2 > a2 {
                    out.push((a2, b2));
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------- onsets & tempo

/// Spectral-flux onset strength: (envelope, frames per second, frame time offset).
pub fn onset_envelope(samples: &[f32], rate: u32) -> (Vec<f32>, f64, f64) {
    let n = ((rate as f64 * 0.023) as usize).next_power_of_two().max(256);
    let hop = n / 4;
    let total = frames(samples);
    let fps = rate as f64 / hop as f64;
    if total < n {
        return (vec![], fps, 0.0);
    }
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let mut inp = fft.make_input_vec();
    let mut spec = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let win: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()) as f32).collect();
    let bins = n / 2 + 1;
    let mut prev = vec![0.0f32; bins];
    let mut env = Vec::new();
    let mut s = 0;
    let mut first = true;
    while s + n <= total {
        for i in 0..n {
            inp[i] = 0.5 * (samples[(s + i) * 2] + samples[(s + i) * 2 + 1]) * win[i];
        }
        let _ = fft.process_with_scratch(&mut inp, &mut spec, &mut scratch);
        let mut flux = 0.0f32;
        for k in 0..bins {
            let m = (1.0 + 100.0 * spec[k].norm()).ln();
            if !first {
                flux += (m - prev[k]).max(0.0);
            }
            prev[k] = m;
        }
        first = false;
        env.push(flux);
        s += hop;
    }
    (env, fps, n as f64 / 2.0 / rate as f64)
}

/// Onset times (s) by adaptive-threshold peak picking on the spectral flux.
pub fn onsets(samples: &[f32], rate: u32) -> Vec<f64> {
    let (env, fps, off) = onset_envelope(samples, rate);
    if env.is_empty() {
        return vec![];
    }
    let mx = env.iter().cloned().fold(0.0f32, f32::max);
    if mx <= 0.0 {
        return vec![];
    }
    let e: Vec<f32> = env.iter().map(|v| v / mx).collect();
    let mut out = vec![];
    let min_gap = (0.05 * fps).ceil() as usize;
    let mut last: Option<usize> = None;
    for i in 1..e.len().saturating_sub(1) {
        let lo = i.saturating_sub(8);
        let hi = (i + 8).min(e.len() - 1);
        let mean = e[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32;
        let local_max = e[lo.max(i.saturating_sub(3))..=(i + 3).min(e.len() - 1)].iter().all(|&v| v <= e[i]);
        if local_max && e[i] > mean + 0.05 && e[i] > 0.1 {
            if last.map(|l| i - l >= min_gap).unwrap_or(true) {
                out.push(i as f64 / fps + off);
                last = Some(i);
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tempo {
    pub bpm: f64,
    /// 0..1, normalised autocorrelation at the chosen period
    pub confidence: f64,
    /// beat times (s)
    pub beats: Vec<f64>,
}

/// Tempo (60..200 BPM) from the autocorrelation of the onset envelope with a
/// log-Gaussian preference around 120 BPM; beats by phase alignment.
pub fn tempo(samples: &[f32], rate: u32) -> Option<Tempo> {
    let (env, fps, off) = onset_envelope(samples, rate);
    if env.len() < 16 {
        return None;
    }
    let mean = env.iter().sum::<f32>() / env.len() as f32;
    let e: Vec<f64> = env.iter().map(|&v| (v - mean) as f64).collect();
    let acf = |lag: usize| -> f64 { e.iter().zip(e.iter().skip(lag)).map(|(a, b)| a * b).sum::<f64>() / (e.len() - lag) as f64 };
    let a0 = acf(0);
    if a0 <= 0.0 {
        return None;
    }
    let lag_min = (60.0 / 200.0 * fps).floor() as usize;
    let lag_max = ((60.0 / 60.0 * fps).ceil() as usize).min(e.len() / 2);
    if lag_max <= lag_min + 2 {
        return None;
    }
    let vals: Vec<f64> = (0..=lag_max + 1).map(|l| if l >= lag_min.saturating_sub(1) { acf(l) } else { 0.0 }).collect();
    let lag0 = 60.0 / 120.0 * fps;
    let mut best = lag_min;
    let mut best_s = f64::NEG_INFINITY;
    for lag in lag_min..=lag_max {
        let w = (-0.5 * ((lag as f64 / lag0).log2() / 1.0).powi(2)).exp();
        let s = vals[lag] * w;
        if s > best_s {
            best_s = s;
            best = lag;
        }
    }
    // parabolic refinement of the peak
    let (y0, y1, y2) = (vals[best - 1], vals[best], vals[best + 1]);
    let den = y0 - 2.0 * y1 + y2;
    let shift = if den.abs() > 1e-12 { (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5) } else { 0.0 };
    let period = best as f64 + shift;
    let bpm = 60.0 * fps / period;
    // phase: maximise the envelope summed on the beat grid
    let p = period;
    let mut best_ph = 0.0;
    let mut best_v = f64::NEG_INFINITY;
    let steps = p.ceil() as usize;
    for ph in 0..steps {
        let mut v = 0.0;
        let mut x = ph as f64;
        while (x as usize) < env.len() {
            v += env[x.round() as usize % env.len()] as f64;
            x += p;
        }
        if v > best_v {
            best_v = v;
            best_ph = ph as f64;
        }
    }
    let mut beats = vec![];
    let mut x = best_ph;
    while (x as usize) < env.len() {
        beats.push(x / fps + off);
        x += p;
    }
    Some(Tempo { bpm, confidence: (vals[best] / a0).clamp(0.0, 1.0), beats })
}

// ---------------------------------------------------------------- auto duck

#[derive(Clone, Debug, PartialEq)]
pub struct DuckOptions {
    /// speech is "active" above this RMS level (dBFS)
    pub threshold_db: f64,
    /// music gain while speech plays (dB, negative)
    pub duck_db: f64,
    /// ramp down before speech starts (s)
    pub attack: f64,
    /// ramp back up after speech ends (s)
    pub release: f64,
    /// pauses shorter than this keep the music ducked (s)
    pub hold: f64,
    /// ignore speech bursts shorter than this (s)
    pub min_speech: f64,
}

impl Default for DuckOptions {
    fn default() -> Self {
        DuckOptions { threshold_db: -40.0, duck_db: -12.0, attack: 0.15, release: 0.4, hold: 0.3, min_speech: 0.1 }
    }
}

/// Speech regions (s) of a voice track.
pub fn speech_regions(speech: &[f32], rate: u32, opts: &DuckOptions) -> Vec<(f64, f64)> {
    let hop = 0.01;
    let env = rms_envelope(speech, rate, hop);
    let mut regions: Vec<(f64, f64)> = vec![];
    let mut i = 0;
    while i < env.len() {
        if lin_to_db(env[i] as f64) >= opts.threshold_db {
            let s = i;
            while i < env.len() && lin_to_db(env[i] as f64) >= opts.threshold_db {
                i += 1;
            }
            regions.push((s as f64 * hop, i as f64 * hop));
        } else {
            i += 1;
        }
    }
    // bridge short pauses (and pauses the ramps could not fit in)
    let bridge = opts.hold.max(0.0) + opts.attack.max(0.0) + opts.release.max(0.0);
    let mut merged: Vec<(f64, f64)> = vec![];
    for r in regions {
        match merged.last_mut() {
            Some(l) if r.0 - l.1 < bridge => l.1 = r.1,
            _ => merged.push(r),
        }
    }
    merged.retain(|r| r.1 - r.0 >= opts.min_speech);
    merged
}

/// Keyframes `(time s, gain dB)` for a music track so it ducks under speech.
/// Times are in the speech buffer's time base; the curve starts and ends at 0 dB.
pub fn auto_duck(speech: &[f32], rate: u32, opts: &DuckOptions) -> Vec<(f64, f64)> {
    let mut keys: Vec<(f64, f64)> = vec![];
    for (s, e) in speech_regions(speech, rate, opts) {
        let a = (s - opts.attack).max(0.0);
        if a < s {
            keys.push((a, 0.0));
        }
        keys.push((s, opts.duck_db));
        keys.push((e, opts.duck_db));
        keys.push((e + opts.release, 0.0));
    }
    keys.dedup_by(|b, a| (a.0 - b.0).abs() < 1e-9);
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_weighting_48k_matches_spec() {
        // BS.1770 table 1/2 coefficients at 48 kHz
        let [s1, s2] = k_weighting(48000);
        assert!((s1.b0 - 1.53512485958697).abs() < 1e-9);
        assert!((s1.a1 + 1.69065929318241).abs() < 1e-9);
        assert!((s2.a1 + 1.99004745483398).abs() < 1e-9);
        assert!((s2.a2 - 0.99007225036621).abs() < 1e-9);
    }
}
