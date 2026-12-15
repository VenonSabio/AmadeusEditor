//! Noise reduction by STFT spectral gating.
//!
//! The noise profile is learned automatically and continuously: the power
//! spectra of the last ~6 s of frames are kept, and the profile is the mean
//! spectrum of the quietest 10 % of them (by frame energy). Each bin then gets
//! an over-subtraction gain `sqrt(1 - α·N/P)` limited by the reduction floor,
//! smoothed in time (fast open, slower close) and across neighbouring bins to
//! avoid "musical noise". 75 % overlap, Hann analysis and synthesis windows.

use std::sync::Arc;

use amadeus_core::model::Params;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use super::{num, AudioProcessor};
use crate::dsp::db_to_lin;

const HISTORY_SECS: f64 = 6.0;
const QUIET_FRACTION: f64 = 0.10;
const MIN_FRAMES: usize = 4;

pub struct NoiseReduction {
    rate: u32,
    n: usize,
    hop: usize,
    fwd: Option<Arc<dyn RealToComplex<f32>>>,
    inv: Option<Arc<dyn ComplexToReal<f32>>>,
    window: Vec<f32>,
    /// input ring (stereo frames), write index
    inring: Vec<[f32; 2]>,
    inpos: usize,
    count: u64,
    ola: Vec<[f32; 2]>,
    time: Vec<f32>,
    spec: [Vec<Complex<f32>>; 2],
    scratch_f: Vec<Complex<f32>>,
    scratch_i: Vec<Complex<f32>>,
    power: Vec<f32>,
    /// history of power spectra (ring) and their energies
    hist: Vec<f32>,
    hist_e: Vec<f32>,
    hist_len: usize,
    hist_pos: usize,
    since_profile: usize,
    noise: Vec<f32>,
    order: Vec<(f32, u32)>,
    gain: Vec<f32>,
    gain_tmp: Vec<f32>,
}

impl Default for NoiseReduction {
    fn default() -> Self {
        NoiseReduction {
            rate: 0,
            n: 0,
            hop: 0,
            fwd: None,
            inv: None,
            window: vec![],
            inring: vec![],
            inpos: 0,
            count: 0,
            ola: vec![],
            time: vec![],
            spec: [vec![], vec![]],
            scratch_f: vec![],
            scratch_i: vec![],
            power: vec![],
            hist: vec![],
            hist_e: vec![],
            hist_len: 0,
            hist_pos: 0,
            since_profile: 0,
            noise: vec![],
            order: vec![],
            gain: vec![],
            gain_tmp: vec![],
        }
    }
}

impl NoiseReduction {
    fn alloc(&mut self, rate: u32) {
        self.rate = rate;
        let n = ((rate as f64 * 0.043) as usize).next_power_of_two().clamp(256, 8192);
        self.n = n;
        self.hop = n / 4;
        let mut planner = RealFftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        let bins = n / 2 + 1;
        self.scratch_f = fwd.make_scratch_vec();
        self.scratch_i = inv.make_scratch_vec();
        self.spec = [fwd.make_output_vec(), fwd.make_output_vec()];
        self.fwd = Some(fwd);
        self.inv = Some(inv);
        self.window = (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect();
        self.inring = vec![[0.0; 2]; n];
        self.ola = vec![[0.0; 2]; 2 * n];
        self.time = vec![0.0; n];
        self.power = vec![0.0; bins];
        let frames = ((HISTORY_SECS * rate as f64) / self.hop as f64).ceil() as usize;
        self.hist = vec![0.0; frames * bins];
        self.hist_e = vec![0.0; frames];
        self.order = Vec::with_capacity(frames);
        self.noise = vec![0.0; bins];
        self.gain = vec![1.0; bins];
        self.gain_tmp = vec![1.0; bins];
        self.reset();
    }

    fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    fn update_profile(&mut self) {
        let bins = self.bins();
        self.order.clear();
        for i in 0..self.hist_len {
            self.order.push((self.hist_e[i], i as u32));
        }
        let k = ((self.hist_len as f64 * QUIET_FRACTION).round() as usize).clamp(1, self.hist_len);
        if k < self.hist_len {
            self.order.select_nth_unstable_by(k - 1, |a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        }
        for v in self.noise.iter_mut() {
            *v = 0.0;
        }
        for &(_, idx) in &self.order[..k] {
            let row = &self.hist[idx as usize * bins..(idx as usize + 1) * bins];
            for (nv, &p) in self.noise.iter_mut().zip(row) {
                *nv += p;
            }
        }
        let inv = 1.0 / k as f32;
        for v in self.noise.iter_mut() {
            *v *= inv;
        }
    }

    fn frame(&mut self, alpha: f32, floor: f32) {
        let n = self.n;
        let bins = self.bins();
        let fwd = self.fwd.clone().unwrap();
        let inv = self.inv.clone().unwrap();
        for ch in 0..2 {
            for i in 0..n {
                let s = self.inring[(self.inpos + i) % n][ch];
                self.time[i] = s * self.window[i];
            }
            let _ = fwd.process_with_scratch(&mut self.time, &mut self.spec[ch], &mut self.scratch_f);
        }
        let mut energy = 0.0f32;
        for k in 0..bins {
            let p = 0.5 * (self.spec[0][k].norm_sqr() + self.spec[1][k].norm_sqr());
            self.power[k] = p;
            energy += p;
        }
        // history + profile
        let hf = self.hist_e.len();
        self.hist[self.hist_pos * bins..(self.hist_pos + 1) * bins].copy_from_slice(&self.power);
        self.hist_e[self.hist_pos] = energy;
        self.hist_pos = (self.hist_pos + 1) % hf;
        self.hist_len = (self.hist_len + 1).min(hf);
        self.since_profile += 1;
        if self.hist_len >= MIN_FRAMES && (self.since_profile >= 8 || self.hist_len < 16) {
            self.since_profile = 0;
            self.update_profile();
        }
        if self.hist_len >= MIN_FRAMES {
            for k in 0..bins {
                let p = self.power[k].max(1e-20);
                let g = (1.0 - alpha * self.noise[k] / p).max(0.0).sqrt().max(floor);
                self.gain_tmp[k] = g;
            }
            for k in 0..bins {
                let a = self.gain_tmp[k.saturating_sub(1)];
                let b = self.gain_tmp[k];
                let c = self.gain_tmp[(k + 1).min(bins - 1)];
                let g = 0.25 * a + 0.5 * b + 0.25 * c;
                let prev = self.gain[k];
                self.gain[k] = if g > prev { 0.3 * prev + 0.7 * g } else { 0.6 * prev + 0.4 * g };
            }
        } else {
            for g in self.gain.iter_mut() {
                *g = 1.0;
            }
        }
        // resynthesis
        let scale = 1.0 / (n as f32 * 1.5);
        let end = self.count as usize; // frame covers positions [end-n, end)
        for ch in 0..2 {
            for k in 0..bins {
                self.spec[ch][k] *= self.gain[k];
            }
            // DC and Nyquist imaginary parts must be zero for the inverse
            self.spec[ch][0].im = 0.0;
            self.spec[ch][bins - 1].im = 0.0;
            let _ = inv.process_with_scratch(&mut self.spec[ch], &mut self.time, &mut self.scratch_i);
            let ol = self.ola.len();
            for i in 0..n {
                let pos = (end + ol - n + i) % ol;
                self.ola[pos][ch] += self.time[i] * self.window[i] * scale;
            }
        }
    }
}

impl AudioProcessor for NoiseReduction {
    fn configure(&mut self, rate: u32, _p: &Params, _t: f64) {
        if self.rate != rate {
            self.alloc(rate);
        }
    }

    fn latency(&self) -> usize {
        self.n
    }

    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        if self.rate != rate {
            self.alloc(rate);
        }
        let strength = num(p, "strength", t, 0.7).clamp(0.0, 1.0);
        let floor = db_to_lin(-num(p, "reduction", t, 24.0).clamp(0.0, 60.0) * strength) as f32;
        let alpha = 10f64.powf(num(p, "sensitivity", t, 6.0).clamp(0.0, 20.0) / 10.0) as f32 * strength.max(0.05) as f32;
        let n = self.n;
        let ol = self.ola.len();
        for fr in buf.chunks_exact_mut(2) {
            self.inring[self.inpos] = [fr[0], fr[1]];
            self.inpos = (self.inpos + 1) % n;
            self.count += 1;
            if self.count % self.hop as u64 == 0 {
                self.frame(alpha, floor);
            }
            // emit position count-1-n (latency n)
            let q = self.count as i64 - 1 - n as i64;
            if q >= 0 {
                let i = q as usize % ol;
                fr[0] = self.ola[i][0];
                fr[1] = self.ola[i][1];
                self.ola[i] = [0.0; 2];
            } else {
                fr[0] = 0.0;
                fr[1] = 0.0;
            }
        }
    }

    fn reset(&mut self) {
        for v in self.inring.iter_mut() {
            *v = [0.0; 2];
        }
        for v in self.ola.iter_mut() {
            *v = [0.0; 2];
        }
        for g in self.gain.iter_mut() {
            *g = 1.0;
        }
        self.inpos = 0;
        self.count = 0;
        self.hist_len = 0;
        self.hist_pos = 0;
        self.since_profile = 0;
    }
}
