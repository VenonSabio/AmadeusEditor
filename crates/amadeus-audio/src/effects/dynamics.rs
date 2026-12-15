//! Dynamics: compressor, look-ahead limiter, noise gate, expander, de-esser.

use std::collections::VecDeque;

use amadeus_core::model::Params;

use super::{num, AudioProcessor};
use crate::dsp::{db_to_lin, lin_to_db, time_coef, Biquad, BiquadKind};

/// Static compression curve with a soft knee (Giannoulis et al. 2012). Returns
/// the output level in dB for input level `x` dB.
#[inline]
pub fn gain_computer(x: f64, thr: f64, ratio: f64, knee: f64) -> f64 {
    let r = ratio.max(1.0);
    let d = x - thr;
    if knee > 0.0 && 2.0 * d.abs() <= knee {
        x + (1.0 / r - 1.0) * (d + knee / 2.0).powi(2) / (2.0 * knee)
    } else if 2.0 * d < -knee {
        x
    } else {
        thr + d / r
    }
}

/// Feed-forward stereo-linked compressor: peak detector -> gain computer (dB,
/// soft knee) -> attack/release smoothing of the gain reduction -> makeup.
#[derive(Default)]
pub struct Compressor {
    det: f64,
    gr: f64,
    /// last block's maximum gain reduction (dB), for UI meters
    pub last_gr_db: f64,
}

impl Compressor {
    pub fn run(&mut self, buf: &mut [f32], rate: u32, thr: f64, ratio: f64, att_ms: f64, rel_ms: f64, knee: f64, makeup: f64) {
        let att = time_coef(att_ms, rate);
        let rel = time_coef(rel_ms, rate);
        let det_rel = time_coef(rel_ms.max(20.0), rate);
        let mut maxgr = 0.0f64;
        for fr in buf.chunks_exact_mut(2) {
            let x = (fr[0].abs().max(fr[1].abs())) as f64;
            self.det = if x > self.det { x } else { x + det_rel * (self.det - x) };
            let xg = lin_to_db(self.det);
            let target = xg - gain_computer(xg, thr, ratio, knee);
            let c = if target > self.gr { att } else { rel };
            self.gr = target + c * (self.gr - target);
            maxgr = maxgr.max(self.gr);
            let g = db_to_lin(makeup - self.gr) as f32;
            fr[0] *= g;
            fr[1] *= g;
        }
        self.last_gr_db = maxgr;
    }
}

impl AudioProcessor for Compressor {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.run(
            buf,
            rate,
            num(p, "threshold", t, -18.0),
            num(p, "ratio", t, 4.0),
            num(p, "attack", t, 10.0),
            num(p, "release", t, 120.0),
            num(p, "knee", t, 6.0),
            num(p, "makeup", t, 0.0),
        );
    }
    fn reset(&mut self) {
        self.det = 0.0;
        self.gr = 0.0;
    }
}

/// Brick-wall look-ahead limiter. The required gain is min-held over the
/// look-ahead window and box-averaged over the same length, so every peak is
/// fully attenuated by the time it leaves the delay line; release is a one-pole
/// recovery that never rises above the requirement. A final clamp guarantees
/// the ceiling even with numerical error.
#[derive(Default)]
pub struct Limiter {
    l: usize,
    configured: bool,
    delay: Vec<[f32; 2]>,
    dpos: usize,
    minq: VecDeque<(u64, f64)>,
    avg: Vec<f64>,
    apos: usize,
    sum: f64,
    env: f64,
    n: u64,
}

impl Limiter {
    fn alloc(&mut self, l: usize) {
        self.l = l;
        self.delay = vec![[0.0; 2]; l.max(1)];
        self.minq = VecDeque::with_capacity(l + 4);
        self.avg = vec![1.0; l + 1];
        self.configured = true;
        self.reset();
    }
}

impl AudioProcessor for Limiter {
    fn configure(&mut self, rate: u32, p: &Params, t: f64) {
        let l = (num(p, "lookahead", t, 5.0).clamp(0.0, 50.0) * 0.001 * rate as f64).round() as usize;
        if !self.configured || l != self.l {
            self.alloc(l);
        }
    }

    fn latency(&self) -> usize {
        self.l
    }

    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        if !self.configured {
            self.configure(rate, p, t);
        }
        let ceil = db_to_lin(num(p, "ceiling", t, -1.0).min(0.0));
        let ing = db_to_lin(num(p, "input", t, 0.0)) as f32;
        let rc = time_coef(num(p, "release", t, 80.0), rate);
        let w = (self.l + 1) as u64;
        let ceil32 = ceil as f32;
        for fr in buf.chunks_exact_mut(2) {
            let x = [fr[0] * ing, fr[1] * ing];
            let pk = x[0].abs().max(x[1].abs()) as f64;
            let req = if pk > ceil { ceil / pk } else { 1.0 };
            while let Some(&(_, v)) = self.minq.back() {
                if v >= req {
                    self.minq.pop_back();
                } else {
                    break;
                }
            }
            self.minq.push_back((self.n, req));
            while let Some(&(i, _)) = self.minq.front() {
                if i + w <= self.n {
                    self.minq.pop_front();
                } else {
                    break;
                }
            }
            let h = self.minq.front().map(|v| v.1).unwrap_or(1.0);
            self.sum += h - self.avg[self.apos];
            self.avg[self.apos] = h;
            self.apos += 1;
            if self.apos == self.avg.len() {
                self.apos = 0;
                self.sum = self.avg.iter().sum(); // cancel accumulated rounding
            }
            let s = self.sum / self.avg.len() as f64;
            self.env = if s < self.env { s } else { s + rc * (self.env - s) };
            let d = self.delay[self.dpos];
            self.delay[self.dpos] = x;
            self.dpos += 1;
            if self.dpos == self.delay.len() {
                self.dpos = 0;
            }
            // with l = 0 the "delayed" sample is the current one
            let y = if self.l == 0 { x } else { d };
            let g = self.env as f32;
            fr[0] = (y[0] * g).clamp(-ceil32, ceil32);
            fr[1] = (y[1] * g).clamp(-ceil32, ceil32);
            self.n += 1;
        }
    }

    fn reset(&mut self) {
        for d in self.delay.iter_mut() {
            *d = [0.0; 2];
        }
        for a in self.avg.iter_mut() {
            *a = 1.0;
        }
        self.sum = self.avg.len() as f64;
        self.apos = 0;
        self.dpos = 0;
        self.minq.clear();
        self.env = 1.0;
        self.n = 0;
    }
}

/// Noise gate with hysteresis (closes 3 dB below the threshold) and hold.
#[derive(Default)]
pub struct Gate {
    det: f64,
    open: bool,
    hold_left: usize,
    g: f64,
    init: bool,
}

impl AudioProcessor for Gate {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let thr = db_to_lin(num(p, "threshold", t, -50.0));
        let thr_close = thr * db_to_lin(-3.0);
        let att = time_coef(num(p, "attack", t, 1.0), rate);
        let rel = time_coef(num(p, "release", t, 100.0), rate);
        let hold = (num(p, "hold", t, 50.0).max(0.0) * 0.001 * rate as f64) as usize;
        let floor = db_to_lin(num(p, "range", t, -80.0).min(0.0));
        let det_rel = time_coef(10.0, rate);
        if !self.init {
            self.g = floor;
            self.init = true;
        }
        for fr in buf.chunks_exact_mut(2) {
            let x = fr[0].abs().max(fr[1].abs()) as f64;
            self.det = if x > self.det { x } else { x + det_rel * (self.det - x) };
            if self.det >= thr || (self.open && self.det >= thr_close) {
                self.open = true;
                self.hold_left = hold;
            } else if self.hold_left > 0 {
                self.hold_left -= 1;
            } else {
                self.open = false;
            }
            let target = if self.open || self.hold_left > 0 { 1.0 } else { floor };
            let c = if target > self.g { att } else { rel };
            self.g = target + c * (self.g - target);
            fr[0] *= self.g as f32;
            fr[1] *= self.g as f32;
        }
    }
    fn reset(&mut self) {
        self.det = 0.0;
        self.open = false;
        self.hold_left = 0;
        self.init = false;
    }
}

/// Downward expander: below the threshold the level drops `ratio` times
/// faster, limited by `range`.
#[derive(Default)]
pub struct Expander {
    env: f64,
    gr: f64,
}

impl AudioProcessor for Expander {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let thr = num(p, "threshold", t, -40.0);
        let ratio = num(p, "ratio", t, 2.0).max(1.0);
        let att = time_coef(num(p, "attack", t, 2.0), rate);
        let rel = time_coef(num(p, "release", t, 150.0), rate);
        let range = -num(p, "range", t, -30.0).min(0.0);
        let det_rel = time_coef(30.0, rate);
        for fr in buf.chunks_exact_mut(2) {
            let x = fr[0].abs().max(fr[1].abs()) as f64;
            self.env = if x > self.env { x } else { x + det_rel * (self.env - x) };
            let lvl = lin_to_db(self.env);
            let target = if lvl < thr { ((thr - lvl) * (ratio - 1.0)).min(range) } else { 0.0 };
            // reduction grows with the release time, recovers with the attack time
            let c = if target > self.gr { rel } else { att };
            self.gr = target + c * (self.gr - target);
            let g = db_to_lin(-self.gr) as f32;
            fr[0] *= g;
            fr[1] *= g;
        }
    }
    fn reset(&mut self) {
        self.env = 0.0;
        self.gr = 0.0;
    }
}

/// Split-band de-esser: a high-passed side chain drives gain reduction applied
/// only to the high band (`low = x - high`, so with no reduction the output is
/// exactly the input).
#[derive(Default)]
pub struct DeEsser {
    side: Biquad,
    split: Biquad,
    env: f64,
    gr: f64,
}

impl DeEsser {
    pub fn run(&mut self, buf: &mut [f32], rate: u32, freq: f64, thr: f64, ratio: f64, maxred: f64) {
        self.side.set(BiquadKind::Bandpass, rate, freq, 1.4, 0.0);
        self.split.set(BiquadKind::Highpass, rate, freq * 0.7, std::f64::consts::FRAC_1_SQRT_2, 0.0);
        let att = time_coef(0.5, rate);
        let rel = time_coef(60.0, rate);
        let ratio = ratio.max(1.0);
        for fr in buf.chunks_exact_mut(2) {
            let (l, r) = (fr[0] as f64, fr[1] as f64);
            let sl = self.side.tick(0, l);
            let sr = self.side.tick(1, r);
            let x = sl.abs().max(sr.abs());
            let c = if x > self.env { att } else { rel };
            self.env = x + c * (self.env - x);
            let lvl = lin_to_db(self.env);
            let target = if lvl > thr { ((lvl - thr) * (1.0 - 1.0 / ratio)).min(maxred) } else { 0.0 };
            let c = if target > self.gr { att } else { rel };
            self.gr = target + c * (self.gr - target);
            let g = db_to_lin(-self.gr);
            let hl = self.split.tick(0, l);
            let hr = self.split.tick(1, r);
            fr[0] = (l - hl + hl * g) as f32;
            fr[1] = (r - hr + hr * g) as f32;
        }
    }
}

impl AudioProcessor for DeEsser {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.run(
            buf,
            rate,
            num(p, "freq", t, 6000.0),
            num(p, "threshold", t, -30.0),
            num(p, "ratio", t, 4.0),
            num(p, "max_reduction", t, 10.0),
        );
    }
    fn reset(&mut self) {
        self.side.reset();
        self.split.reset();
        self.env = 0.0;
        self.gr = 0.0;
    }
}
