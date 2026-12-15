//! Spatial effects: Freeverb-style reverb and delay/echo.

use amadeus_core::model::Params;

use super::{flag, num, AudioProcessor, Smooth};
use crate::dsp::{time_coef, DelayLine};

const COMBS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASSES: [usize; 4] = [556, 441, 341, 225];
const SPREAD: usize = 23;
const ANTI_DENORMAL: f32 = 1e-20;

#[derive(Clone, Default)]
struct Comb {
    buf: Vec<f32>,
    i: usize,
    store: f32,
}

impl Comb {
    #[inline]
    fn tick(&mut self, x: f32, fb: f32, d1: f32, d2: f32) -> f32 {
        let y = self.buf[self.i];
        self.store = y * d2 + self.store * d1 + ANTI_DENORMAL;
        self.buf[self.i] = x + self.store * fb;
        self.i += 1;
        if self.i == self.buf.len() {
            self.i = 0;
        }
        y
    }
}

#[derive(Clone, Default)]
struct Allpass {
    buf: Vec<f32>,
    i: usize,
}

impl Allpass {
    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let b = self.buf[self.i];
        let y = b - x;
        self.buf[self.i] = x + b * 0.5 + ANTI_DENORMAL;
        self.i += 1;
        if self.i == self.buf.len() {
            self.i = 0;
        }
        y
    }
}

/// Freeverb (Jezar at Dreampoint): 8 parallel damped combs + 4 series
/// all-passes per channel, right channel detuned by 23 samples; plus pre-delay
/// and stereo width.
#[derive(Default)]
pub struct Reverb {
    rate: u32,
    combs: [Vec<Comb>; 2],
    aps: [Vec<Allpass>; 2],
    pre: DelayLine,
    pre_s: Smooth,
}

impl Reverb {
    fn alloc(&mut self, rate: u32) {
        self.rate = rate;
        let sc = rate as f64 / 44100.0;
        for ch in 0..2 {
            let off = if ch == 1 { SPREAD } else { 0 };
            self.combs[ch] = COMBS.iter().map(|&n| Comb { buf: vec![0.0; ((n + off) as f64 * sc) as usize + 1], i: 0, store: 0.0 }).collect();
            self.aps[ch] = ALLPASSES.iter().map(|&n| Allpass { buf: vec![0.0; ((n + off) as f64 * sc) as usize + 1], i: 0 }).collect();
        }
        self.pre = DelayLine::new((rate as f64 * 0.25) as usize + 8);
    }
}

impl AudioProcessor for Reverb {
    fn configure(&mut self, rate: u32, _p: &Params, _t: f64) {
        if self.rate != rate {
            self.alloc(rate);
        }
    }

    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        if self.rate != rate {
            self.alloc(rate);
        }
        let size = num(p, "size", t, 0.6).clamp(0.0, 1.0);
        let damp = num(p, "damping", t, 0.5).clamp(0.0, 1.0);
        let wet = num(p, "wet", t, 0.3).clamp(0.0, 1.0) * 3.0;
        let dry = num(p, "dry", t, 1.0).clamp(0.0, 1.0) as f32;
        let width = num(p, "width", t, 1.0).clamp(0.0, 1.0);
        let pre_ms = num(p, "predelay", t, 10.0).clamp(0.0, 200.0);
        let fb = (size * 0.28 + 0.7) as f32;
        let d1 = (damp * 0.4) as f32;
        let d2 = 1.0 - d1;
        let wet1 = (wet * (width / 2.0 + 0.5)) as f32;
        let wet2 = (wet * ((1.0 - width) / 2.0)) as f32;
        let pc = time_coef(30.0, rate);
        let target_pre = pre_ms * 0.001 * rate as f64;
        for fr in buf.chunks_exact_mut(2) {
            let (l, r) = (fr[0], fr[1]);
            self.pre.push([(l + r) * 0.015, 0.0]);
            let pd = self.pre_s.next(target_pre, pc);
            let input = if pd < 1.0 { (l + r) * 0.015 } else { self.pre.read_frac(0, pd) };
            let mut ol = 0.0f32;
            let mut or = 0.0f32;
            for c in self.combs[0].iter_mut() {
                ol += c.tick(input, fb, d1, d2);
            }
            for c in self.combs[1].iter_mut() {
                or += c.tick(input, fb, d1, d2);
            }
            for a in self.aps[0].iter_mut() {
                ol = a.tick(ol);
            }
            for a in self.aps[1].iter_mut() {
                or = a.tick(or);
            }
            fr[0] = ol * wet1 + or * wet2 + l * dry;
            fr[1] = or * wet1 + ol * wet2 + r * dry;
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            for c in self.combs[ch].iter_mut() {
                c.buf.iter_mut().for_each(|v| *v = 0.0);
                c.i = 0;
                c.store = 0.0;
            }
            for a in self.aps[ch].iter_mut() {
                a.buf.iter_mut().for_each(|v| *v = 0.0);
                a.i = 0;
            }
        }
        self.pre.reset();
        self.pre_s.reset();
    }
}

/// Stereo delay/echo with damped feedback and optional ping-pong.
#[derive(Default)]
pub struct Delay {
    rate: u32,
    line: DelayLine,
    time_s: Smooth,
    lp: [f32; 2],
}

impl AudioProcessor for Delay {
    fn configure(&mut self, rate: u32, _p: &Params, _t: f64) {
        if self.rate != rate {
            self.rate = rate;
            self.line = DelayLine::new((rate as f64 * 2.1) as usize + 8);
        }
    }

    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.configure(rate, p, t);
        let target = (num(p, "time", t, 350.0).clamp(1.0, 2000.0) * 0.001 * rate as f64).max(1.0);
        let fb = num(p, "feedback", t, 0.4).clamp(0.0, 0.95) as f32;
        let mix = num(p, "mix", t, 0.3).clamp(0.0, 1.0) as f32;
        let pp = flag(p, "ping_pong", false);
        let tone = num(p, "tone", t, 8000.0).clamp(100.0, rate as f64 * 0.49);
        let a = (-2.0 * std::f64::consts::PI * tone / rate as f64).exp() as f32;
        let tc = time_coef(50.0, rate);
        for fr in buf.chunks_exact_mut(2) {
            let d = self.time_s.next(target, tc);
            let el = self.line.read_frac(0, d);
            let er = self.line.read_frac(1, d);
            // damping in the feedback path
            self.lp[0] = el + a * (self.lp[0] - el);
            self.lp[1] = er + a * (self.lp[1] - er);
            let (l, r) = (fr[0], fr[1]);
            let w = if pp {
                [(l + r) * 0.5 + self.lp[1] * fb, self.lp[0] * fb]
            } else {
                [l + self.lp[0] * fb, r + self.lp[1] * fb]
            };
            self.line.push([w[0] + ANTI_DENORMAL, w[1] + ANTI_DENORMAL]);
            fr[0] = l * (1.0 - mix) + el * mix;
            fr[1] = r * (1.0 - mix) + er * mix;
        }
    }

    fn reset(&mut self) {
        self.line.reset();
        self.time_s.reset();
        self.lp = [0.0; 2];
    }
}
