//! Modulation effects: chorus, flanger, phaser.

use std::f64::consts::{PI, TAU};

use amadeus_core::model::Params;

use super::{choice, num, AudioProcessor};
use crate::dsp::DelayLine;

#[inline]
fn advance(phase: &mut f64, hz: f64, rate: u32) {
    *phase += hz / rate as f64;
    if *phase >= 1.0 {
        *phase -= phase.floor();
    }
}

/// Two-voice stereo chorus (voices 180° apart, right channel 90° offset).
#[derive(Default)]
pub struct Chorus {
    rate: u32,
    line: DelayLine,
    phase: f64,
}

impl AudioProcessor for Chorus {
    fn configure(&mut self, rate: u32, _p: &Params, _t: f64) {
        if self.rate != rate {
            self.rate = rate;
            self.line = DelayLine::new((rate as f64 * 0.06) as usize + 8);
        }
    }
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.configure(rate, p, t);
        let hz = num(p, "rate", t, 0.8).clamp(0.01, 20.0);
        let depth = num(p, "depth", t, 3.0).clamp(0.0, 10.0) * 0.001 * rate as f64;
        let base = num(p, "delay", t, 15.0).clamp(1.0, 40.0) * 0.001 * rate as f64;
        let mix = num(p, "mix", t, 0.5).clamp(0.0, 1.0) as f32;
        for fr in buf.chunks_exact_mut(2) {
            self.line.push([fr[0], fr[1]]);
            for ch in 0..2 {
                let ph = self.phase + ch as f64 * 0.25;
                let d1 = base + depth * (0.5 + 0.5 * (TAU * ph).sin());
                let d2 = base + depth * (0.5 + 0.5 * (TAU * (ph + 0.5)).sin());
                let wet = 0.5 * (self.line.read_frac(ch, d1) + self.line.read_frac(ch, d2));
                fr[ch] = fr[ch] * (1.0 - mix) + wet * mix;
            }
            advance(&mut self.phase, hz, rate);
        }
    }
    fn reset(&mut self) {
        self.line.reset();
        self.phase = 0.0;
    }
}

#[derive(Default)]
pub struct Flanger {
    rate: u32,
    line: DelayLine,
    phase: f64,
    last: [f32; 2],
}

impl AudioProcessor for Flanger {
    fn configure(&mut self, rate: u32, _p: &Params, _t: f64) {
        if self.rate != rate {
            self.rate = rate;
            self.line = DelayLine::new((rate as f64 * 0.02) as usize + 8);
        }
    }
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.configure(rate, p, t);
        let hz = num(p, "rate", t, 0.25).clamp(0.01, 20.0);
        let depth = num(p, "depth", t, 2.0).clamp(0.0, 5.0) * 0.001 * rate as f64;
        let base = (num(p, "delay", t, 1.0).clamp(0.1, 10.0) * 0.001 * rate as f64).max(1.0);
        let fb = num(p, "feedback", t, 0.5).clamp(-0.95, 0.95) as f32;
        let mix = num(p, "mix", t, 0.5).clamp(0.0, 1.0) as f32;
        for fr in buf.chunks_exact_mut(2) {
            let x = [fr[0], fr[1]];
            self.line.push([x[0] + self.last[0] * fb, x[1] + self.last[1] * fb]);
            for ch in 0..2 {
                let ph = self.phase + ch as f64 * 0.25;
                let d = base + depth * (0.5 + 0.5 * (TAU * ph).sin());
                let y = self.line.read_frac(ch, d);
                self.last[ch] = y;
                fr[ch] = x[ch] * (1.0 - mix) + y * mix;
            }
            advance(&mut self.phase, hz, rate);
        }
    }
    fn reset(&mut self) {
        self.line.reset();
        self.phase = 0.0;
        self.last = [0.0; 2];
    }
}

/// Classic phaser: N first-order all-pass stages swept by an LFO
/// (exponential, ±3 octaves × depth around the centre), with feedback.
#[derive(Default)]
pub struct Phaser {
    x1: [[f64; 12]; 2],
    y1: [[f64; 12]; 2],
    fbv: [f64; 2],
    phase: f64,
}

impl AudioProcessor for Phaser {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let hz = num(p, "rate", t, 0.5).clamp(0.01, 20.0);
        let depth = num(p, "depth", t, 0.7).clamp(0.0, 1.0);
        let center = num(p, "center", t, 1000.0).clamp(50.0, 10000.0);
        let stages = choice(p, "stages", "6").parse::<usize>().unwrap_or(6).clamp(2, 12);
        let fb = num(p, "feedback", t, 0.5).clamp(0.0, 0.95);
        let mix = num(p, "mix", t, 0.5).clamp(0.0, 1.0);
        let nyq = rate as f64 * 0.45;
        for fr in buf.chunks_exact_mut(2) {
            for ch in 0..2 {
                let ph = self.phase + ch as f64 * 0.25;
                let f = (center * 2f64.powf(3.0 * depth * (TAU * ph).sin())).clamp(20.0, nyq);
                let tn = (PI * f / rate as f64).tan();
                let a = (tn - 1.0) / (tn + 1.0);
                let x = fr[ch] as f64;
                let mut s = x + self.fbv[ch] * fb;
                for k in 0..stages {
                    let y = a * s + self.x1[ch][k] - a * self.y1[ch][k];
                    self.x1[ch][k] = s;
                    self.y1[ch][k] = y + 1e-25;
                    s = y;
                }
                self.fbv[ch] = s;
                fr[ch] = (x * (1.0 - mix) + s * mix) as f32;
            }
            advance(&mut self.phase, hz, rate);
        }
    }
    fn reset(&mut self) {
        *self = Phaser::default();
    }
}
