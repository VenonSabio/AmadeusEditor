//! Distortion/saturation and bitcrusher.

use amadeus_core::model::Params;

use super::{choice, num, AudioProcessor};
use crate::dsp::{db_to_lin, Biquad, BiquadKind, DcBlock};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Soft,
    Hard,
    Tube,
    Fold,
}

#[inline]
fn shape(mode: Mode, x: f64) -> f64 {
    match mode {
        Mode::Soft => x.tanh(),
        Mode::Hard => x.clamp(-1.0, 1.0),
        // asymmetric: even harmonics like a triode stage
        Mode::Tube => {
            if x >= 0.0 {
                1.0 - (-x).exp()
            } else {
                -(1.0 - x.exp()) * 0.8 + 0.2 * x.tanh()
            }
        }
        Mode::Fold => {
            // triangle wave folding into [-1, 1]
            let y = (x + 1.0).rem_euclid(4.0);
            if y < 2.0 { y - 1.0 } else { 3.0 - y }
        }
    }
}

/// Waveshaper with drive, tone low-pass, DC blocker, dry/wet and output gain.
/// Runs 2x oversampled (linear-phase half-band interpolation + averaging
/// decimation) to keep aliasing down.
#[derive(Default)]
pub struct Distortion {
    tone: Biquad,
    aa: Biquad,
    dc: DcBlock,
    prev: [f64; 2],
}

impl AudioProcessor for Distortion {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let mode = match choice(p, "mode", "soft") {
            "hard" => Mode::Hard,
            "tube" => Mode::Tube,
            "fold" => Mode::Fold,
            _ => Mode::Soft,
        };
        let drive = db_to_lin(num(p, "drive", t, 12.0).clamp(0.0, 60.0));
        let mix = num(p, "mix", t, 1.0).clamp(0.0, 1.0);
        let out = db_to_lin(num(p, "output", t, -6.0));
        let tone = num(p, "tone", t, 12000.0).clamp(200.0, rate as f64 * 0.45);
        self.tone.set(BiquadKind::Lowpass, rate, tone, std::f64::consts::FRAC_1_SQRT_2, 0.0);
        // anti-alias filter at the oversampled rate, cutoff at the base Nyquist * 0.9
        self.aa.set(BiquadKind::Lowpass, rate * 2, rate as f64 * 0.45, std::f64::consts::FRAC_1_SQRT_2, 0.0);
        for fr in buf.chunks_exact_mut(2) {
            for ch in 0..2 {
                let x = fr[ch] as f64;
                let mid = 0.5 * (x + self.prev[ch]);
                self.prev[ch] = x;
                let a = self.aa.tick(ch, shape(mode, mid * drive));
                let b = self.aa.tick(ch, shape(mode, x * drive));
                let wet = self.dc.tick(ch, 0.5 * (a + b), rate);
                let wet = self.tone.tick(ch, wet);
                fr[ch] = ((x * (1.0 - mix) + wet * mix) * out) as f32;
            }
        }
    }
    fn reset(&mut self) {
        self.tone.reset();
        self.aa.reset();
        self.dc.reset();
        self.prev = [0.0; 2];
    }
}

/// Bit-depth reduction + sample-and-hold rate reduction.
#[derive(Default)]
pub struct Bitcrusher {
    hold: [f32; 2],
    acc: f64,
}

impl AudioProcessor for Bitcrusher {
    fn process(&mut self, buf: &mut [f32], _rate: u32, p: &Params, t: f64) {
        let bits = num(p, "bits", t, 8.0).clamp(1.0, 24.0);
        let ds = num(p, "downsample", t, 4.0).clamp(1.0, 100.0);
        let mix = num(p, "mix", t, 1.0).clamp(0.0, 1.0) as f32;
        let levels = 2f64.powf(bits - 1.0);
        for fr in buf.chunks_exact_mut(2) {
            self.acc += 1.0;
            if self.acc >= ds {
                self.acc -= ds;
                for ch in 0..2 {
                    let q = ((fr[ch] as f64 * levels).round() / levels).clamp(-1.0, 1.0);
                    self.hold[ch] = q as f32;
                }
            }
            for ch in 0..2 {
                fr[ch] = fr[ch] * (1.0 - mix) + self.hold[ch] * mix;
            }
        }
    }
    fn reset(&mut self) {
        self.hold = [0.0; 2];
        self.acc = 0.0;
    }
}
