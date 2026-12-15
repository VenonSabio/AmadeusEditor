//! Gain, parametric EQ, bass boost, rumble filter, stereo width/balance.

use amadeus_core::model::Params;

use super::{flag, num, AudioProcessor, Smooth};
use crate::dsp::{db_to_lin, pan_gains, time_coef, Biquad, BiquadKind};

#[derive(Default)]
pub struct Gain {
    g: Smooth,
}

impl AudioProcessor for Gain {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let mut target = db_to_lin(num(p, "gain_db", t, 0.0));
        if flag(p, "invert", false) {
            target = -target;
        }
        let c = time_coef(5.0, rate);
        for fr in buf.chunks_exact_mut(2) {
            let g = self.g.next(target, c) as f32;
            fr[0] *= g;
            fr[1] *= g;
        }
    }
    fn reset(&mut self) {
        self.g.reset();
    }
}

/// HPF, low shelf, 3 peaking bands, high shelf, LPF (RBJ biquads).
#[derive(Default)]
pub struct Eq {
    bands: [Biquad; 7],
    active: [bool; 7],
}

impl Eq {
    pub fn configure_bands(&mut self, rate: u32, p: &Params, t: f64) {
        let b = &mut self.bands;
        self.active[0] = flag(p, "hpf_on", false);
        if self.active[0] {
            b[0].set(BiquadKind::Highpass, rate, num(p, "hpf_freq", t, 80.0), std::f64::consts::FRAC_1_SQRT_2, 0.0);
        }
        let lg = num(p, "low_gain", t, 0.0);
        self.active[1] = lg.abs() > 1e-6;
        if self.active[1] {
            b[1].set(BiquadKind::LowShelf, rate, num(p, "low_freq", t, 120.0), std::f64::consts::FRAC_1_SQRT_2, lg);
        }
        const BANDS: [(&str, &str, &str, f64); 3] =
            [("p1_freq", "p1_gain", "p1_q", 250.0), ("p2_freq", "p2_gain", "p2_q", 1000.0), ("p3_freq", "p3_gain", "p3_q", 4000.0)];
        for (i, (kf, kg, kq, fd)) in BANDS.iter().enumerate() {
            let g = num(p, kg, t, 0.0);
            self.active[2 + i] = g.abs() > 1e-6;
            if self.active[2 + i] {
                b[2 + i].set(BiquadKind::Peaking, rate, num(p, kf, t, *fd), num(p, kq, t, 1.0), g);
            }
        }
        let hg = num(p, "high_gain", t, 0.0);
        self.active[5] = hg.abs() > 1e-6;
        if self.active[5] {
            b[5].set(BiquadKind::HighShelf, rate, num(p, "high_freq", t, 8000.0), std::f64::consts::FRAC_1_SQRT_2, hg);
        }
        self.active[6] = flag(p, "lpf_on", false);
        if self.active[6] {
            b[6].set(BiquadKind::Lowpass, rate, num(p, "lpf_freq", t, 18000.0), std::f64::consts::FRAC_1_SQRT_2, 0.0);
        }
    }

    /// Combined magnitude (dB) of the current configuration at `freq`.
    pub fn response_db(&self, freq: f64, rate: u32) -> f64 {
        let mut m = 1.0;
        for i in 0..7 {
            if self.active[i] {
                m *= self.bands[i].c.magnitude(freq, rate);
            }
        }
        crate::dsp::lin_to_db(m)
    }
}

impl AudioProcessor for Eq {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.configure_bands(rate, p, t);
        for i in 0..7 {
            if self.active[i] {
                self.bands[i].process(buf);
            }
        }
    }
    fn reset(&mut self) {
        for b in self.bands.iter_mut() {
            b.reset();
        }
    }
}

#[derive(Default)]
pub struct BassBoost {
    shelf: Biquad,
}

impl AudioProcessor for BassBoost {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.shelf.set(BiquadKind::LowShelf, rate, num(p, "freq", t, 100.0), 0.8, num(p, "gain", t, 6.0));
        self.shelf.process(buf);
    }
    fn reset(&mut self) {
        self.shelf.reset();
    }
}

/// 4th-order Butterworth high-pass (two cascaded biquads).
#[derive(Default)]
pub struct Rumble {
    a: Biquad,
    b: Biquad,
}

impl AudioProcessor for Rumble {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let f = num(p, "freq", t, 80.0);
        self.a.set(BiquadKind::Highpass, rate, f, 0.541_196_1, 0.0);
        self.b.set(BiquadKind::Highpass, rate, f, 1.306_563, 0.0);
        self.a.process(buf);
        self.b.process(buf);
    }
    fn reset(&mut self) {
        self.a.reset();
        self.b.reset();
    }
}

#[derive(Default)]
pub struct StereoWidth {
    w: Smooth,
    bl: Smooth,
    br: Smooth,
}

impl AudioProcessor for StereoWidth {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let mono = flag(p, "mono", false);
        let width = if mono { 0.0 } else { num(p, "width", t, 1.0).clamp(0.0, 2.0) };
        let (gl, gr) = pan_gains(num(p, "balance", t, 0.0));
        // balance: attenuate the opposite side only (no boost)
        let (gl, gr) = (gl.min(1.0), gr.min(1.0));
        let swap = flag(p, "swap", false);
        let c = time_coef(10.0, rate);
        for fr in buf.chunks_exact_mut(2) {
            let (mut l, mut r) = (fr[0] as f64, fr[1] as f64);
            if swap {
                std::mem::swap(&mut l, &mut r);
            }
            let w = self.w.next(width, c);
            let m = 0.5 * (l + r);
            let s = 0.5 * (l - r) * w;
            fr[0] = ((m + s) * self.bl.next(gl, c)) as f32;
            fr[1] = ((m - s) * self.br.next(gr, c)) as f32;
        }
    }
    fn reset(&mut self) {
        self.w.reset();
        self.bl.reset();
        self.br.reset();
    }
}
