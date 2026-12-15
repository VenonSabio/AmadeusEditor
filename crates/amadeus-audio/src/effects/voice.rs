//! "Realçar voz": preset chain HPF -> corrective/presence EQ -> compressor ->
//! de-esser, driven by a handful of macro parameters.

use amadeus_core::model::Params;

use super::dynamics::{Compressor, DeEsser};
use super::{flag, num, AudioProcessor};
use crate::dsp::{Biquad, BiquadKind};

#[derive(Default)]
pub struct VoiceEnhance {
    hpf: [Biquad; 2],
    mud: Biquad,
    presence: Biquad,
    air: Biquad,
    comp: Compressor,
    deess: DeEsser,
}

impl AudioProcessor for VoiceEnhance {
    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        let amount = num(p, "amount", t, 0.7).clamp(0.0, 1.0);
        let hpf = num(p, "hpf", t, 90.0).clamp(20.0, 400.0);
        let presence = num(p, "presence", t, 3.0).clamp(0.0, 12.0);
        let comp = num(p, "compression", t, 0.6).clamp(0.0, 1.0);
        let deess = flag(p, "deess", true);
        // 4th-order Butterworth high-pass
        self.hpf[0].set(BiquadKind::Highpass, rate, hpf, 0.541_196_1, 0.0);
        self.hpf[1].set(BiquadKind::Highpass, rate, hpf, 1.306_563, 0.0);
        self.mud.set(BiquadKind::Peaking, rate, 300.0, 1.0, -3.0 * amount);
        self.presence.set(BiquadKind::Peaking, rate, 3500.0, 0.9, presence * amount);
        self.air.set(BiquadKind::HighShelf, rate, 10000.0, 0.707, 2.0 * amount);
        for b in self.hpf.iter_mut() {
            b.process(buf);
        }
        self.mud.process(buf);
        self.presence.process(buf);
        self.air.process(buf);
        if comp > 0.0 {
            let thr = -12.0 - 12.0 * comp;
            let ratio = 1.0 + 3.0 * comp;
            self.comp.run(buf, rate, thr, ratio, 5.0, 90.0, 6.0, 4.0 * comp * amount.max(0.5));
        }
        if deess {
            self.deess.run(buf, rate, 6500.0, -30.0, 4.0, 4.0 + 6.0 * amount);
        }
    }

    fn reset(&mut self) {
        for b in self.hpf.iter_mut() {
            b.reset();
        }
        self.mud.reset();
        self.presence.reset();
        self.air.reset();
        self.comp.reset();
        self.deess.reset();
    }
}
