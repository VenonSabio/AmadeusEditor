//! Pitch shift (WSOLA time-stretch + band-limited resampling).

use amadeus_core::model::Params;

use super::{num, AudioProcessor};
use crate::dsp::DelayLine;
use crate::stretch::PitchStream;

#[derive(Default)]
pub struct PitchShift {
    stream: Option<PitchStream>,
    dry: DelayLine,
    scratch: Vec<f32>,
}

impl PitchShift {
    fn ensure(&mut self, rate: u32) {
        if self.stream.as_ref().map(|s| s.rate()) != Some(rate) {
            let s = PitchStream::new(rate);
            self.dry = DelayLine::new(s.latency() + 8);
            self.stream = Some(s);
        }
    }
}

impl AudioProcessor for PitchShift {
    fn configure(&mut self, rate: u32, _p: &Params, _t: f64) {
        self.ensure(rate);
    }

    fn latency(&self) -> usize {
        self.stream.as_ref().map(|s| s.latency()).unwrap_or(0)
    }

    fn process(&mut self, buf: &mut [f32], rate: u32, p: &Params, t: f64) {
        self.ensure(rate);
        let st = num(p, "semitones", t, 0.0).clamp(-24.0, 24.0) + num(p, "cents", t, 0.0).clamp(-100.0, 100.0) / 100.0;
        let mix = num(p, "mix", t, 1.0).clamp(0.0, 1.0) as f32;
        let ratio = 2f64.powf(st / 12.0);
        let lat = self.latency();
        if self.scratch.len() < buf.len() {
            self.scratch.resize(buf.len(), 0.0);
        }
        let dry = &mut self.scratch[..buf.len()];
        dry.copy_from_slice(buf);
        self.stream.as_mut().unwrap().process(buf, ratio);
        for (i, fr) in buf.chunks_exact_mut(2).enumerate() {
            self.dry.push([dry[i * 2], dry[i * 2 + 1]]);
            if mix < 1.0 {
                let d = self.dry.tap(lat + 1);
                fr[0] = fr[0] * mix + d[0] * (1.0 - mix);
                fr[1] = fr[1] * mix + d[1] * (1.0 - mix);
            }
        }
    }

    fn reset(&mut self) {
        if let Some(s) = self.stream.as_mut() {
            s.reset();
        }
        self.dry.reset();
    }
}
