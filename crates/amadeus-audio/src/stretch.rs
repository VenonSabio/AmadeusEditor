//! Time-stretching and resampling.
//!
//! * [`SpeedMap`]: exact closed-form integral of a clip speed curve (speed
//!   ramps), so clip time -> source position is cheap per sample.
//! * [`WsolaCore`]: Waveform-Similarity Overlap-Add. Each synthesis frame is
//!   read near its ideal analysis position, shifted (within ±tolerance) to the
//!   offset that best continues the previous frame, Hann-windowed and
//!   overlap-added at 50 %. Keeps pitch while changing duration.
//! * [`PitchStream`]: streaming pitch shifter = WSOLA stretch by the pitch
//!   ratio followed by band-limited resampling by the same ratio, with fixed
//!   latency.

use amadeus_core::anim::{Anim, Interp};

use crate::dsp::SincInterp;

// ------------------------------------------------------------------ speed map

#[derive(Clone, Debug)]
struct Seg {
    t: f64,
    v: f64,
    i: Interp,
    /// integral of the speed from the first key to this key
    cum: f64,
}

/// Clip speed curve with an exact antiderivative (all key shapes are
/// polynomials of degree <= 3, so the integrals are closed-form).
#[derive(Clone, Debug)]
pub struct SpeedMap {
    keys: Vec<Seg>,
    konst: f64,
    g0: f64,
}

fn shape_integral(i: Interp, u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    match i {
        Interp::Linear => 0.5 * u * u,
        Interp::Hold => 0.0,
        Interp::Ease => u * u * u - 0.5 * u * u * u * u,
        Interp::EaseIn => 0.25 * u * u * u * u,
        Interp::EaseOut => u + ((1.0 - u).powi(4) - 1.0) * 0.25,
    }
}

impl SpeedMap {
    pub fn new(a: &Anim<f64>) -> SpeedMap {
        let kf = a.keys();
        if kf.is_empty() {
            return SpeedMap { keys: vec![], konst: a.at(0.0), g0: 0.0 };
        }
        let mut keys: Vec<Seg> = kf.iter().map(|k| Seg { t: k.t, v: k.v, i: k.i, cum: 0.0 }).collect();
        for n in 1..keys.len() {
            let (a, b) = (&keys[n - 1], &keys[n]);
            let d = b.t - a.t;
            let area = if d > 0.0 { d * a.v + (b.v - a.v) * d * shape_integral(a.i, 1.0) } else { 0.0 };
            keys[n].cum = keys[n - 1].cum + area;
        }
        let mut m = SpeedMap { keys, konst: 0.0, g0: 0.0 };
        m.g0 = m.g(0.0);
        m
    }

    pub fn is_const(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn const_speed(&self) -> Option<f64> {
        if self.keys.is_empty() { Some(self.konst) } else { None }
    }

    /// integral from the first key to t
    fn g(&self, t: f64) -> f64 {
        let k = &self.keys;
        if t <= k[0].t {
            return (t - k[0].t) * k[0].v;
        }
        let last = k.last().unwrap();
        if t >= last.t {
            return last.cum + (t - last.t) * last.v;
        }
        let idx = k.partition_point(|s| s.t <= t) - 1;
        let (a, b) = (&k[idx], &k[idx + 1]);
        let d = b.t - a.t;
        if d <= 0.0 {
            return a.cum;
        }
        let u = (t - a.t) / d;
        a.cum + (t - a.t) * a.v + (b.v - a.v) * d * shape_integral(a.i, u)
    }

    /// Source seconds consumed over clip-local [0, t] (negative t extrapolates).
    #[inline]
    pub fn pos(&self, t: f64) -> f64 {
        if self.keys.is_empty() { self.konst * t } else { self.g(t) - self.g0 }
    }

    /// Instantaneous speed at clip-local t.
    #[inline]
    pub fn speed(&self, t: f64) -> f64 {
        if self.keys.is_empty() {
            return self.konst;
        }
        let k = &self.keys;
        if t <= k[0].t {
            return k[0].v;
        }
        let last = k.last().unwrap();
        if t >= last.t {
            return last.v;
        }
        let idx = k.partition_point(|s| s.t <= t) - 1;
        let (a, b) = (&k[idx], &k[idx + 1]);
        if b.t <= a.t {
            return b.v;
        }
        a.v + (b.v - a.v) * a.i.shape((t - a.t) / (b.t - a.t))
    }

    pub fn min_max_speed(&self) -> (f64, f64) {
        if self.keys.is_empty() {
            return (self.konst, self.konst);
        }
        let lo = self.keys.iter().map(|k| k.v).fold(f64::INFINITY, f64::min);
        let hi = self.keys.iter().map(|k| k.v).fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    }
}

// ------------------------------------------------------------------ WSOLA

/// WSOLA frame/hop/tolerance sizes for a sample rate.
#[derive(Clone, Copy, Debug)]
pub struct WsolaSizes {
    pub n: usize,
    pub hs: usize,
    pub delta: usize,
}

impl WsolaSizes {
    pub fn for_rate(rate: u32) -> WsolaSizes {
        let mut n = (rate as f64 * 0.040).round() as usize;
        n += n % 2;
        let n = n.max(64);
        WsolaSizes { n, hs: n / 2, delta: ((rate as f64 * 0.010).round() as usize).max(8) }
    }
}

/// Frame selection + overlap-add engine. The caller supplies the input via a
/// read callback `read(pos, frames, dst)` (stereo interleaved, positions in
/// input samples), which lets the same code serve random-access clip sources
/// and streaming FIFOs.
pub struct WsolaCore {
    pub sz: WsolaSizes,
    window: Vec<f32>,
    ola: Vec<f32>,
    prev: Option<i64>,
    nat: Vec<f32>,
    cand: Vec<f32>,
    nat_m: Vec<f32>,
    cand_m: Vec<f32>,
}

impl WsolaCore {
    pub fn new(rate: u32) -> WsolaCore {
        let sz = WsolaSizes::for_rate(rate);
        let n = sz.n;
        // periodic Hann: overlaps at n/2 sum exactly to 1
        let window = (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect();
        let span = n + 2 * sz.delta;
        WsolaCore {
            sz,
            window,
            ola: vec![0.0; n * 2],
            prev: None,
            nat: vec![0.0; n * 2],
            cand: vec![0.0; span * 2],
            nat_m: vec![0.0; sz.hs],
            cand_m: vec![0.0; sz.hs + 2 * sz.delta],
        }
    }

    /// Analysis position chosen for the last frame.
    pub fn last(&self) -> Option<i64> {
        self.prev
    }

    pub fn reset(&mut self) {
        self.prev = None;
        for v in self.ola.iter_mut() {
            *v = 0.0;
        }
    }

    /// Add one synthesis frame whose ideal analysis start is `ideal`, writing
    /// `hs` finished stereo frames into `out` (len hs*2).
    pub fn frame(&mut self, ideal: i64, out: &mut [f32], read: &mut dyn FnMut(i64, usize, &mut [f32])) {
        let WsolaSizes { n, hs, delta } = self.sz;
        let chosen = match self.prev {
            None => ideal,
            Some(p) => {
                let natural = p + hs as i64;
                if (natural - ideal).unsigned_abs() as usize <= 1 {
                    natural
                } else {
                    // natural continuation (first hs frames are the overlap region)
                    read(natural, hs, &mut self.nat[..hs * 2]);
                    let base = ideal - delta as i64;
                    let span = hs + 2 * delta;
                    read(base, span, &mut self.cand[..span * 2]);
                    for i in 0..hs {
                        self.nat_m[i] = self.nat[i * 2] + self.nat[i * 2 + 1];
                    }
                    for i in 0..span {
                        self.cand_m[i] = self.cand[i * 2] + self.cand[i * 2 + 1];
                    }
                    base + best_offset(&self.nat_m[..hs], &self.cand_m[..span], 2 * delta) as i64
                }
            }
        };
        read(chosen, n, &mut self.nat[..n * 2]);
        for i in 0..n {
            let w = self.window[i];
            self.ola[i * 2] += self.nat[i * 2] * w;
            self.ola[i * 2 + 1] += self.nat[i * 2 + 1] * w;
        }
        out[..hs * 2].copy_from_slice(&self.ola[..hs * 2]);
        self.ola.copy_within(hs * 2.., 0);
        let tail = (n - hs) * 2;
        for v in self.ola[tail..].iter_mut() {
            *v = 0.0;
        }
        self.prev = Some(chosen);
    }
}

/// Offset in 0..=max_off maximising the normalised cross-correlation of
/// `nat` with `cand[off..off+nat.len()]`. Coarse search on a 4x decimated grid,
/// then a full-resolution refinement around the best coarse candidate.
fn best_offset(nat: &[f32], cand: &[f32], max_off: usize) -> usize {
    let l = nat.len();
    let e_nat: f32 = nat.iter().map(|v| v * v).sum();
    if e_nat < 1e-9 {
        return max_off / 2;
    }
    let score = |off: usize, step: usize| -> f32 {
        let c = &cand[off..off + l];
        let mut xy = 0.0f32;
        let mut yy = 1e-9f32;
        let mut i = 0;
        while i < l {
            xy += nat[i] * c[i];
            yy += c[i] * c[i];
            i += step;
        }
        xy / yy.sqrt()
    };
    let mut best = max_off / 2;
    let mut best_s = f32::NEG_INFINITY;
    let mut off = 0;
    while off <= max_off {
        let s = score(off, 4);
        if s > best_s {
            best_s = s;
            best = off;
        }
        off += 4;
    }
    let lo = best.saturating_sub(4);
    let hi = (best + 4).min(max_off);
    best_s = f32::NEG_INFINITY;
    for off in lo..=hi {
        let s = score(off, 1);
        if s > best_s {
            best_s = s;
            best = off;
        }
    }
    best
}

// ------------------------------------------------------------------ streaming pitch shift

/// Streaming pitch shifter with fixed latency (`latency()` samples).
pub struct PitchStream {
    rate: u32,
    core: WsolaCore,
    /// input FIFO (stereo), `in_base` = absolute index of in_buf[0]
    in_buf: Vec<f32>,
    in_base: i64,
    in_total: i64,
    /// next analysis position (fractional, absolute input samples)
    ana_pos: f64,
    /// stretched FIFO (stereo) + absolute index of its first frame
    st_buf: Vec<f32>,
    st_base: i64,
    st_total: i64,
    /// resampler read position in stretched samples
    rs_pos: f64,
    out_buf: Vec<f32>,
    out_len: usize,
    /// outputs ever produced (incl. the latency pre-fill)
    out_total: i64,
    hop: Vec<f32>,
    sinc: SincInterp,
    latency: usize,
}

impl PitchStream {
    pub fn new(rate: u32) -> PitchStream {
        let core = WsolaCore::new(rate);
        let sz = core.sz;
        // worst case (ratio 0.25) a frame consumes 4 hops of input before it is emitted
        let latency = sz.n + 2 * sz.delta + 5 * sz.hs + SincInterp::radius(0.25) + 16;
        let mut p = PitchStream {
            rate,
            core,
            in_buf: Vec::with_capacity(1 << 16),
            in_base: 0,
            in_total: 0,
            ana_pos: 0.0,
            st_buf: Vec::with_capacity(1 << 16),
            st_base: 0,
            st_total: 0,
            rs_pos: 0.0,
            out_buf: Vec::with_capacity(1 << 16),
            out_len: 0,
            out_total: 0,
            hop: vec![0.0; sz.hs * 2],
            sinc: SincInterp::default(),
            latency,
        };
        p.reset();
        p
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    pub fn latency(&self) -> usize {
        self.latency
    }

    pub fn reset(&mut self) {
        self.core.reset();
        self.in_buf.clear();
        self.in_base = 0;
        self.in_total = 0;
        self.ana_pos = 0.0;
        self.st_buf.clear();
        self.st_base = 0;
        self.st_total = 0;
        self.rs_pos = 0.0;
        self.out_buf.clear();
        self.out_buf.resize(self.latency * 2, 0.0);
        self.out_len = self.latency;
        self.out_total = self.latency as i64;
    }

    /// Process a stereo block in place with pitch ratio `ratio` (2 = +12 st).
    pub fn process(&mut self, buf: &mut [f32], ratio: f64) {
        let ratio = ratio.clamp(0.25, 4.0);
        let n = buf.len() / 2;
        self.in_buf.extend_from_slice(buf);
        self.in_total += n as i64;
        let sz = self.core.sz;
        let target = self.latency as f64;

        // WSOLA frames as soon as input allows; each frame is resampled right
        // away. The drift servo only looks at stream positions, so the output
        // does not depend on how the input is chunked.
        let cutoff = (1.0 / ratio).min(1.0);
        let rad = SincInterp::radius(cutoff) as f64;
        loop {
            let ideal = self.ana_pos.round() as i64;
            let mut need = ideal + (sz.delta + sz.n) as i64;
            if let Some(l) = self.core.last() {
                need = need.max(l + 2 * sz.hs as i64);
            }
            if need > self.in_total {
                break;
            }
            let delay = self.out_total as f64 - self.ana_pos + (self.st_total as f64 - self.rs_pos) / ratio;
            let servo = (1.0 + (delay - target) / target * 0.05).clamp(0.9, 1.1);
            let ha = sz.hs as f64 / ratio * servo;
            let (in_buf, in_base) = (&self.in_buf, self.in_base);
            let mut read = |pos: i64, frames: usize, dst: &mut [f32]| {
                for f in 0..frames {
                    let a = pos + f as i64 - in_base;
                    let (l, r) = if a >= 0 && ((a as usize) * 2 + 1) < in_buf.len() {
                        (in_buf[a as usize * 2], in_buf[a as usize * 2 + 1])
                    } else {
                        (0.0, 0.0)
                    };
                    dst[f * 2] = l;
                    dst[f * 2 + 1] = r;
                }
            };
            self.core.frame(ideal, &mut self.hop, &mut read);
            self.st_buf.extend_from_slice(&self.hop);
            self.st_total += sz.hs as i64;
            self.ana_pos += ha;
            while self.rs_pos + rad + 1.0 < self.st_total as f64 {
                let local = self.rs_pos - self.st_base as f64;
                let s = self.sinc.sample(&self.st_buf, local, cutoff);
                self.out_buf.push(s[0]);
                self.out_buf.push(s[1]);
                self.out_len += 1;
                self.out_total += 1;
                self.rs_pos += ratio;
            }
            // drop consumed input / stretched audio
            let mut keep_from = self.ana_pos.floor() as i64 - sz.delta as i64;
            if let Some(l) = self.core.last() {
                keep_from = keep_from.min(l + sz.hs as i64);
            }
            keep_from -= 4;
            if keep_from > self.in_base {
                let d = ((keep_from - self.in_base) as usize).min(self.in_buf.len() / 2);
                self.in_buf.drain(..d * 2);
                self.in_base += d as i64;
            }
            let keep = (self.rs_pos - rad - 2.0).floor() as i64;
            if keep > self.st_base {
                let d = ((keep - self.st_base) as usize).min(self.st_buf.len() / 2);
                self.st_buf.drain(..d * 2);
                self.st_base += d as i64;
            }
        }

        // 3) emit exactly n frames
        let avail = self.out_len.min(n);
        buf[..avail * 2].copy_from_slice(&self.out_buf[..avail * 2]);
        for v in buf[avail * 2..].iter_mut() {
            *v = 0.0;
        }
        self.out_buf.drain(..avail * 2);
        self.out_len -= avail;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amadeus_core::anim::Interp;

    #[test]
    fn speed_map_matches_integrate() {
        let mut a: Anim<f64> = Anim::Const(1.0);
        a.set_key(0.5, 1.0, Interp::Ease);
        a.set_key(1.5, 3.0, Interp::Linear);
        a.set_key(2.0, 0.5, Interp::EaseOut);
        a.set_key(3.0, 2.0, Interp::Hold);
        a.set_key(3.5, 1.0, Interp::EaseIn);
        a.set_key(4.0, 0.2, Interp::Linear);
        let m = SpeedMap::new(&a);
        for i in 0..50 {
            let t = i as f64 * 0.1;
            assert!((m.pos(t) - a.integrate(t)).abs() < 1e-6, "t {t}: {} vs {}", m.pos(t), a.integrate(t));
            assert!((m.speed(t) - a.at(t)).abs() < 1e-9);
        }
    }

    #[test]
    fn pitch_stream_unity_is_delayed_copy() {
        let rate = 48000;
        let mut p = PitchStream::new(rate);
        let lat = p.latency();
        let n = rate as usize;
        let src: Vec<f32> = (0..n).flat_map(|i| {
            let v = (i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU).sin() * 0.5;
            [v, v]
        }).collect();
        let mut out = src.clone();
        for c in out.chunks_mut(1000) {
            p.process(c, 1.0);
        }
        // after the latency the output follows the (delayed) input closely
        let mut err = 0.0f32;
        for i in lat + 2000..n - 10 {
            err = err.max((out[i * 2] - src[(i - lat) * 2]).abs());
        }
        assert!(err < 0.05, "err {err}");
    }
}
