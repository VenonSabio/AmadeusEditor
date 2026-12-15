//! Timeline mixer: clips -> clip fx -> clip gain/pan/fades -> track fx ->
//! track volume/pan/mute/solo -> master fx -> master volume.
//!
//! Positions are integer sample indices at the render rate, so rendering is
//! exactly block-size invariant. Every effect chain keeps an input cursor: when
//! a request does not continue where the chain stopped (seek, loop, edit that
//! moved a clip) the chain is reset and, if it has latency, primed with the
//! audio before the requested position. Chains with latency (look-ahead
//! limiter, noise reduction, pitch shift) are compensated by reading their
//! input `latency` samples ahead, so effects never shift audio against video.
//!
//! Transitions: an audio clip with `transition_in` of duration `d` crossfades
//! (equal power) from the previous adjacent clip over `[start, start + d)`; the
//! previous clip keeps playing past its out point using its source handles.
//! Without an adjacent previous clip the transition is a fade-in.

use std::collections::HashMap;

use amadeus_core::anim::Anim;
use amadeus_core::model::{Clip, ClipKind, Effect, MediaKind, Project, Sequence, TrackKind};
use amadeus_media::MediaPool;

use crate::dsp::{db_to_lin, equal_power, hash_str, lin_to_db, pan_gains, peak_rms, SincInterp};
use crate::effects::{is_audio_effect, new_processor, AudioProcessor};
use crate::stretch::{SpeedMap, WsolaCore};

/// Nested sequences deeper than this are silent (also breaks reference cycles).
pub const MAX_NEST_DEPTH: usize = 8;
/// Parameter automation is evaluated on a fixed grid (frames), aligned to the
/// timeline so results do not depend on block sizes.
const PARAM_GRID: i64 = 128;
const GC_EVERY: u64 = 256;
const GC_AGE: u64 = 2048;

// ---------------------------------------------------------------- meters

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meter {
    /// dBFS per channel (L, R)
    pub peak_db: [f32; 2],
    pub rms_db: [f32; 2],
}

impl Default for Meter {
    fn default() -> Self {
        Meter { peak_db: [crate::dsp::MIN_DB as f32; 2], rms_db: [crate::dsp::MIN_DB as f32; 2] }
    }
}

impl Meter {
    pub fn from_block(buf: &[f32]) -> Meter {
        let (pk, rms) = peak_rms(buf);
        Meter {
            peak_db: [lin_to_db(pk[0] as f64) as f32, lin_to_db(pk[1] as f64) as f32],
            rms_db: [lin_to_db(rms[0] as f64) as f32, lin_to_db(rms[1] as f64) as f32],
        }
    }
    pub fn peak(&self) -> f32 {
        self.peak_db[0].max(self.peak_db[1])
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackMeter {
    pub track_id: String,
    pub meter: Meter,
}

/// Levels of the last rendered block (post-fader).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeterSnapshot {
    pub tracks: Vec<TrackMeter>,
    pub master: Meter,
}

impl MeterSnapshot {
    pub fn track(&self, id: &str) -> Option<&Meter> {
        self.tracks.iter().find(|t| t.track_id == id).map(|t| &t.meter)
    }
}

// ---------------------------------------------------------------- effect chains

struct FxSlot {
    id: u64,
    kind: u64,
    proc: Box<dyn AudioProcessor>,
}

/// Processors of one owner (clip, track or master), keyed by effect id.
struct Chain {
    slots: Vec<FxSlot>,
    /// next input position expected for continuity (i64::MIN = none)
    cursor: i64,
}

impl Default for Chain {
    fn default() -> Self {
        Chain { slots: vec![], cursor: i64::MIN }
    }
}

fn audio_fx(e: &Effect) -> bool {
    e.enabled && is_audio_effect(&e.kind)
}

impl Chain {
    /// Bring processors in line with the effect list; returns total latency.
    fn sync(&mut self, effects: &[Effect], rate: u32, t: f64) -> usize {
        let mut same = true;
        let mut i = 0;
        for e in effects.iter().filter(|e| audio_fx(e)) {
            match self.slots.get(i) {
                Some(s) if s.id == hash_str(0, &e.id) && s.kind == hash_str(0, &e.kind) => i += 1,
                _ => {
                    same = false;
                    break;
                }
            }
        }
        if i != self.slots.len() {
            same = false;
        }
        if !same {
            let mut old = std::mem::take(&mut self.slots);
            for e in effects.iter().filter(|e| audio_fx(e)) {
                let id = hash_str(0, &e.id);
                let kind = hash_str(0, &e.kind);
                if let Some(p) = old.iter().position(|s| s.id == id && s.kind == kind) {
                    self.slots.push(old.swap_remove(p));
                } else if let Some(proc) = new_processor(&e.kind) {
                    self.slots.push(FxSlot { id, kind, proc });
                }
            }
            self.cursor = i64::MIN;
        }
        let mut lat = 0;
        for (s, e) in self.slots.iter_mut().zip(effects.iter().filter(|e| audio_fx(e))) {
            s.proc.configure(rate, &e.params, t);
            lat += s.proc.latency();
        }
        lat
    }

    fn reset(&mut self) {
        for s in self.slots.iter_mut() {
            s.proc.reset();
        }
        self.cursor = i64::MIN;
    }

    /// Process `buf` whose first frame is at position `pos`; parameters are
    /// evaluated on the PARAM_GRID through `t_of`.
    fn process(&mut self, effects: &[Effect], buf: &mut [f32], pos: i64, rate: u32, t_of: &dyn Fn(i64) -> f64) {
        if self.slots.is_empty() {
            return;
        }
        let frames = buf.len() / 2;
        let mut i = 0usize;
        while i < frames {
            let p = pos + i as i64;
            let cell = p.div_euclid(PARAM_GRID) * PARAM_GRID;
            let end = ((cell + PARAM_GRID - pos) as usize).min(frames);
            let t = t_of(cell);
            let part = &mut buf[i * 2..end * 2];
            for (s, e) in self.slots.iter_mut().zip(effects.iter().filter(|e| audio_fx(e))) {
                s.proc.process(part, rate, &e.params, t);
            }
            i = end;
        }
    }
}

/// Run `input` through `chain` so that the output for positions
/// [j0, j0+n) lines up with the input at the same positions.
#[allow(clippy::too_many_arguments)]
fn run_chain(
    chain: &mut Chain,
    effects: &[Effect],
    rate: u32,
    j0: i64,
    out: &mut [f32],
    prime: &mut Vec<f32>,
    t_of: &dyn Fn(i64) -> f64,
    input: &mut dyn FnMut(i64, &mut [f32]),
) {
    let n = (out.len() / 2) as i64;
    let lat = chain.sync(effects, rate, t_of(j0)) as i64;
    if chain.slots.is_empty() {
        input(j0, out);
        chain.cursor = j0 + n;
        return;
    }
    if chain.cursor != j0 + lat {
        chain.reset();
        if lat > 0 {
            let need = lat as usize * 2;
            if prime.len() < need {
                prime.resize(need, 0.0);
            }
            let pb = &mut prime[..need];
            input(j0, pb);
            chain.process(effects, pb, j0, rate, t_of);
        }
    }
    input(j0 + lat, out);
    chain.process(effects, out, j0 + lat, rate, t_of);
    chain.cursor = j0 + lat + n;
}

// ---------------------------------------------------------------- clip sources

struct Ctx<'a> {
    project: &'a Project,
    pool: &'a MediaPool,
    rate: u32,
}

enum SrcKind<'a> {
    Media { path: String, offset: f64 },
    Nested(&'a Sequence),
}

/// Continuous render of a nested sequence, buffered so the clip can read
/// (slightly overlapping / out-of-order) windows without breaking the nested
/// effect chains.
struct NestedSource {
    engine: Engine,
    buf: Vec<f32>,
    start: i64,
    len: usize,
    seq: u64,
}

impl NestedSource {
    fn new() -> NestedSource {
        NestedSource { engine: Engine::default(), buf: Vec::new(), start: 0, len: 0, seq: 0 }
    }

    fn fetch(&mut self, ctx: &Ctx, seq: &Sequence, s0: i64, frames: usize, dst: &mut [f32], depth: usize) {
        let sh = hash_str(0, &seq.id);
        let end = self.start + self.len as i64;
        let gap_ok = s0 >= self.start && s0 <= end + ctx.rate as i64 / 2;
        if sh != self.seq || !gap_ok {
            self.seq = sh;
            self.start = s0;
            self.len = 0;
            self.buf.clear();
        }
        let want_end = s0 + frames as i64;
        const CHUNK: usize = 2048;
        while self.start + (self.len as i64) < want_end {
            let pos = self.start + self.len as i64;
            let m = ((want_end - pos) as usize).min(CHUNK);
            let off = self.len * 2;
            self.buf.resize(off + m * 2, 0.0);
            self.engine.render_seq(ctx, seq, pos, &mut self.buf[off..off + m * 2], depth + 1, false);
            self.len += m;
        }
        let i0 = ((s0 - self.start) as usize) * 2;
        dst[..frames * 2].copy_from_slice(&self.buf[i0..i0 + frames * 2]);
        // forget audio well before the request (keep a margin for look-back reads)
        let keep = (ctx.rate as i64 / 4).max(8192);
        let drop = (s0 - keep - self.start).max(0) as usize;
        if drop > 0 {
            self.buf.drain(..drop * 2);
            self.start += drop as i64;
            self.len -= drop;
        }
    }
}

struct ClipWsola {
    core: WsolaCore,
    next_k: i64,
    fifo: Vec<f32>,
    fifo_start: i64,
    hop: Vec<f32>,
}

struct SrcState {
    speed: Anim<f64>,
    map: SpeedMap,
    wsola: Option<ClipWsola>,
    nested: Option<Box<NestedSource>>,
    fetch: Vec<f32>,
    sinc: SincInterp,
}

impl SrcState {
    fn new() -> SrcState {
        let a: Anim<f64> = Anim::Const(1.0);
        SrcState { map: SpeedMap::new(&a), speed: a, wsola: None, nested: None, fetch: Vec::new(), sinc: SincInterp::default() }
    }

    fn reset(&mut self) {
        self.wsola = None;
        if let Some(n) = self.nested.as_mut() {
            n.len = 0;
            n.buf.clear();
            n.engine.reset();
        }
    }
}

/// Reads virtual source frames (clip-relative source positions, already
/// reversed for reversed clips).
#[allow(clippy::too_many_arguments)]
fn read_virtual(
    ctx: &Ctx,
    kind: &SrcKind,
    nested: &mut Option<Box<NestedSource>>,
    src_in: i64,
    src_end: i64,
    reverse: bool,
    v0: i64,
    frames: usize,
    dst: &mut [f32],
    depth: usize,
) {
    let dst = &mut dst[..frames * 2];
    let a0 = if reverse { src_end - v0 - frames as i64 } else { src_in + v0 };
    match kind {
        SrcKind::Media { path, offset } => {
            let t0 = a0 as f64 / ctx.rate as f64 + offset;
            let s = ctx.pool.audio(path, t0, frames, ctx.rate);
            dst.copy_from_slice(&s[..frames * 2]);
        }
        SrcKind::Nested(seq) => {
            let ns = nested.get_or_insert_with(|| Box::new(NestedSource::new()));
            if depth + 1 > MAX_NEST_DEPTH {
                dst.iter_mut().for_each(|v| *v = 0.0);
            } else {
                ns.fetch(ctx, seq, a0, frames, dst, depth);
            }
        }
    }
    if reverse {
        let n = frames;
        for i in 0..n / 2 {
            let j = n - 1 - i;
            dst.swap(i * 2, j * 2);
            dst.swap(i * 2 + 1, j * 2 + 1);
        }
    }
}

struct ClipState {
    chain: Chain,
    prime: Vec<f32>,
    src: SrcState,
    gen: u64,
}

/// Render the source of `clip` (after speed/reverse, before clip fx) for
/// timeline positions [a, a+m).
fn render_source(ctx: &Ctx, clip: &Clip, kind: &SrcKind, st: &mut SrcState, a: i64, out: &mut [f32], depth: usize) {
    let rate = ctx.rate;
    let rf = rate as f64;
    let m = out.len() / 2;
    if st.speed != clip.speed {
        st.speed = clip.speed.clone();
        st.map = SpeedMap::new(&clip.speed);
        st.wsola = None;
    }
    let start_f = clip.start * rf;
    let src_in = (clip.source_in * rf).round() as i64;
    let src_end = ((clip.source_in + clip.source_span()) * rf).round() as i64;
    let rev = clip.reverse;

    let (smin, smax) = st.map.min_max_speed();
    if smin.abs() < 1e-9 && smax.abs() < 1e-9 {
        out.iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    let konst = st.map.const_speed();
    if let Some(s) = konst {
        if (s - 1.0).abs() < 1e-9 {
            // direct copy
            let v0 = a + (-start_f).round() as i64;
            read_virtual(ctx, kind, &mut st.nested, src_in, src_end, rev, v0, m, out, depth);
            return;
        }
    }
    if clip.audio.preserve_pitch && smin > 0.0 {
        // ---- WSOLA (pitch preserved)
        let cs = start_f.round() as i64;
        let SrcState { wsola, nested, map, .. } = st;
        let w = wsola.get_or_insert_with(|| {
            let core = WsolaCore::new(rate);
            let hs = core.sz.hs;
            ClipWsola { core, next_k: i64::MIN, fifo: Vec::with_capacity(8192), fifo_start: 0, hop: vec![0.0; hs * 2] }
        });
        let hs = w.core.sz.hs as i64;
        let n = w.core.sz.n as f64;
        let fifo_end = w.fifo_start + (w.fifo.len() / 2) as i64;
        if w.next_k == i64::MIN || a < w.fifo_start || a > fifo_end {
            w.core.reset();
            w.next_k = (a - cs).div_euclid(hs) - 1;
            w.fifo.clear();
            w.fifo_start = cs + w.next_k * hs;
        }
        while w.fifo_start + ((w.fifo.len() / 2) as i64) < a + m as i64 {
            let o = cs + w.next_k * hs;
            let ideal = (map.pos((o as f64 + n * 0.5) / rf - clip.start) * rf - n * 0.5).round() as i64;
            let ClipWsola { core, hop, .. } = w;
            let mut read = |p: i64, f: usize, d: &mut [f32]| read_virtual(ctx, kind, nested, src_in, src_end, rev, p, f, d, depth);
            core.frame(ideal, hop, &mut read);
            w.fifo.extend_from_slice(&w.hop);
            w.next_k += 1;
        }
        let i0 = ((a - w.fifo_start) as usize) * 2;
        out.copy_from_slice(&w.fifo[i0..i0 + m * 2]);
        let drop = (a + m as i64 - w.fifo_start) as usize;
        w.fifo.drain(..drop * 2);
        w.fifo_start += drop as i64;
        if konst.is_none() {
            for (i, fr) in out.chunks_exact_mut(2).enumerate() {
                if map.speed((a + i as i64) as f64 / rf - clip.start).abs() < 1e-3 {
                    fr[0] = 0.0;
                    fr[1] = 0.0;
                }
            }
        }
        return;
    }
    // ---- band-limited resampling (pitch follows speed; ramps, reverse speeds)
    let SrcState { fetch, nested, map, sinc, .. } = st;
    let vpos = |o: f64| map.pos(o / rf - clip.start) * rf;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for i in [0, m.saturating_sub(1)] {
        let v = vpos((a + i as i64) as f64);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    if konst.is_none() {
        // ramps can turn around inside the block: scan coarsely
        let mut i = 0;
        while i < m {
            let v = vpos((a + i as i64) as f64);
            vmin = vmin.min(v);
            vmax = vmax.max(v);
            i += 16;
        }
        let pad = smax.abs().max(smin.abs()) * 16.0;
        vmin -= pad;
        vmax += pad;
    }
    let max_abs = smax.abs().max(smin.abs()).max(1e-9);
    let min_cut = (1.0 / max_abs).min(1.0);
    let rad = SincInterp::radius(min_cut) as i64;
    let lo = vmin.floor() as i64 - rad;
    let hi = vmax.ceil() as i64 + rad + 1;
    let span = (hi - lo).max(1) as usize;
    if span > rate as usize * 120 {
        out.iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    if fetch.len() < span * 2 {
        fetch.resize(span * 2, 0.0);
    }
    read_virtual(ctx, kind, nested, src_in, src_end, rev, lo, span, fetch, depth);
    let fetch = &fetch[..span * 2];
    for (i, fr) in out.chunks_exact_mut(2).enumerate() {
        let lt = (a + i as i64) as f64 / rf - clip.start;
        let s = map.speed(lt);
        if s.abs() < 1e-3 {
            fr[0] = 0.0;
            fr[1] = 0.0;
            continue;
        }
        let v = map.pos(lt) * rf - lo as f64;
        let y = sinc.sample(fetch, v, (1.0 / s.abs()).min(1.0));
        fr[0] = y[0];
        fr[1] = y[1];
    }
}

// ---------------------------------------------------------------- engine

struct TrackState {
    chain: Chain,
    gains: Option<(f64, f64)>,
    gen: u64,
}

#[derive(Default)]
struct Body {
    tracks: HashMap<u64, TrackState>,
    clips: HashMap<u64, ClipState>,
    track_buf: Vec<f32>,
    clip_buf: Vec<f32>,
    prime_track: Vec<f32>,
    meters: Vec<TrackMeter>,
    gen: u64,
}

/// Mixer state for one sequence instance (top level or nested clip).
#[derive(Default)]
struct Engine {
    master: Chain,
    prime_master: Vec<f32>,
    master_gain: Option<f64>,
    master_meter: Meter,
    body: Body,
}

impl Engine {
    fn reset(&mut self) {
        self.master.reset();
        for t in self.body.tracks.values_mut() {
            t.chain.reset();
        }
        for c in self.body.clips.values_mut() {
            c.chain.reset();
            c.src.reset();
        }
    }

    /// Mix `seq` for positions [j0, j0 + out.len()/2) into `out` (overwritten).
    fn render_seq(&mut self, ctx: &Ctx, seq: &Sequence, j0: i64, out: &mut [f32], depth: usize, meters: bool) {
        out.iter_mut().for_each(|v| *v = 0.0);
        if depth > MAX_NEST_DEPTH {
            return;
        }
        let rf = ctx.rate as f64;
        self.body.gen += 1;
        let gen = self.body.gen;
        let t_of = |p: i64| p as f64 / rf;
        let Engine { master, prime_master, body, .. } = self;
        run_chain(master, &seq.master_effects, ctx.rate, j0, out, prime_master, &t_of, &mut |p, buf| {
            body.mix_tracks(ctx, seq, p, buf, depth, meters);
        });
        // master volume (ramped across the block when it changes)
        let g = db_to_lin(seq.master_volume_db);
        let g0 = self.master_gain.unwrap_or(g);
        ramp_gain(out, g0, g);
        self.master_gain = Some(g);
        if meters {
            self.master_meter = Meter::from_block(out);
        }
        if gen % GC_EVERY == 0 {
            self.body.tracks.retain(|_, t| t.gen + GC_AGE > gen);
            self.body.clips.retain(|_, c| c.gen + GC_AGE > gen);
        }
    }
}

fn ramp_gain(buf: &mut [f32], g0: f64, g1: f64) {
    let n = (buf.len() / 2).max(1);
    if (g0 - g1).abs() < 1e-12 {
        if (g1 - 1.0).abs() > 1e-12 {
            let g = g1 as f32;
            buf.iter_mut().for_each(|v| *v *= g);
        }
        return;
    }
    for (i, fr) in buf.chunks_exact_mut(2).enumerate() {
        let g = (g0 + (g1 - g0) * (i + 1) as f64 / n as f64) as f32;
        fr[0] *= g;
        fr[1] *= g;
    }
}

impl Body {
    fn mix_tracks(&mut self, ctx: &Ctx, seq: &Sequence, j0: i64, out: &mut [f32], depth: usize, meters: bool) {
        out.iter_mut().for_each(|v| *v = 0.0);
        let n = out.len() / 2;
        let gen = self.gen;
        let any_solo = seq.tracks.iter().any(|t| t.kind == TrackKind::Audio && t.solo);
        let Body { tracks, clips, track_buf, clip_buf, prime_track, meters: mvec, .. } = self;
        if track_buf.len() < n * 2 {
            track_buf.resize(n * 2, 0.0);
        }
        let mut k = 0usize;
        for track in seq.tracks.iter().filter(|t| t.kind == TrackKind::Audio) {
            let audible = !track.muted && (!any_solo || track.solo);
            let mut meter = Meter::default();
            if audible {
                let th = hash_str(1, &track.id);
                let ts = tracks.entry(th).or_insert_with(|| TrackState { chain: Chain::default(), gains: None, gen });
                ts.gen = gen;
                let tb = &mut track_buf[..n * 2];
                let rf = ctx.rate as f64;
                let t_of = |p: i64| p as f64 / rf;
                run_chain(&mut ts.chain, &track.effects, ctx.rate, j0, tb, prime_track, &t_of, &mut |p, buf| {
                    mix_clips(ctx, track, p, buf, clips, clip_buf, gen, depth);
                });
                let (gl, gr) = pan_gains(track.pan);
                let v = db_to_lin(track.volume_db);
                let (gl, gr) = (gl * v, gr * v);
                let (pl, pr) = ts.gains.unwrap_or((gl, gr));
                ts.gains = Some((gl, gr));
                for (i, fr) in tb.chunks_exact_mut(2).enumerate() {
                    let u = (i + 1) as f64 / n as f64;
                    fr[0] *= (pl + (gl - pl) * u) as f32;
                    fr[1] *= (pr + (gr - pr) * u) as f32;
                }
                for (o, s) in out.iter_mut().zip(tb.iter()) {
                    *o += *s;
                }
                if meters {
                    meter = Meter::from_block(tb);
                }
            }
            if meters {
                if mvec.len() <= k {
                    mvec.push(TrackMeter { track_id: track.id.clone(), meter });
                } else {
                    if mvec[k].track_id != track.id {
                        mvec[k].track_id = track.id.clone();
                    }
                    mvec[k].meter = meter;
                }
            }
            k += 1;
        }
        if meters {
            mvec.truncate(k);
        }
    }
}

/// Duration of the crossfade into `next` when it directly follows `clip`.
fn outgoing_xfade(clip: &Clip, next: Option<&Clip>) -> f64 {
    match next {
        Some(nx) if (nx.start - clip.end()).abs() < 1e-3 => nx.transition_in.as_ref().map(|t| t.duration.max(0.0)).unwrap_or(0.0),
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn mix_clips(
    ctx: &Ctx,
    track: &amadeus_core::model::Track,
    j0: i64,
    out: &mut [f32],
    clips: &mut HashMap<u64, ClipState>,
    clip_buf: &mut Vec<f32>,
    gen: u64,
    depth: usize,
) {
    out.iter_mut().for_each(|v| *v = 0.0);
    let n = out.len() / 2;
    let rf = ctx.rate as f64;
    let t0 = j0 as f64 / rf;
    let t1 = (j0 + n as i64) as f64 / rf;
    let cl = &track.clips;
    // clips whose (extended) range may reach t0
    let first = cl.partition_point(|c| c.end() + 30.0 < t0);
    for ci in first..cl.len() {
        let clip = &cl[ci];
        if clip.start >= t1 {
            break;
        }
        if !clip.enabled || clip.audio.mute {
            continue;
        }
        let ext = outgoing_xfade(clip, cl.get(ci + 1));
        let a = ((clip.start * rf).round() as i64).max(j0);
        let b = (((clip.end() + ext) * rf).round() as i64).min(j0 + n as i64);
        if b <= a {
            continue;
        }
        let kind = match clip_source(ctx, clip) {
            Some(k) => k,
            None => continue,
        };
        let ch = hash_str(2, &clip.id);
        let cs = clips.entry(ch).or_insert_with(|| ClipState { chain: Chain::default(), prime: Vec::new(), src: SrcState::new(), gen });
        cs.gen = gen;
        let m = (b - a) as usize;
        if clip_buf.len() < m * 2 {
            clip_buf.resize(m * 2, 0.0);
        }
        let buf = &mut clip_buf[..m * 2];
        let start = clip.start;
        let t_of = move |p: i64| p as f64 / rf - start;
        let ClipState { chain, prime, src, .. } = cs;
        run_chain(chain, &clip.audio_effects, ctx.rate, a, buf, prime, &t_of, &mut |p, bb| {
            render_source(ctx, clip, &kind, src, p, bb, depth);
        });
        apply_clip_gain(clip, ext, buf, a, rf);
        let off = ((a - j0) as usize) * 2;
        for (o, s) in out[off..off + m * 2].iter_mut().zip(buf.iter()) {
            *o += *s;
        }
    }
}

fn clip_source<'a>(ctx: &Ctx<'a>, clip: &Clip) -> Option<SrcKind<'a>> {
    match clip.kind {
        ClipKind::Media => {
            let m = ctx.project.media.get(clip.media_id.as_ref()?)?;
            if m.kind == MediaKind::Image || !m.has_audio || m.offline {
                return None;
            }
            Some(SrcKind::Media { path: ctx.pool.source_path(m), offset: 0.0 })
        }
        ClipKind::Sequence => {
            let s = ctx.project.sequence(clip.sequence_id.as_ref()?)?;
            Some(SrcKind::Nested(s))
        }
        ClipKind::Multicam => {
            let mc = clip.multicam.as_ref()?;
            let ang = mc.angles.get(mc.audio_angle)?;
            let m = ctx.project.media.get(&ang.media_id)?;
            if !m.has_audio || m.offline {
                return None;
            }
            Some(SrcKind::Media { path: ctx.pool.source_path(m), offset: ang.offset })
        }
        _ => None,
    }
}

/// Clip volume keyframes (dB), constant-power pan, equal-power fades and
/// transition crossfade gains, for positions starting at `a`.
fn apply_clip_gain(clip: &Clip, ext: f64, buf: &mut [f32], a: i64, rf: f64) {
    let ap = &clip.audio;
    let vol_const = if ap.volume_db.is_animated() { None } else { Some(db_to_lin(ap.volume_db.at(0.0))) };
    let pan_const = if ap.pan.is_animated() { None } else { Some(pan_gains(ap.pan.at(0.0))) };
    let dur = clip.duration;
    let tin = clip.transition_in.as_ref().map(|t| t.duration).unwrap_or(0.0);
    for (i, fr) in buf.chunks_exact_mut(2).enumerate() {
        let lt = (a + i as i64) as f64 / rf - clip.start;
        let mut g = match vol_const {
            Some(v) => v,
            None => db_to_lin(ap.volume_db.at(lt)),
        };
        if ap.fade_in > 0.0 && lt < ap.fade_in {
            g *= equal_power(lt / ap.fade_in);
        }
        if tin > 0.0 && lt < tin {
            g *= equal_power(lt / tin);
        }
        if ext > 0.0 {
            if lt >= dur {
                g *= equal_power(1.0 - (lt - dur) / ext);
            }
        } else if ap.fade_out > 0.0 && lt > dur - ap.fade_out {
            g *= equal_power((dur - lt) / ap.fade_out);
        }
        let (pl, pr) = match pan_const {
            Some(p) => p,
            None => pan_gains(ap.pan.at(lt)),
        };
        fr[0] = (fr[0] as f64 * g * pl) as f32;
        fr[1] = (fr[1] as f64 * g * pr) as f32;
    }
}

// ---------------------------------------------------------------- public mixer

/// Stateful timeline mixer. Keep one per consumer (player, exporter, scrub).
pub struct Mixer {
    engine: Engine,
    rate: u32,
    last: Option<(u64, i64)>,
    snapshot: MeterSnapshot,
}

impl Default for Mixer {
    fn default() -> Self {
        Mixer::new()
    }
}

impl Mixer {
    pub fn new() -> Mixer {
        Mixer { engine: Engine::default(), rate: 0, last: None, snapshot: MeterSnapshot::default() }
    }

    /// Clear all effect state (also happens automatically on discontinuities).
    pub fn reset(&mut self) {
        self.engine.reset();
        self.last = None;
    }

    /// Render `frames` stereo frames of sequence `seq_id` starting at timeline
    /// time `t0`, at sample rate `rate`.
    pub fn render(&mut self, project: &Project, seq_id: &str, t0: f64, frames: usize, rate: u32, pool: &MediaPool) -> Vec<f32> {
        let mut out = vec![0.0f32; frames * 2];
        self.render_into(project, seq_id, t0, rate, pool, &mut out);
        out
    }

    /// Like `render`, writing into `out` (stereo interleaved, len = frames*2).
    pub fn render_into(&mut self, project: &Project, seq_id: &str, t0: f64, rate: u32, pool: &MediaPool, out: &mut [f32]) {
        let j0 = (t0 * rate as f64).round() as i64;
        self.render_at(project, seq_id, j0, rate, pool, out);
    }

    /// Render at an exact sample position `j0` (= t0 * rate).
    pub fn render_at(&mut self, project: &Project, seq_id: &str, j0: i64, rate: u32, pool: &MediaPool, out: &mut [f32]) {
        if rate != self.rate {
            self.engine = Engine::default();
            self.rate = rate;
            self.last = None;
        }
        let frames = (out.len() / 2) as i64;
        let Some(seq) = project.sequence(seq_id) else {
            out.iter_mut().for_each(|v| *v = 0.0);
            return;
        };
        let sh = hash_str(0, seq_id);
        if self.last != Some((sh, j0)) && self.last.is_some() {
            // discontinuity: seek, loop or another sequence
            self.engine.reset();
        }
        let ctx = Ctx { project, pool, rate };
        self.engine.render_seq(&ctx, seq, j0, out, 0, true);
        self.last = Some((sh, j0 + frames));
        self.snapshot.master = self.engine.master_meter;
        let src = &self.engine.body.meters;
        if self.snapshot.tracks.len() != src.len() {
            self.snapshot.tracks.clone_from(src);
        } else {
            for (d, s) in self.snapshot.tracks.iter_mut().zip(src.iter()) {
                if d.track_id != s.track_id {
                    d.track_id.clone_from(&s.track_id);
                }
                d.meter = s.meter;
            }
        }
    }

    /// Peak/RMS levels of the last rendered block.
    pub fn meters(&self) -> MeterSnapshot {
        self.snapshot.clone()
    }

    /// Borrowing variant of `meters` (no allocation).
    pub fn meters_ref(&self) -> &MeterSnapshot {
        &self.snapshot
    }
}
