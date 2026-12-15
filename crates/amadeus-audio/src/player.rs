//! Real-time playback.
//!
//! ```text
//!  UI thread ──commands──▶ feeder thread ──render (Mixer)──▶ rtrb ring ──▶ device callback (cpal/WASAPI)
//!                                  │                                          │
//!                                  └── segment map (stream frame -> timeline)  └── frames played + timestamps
//! ```
//!
//! The device callback only pops samples from a lock-free SPSC ring and
//! updates atomics; it never locks or allocates. The feeder renders ~150 ms
//! ahead from an `Arc<Project>` snapshot that can be swapped at any time
//! without breaking effect continuity (the Mixer keeps state by ids).
//!
//! `position()` is the audio clock: frames actually handed to the device,
//! interpolated with the system clock between callbacks and compensated by the
//! device latency reported in the callback timestamps, mapped back to timeline
//! time through the segment map (so shuttle speeds and loops are exact). Video
//! should follow it. Without an output device a "silent clock" thread consumes
//! the ring at the nominal rate from the system timer, so everything else
//! behaves the same.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use amadeus_core::model::Project;
use amadeus_media::MediaPool;
use anyhow::Result;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;

use crate::dsp::hermite;
use crate::mixer::{MeterSnapshot, Mixer};

/// How far ahead of the device the feeder renders.
pub const LOOKAHEAD_SECS: f64 = 0.150;
const BLOCK: usize = 512;
const SILENT_RATE: u32 = 48000;

#[derive(Clone, Debug)]
struct Segment {
    /// stream frame index of the first frame
    f0: u64,
    frames: u64,
    /// timeline time at f0
    t0: f64,
    /// timeline seconds per output second
    speed: f64,
}

struct Control {
    project: Option<Arc<Project>>,
    seq_id: String,
    playing: bool,
    speed: f64,
    looping: Option<(f64, f64)>,
    /// restart rendering here (flushes buffered audio)
    restart: Option<f64>,
}

#[derive(Default)]
struct Timeline {
    segs: VecDeque<Segment>,
    playing: bool,
    paused_t: f64,
    meters: VecDeque<(u64, MeterSnapshot)>,
}

struct Shared {
    rate: u32,
    epoch: Instant,
    ctl: Mutex<Control>,
    ctl_version: AtomicU64,
    timeline: Mutex<Timeline>,
    /// frames popped from the ring by the device (incl. flushed ones)
    consumed: AtomicU64,
    /// value of `consumed` at the start of the last callback
    cb_base: AtomicU64,
    /// ns since `epoch` when the first frame of the last callback is heard
    cb_when: AtomicU64,
    flush_req: AtomicU64,
    flush_ack: AtomicU64,
    volume: AtomicU32,
    shutdown: AtomicBool,
}

impl Shared {
    fn now_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    /// Stream frame index being heard right now (fractional).
    fn audible_frame(&self) -> f64 {
        let base = self.cb_base.load(Ordering::Acquire) as f64;
        let when = self.cb_when.load(Ordering::Acquire) as f64;
        let now = self.now_ns() as f64;
        let consumed = self.consumed.load(Ordering::Acquire) as f64;
        (base + (now - when) * 1e-9 * self.rate as f64).clamp(0.0, consumed)
    }
}

/// Consumer side shared by the cpal callback and the silent clock.
struct Sink {
    cons: rtrb::Consumer<f32>,
    seen_flush: u64,
}

impl Sink {
    /// Pop up to `frames` stereo frames into `dst` (interleaved stereo).
    /// Returns frames written. Handles flush requests first.
    #[inline]
    fn pull(&mut self, sh: &Shared, dst: &mut [f32], frames: usize, latency_ns: u64) -> usize {
        let req = sh.flush_req.load(Ordering::Acquire);
        if req != self.seen_flush {
            let k = self.cons.slots();
            if let Ok(c) = self.cons.read_chunk(k) {
                c.commit_all();
            }
            sh.consumed.fetch_add((k / 2) as u64, Ordering::AcqRel);
            self.seen_flush = req;
            sh.flush_ack.store(req, Ordering::Release);
        }
        let base = sh.consumed.load(Ordering::Acquire);
        sh.cb_when.store(sh.now_ns() + latency_ns, Ordering::Release);
        sh.cb_base.store(base, Ordering::Release);
        let avail = (self.cons.slots() / 2).min(frames);
        if avail > 0 {
            if let Ok(c) = self.cons.read_chunk(avail * 2) {
                let (a, b) = c.as_slices();
                dst[..a.len()].copy_from_slice(a);
                dst[a.len()..a.len() + b.len()].copy_from_slice(b);
                c.commit_all();
            }
            sh.consumed.fetch_add(avail as u64, Ordering::AcqRel);
        }
        avail
    }
}

/// Real-time audio player (see module docs).
pub struct Player {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    device_name: Option<String>,
}

impl Player {
    /// Open the default output device (WASAPI on Windows). Falls back to a
    /// silent system-timer clock when no device can be opened.
    pub fn new(pool: Arc<MediaPool>) -> Result<Player> {
        Self::start(pool, true)
    }

    /// Player that never opens a device (silent clock). Useful for tests,
    /// headless previews and machines without audio hardware.
    pub fn new_silent(pool: Arc<MediaPool>) -> Result<Player> {
        Self::start(pool, false)
    }

    fn start(pool: Arc<MediaPool>, use_device: bool) -> Result<Player> {
        // the ring is created once the rate is known; device thread reports it
        let (init_tx, init_rx) = std::sync::mpsc::channel::<(Option<String>, u32)>();
        let (cons_tx, cons_rx) = std::sync::mpsc::channel::<(rtrb::Consumer<f32>, Arc<Shared>)>();
        let dev_thread = std::thread::Builder::new().name("audio-device".into()).spawn(move || {
            device_thread(use_device, init_tx, cons_rx);
        })?;
        let (device_name, rate) = init_rx.recv().unwrap_or((None, SILENT_RATE));
        let shared = Arc::new(Shared {
            rate,
            epoch: Instant::now(),
            ctl: Mutex::new(Control { project: None, seq_id: String::new(), playing: false, speed: 1.0, looping: None, restart: None }),
            ctl_version: AtomicU64::new(0),
            timeline: Mutex::new(Timeline::default()),
            consumed: AtomicU64::new(0),
            cb_base: AtomicU64::new(0),
            cb_when: AtomicU64::new(0),
            flush_req: AtomicU64::new(0),
            flush_ack: AtomicU64::new(0),
            volume: AtomicU32::new(1.0f32.to_bits()),
            shutdown: AtomicBool::new(false),
        });
        let cap = ((rate as f64 * 0.5) as usize).max(BLOCK * 8) * 2;
        let (prod, cons) = rtrb::RingBuffer::<f32>::new(cap);
        let _ = cons_tx.send((cons, shared.clone()));
        let sh = shared.clone();
        let feeder = std::thread::Builder::new().name("audio-feeder".into()).spawn(move || feeder_thread(sh, prod, pool))?;
        Ok(Player { shared, threads: vec![dev_thread, feeder], device_name })
    }

    /// Output sample rate (device rate, or 48 kHz for the silent clock).
    pub fn sample_rate(&self) -> u32 {
        self.shared.rate
    }

    pub fn output_device_name(&self) -> Option<String> {
        self.device_name.clone()
    }

    /// Swap the project snapshot (cheap; no glitch, effect state is kept).
    pub fn set_project(&self, project: Arc<Project>, seq_id: &str) {
        let mut c = self.shared.ctl.lock();
        c.project = Some(project);
        if c.seq_id != seq_id {
            c.seq_id = seq_id.to_string();
        }
        drop(c);
        self.bump();
    }

    fn bump(&self) {
        self.shared.ctl_version.fetch_add(1, Ordering::AcqRel);
    }

    pub fn play_from(&self, t: f64) {
        {
            let mut tl = self.shared.timeline.lock();
            tl.paused_t = t;
            tl.playing = true;
            tl.segs.clear();
        }
        let mut c = self.shared.ctl.lock();
        c.playing = true;
        c.restart = Some(t);
        drop(c);
        self.bump();
    }

    /// Resume from the current position.
    pub fn play(&self) {
        self.play_from(self.position());
    }

    pub fn pause(&self) {
        let p = self.position();
        {
            let mut tl = self.shared.timeline.lock();
            tl.playing = false;
            tl.paused_t = p;
        }
        let mut c = self.shared.ctl.lock();
        c.playing = false;
        c.restart = Some(p);
        drop(c);
        self.bump();
    }

    pub fn seek(&self, t: f64) {
        let playing = {
            let mut tl = self.shared.timeline.lock();
            tl.paused_t = t;
            if tl.playing {
                tl.segs.clear();
            }
            tl.playing
        };
        let mut c = self.shared.ctl.lock();
        c.restart = Some(t);
        c.playing = playing;
        drop(c);
        self.bump();
    }

    pub fn is_playing(&self) -> bool {
        self.shared.timeline.lock().playing
    }

    /// Shuttle speed for J/K/L: -4..4, negative plays backwards, 0 holds.
    pub fn set_rate(&self, speed: f64) {
        let speed = speed.clamp(-4.0, 4.0);
        if (self.shared.ctl.lock().speed - speed).abs() < 1e-12 {
            return;
        }
        let p = self.position();
        {
            let mut tl = self.shared.timeline.lock();
            tl.paused_t = p;
            if tl.playing {
                tl.segs.clear();
            }
        }
        let mut c = self.shared.ctl.lock();
        c.speed = speed;
        c.restart = Some(p);
        drop(c);
        self.bump();
    }

    pub fn rate(&self) -> f64 {
        self.shared.ctl.lock().speed
    }

    /// Loop playback over [a, b) (timeline seconds), or None.
    pub fn set_loop(&self, range: Option<(f64, f64)>) {
        let range = range.filter(|(a, b)| b > a);
        self.shared.ctl.lock().looping = range;
        self.bump();
    }

    /// Output gain (linear, 0..2), applied in the device callback.
    pub fn set_volume(&self, v: f32) {
        self.shared.volume.store(v.clamp(0.0, 4.0).to_bits(), Ordering::Release);
    }

    /// Audio clock (timeline seconds) of what is being heard now.
    pub fn position(&self) -> f64 {
        let tl = self.shared.timeline.lock();
        if !tl.playing || tl.segs.is_empty() {
            return tl.paused_t;
        }
        let f = self.shared.audible_frame();
        let rate = self.shared.rate as f64;
        let first = tl.segs.front().unwrap();
        if f <= first.f0 as f64 {
            return first.t0;
        }
        let seg = tl.segs.iter().rev().find(|s| (s.f0 as f64) <= f).unwrap_or(first);
        let df = (f - seg.f0 as f64).min(seg.frames as f64);
        seg.t0 + df * seg.speed / rate
    }

    /// Meters of the block being heard now.
    pub fn meters(&self) -> MeterSnapshot {
        let f = self.shared.audible_frame() as u64;
        let tl = self.shared.timeline.lock();
        if !tl.playing {
            return MeterSnapshot::default();
        }
        tl.meters.iter().rev().find(|(end, _)| *end <= f + BLOCK as u64).or(tl.meters.front()).map(|m| m.1.clone()).unwrap_or_default()
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for t in self.threads.drain(..) {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

// ---------------------------------------------------------------- device thread

fn device_thread(
    use_device: bool,
    init: std::sync::mpsc::Sender<(Option<String>, u32)>,
    cons_rx: std::sync::mpsc::Receiver<(rtrb::Consumer<f32>, Arc<Shared>)>,
) {
    let opened = if use_device { open_device() } else { None };
    match opened {
        Some((device, config, name)) => {
            let rate = config.sample_rate().0;
            let _ = init.send((Some(name), rate));
            let Ok((cons, sh)) = cons_rx.recv() else { return };
            let sink = Sink { cons, seen_flush: 0 };
            match build_stream(&device, &config, sink, sh.clone()) {
                Ok(stream) => {
                    if let Err(e) = stream.play() {
                        log::warn!("audio: play failed: {e}");
                    }
                    while !sh.shutdown.load(Ordering::Acquire) {
                        std::thread::park_timeout(Duration::from_millis(50));
                    }
                    drop(stream);
                }
                Err((e, sink)) => {
                    log::warn!("audio: cannot build output stream ({e}); using silent clock");
                    silent_clock(sink, sh);
                }
            }
        }
        None => {
            let _ = init.send((None, SILENT_RATE));
            let Ok((cons, sh)) = cons_rx.recv() else { return };
            silent_clock(Sink { cons, seen_flush: 0 }, sh);
        }
    }
}

fn open_device() -> Option<(cpal::Device, cpal::SupportedStreamConfig, String)> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let config = device.default_output_config().ok()?;
    let name = device.name().unwrap_or_else(|_| "Saída padrão".into());
    Some((device, config, name))
}

fn build_stream(
    device: &cpal::Device,
    config: &cpal::SupportedStreamConfig,
    sink: Sink,
    sh: Arc<Shared>,
) -> std::result::Result<cpal::Stream, (String, Sink)> {
    use cpal::SampleFormat as F;
    let cfg: cpal::StreamConfig = config.config();
    match config.sample_format() {
        F::F32 => typed_stream::<f32>(device, &cfg, sink, sh),
        F::F64 => typed_stream::<f64>(device, &cfg, sink, sh),
        F::I16 => typed_stream::<i16>(device, &cfg, sink, sh),
        F::U16 => typed_stream::<u16>(device, &cfg, sink, sh),
        F::I32 => typed_stream::<i32>(device, &cfg, sink, sh),
        F::U8 => typed_stream::<u8>(device, &cfg, sink, sh),
        other => Err((format!("formato de amostra não suportado: {other:?}"), sink)),
    }
}

fn typed_stream<T>(device: &cpal::Device, cfg: &cpal::StreamConfig, sink: Sink, sh: Arc<Shared>) -> std::result::Result<cpal::Stream, (String, Sink)>
where
    T: cpal::SizedSample + cpal::FromSample<f32> + 'static,
{
    let channels = cfg.channels.max(1) as usize;
    let sink = Arc::new(Mutex::new(sink));
    let cb_sink = sink.clone();
    let mut tmp = vec![0.0f32; 16384 * 2];
    let res = device.build_output_stream(
        cfg,
        move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
            let frames = data.len() / channels;
            if tmp.len() < frames * 2 {
                // only if the device suddenly asks for a huge buffer
                tmp.resize(frames * 2, 0.0);
            }
            let ts = info.timestamp();
            let lat = ts.playback.duration_since(&ts.callback).map(|d| d.as_nanos() as u64).unwrap_or(0);
            // the callback is the only user of the sink after start: never contended
            let mut s = match cb_sink.try_lock() {
                Some(s) => s,
                None => {
                    data.iter_mut().for_each(|v| *v = T::from_sample(0.0f32));
                    return;
                }
            };
            let got = s.pull(&sh, &mut tmp, frames, lat);
            drop(s);
            let vol = f32::from_bits(sh.volume.load(Ordering::Relaxed));
            for (i, fr) in data.chunks_exact_mut(channels).enumerate() {
                let (l, r) = if i < got { (tmp[i * 2] * vol, tmp[i * 2 + 1] * vol) } else { (0.0, 0.0) };
                if channels == 1 {
                    fr[0] = T::from_sample(0.5 * (l + r));
                } else {
                    fr[0] = T::from_sample(l);
                    fr[1] = T::from_sample(r);
                    for v in fr[2..].iter_mut() {
                        *v = T::from_sample(0.0f32);
                    }
                }
            }
        },
        |e| log::warn!("audio stream error: {e}"),
        None,
    );
    match res {
        Ok(s) => Ok(s),
        Err(e) => {
            let sink = match Arc::try_unwrap(sink) {
                Ok(m) => m.into_inner(),
                Err(_) => return Err((e.to_string(), Sink { cons: rtrb::RingBuffer::new(2).1, seen_flush: 0 })),
            };
            Err((e.to_string(), sink))
        }
    }
}

/// Consumes the ring at the nominal rate from the system timer.
fn silent_clock(mut sink: Sink, sh: Arc<Shared>) {
    let mut tmp = vec![0.0f32; 16384 * 2];
    let mut last = Instant::now();
    let mut carry = 0.0f64;
    while !sh.shutdown.load(Ordering::Acquire) {
        std::thread::park_timeout(Duration::from_millis(5));
        let now = Instant::now();
        carry += now.duration_since(last).as_secs_f64() * sh.rate as f64;
        last = now;
        let want = (carry.floor() as usize).min(16384);
        carry -= want as f64;
        // a stalled feeder stalls the clock, exactly like a device underrun
        sink.pull(&sh, &mut tmp, want, 0);
    }
}

// ---------------------------------------------------------------- feeder

struct FeedState {
    project: Option<Arc<Project>>,
    seq_id: String,
    playing: bool,
    speed: f64,
    looping: Option<(f64, f64)>,
    /// next timeline time to render
    t: f64,
    pushed: u64,
}

fn feeder_thread(sh: Arc<Shared>, mut prod: rtrb::Producer<f32>, pool: Arc<MediaPool>) {
    let rate = sh.rate;
    let rf = rate as f64;
    let mut mixer = Mixer::new();
    let mut st = FeedState { project: None, seq_id: String::new(), playing: false, speed: 1.0, looping: None, t: 0.0, pushed: 0 };
    let mut seen_version = u64::MAX;
    let mut out = vec![0.0f32; BLOCK * 2];
    let mut work = vec![0.0f32; (BLOCK * 5 + 16) * 2];
    let target = (LOOKAHEAD_SECS * rf) as u64;
    while !sh.shutdown.load(Ordering::Acquire) {
        let v = sh.ctl_version.load(Ordering::Acquire);
        if v != seen_version {
            seen_version = v;
            let restart = {
                let mut c = sh.ctl.lock();
                st.project = c.project.clone();
                if st.seq_id != c.seq_id {
                    st.seq_id.clone_from(&c.seq_id);
                }
                st.playing = c.playing;
                st.speed = c.speed;
                st.looping = c.looping;
                c.restart.take()
            };
            if let Some(t) = restart {
                flush(&sh);
                st.t = t;
                st.pushed = sh.consumed.load(Ordering::Acquire);
                let mut tl = sh.timeline.lock();
                tl.segs.clear();
                tl.meters.clear();
            }
        }
        let Some(project) = st.project.clone() else {
            std::thread::park_timeout(Duration::from_millis(5));
            continue;
        };
        let consumed = sh.consumed.load(Ordering::Acquire);
        let buffered = st.pushed.saturating_sub(consumed);
        if !st.playing || st.speed == 0.0 || buffered >= target || prod.slots() < BLOCK * 2 {
            std::thread::park_timeout(Duration::from_millis(3));
            continue;
        }
        // ---- render one block (loops wrap at block granularity, exactly at the edge)
        let mut n = BLOCK;
        let speed = st.speed;
        if let Some((a, b)) = st.looping {
            if speed > 0.0 {
                if st.t >= b - 0.5 / rf {
                    st.t = a;
                }
                if st.t < b {
                    n = n.min((((b - st.t) * rf / speed).round() as usize).max(1));
                }
            } else {
                if st.t <= a + 0.5 / rf {
                    st.t = b;
                }
                if st.t > a {
                    n = n.min((((st.t - a) * rf / -speed).round() as usize).max(1));
                }
            }
        }
        let t_start = st.t;
        let block = &mut out[..n * 2];
        if (speed - 1.0).abs() < 1e-12 {
            mixer.render_into(&project, &st.seq_id, st.t, rate, &pool, block);
        } else {
            render_shuttle(&mut mixer, &project, &st.seq_id, st.t, speed, rate, &pool, block, &mut work);
        }
        st.t += n as f64 * speed / rf;
        // ---- push + bookkeeping
        if let Ok(mut chunk) = prod.write_chunk(n * 2) {
            let (a, b) = chunk.as_mut_slices();
            let k = a.len();
            a.copy_from_slice(&block[..k]);
            b.copy_from_slice(&block[k..k + b.len()]);
            chunk.commit_all();
        }
        let f0 = st.pushed;
        st.pushed += n as u64;
        let mut tl = sh.timeline.lock();
        let merged = match tl.segs.back_mut() {
            Some(s) if s.f0 + s.frames == f0 && (s.speed - speed).abs() < 1e-12 && (s.t0 + s.frames as f64 * s.speed / rf - t_start).abs() < 0.5 / rf => {
                s.frames += n as u64;
                true
            }
            _ => false,
        };
        if !merged {
            tl.segs.push_back(Segment { f0, frames: n as u64, t0: t_start, speed });
        }
        while tl.segs.len() > 2 && tl.segs[1].f0 + (rf as u64) * 2 < consumed {
            tl.segs.pop_front();
        }
        tl.meters.push_back((st.pushed, mixer.meters()));
        while tl.meters.len() > 64 {
            tl.meters.pop_front();
        }
    }
}

/// Ask the device side to drop everything buffered and wait for it.
fn flush(sh: &Shared) {
    let req = sh.flush_req.fetch_add(1, Ordering::AcqRel) + 1;
    let t0 = Instant::now();
    while sh.flush_ack.load(Ordering::Acquire) < req && t0.elapsed() < Duration::from_millis(250) {
        std::thread::sleep(Duration::from_micros(500));
    }
}

/// Render `out.len()/2` frames at shuttle `speed` (tape-style: pitch follows).
#[allow(clippy::too_many_arguments)]
fn render_shuttle(mixer: &mut Mixer, project: &Project, seq: &str, t: f64, speed: f64, rate: u32, pool: &MediaPool, out: &mut [f32], work: &mut Vec<f32>) {
    let n = out.len() / 2;
    let rf = rate as f64;
    let span = (n as f64 * speed.abs()).ceil() as usize;
    let m = span + 4;
    if work.len() < m * 2 {
        work.resize(m * 2, 0.0);
    }
    let w = &mut work[..m * 2];
    // chunk covers [t - 1 frame, ...) forward, or ends at t + 1 frame backwards
    let start = if speed > 0.0 { t - 1.0 / rf } else { t - (span as f64 + 2.0) / rf };
    mixer.render_into(project, seq, start, rate, pool, w);
    if speed < 0.0 {
        let k = m;
        for i in 0..k / 2 {
            let j = k - 1 - i;
            w.swap(i * 2, j * 2);
            w.swap(i * 2 + 1, j * 2 + 1);
        }
    }
    let s = speed.abs();
    let at = |i: isize, ch: usize| -> f32 {
        let i = i.clamp(0, m as isize - 1) as usize;
        w[i * 2 + ch]
    };
    for i in 0..n {
        let p = 1.0 + i as f64 * s;
        let k = p.floor() as isize;
        let f = (p - k as f64) as f32;
        for ch in 0..2 {
            out[i * 2 + ch] = hermite(at(k - 1, ch), at(k, ch), at(k + 1, ch), at(k + 2, ch), f);
        }
    }
}
