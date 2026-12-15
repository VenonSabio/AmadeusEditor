//! `MediaPool`: shared decoders + memory-bounded caches.
//!
//! * Frames: LRU bounded by bytes, keyed by (file, source frame, size).
//! * Audio: decoded in 2 s blocks at the requested rate, LRU cached, so
//!   playback, scrubbing and export never load whole files in RAM.
//! * Peaks: computed once in a background thread and cached on disk.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use amadeus_core::model::{MediaItem, MediaKind};
use lru::LruCache;
use parking_lot::Mutex;

use crate::audio::{resample, AudioDecoder};
use crate::frame::VideoFrame;
use crate::image_src;
use crate::waveform::Peaks;

pub const AUDIO_BLOCK_SECS: f64 = 2.0;
/// decoder slot used by the preview / scrubbing
const SLOT_PREVIEW: usize = 0;
/// decoder slot used by sequential readers (export)
const SLOT_SEQUENTIAL: usize = 1;
const AUDIO_PAD_SECS: f64 = 0.01;

#[derive(Clone, Debug)]
pub struct PoolConfig {
    pub frame_cache_bytes: usize,
    pub audio_cache_blocks: usize,
    /// use proxies (when present) instead of originals
    pub use_proxies: bool,
    /// try hardware decoding (FFmpeg backend)
    pub hw_decode: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        PoolConfig { frame_cache_bytes: 1024 * 1024 * 1024, audio_cache_blocks: 512, use_proxies: false, hw_decode: true }
    }
}

type FrameKey = (String, i64, u32, u32);
#[cfg(feature = "ffmpeg")]
type DecoderKey = (String, u32, u32, usize);
#[cfg(feature = "ffmpeg")]
type DecoderSlot = Arc<Mutex<Option<crate::ffmpeg::VideoDecoder>>>;
/// open video decoders kept at most (least recently used ones are closed)
#[cfg(feature = "ffmpeg")]
const MAX_DECODERS: usize = 24;

struct ByteLru {
    map: LruCache<FrameKey, Arc<VideoFrame>>,
    bytes: usize,
    cap: usize,
}

impl ByteLru {
    fn get(&mut self, k: &FrameKey) -> Option<Arc<VideoFrame>> {
        self.map.get(k).cloned()
    }
    fn put(&mut self, k: FrameKey, v: Arc<VideoFrame>) {
        self.bytes += v.bytes();
        if let Some(old) = self.map.put(k, v) {
            self.bytes -= old.bytes();
        }
        while self.bytes > self.cap {
            match self.map.pop_lru() {
                Some((_, v)) => self.bytes -= v.bytes(),
                None => break,
            }
        }
    }
}

pub struct MediaPool {
    pub cfg: Mutex<PoolConfig>,
    frames: Mutex<ByteLru>,
    audio_decoders: Mutex<HashMap<String, Arc<Mutex<Option<AudioDecoder>>>>>,
    audio_blocks: Mutex<LruCache<(String, u32, i64), Arc<Vec<f32>>>>,
    audio_failed: Mutex<HashSet<String>>,
    peaks: Mutex<HashMap<String, Option<Arc<Peaks>>>>,
    /// open decoders by (file, size, slot) with their last-use tick
    #[cfg(feature = "ffmpeg")]
    video_decoders: Mutex<HashMap<DecoderKey, (DecoderSlot, u64)>>,
    #[cfg(feature = "ffmpeg")]
    decoder_tick: std::sync::atomic::AtomicU64,
    video_failed: Mutex<HashSet<String>>,
}

impl Default for MediaPool {
    fn default() -> Self {
        MediaPool::new(PoolConfig::default())
    }
}

fn frame_index(t: f64, fps: f64) -> i64 {
    let fps = if fps > 0.0 { fps } else { 1000.0 };
    (t * fps + 1e-4).floor() as i64
}

impl MediaPool {
    pub fn new(cfg: PoolConfig) -> MediaPool {
        let cap = cfg.frame_cache_bytes;
        let blocks = cfg.audio_cache_blocks.max(8);
        MediaPool {
            cfg: Mutex::new(cfg),
            frames: Mutex::new(ByteLru { map: LruCache::unbounded(), bytes: 0, cap }),
            audio_decoders: Mutex::new(HashMap::new()),
            audio_blocks: Mutex::new(LruCache::new(std::num::NonZeroUsize::new(blocks).unwrap())),
            audio_failed: Mutex::new(HashSet::new()),
            peaks: Mutex::new(HashMap::new()),
            #[cfg(feature = "ffmpeg")]
            video_decoders: Mutex::new(HashMap::new()),
            #[cfg(feature = "ffmpeg")]
            decoder_tick: std::sync::atomic::AtomicU64::new(0),
            video_failed: Mutex::new(HashSet::new()),
        }
    }

    pub fn shared() -> Arc<MediaPool> {
        Arc::new(MediaPool::default())
    }

    /// Path to decode for a media item (proxy if enabled and present).
    pub fn source_path(&self, m: &MediaItem) -> String {
        if self.cfg.lock().use_proxies {
            if let Some(p) = &m.proxy_path {
                if std::path::Path::new(p).exists() {
                    return p.clone();
                }
            }
        }
        m.path.clone()
    }

    pub fn clear_frames(&self) {
        let mut f = self.frames.lock();
        f.map.clear();
        f.bytes = 0;
    }

    /// Number of open video decoders (bounded; least recently used are closed).
    pub fn open_decoders(&self) -> usize {
        #[cfg(feature = "ffmpeg")]
        return self.video_decoders.lock().len();
        #[cfg(not(feature = "ffmpeg"))]
        0
    }

    pub fn frame_cache_bytes(&self) -> usize {
        self.frames.lock().bytes
    }

    /// Forget decoders/caches of a file (after relink or replace).
    pub fn invalidate(&self, path: &str) {
        self.audio_decoders.lock().remove(path);
        self.audio_failed.lock().remove(path);
        self.video_failed.lock().remove(path);
        self.peaks.lock().remove(path);
        let mut f = self.frames.lock();
        let keys: Vec<FrameKey> = f.map.iter().filter(|(k, _)| k.0 == path).map(|(k, _)| k.clone()).collect();
        for k in keys {
            if let Some(v) = f.map.pop(&k) {
                f.bytes -= v.bytes();
            }
        }
        #[cfg(feature = "ffmpeg")]
        self.video_decoders.lock().retain(|k, _| k.0 != path);
    }

    // ------------------------------------------------------------ video

    /// Frame of a media item at source time t, fitted inside `max` (None = full size).
    /// Returns None when the file cannot be decoded (offline/unsupported).
    /// Uses the preview decoder slot (random access, scrubbing).
    pub fn video_frame(&self, m: &MediaItem, t: f64, max: Option<(u32, u32)>) -> Option<Arc<VideoFrame>> {
        self.frame_from_slot(m, t, max, SLOT_PREVIEW)
    }

    /// Same as [`video_frame`](Self::video_frame) but on a separate decoder
    /// slot meant for sequential reads (export, proxies, playback-ahead), so
    /// an export running next to the preview does not make both seek on
    /// every frame. Shares the frame cache.
    pub fn video_frame_seq(&self, m: &MediaItem, t: f64, max: Option<(u32, u32)>) -> Option<Arc<VideoFrame>> {
        self.frame_from_slot(m, t, max, SLOT_SEQUENTIAL)
    }

    fn frame_from_slot(&self, m: &MediaItem, t: f64, max: Option<(u32, u32)>, slot: usize) -> Option<Arc<VideoFrame>> {
        let path = self.source_path(m);
        if self.video_failed.lock().contains(&path) {
            return None;
        }
        match m.kind {
            MediaKind::Image => {
                let key = (path.clone(), 0, max.map(|m| m.0).unwrap_or(0), max.map(|m| m.1).unwrap_or(0));
                if let Some(f) = self.frames.lock().get(&key) {
                    return Some(f);
                }
                match image_src::load_image(&path, max, max) {
                    Ok(f) => {
                        let f = Arc::new(f);
                        self.frames.lock().put(key, f.clone());
                        Some(f)
                    }
                    Err(e) => {
                        log::warn!("image {path}: {e}");
                        self.video_failed.lock().insert(path);
                        None
                    }
                }
            }
            MediaKind::Video => self.decode_video(m, &path, t, max, slot),
            MediaKind::Audio => None,
        }
    }

    #[cfg(feature = "ffmpeg")]
    fn decode_video(&self, m: &MediaItem, path: &str, t: f64, max: Option<(u32, u32)>, slot: usize) -> Option<Arc<VideoFrame>> {
        let (tw, th) = VideoFrame::fit_size(m.width.max(1), m.height.max(1), max);
        let fi = frame_index(t, m.fps);
        let key = (path.to_string(), fi, tw, th);
        if let Some(f) = self.frames.lock().get(&key) {
            return Some(f);
        }
        // one decoder per (file, size, slot). Lock order: map -> (released) -> decoder;
        // the map lock is never held while decoding.
        let dec = {
            let tick = self.decoder_tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut map = self.video_decoders.lock();
            let k = (path.to_string(), tw, th, slot);
            if !map.contains_key(&k) && map.len() >= MAX_DECODERS {
                // close the least recently used decoder (a thread still using it
                // keeps its Arc until it is done)
                if let Some(old) = map.iter().min_by_key(|(_, v)| v.1).map(|(k, _)| k.clone()) {
                    map.remove(&old);
                }
            }
            let e = map.entry(k).or_insert_with(|| (Arc::new(Mutex::new(None)), tick));
            e.1 = tick;
            e.0.clone()
        };
        let mut guard = dec.lock();
        // another thread may have decoded this frame while we waited
        if let Some(f) = self.frames.lock().get(&key) {
            return Some(f);
        }
        if guard.is_none() {
            let hw = self.cfg.lock().hw_decode;
            match crate::ffmpeg::VideoDecoder::open(path, tw, th, hw) {
                Ok(d) => *guard = Some(d),
                Err(e) => {
                    log::warn!("video {path}: {e}");
                    self.video_failed.lock().insert(path.to_string());
                    return None;
                }
            }
        }
        let d = guard.as_mut().unwrap();
        match d.frame_at(t) {
            Ok(f) => {
                let f = Arc::new(f);
                self.frames.lock().put(key, f.clone());
                Some(f)
            }
            Err(e) => {
                log::warn!("decode {path} @ {t}: {e}");
                // drop the decoder: the next request reopens it from a clean state
                *guard = None;
                None
            }
        }
    }

    #[cfg(not(feature = "ffmpeg"))]
    fn decode_video(&self, _m: &MediaItem, _path: &str, _t: f64, _max: Option<(u32, u32)>, _slot: usize) -> Option<Arc<VideoFrame>> {
        let _ = frame_index;
        None
    }

    /// Small frame for the media browser / timeline thumbnails.
    pub fn thumbnail(&self, m: &MediaItem, t: f64, height: u32) -> Option<Arc<VideoFrame>> {
        self.video_frame(m, t, Some((height * 3, height)))
    }

    // ------------------------------------------------------------ audio

    fn audio_block(&self, path: &str, rate: u32, block: i64) -> Arc<Vec<f32>> {
        let key = (path.to_string(), rate, block);
        if let Some(b) = self.audio_blocks.lock().get(&key) {
            return b.clone();
        }
        let frames = (AUDIO_BLOCK_SECS * rate as f64).round() as usize;
        let silent = || Arc::new(vec![0.0f32; frames * 2]);
        if self.audio_failed.lock().contains(path) {
            return silent();
        }
        let dec = {
            let mut map = self.audio_decoders.lock();
            map.entry(path.to_string()).or_insert_with(|| Arc::new(Mutex::new(None))).clone()
        };
        let mut g = dec.lock();
        if g.is_none() {
            match AudioDecoder::open(path) {
                Ok(d) => *g = Some(d),
                Err(e) => {
                    log::warn!("audio {path}: {e}");
                    self.audio_failed.lock().insert(path.to_string());
                    return silent();
                }
            }
        }
        let d = g.as_mut().unwrap();
        let t0 = block as f64 * AUDIO_BLOCK_SECS;
        let t1 = t0 + AUDIO_BLOCK_SECS;
        let src_rate = d.info.sample_rate;
        let pad = if src_rate == rate { 0.0 } else { AUDIO_PAD_SECS };
        let s0 = (t0 - pad).max(0.0);
        let src = d.decode_range(s0, t1 + pad).unwrap_or_default();
        drop(g);
        let out = Arc::new(resample(&src, src_rate, s0, rate, t0, frames));
        self.audio_blocks.lock().put(key, out.clone());
        out
    }

    /// Stereo interleaved samples of a file for source range [t0, t0+frames/rate).
    /// Outside the file -> silence. Never loads the whole file.
    pub fn audio(&self, path: &str, t0: f64, frames: usize, rate: u32) -> Vec<f32> {
        let mut out = vec![0.0f32; frames * 2];
        if frames == 0 {
            return out;
        }
        let bf = (AUDIO_BLOCK_SECS * rate as f64).round() as i64;
        let start = (t0 * rate as f64).round() as i64; // absolute sample index
        let mut i = 0i64;
        while (i as usize) < frames {
            let abs = start + i;
            if abs < 0 {
                i += 1;
                continue;
            }
            let block = abs / bf;
            let off = abs - block * bf;
            let b = self.audio_block(path, rate, block);
            let n = ((bf - off) as usize).min(frames - i as usize);
            let src = &b[(off as usize) * 2..(off as usize + n) * 2];
            out[i as usize * 2..(i as usize + n) * 2].copy_from_slice(src);
            i += n as i64;
        }
        out
    }

    // ------------------------------------------------------------ waveform

    /// Cached peaks, or None while they are being computed in the background.
    pub fn peaks(self: &Arc<Self>, m: &MediaItem) -> Option<Arc<Peaks>> {
        if !m.has_audio {
            return None;
        }
        let path = m.path.clone();
        {
            let mut p = self.peaks.lock();
            if let Some(v) = p.get(&path) {
                return v.clone();
            }
            p.insert(path.clone(), None); // mark as pending
        }
        let me = Arc::clone(self);
        let dur = m.duration;
        std::thread::Builder::new()
            .name("peaks".into())
            .spawn(move || {
                let r = compute_peaks(&path, dur).map(Arc::new);
                me.peaks.lock().insert(path, r);
            })
            .ok();
        None
    }

    /// Blocking peaks computation (tests, AI tools).
    pub fn peaks_blocking(&self, m: &MediaItem) -> Option<Arc<Peaks>> {
        let r = compute_peaks(&m.path, m.duration).map(Arc::new);
        self.peaks.lock().insert(m.path.clone(), r.clone());
        r
    }
}

fn compute_peaks(path: &str, duration: f64) -> Option<Peaks> {
    let key = crate::file_key(path);
    if let Some(p) = Peaks::load(&key) {
        return Some(p);
    }
    let mut d = AudioDecoder::open(path).ok()?;
    let rate = d.info.sample_rate;
    let dur = if duration > 0.0 { duration } else { d.info.duration };
    let mut all = Peaks { per_sec: 0, data: vec![] };
    let chunk = 20.0;
    let mut t = 0.0;
    while t < dur {
        let s = d.decode_range(t, (t + chunk).min(dur)).ok()?;
        let p = Peaks::from_samples(&s, rate);
        all.per_sec = p.per_sec;
        all.data.extend(p.data);
        t += chunk;
    }
    let _ = all.save(&key);
    Some(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_blocks_are_seamless() {
        let dir = tempfile::tempdir().unwrap();
        std::env::set_var("AMADEUS_HOME", dir.path());
        let p = dir.path().join("tone.wav");
        let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(&p, spec).unwrap();
        for i in 0..48000 * 5 {
            let v = ((i as f64 / 48000.0 * 300.0 * std::f64::consts::TAU).sin() * 16000.0) as i16;
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        let pool = Arc::new(MediaPool::default());
        // read across the 2 s block boundary
        let s = pool.audio(p.to_str().unwrap(), 1.9, 9600, 48000);
        for i in 0..9600 {
            let t = 1.9 + i as f64 / 48000.0;
            let e = (t * 300.0 * std::f64::consts::TAU).sin() * 16000.0 / 32768.0;
            assert!((s[i * 2] as f64 - e).abs() < 0.002, "i {i}");
        }
        // resampled read across boundary
        let s = pool.audio(p.to_str().unwrap(), 1.95, 4410, 44100);
        for i in 0..4410 {
            let t = 1.95 + i as f64 / 44100.0;
            let e = (t * 300.0 * std::f64::consts::TAU).sin() * 16000.0 / 32768.0;
            assert!((s[i * 2] as f64 - e).abs() < 0.01, "rs i {i}: {} vs {e}", s[i * 2]);
        }
        let m = crate::probe(p.to_str().unwrap()).unwrap();
        assert!((m.duration - 5.0).abs() < 0.01);
        let pk = pool.peaks_blocking(&m).unwrap();
        let (lo, hi) = pk.range(1.0, 2.0);
        assert!(hi > 0.45 && lo < -0.45);
        // second computation comes from the disk cache
        assert!(Peaks::load(&crate::file_key(p.to_str().unwrap())).is_some());
    }

    #[test]
    fn image_frames() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("img.png");
        let img = image::RgbaImage::from_fn(400, 200, |x, _| image::Rgba([(x % 256) as u8, 0, 0, 255]));
        img.save(&p).unwrap();
        let m = crate::probe(p.to_str().unwrap()).unwrap();
        assert_eq!((m.width, m.height), (400, 200));
        let pool = MediaPool::default();
        let f = pool.video_frame(&m, 0.0, Some((100, 100))).unwrap();
        assert_eq!((f.width, f.height), (100, 50));
        let svg = dir.path().join("a.svg");
        std::fs::write(&svg, r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="20"><rect width="10" height="20" fill="red"/></svg>"#).unwrap();
        let ms = crate::probe(svg.to_str().unwrap()).unwrap();
        let f = pool.video_frame(&ms, 0.0, Some((400, 400))).unwrap();
        assert_eq!((f.width, f.height), (200, 400));
        assert_eq!(&f.data[0..4], &[255, 0, 0, 255]);
    }
}
