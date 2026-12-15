//! Tests on synthetic media generated with our own `MediaWriter`.
//! Every frame carries its index as a 4x4 grid of black/white cells, which
//! survives lossy coding and scaling, so frame identity is exact.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::frame::VideoFrame;

const GRID: u32 = 4;

pub(crate) fn bits_frame(n: u32, w: u32, h: u32) -> Vec<u8> {
    let mut d = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let cx = x * GRID / w;
            let cy = y * GRID / h;
            let bit = (n >> (cy * GRID + cx)) & 1;
            let v = if bit == 1 { 230 } else { 25 };
            let i = ((y * w + x) * 4) as usize;
            d[i] = v;
            d[i + 1] = v;
            d[i + 2] = v;
            d[i + 3] = 255;
        }
    }
    d
}

pub(crate) fn read_bits(f: &VideoFrame) -> u32 {
    let (w, h) = (f.width, f.height);
    let mut n = 0;
    for cy in 0..GRID {
        for cx in 0..GRID {
            let px = ((cx * 2 + 1) * w / (GRID * 2)).min(w - 1);
            let py = ((cy * 2 + 1) * h / (GRID * 2)).min(h - 1);
            let mut sum = 0u32;
            let mut cnt = 0u32;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let x = (px as i32 + dx).clamp(0, w as i32 - 1) as u32;
                    let y = (py as i32 + dy).clamp(0, h as i32 - 1) as u32;
                    let i = ((y * w + x) * 4) as usize;
                    sum += f.data[i + 1] as u32;
                    cnt += 1;
                }
            }
            if sum / cnt > 128 {
                n |= 1 << (cy * GRID + cx);
            }
        }
    }
    n
}

/// tone bursts: 440 Hz from 1.0 s to 1.5 s and from 3.0 s on; silence elsewhere
fn audio_sample(t: f64) -> f32 {
    if (1.0..1.5).contains(&t) || t >= 3.0 {
        (0.5 * (t * 440.0 * std::f64::consts::TAU).sin()) as f32
    } else {
        0.0
    }
}

struct Gen<'a> {
    format: Option<&'a str>,
    video: VideoEncoderConfig,
    frames: u32,
    /// explicit pts per frame (encoder time base) for VFR
    pts: Option<Vec<i64>>,
    audio: Option<AudioEncoderConfig>,
    /// custom picture instead of the bit grid
    picture: Option<&'a dyn Fn(u32, u32, u32) -> Vec<u8>>,
}

fn generate(path: &Path, g: Gen) -> PathBuf {
    let fps = g.video.fps_num as f64 / g.video.fps_den as f64;
    let (w, h) = (g.video.width, g.video.height);
    let mut wr = MediaWriter::create(path, g.format, Some(g.video.clone()), g.audio.clone()).expect("create writer");
    let rate = wr.audio_sample_rate().unwrap_or(48000) as f64;
    let mut done = 0u64;
    for i in 0..g.frames {
        let pic = match g.picture {
            Some(p) => p(i, w, h),
            None => bits_frame(i, w, h),
        };
        match &g.pts {
            Some(p) => wr.write_rgba_pts(&pic, w, h, p[i as usize]).unwrap(),
            None => wr.write_rgba(&pic, w, h).unwrap(),
        }
        if g.audio.is_some() {
            let until = (((i + 1) as f64 / fps) * rate).round() as u64;
            let s: Vec<f32> = (done..until)
                .flat_map(|k| {
                    let v = audio_sample(k as f64 / rate);
                    [v, v]
                })
                .collect();
            wr.write_audio(&s).unwrap();
            done = until;
        }
    }
    wr.finish().unwrap();
    path.to_path_buf()
}

fn x264(w: u32, h: u32, fps: f64) -> VideoEncoderConfig {
    let mut c = VideoEncoderConfig::new("libx264", w, h, fps).opt("preset", "veryfast").opt("crf", 12);
    c.gop = Some(48);
    c
}

/// tiny deterministic RNG
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn expected_index(t: f64, fps: f64, n: u32) -> u32 {
    let eps = (0.3 / fps).min(0.002);
    (((t.max(0.0) + eps) * fps + 1e-9).floor() as i64).clamp(0, n as i64 - 1) as u32
}

fn mp4_fixture(dir: &Path) -> PathBuf {
    let mut v = x264(640, 360, 30000.0 / 1001.0);
    v.max_b_frames = Some(3);
    generate(
        &dir.join("clip.mp4"),
        Gen { format: None, video: v, frames: 150, pts: None, audio: Some(AudioEncoderConfig::new("aac", 48000, 2, Some(192))), picture: None },
    )
}

#[test]
fn mp4_probe_seek_sequential_hw() {
    let dir = tempfile::tempdir().unwrap();
    let p = mp4_fixture(dir.path());
    let ps = p.to_str().unwrap();
    let fps = 30000.0 / 1001.0;
    let n = 150;

    let i = probe(ps).unwrap();
    assert_eq!((i.width, i.height), (640, 360));
    assert!((i.fps - fps).abs() < 1e-3, "fps {}", i.fps);
    assert!((i.duration - n as f64 / fps).abs() < 0.08, "duration {}", i.duration);
    assert!(i.has_video && i.has_audio);
    assert_eq!(i.video_codec, "h264");
    assert_eq!(i.audio_codec, "aac");
    assert_eq!((i.channels, i.sample_rate), (2, 48000));
    assert_eq!(i.rotation, 0);
    assert_eq!(i.bit_depth, 8);

    // MediaItem probe goes through this backend
    let m = crate::probe(ps).unwrap();
    assert_eq!((m.width, m.height, m.has_audio), (640, 360, true));

    // random seeks (software)
    let mut d = VideoDecoder::open(ps, 0, 0, false).unwrap();
    assert!(!d.is_hw());
    let mut rng = Lcg(7);
    let t0 = Instant::now();
    let seeks = 300;
    for k in 0..seeks {
        let t = match k % 3 {
            0 => rng.next() * (n as f64 / fps + 0.5) - 0.1, // anywhere, incl. before/after
            1 => (rng.next() * n as f64).floor() / fps,     // exact frame starts
            _ => ((rng.next() * n as f64).floor() + 0.5) / fps, // frame middles
        };
        let f = d.frame_at(t).unwrap();
        assert_eq!((f.width, f.height), (640, 360));
        assert_eq!(read_bits(&f), expected_index(t, fps, n), "t {t}");
    }
    let rand_ms = t0.elapsed().as_secs_f64() * 1000.0 / seeks as f64;

    // sequential: frame starts in order, no seeks after the first
    let mut d = VideoDecoder::open(ps, 0, 0, false).unwrap();
    let t0 = Instant::now();
    for k in 0..n {
        let f = d.frame_at_ref(k as f64 / fps).unwrap();
        assert_eq!(read_bits(f), k);
    }
    let seq_ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
    assert_eq!(d.stats.seeks, 0, "sequential access must not seek");
    assert_eq!(d.stats.frames_decoded, n as u64);
    // output faster than source fps (2x) -> repeated frames are not re-converted
    let mut d2 = VideoDecoder::open(ps, 320, 180, false).unwrap();
    let mut delivered = 0;
    d2.decode_range(0.0, 2.0, fps * 2.0, |i, f| {
        assert_eq!(read_bits(f), expected_index(i as f64 / (fps * 2.0), fps, n));
        delivered += 1;
        true
    })
    .unwrap();
    assert_eq!(delivered, (2.0 * fps * 2.0).ceil() as usize);
    assert_eq!(d2.stats.seeks, 0);
    assert!(d2.stats.conversions <= (2.0 * fps).ceil() as u64 + 1);
    println!("640x360 h264 sw: random seek {rand_ms:.2} ms, sequential {seq_ms:.2} ms/frame");

    // past EOF and before start
    let last = d.frame_at(100.0).unwrap();
    assert_eq!(read_bits(&last), n - 1);
    assert_eq!(read_bits(&d.frame_at(-5.0).unwrap()), 0);
    assert_eq!(read_bits(&d.frame_at(f64::NAN).unwrap()), 0);
    assert_eq!(read_bits(&d.frame_at(1e9).unwrap()), n - 1);

    // next_frame iterates all frames in order
    let mut d3 = VideoDecoder::open(ps, 160, 90, false).unwrap();
    let mut k = 0;
    while let Some(f) = d3.next_frame().unwrap() {
        assert_eq!(read_bits(&f), k);
        assert!((f.pts - k as f64 / fps).abs() < 1e-3);
        k += 1;
    }
    assert_eq!(k, n);

    // hardware path agrees with software
    let mut hw = VideoDecoder::open(ps, 0, 0, true).unwrap();
    let mut sw = VideoDecoder::open(ps, 0, 0, false).unwrap();
    let mut rng = Lcg(99);
    for _ in 0..80 {
        let t = rng.next() * n as f64 / fps;
        let a = hw.frame_at(t).unwrap();
        let b = sw.frame_at(t).unwrap();
        assert_eq!(read_bits(&a), read_bits(&b), "t {t}");
        let diff: u64 = a.data.iter().zip(&b.data).map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as u64).sum();
        let mean = diff as f64 / a.data.len() as f64;
        assert!(mean < 2.0, "hw/sw mean diff {mean}");
    }
    println!("hw device: {:?}, hw frames: {}", hw.hw_device(), hw.is_hw());
    if hw.hw_device().is_none() {
        println!("SKIP: no hardware decoder on this machine; compared software with itself");
    }
}

#[test]
fn audio_of_mp4_via_symphonia_has_correct_timing() {
    let dir = tempfile::tempdir().unwrap();
    let p = mp4_fixture(dir.path());
    let ps = p.to_str().unwrap();
    let pool = crate::MediaPool::default();
    let rate = 48000;
    // the burst starts at exactly 1.0 s and stops at 1.5 s
    for (from, edge, rising) in [(0.9, 1.0, true), (1.4, 1.5, false), (2.9, 3.0, true)] {
        let s = pool.audio(ps, from, rate as usize / 5, rate);
        let env: Vec<f32> = s.chunks(2).map(|c| c[0].abs()).collect();
        let win = rate as usize / 1000;
        let pos = if rising {
            env.iter().position(|v| *v > 0.2).expect("burst not found")
        } else {
            (0..env.len() - win).find(|&i| env[i..i + win].iter().all(|v| *v < 0.02)).expect("end not found")
        };
        let t = from + pos as f64 / rate as f64;
        assert!((t - edge).abs() < 0.003, "edge {edge}: found at {t}");
    }
    // tone is a 440 Hz sine of amplitude ~0.5
    let s = pool.audio(ps, 1.1, 4800, rate);
    let peak = s.iter().fold(0f32, |a, b| a.max(b.abs()));
    assert!((peak - 0.5).abs() < 0.08, "peak {peak}");
    // ffmpeg AudioReader agrees
    let mut r = AudioReader::open(ps, rate).unwrap().unwrap();
    let all = r.read(rate as usize * 2).unwrap();
    let pos = all.chunks(2).position(|c| c[0].abs() > 0.2).unwrap();
    assert!((pos as f64 / rate as f64 - 1.0).abs() < 0.003, "AudioReader onset {}", pos as f64 / rate as f64);
}

#[test]
fn vfr_mkv_frames_follow_timestamps() {
    let dir = tempfile::tempdir().unwrap();
    // ms timestamps with irregular gaps (20, 50, 33 ms...)
    let gaps = [20i64, 50, 33, 70, 15, 41];
    let mut pts = vec![0i64];
    for i in 1..60 {
        pts.push(pts[i - 1] + gaps[i % gaps.len()]);
    }
    let mut v = x264(320, 240, 30.0);
    v.time_base = Some((1, 1000));
    v.max_b_frames = Some(0);
    let p = generate(&dir.path().join("vfr.mkv"), Gen { format: None, video: v, frames: 60, pts: Some(pts.clone()), audio: None, picture: None });
    let mut d = VideoDecoder::open(p.to_str().unwrap(), 0, 0, false).unwrap();
    let secs: Vec<f64> = pts.iter().map(|p| *p as f64 / 1000.0).collect();
    let expect = |t: f64| -> u32 { secs.iter().rposition(|s| *s <= t + 1e-6).unwrap_or(0) as u32 };
    // forwards, at timestamps and midpoints
    for i in 0..60 {
        assert_eq!(read_bits(&d.frame_at(secs[i]).unwrap()), i as u32);
        if i + 1 < 60 {
            let mid = (secs[i] + secs[i + 1]) / 2.0;
            assert_eq!(read_bits(&d.frame_at(mid).unwrap()), expect(mid), "mid {mid}");
        }
    }
    // random order
    let mut rng = Lcg(3);
    for _ in 0..100 {
        let t = rng.next() * (secs[59] + 0.2);
        // skip the 2 ms tolerance band just before a timestamp
        if secs.iter().any(|s| (*s - t) > 0.0 && (*s - t) < 0.0025) {
            continue;
        }
        assert_eq!(read_bits(&d.frame_at(t).unwrap()), expect(t), "t {t}");
    }
}

#[test]
fn webm_vp9_opus() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = VideoEncoderConfig::new("libvpx-vp9", 320, 240, 25.0).opt("crf", 20).opt("deadline", "realtime").opt("cpu-used", 8);
    v.bitrate_kbps = Some(0);
    v.gop = Some(25);
    let p = generate(
        &dir.path().join("a.webm"),
        Gen { format: None, video: v, frames: 75, pts: None, audio: Some(AudioEncoderConfig::new("libopus", 48000, 2, Some(96))), picture: None },
    );
    let ps = p.to_str().unwrap();
    let i = probe(ps).unwrap();
    assert_eq!(i.video_codec, "vp9");
    assert_eq!(i.audio_codec, "opus");
    assert!((i.fps - 25.0).abs() < 1e-3);
    assert!((i.duration - 3.0).abs() < 0.1, "dur {}", i.duration);
    let mut d = VideoDecoder::open(ps, 0, 0, true).unwrap();
    let mut rng = Lcg(5);
    for _ in 0..60 {
        let t = rng.next() * 3.2;
        assert_eq!(read_bits(&d.frame_at(t).unwrap()), expected_index(t, 25.0, 75), "t {t}");
    }
}

#[test]
fn odd_size_444_and_10bit_hevc() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = x264(321, 241, 24.0);
    v.pix_fmt = "yuv444p".into();
    let p = generate(&dir.path().join("odd.mkv"), Gen { format: None, video: v, frames: 48, pts: None, audio: None, picture: None });
    let ps = p.to_str().unwrap();
    let i = probe(ps).unwrap();
    assert_eq!((i.width, i.height), (321, 241));
    assert_eq!(i.pix_fmt, "yuv444p");
    for hw in [false, true] {
        let mut d = VideoDecoder::open(ps, 0, 0, hw).unwrap();
        for k in [0u32, 13, 47, 5, 30] {
            let f = d.frame_at(k as f64 / 24.0).unwrap();
            assert_eq!((f.width, f.height), (321, 241));
            assert_eq!(read_bits(&f), k);
        }
        // odd target size
        let mut d = VideoDecoder::open(ps, 99, 77, hw).unwrap();
        let f = d.frame_at(1.0).unwrap();
        assert_eq!((f.width, f.height), (99, 77));
        assert_eq!(read_bits(&f), 24);
    }

    if !encoder_available("libx265") {
        println!("SKIP 10-bit: libx265 unavailable");
        return;
    }
    let mut v = VideoEncoderConfig::new("libx265", 640, 360, 30.0).opt("preset", "ultrafast").opt("crf", 14).opt("x265-params", "log-level=error");
    v.pix_fmt = "yuv420p10le".into();
    v.gop = Some(30);
    let p = generate(&dir.path().join("ten.mkv"), Gen { format: None, video: v, frames: 60, pts: None, audio: None, picture: None });
    let ps = p.to_str().unwrap();
    let i = probe(ps).unwrap();
    assert_eq!(i.video_codec, "hevc");
    assert_eq!(i.bit_depth, 10);
    for hw in [false, true] {
        let mut d = VideoDecoder::open(ps, 0, 0, hw).unwrap();
        let mut rng = Lcg(11);
        for _ in 0..30 {
            let t = rng.next() * 2.0;
            let f = d.frame_at(t).unwrap();
            assert_eq!(read_bits(&f), expected_index(t, 30.0, 60), "hw {hw} t {t}");
            // white cells stay white after 10-bit -> 8-bit conversion
            assert!(f.data.chunks(4).map(|p| p[1]).max().unwrap() > 215);
        }
        println!("hevc 10-bit hw={hw}: device {:?} hw frames {}", d.hw_device(), d.is_hw());
    }
}

#[test]
fn rotation_metadata_is_applied() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = x264(320, 180, 30.0);
    v.rotation = 90;
    // coded picture: red top-left quadrant, green elsewhere
    let pic = |_: u32, w: u32, h: u32| -> Vec<u8> {
        let mut d = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                if x < w / 2 && y < h / 2 {
                    d.extend_from_slice(&[220, 20, 20, 255]);
                } else {
                    d.extend_from_slice(&[20, 200, 20, 255]);
                }
            }
        }
        d
    };
    let p = generate(&dir.path().join("rot.mp4"), Gen { format: None, video: v, frames: 10, pts: None, audio: None, picture: Some(&pic) });
    let ps = p.to_str().unwrap();
    let i = probe(ps).unwrap();
    assert_eq!(i.rotation, 90);
    assert_eq!((i.coded_width, i.coded_height), (320, 180));
    assert_eq!((i.width, i.height), (180, 320));
    let m = crate::probe(ps).unwrap();
    assert_eq!((m.width, m.height, m.rotation), (180, 320, 90));
    for hw in [false, true] {
        let mut d = VideoDecoder::open(ps, 0, 0, hw).unwrap();
        let f = d.frame_at(0.1).unwrap();
        assert_eq!((f.width, f.height), (180, 320));
        let px = |x: u32, y: u32| f.data[((y * f.width + x) * 4) as usize..][..3].to_vec();
        // rotated 90 clockwise: the red quadrant is now top-right
        assert!(px(170, 10)[0] > 150 && px(170, 10)[1] < 80, "top-right {:?}", px(170, 10));
        assert!(px(10, 10)[1] > 150, "top-left {:?}", px(10, 10));
        assert!(px(170, 300)[1] > 150, "bottom-right {:?}", px(170, 300));
    }
}

#[test]
fn pool_preview_and_export_slots_in_parallel() {
    let dir = tempfile::tempdir().unwrap();
    let p = mp4_fixture(dir.path());
    let m = crate::probe(p.to_str().unwrap()).unwrap();
    let pool = Arc::new(crate::MediaPool::new(crate::PoolConfig { frame_cache_bytes: 8 << 20, ..Default::default() }));
    let fps = m.fps;
    let a = {
        let pool = pool.clone();
        let m = m.clone();
        std::thread::spawn(move || {
            for k in 0..150u32 {
                let f = pool.video_frame_seq(&m, k as f64 / fps, None).unwrap();
                assert_eq!(read_bits(&f), k);
            }
        })
    };
    let b = {
        let pool = pool.clone();
        let m = m.clone();
        std::thread::spawn(move || {
            let mut rng = Lcg(1);
            for _ in 0..80 {
                let k = (rng.next() * 150.0) as u32;
                let f = pool.video_frame(&m, (k as f64 + 0.5) / fps, Some((320, 320))).unwrap();
                assert_eq!((f.width, f.height), (320, 180));
                assert_eq!(read_bits(&f), k);
            }
        })
    };
    a.join().unwrap();
    b.join().unwrap();
    // many sizes: decoders stay bounded, frames stay right
    for k in 0..40u32 {
        let f = pool.video_frame(&m, (k as f64 + 0.5) / fps, Some((100 + k * 8, 1000))).unwrap();
        assert_eq!(read_bits(&f), k);
    }
    assert!(pool.open_decoders() <= 24, "{} decoders", pool.open_decoders());
    // offline file -> None, not a panic
    let mut bad = m.clone();
    bad.path = dir.path().join("missing.mp4").to_string_lossy().into();
    assert!(pool.video_frame(&bad, 0.0, None).is_none());
}

#[test]
fn proxy_generation_and_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let p = mp4_fixture(dir.path());
    let dst = dir.path().join("clip.proxy.mp4");
    let last = std::sync::Mutex::new(0f32);
    let cancel = AtomicBool::new(false);
    let t0 = Instant::now();
    make_proxy(p.to_str().unwrap(), dst.to_str().unwrap(), 180, &|f| *last.lock().unwrap() = f, &cancel).unwrap();
    println!("proxy 150 frames in {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
    assert_eq!(*last.lock().unwrap(), 1.0);
    let i = probe(dst.to_str().unwrap()).unwrap();
    assert_eq!((i.width, i.height), (320, 180));
    assert!(i.has_audio && i.audio_codec == "aac");
    assert_eq!(i.video_codec, "h264");
    let src = probe(p.to_str().unwrap()).unwrap();
    assert!((i.duration - src.duration).abs() < 0.1, "{} vs {}", i.duration, src.duration);
    let mut d = VideoDecoder::open(dst.to_str().unwrap(), 0, 0, false).unwrap();
    for k in [0u32, 37, 149, 80] {
        assert_eq!(read_bits(&d.frame_at((k as f64 + 0.5) / src.fps).unwrap()), k);
    }
    // the proxy audio is in sync: burst at 1.0 s
    let mut r = AudioReader::open(dst.to_str().unwrap(), 48000).unwrap().unwrap();
    let s = r.read(96000).unwrap();
    let pos = s.chunks(2).position(|c| c[0].abs() > 0.2).unwrap() as f64 / 48000.0;
    assert!((pos - 1.0).abs() < 0.005, "proxy audio onset {pos}");

    // cancel: stops and leaves nothing behind
    let dst2 = dir.path().join("cancel.mp4");
    let cancel = AtomicBool::new(false);
    let r = make_proxy(
        p.to_str().unwrap(),
        dst2.to_str().unwrap(),
        180,
        &|f| {
            if f > 0.2 {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed)
            }
        },
        &cancel,
    );
    assert!(r.is_err());
    assert!(!dst2.exists());
    assert!(!dir.path().join("cancel.mp4.part").exists());
}

/// Throughput numbers (printed; run with --nocapture). 1080p, 5 s.
#[test]
fn perf_1080p_decode_encode() {
    let dir = tempfile::tempdir().unwrap();
    let (w, h, n) = (1920u32, 1080u32, 150u32);
    let frames: Vec<Vec<u8>> = (0..8).map(|i| bits_frame(i * 1234, w, h)).collect();
    let mut report = String::new();
    let mut files = vec![];
    for (enc, opts) in [
        ("libx264", vec![("preset", "veryfast"), ("crf", "20")]),
        ("h264_nvenc", vec![("preset", "p4"), ("cq", "21"), ("rc", "vbr")]),
        ("libx265", vec![("preset", "ultrafast"), ("crf", "22"), ("x265-params", "log-level=error")]),
        ("hevc_nvenc", vec![("preset", "p4"), ("cq", "23"), ("rc", "vbr")]),
        ("av1_nvenc", vec![("preset", "p4"), ("cq", "30"), ("rc", "vbr")]),
        ("libsvtav1", vec![("preset", "10"), ("crf", "32")]),
    ] {
        if !encoder_available(enc) {
            report += &format!("encode {enc}: unavailable\n");
            continue;
        }
        let mut c = VideoEncoderConfig::new(enc, w, h, 30.0);
        for (k, v) in opts {
            c = c.opt(k, v);
        }
        if enc.contains("nvenc") {
            c.bitrate_kbps = Some(0);
        }
        c.gop = Some(60);
        let path = dir.path().join(format!("{enc}.mp4"));
        let t0 = Instant::now();
        let mut wr = MediaWriter::create(&path, None, Some(c), None).unwrap();
        for i in 0..n {
            wr.write_rgba(&frames[(i % 8) as usize], w, h).unwrap();
        }
        wr.finish().unwrap();
        let fps = n as f64 / t0.elapsed().as_secs_f64();
        report += &format!("encode {enc} 1080p (incl. RGBA->YUV): {fps:.0} fps\n");
        files.push((enc, path));
    }
    for (enc, path) in &files {
        if !(enc.starts_with("libx26") || *enc == "libsvtav1") {
            continue;
        }
        let ps = path.to_str().unwrap();
        for hw in [false, true] {
            let mut d = VideoDecoder::open(ps, 0, 0, hw).unwrap();
            d.frame_at(0.0).unwrap();
            let t0 = Instant::now();
            for i in 1..n {
                d.frame_at_ref(i as f64 / 30.0).unwrap();
            }
            let seq = (n - 1) as f64 / t0.elapsed().as_secs_f64();
            let mut rng = Lcg(2);
            let t0 = Instant::now();
            for _ in 0..30 {
                d.frame_at_ref(rng.next() * 5.0).unwrap();
            }
            let seek = t0.elapsed().as_secs_f64() * 1000.0 / 30.0;
            let mut half = VideoDecoder::open(ps, 960, 540, hw).unwrap();
            let t0 = Instant::now();
            for i in 0..n {
                half.frame_at_ref(i as f64 / 30.0).unwrap();
            }
            let seq_half = n as f64 / t0.elapsed().as_secs_f64();
            report += &format!(
                "decode {} 1080p {} (dev {:?}, hw frames {}): sequential {seq:.0} fps (RGBA 1080p), {seq_half:.0} fps (RGBA 540p), random seek {seek:.1} ms\n",
                enc,
                if hw { "hw" } else { "sw" },
                d.hw_device(),
                d.is_hw()
            );
        }
    }
    println!("{report}");
}
