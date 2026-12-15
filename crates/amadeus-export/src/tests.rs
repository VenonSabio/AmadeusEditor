//! Export tests with synthetic sources: every frame shows its index as a
//! 4x4 grid of black/white cells; the audio is a 440 Hz burst from 1.0 s.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::*;

const GRID: u32 = 4;

fn bits_frame(n: u32, w: u32, h: u32) -> Vec<u8> {
    let mut d = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let bit = (n >> ((y * GRID / h) * GRID + x * GRID / w)) & 1;
            let v = if bit == 1 { 230 } else { 25 };
            let i = ((y * w + x) * 4) as usize;
            d[i..i + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    d
}

fn read_bits(data: &[u8], w: u32, h: u32) -> u32 {
    let mut n = 0;
    for cy in 0..GRID {
        for cx in 0..GRID {
            let px = (cx * 2 + 1) * w / (GRID * 2);
            let py = (cy * 2 + 1) * h / (GRID * 2);
            let i = ((py * w + px) * 4) as usize;
            if data[i + 1] > 128 {
                n |= 1 << (cy * GRID + cx);
            }
        }
    }
    n
}

struct Bits {
    w: u32,
    h: u32,
    fps: f64,
    calls: Arc<AtomicU64>,
    delay: Option<Duration>,
    log: Option<(Arc<Mutex<Vec<String>>>, String)>,
}

impl Bits {
    fn new(w: u32, h: u32, fps: f64) -> Bits {
        Bits { w, h, fps, calls: Arc::new(AtomicU64::new(0)), delay: None, log: None }
    }
}

impl FrameSource for Bits {
    fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }
    fn frame(&mut self, t: f64) -> Vec<u8> {
        if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
            if let Some((log, name)) = &self.log {
                log.lock().push(name.clone());
            }
        }
        if let Some(d) = self.delay {
            std::thread::sleep(d);
        }
        bits_frame((t * self.fps + 1e-6).floor() as u32, self.w, self.h)
    }
}

fn tone(t: f64) -> f32 {
    if t >= 1.0 {
        (0.5 * (t * 440.0 * std::f64::consts::TAU).sin()) as f32
    } else {
        0.0
    }
}

struct Tone;
impl AudioSource for Tone {
    fn render(&mut self, t0: f64, frames: usize, rate: u32) -> Vec<f32> {
        (0..frames)
            .flat_map(|i| {
                let v = tone(t0 + i as f64 / rate as f64);
                [v, v]
            })
            .collect()
    }
}

fn small(container: Container) -> ExportSettings {
    ExportSettings { container, width: 320, height: 240, fps: 25.0, hw: false, preset: Preset::Veryfast, ..Default::default() }
}

fn run(s: &ExportSettings, out: &Path, dur: f64, audio: bool) -> Result<ExportReport> {
    let mut v = Bits::new(320, 240, s.fps);
    let mut a = Tone;
    let cancel = AtomicBool::new(false);
    let mut last = ExportProgress::default();
    let r = export(s, out, dur, Some(&mut v), if audio { Some(&mut a) } else { None }, &mut |p| last = p.clone(), &cancel)?;
    assert_eq!(last.fraction, 1.0);
    Ok(r)
}

#[test]
fn presets_are_valid_and_serializable() {
    let p = presets();
    assert!(p.len() >= 12);
    let mut names = std::collections::HashSet::new();
    for (name, s) in &p {
        assert!(names.insert(name.clone()), "duplicate {name}");
        assert_eq!(&s.normalized(), s, "{name} not normalized");
        let json = serde_json::to_string(s).unwrap();
        let back: ExportSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(&back, s);
        assert!(estimate_size(s, 60.0) > 0);
    }
    let tiktok = &p.iter().find(|(n, _)| n.contains("TikTok")).unwrap().1;
    assert_eq!((tiktok.width, tiktok.height), (1080, 1920));
    let prores = &p.iter().find(|(n, _)| n.contains("ProRes")).unwrap().1;
    assert_eq!((prores.container, prores.pix_fmt), (Container::Mov, PixelFormat::Yuv422p10));
    // partial JSON uses defaults
    let s: ExportSettings = serde_json::from_str(r#"{"container":"webm","width":641}"#).unwrap();
    let n = s.normalized();
    assert_eq!((n.video_codec, n.audio_codec, n.width), (VideoCodec::Vp9, AudioCodec::Opus, 640));
}

#[test]
fn size_estimates() {
    let mut s = ExportSettings { rate: RateControl::BitrateKbps(5000), audio_bitrate_kbps: 128, ..Default::default() };
    let e = estimate_size(&s, 10.0) as f64;
    assert!((e - (5128.0 * 1000.0 / 8.0 * 10.0)).abs() / e < 0.02, "{e}");
    s.rate = RateControl::Crf(18.0);
    let hi = estimate_size(&s, 10.0);
    s.rate = RateControl::Crf(28.0);
    let lo = estimate_size(&s, 10.0);
    assert!(hi > lo * 2);
    s.range = Some((2.0, 7.0));
    assert!(estimate_size(&s, 10.0) < lo);
    let wav = ExportSettings { container: Container::Wav, audio_codec: AudioCodec::Pcm16, ..Default::default() };
    let e = estimate_size(&wav, 10.0) as f64;
    assert!((e - 48000.0 * 4.0 * 10.0).abs() / e < 0.02);
}

#[test]
fn gif_png_jpg_wav_native() {
    let dir = tempfile::tempdir().unwrap();
    // GIF, source bigger than the output (resized)
    let s = ExportSettings { container: Container::Gif, width: 160, height: 120, fps: 10.0, ..Default::default() };
    let out = dir.path().join("a.gif");
    let mut v = Bits::new(320, 240, 10.0);
    let r = export(&s, &out, 2.0, Some(&mut v), None, &mut |_| {}, &AtomicBool::new(false)).unwrap();
    assert_eq!(r.frames, 20);
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut d = opts.read_info(std::fs::File::open(&out).unwrap()).unwrap();
    assert_eq!((d.width(), d.height()), (160, 120));
    let mut k = 0;
    let mut delay = 0u32;
    while let Some(f) = d.read_next_frame().unwrap() {
        assert_eq!(read_bits(&f.buffer, 160, 120), k);
        delay += f.delay as u32;
        k += 1;
    }
    assert_eq!(k, 20);
    assert_eq!(delay, 200);

    // PNG and JPG sequences
    for c in [Container::PngSeq, Container::JpgSeq] {
        let s = ExportSettings { container: c, width: 320, height: 240, fps: 25.0, range: Some((1.0, 1.4)), ..Default::default() };
        let out = dir.path().join(format!("seq/quadro.{}", c.extension()));
        let r = run(&s, &out, 5.0, false).unwrap();
        assert_eq!(r.outputs.len(), 10);
        for (i, p) in r.outputs.iter().enumerate() {
            assert_eq!(p, &sequence_path(&out, i as u64, c.extension()));
        }
        let img = image::open(&r.outputs[3]).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (320, 240));
        assert_eq!(read_bits(img.as_raw(), 320, 240), 25 + 3);
    }

    // WAV 16 and 24 bits, mono and stereo
    for (codec, ch, bits) in [(AudioCodec::Pcm16, 2, 16), (AudioCodec::Pcm24, 1, 24)] {
        let s = ExportSettings { container: Container::Wav, audio_codec: codec, channels: ch, ..Default::default() };
        let out = dir.path().join(format!("a{bits}.wav"));
        let mut a = Tone;
        let r = export(&s, &out, 2.0, None, Some(&mut a), &mut |_| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(r.audio_encoder.as_deref(), Some("wav"));
        let mut rd = hound::WavReader::open(&out).unwrap();
        let spec = rd.spec();
        assert_eq!((spec.channels, spec.sample_rate, spec.bits_per_sample), (ch as u16, 48000, bits));
        assert_eq!(rd.duration(), 96000);
        let samples: Vec<i32> = rd.samples::<i32>().map(|s| s.unwrap()).collect();
        let first = samples.iter().position(|s| s.abs() > 1 << (bits - 4)).unwrap() / ch as usize;
        assert!((first as i64 - 48000).abs() < 10, "onset {first}");
    }
}

#[test]
fn cancel_stops_quickly_and_cleans_up() {
    let dir = tempfile::tempdir().unwrap();
    for c in [Container::Gif, Container::PngSeq, Container::Mp4] {
        if c == Container::Mp4 && !cfg!(feature = "ffmpeg") {
            continue;
        }
        let s = ExportSettings { fps: 25.0, ..small(c) };
        let out = dir.path().join(format!("c.{}", c.extension()));
        let mut v = Bits::new(320, 240, 25.0);
        v.delay = Some(Duration::from_millis(5));
        let calls = v.calls.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            c2.store(true, Ordering::Relaxed);
            Instant::now()
        });
        let r = export(&s, &out, 400.0, Some(&mut v), None, &mut |_| {}, &cancel);
        let stopped = Instant::now();
        let asked = t.join().unwrap();
        let e = r.unwrap_err();
        assert!(is_cancelled(&e), "{e}");
        assert!(stopped.duration_since(asked) < Duration::from_millis(600), "took {:?}", stopped.duration_since(asked));
        assert!(calls.load(Ordering::Relaxed) < 200);
        assert!(!out.exists());
        assert!(!sequence_path(&out, 0, "png").exists());
    }
}

#[test]
fn queue_runs_in_order_and_cancels() {
    let dir = tempfile::tempdir().unwrap();
    let q = RenderQueue::new();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut ids = vec![];
    for (i, c) in [Container::Gif, Container::PngSeq, Container::Gif, Container::JpgSeq].into_iter().enumerate() {
        let mut v = Bits::new(160, 120, 10.0);
        v.log = Some((log.clone(), format!("job{i}")));
        v.delay = Some(Duration::from_millis(2));
        let s = ExportSettings { container: c, width: 160, height: 120, fps: 10.0, audio_codec: AudioCodec::Pcm16, ..Default::default() };
        let audio: Option<Box<dyn AudioSource>> = Some(Box::new(Tone));
        let out = dir.path().join(format!("job{i}.{}", c.extension()));
        ids.push(q.push(&format!("job{i}"), s, out, JobSources { video: Some(Box::new(v)), audio, duration: 2.0 }));
    }
    // a slow job, cancelled while running, and one cancelled while queued
    let mut slow = Bits::new(160, 120, 10.0);
    slow.delay = Some(Duration::from_millis(20));
    let s = ExportSettings { container: Container::Gif, width: 160, height: 120, fps: 10.0, ..Default::default() };
    let slow_id = q.push("lento", s.clone(), dir.path().join("slow.gif"), JobSources { video: Some(Box::new(slow)), audio: None, duration: 100.0 });
    let never = Bits::new(160, 120, 10.0);
    let never_calls = never.calls.clone();
    let never_id = q.push("nunca", s.clone(), dir.path().join("never.gif"), JobSources { video: Some(Box::new(never)), audio: None, duration: 1.0 });
    // a job that fails (no video for a GIF)
    let bad_id = q.push("ruim", s, dir.path().join("bad.gif"), JobSources { video: None, audio: None, duration: 1.0 });
    assert!(q.cancel(never_id));
    for id in &ids {
        let info = q.wait(*id, Some(Duration::from_secs(60))).unwrap();
        assert_eq!(info.status, JobStatus::Done, "{info:?}");
        assert_eq!(info.progress, 1.0);
        assert!(!info.outputs.is_empty());
    }
    // the slow job reports progress, ETA and fps while running
    let t0 = Instant::now();
    loop {
        let info = q.job(slow_id).unwrap();
        if info.status == JobStatus::Running && info.progress > 0.0 && info.eta_secs.is_some() && info.fps > 0.0 {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "{info:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(q.cancel(slow_id));
    let info = q.wait(slow_id, Some(Duration::from_secs(10))).unwrap();
    assert_eq!(info.status, JobStatus::Cancelled);
    assert!(!dir.path().join("slow.gif").exists());
    let bad = q.wait(bad_id, Some(Duration::from_secs(10))).unwrap();
    assert!(matches!(bad.status, JobStatus::Failed(_)), "{bad:?}");
    q.wait_idle();
    assert!(q.is_idle());
    assert_eq!(q.job(never_id).unwrap().status, JobStatus::Cancelled);
    assert_eq!(never_calls.load(Ordering::Relaxed), 0);
    assert_eq!(*log.lock(), vec!["job0", "job1", "job2", "job3"].into_iter().map(String::from).collect::<Vec<_>>());
    q.clear_finished();
    assert!(q.jobs().is_empty());
}

#[cfg(feature = "ffmpeg")]
mod with_ffmpeg {
    use super::*;
    use amadeus_media::ffmpeg::{encoder_available, probe, AudioReader, VideoDecoder};

/// pre-rendered frames, so throughput measures the encoder side only
struct Cached(Vec<Vec<u8>>, usize);
impl FrameSource for Cached {
    fn size(&self) -> (u32, u32) {
        (1920, 1080)
    }
    fn frame(&mut self, _t: f64) -> Vec<u8> {
        self.1 += 1;
        self.0[self.1 % self.0.len()].clone()
    }
}

    /// Decode every frame: count, identity of a few, and audio onset.
    fn verify(path: &Path, fps: f64, frames: u64, start_frame: u32, audio: bool, w: u32, h: u32) {
        let ps = path.to_str().unwrap();
        let i = probe(ps).unwrap_or_else(|e| panic!("{ps}: {e}"));
        assert_eq!((i.width, i.height), (w, h), "{ps}");
        assert!((i.fps - fps).abs() < 0.01, "{ps}: fps {}", i.fps);
        let dur = frames as f64 / fps;
        assert!((i.duration - dur).abs() < 0.12, "{ps}: duration {} vs {dur}", i.duration);
        assert_eq!(i.has_audio, audio, "{ps}");
        let mut d = VideoDecoder::open(ps, 0, 0, false).unwrap();
        let mut k = 0u32;
        while let Some(f) = d.next_frame().unwrap() {
            if k % 7 == 0 {
                assert_eq!(read_bits(&f.data, f.width, f.height), start_frame + k, "{ps} frame {k}");
            }
            k += 1;
        }
        assert_eq!(k as u64, frames, "{ps}: frame count");
        if audio {
            let mut r = AudioReader::open(ps, 48000).unwrap().unwrap();
            let s = r.read(48000 * 2).unwrap();
            let pos = s.chunks(2).position(|c| c[0].abs() > 0.2).expect("tone") as f64 / 48000.0;
            assert!((pos - 1.0).abs() < 0.01, "{ps}: onset {pos}");
        }
    }

    #[test]
    fn every_container_and_codec() {
        let dir = tempfile::tempdir().unwrap();
        let combos: Vec<(Container, VideoCodec, AudioCodec, f32)> = vec![
            (Container::Mp4, VideoCodec::H264, AudioCodec::Aac, 18.0),
            (Container::Mp4, VideoCodec::Hevc, AudioCodec::Aac, 20.0),
            (Container::Mp4, VideoCodec::Av1, AudioCodec::Opus, 30.0),
            (Container::Mp4, VideoCodec::Vp9, AudioCodec::Mp3, 30.0),
            (Container::Mov, VideoCodec::H264, AudioCodec::Aac, 18.0),
            (Container::Mov, VideoCodec::Prores, AudioCodec::Pcm24, 0.0),
            (Container::Mov, VideoCodec::Hevc, AudioCodec::Pcm16, 20.0),
            (Container::Mkv, VideoCodec::H264, AudioCodec::Flac, 18.0),
            (Container::Mkv, VideoCodec::Hevc, AudioCodec::Opus, 20.0),
            (Container::Mkv, VideoCodec::Av1, AudioCodec::Aac, 30.0),
            (Container::Mkv, VideoCodec::Prores, AudioCodec::Pcm16, 0.0),
            (Container::Mkv, VideoCodec::Vp9, AudioCodec::Mp3, 30.0),
            (Container::Webm, VideoCodec::Vp9, AudioCodec::Opus, 30.0),
            (Container::Webm, VideoCodec::Av1, AudioCodec::Opus, 30.0),
        ];
        let mut report = String::new();
        for (c, v, a, q) in combos {
            if !encoder_available(v.software_encoder()) || !encoder_available(a.encoder().unwrap()) {
                report += &format!("SKIP {c:?}/{v:?}/{a:?}: encoder unavailable\n");
                continue;
            }
            let mut s = ExportSettings { video_codec: v, audio_codec: a, rate: RateControl::Crf(q), ..small(c) };
            if v == VideoCodec::Prores {
                s.pix_fmt = PixelFormat::Yuv422p10;
            }
            let n = s.normalized();
            assert_eq!((n.container, n.video_codec, n.audio_codec), (c, v, a), "combination changed by normalized()");
            let out = dir.path().join(format!("{v:?}_{a:?}.{}", c.extension()));
            let t0 = Instant::now();
            let r = run(&s, &out, 2.0, true).unwrap_or_else(|e| panic!("{c:?}/{v:?}/{a:?}: {e:#}"));
            assert_eq!(r.frames, 50);
            assert_eq!(r.video_encoder.as_deref(), Some(v.software_encoder()));
            verify(&out, 25.0, 50, 0, true, 320, 240);
            report += &format!("{c:?}/{v:?}/{a:?}: {:.0} ms, {} bytes\n", t0.elapsed().as_secs_f64() * 1000.0, std::fs::metadata(&out).unwrap().len());
        }
        println!("{report}");
        // range + resize + 29.97 fps + no audio track
        let s = ExportSettings { fps: 30000.0 / 1001.0, range: Some((1.0, 2.0)), width: 160, height: 120, ..small(Container::Mp4) };
        let out = dir.path().join("range.mp4");
        let mut v = Bits::new(320, 240, 30000.0 / 1001.0);
        let r = export(&s, &out, 5.0, Some(&mut v), None, &mut |_| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(r.frames, 30);
        let first = (30000.0f64 / 1001.0 + 1e-6).floor() as u32;
        verify(&out, 30000.0 / 1001.0, 30, first, false, 160, 120);
    }

    #[test]
    fn audio_only_formats() {
        let dir = tempfile::tempdir().unwrap();
        for (c, codec) in [(Container::Mp3, "mp3"), (Container::Aac, "aac"), (Container::Flac, "flac"), (Container::Opus, "opus")] {
            let s = ExportSettings { container: c, ..Default::default() }.normalized();
            let out = dir.path().join(format!("a.{}", c.extension()));
            let mut a = Tone;
            let r = export(&s, &out, 3.0, None, Some(&mut a), &mut |_| {}, &AtomicBool::new(false)).unwrap();
            assert!(r.audio_encoder.is_some());
            let i = probe(out.to_str().unwrap()).unwrap();
            assert!(!i.has_video && i.has_audio);
            assert_eq!(i.audio_codec, codec);
            assert!((i.duration - 3.0).abs() < 0.08, "{c:?} duration {}", i.duration);
            let mut rd = AudioReader::open(out.to_str().unwrap(), 48000).unwrap().unwrap();
            let s = rd.read(48000 * 2).unwrap();
            let pos = s.chunks(2).position(|c| c[0].abs() > 0.2).unwrap() as f64 / 48000.0;
            assert!((pos - 1.0).abs() < 0.01, "{c:?}: onset {pos}");
            // MediaItem probe classifies them as audio
            let m = amadeus_media::probe(out.to_str().unwrap()).unwrap();
            assert!(m.has_audio);
        }
    }

    #[test]
    fn nvenc_exports() {
        let dir = tempfile::tempdir().unwrap();
        let mut report = String::new();
        for (v, enc) in [(VideoCodec::H264, "h264_nvenc"), (VideoCodec::Hevc, "hevc_nvenc"), (VideoCodec::Av1, "av1_nvenc")] {
            if !encoder_available(enc) {
                println!("SKIP {enc}: does not open on this machine");
                continue;
            }
            let s = ExportSettings { video_codec: v, hw: true, rate: RateControl::Crf(22.0), ..small(Container::Mp4) };
            let out = dir.path().join(format!("{enc}.mp4"));
            let r = run(&s, &out, 2.0, true).unwrap();
            assert_eq!(r.video_encoder.as_deref(), Some(enc));
            verify(&out, 25.0, 50, 0, true, 320, 240);
            report += &format!("{enc}: ok ({:.0} fps at 320x240)\n", r.fps);
        }
        // 1080p throughput, hw vs sw, for the report
        for (hw, codec) in [(true, VideoCodec::H264), (false, VideoCodec::H264), (true, VideoCodec::Hevc), (false, VideoCodec::Hevc)] {
            let s = ExportSettings { video_codec: codec, hw, width: 1920, height: 1080, fps: 30.0, preset: Preset::Fast, ..Default::default() };
            let out = dir.path().join(format!("big_{hw}_{codec:?}.mp4"));
            let mut src = Cached((0..8).map(|i| bits_frame(i * 977, 1920, 1080)).collect(), 0);
            let mut a = Tone;
            let r = export(&s, &out, 5.0, Some(&mut src), Some(&mut a), &mut |_| {}, &AtomicBool::new(false)).unwrap();
            report += &format!("1080p30 {:?} via {:?}: {:.0} fps (cached RGBA frames, incl. RGBA->YUV + AAC)\n", codec, r.video_encoder, r.fps);
        }
        println!("{report}");
    }

    #[test]
    fn available_encoders_lists_software_ones() {
        let e = available_encoders();
        for name in ["libx264", "aac", "gif", "png", "wav"] {
            assert!(e.iter().any(|x| x == name), "{name} missing from {e:?}");
        }
        println!("encoders: {e:?}");
    }
}
