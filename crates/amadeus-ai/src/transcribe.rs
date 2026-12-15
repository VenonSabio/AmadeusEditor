//! Speech transcription.
//!
//! Backend A (implemented): Python sidecar `tools/ai/transcribe.py` running
//! faster-whisper with word timestamps and VAD, CUDA float16 with a CPU int8
//! fallback. Audio is extracted here as a 16 kHz mono WAV through
//! `MediaPool::audio`, so every format the media layer decodes works.
//!
//! Backend B (pure-Rust Whisper via `candle`) is NOT implemented: candle and
//! the safetensors Whisper weights are not available offline in this build
//! environment, and a half-working decoder would produce wrong text. The
//! `Backend` enum keeps the slot so it can be added without API changes.
//!
//! Speaker labels come from [`diarize_heuristic`], a HEURISTIC (pitch,
//! energy and spectral-centroid clustering per segment). It is not a neural
//! diarizer and can confuse speakers with similar voices.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::jobs::{self, JobCtx};
use crate::sidecar;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WordT {
    pub start: f64,
    pub end: f64,
    pub word: String,
    #[serde(default = "one")]
    pub prob: f32,
}
fn one() -> f32 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<WordT>,
    #[serde(default)]
    pub speaker: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub language: String,
    pub segments: Vec<Segment>,
    /// model that produced it, e.g. "faster-whisper large-v3 (cuda float16)"
    #[serde(default)]
    pub engine: String,
}

impl Transcript {
    /// All words in order. Segments without word timings get evenly spread words.
    pub fn words(&self) -> Vec<WordT> {
        let mut out = vec![];
        for s in &self.segments {
            if !s.words.is_empty() {
                out.extend(s.words.iter().cloned());
            } else {
                let toks: Vec<&str> = s.text.split_whitespace().collect();
                let n = toks.len().max(1) as f64;
                let d = (s.end - s.start) / n;
                for (i, w) in toks.iter().enumerate() {
                    out.push(WordT { start: s.start + i as f64 * d, end: s.start + (i + 1) as f64 * d, word: w.to_string(), prob: 1.0 });
                }
            }
        }
        out
    }

    pub fn text(&self) -> String {
        self.segments.iter().map(|s| s.text.trim()).collect::<Vec<_>>().join(" ")
    }

    pub fn is_empty(&self) -> bool {
        self.segments.iter().all(|s| s.text.trim().is_empty())
    }

    /// Shift all times by dt.
    pub fn shifted(&self, dt: f64) -> Transcript {
        let mut t = self.clone();
        for s in t.segments.iter_mut() {
            s.start += dt;
            s.end += dt;
            for w in s.words.iter_mut() {
                w.start += dt;
                w.end += dt;
            }
        }
        t
    }

    /// SRT subtitle text.
    pub fn to_srt(&self) -> String {
        fn ts(t: f64) -> String {
            let ms = (t.max(0.0) * 1000.0).round() as u64;
            format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000)
        }
        let mut s = String::new();
        for (i, seg) in self.segments.iter().enumerate() {
            s += &format!("{}\n{} --> {}\n{}\n\n", i + 1, ts(seg.start), ts(seg.end), seg.text.trim());
        }
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// faster-whisper through the Python sidecar
    #[default]
    PythonFasterWhisper,
    /// pure-Rust candle Whisper (not available in this build)
    Candle,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TranscribeOptions {
    pub backend: Backend,
    /// None = pick from the hardware ("large-v3" on a big GPU)
    pub model: Option<String>,
    /// ISO code ("pt", "en") or None for auto-detect
    pub language: Option<String>,
    /// "cuda" / "cpu" / None = auto
    pub device: Option<String>,
    /// Python executable from the settings (None = search)
    pub python: Option<PathBuf>,
    pub vad: bool,
    pub diarize: bool,
    pub max_speakers: u32,
    /// source range to transcribe; None = whole file
    pub range: Option<(f64, f64)>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        TranscribeOptions { backend: Backend::PythonFasterWhisper, model: None, language: None, device: None, python: None, vad: true, diarize: false, max_speakers: 4, range: None }
    }
}

/// Is the Python backend usable? Returns a Portuguese explanation if not.
pub fn python_backend_status(python: Option<&std::path::Path>) -> Result<sidecar::PythonCmd, String> {
    let py = sidecar::find_python(python).ok_or_else(|| "Python 3 não encontrado (instale o Python ou configure o caminho)".to_string())?;
    if !py.has_module("faster_whisper") {
        return Err(format!("Python {} encontrado, mas falta o pacote faster-whisper (pip install faster-whisper)", py.version));
    }
    Ok(py)
}

/// Transcribe a WAV file already on disk with the sidecar.
pub fn transcribe_wav(wav: &std::path::Path, opts: &TranscribeOptions, ctx: &JobCtx, p0: f32, p1: f32) -> Result<Transcript> {
    if opts.backend == Backend::Candle {
        bail!("backend candle (Whisper em Rust puro) não está disponível nesta versão");
    }
    let py = python_backend_status(opts.python.as_deref()).map_err(anyhow::Error::msg)?;
    let script = sidecar::script_path("transcribe.py")?;
    let hw = crate::hardware::detect();
    let def = hw.whisper_defaults();
    let out = sidecar::temp_path("transcript", "json");
    let mut args = vec![
        "--audio".to_string(),
        wav.display().to_string(),
        "--out".into(),
        out.display().to_string(),
        "--model".into(),
        opts.model.clone().unwrap_or(def.model),
        "--device".into(),
        opts.device.clone().unwrap_or(def.device),
        "--compute-type".into(),
        def.compute_type,
    ];
    if let Some(l) = &opts.language {
        args.push("--language".into());
        args.push(l.clone());
    }
    if !opts.vad {
        args.push("--no-vad".into());
    }
    sidecar::run_script(&py, &script, &args, ctx, p0, p1)?;
    let s = std::fs::read_to_string(&out).context("ler resultado da transcrição")?;
    let _ = std::fs::remove_file(&out);
    let t: Transcript = serde_json::from_str(&s).context("JSON da transcrição")?;
    Ok(t)
}

/// Transcribe (part of) a media file. Results are cached per file version and
/// options. Times are source times of the media.
pub fn transcribe(pool: &amadeus_media::MediaPool, media_path: &str, duration: f64, opts: &TranscribeOptions, ctx: &JobCtx) -> Result<Transcript> {
    let (t0, t1) = opts.range.unwrap_or((0.0, duration));
    let params = format!("{:?}|{:?}|{:?}|{}|{}|{}|{t0:.3}|{t1:.3}", opts.backend, opts.model, opts.language, opts.vad, opts.diarize, opts.max_speakers);
    if let Some(t) = jobs::load_cached::<Transcript>("transcript", media_path, &params) {
        return Ok(t);
    }
    ctx.set_status("Extraindo áudio (16 kHz)…");
    let wav = sidecar::temp_path("whisper", "wav");
    sidecar::extract_wav(pool, media_path, t0, t1 - t0, 16000, true, &wav, ctx, 0.0, 0.05)?;
    let r = transcribe_wav(&wav, opts, ctx, 0.05, 0.95);
    let mut t = match r {
        Ok(t) => t,
        Err(e) => {
            let _ = std::fs::remove_file(&wav);
            return Err(e);
        }
    };
    if opts.diarize && !t.segments.is_empty() {
        ctx.set_status("Separando falantes (heurística)…");
        if let Ok((s, rate, _)) = sidecar::read_wav(&wav) {
            diarize_heuristic(&mut t, &s, rate, opts.max_speakers as usize);
        }
    }
    let _ = std::fs::remove_file(&wav);
    let t = if t0 != 0.0 { t.shifted(t0) } else { t };
    jobs::store_cached("transcript", media_path, &params, &t);
    Ok(t)
}

// ------------------------------------------------------------------ diarization (heuristic)

/// Per-segment voice features: (median F0 Hz, mean energy dB, spectral-ish
/// brightness via zero-crossing rate).
fn voice_features(s: &[f32], rate: u32) -> Option<[f64; 3]> {
    let win = (rate as f64 * 0.04) as usize;
    if s.len() < win * 2 {
        return None;
    }
    let (min_lag, max_lag) = ((rate as f64 / 400.0) as usize, (rate as f64 / 70.0) as usize);
    let mut f0s = vec![];
    let mut energy = vec![];
    let mut zc = 0usize;
    for w in s.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            zc += 1;
        }
    }
    let mut i = 0;
    while i + win <= s.len() {
        let f = &s[i..i + win];
        let e: f64 = f.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / win as f64;
        energy.push(10.0 * (e + 1e-12).log10());
        if e > 1e-5 && max_lag < win {
            let r0: f64 = f.iter().map(|x| (*x as f64).powi(2)).sum();
            let mut best = (0usize, 0.0f64);
            for lag in min_lag..max_lag {
                let r: f64 = f[..win - lag].iter().zip(&f[lag..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                if r > best.1 {
                    best = (lag, r);
                }
            }
            if best.0 > 0 && best.1 / r0 > 0.35 {
                f0s.push(rate as f64 / best.0 as f64);
            }
        }
        i += win;
    }
    if energy.is_empty() {
        return None;
    }
    f0s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let f0 = if f0s.is_empty() { 0.0 } else { f0s[f0s.len() / 2] };
    let e = energy.iter().sum::<f64>() / energy.len() as f64;
    let zcr = zc as f64 / s.len() as f64 * rate as f64;
    Some([f0, e, zcr])
}

fn kmeans(x: &[[f64; 3]], k: usize, iters: usize) -> (Vec<usize>, f64, f64) {
    let n = x.len();
    // deterministic init: spread over the F0-sorted order
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a][0].partial_cmp(&x[b][0]).unwrap());
    let mut c: Vec<[f64; 3]> = (0..k).map(|i| x[order[(i * (n - 1)) / (k - 1).max(1)]]).collect();
    let mut lab = vec![0; n];
    for _ in 0..iters {
        for (i, p) in x.iter().enumerate() {
            lab[i] = (0..k).min_by(|&a, &b| dist2(p, &c[a]).partial_cmp(&dist2(p, &c[b])).unwrap()).unwrap();
        }
        for (j, cj) in c.iter_mut().enumerate() {
            let m: Vec<&[f64; 3]> = x.iter().zip(&lab).filter(|(_, l)| **l == j).map(|(p, _)| p).collect();
            if !m.is_empty() {
                for d in 0..3 {
                    cj[d] = m.iter().map(|p| p[d]).sum::<f64>() / m.len() as f64;
                }
            }
        }
    }
    let sse = x.iter().zip(&lab).map(|(p, l)| dist2(p, &c[*l])).sum();
    // smallest distance between two centroids (clusters must be distinct voices)
    let mut sep = f64::INFINITY;
    for a in 0..k {
        for b in a + 1..k {
            sep = sep.min(dist2(&c[a], &c[b]));
        }
    }
    (lab, sse, sep)
}

fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum()
}

/// HEURISTIC speaker labelling: clusters segments by voice pitch, loudness
/// and brightness (k-means, k chosen by an SSE elbow). `samples` are mono
/// at `rate`, time 0 = transcript time 0. Sets `segment.speaker`.
pub fn diarize_heuristic(t: &mut Transcript, samples: &[f32], rate: u32, max_speakers: usize) {
    let feats: Vec<Option<[f64; 3]>> = t
        .segments
        .iter()
        .map(|s| {
            let a = ((s.start.max(0.0) * rate as f64) as usize).min(samples.len());
            let b = ((s.end.max(0.0) * rate as f64) as usize).min(samples.len());
            voice_features(&samples[a..b], rate)
        })
        .collect();
    let valid: Vec<(usize, [f64; 3])> = feats.iter().enumerate().filter_map(|(i, f)| f.map(|f| (i, f))).filter(|(_, f)| f[0] > 0.0).collect();
    if valid.len() < 2 || max_speakers < 2 {
        for s in t.segments.iter_mut() {
            s.speaker = Some(0);
        }
        return;
    }
    // normalise: F0 in semitones, energy dB/6, zcr in log
    let x: Vec<[f64; 3]> = valid.iter().map(|(_, f)| [12.0 * (f[0] / 100.0).log2(), f[1] / 6.0, 3.0 * (f[2] / 1000.0 + 1e-3).ln()]).collect();
    let (_, sse1, _) = kmeans(&x, 1, 1);
    let mut best = (vec![0; x.len()], 1usize);
    let mut prev = sse1;
    for k in 2..=max_speakers.min(x.len()) {
        let (lab, sse, sep) = kmeans(&x, k, 20);
        // accept k only if it explains a large part of the remaining variance
        // and the clusters are clearly apart (≥ ~3 semitones equivalent)
        if sse < prev * 0.45 && sse1 > 1e-9 && sep >= 9.0 {
            best = (lab, k);
            prev = sse;
        } else {
            break;
        }
    }
    let (lab, _) = best;
    // relabel in order of first appearance
    let mut map: Vec<Option<u32>> = vec![None; max_speakers.max(1)];
    let mut next = 0u32;
    let mut labels = vec![None; t.segments.len()];
    for ((i, _), l) in valid.iter().zip(&lab) {
        let id = *map[*l].get_or_insert_with(|| {
            next += 1;
            next - 1
        });
        labels[*i] = Some(id);
    }
    // segments without pitch inherit the previous label
    let mut last = 0;
    for (s, l) in t.segments.iter_mut().zip(labels) {
        let v = l.unwrap_or(last);
        last = v;
        s.speaker = Some(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(f: f64, dur: f64, rate: u32, amp: f32) -> Vec<f32> {
        (0..(dur * rate as f64) as usize)
            .map(|i| {
                let t = i as f64 / rate as f64;
                // a voiced-like signal: fundamental + harmonics
                (amp as f64 * ((2.0 * std::f64::consts::PI * f * t).sin() + 0.5 * (4.0 * std::f64::consts::PI * f * t).sin() + 0.25 * (6.0 * std::f64::consts::PI * f * t).sin())) as f32
            })
            .collect()
    }

    #[test]
    fn diarize_two_pitches() {
        let rate = 16000;
        let mut s = vec![];
        let mut segs = vec![];
        for (i, f) in [110.0, 220.0, 110.0, 230.0, 105.0].iter().enumerate() {
            let t0 = i as f64 * 1.0;
            s.extend(tone(*f, 1.0, rate, 0.3));
            segs.push(Segment { start: t0, end: t0 + 1.0, text: "x".into(), words: vec![], speaker: None });
        }
        let mut t = Transcript { language: "pt".into(), segments: segs, engine: String::new() };
        diarize_heuristic(&mut t, &s, rate, 3);
        let sp: Vec<u32> = t.segments.iter().map(|s| s.speaker.unwrap()).collect();
        assert_eq!(sp, vec![0, 1, 0, 1, 0]);
    }

    #[test]
    fn words_fallback_and_srt() {
        let t = Transcript {
            language: "pt".into(),
            segments: vec![Segment { start: 1.0, end: 2.0, text: "olá mundo".into(), words: vec![], speaker: None }],
            engine: String::new(),
        };
        let w = t.words();
        assert_eq!(w.len(), 2);
        assert!((w[1].start - 1.5).abs() < 1e-9);
        assert!(t.to_srt().contains("00:00:01,000 --> 00:00:02,000"));
    }

    /// Runs the real sidecar on a WAV. Needs Python + faster-whisper + a cached
    /// model. Run with:
    /// `AMADEUS_TEST_SPEECH=path\to\speech.wav cargo test -p amadeus-ai -- --ignored sidecar_transcribe`
    /// Without AMADEUS_TEST_SPEECH it transcribes 2 s of a synthetic tone and
    /// accepts an empty ("no speech") transcript.
    #[test]
    #[ignore]
    fn sidecar_transcribe() {
        let ctx = JobCtx::new();
        let (wav, real) = match std::env::var("AMADEUS_TEST_SPEECH") {
            Ok(p) => (PathBuf::from(p), true),
            Err(_) => {
                let p = std::env::temp_dir().join("amadeus_ai_tone.wav");
                let mut w = sidecar::WavWriter::create(&p, 16000, 1).unwrap();
                w.write(&tone(220.0, 2.0, 16000, 0.05)).unwrap();
                w.finish(16000).unwrap();
                (p, false)
            }
        };
        let opts = TranscribeOptions { model: Some(std::env::var("AMADEUS_TEST_MODEL").unwrap_or("small".into())), ..Default::default() };
        let t0 = std::time::Instant::now();
        let t = transcribe_wav(&wav, &opts, &ctx, 0.0, 1.0).expect("sidecar");
        eprintln!("engine={} lang={} segs={} in {:.1}s", t.engine, t.language, t.segments.len(), t0.elapsed().as_secs_f64());
        eprintln!("text: {}", t.text());
        if real {
            assert!(!t.is_empty());
            assert!(t.segments.iter().all(|s| s.words.iter().all(|w| w.end >= w.start)));
        }
    }
}
