//! Offline tests on synthetic WAV files.

use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use amadeus_core::anim::{Anim, Interp};
use amadeus_core::model::{Angle, Clip, ClipKind, Effect, Multicam, Param, Project, Sequence, Track, TrackKind, Transition};
use amadeus_media::MediaPool;
use realfft::RealFftPlanner;

use crate::analysis;
use crate::dsp::{db_to_lin, lin_to_db};
use crate::effects::{audio_effect_defs, new_audio_effect, new_processor};
use crate::mixer::Mixer;

const RATE: u32 = 48000;

fn home() -> &'static Path {
    static H: OnceLock<tempfile::TempDir> = OnceLock::new();
    H.get_or_init(|| {
        let d = tempfile::tempdir().unwrap();
        std::env::set_var("AMADEUS_HOME", d.path());
        d
    })
    .path()
}

fn wav(name: &str, secs: f64, f: impl Fn(f64) -> (f32, f32)) -> PathBuf {
    let p = home().join(name);
    let spec = hound::WavSpec { channels: 2, sample_rate: RATE, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(&p, spec).unwrap();
    for i in 0..(secs * RATE as f64) as usize {
        let (l, r) = f(i as f64 / RATE as f64);
        w.write_sample(l).unwrap();
        w.write_sample(r).unwrap();
    }
    w.finalize().unwrap();
    p
}

fn sine(freq: f64, amp: f64, t: f64) -> f32 {
    ((t * freq * TAU).sin() * amp) as f32
}

/// Project with one sequence of `n` audio tracks; returns (project, seq id).
fn project(n: usize) -> (Project, String) {
    let mut p = Project::new("t", 1920, 1080, 30.0);
    let seq = Sequence::new("S", 1920, 1080, 30.0, 0, n);
    let id = seq.id.clone();
    p.sequences = vec![seq];
    p.active_sequence = id.clone();
    (p, id)
}

fn add_media(p: &mut Project, path: &Path) -> String {
    let m = amadeus_media::probe(path.to_str().unwrap()).unwrap();
    assert!(m.has_audio);
    p.add_media(m)
}

fn clip(media: &str, start: f64, dur: f64, src_in: f64) -> Clip {
    Clip::media(media, "c", start, dur, src_in)
}

fn seq_mut<'a>(p: &'a mut Project, id: &str) -> &'a mut Sequence {
    p.sequence_mut(id).unwrap()
}

fn render(p: &Project, seq: &str, t0: f64, secs: f64) -> Vec<f32> {
    let pool = MediaPool::default();
    let mut m = Mixer::new();
    m.render(p, seq, t0, (secs * RATE as f64) as usize, RATE, &pool)
}

fn at(buf: &[f32], t: f64, ch: usize) -> f32 {
    buf[(t * RATE as f64) as usize * 2 + ch]
}

fn rms(buf: &[f32], t0: f64, t1: f64, ch: usize) -> f64 {
    let a = (t0 * RATE as f64) as usize;
    let b = (t1 * RATE as f64) as usize;
    let s: f64 = (a..b).map(|i| (buf[i * 2 + ch] as f64).powi(2)).sum();
    (s / (b - a) as f64).sqrt()
}

fn peak(buf: &[f32], t0: f64, t1: f64) -> f64 {
    let a = (t0 * RATE as f64) as usize * 2;
    let b = (t1 * RATE as f64) as usize * 2;
    buf[a..b].iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64
}

/// Dominant frequency of the left channel in [t0, t1) (FFT + parabolic peak).
fn dominant_freq(buf: &[f32], t0: f64, t1: f64) -> f64 {
    let a = (t0 * RATE as f64) as usize;
    let b = (t1 * RATE as f64) as usize;
    let n = (b - a).next_power_of_two() * 4;
    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let mut inp = fft.make_input_vec();
    for i in 0..b - a {
        let w = 0.5 - 0.5 * (TAU * i as f64 / (b - a) as f64).cos();
        inp[i] = buf[(a + i) * 2] as f64 * w;
    }
    let mut spec = fft.make_output_vec();
    fft.process(&mut inp, &mut spec).unwrap();
    let mags: Vec<f64> = spec.iter().map(|c| c.norm()).collect();
    let k = (1..mags.len() - 1).max_by(|&x, &y| mags[x].partial_cmp(&mags[y]).unwrap()).unwrap();
    let (y0, y1, y2) = (mags[k - 1].ln(), mags[k].ln(), mags[k + 1].ln());
    let d = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2);
    (k as f64 + d) * RATE as f64 / n as f64
}

fn dc_media(p: &mut Project, name: &str, v: f32, secs: f64) -> String {
    let path = wav(name, secs, |_| (v, v));
    add_media(p, &path)
}

fn num(v: f64) -> Param {
    Param::Num(Anim::Const(v))
}

fn fx(id: &str, kv: &[(&str, Param)]) -> Effect {
    let mut e = new_audio_effect(id).unwrap();
    for (k, v) in kv {
        e.params.insert(k.to_string(), v.clone());
    }
    e
}

// ---------------------------------------------------------------- mixing math

#[test]
fn volume_pan_fade_math() {
    let (mut p, s) = project(1);
    let m = dc_media(&mut p, "dc05.wav", 0.5, 3.0);
    let mut c = clip(&m, 0.0, 2.0, 0.0);
    c.audio.volume_db = (-6.0).into();
    c.audio.pan = (-1.0).into();
    c.audio.fade_in = 0.5;
    c.audio.fade_out = 0.4;
    seq_mut(&mut p, &s).tracks[0].clips.push(c);
    let out = render(&p, &s, 0.0, 2.5);
    let g = db_to_lin(-6.0) * std::f64::consts::SQRT_2;
    // steady part: hard left = +3 dB on L, R silent
    assert!((at(&out, 1.0, 0) as f64 - 0.5 * g).abs() < 1e-4, "{}", at(&out, 1.0, 0));
    assert!(at(&out, 1.0, 1).abs() < 1e-6);
    // equal-power fade in: sin(pi/4) at the middle of the fade
    let e = 0.5 * g * (std::f64::consts::FRAC_PI_4).sin();
    assert!((at(&out, 0.25, 0) as f64 - e).abs() < 1e-3);
    // fade out reaches zero at the end, nothing after the clip
    assert!(at(&out, 1.999, 0).abs() < 0.01);
    assert!(peak(&out, 2.01, 2.5) < 1e-6);
    // track pan centre + track volume
    let (mut p2, s2) = project(1);
    let m2 = dc_media(&mut p2, "dc05b.wav", 0.5, 2.0);
    let t = &mut seq_mut(&mut p2, &s2).tracks[0];
    t.clips.push(clip(&m2, 0.0, 1.0, 0.0));
    t.volume_db = -12.0;
    t.pan = 0.5;
    seq_mut(&mut p2, &s2).master_volume_db = 6.0;
    let o2 = render(&p2, &s2, 0.0, 0.5);
    let (gl, gr) = crate::dsp::pan_gains(0.5);
    let v = 0.5 * db_to_lin(-12.0) * db_to_lin(6.0);
    assert!((at(&o2, 0.25, 0) as f64 - v * gl).abs() < 1e-4);
    assert!((at(&o2, 0.25, 1) as f64 - v * gr).abs() < 1e-4);
}

#[test]
fn keyframed_gain() {
    let (mut p, s) = project(1);
    let m = dc_media(&mut p, "dc_kf.wav", 0.5, 3.0);
    let mut c = clip(&m, 0.5, 2.0, 0.0);
    c.audio.volume_db.set_key(0.0, 0.0, Interp::Linear);
    c.audio.volume_db.set_key(1.0, -20.0, Interp::Linear);
    seq_mut(&mut p, &s).tracks[0].clips.push(c);
    let out = render(&p, &s, 0.0, 2.0);
    assert!(peak(&out, 0.0, 0.49) < 1e-6);
    // clip-local 0.5 s => -10 dB
    assert!((at(&out, 1.0, 0) as f64 - 0.5 * db_to_lin(-10.0)).abs() < 1e-3);
    assert!((at(&out, 1.8, 0) as f64 - 0.5 * db_to_lin(-20.0)).abs() < 1e-3);
}

#[test]
fn mute_solo_and_sum() {
    let (mut p, s) = project(2);
    let a = dc_media(&mut p, "dc_a.wav", 0.25, 2.0);
    let b = dc_media(&mut p, "dc_b.wav", 0.5, 2.0);
    seq_mut(&mut p, &s).tracks[0].clips.push(clip(&a, 0.0, 1.0, 0.0));
    seq_mut(&mut p, &s).tracks[1].clips.push(clip(&b, 0.0, 1.0, 0.0));
    let out = render(&p, &s, 0.0, 0.5);
    assert!((at(&out, 0.2, 0) - 0.75).abs() < 1e-5, "sum {}", at(&out, 0.2, 0));
    seq_mut(&mut p, &s).tracks[1].solo = true;
    assert!((at(&render(&p, &s, 0.0, 0.5), 0.2, 0) - 0.5).abs() < 1e-5);
    seq_mut(&mut p, &s).tracks[1].solo = false;
    seq_mut(&mut p, &s).tracks[1].muted = true;
    assert!((at(&render(&p, &s, 0.0, 0.5), 0.2, 0) - 0.25).abs() < 1e-5);
    seq_mut(&mut p, &s).tracks[1].muted = false;
    seq_mut(&mut p, &s).tracks[0].clips[0].audio.mute = true;
    assert!((at(&render(&p, &s, 0.0, 0.5), 0.2, 0) - 0.5).abs() < 1e-5);
    // video-track clips are never mixed
    let mut v = Track::new(TrackKind::Video, "V1");
    v.clips.push(clip(&a, 0.0, 1.0, 0.0));
    seq_mut(&mut p, &s).tracks.push(v);
    assert!((at(&render(&p, &s, 0.0, 0.5), 0.2, 0) - 0.5).abs() < 1e-5);
}

#[test]
fn meters_report_levels() {
    let (mut p, s) = project(2);
    let a = dc_media(&mut p, "dc_m.wav", 0.5, 2.0);
    seq_mut(&mut p, &s).tracks[0].clips.push(clip(&a, 0.0, 1.0, 0.0));
    let pool = MediaPool::default();
    let mut mx = Mixer::new();
    let _ = mx.render(&p, &s, 0.1, 1024, RATE, &pool);
    let m = mx.meters();
    assert_eq!(m.tracks.len(), 2);
    assert!((m.tracks[0].meter.peak_db[0] as f64 - lin_to_db(0.5)).abs() < 0.01);
    assert!((m.tracks[0].meter.rms_db[1] as f64 - lin_to_db(0.5)).abs() < 0.01);
    assert!(m.tracks[1].meter.peak_db[0] < -140.0);
    assert!((m.master.peak() as f64 - lin_to_db(0.5)).abs() < 0.01);
}

// ---------------------------------------------------------------- speed / stretch

fn two_tone(name: &str) -> PathBuf {
    // 440 Hz until 1.6 s, then 660 Hz
    wav(name, 4.0, |t| {
        let v = if t < 1.6 { sine(440.0, 0.5, t) } else { sine(660.0, 0.5, t) };
        (v, v)
    })
}

#[test]
fn speed_2x_resample_doubles_pitch_halves_duration() {
    let (mut p, s) = project(1);
    let m = add_media(&mut p, &two_tone("tt_rs.wav"));
    let mut c = clip(&m, 0.0, 1.0, 0.0);
    c.speed = 2.0.into();
    c.audio.preserve_pitch = false;
    seq_mut(&mut p, &s).tracks[0].clips.push(c);
    let out = render(&p, &s, 0.0, 1.5);
    let f1 = dominant_freq(&out, 0.1, 0.7);
    let f2 = dominant_freq(&out, 0.83, 0.98);
    assert!((f1 / 880.0 - 1.0).abs() < 0.01, "f1 {f1}");
    // the tone change at source 1.6 s lands at 0.8 s: source consumed twice as fast
    assert!((f2 / 1320.0 - 1.0).abs() < 0.01, "f2 {f2}");
    assert!(peak(&out, 1.01, 1.5) < 1e-6);
}

#[test]
fn wsola_keeps_pitch_while_halving_duration() {
    let (mut p, s) = project(1);
    let m = add_media(&mut p, &two_tone("tt_ws.wav"));
    let mut c = clip(&m, 0.0, 1.0, 0.0);
    c.speed = 2.0.into();
    c.audio.preserve_pitch = true;
    seq_mut(&mut p, &s).tracks[0].clips.push(c);
    let out = render(&p, &s, 0.0, 1.2);
    let f1 = dominant_freq(&out, 0.1, 0.7);
    let f2 = dominant_freq(&out, 0.84, 0.98);
    assert!((f1 / 440.0 - 1.0).abs() < 0.03, "f1 {f1}");
    assert!((f2 / 660.0 - 1.0).abs() < 0.03, "f2 {f2}");
    // level stays close to the source (no gaps / cancellations)
    let r = rms(&out, 0.1, 0.7, 0);
    assert!((r / (0.5 / 2f64.sqrt()) - 1.0).abs() < 0.15, "rms {r}");
    // slow-down too: 0.5x keeps 440 Hz
    seq_mut(&mut p, &s).tracks[0].clips[0].speed = 0.5.into();
    let out = render(&p, &s, 0.0, 1.0);
    let f = dominant_freq(&out, 0.1, 0.9);
    assert!((f / 440.0 - 1.0).abs() < 0.03, "slow {f}");
}

#[test]
fn reverse_plays_backwards() {
    let (mut p, s) = project(1);
    let path = wav("rev.wav", 2.0, |t| {
        let v = if t < 1.0 { sine(440.0, 0.5, t) } else { sine(660.0, 0.5, t) };
        (v, v)
    });
    let m = add_media(&mut p, &path);
    let mut c = clip(&m, 0.0, 2.0, 0.0);
    c.reverse = true;
    seq_mut(&mut p, &s).tracks[0].clips.push(c);
    let out = render(&p, &s, 0.0, 2.0);
    assert!((dominant_freq(&out, 0.1, 0.9) / 660.0 - 1.0).abs() < 0.01);
    assert!((dominant_freq(&out, 1.1, 1.9) / 440.0 - 1.0).abs() < 0.01);
    // reverse + 2x (resampled): 0.5 s of 660*2 then 440*2
    let c = &mut seq_mut(&mut p, &s).tracks[0].clips[0];
    c.speed = 2.0.into();
    c.duration = 1.0;
    c.audio.preserve_pitch = false;
    let out = render(&p, &s, 0.0, 1.0);
    assert!((dominant_freq(&out, 0.05, 0.45) / 1320.0 - 1.0).abs() < 0.01);
    assert!((dominant_freq(&out, 0.55, 0.95) / 880.0 - 1.0).abs() < 0.01);
}

#[test]
fn speed_zero_is_silent() {
    let (mut p, s) = project(1);
    let m = add_media(&mut p, &two_tone("tt_z.wav"));
    let mut c = clip(&m, 0.0, 1.0, 0.0);
    c.speed = 0.0.into();
    seq_mut(&mut p, &s).tracks[0].clips.push(c);
    assert!(peak(&render(&p, &s, 0.0, 1.0), 0.0, 1.0) < 1e-9);
}

#[test]
fn crossfade_is_continuous() {
    let (mut p, s) = project(1);
    let path = wav("xf.wav", 4.0, |t| {
        let v = sine(440.0, 0.5, t);
        (v, v)
    });
    let m = add_media(&mut p, &path);
    let a = clip(&m, 0.0, 1.0, 0.0);
    let mut b = clip(&m, 1.0, 1.0, 1.0);
    b.transition_in = Some(Transition { kind: "cross_dissolve".into(), duration: 0.3, params: Default::default() });
    seq_mut(&mut p, &s).tracks[0].clips.extend([a, b]);
    let out = render(&p, &s, 0.0, 2.0);
    // sample-to-sample steps never exceed what the sine itself does (x sqrt 2 headroom)
    let max_step = TAU * 440.0 * 0.5 * 2f64.sqrt() / RATE as f64 * 1.05;
    let i0 = (0.9 * RATE as f64) as usize;
    let i1 = (1.4 * RATE as f64) as usize;
    for i in i0..i1 {
        let d = (out[(i + 1) * 2] - out[i * 2]).abs() as f64;
        assert!(d <= max_step, "step {d} at {}", i as f64 / RATE as f64);
    }
    // equal-power: correlated material peaks at +3 dB mid-fade, never above
    assert!(peak(&out, 1.0, 1.3) <= 0.5 * 2f64.sqrt() + 1e-3);
    assert!(peak(&out, 1.13, 1.17) > 0.5 * 1.35);
    // A plays its handle (source 1.0..1.3) and B starts from silence: no gap at the cut
    assert!(rms(&out, 0.98, 1.02, 0) > 0.3);
    assert!((rms(&out, 1.5, 1.9, 0) - 0.5 / 2f64.sqrt()).abs() < 0.01);
}

// ---------------------------------------------------------------- nesting / multicam

#[test]
fn nested_sequence_and_multicam() {
    let (mut p, outer) = project(1);
    let m = dc_media(&mut p, "dc_n.wav", 0.4, 3.0);
    let mut inner = Sequence::new("inner", 1920, 1080, 30.0, 0, 1);
    inner.tracks[0].clips.push(clip(&m, 0.0, 2.0, 0.0));
    inner.master_volume_db = -6.0;
    let inner_id = inner.id.clone();
    p.sequences.push(inner);
    let nc = Clip { kind: ClipKind::Sequence, sequence_id: Some(inner_id.clone()), start: 0.5, duration: 1.0, source_in: 0.2, ..Default::default() };
    seq_mut(&mut p, &outer).tracks[0].clips.push(nc);
    let out = render(&p, &outer, 0.0, 2.0);
    assert!(peak(&out, 0.0, 0.49) < 1e-6);
    assert!((at(&out, 1.0, 0) as f64 - 0.4 * db_to_lin(-6.0)).abs() < 1e-4);
    // self-reference is silent (depth limit), not a stack overflow
    p.sequence_mut(&inner_id).unwrap().tracks[0].clips.push(Clip {
        kind: ClipKind::Sequence,
        sequence_id: Some(inner_id.clone()),
        start: 2.0,
        duration: 1.0,
        ..Default::default()
    });
    let _ = render(&p, &inner_id, 1.9, 0.5);

    // multicam: audio from angle 1 (offset 0.5 s into its file)
    let (mut p, s) = project(1);
    let a0 = dc_media(&mut p, "mc0.wav", 0.1, 3.0);
    let path = wav("mc1.wav", 3.0, |t| if t < 0.5 { (0.0, 0.0) } else { (0.3, 0.3) });
    let a1 = add_media(&mut p, &path);
    let mc = Clip {
        kind: ClipKind::Multicam,
        multicam: Some(Multicam {
            angles: vec![Angle { media_id: a0, offset: 0.0 }, Angle { media_id: a1, offset: 0.5 }],
            active: Anim::Const(0),
            audio_angle: 1,
        }),
        start: 0.0,
        duration: 1.0,
        ..Default::default()
    };
    seq_mut(&mut p, &s).tracks[0].clips.push(mc);
    let out = render(&p, &s, 0.0, 1.0);
    assert!((at(&out, 0.1, 0) - 0.3).abs() < 1e-4, "{}", at(&out, 0.1, 0));
}

// ---------------------------------------------------------------- effects

fn offline(e: &Effect, input: &[f32]) -> Vec<f32> {
    let mut p = new_processor(&e.kind).unwrap();
    p.configure(RATE, &e.params, 0.0);
    let mut buf = input.to_vec();
    for c in buf.chunks_mut(1024) {
        p.process(c, RATE, &e.params, 0.0);
    }
    buf
}

fn tone_buf(freq: f64, amp: f64, secs: f64) -> Vec<f32> {
    (0..(secs * RATE as f64) as usize)
        .flat_map(|i| {
            let v = sine(freq, amp, i as f64 / RATE as f64);
            [v, v]
        })
        .collect()
}

#[test]
fn registry_is_complete_and_processors_are_sane() {
    let defs = audio_effect_defs();
    assert!(defs.len() >= 20);
    let mut ids: Vec<&str> = defs.iter().map(|d| d.id.as_str()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), defs.len());
    let noise: Vec<f32> = {
        let mut x = 0x1234_5678u32;
        (0..RATE as usize).map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 - 0.5) * 0.5
        }).collect()
    };
    for d in &defs {
        assert!(d.id.starts_with("audio."));
        let e = new_audio_effect(&d.id).unwrap();
        assert_eq!(e.params.len(), d.params.len(), "{}", d.id);
        let out = offline(&e, &noise);
        assert!(out.iter().all(|v| v.is_finite()), "{} produced NaN/inf", d.id);
        let p = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(p < 4.0, "{} exploded: {p}", d.id);
        let mut proc = new_processor(&d.id).unwrap();
        proc.reset();
    }
    assert!(new_audio_effect("audio.nope").is_none());
}

#[test]
fn eq_magnitude_at_test_freqs() {
    let e = fx("audio.eq", &[("p2_gain", num(6.0)), ("p2_freq", num(1000.0)), ("hpf_on", Param::Bool(true)), ("hpf_freq", num(200.0))]);
    let gain_at = |f: f64| {
        let out = offline(&e, &tone_buf(f, 0.25, 1.0));
        lin_to_db(rms(&out, 0.5, 1.0, 0) / (0.25 / 2f64.sqrt()))
    };
    assert!((gain_at(1000.0) - 6.0).abs() < 0.3, "1k {}", gain_at(1000.0));
    assert!(gain_at(10000.0).abs() < 0.3);
    assert!(gain_at(50.0) < -20.0, "50 Hz {}", gain_at(50.0));
    // analytic response agrees
    let mut eq = crate::effects::Eq::default();
    eq.configure_bands(RATE, &e.params, 0.0);
    assert!((eq.response_db(1000.0, RATE) - 6.0).abs() < 0.3);
    // shelves
    let e = fx("audio.eq", &[("low_gain", num(-12.0)), ("high_gain", num(9.0))]);
    let out = offline(&e, &tone_buf(30.0, 0.25, 1.0));
    assert!((lin_to_db(rms(&out, 0.5, 1.0, 0) / (0.25 / 2f64.sqrt())) + 12.0).abs() < 0.5);
    let out = offline(&e, &tone_buf(18000.0, 0.25, 1.0));
    assert!((lin_to_db(rms(&out, 0.5, 1.0, 0) / (0.25 / 2f64.sqrt())) - 9.0).abs() < 0.5);
}

#[test]
fn compressor_steady_state_gain_reduction() {
    let e = fx(
        "audio.compressor",
        &[("threshold", num(-20.0)), ("ratio", num(4.0)), ("knee", num(0.0)), ("attack", num(1.0)), ("release", num(100.0)), ("makeup", num(0.0))],
    );
    let out = offline(&e, &tone_buf(1000.0, 0.5, 2.0));
    // -6 dBFS peak, 14 dB over threshold, 4:1 => 10.5 dB reduction => -16.5 dBFS
    let pk = lin_to_db(peak(&out, 1.5, 2.0));
    assert!((pk + 16.5).abs() < 1.0, "peak {pk}");
    // below threshold: untouched
    let out = offline(&e, &tone_buf(1000.0, 0.05, 1.0));
    assert!((peak(&out, 0.5, 1.0) - 0.05).abs() < 0.002);
}

#[test]
fn limiter_never_exceeds_ceiling() {
    let e = fx("audio.limiter", &[("ceiling", num(-1.0)), ("lookahead", num(5.0)), ("input", num(6.0))]);
    let mut x = 99u32;
    let input: Vec<f32> = (0..RATE as usize * 2)
        .map(|i| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (x >> 8) as f32 / (1 << 24) as f32 - 0.5;
            let burst = if (i / 9000) % 3 == 0 { 4.0 } else { 0.3 };
            n * burst + sine(80.0, 0.8, i as f64 / RATE as f64)
        })
        .collect();
    let out = offline(&e, &input);
    let ceil = db_to_lin(-1.0) as f32;
    let mx = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(mx <= ceil + 1e-6, "max {mx} > {ceil}");
    assert!(mx > ceil * 0.9);
    let mut p = new_processor("audio.limiter").unwrap();
    p.configure(RATE, &e.params, 0.0);
    assert_eq!(p.latency(), 240);
}

#[test]
fn gate_closes_on_silence() {
    let e = fx("audio.gate", &[("threshold", num(-40.0)), ("hold", num(50.0)), ("release", num(50.0)), ("range", num(-80.0))]);
    let mut input = tone_buf(500.0, 0.5, 0.5);
    let hiss = db_to_lin(-70.0) as f32;
    input.extend((0..RATE as usize).flat_map(|i| {
        let v = if i % 2 == 0 { hiss } else { -hiss };
        [v, v]
    }));
    let out = offline(&e, &input);
    assert!((rms(&out, 0.2, 0.45, 0) - 0.5 / 2f64.sqrt()).abs() < 0.01);
    let tail = lin_to_db(rms(&out, 1.0, 1.5, 0));
    assert!(tail < -140.0, "gate tail {tail} dB");
}

#[test]
fn pitch_shift_effect_octave_up() {
    let e = fx("audio.pitch_shift", &[("semitones", num(12.0))]);
    let out = offline(&e, &tone_buf(440.0, 0.5, 2.0));
    let f = dominant_freq(&out, 0.5, 1.9);
    assert!((f / 880.0 - 1.0).abs() < 0.03, "pitch {f}");
    let e = fx("audio.pitch_shift", &[("semitones", num(-5.0))]);
    let out = offline(&e, &tone_buf(440.0, 0.5, 2.0));
    let f = dominant_freq(&out, 0.5, 1.9);
    let want = 440.0 * 2f64.powf(-5.0 / 12.0);
    assert!((f / want - 1.0).abs() < 0.03, "pitch {f} vs {want}");
}

#[test]
fn noise_reduction_lowers_floor_keeps_tone() {
    let mut x = 7u32;
    let mut noise = move || {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        ((x >> 8) as f32 / (1 << 24) as f32 - 0.5) * 0.07
    };
    // 1.5 s of noise, then noise + 1 kHz tone
    let secs = 5.0;
    let input: Vec<f32> = (0..(secs * RATE as f64) as usize)
        .flat_map(|i| {
            let t = i as f64 / RATE as f64;
            let tone = if t >= 1.5 { sine(1000.0, 0.3, t) } else { 0.0 };
            let (a, b) = (noise(), noise());
            [tone + a, tone + b]
        })
        .collect();
    let e = fx("audio.noise_reduction", &[("strength", num(1.0)), ("reduction", num(30.0))]);
    let mut out = offline(&e, &input);
    // compensate the processor latency before comparing
    let lat = {
        let mut p = new_processor("audio.noise_reduction").unwrap();
        p.configure(RATE, &e.params, 0.0);
        p.latency()
    };
    out.drain(..lat * 2);
    let band = |buf: &[f32], t0: f64, t1: f64, f_lo: f64, f_hi: f64| -> f64 {
        let a = (t0 * RATE as f64) as usize;
        let n = 32768usize;
        let mut planner = RealFftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let mut inp = fft.make_input_vec();
        for i in 0..n.min(((t1 - t0) * RATE as f64) as usize) {
            inp[i] = buf[(a + i) * 2] as f64 * (0.5 - 0.5 * (TAU * i as f64 / n as f64).cos());
        }
        let mut sp = fft.make_output_vec();
        fft.process(&mut inp, &mut sp).unwrap();
        let k0 = (f_lo * n as f64 / RATE as f64) as usize;
        let k1 = (f_hi * n as f64 / RATE as f64) as usize;
        10.0 * (sp[k0..k1].iter().map(|c| c.norm_sqr()).sum::<f64>()).log10()
    };
    let noise_in = band(&input, 3.0, 3.7, 3000.0, 15000.0);
    let noise_out = band(&out, 3.0, 3.7, 3000.0, 15000.0);
    let tone_in = band(&input, 3.0, 3.7, 980.0, 1020.0);
    let tone_out = band(&out, 3.0, 3.7, 980.0, 1020.0);
    assert!(noise_in - noise_out > 10.0, "noise floor only -{:.1} dB", noise_in - noise_out);
    assert!((tone_in - tone_out).abs() < 1.0, "tone changed {:.2} dB", tone_out - tone_in);
}

#[test]
fn latency_is_compensated_in_the_mixer() {
    let (mut p, s) = project(1);
    let path = wav("lat.wav", 2.0, |t| {
        let v = sine(300.0, 0.2, t);
        (v, v)
    });
    let m = add_media(&mut p, &path);
    seq_mut(&mut p, &s).tracks[0].clips.push(clip(&m, 0.0, 2.0, 0.0));
    let dry = render(&p, &s, 0.5, 0.5);
    // a limiter that never engages + 5 ms look-ahead must not shift the audio
    seq_mut(&mut p, &s).tracks[0].clips[0].audio_effects.push(fx("audio.limiter", &[("ceiling", num(0.0))]));
    seq_mut(&mut p, &s).tracks[0].effects.push(fx("audio.limiter", &[("ceiling", num(0.0)), ("lookahead", num(10.0))]));
    seq_mut(&mut p, &s).master_effects.push(fx("audio.limiter", &[("ceiling", num(0.0)), ("lookahead", num(2.0))]));
    let wet = render(&p, &s, 0.5, 0.5);
    let err = dry.iter().zip(&wet).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-4, "misaligned by up to {err}");
}

// ---------------------------------------------------------------- invariance

#[test]
fn block_size_invariance() {
    let (mut p, s) = project(4);
    let m = add_media(&mut p, &two_tone("inv.wav"));
    let n = dc_media(&mut p, "inv_dc.wav", 0.1, 4.0);
    {
        let sq = seq_mut(&mut p, &s);
        let mut a = clip(&m, 0.0, 0.6, 0.0);
        a.audio.fade_in = 0.1;
        let mut b = clip(&m, 0.6, 0.8, 0.6);
        b.transition_in = Some(Transition { kind: "x".into(), duration: 0.2, params: Default::default() });
        b.audio_effects.push(fx("audio.compressor", &[]));
        b.audio.volume_db.set_key(0.0, 0.0, Interp::Ease);
        b.audio.volume_db.set_key(0.5, -12.0, Interp::Linear);
        sq.tracks[0].clips.extend([a, b]);
        sq.tracks[0].effects.push(fx("audio.eq", &[("p1_gain", num(4.0))]));
        sq.tracks[0].effects.push(fx("audio.reverb", &[]));
        let mut c = clip(&m, 0.1, 0.9, 0.3);
        c.speed = 1.5.into();
        c.audio.preserve_pitch = true;
        sq.tracks[1].clips.push(c);
        sq.tracks[1].effects.push(fx("audio.pitch_shift", &[("semitones", num(3.0))]));
        let mut d = clip(&m, 0.0, 1.0, 0.0);
        d.speed.set_key(0.0, 0.5, Interp::Linear);
        d.speed.set_key(1.0, 2.0, Interp::Ease);
        d.audio.preserve_pitch = false;
        sq.tracks[2].clips.push(d);
        sq.tracks[2].effects.push(fx("audio.delay", &[]));
        sq.tracks[2].effects.push(fx("audio.chorus", &[]));
        let mut e = clip(&n, 0.0, 1.0, 0.0);
        e.audio_effects.push(fx("audio.noise_reduction", &[]));
        sq.tracks[3].clips.push(e);
        sq.master_effects.push(fx("audio.limiter", &[("ceiling", num(-3.0))]));
        sq.master_effects.push(fx("audio.phaser", &[]));
    }
    let pool = MediaPool::default();
    let mut m1 = Mixer::new();
    let whole = m1.render(&p, &s, 0.0, RATE as usize, RATE, &pool);
    let mut m2 = Mixer::new();
    let mut parts = Vec::with_capacity(whole.len());
    for k in 0..100 {
        parts.extend(m2.render(&p, &s, k as f64 * 0.01, 480, RATE, &pool));
    }
    let err = whole.iter().zip(&parts).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-4, "block-size dependent: {err}");
    assert!(peak(&whole, 0.0, 1.0) > 0.05);
    // a seek (discontinuity) resets state: rendering from 0.5 equals a fresh mixer from 0.5
    let mut m3 = Mixer::new();
    let fresh = m3.render(&p, &s, 0.5, 4800, RATE, &pool);
    let seeked = m2.render(&p, &s, 0.5, 4800, RATE, &pool);
    let err = fresh.iter().zip(&seeked).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-4, "seek not reset: {err}");
}

// ---------------------------------------------------------------- analysis

#[test]
fn lufs_of_full_scale_sine() {
    let left_only: Vec<f32> = (0..RATE as usize * 5).flat_map(|i| [sine(1000.0, 1.0, i as f64 / RATE as f64), 0.0]).collect();
    let l = analysis::integrated_lufs(&left_only, RATE);
    assert!((l + 3.01).abs() < 0.05, "{l}");
    let both = tone_buf(1000.0, 1.0, 5.0);
    let l2 = analysis::loudness(&both, RATE);
    assert!(l2.integrated.abs() < 0.05, "{}", l2.integrated);
    assert!((l2.momentary_max - l2.integrated).abs() < 0.05);
    assert!(l2.true_peak_db.abs() < 0.1 && l2.sample_peak_db.abs() < 0.01);
    assert!((analysis::normalize_gain(&both, RATE, -23.0) + 23.0).abs() < 0.05);
    assert!(analysis::integrated_lufs(&vec![0.0; 96000], RATE).is_infinite());
}

#[test]
fn true_peak_and_clipping() {
    // fs/4 sine with a 45° phase: samples at ±0.707, true peak 1.0
    let x: Vec<f32> = (0..48000).flat_map(|i| {
        let v = (i as f64 * std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_4).sin() as f32;
        [v, v]
    }).collect();
    assert!((analysis::sample_peak(&x) - 0.7071).abs() < 1e-3);
    assert!((analysis::true_peak(&x, RATE) - 1.0).abs() < 0.02);
    let mut c = tone_buf(100.0, 0.5, 1.0);
    for i in 24000..24100 {
        c[i * 2] = 1.0;
    }
    let r = analysis::clipping_ranges(&c, RATE, 0.999);
    assert_eq!(r.len(), 1);
    assert!((r[0].0 - 0.5).abs() < 1e-3 && (r[0].1 - (24100.0 / 48000.0)).abs() < 1e-3);
}

#[test]
fn silence_ranges_detected() {
    let mut b = tone_buf(300.0, 0.3, 1.0);
    b.extend(vec![0.0f32; RATE as usize * 2]);
    b.extend(tone_buf(300.0, 0.3, 1.0));
    let r = analysis::silence_ranges(&b, RATE, -50.0, 0.3, 0.1);
    assert_eq!(r.len(), 1, "{r:?}");
    assert!((r[0].0 - 1.1).abs() < 0.02 && (r[0].1 - 1.9).abs() < 0.02, "{r:?}");
    let env = analysis::rms_envelope(&b, RATE, 0.1);
    assert_eq!(env.len(), 30);
    assert!(env[15] == 0.0 && (env[5] as f64 - 0.3 / 2f64.sqrt()).abs() < 0.01);
}

#[test]
fn bpm_of_click_track() {
    let click = |t: f64| -> f32 {
        let ph = t % 0.5;
        if ph < 0.01 { (sine(2000.0, 0.8, ph) as f64 * (-ph * 400.0).exp()) as f32 } else { 0.0 }
    };
    let b: Vec<f32> = (0..RATE as usize * 10).flat_map(|i| {
        let v = click(i as f64 / RATE as f64);
        [v, v]
    }).collect();
    let tp = analysis::tempo(&b, RATE).unwrap();
    assert!((tp.bpm - 120.0).abs() < 1.0, "bpm {}", tp.bpm);
    assert!(tp.beats.len() >= 18);
    let on = analysis::onsets(&b, RATE);
    assert!((on.len() as i64 - 20).abs() <= 1, "{} onsets", on.len());
    for w in on.windows(2) {
        assert!((w[1] - w[0] - 0.5).abs() < 0.02);
    }
}

#[test]
fn auto_duck_keyframes() {
    // speech 1.0..2.0 and 2.2..3.0 (short pause is bridged), silence elsewhere
    let b: Vec<f32> = (0..RATE as usize * 5).flat_map(|i| {
        let t = i as f64 / RATE as f64;
        let on = (1.0..2.0).contains(&t) || (2.2..3.0).contains(&t);
        let v = if on { sine(200.0, 0.3, t) } else { 0.0 };
        [v, v]
    }).collect();
    let o = analysis::DuckOptions::default();
    let k = analysis::auto_duck(&b, RATE, &o);
    assert_eq!(k.len(), 4, "{k:?}");
    assert!((k[0].0 - 0.85).abs() < 0.02 && k[0].1 == 0.0);
    assert!((k[1].0 - 1.0).abs() < 0.02 && k[1].1 == -12.0);
    assert!((k[2].0 - 3.0).abs() < 0.02 && k[2].1 == -12.0);
    assert!((k[3].0 - 3.4).abs() < 0.02 && k[3].1 == 0.0);
}

// ---------------------------------------------------------------- player

#[test]
fn silent_clock_player_advances() {
    let (mut p, s) = project(1);
    let m = dc_media(&mut p, "pl.wav", 0.2, 3.0);
    seq_mut(&mut p, &s).tracks[0].clips.push(clip(&m, 0.0, 3.0, 0.0));
    let player = crate::Player::new_silent(Arc::new(MediaPool::default())).unwrap();
    assert!(player.output_device_name().is_none());
    player.set_project(Arc::new(p.clone()), &s);
    player.play_from(1.0);
    assert!(player.is_playing());
    std::thread::sleep(std::time::Duration::from_millis(400));
    let pos = player.position();
    assert!(pos > 1.2 && pos < 1.6, "position {pos}");
    let mt = player.meters();
    assert!(mt.master.peak() > -20.0, "meters {:?}", mt.master);
    // project swap mid-play keeps the clock running
    player.set_project(Arc::new(p.clone()), &s);
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(player.position() > pos);
    player.pause();
    let p1 = player.position();
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!((player.position() - p1).abs() < 1e-9);
    assert!(!player.is_playing());
    // shuttle backwards at 2x
    player.set_rate(-2.0);
    player.play();
    std::thread::sleep(std::time::Duration::from_millis(300));
    let p2 = player.position();
    assert!(p2 < p1 - 0.2, "reverse shuttle {p1} -> {p2}");
    // loop
    player.set_rate(1.0);
    player.set_loop(Some((0.5, 0.7)));
    player.play_from(0.5);
    std::thread::sleep(std::time::Duration::from_millis(600));
    let p3 = player.position();
    assert!((0.5..0.7 + 1e-6).contains(&p3), "loop {p3}");
    player.seek(2.0);
    std::thread::sleep(std::time::Duration::from_millis(50));
    drop(player);
}

/// Opens the real default output device (muted). Ignored: needs audio hardware.
#[test]
#[ignore]
fn device_player_smoke() {
    let (mut p, s) = project(1);
    let m = dc_media(&mut p, "dev.wav", 0.2, 3.0);
    seq_mut(&mut p, &s).tracks[0].clips.push(clip(&m, 0.0, 3.0, 0.0));
    let player = crate::Player::new(Arc::new(MediaPool::default())).unwrap();
    player.set_volume(0.0);
    println!("device: {:?} @ {} Hz", player.output_device_name(), player.sample_rate());
    player.set_project(Arc::new(p), &s);
    player.play_from(0.0);
    std::thread::sleep(std::time::Duration::from_millis(600));
    let pos = player.position();
    println!("position after 600 ms: {pos:.3}");
    assert!(pos > 0.3 && pos < 0.8, "position {pos}");
}

// ---------------------------------------------------------------- performance

#[test]
#[ignore]
fn perf_ten_tracks() {
    let (mut p, s) = project(10);
    let m = add_media(&mut p, &two_tone("perf.wav"));
    for (i, t) in seq_mut(&mut p, &s).tracks.iter_mut().enumerate() {
        let mut c = clip(&m, 0.0, 4.0, 0.0);
        c.audio_effects.push(fx("audio.eq", &[("p1_gain", num(3.0)), ("high_gain", num(-2.0))]));
        c.audio_effects.push(fx("audio.compressor", &[]));
        t.clips.push(c);
        t.pan = i as f64 / 10.0 - 0.5;
        if i % 3 == 0 {
            t.effects.push(fx("audio.reverb", &[]));
        }
    }
    seq_mut(&mut p, &s).master_effects.push(fx("audio.limiter", &[]));
    let pool = MediaPool::default();
    let mut mx = Mixer::new();
    let mut out = vec![0.0f32; 512 * 2];
    // warm up decoders/caches
    for k in 0..400 {
        mx.render_into(&p, &s, k as f64 * 512.0 / RATE as f64, RATE, &pool, &mut out);
    }
    let blocks = 4 * RATE as usize / 512;
    let t0 = std::time::Instant::now();
    for k in 0..blocks {
        mx.render_into(&p, &s, k as f64 * 512.0 / RATE as f64, RATE, &pool, &mut out);
    }
    let el = t0.elapsed().as_secs_f64();
    let audio = (blocks * 512) as f64 / RATE as f64;
    println!("10 tracks x 512 frames (EQ + compressor per clip, 4 reverbs, master limiter): {:.1}x realtime ({:.3} ms per block)", audio / el, el * 1000.0 / blocks as f64);
}
