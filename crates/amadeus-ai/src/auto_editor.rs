//! Analysis gathering and the full automatic edit pipeline
//! ("Edite esse vídeo para ficar dinâmico, com cortes rápidos, zooms,
//! legendas e música").
//!
//! [`analyze_media`] collects what the operations need (silences, audio
//! features, loudness, transcript, scenes, beats, subjects) in a background
//! job; [`auto_edit`] then builds a NEW editable sequence from it.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use amadeus_core::model::*;

use crate::analysis::{self, AudioFeatures, BeatInfo, CutSpan, SceneCut, SceneOpts, SilenceOpts, Span};
use crate::edit_ops::{self, Aspect, CaptionPreset, CutOptions, DuckOpts, LookOpts, ZoomOpts};
use crate::jobs::{self, JobCtx};
use crate::separation::Stems;
use crate::transcribe::{self, Transcript, TranscribeOptions};
use crate::vision::{self, ReframeOpts, Stabilization, SubjectPoint};

/// Everything known about one media item. Times are source times.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaAnalysis {
    pub media_id: String,
    pub path: String,
    pub duration: f64,
    pub silences: Option<Vec<Span>>,
    /// 10 ms hop features (rms, flatness, onset flux)
    pub features: Option<AudioFeatures>,
    pub loudness_lufs: Option<f64>,
    pub transcript: Option<Transcript>,
    pub scenes: Option<Vec<SceneCut>>,
    pub beats: Option<BeatInfo>,
    pub bursts: Option<Vec<Span>>,
    pub subjects: Option<Vec<SubjectPoint>>,
    pub stabilization: Option<Stabilization>,
    pub stems: Option<Stems>,
}

impl MediaAnalysis {
    /// Silences recomputed from the stored loudness profile with other options.
    pub fn silences_with(&self, o: &SilenceOpts) -> Option<Vec<Span>> {
        match &self.features {
            Some(f) => Some(analysis::silences_from_levels(&f.rms_db, f.hop, self.duration, o)),
            None => self.silences.clone(),
        }
    }

    /// Filler/repeat/bad-take cuts from the transcript.
    pub fn transcript_cuts(&self, fillers: bool, weak_fillers: bool, repeats: bool, bad_takes: bool) -> Vec<CutSpan> {
        let Some(t) = &self.transcript else { return vec![] };
        let words = t.words();
        let mut out = vec![];
        if fillers {
            out.extend(analysis::find_fillers(&words, weak_fillers, &t.language).into_iter().map(|h| CutSpan { start: h.start, end: h.end, reason: format!("vício de linguagem \"{}\"", h.text) }));
        }
        if repeats {
            out.extend(analysis::find_repeats(&words));
        }
        if bad_takes {
            out.extend(analysis::find_bad_takes(t));
        }
        out
    }

    /// Scored moments (source time).
    pub fn moments(&self, window: f64, hop: f64) -> Vec<analysis::Moment> {
        let words = self.transcript.as_ref().map(|t| t.words()).unwrap_or_default();
        let scenes: Vec<f64> = self.scenes.as_ref().map(|s| s.iter().map(|c| c.t).collect()).unwrap_or_default();
        let avoid: Vec<Span> = self.silences.clone().unwrap_or_default().into_iter().filter(|s| s.1 - s.0 > 1.5).collect();
        let bursts = self.bursts.clone().unwrap_or_default();
        analysis::score_moments(&analysis::MomentInputs { duration: self.duration, features: self.features.as_ref(), words: &words, scene_cuts: &scenes, bursts: &bursts, avoid: &avoid }, window, hop)
    }
}

/// Analysis results per media id.
pub type AnalysisSet = BTreeMap<String, MediaAnalysis>;

/// What an operation needs analysed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Needs {
    /// silences, features, loudness, bursts
    pub audio: bool,
    pub transcript: bool,
    pub scenes: bool,
    /// beats of music media
    pub beats: bool,
    pub subjects: bool,
    pub stabilization: bool,
    pub stems: bool,
}

impl Needs {
    pub fn union(self, o: Needs) -> Needs {
        Needs {
            audio: self.audio || o.audio,
            transcript: self.transcript || o.transcript,
            scenes: self.scenes || o.scenes,
            beats: self.beats || o.beats,
            subjects: self.subjects || o.subjects,
            stabilization: self.stabilization || o.stabilization,
            stems: self.stems || o.stems,
        }
    }
    pub fn any(&self) -> bool {
        self.audio || self.transcript || self.scenes || self.beats || self.subjects || self.stabilization || self.stems
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalyzeOptions {
    pub silence: SilenceOpts,
    pub transcribe: TranscribeOptions,
    pub scene: SceneOpts,
    pub subject_step: f64,
    /// try the face sidecar before the saliency fallback
    pub faces: bool,
    pub stabilize_smooth_secs: f64,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        AnalyzeOptions { silence: SilenceOpts::default(), transcribe: TranscribeOptions::default(), scene: SceneOpts::default(), subject_step: 0.25, faces: true, stabilize_smooth_secs: 1.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct AudioPass {
    features: AudioFeatures,
    loudness: Option<f64>,
}

/// Decode the audio once (16 kHz) and compute features + loudness. Cached.
fn audio_pass(pool: &amadeus_media::MediaPool, path: &str, dur: f64, ctx: &JobCtx, p0: f32, p1: f32) -> Result<AudioPass> {
    jobs::cached("audio", path, "v1|16000|0.01", || {
        let rate = 16000u32;
        let total = (dur * rate as f64) as usize;
        let chunk = rate as usize * 30;
        let mut mono = Vec::with_capacity(total);
        let mut meter = analysis::LoudnessMeter::new(rate);
        let mut done = 0;
        while done < total {
            ctx.check()?;
            let n = chunk.min(total - done);
            let st = pool.audio(path, done as f64 / rate as f64, n, rate);
            meter.push(&st);
            mono.extend(st.chunks_exact(2).map(|c| 0.5 * (c[0] + c[1])));
            done += n;
            ctx.set_progress(p0 + (p1 - p0) * 0.7 * done as f32 / total.max(1) as f32);
        }
        ctx.set_status("Calculando energia e batidas…");
        let features = analysis::audio_features(&mono, rate, 0.01);
        Ok(AudioPass { features, loudness: meter.integrated() })
    })
}

/// Analyse one media item. Steps that fail for missing optional backends
/// (Python, models) are reported in `warnings` instead of failing the job.
pub fn analyze_media(pool: &Arc<amadeus_media::MediaPool>, m: &MediaItem, needs: &Needs, o: &AnalyzeOptions, ctx: &JobCtx, warnings: &mut Vec<String>) -> Result<MediaAnalysis> {
    let mut a = MediaAnalysis { media_id: m.id.clone(), path: m.path.clone(), duration: m.duration, ..Default::default() };
    let name = if m.name.is_empty() { m.path.clone() } else { m.name.clone() };
    let audio_needed = needs.audio || needs.beats || needs.transcript;
    if m.has_audio && audio_needed {
        ctx.set_status(format!("Analisando áudio de {name}…"));
        let ap = audio_pass(pool, &m.path, m.duration, ctx, 0.0, 0.25)?;
        a.silences = Some(analysis::silences_from_levels(&ap.features.rms_db, ap.features.hop, m.duration, &o.silence));
        a.bursts = Some(analysis::detect_bursts(&ap.features));
        a.loudness_lufs = ap.loudness;
        if needs.beats {
            a.beats = Some(analysis::beats_from_envelope(&ap.features.flux, ap.features.hop));
        }
        a.features = Some(ap.features);
    }
    ctx.check()?;
    if m.has_audio && needs.transcript {
        ctx.set_status(format!("Transcrevendo {name}…"));
        let sub = JobCtx::new();
        // forward progress/cancel between the parent and the sub job
        let r = std::thread::scope(|s| {
            let h = s.spawn(|| transcribe::transcribe(pool, &m.path, m.duration, &o.transcribe, &sub));
            while !h.is_finished() {
                if ctx.is_cancelled() {
                    sub.cancel();
                }
                ctx.set_progress(0.25 + 0.5 * sub.progress());
                let st = sub.status();
                if !st.is_empty() {
                    ctx.set_status(st);
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("panic na transcrição")))
        });
        match r {
            Ok(t) => a.transcript = Some(t),
            Err(e) if jobs::is_cancelled(&e) => return Err(e),
            Err(e) => warnings.push(format!("Transcrição indisponível para {name}: {e:#}")),
        }
    }
    ctx.check()?;
    let visual = m.has_video && m.kind == MediaKind::Video;
    if visual && needs.scenes {
        ctx.set_status(format!("Detectando cenas em {name}…"));
        let sc = jobs::cached("scenes", &m.path, &format!("{:?}", o.scene), || {
            let mut fp = analysis::PoolFrames::new(pool.clone(), m.clone(), 160);
            let mut prog = |p: f32| {
                ctx.set_progress(0.75 + 0.1 * p);
                !ctx.is_cancelled()
            };
            let r = analysis::detect_scenes(&mut fp, 0.0, m.duration, &o.scene, &mut prog);
            ctx.check()?;
            Ok(r)
        })?;
        a.scenes = Some(sc);
    }
    if visual && needs.subjects {
        ctx.set_status(format!("Procurando o assunto principal em {name}…"));
        let mut pts = None;
        if o.faces {
            match vision::detect_faces_sidecar(&m.path, o.subject_step, o.transcribe.python.as_deref(), ctx) {
                Ok(r) => {
                    let s = vision::subjects_from_faces(&r);
                    if s.len() * 4 >= r.frames.len().max(1) {
                        pts = Some(s);
                    }
                }
                Err(e) if jobs::is_cancelled(&e) => return Err(e),
                Err(e) => warnings.push(format!("Detecção de rostos indisponível ({e:#}); usando saliência")),
            }
        }
        if pts.is_none() {
            let s = jobs::cached("saliency", &m.path, &format!("{}", o.subject_step), || {
                let mut fp = analysis::PoolFrames::new(pool.clone(), m.clone(), 192);
                let mut prog = |p: f32| {
                    ctx.set_progress(0.85 + 0.1 * p);
                    !ctx.is_cancelled()
                };
                let r = vision::saliency_path(&mut fp, 0.0, m.duration, o.subject_step, &mut prog);
                ctx.check()?;
                Ok(r)
            })?;
            pts = Some(s);
        }
        a.subjects = pts;
    }
    if visual && needs.stabilization {
        ctx.set_status(format!("Estabilizando {name}…"));
        let step = 1.0 / if m.fps > 0.0 { m.fps } else { 30.0 };
        let path = jobs::cached("campath", &m.path, &format!("{step:.5}"), || {
            let mut fp = analysis::PoolFrames::new(pool.clone(), m.clone(), 256);
            let mut prog = |p: f32| {
                ctx.set_progress(0.85 + 0.15 * p);
                !ctx.is_cancelled()
            };
            let r = vision::estimate_camera_path(&mut fp, 0.0, m.duration, step, 256, &mut prog);
            ctx.check()?;
            Ok(r)
        })?;
        a.stabilization = Some(vision::stabilize(&path, o.stabilize_smooth_secs, 1.0));
    }
    if m.has_audio && needs.stems {
        let so = crate::separation::SeparateOptions { python: o.transcribe.python.clone(), ..Default::default() };
        match crate::separation::separate(pool, &m.path, m.duration, &so, ctx) {
            Ok(s) => a.stems = Some(s),
            Err(e) if jobs::is_cancelled(&e) => return Err(e),
            Err(e) => warnings.push(format!("Separação de voz indisponível para {name}: {e:#}")),
        }
    }
    Ok(a)
}

/// Media ids used by clips of the active sequence (main media first).
pub fn sequence_media(project: &Project) -> Vec<String> {
    let seq = project.seq();
    let mut dur: BTreeMap<String, f64> = BTreeMap::new();
    for (_, c) in seq.all_clips() {
        if let Some(m) = &c.media_id {
            *dur.entry(m.clone()).or_default() += c.duration;
        }
    }
    let mut v: Vec<(String, f64)> = dur.into_iter().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    v.into_iter().map(|x| x.0).collect()
}

/// Media that look like music: audio-only items, or anything on a "music" track.
pub fn is_music_media(project: &Project, id: &str) -> bool {
    let on_music_track = project.seq().tracks.iter().any(|t| t.role == "music" && t.clips.iter().any(|c| c.media_id.as_deref() == Some(id)));
    on_music_track || project.media.get(id).map(|m| m.kind == MediaKind::Audio && (m.tags.iter().any(|t| t == "music" || t == "música") || m.folder.to_lowercase().contains("músic") || m.folder.to_lowercase().contains("music"))).unwrap_or(false)
}

/// First music candidate of the project not used in the sequence: audio-only
/// media tagged/filed as music, else any audio-only media.
pub fn find_music(project: &Project) -> Option<String> {
    let used = sequence_media(project);
    let audio: Vec<&MediaItem> = project.media.values().filter(|m| m.kind == MediaKind::Audio && !m.tags.iter().any(|t| t.starts_with("ia:stem"))).collect();
    audio.iter().find(|m| is_music_media(project, &m.id) && !used.contains(&m.id)).or_else(|| audio.iter().find(|m| !used.contains(&m.id))).map(|m| m.id.clone())
}

/// Analyse every media item the given needs apply to: speech media of the
/// sequence (and `extra` items, e.g. a chosen music track for beats).
pub fn analyze_project(pool: &Arc<amadeus_media::MediaPool>, project: &Project, needs: Needs, extra: &[String], o: &AnalyzeOptions, ctx: &JobCtx) -> Result<(AnalysisSet, Vec<String>)> {
    let mut ids = sequence_media(project);
    for e in extra {
        if !ids.contains(e) {
            ids.push(e.clone());
        }
    }
    let mut set = AnalysisSet::new();
    let mut warnings = vec![];
    let n = ids.len().max(1);
    for (i, id) in ids.iter().enumerate() {
        let Some(m) = project.media.get(id) else { continue };
        let music = is_music_media(project, id) || extra.contains(id) && m.kind == MediaKind::Audio;
        let nd = if music {
            Needs { audio: needs.audio || needs.beats, beats: needs.beats, ..Default::default() }
        } else {
            Needs { beats: false, ..needs }
        };
        if !nd.any() {
            continue;
        }
        let sub = JobCtx::new();
        let r = std::thread::scope(|s| {
            let h = s.spawn(|| {
                let mut w = vec![];
                analyze_media(pool, m, &nd, o, &sub, &mut w).map(|a| (a, w))
            });
            while !h.is_finished() {
                if ctx.is_cancelled() {
                    sub.cancel();
                }
                ctx.set_progress((i as f32 + sub.progress()) / n as f32);
                ctx.set_status(sub.status());
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("panic na análise")))
        })?;
        warnings.extend(r.1);
        set.insert(id.clone(), r.0);
    }
    Ok((set, warnings))
}

// ------------------------------------------------------------------ auto edit

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Pace {
    Calm,
    #[default]
    Normal,
    Fast,
}

impl Pace {
    pub fn silence_opts(self, base: &SilenceOpts) -> SilenceOpts {
        let (min, pad) = match self {
            Pace::Calm => (0.9, 0.2),
            Pace::Normal => (0.5, 0.12),
            Pace::Fast => (0.28, 0.07),
        };
        SilenceOpts { min_silence: min, padding: pad, ..base.clone() }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoEditOptions {
    pub pace: Pace,
    pub remove_silences: bool,
    pub remove_fillers: bool,
    pub remove_bad_takes: bool,
    pub captions: Option<CaptionPreset>,
    pub zooms: bool,
    /// average seconds between punch-ins
    pub zoom_every: f64,
    /// music media id; None = find one in the project when `music` is set
    pub music_media: Option<String>,
    pub music: bool,
    pub music_volume_db: f64,
    pub duck: bool,
    pub sync_to_beats: bool,
    pub transitions: bool,
    pub aspect: Option<Aspect>,
    pub target_duration: Option<f64>,
    pub look: bool,
    pub name: String,
}

impl Default for AutoEditOptions {
    fn default() -> Self {
        AutoEditOptions {
            pace: Pace::Fast,
            remove_silences: true,
            remove_fillers: true,
            remove_bad_takes: true,
            captions: Some(CaptionPreset::MrBeast),
            zooms: true,
            zoom_every: 4.0,
            music_media: None,
            music: true,
            music_volume_db: -16.0,
            duck: true,
            sync_to_beats: true,
            transitions: true,
            aspect: None,
            target_duration: None,
            look: false,
            name: "Edição automática".into(),
        }
    }
}

impl AutoEditOptions {
    pub fn needs(&self) -> Needs {
        Needs {
            audio: true,
            transcript: self.remove_fillers || self.remove_bad_takes || self.captions.is_some() || self.zooms,
            scenes: self.transitions,
            beats: self.music && self.sync_to_beats,
            subjects: self.aspect.is_some(),
            stabilization: false,
            stems: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AutoEditReport {
    pub sequence_id: String,
    /// what was done, in Portuguese, one line per step
    pub steps: Vec<String>,
    pub original_duration: f64,
    pub final_duration: f64,
}

fn fmt_secs(s: f64) -> String {
    if s >= 60.0 {
        format!("{}min{:02}s", (s / 60.0).floor() as i64, (s % 60.0).round() as i64)
    } else {
        format!("{s:.1}s")
    }
}

/// Speech media of the active sequence that have analysis.
fn speech_media(project: &Project, analysis: &AnalysisSet) -> Vec<String> {
    sequence_media(project).into_iter().filter(|id| !is_music_media(project, id) && analysis.get(id).map(|a| a.silences.is_some() || a.transcript.is_some()).unwrap_or(false)).collect()
}

/// Crop paths for a target aspect from the analysed subjects.
pub fn crop_paths(project: &Project, analysis: &AnalysisSet, aspect: Aspect) -> BTreeMap<String, vision::CropPath> {
    let mut out = BTreeMap::new();
    for (id, a) in analysis {
        let (Some(subj), Some(m)) = (&a.subjects, project.media.get(id)) else { continue };
        if m.width == 0 || m.height == 0 {
            continue;
        }
        out.insert(id.clone(), vision::reframe_path(subj, 0.0, m.duration, m.width as f64, m.height as f64, aspect.ratio(), &ReframeOpts::default()));
    }
    out
}

/// Remove transcript-based cuts (fillers, repeats, bad takes) in the active sequence.
pub fn apply_transcript_cuts(project: &mut Project, analysis: &AnalysisSet, fillers: bool, weak: bool, repeats: bool, bad_takes: bool) -> (usize, f64) {
    let ids = speech_media(project, analysis);
    let (mut n, mut secs) = (0, 0.0);
    for id in ids {
        let cuts = analysis[&id].transcript_cuts(fillers, weak, repeats, bad_takes);
        if cuts.is_empty() {
            continue;
        }
        let spans: Vec<Span> = cuts.iter().map(|c| (c.start, c.end)).collect();
        let r = edit_ops::remove_source_ranges(project.seq_mut(), &id, &spans, &CutOptions::default());
        n += cuts.len();
        secs += r.removed_secs;
    }
    (n, secs)
}

/// Silence removal on the active sequence using the analysis.
pub fn apply_silence_cut(project: &mut Project, analysis: &AnalysisSet, o: &SilenceOpts) -> edit_ops::CutReport {
    let mut sil = BTreeMap::new();
    for id in speech_media(project, analysis) {
        let a = &analysis[&id];
        if let Some(s) = a.silences_with(o) {
            sil.insert(id, (s, a.duration));
        }
    }
    edit_ops::remove_silences(project.seq_mut(), &sil, &CutOptions::default())
}

/// Timeline words of all speech media (for captions and emphasis).
pub fn timeline_words(project: &Project, analysis: &AnalysisSet) -> Vec<transcribe::WordT> {
    let mut words = vec![];
    for id in speech_media(project, analysis) {
        if let Some(t) = &analysis[&id].transcript {
            words.extend(edit_ops::words_to_timeline(project.seq(), &id, &t.words()));
        }
    }
    words.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    words
}

/// Mean loudness (dB) of each timeline word, from the media features.
fn word_loudness(project: &Project, analysis: &AnalysisSet, words: &[transcribe::WordT]) -> Option<Vec<f32>> {
    let ids = speech_media(project, analysis);
    let id = ids.first()?;
    let f = analysis[id].features.as_ref()?;
    let seq = project.seq();
    Some(
        words
            .iter()
            .map(|w| {
                let mid = 0.5 * (w.start + w.end);
                // timeline -> source through the clip under the word
                let src = seq.all_clips().find(|(_, c)| c.media_id.as_deref() == Some(id.as_str()) && c.contains(mid)).map(|(_, c)| c.source_time(mid));
                src.map(|s| f.rms_db[f.index(s)]).unwrap_or(-60.0)
            })
            .collect(),
    )
}

/// Punch-in zooms at emphasis points (or evenly when there is no transcript).
pub fn apply_auto_zoom(project: &mut Project, analysis: &AnalysisSet, every: f64, o: &ZoomOpts) -> usize {
    let words = timeline_words(project, analysis);
    let dur = project.seq().duration();
    let max = ((dur / every.max(1.0)).ceil() as usize).max(1);
    let mut pts = if words.is_empty() {
        vec![]
    } else {
        let loud = word_loudness(project, analysis, &words);
        edit_ops::emphasis_points(&words, loud.as_deref(), every * 0.75, max)
    };
    if pts.len() < max / 2 {
        // fill with regular points at clip starts / every N s
        let mut t = every * 0.5;
        while t < dur - 0.5 {
            if pts.iter().all(|p| (p - t).abs() >= every * 0.6) {
                pts.push(t);
            }
            t += every;
        }
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    edit_ops::add_punch_ins(project.seq_mut(), &pts, o)
}

/// Music bed over the whole active sequence, ducked under the speech and
/// optionally with the main-track cuts snapped to its beats.
pub fn apply_music(project: &mut Project, analysis: &AnalysisSet, music_id: &str, volume_db: f64, duck: bool, beat_sync: bool) -> Vec<String> {
    let mut steps = vec![];
    let Some(m) = project.media.get(music_id).cloned() else { return steps };
    let dur = project.seq().duration();
    if beat_sync {
        if let Some(b) = analysis.get(music_id).and_then(|a| a.beats.as_ref()) {
            if !b.beats.is_empty() && b.confidence > 0.05 {
                // the bed starts at 0 with source 0 and loops every media duration
                let mut beats = vec![];
                let mut off = 0.0;
                while off < dur {
                    beats.extend(b.beats.iter().map(|t| t + off).filter(|t| *t < dur));
                    off += m.duration.max(1.0);
                }
                let n = edit_ops::snap_cuts_to_beats(project, &beats, 0.25);
                steps.push(format!("{n} cortes alinhados às batidas ({:.0} BPM)", b.bpm));
            }
        }
    }
    let dur = project.seq().duration();
    let seq = project.seq_mut();
    let ids = edit_ops::add_music_bed(seq, &m, 0.0, dur, volume_db);
    steps.push(format!("Música \"{}\" adicionada ({} clipe(s), {volume_db:.0} dB)", m.name, ids.len()));
    if duck {
        let mut sil = BTreeMap::new();
        for id in speech_media(project, analysis) {
            if let Some(s) = &analysis[&id].silences {
                sil.insert(id.clone(), (s.clone(), analysis[&id].duration));
            }
        }
        let speech = edit_ops::speech_timeline(project.seq(), &sil);
        let seq = project.seq_mut();
        let ti = edit_ops::music_track(seq);
        let k = edit_ops::auto_duck(seq, ti, &speech, &DuckOpts::default());
        steps.push(format!("Ducking automático: música abaixa {:.0} dB durante a fala ({k} keyframes)", DuckOpts::default().duck_db.abs()));
    }
    steps
}

/// Keep only the best-scoring clips of the main track until the sequence fits
/// `target` seconds.
fn fit_duration(project: &mut Project, analysis: &AnalysisSet, target: f64) -> f64 {
    let seq = project.seq();
    let Some(ti) = edit_ops::main_video_track(seq) else { return 0.0 };
    let mut scored: Vec<(f64, f64, f64)> = vec![];
    for c in &seq.tracks[ti].clips {
        let Some(a) = c.media_id.as_ref().and_then(|m| analysis.get(m)) else { continue };
        let ms = a.moments(2.0, 1.0);
        let s0 = c.source_in;
        let s1 = c.source_in + c.source_span();
        let sc: Vec<f64> = ms.iter().filter(|m| m.end > s0 && m.start < s1).map(|m| m.score).collect();
        let score = if sc.is_empty() { 0.0 } else { sc.iter().sum::<f64>() / sc.len() as f64 };
        scored.push((c.start, c.end(), score));
    }
    let mut total = seq.duration();
    scored.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
    let mut remove = vec![];
    for (s, e, _) in scored {
        if total <= target {
            break;
        }
        remove.push((s, e));
        total -= e - s;
    }
    let r = edit_ops::remove_ranges(project.seq_mut(), &remove, &CutOptions::default());
    r.removed_secs
}

/// The full pipeline: a NEW sequence (made active) cut from the active one.
pub fn auto_edit(project: &mut Project, analysis: &AnalysisSet, o: &AutoEditOptions) -> Result<AutoEditReport> {
    let src = project.seq().clone();
    if src.duration() <= 0.0 {
        anyhow::bail!("a sequência está vazia");
    }
    let mut rep = AutoEditReport { original_duration: src.duration(), ..Default::default() };
    let s = edit_ops::clone_sequence(&src, &o.name);
    let sid = s.id.clone();
    project.sequences.push(s);
    project.active_sequence = sid.clone();
    rep.steps.push(format!("Nova sequência \"{}\" criada a partir de \"{}\"", o.name, src.name));

    if o.remove_bad_takes || o.remove_fillers {
        let (n, secs) = apply_transcript_cuts(project, analysis, o.remove_fillers, false, o.remove_fillers, o.remove_bad_takes);
        if n > 0 {
            rep.steps.push(format!("{n} trechos removidos (takes ruins, repetições, vícios de linguagem): −{}", fmt_secs(secs)));
        }
    }
    if o.remove_silences {
        let so = o.pace.silence_opts(&SilenceOpts::default());
        let r = apply_silence_cut(project, analysis, &so);
        if r.ranges > 0 {
            rep.steps.push(format!("{} pausas removidas (mín. {:.2}s): −{}", r.ranges, so.min_silence, fmt_secs(r.removed_secs)));
        }
    }
    if let Some(t) = o.target_duration {
        if project.seq().duration() > t {
            let secs = fit_duration(project, analysis, t);
            rep.steps.push(format!("Trechos menos interessantes removidos para caber em {}: −{}", fmt_secs(t), fmt_secs(secs)));
        }
    }
    if o.transitions {
        // soft transitions only where the picture changes (scene cut or
        // a big jump in the source), never on jump cuts inside a sentence
        let seq = project.seq();
        let mut pts = vec![];
        if let Some(ti) = edit_ops::main_video_track(seq) {
            for w in seq.tracks[ti].clips.windows(2) {
                let jump = w[0].media_id != w[1].media_id || (w[1].source_in - (w[0].source_in + w[0].source_span())).abs() > 8.0;
                if jump && (w[0].end() - w[1].start).abs() < 1e-3 {
                    pts.push(w[1].start);
                }
            }
        }
        let n = edit_ops::add_transitions(project.seq_mut(), "cross_dissolve", 0.25, Some(&pts));
        if n > 0 {
            rep.steps.push(format!("{n} transições suaves em mudanças de cena"));
        }
    }
    let music_id = if o.music { o.music_media.clone().or_else(|| find_music(project)) } else { None };
    if let Some(mid) = &music_id {
        rep.steps.extend(apply_music(project, analysis, mid, o.music_volume_db, o.duck, o.sync_to_beats));
    } else if o.music {
        rep.steps.push("Nenhuma música encontrada no projeto — importe uma faixa de áudio para usar trilha".into());
    }
    if o.zooms {
        if edit_ops::main_video_track(project.seq()).is_some() {
            let n = apply_auto_zoom(project, analysis, o.zoom_every, &ZoomOpts::default());
            rep.steps.push(format!("{n} zooms (punch-in) em pontos de ênfase"));
        } else {
            rep.steps.push("Zooms ignorados: a sequência não tem vídeo".into());
        }
    }
    if let Some(p) = o.captions {
        let words = timeline_words(project, analysis);
        if words.is_empty() {
            rep.steps.push("Legendas não adicionadas: sem transcrição".into());
        } else {
            let r = edit_ops::add_captions(project.seq_mut(), &words, p, None);
            rep.steps.push(format!("{} legendas no estilo {}", r.lines, p.label()));
        }
    }
    if o.look {
        edit_ops::apply_cinematic_look(project.seq_mut(), &LookOpts::default());
        rep.steps.push("Look cinematográfico aplicado (camada de ajuste)".into());
    }
    if let Some(a) = o.aspect {
        if a != Aspect::Landscape || project.seq().width < project.seq().height {
            let crops = crop_paths(project, analysis, a);
            let id = edit_ops::make_short(project, a, None, &crops);
            rep.steps.push(format!("Versão {} criada com reenquadramento automático{}", a.label(), if crops.is_empty() { " (centralizado)" } else { "" }));
            rep.sequence_id = id;
        }
    }
    if rep.sequence_id.is_empty() {
        rep.sequence_id = sid;
    }
    let seq = project.seq();
    seq.check().map_err(anyhow::Error::msg)?;
    rep.final_duration = seq.duration();
    rep.steps.push(format!("Duração: {} → {}", fmt_secs(rep.original_duration), fmt_secs(rep.final_duration)));
    Ok(rep)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::transcribe::{Segment, WordT};

    /// A 30 s talking-head project with a fake transcript, silences and music.
    pub fn fake_project() -> (Project, AnalysisSet, String, String) {
        let mut p = Project::new("t", 1920, 1080, 30.0);
        let cam = MediaItem { name: "cam".into(), path: "cam.mp4".into(), duration: 30.0, width: 1920, height: 1080, fps: 30.0, has_video: true, has_audio: true, ..Default::default() };
        let cid = p.add_media(cam);
        p.insert_media(&cid, 0.0, None, amadeus_core::PlaceMode::Overwrite);
        let song = MediaItem { name: "song".into(), path: "song.mp3".into(), kind: MediaKind::Audio, duration: 20.0, has_audio: true, folder: "Músicas".into(), ..Default::default() };
        let sid = p.add_media(song);
        let mut segs = vec![];
        let sentences = [
            (0.5, "Olá pessoal, hoje vamos falar de edição"),
            (4.0, "ééé então"),
            (6.5, "Olá pessoal, hoje vamos falar de edição automática!"),
            (12.0, "isso economiza muito tempo"),
            (16.0, "e fica incrível no final!"),
            (22.0, "se inscreva no canal"),
        ];
        for (t0, text) in sentences {
            let words: Vec<WordT> = text.split_whitespace().enumerate().map(|(i, w)| WordT { start: t0 + i as f64 * 0.4, end: t0 + i as f64 * 0.4 + 0.35, word: w.into(), prob: 0.9 }).collect();
            let end = words.last().unwrap().end;
            segs.push(Segment { start: t0, end, text: text.into(), words, speaker: None });
        }
        let tr = Transcript { language: "pt".into(), segments: segs, engine: "fake".into() };
        // silences between sentences
        let mut sil = vec![];
        let mut last = 0.0;
        for s in &tr.segments {
            if s.start - last > 0.3 {
                sil.push((last + 0.05, s.start - 0.05));
            }
            last = s.end;
        }
        sil.push((last + 0.05, 30.0));
        let mut set = AnalysisSet::new();
        set.insert(cid.clone(), MediaAnalysis { media_id: cid.clone(), path: "cam.mp4".into(), duration: 30.0, silences: Some(sil), transcript: Some(tr), loudness_lufs: Some(-20.0), ..Default::default() });
        let beats: Vec<f64> = (0..40).map(|i| i as f64 * 0.5).collect();
        set.insert(sid.clone(), MediaAnalysis { media_id: sid.clone(), path: "song.mp3".into(), duration: 20.0, beats: Some(BeatInfo { bpm: 120.0, beats, onsets: vec![], confidence: 0.8 }), loudness_lufs: Some(-10.0), ..Default::default() });
        (p, set, cid, sid)
    }

    #[test]
    fn auto_edit_builds_valid_sequence() {
        let (mut p, set, _cid, sid) = fake_project();
        let src_id = p.active_sequence.clone();
        let rep = auto_edit(&mut p, &set, &AutoEditOptions::default()).unwrap();
        for s in &rep.steps {
            eprintln!("{s}");
        }
        assert_ne!(rep.sequence_id, src_id);
        assert_eq!(p.active_sequence, rep.sequence_id);
        let seq = p.seq();
        seq.check().unwrap();
        // source untouched
        assert!((p.sequence(&src_id).unwrap().duration() - 30.0).abs() < 1e-6);
        // bad take (first "Olá pessoal…") + filler + silences removed
        assert!(rep.final_duration < 20.0, "{}", rep.final_duration);
        // captions exist and contain no filler / bad take text
        let caps: Vec<String> = seq.tracks.iter().filter(|t| t.role == "subtitle").flat_map(|t| t.clips.iter()).map(|c| c.text.as_ref().unwrap().text.clone()).collect();
        assert!(!caps.is_empty());
        let all = caps.join(" ");
        assert!(!all.contains("ééé"), "{all}");
        assert_eq!(all.matches("Olá").count(), 1, "{all}");
        assert!(all.contains("automática!"));
        // zooms
        let main = edit_ops::main_video_track(seq).unwrap();
        assert!(seq.tracks[main].clips.iter().any(|c| c.transform.scale.is_animated()));
        // music bed with ducking
        let mt = seq.tracks.iter().find(|t| t.role == "music").unwrap();
        assert!(mt.clips.iter().all(|c| c.media_id.as_deref() == Some(sid.as_str())));
        assert!(mt.clips.iter().any(|c| c.audio.volume_db.is_animated()));
        assert!((mt.end() - seq.duration()).abs() < 1e-6);
        // linked A/V still in sync on every piece
        let v: Vec<&Clip> = seq.tracks[main].clips.iter().collect();
        for c in v {
            let a = seq.all_clips().find(|(t, x)| t.kind == TrackKind::Audio && t.role != "music" && x.link_id == c.link_id).map(|(_, x)| x).unwrap();
            assert!((a.start - c.start).abs() < 1e-6 && (a.source_in - c.source_in).abs() < 1e-6 && (a.duration - c.duration).abs() < 1e-6);
        }
    }

    #[test]
    fn auto_edit_vertical_short() {
        let (mut p, set, _, _) = fake_project();
        let o = AutoEditOptions { aspect: Some(Aspect::Vertical), music: false, ..Default::default() };
        let rep = auto_edit(&mut p, &set, &o).unwrap();
        let s = p.sequence(&rep.sequence_id).unwrap();
        assert_eq!((s.width, s.height), (1080, 1920));
        s.check().unwrap();
        assert_eq!(p.sequences.len(), 3);
    }
}

#[cfg(test)]
mod real_tests {
    use super::*;

    /// End-to-end on a real recording through `MediaPool` (probe → audio pass
    /// → faster-whisper → auto edit). Run with:
    /// `AMADEUS_TEST_SPEECH=path\to\speech.wav cargo test -p amadeus-ai -- --ignored real_file_pipeline --nocapture`
    #[test]
    #[ignore]
    fn real_file_pipeline() {
        let path = std::env::var("AMADEUS_TEST_SPEECH").expect("AMADEUS_TEST_SPEECH");
        let m = amadeus_media::probe(&path).expect("probe");
        let mut p = Project::new("real", 1920, 1080, 30.0);
        let id = p.add_media(m);
        p.insert_media(&id, 0.0, None, amadeus_core::PlaceMode::Overwrite);
        let pool = Arc::new(amadeus_media::MediaPool::default());
        let needs = AutoEditOptions { music: false, transitions: false, ..Default::default() }.needs();
        let ctx = JobCtx::new();
        let t0 = std::time::Instant::now();
        let (set, warnings) = analyze_project(&pool, &p, needs, &[], &AnalyzeOptions::default(), &ctx).expect("analysis");
        let a = &set[&id];
        eprintln!("analysis {:.1}s, warnings {warnings:?}", t0.elapsed().as_secs_f64());
        eprintln!("loudness {:?} LUFS, {} silences, {} words", a.loudness_lufs, a.silences.as_ref().map(|s| s.len()).unwrap_or(0), a.transcript.as_ref().map(|t| t.words().len()).unwrap_or(0));
        let fillers = a.transcript_cuts(true, false, true, true);
        eprintln!("transcript cuts: {:?}", fillers.iter().map(|c| c.reason.clone()).collect::<Vec<_>>());
        let rep = auto_edit(&mut p, &set, &AutoEditOptions { music: false, ..Default::default() }).expect("auto edit");
        for s in &rep.steps {
            eprintln!("  {s}");
        }
        p.seq().check().unwrap();
        assert!(a.transcript.as_ref().map(|t| !t.is_empty()).unwrap_or(false));
        assert!(rep.final_duration <= rep.original_duration);
    }
}
