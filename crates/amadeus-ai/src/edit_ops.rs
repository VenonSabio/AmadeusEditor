//! AI editing operations on `amadeus_core` projects.
//!
//! Pure functions: they take analysis results as plain data and change a
//! `Sequence`/`Project`. The UI wraps them in `Document::edit` so each is one
//! undo step. Times are timeline seconds unless the name says "source".
//!
//! Conventions shared with the renderer: transform x/y are sequence pixels
//! from the frame centre (y grows downwards), `Fit::Fit` scales the source to
//! fit inside the frame before `transform.scale` is applied.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use amadeus_core::anim::{Anim, Interp};
use amadeus_core::edit::{clear_region, EPS};
use amadeus_core::model::*;

use crate::analysis::{invert_spans, merge_spans, Span};
use crate::transcribe::WordT;
use crate::vision::{CropPath, Stabilization, TrackPoint};

// ------------------------------------------------------------------ helpers

/// The active sequence and the media table, borrowed separately.
pub fn seq_and_media(p: &mut Project) -> (&mut Sequence, &BTreeMap<String, MediaItem>) {
    let id = p.active_sequence.clone();
    let i = p.sequences.iter().position(|s| s.id == id).unwrap_or(0);
    (&mut p.sequences[i], &p.media)
}

fn is_overlay_role(r: &str) -> bool {
    matches!(r, "subtitle" | "text" | "adjustment")
}

/// The video track holding most media (the "main" picture track).
pub fn main_video_track(seq: &Sequence) -> Option<usize> {
    seq.tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.kind == TrackKind::Video && !is_overlay_role(&t.role))
        .map(|(i, t)| (i, t.clips.iter().filter(|c| c.media_id.is_some()).map(|c| c.duration).sum::<f64>()))
        .filter(|(_, d)| *d > 0.0)
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .map(|(i, _)| i)
}

/// Subtract `b` from `a` (both lists of spans).
pub fn subtract_spans(a: &[Span], b: &[Span]) -> Vec<Span> {
    let b = merge_spans(b.to_vec(), 0.0);
    let mut out = vec![];
    for s in merge_spans(a.to_vec(), 0.0) {
        let mut cur = s.0;
        for o in b.iter().filter(|o| o.1 > s.0 && o.0 < s.1) {
            if o.0 > cur {
                out.push((cur, o.0));
            }
            cur = cur.max(o.1);
        }
        if cur < s.1 {
            out.push((cur, s.1));
        }
    }
    out.retain(|s| s.1 - s.0 > 1e-6);
    out
}

/// Clip-local time at which the clip shows source time `s` (None if the clip
/// doesn't show it). Handles speed ramps (bisection) and reverse.
pub fn source_to_local(c: &Clip, s: f64) -> Option<f64> {
    let span = c.source_span();
    let off = if c.reverse { c.source_in + span - s } else { s - c.source_in };
    if off < -1e-9 || off > span + 1e-9 || span <= 0.0 {
        return None;
    }
    if !c.speed.is_animated() {
        let v = c.speed.at(0.0);
        if v.abs() < 1e-9 {
            return None;
        }
        return Some((off / v).clamp(0.0, c.duration));
    }
    let (mut lo, mut hi) = (0.0, c.duration);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if c.source_offset(mid) < off {
            lo = mid
        } else {
            hi = mid
        }
    }
    Some(0.5 * (lo + hi))
}

/// Clips of a media item that represent it in time: audio clips if there are
/// any (speech/music analysis is audio), otherwise video clips.
fn clips_of_media<'a>(seq: &'a Sequence, media_id: &str) -> Vec<&'a Clip> {
    let pick = |k: TrackKind| -> Vec<&'a Clip> { seq.tracks.iter().filter(|t| t.kind == k).flat_map(|t| t.clips.iter()).filter(|c| c.media_id.as_deref() == Some(media_id) && c.kind == ClipKind::Media).collect() };
    let a = pick(TrackKind::Audio);
    if a.is_empty() {
        pick(TrackKind::Video)
    } else {
        a
    }
}

/// Map source spans of a media item onto the timeline (all its clips).
pub fn source_spans_to_timeline(seq: &Sequence, media_id: &str, spans: &[Span]) -> Vec<Span> {
    let mut out = vec![];
    for c in clips_of_media(seq, media_id) {
        let (s0, s1) = (c.source_in, c.source_in + c.source_span());
        for sp in spans {
            let (a, b) = (sp.0.max(s0), sp.1.min(s1));
            if b <= a {
                continue;
            }
            if let (Some(la), Some(lb)) = (source_to_local(c, a), source_to_local(c, b)) {
                let (x, y) = if la <= lb { (la, lb) } else { (lb, la) };
                out.push((c.start + x, c.start + y));
            }
        }
    }
    merge_spans(out, 1e-6)
}

/// Timeline spans covered by clips of a media item.
pub fn media_coverage(seq: &Sequence, media_id: &str) -> Vec<Span> {
    merge_spans(clips_of_media(seq, media_id).iter().map(|c| (c.start, c.end())).collect(), 1e-6)
}

/// Map source-time words to timeline time through the clips of a media item
/// (words cut out of the edit disappear; words in several clips repeat).
pub fn words_to_timeline(seq: &Sequence, media_id: &str, words: &[WordT]) -> Vec<WordT> {
    let mut out = vec![];
    for c in clips_of_media(seq, media_id) {
        let (s0, s1) = (c.source_in, c.source_in + c.source_span());
        for w in words {
            let mid = 0.5 * (w.start + w.end);
            if mid < s0 || mid >= s1 {
                continue;
            }
            let a = source_to_local(c, w.start.max(s0));
            let b = source_to_local(c, w.end.min(s1));
            if let (Some(a), Some(b)) = (a, b) {
                let (a, b) = if a <= b { (a, b) } else { (b, a) };
                out.push(WordT { start: c.start + a, end: c.start + b, word: w.word.clone(), prob: w.prob });
            }
        }
    }
    out.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    out
}

/// Map a source time of a media item to timeline times (one per clip showing it).
pub fn source_time_to_timeline(seq: &Sequence, media_id: &str, s: f64) -> Vec<f64> {
    clips_of_media(seq, media_id).iter().filter_map(|c| source_to_local(c, s).map(|l| c.start + l)).collect()
}

/// Copy of a sequence with fresh sequence/track/clip ids (links and groups
/// stay consistent among the copies).
pub fn clone_sequence(seq: &Sequence, name: &str) -> Sequence {
    let mut s = seq.clone();
    s.id = new_id("s");
    s.name = name.into();
    let mut links: HashMap<String, String> = HashMap::new();
    let mut groups: HashMap<String, String> = HashMap::new();
    for t in s.tracks.iter_mut() {
        t.id = new_id("t");
        for c in t.clips.iter_mut() {
            c.fresh_ids();
            if let Some(l) = c.link_id.as_mut() {
                *l = links.entry(l.clone()).or_insert_with(|| new_id("l")).clone();
            }
            if let Some(g) = c.group_id.as_mut() {
                *g = groups.entry(g.clone()).or_insert_with(|| new_id("g")).clone();
            }
        }
    }
    s
}

/// After cutting, linked pieces that no longer line up get their own link ids
/// (each piece of a video clip stays linked only to its matching audio piece).
pub fn fix_links(seq: &mut Sequence) {
    let mut by_link: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    for (ti, t) in seq.tracks.iter().enumerate() {
        for (ci, c) in t.clips.iter().enumerate() {
            if let Some(l) = &c.link_id {
                by_link.entry(l.clone()).or_default().push((ti, ci));
            }
        }
    }
    for (_, members) in by_link {
        if members.len() <= 2 {
            continue;
        }
        let mut buckets: Vec<(i64, Vec<(usize, usize)>)> = vec![];
        for (ti, ci) in members {
            let key = (seq.tracks[ti].clips[ci].start * 1000.0).round() as i64;
            match buckets.iter_mut().find(|b| (b.0 - key).abs() <= 1) {
                Some(b) => b.1.push((ti, ci)),
                None => buckets.push((key, vec![(ti, ci)])),
            }
        }
        for (k, (_, b)) in buckets.into_iter().enumerate() {
            let id = if k == 0 { None } else { Some(new_id("l")) };
            if let Some(id) = id {
                for (ti, ci) in b.iter() {
                    seq.tracks[*ti].clips[*ci].link_id = Some(id.clone());
                }
            } else if b.len() == 1 {
                let (ti, ci) = b[0];
                seq.tracks[ti].clips[ci].link_id = None;
            }
        }
    }
}

// ------------------------------------------------------------------ smart cut

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CutOptions {
    /// track roles that are neither cut nor shifted (e.g. a music bed)
    pub skip_roles: Vec<String>,
    /// snap cut points to frames
    pub snap_frames: bool,
}

impl Default for CutOptions {
    fn default() -> Self {
        CutOptions { skip_roles: vec!["music".into()], snap_frames: true }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CutReport {
    pub ranges: usize,
    pub removed_secs: f64,
}

/// Remove timeline ranges from every unlocked track (except skipped roles)
/// and ripple everything after them, keeping linked video/audio in sync.
pub fn remove_ranges(seq: &mut Sequence, ranges: &[Span], o: &CutOptions) -> CutReport {
    let fd = seq.frame_dur();
    let mut r: Vec<Span> = ranges
        .iter()
        .map(|s| if o.snap_frames { (seq.snap(s.0), seq.snap(s.1)) } else { *s })
        .filter(|s| s.1 > s.0 + EPS)
        .collect();
    // ranges closer than a frame are merged so no 1-frame slivers remain
    r = merge_spans(r, fd * 1.01);
    let skip: HashSet<usize> = seq.tracks.iter().enumerate().filter(|(_, t)| t.locked || o.skip_roles.iter().any(|r| *r == t.role)).map(|(i, _)| i).collect();
    let mut rep = CutReport::default();
    for (a, b) in r.into_iter().rev() {
        let empty = HashSet::new();
        for (ti, t) in seq.tracks.iter_mut().enumerate() {
            if skip.contains(&ti) {
                continue;
            }
            clear_region(t, a, b, &empty);
            for c in t.clips.iter_mut() {
                if c.start >= b - EPS {
                    c.start = (c.start - (b - a)).max(0.0);
                }
            }
            t.clips.retain(|c| c.duration > 1e-4);
            t.sort();
        }
        for m in seq.markers.iter_mut() {
            if m.t >= b {
                m.t -= b - a;
            } else if m.t > a {
                m.t = a;
            }
        }
        rep.ranges += 1;
        rep.removed_secs += b - a;
    }
    fix_links(seq);
    rep
}

/// Remove source ranges of one media item (mapped through its clips).
pub fn remove_source_ranges(seq: &mut Sequence, media_id: &str, src: &[Span], o: &CutOptions) -> CutReport {
    let tl = source_spans_to_timeline(seq, media_id, src);
    remove_ranges(seq, &tl, o)
}

/// Silence removal across several analysed media: a timeline range is removed
/// only where every analysed media present is silent (speech spans are the
/// complement of each media's silences). Regions without analysed media are
/// kept. `silences` = media id -> (source silences, media duration).
pub fn remove_silences(seq: &mut Sequence, silences: &BTreeMap<String, (Vec<Span>, f64)>, o: &CutOptions) -> CutReport {
    let mut covered = vec![];
    let mut speech = vec![];
    for (mid, (sil, dur)) in silences {
        covered.extend(media_coverage(seq, mid));
        let sp = invert_spans(sil, *dur);
        speech.extend(source_spans_to_timeline(seq, mid, &sp));
    }
    let remove = subtract_spans(&merge_spans(covered, 1e-6), &speech);
    remove_ranges(seq, &remove, o)
}

/// Timeline speech activity of the given media (complement of silences).
pub fn speech_timeline(seq: &Sequence, silences: &BTreeMap<String, (Vec<Span>, f64)>) -> Vec<Span> {
    let mut speech = vec![];
    for (mid, (sil, dur)) in silences {
        speech.extend(source_spans_to_timeline(seq, mid, &invert_spans(sil, *dur)));
    }
    merge_spans(speech, 1e-6)
}

// ------------------------------------------------------------------ captions

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CaptionPreset {
    #[serde(rename = "mrbeast", alias = "mr_beast")]
    #[default]
    MrBeast,
    #[serde(rename = "hormozi")]
    Hormozi,
    #[serde(rename = "karaoke")]
    Karaoke,
    #[serde(rename = "minimal")]
    Minimal,
    #[serde(rename = "cinema")]
    Cinema,
    #[serde(rename = "neon")]
    Neon,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptionGrouping {
    pub max_words: usize,
    pub max_chars: usize,
    /// longest line on screen (s)
    pub max_dur: f64,
    /// a pause longer than this starts a new line (s)
    pub max_gap: f64,
}

impl Default for CaptionGrouping {
    fn default() -> Self {
        CaptionGrouping { max_words: 4, max_chars: 24, max_dur: 2.5, max_gap: 0.6 }
    }
}

impl CaptionPreset {
    pub const ALL: [CaptionPreset; 6] = [CaptionPreset::MrBeast, CaptionPreset::Hormozi, CaptionPreset::Karaoke, CaptionPreset::Minimal, CaptionPreset::Cinema, CaptionPreset::Neon];

    pub fn id(self) -> &'static str {
        match self {
            CaptionPreset::MrBeast => "mrbeast",
            CaptionPreset::Hormozi => "hormozi",
            CaptionPreset::Karaoke => "karaoke",
            CaptionPreset::Minimal => "minimal",
            CaptionPreset::Cinema => "cinema",
            CaptionPreset::Neon => "neon",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CaptionPreset::MrBeast => "MrBeast (amarelo, contorno grosso)",
            CaptionPreset::Hormozi => "Hormozi (destaque verde)",
            CaptionPreset::Karaoke => "Karaokê (palavra ativa)",
            CaptionPreset::Minimal => "Minimalista",
            CaptionPreset::Cinema => "Cinema",
            CaptionPreset::Neon => "Neon",
        }
    }

    pub fn from_name(s: &str) -> Option<CaptionPreset> {
        let s: String = s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect();
        Some(match s.as_str() {
            "mrbeast" | "beast" | "youtube" => CaptionPreset::MrBeast,
            "hormozi" | "alexhormozi" => CaptionPreset::Hormozi,
            "karaoke" | "karaokê" => CaptionPreset::Karaoke,
            "minimal" | "minimalista" | "simples" | "clean" => CaptionPreset::Minimal,
            "cinema" | "cinematografico" | "cinematográfico" | "filme" | "cinematic" => CaptionPreset::Cinema,
            "neon" => CaptionPreset::Neon,
            _ => return None,
        })
    }

    pub fn grouping(self) -> CaptionGrouping {
        match self {
            CaptionPreset::MrBeast => CaptionGrouping { max_words: 3, max_chars: 18, max_dur: 1.6, max_gap: 0.5 },
            CaptionPreset::Hormozi => CaptionGrouping { max_words: 4, max_chars: 22, max_dur: 2.0, max_gap: 0.5 },
            CaptionPreset::Karaoke => CaptionGrouping { max_words: 7, max_chars: 38, max_dur: 3.5, max_gap: 0.7 },
            CaptionPreset::Minimal => CaptionGrouping { max_words: 8, max_chars: 42, max_dur: 4.0, max_gap: 0.8 },
            CaptionPreset::Cinema => CaptionGrouping { max_words: 12, max_chars: 42, max_dur: 5.0, max_gap: 0.9 },
            CaptionPreset::Neon => CaptionGrouping { max_words: 3, max_chars: 20, max_dur: 1.8, max_gap: 0.5 },
        }
    }

    /// Text style for a sequence of the given size.
    pub fn style(self, seq_w: u32, seq_h: u32) -> TextStyle {
        let short_side = seq_w.min(seq_h) as f64;
        let vertical = seq_h > seq_w;
        let mut s = TextStyle::default();
        s.box_width = seq_w as f64 * 0.86;
        s.align = Align::Center;
        let big = short_side * if vertical { 0.085 } else { 0.075 };
        match self {
            CaptionPreset::MrBeast => {
                s.font_family = "Arial Black".into();
                s.size = Anim::Const(big);
                s.bold = true;
                s.uppercase = true;
                s.color = Anim::Const([1.0, 1.0, 1.0, 1.0]);
                s.stroke_color = [0.0, 0.0, 0.0, 1.0];
                s.stroke_width = big * 0.12;
                s.shadow = Shadow { enabled: true, color: [0.0, 0.0, 0.0, 0.8], dx: big * 0.04, dy: big * 0.06, blur: big * 0.05 };
                s.highlight = Highlight { enabled: true, color: [1.0, 0.86, 0.0, 1.0], scale: 1.15, mode: "word".into(), box_color: [0.9, 0.1, 0.3, 1.0] };
                s.anim_in = TextAnim { kind: "pop".into(), duration: 0.12 };
            }
            CaptionPreset::Hormozi => {
                s.font_family = "Montserrat ExtraBold".into();
                s.size = Anim::Const(big * 0.95);
                s.bold = true;
                s.uppercase = true;
                s.color = Anim::Const([1.0, 1.0, 1.0, 1.0]);
                s.stroke_color = [0.0, 0.0, 0.0, 1.0];
                s.stroke_width = big * 0.06;
                s.shadow = Shadow { enabled: true, color: [0.0, 0.0, 0.0, 0.9], dx: 0.0, dy: big * 0.05, blur: big * 0.12 };
                s.highlight = Highlight { enabled: true, color: [0.2, 1.0, 0.35, 1.0], scale: 1.08, mode: "word".into(), box_color: [0.2, 1.0, 0.35, 1.0] };
                s.anim_in = TextAnim { kind: "pop".into(), duration: 0.08 };
            }
            CaptionPreset::Karaoke => {
                s.font_family = "Segoe UI".into();
                s.size = Anim::Const(big * 0.75);
                s.bold = true;
                s.color = Anim::Const([1.0, 1.0, 1.0, 0.85]);
                s.stroke_color = [0.0, 0.0, 0.0, 1.0];
                s.stroke_width = big * 0.05;
                s.highlight = Highlight { enabled: true, color: [0.15, 0.85, 1.0, 1.0], scale: 1.0, mode: "word".into(), box_color: [0.15, 0.85, 1.0, 1.0] };
                s.anim_in = TextAnim { kind: "fade".into(), duration: 0.1 };
                s.anim_out = TextAnim { kind: "fade".into(), duration: 0.1 };
            }
            CaptionPreset::Minimal => {
                s.font_family = "Segoe UI".into();
                s.size = Anim::Const(short_side * 0.045);
                s.bold = false;
                s.color = Anim::Const([1.0, 1.0, 1.0, 1.0]);
                s.background = TextBackground { enabled: true, color: [0.0, 0.0, 0.0, 0.55], padding: short_side * 0.012, radius: short_side * 0.008 };
                s.anim_in = TextAnim { kind: "fade".into(), duration: 0.12 };
                s.anim_out = TextAnim { kind: "fade".into(), duration: 0.12 };
            }
            CaptionPreset::Cinema => {
                s.font_family = "Georgia".into();
                s.size = Anim::Const(short_side * 0.042);
                s.bold = false;
                s.italic = false;
                s.tracking = 20.0;
                s.color = Anim::Const([0.98, 0.96, 0.9, 1.0]);
                s.shadow = Shadow { enabled: true, color: [0.0, 0.0, 0.0, 0.85], dx: 2.0, dy: 2.0, blur: 4.0 };
                s.anim_in = TextAnim { kind: "fade".into(), duration: 0.25 };
                s.anim_out = TextAnim { kind: "fade".into(), duration: 0.25 };
            }
            CaptionPreset::Neon => {
                s.font_family = "Arial Black".into();
                s.size = Anim::Const(big * 0.9);
                s.bold = true;
                s.uppercase = true;
                s.color = Anim::Const([1.0, 0.95, 1.0, 1.0]);
                s.stroke_color = [1.0, 0.1, 0.8, 1.0];
                s.stroke_width = big * 0.04;
                s.glow = Glow { enabled: true, color: [1.0, 0.15, 0.85, 1.0], radius: big * 0.35, strength: 1.4 };
                s.highlight = Highlight { enabled: true, color: [0.2, 1.0, 1.0, 1.0], scale: 1.1, mode: "word".into(), box_color: [0.2, 1.0, 1.0, 1.0] };
                s.anim_in = TextAnim { kind: "zoom".into(), duration: 0.1 };
            }
        }
        s
    }

    /// Vertical caption position (y from the frame centre, down = positive).
    pub fn y_offset(self, seq_w: u32, seq_h: u32) -> f64 {
        let h = seq_h as f64;
        if seq_h > seq_w {
            // shorts: just below the centre, clear of the platform UI
            match self {
                CaptionPreset::Cinema | CaptionPreset::Minimal => h * 0.28,
                _ => h * 0.14,
            }
        } else {
            match self {
                CaptionPreset::Cinema | CaptionPreset::Minimal | CaptionPreset::Karaoke => h * 0.38,
                _ => h * 0.30,
            }
        }
    }
}

/// Group words into caption lines.
pub fn group_words(words: &[WordT], g: &CaptionGrouping) -> Vec<Vec<WordT>> {
    let mut out: Vec<Vec<WordT>> = vec![];
    let mut cur: Vec<WordT> = vec![];
    for w in words {
        let text = w.word.trim();
        if text.is_empty() {
            continue;
        }
        if let Some(last) = cur.last() {
            let chars: usize = cur.iter().map(|x| x.word.trim().chars().count() + 1).sum::<usize>() + text.chars().count();
            let ends_sentence = last.word.trim_end().ends_with(['.', '!', '?', ':', ';']);
            let comma = last.word.trim_end().ends_with(',') && cur.len() >= 2;
            if cur.len() >= g.max_words || chars > g.max_chars || w.start - last.end > g.max_gap || w.end - cur[0].start > g.max_dur || ends_sentence || comma {
                out.push(std::mem::take(&mut cur));
            }
        }
        cur.push(WordT { word: text.to_string(), ..w.clone() });
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CaptionReport {
    pub track_id: String,
    pub lines: usize,
}

/// Add caption text clips for timeline words on the "Legendas" track
/// (replacing its previous content). Each clip gets per-word timings.
pub fn add_captions(seq: &mut Sequence, words: &[WordT], preset: CaptionPreset, grouping: Option<&CaptionGrouping>) -> CaptionReport {
    let g = grouping.cloned().unwrap_or_else(|| preset.grouping());
    let lines = group_words(words, &g);
    let ti = match seq.tracks.iter().position(|t| t.role == "subtitle" && t.kind == TrackKind::Video && !t.locked) {
        Some(i) => {
            seq.tracks[i].clips.clear();
            i
        }
        None => {
            let id = seq.add_track(TrackKind::Video);
            let i = seq.track_index(&id).unwrap();
            seq.tracks[i].name = "Legendas".into();
            seq.tracks[i].role = "subtitle".into();
            i
        }
    };
    let (w, h) = (seq.width, seq.height);
    let y = preset.y_offset(w, h);
    let fd = seq.frame_dur();
    // captions never run past the picture/sound
    let content_end = seq.tracks.iter().enumerate().filter(|(i, t)| *i != ti && t.role != "subtitle").map(|(_, t)| t.end()).fold(0.0, f64::max);
    let mut clips = vec![];
    for (k, line) in lines.iter().enumerate() {
        let start = seq.snap(line[0].start);
        let next_start = lines.get(k + 1).map(|l| seq.snap(l[0].start));
        let mut end = line.last().unwrap().end;
        end = match next_start {
            Some(ns) if ns - end < 0.4 => ns,
            Some(ns) => (end + 0.2).min(ns),
            None => end + 0.3,
        };
        let end = seq.snap(end).max(start + fd.max(0.25));
        let end = match next_start {
            Some(ns) if end > ns => ns,
            _ => end,
        };
        let end = if content_end > 0.0 { end.min(content_end) } else { end };
        if end <= start + EPS {
            continue;
        }
        let text = line.iter().map(|x| x.word.as_str()).collect::<Vec<_>>().join(" ");
        let mut c = Clip::text(&text, start, end - start);
        let mut st = preset.style(w, h);
        st.text = text.clone();
        st.words = Some(line.iter().map(|x| Word { start: (x.start - start).max(0.0), end: (x.end - start).clamp(0.0, end - start), text: x.word.clone() }).collect());
        c.text = Some(st);
        c.name = format!("Legenda: {}", text.chars().take(24).collect::<String>());
        c.transform.y = Anim::Const(y);
        clips.push(c);
    }
    let n = clips.len();
    seq.tracks[ti].clips = clips;
    seq.tracks[ti].sort();
    CaptionReport { track_id: seq.tracks[ti].id.clone(), lines: n }
}

// ------------------------------------------------------------------ zoom punch-ins

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ZoomOpts {
    /// zoom factor at the punch-in
    pub zoom: f64,
    /// ramp time (0 = instant jump-cut style punch-in)
    pub ramp: f64,
    /// how long the zoom holds (s)
    pub hold: f64,
}

impl Default for ZoomOpts {
    fn default() -> Self {
        ZoomOpts { zoom: 1.15, ramp: 0.0, hold: 1.6 }
    }
}

/// Emphasis points from timeline words: exclamations/questions, words after a
/// pause, long words and (optionally) loud words. Greedy with `min_spacing`.
pub fn emphasis_points(words: &[WordT], loudness_db: Option<&[f32]>, min_spacing: f64, max_count: usize) -> Vec<f64> {
    let mean = loudness_db.map(|l| l.iter().sum::<f32>() / l.len().max(1) as f32).unwrap_or(0.0);
    let mut cands: Vec<(f64, f64)> = words
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let t = w.word.trim();
            let mut s = 0.0;
            if t.ends_with('!') {
                s += 2.0;
            }
            if t.ends_with('?') {
                s += 1.0;
            }
            if i > 0 && w.start - words[i - 1].end > 0.5 {
                s += 1.0;
            }
            if t.chars().filter(|c| c.is_alphabetic()).count() >= 8 {
                s += 0.7;
            }
            if t.chars().any(|c| c.is_ascii_digit()) {
                s += 0.8;
            }
            if let Some(l) = loudness_db.and_then(|l| l.get(i)) {
                s += ((*l - mean) / 3.0).clamp(-1.0, 2.0) as f64;
            }
            s += w.prob as f64 * 0.2;
            (w.start, s)
        })
        .filter(|(_, s)| *s >= 1.0)
        .collect();
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut out: Vec<f64> = vec![];
    for (t, _) in cands {
        if out.len() >= max_count {
            break;
        }
        if out.iter().all(|o| (o - t).abs() >= min_spacing) {
            out.push(t);
        }
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out
}

/// Add scale punch-ins on the main video track at timeline points.
pub fn add_punch_ins(seq: &mut Sequence, points: &[f64], o: &ZoomOpts) -> usize {
    let Some(ti) = main_video_track(seq) else { return 0 };
    if seq.tracks[ti].locked {
        return 0;
    }
    let fd = seq.frame_dur();
    let mut n = 0;
    for &t in points {
        let Some(ci) = seq.tracks[ti].clip_index_at(t) else { continue };
        let c = &mut seq.tracks[ti].clips[ci];
        let local = t - c.start;
        if local < 0.0 || c.duration - local < 0.3 {
            continue;
        }
        let end = (local + o.hold).min(c.duration);
        let base_a = c.transform.scale.at(local);
        let base_b = c.transform.scale.at(end);
        let a = &mut c.transform.scale;
        if !a.is_animated() {
            let v = a.at(0.0);
            a.set_key(0.0, v, Interp::Hold);
        }
        if o.ramp > fd {
            a.set_key(local, base_a, Interp::EaseOut);
            a.set_key((local + o.ramp).min(end), base_a * o.zoom, Interp::Hold);
        } else {
            // value right before the punch stays at base (Hold), then jumps
            a.set_key(local, base_a * o.zoom, Interp::Hold);
        }
        if end < c.duration - EPS {
            if o.ramp > fd {
                a.set_key((end - o.ramp).max(local + o.ramp), base_b * o.zoom, Interp::EaseIn);
            }
            a.set_key(end, base_b, Interp::Hold);
        }
        n += 1;
    }
    n
}

// ------------------------------------------------------------------ beat sync

/// Move cuts between adjacent clips on the main video track to the nearest
/// beat within `tol` (rolling edits; linked audio cuts follow).
pub fn snap_cuts_to_beats(project: &mut Project, beats: &[f64], tol: f64) -> usize {
    let (seq, media) = seq_and_media(project);
    let Some(ti) = main_video_track(seq) else { return 0 };
    let pairs: Vec<(String, String, f64, Option<String>, Option<String>)> = seq.tracks[ti]
        .clips
        .windows(2)
        .filter(|w| (w[0].end() - w[1].start).abs() < 1e-3)
        .map(|w| (w[0].id.clone(), w[1].id.clone(), w[1].start, w[0].link_id.clone(), w[1].link_id.clone()))
        .collect();
    let mut n = 0;
    for (l, r, cut, ll, rl) in pairs {
        let Some(&beat) = beats.iter().filter(|b| (*b - cut).abs() <= tol).min_by(|a, b| (*a - cut).abs().partial_cmp(&(*b - cut).abs()).unwrap()) else { continue };
        if (beat - cut).abs() < seq.frame_dur() * 0.5 {
            continue;
        }
        let beat = seq.snap(beat);
        if !seq.roll(&l, &r, beat, media) {
            continue;
        }
        let new_cut = seq.clip(&r).map(|c| c.start).unwrap_or(cut);
        // linked audio pieces with the same cut
        if let (Some(ll), Some(rl)) = (ll, rl) {
            let la: Vec<String> = seq.all_clips().filter(|(t, c)| t.kind == TrackKind::Audio && c.link_id.as_deref() == Some(ll.as_str()) && (c.end() - cut).abs() < 1e-3).map(|(_, c)| c.id.clone()).collect();
            for a in la {
                let next = seq.all_clips().find(|(t, c)| t.kind == TrackKind::Audio && c.link_id.as_deref() == Some(rl.as_str()) && (c.start - cut).abs() < 1e-3).map(|(_, c)| c.id.clone());
                if let Some(b) = next {
                    seq.roll(&a, &b, new_cut, media);
                }
            }
        }
        n += 1;
    }
    n
}

// ------------------------------------------------------------------ music + ducking

pub fn music_track(seq: &mut Sequence) -> usize {
    if let Some(i) = seq.tracks.iter().position(|t| t.kind == TrackKind::Audio && t.role == "music" && !t.locked) {
        return i;
    }
    let id = seq.add_track(TrackKind::Audio);
    let i = seq.track_index(&id).unwrap();
    seq.tracks[i].name = "Música".into();
    seq.tracks[i].role = "music".into();
    i
}

/// Lay a music bed over [t0, t1) (looping the file), with fades.
pub fn add_music_bed(seq: &mut Sequence, m: &MediaItem, t0: f64, t1: f64, volume_db: f64) -> Vec<String> {
    let ti = music_track(seq);
    clear_region(&mut seq.tracks[ti], t0, t1, &HashSet::new());
    let dur = m.duration.max(0.5);
    let mut ids = vec![];
    let mut t = t0;
    while t < t1 - 0.05 {
        let len = dur.min(t1 - t);
        let mut c = Clip::media(&m.id, &m.name, t, len, 0.0);
        c.audio.volume_db = Anim::Const(volume_db);
        if t == t0 {
            c.audio.fade_in = 1.0f64.min(len / 3.0);
        }
        if t + len >= t1 - 0.05 {
            c.audio.fade_out = 2.0f64.min(len / 3.0);
        }
        ids.push(c.id.clone());
        seq.tracks[ti].clips.push(c);
        t += len;
    }
    seq.tracks[ti].sort();
    ids
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DuckOpts {
    /// gain change while speech is active (dB, negative)
    pub duck_db: f64,
    pub attack: f64,
    pub release: f64,
}

impl Default for DuckOpts {
    fn default() -> Self {
        DuckOpts { duck_db: -14.0, attack: 0.2, release: 0.5 }
    }
}

/// Volume keyframes on every clip of track `ti` that lower it during `speech`.
pub fn auto_duck(seq: &mut Sequence, ti: usize, speech: &[Span], o: &DuckOpts) -> usize {
    let speech = merge_spans(speech.to_vec(), o.attack + o.release + 0.1);
    let mut keys = 0;
    for c in seq.tracks[ti].clips.iter_mut() {
        let base = c.audio.volume_db.at(0.0);
        let mut a = Anim::Const(base);
        for &(s, e) in speech.iter().filter(|s| s.1 > c.start && s.0 < c.end()) {
            let (ls, le) = (s - c.start, e - c.start);
            let pts = [(ls - o.attack, base), (ls, base + o.duck_db), (le, base + o.duck_db), (le + o.release, base)];
            for (t, v) in pts {
                if t >= 0.0 && t <= c.duration {
                    a.set_key(t, v, Interp::Ease);
                    keys += 1;
                } else if t < 0.0 && v != base {
                    a.set_key(0.0, v, Interp::Ease);
                    keys += 1;
                } else if t > c.duration && v != base {
                    a.set_key(c.duration, v, Interp::Ease);
                    keys += 1;
                }
            }
        }
        c.audio.volume_db = a;
    }
    keys
}

// ------------------------------------------------------------------ reframe / stabilize / track

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Aspect {
    #[default]
    #[serde(rename = "9:16")]
    Vertical,
    #[serde(rename = "1:1")]
    Square,
    #[serde(rename = "4:5")]
    Portrait,
    #[serde(rename = "16:9")]
    Landscape,
}

impl Aspect {
    pub fn size(self) -> (u32, u32) {
        match self {
            Aspect::Vertical => (1080, 1920),
            Aspect::Square => (1080, 1080),
            Aspect::Portrait => (1080, 1350),
            Aspect::Landscape => (1920, 1080),
        }
    }
    pub fn ratio(self) -> f64 {
        let (w, h) = self.size();
        w as f64 / h as f64
    }
    pub fn label(self) -> &'static str {
        match self {
            Aspect::Vertical => "9:16",
            Aspect::Square => "1:1",
            Aspect::Portrait => "4:5",
            Aspect::Landscape => "16:9",
        }
    }
}

fn fit_scale(src_w: f64, src_h: f64, seq_w: f64, seq_h: f64) -> f64 {
    (seq_w / src_w).min(seq_h / src_h)
}

/// Clip-local key times for source-time keys (only keys the clip shows, plus
/// interpolated values at the clip edges).
fn local_keys<T: Copy>(c: &Clip, keys: &[(f64, T)], lerp: impl Fn(T, T, f64) -> T) -> Vec<(f64, T)> {
    let mut out: Vec<(f64, T)> = keys.iter().filter_map(|(s, v)| source_to_local(c, *s).map(|l| (l, *v))).collect();
    let at = |s: f64| -> Option<T> {
        if keys.is_empty() {
            return None;
        }
        let i = keys.partition_point(|k| k.0 < s);
        Some(if i == 0 {
            keys[0].1
        } else if i >= keys.len() {
            keys[keys.len() - 1].1
        } else {
            let (a, b) = (keys[i - 1], keys[i]);
            lerp(a.1, b.1, ((s - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0))
        })
    };
    for l in [0.0, c.duration] {
        if !out.iter().any(|k| (k.0 - l).abs() < 1e-6) {
            if let Some(v) = at(c.source_time(c.start + l)) {
                out.push((l, v));
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    out
}

/// Reframe a media clip into the sequence: scale so the crop fills the frame
/// and pan with x/y keyframes following the crop path (source times).
/// Without a path the crop is centred.
pub fn apply_reframe(c: &mut Clip, m: &MediaItem, seq_w: u32, seq_h: u32, path: Option<&CropPath>) {
    let (sw, sh) = (m.width.max(1) as f64, m.height.max(1) as f64);
    let (qw, qh) = (seq_w as f64, seq_h as f64);
    let f = fit_scale(sw, sh, qw, qh);
    let (cw, ch) = crate::vision::crop_fraction(sw, sh, qw / qh);
    let s = qw / (cw * sw * f);
    let (dw, dh) = (sw * f * s, sh * f * s);
    c.fit = Fit::Fit;
    c.transform.scale = Anim::Const(s);
    c.transform.x = Anim::Const(0.0);
    c.transform.y = Anim::Const(0.0);
    let Some(p) = path else { return };
    let keys: Vec<(f64, (f64, f64))> = p.keys.iter().map(|k| (k.t, (k.cx, k.cy))).collect();
    let lk = local_keys(c, &keys, |a, b, u| (a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u));
    if lk.len() <= 1 {
        if let Some((_, (cx, cy))) = lk.first() {
            c.transform.x = Anim::Const((0.5 - cx) * dw);
            c.transform.y = Anim::Const((0.5 - cy) * dh);
        }
        return;
    }
    for (l, (cx, cy)) in lk {
        c.transform.x.set_key(l, (0.5 - cx) * dw, Interp::Linear);
        if ch < 0.999 {
            c.transform.y.set_key(l, (0.5 - cy) * dh, Interp::Linear);
        }
    }
}

/// Apply a stabilization (source-time corrections in analysis pixels) to a
/// media clip: x/y/rotation keyframes plus a constant zoom.
pub fn apply_stabilization(c: &mut Clip, m: &MediaItem, seq_w: u32, seq_h: u32, st: &Stabilization) {
    let (sw, sh) = (m.width.max(1) as f64, m.height.max(1) as f64);
    let f = fit_scale(sw, sh, seq_w as f64, seq_h as f64);
    let base = c.transform.scale.at(0.0);
    let px = sw * f * base / st.width.max(1) as f64;
    let keys: Vec<(f64, (f64, f64, f64, f64))> = st.keys.iter().map(|k| (k.t, (k.dx, k.dy, k.rot_deg, k.scale))).collect();
    let lk = local_keys(c, &keys, |a, b, u| (a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u, a.2 + (b.2 - a.2) * u, a.3 + (b.3 - a.3) * u));
    c.transform.x = Anim::Const(0.0);
    c.transform.y = Anim::Const(0.0);
    c.transform.rotation = Anim::Const(0.0);
    c.transform.scale = Anim::Const(base * st.zoom);
    for (l, (dx, dy, rot, sc)) in lk {
        // the zoom also magnifies the correction offsets
        c.transform.x.set_key(l, dx * px * st.zoom, Interp::Linear);
        c.transform.y.set_key(l, dy * px * st.zoom, Interp::Linear);
        c.transform.rotation.set_key(l, rot, Interp::Linear);
        if (sc - 1.0).abs() > 1e-4 {
            c.transform.scale.set_key(l, base * st.zoom * sc, Interp::Linear);
        }
    }
}

/// Make `target` (e.g. a text or graphic clip) follow a tracked point of the
/// media shown by `source` (normalised source coordinates, source times).
pub fn apply_tracking(target: &mut Clip, source: &Clip, m: &MediaItem, seq_w: u32, seq_h: u32, points: &[TrackPoint], offset: (f64, f64)) -> usize {
    let (sw, sh) = (m.width.max(1) as f64, m.height.max(1) as f64);
    let f = fit_scale(sw, sh, seq_w as f64, seq_h as f64);
    let mut n = 0;
    target.transform.x = Anim::Const(offset.0);
    target.transform.y = Anim::Const(offset.1);
    for p in points {
        let Some(l) = source_to_local(source, p.t) else { continue };
        let t_tl = source.start + l;
        let lt = t_tl - target.start;
        if lt < -EPS || lt > target.duration + EPS {
            continue;
        }
        let s = source.transform.scale.at(l);
        let x = (p.x - 0.5) * sw * f * s + source.transform.x.at(l) + offset.0;
        let y = (p.y - 0.5) * sh * f * s + source.transform.y.at(l) + offset.1;
        target.transform.x.set_key(lt.max(0.0), x, Interp::Linear);
        target.transform.y.set_key(lt.max(0.0), y, Interp::Linear);
        n += 1;
    }
    n
}

/// New sequence in another aspect ratio with every media clip reframed.
/// `crops` maps media id -> crop path for that aspect. Text clips are
/// rescaled to the new frame. Returns the new sequence id (made active).
pub fn make_short(project: &mut Project, aspect: Aspect, range: Option<Span>, crops: &BTreeMap<String, CropPath>) -> String {
    let src = project.seq().clone();
    let (w, h) = aspect.size();
    let mut s = clone_sequence(&src, &format!("{} {}", if aspect == Aspect::Vertical { "Short" } else { "Versão" }, aspect.label()));
    s.width = w;
    s.height = h;
    if let Some((a, b)) = range {
        let d = s.duration();
        remove_ranges(&mut s, &[(b, d.max(b)), (0.0, a)], &CutOptions { skip_roles: vec![], snap_frames: true });
    }
    let (rx, ry) = (w as f64 / src.width.max(1) as f64, h as f64 / src.height.max(1) as f64);
    for t in s.tracks.iter_mut() {
        for c in t.clips.iter_mut() {
            match c.kind {
                ClipKind::Media if t.kind == TrackKind::Video => {
                    if let Some(m) = c.media_id.as_ref().and_then(|id| project.media.get(id)) {
                        if m.width > 0 && m.height > 0 {
                            let m = m.clone();
                            apply_reframe(c, &m, w, h, crops.get(&m.id));
                        }
                    }
                }
                ClipKind::Text => {
                    if t.role == "subtitle" {
                        // restyle captions for the new frame, keep the preset look
                        if let Some(st) = c.text.as_mut() {
                            let k = rx.min(ry).max(w as f64 / src.width.max(1) as f64);
                            st.size = Anim::Const(st.size.at(0.0) * k.max(0.8));
                            st.box_width = w as f64 * 0.86;
                            st.stroke_width *= k.max(0.8);
                        }
                        c.transform.y = Anim::Const(h as f64 * 0.14);
                    } else {
                        let k = rx.min(ry);
                        c.transform.x = Anim::Const(c.transform.x.at(0.0) * rx);
                        c.transform.y = Anim::Const(c.transform.y.at(0.0) * ry);
                        c.transform.scale = Anim::Const(c.transform.scale.at(0.0) * k.max(0.5));
                    }
                }
                _ => {}
            }
        }
    }
    let id = s.id.clone();
    project.sequences.push(s);
    project.active_sequence = id.clone();
    id
}

// ------------------------------------------------------------------ montage

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MontagePiece {
    pub media_id: String,
    /// source range
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MontageOpts {
    pub name: String,
    /// transition kind between pieces ("cross_dissolve", "dip_black", ...)
    pub transition: Option<String>,
    pub transition_dur: f64,
    /// beat grid (montage timeline seconds) to snap piece ends to
    pub beats: Vec<f64>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

impl Default for MontageOpts {
    fn default() -> Self {
        MontageOpts { name: "Melhores momentos".into(), transition: Some("cross_dissolve".into()), transition_dur: 0.35, beats: vec![], width: 1920, height: 1080, fps: 30.0 }
    }
}

/// Build a new sequence from source pieces, back to back (video + linked
/// audio), with optional transitions and beat-snapped lengths. Made active.
pub fn build_montage(project: &mut Project, pieces: &[MontagePiece], o: &MontageOpts) -> String {
    let mut s = Sequence::new(&o.name, o.width, o.height, o.fps, 2, 2);
    s.sample_rate = project.seq().sample_rate;
    let mut pos = 0.0;
    for (i, p) in pieces.iter().enumerate() {
        let Some(m) = project.media.get(&p.media_id) else { continue };
        let mut dur = (p.end - p.start).max(s.frame_dur());
        if !o.beats.is_empty() {
            // end on the last beat inside the piece (keeps ≥ 60 % of it)
            if let Some(b) = o.beats.iter().rev().find(|b| **b <= pos + dur + 1e-6 && **b >= pos + dur * 0.6) {
                dur = b - pos;
            }
        }
        let dur = s.snap(pos + dur) - s.snap(pos);
        if dur <= 0.0 {
            continue;
        }
        let pos_s = s.snap(pos);
        let link = if m.has_video && m.has_audio { Some(new_id("l")) } else { None };
        let name = if m.name.is_empty() { m.path.clone() } else { m.name.clone() };
        if m.has_video || m.kind == MediaKind::Image {
            let mut c = Clip::media(&m.id, &name, pos_s, dur, p.start);
            c.link_id = link.clone();
            if i > 0 {
                if let Some(k) = &o.transition {
                    c.transition_in = Some(Transition { kind: k.clone(), duration: o.transition_dur.min(dur / 2.0), params: Params::new() });
                }
            }
            s.tracks[0].clips.push(c);
        }
        if m.has_audio {
            let mut c = Clip::media(&m.id, &name, pos_s, dur, p.start);
            c.link_id = link;
            c.audio.fade_in = 0.03;
            c.audio.fade_out = 0.03;
            s.tracks[2].clips.push(c);
        }
        pos = pos_s + dur;
    }
    for t in s.tracks.iter_mut() {
        t.sort();
    }
    let id = s.id.clone();
    project.sequences.push(s);
    project.active_sequence = id.clone();
    id
}

// ------------------------------------------------------------------ looks, transitions, speed, loudness

fn num(v: f64) -> Param {
    Param::Num(Anim::Const(v))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LookOpts {
    pub letterbox: bool,
    /// 0..1
    pub grain: f64,
    /// 0..1
    pub vignette: f64,
    /// 0..1 overall strength of the grade
    pub intensity: f64,
}

impl Default for LookOpts {
    fn default() -> Self {
        LookOpts { letterbox: true, grain: 0.25, vignette: 0.35, intensity: 1.0 }
    }
}

/// Cinematic look as an adjustment layer over the whole sequence (track
/// "Look", role "adjustment"): colour grade (teal-orange, lower saturation,
/// more contrast), vignette, film grain, 2.39:1 letterbox. Effect ids are the
/// render registry's; unknown params are filled with defaults by it.
pub fn apply_cinematic_look(seq: &mut Sequence, o: &LookOpts) -> String {
    let dur = seq.duration().max(seq.frame_dur());
    let ti = match seq.tracks.iter().position(|t| t.role == "adjustment" && t.kind == TrackKind::Video && !t.locked) {
        Some(i) => {
            seq.tracks[i].clips.clear();
            i
        }
        None => {
            let id = seq.add_track(TrackKind::Video);
            let i = seq.track_index(&id).unwrap();
            seq.tracks[i].name = "Look".into();
            seq.tracks[i].role = "adjustment".into();
            i
        }
    };
    // keep captions above the look
    if let Some(si) = seq.tracks.iter().position(|t| t.role == "subtitle") {
        if si < ti {
            let t = seq.tracks.remove(ti);
            seq.tracks.insert(si, t);
        }
    }
    let ti = seq.tracks.iter().position(|t| t.role == "adjustment" && t.kind == TrackKind::Video).unwrap();
    let k = o.intensity.clamp(0.0, 1.0);
    let mut c = Clip::adjustment(0.0, dur);
    c.name = "Look cinematográfico".into();
    c.effects.push(
        Effect::new("color_correct")
            .with("exposure", num(-0.05 * k))
            .with("contrast", num(1.0 + 0.15 * k))
            .with("saturation", num(1.0 - 0.18 * k))
            .with("temperature", num(0.06 * k))
            .with("tint", num(-0.02 * k))
            .with("shadows_color", Param::Color(Anim::Const([0.0, 0.35, 0.45, (0.25 * k) as f32])))
            .with("highlights_color", Param::Color(Anim::Const([1.0, 0.62, 0.3, (0.2 * k) as f32]))),
    );
    if o.vignette > 0.0 {
        c.effects.push(Effect::new("vignette").with("amount", num(o.vignette.clamp(0.0, 1.0))).with("softness", num(0.6)).with("roundness", num(0.5)));
    }
    if o.grain > 0.0 {
        c.effects.push(Effect::new("film_grain").with("amount", num(o.grain.clamp(0.0, 1.0) * 0.4)).with("size", num(1.4)));
    }
    if o.letterbox {
        c.effects.push(Effect::new("letterbox").with("aspect", num(2.39)).with("color", Param::Color(Anim::Const([0.0, 0.0, 0.0, 1.0]))));
    }
    let id = c.id.clone();
    seq.tracks[ti].clips.push(c);
    id
}

/// Transitions on every hard cut of the main video track (optionally only at
/// the given timeline points ± 0.1 s).
pub fn add_transitions(seq: &mut Sequence, kind: &str, dur: f64, only_at: Option<&[f64]>) -> usize {
    let Some(ti) = main_video_track(seq) else { return 0 };
    let t = &mut seq.tracks[ti];
    let mut n = 0;
    for i in 1..t.clips.len() {
        let (pe, c) = (t.clips[i - 1].end(), &t.clips[i]);
        if (pe - c.start).abs() > 1e-3 {
            continue;
        }
        if let Some(pts) = only_at {
            if !pts.iter().any(|p| (p - c.start).abs() < 0.1) {
                continue;
            }
        }
        let d = dur.min(c.duration / 2.0).min(t.clips[i - 1].duration / 2.0);
        t.clips[i].transition_in = Some(Transition { kind: kind.into(), duration: d, params: Params::new() });
        n += 1;
    }
    n
}

/// Uniform speed change of the whole sequence: clips are retimed (start and
/// length / factor) and media clips play `factor` times faster; keyframes,
/// caption word timings and markers follow. Sync is preserved exactly.
pub fn set_sequence_speed(seq: &mut Sequence, factor: f64) -> usize {
    if factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
        return 0;
    }
    let inv = 1.0 / factor;
    let mut n = 0;
    for t in seq.tracks.iter_mut().filter(|t| !t.locked) {
        for c in t.clips.iter_mut() {
            c.start *= inv;
            c.duration *= inv;
            if c.kind == ClipKind::Media || c.kind == ClipKind::Sequence || c.kind == ClipKind::Multicam {
                c.speed = match &c.speed {
                    Anim::Const(v) => Anim::Const(v * factor),
                    Anim::Keys { kf } => Anim::Keys { kf: kf.iter().map(|k| amadeus_core::Key { t: k.t * inv, v: k.v * factor, i: k.i }).collect() },
                };
            }
            c.transform.for_each_anim(|a| a.scale_time(inv));
            c.audio.volume_db.scale_time(inv);
            c.audio.pan.scale_time(inv);
            c.fade_in *= inv;
            c.fade_out *= inv;
            c.audio.fade_in *= inv;
            c.audio.fade_out *= inv;
            if let Some(tr) = c.transition_in.as_mut() {
                tr.duration *= inv;
            }
            if let Some(st) = c.text.as_mut() {
                st.size.scale_time(inv);
                st.color.scale_time(inv);
                if let Some(ws) = st.words.as_mut() {
                    for w in ws.iter_mut() {
                        w.start *= inv;
                        w.end *= inv;
                    }
                }
            }
            for m in c.markers.iter_mut() {
                m.t *= inv;
            }
            n += 1;
        }
    }
    for m in seq.markers.iter_mut() {
        m.t *= inv;
    }
    n
}

/// Set audio clip gains so each media reaches `target_lufs` (music tracks get
/// `target_lufs - 10`). `loudness` = media id -> measured integrated LUFS.
pub fn normalize_audio(seq: &mut Sequence, loudness: &BTreeMap<String, f64>, target_lufs: f64) -> usize {
    let mut n = 0;
    for t in seq.tracks.iter_mut().filter(|t| t.kind == TrackKind::Audio && !t.locked) {
        let target = if t.role == "music" { target_lufs - 10.0 } else { target_lufs };
        for c in t.clips.iter_mut() {
            let Some(l) = c.media_id.as_ref().and_then(|m| loudness.get(m)) else { continue };
            let gain = (target - l).clamp(-30.0, 24.0);
            match &mut c.audio.volume_db {
                Anim::Const(v) => *v = gain,
                Anim::Keys { kf } => {
                    // keep relative automation (e.g. ducking): shift every key
                    let d = gain - kf.iter().map(|k| k.v).fold(f64::MIN, f64::max);
                    for k in kf.iter_mut() {
                        k.v += d;
                    }
                }
            }
            n += 1;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn media(dur: f64) -> MediaItem {
        MediaItem { name: "cam".into(), path: "cam.mp4".into(), duration: dur, width: 1920, height: 1080, fps: 30.0, has_video: true, has_audio: true, ..Default::default() }
    }

    pub(crate) fn project_with_clip(dur: f64) -> (Project, String) {
        let mut p = Project::new("t", 1920, 1080, 30.0);
        let id = p.add_media(media(dur));
        p.insert_media(&id, 0.0, None, amadeus_core::PlaceMode::Overwrite);
        (p, id)
    }

    fn av_in_sync(seq: &Sequence) {
        let v: Vec<&Clip> = seq.tracks.iter().filter(|t| t.kind == TrackKind::Video).flat_map(|t| t.clips.iter()).filter(|c| c.media_id.is_some()).collect();
        let a: Vec<&Clip> = seq.tracks.iter().filter(|t| t.kind == TrackKind::Audio && t.role != "music").flat_map(|t| t.clips.iter()).collect();
        assert_eq!(v.len(), a.len());
        for (x, y) in v.iter().zip(&a) {
            assert!((x.start - y.start).abs() < 1e-6 && (x.duration - y.duration).abs() < 1e-6 && (x.source_in - y.source_in).abs() < 1e-6, "{x:?}\n{y:?}");
            assert_eq!(x.link_id, y.link_id);
            assert!(x.link_id.is_some());
        }
    }

    #[test]
    fn smart_cut_keeps_sync_and_ripples() {
        let (mut p, _) = project_with_clip(20.0);
        let seq = p.seq_mut();
        seq.add_marker(15.0, "m");
        let r = remove_ranges(seq, &[(2.0, 3.0), (10.0, 12.5), (12.5, 13.0)], &CutOptions::default());
        assert_eq!(r.ranges, 2);
        assert!((r.removed_secs - 4.0).abs() < 1e-9);
        seq.check().unwrap();
        assert!((seq.duration() - 16.0).abs() < 1e-6);
        av_in_sync(seq);
        let v = &seq.tracks[0].clips;
        assert_eq!(v.len(), 3);
        // second piece starts at 2.0 showing source 3.0; third at 9.0 showing source 13.0
        assert!((v[1].start - 2.0).abs() < 1e-9 && (v[1].source_in - 3.0).abs() < 1e-9);
        assert!((v[2].start - 9.0).abs() < 1e-9 && (v[2].source_in - 13.0).abs() < 1e-9);
        // link ids unique per piece
        let links: HashSet<_> = v.iter().map(|c| c.link_id.clone()).collect();
        assert_eq!(links.len(), 3);
        assert!((seq.markers[0].t - 11.0).abs() < 1e-9);
    }

    #[test]
    fn silence_removal_maps_source_to_timeline() {
        let (mut p, mid) = project_with_clip(10.0);
        // the clip starts at 1 s of the timeline and shows source 2..10
        {
            let seq = p.seq_mut();
            for t in seq.tracks.iter_mut() {
                for c in t.clips.iter_mut() {
                    c.start = 1.0;
                    c.source_in = 2.0;
                    c.duration = 8.0;
                }
            }
        }
        let mut sil = BTreeMap::new();
        sil.insert(mid.clone(), (vec![(0.0, 2.5), (5.0, 6.0)], 10.0));
        let seq = p.seq_mut();
        let r = remove_silences(seq, &sil, &CutOptions::default());
        // removed timeline: 1.0..1.5 (source 2..2.5) and 4.0..5.0 (source 5..6)
        assert!((r.removed_secs - 1.5).abs() < 1e-6, "{r:?}");
        seq.check().unwrap();
        av_in_sync(seq);
        assert!((seq.duration() - 7.5).abs() < 1e-6);
        assert!((seq.tracks[0].clips[0].source_in - 2.5).abs() < 1e-6);
    }

    #[test]
    fn music_track_is_not_cut() {
        let (mut p, _) = project_with_clip(20.0);
        let music = MediaItem { name: "song".into(), path: "song.mp3".into(), kind: MediaKind::Audio, duration: 60.0, has_audio: true, ..Default::default() };
        let mid = p.add_media(music.clone());
        let seq = p.seq_mut();
        let ids = add_music_bed(seq, &MediaItem { id: mid, ..music }, 0.0, 20.0, -18.0);
        assert_eq!(ids.len(), 1);
        remove_ranges(seq, &[(5.0, 8.0)], &CutOptions::default());
        let mc = seq.clip(&ids[0]).unwrap();
        assert!((mc.duration - 20.0).abs() < 1e-9);
        seq.check().unwrap();
    }

    fn w(s: f64, e: f64, t: &str) -> WordT {
        WordT { start: s, end: e, word: t.into(), prob: 0.9 }
    }

    #[test]
    fn caption_grouping_and_timing() {
        let words = vec![
            w(0.0, 0.3, "Olá"),
            w(0.35, 0.7, "pessoal,"),
            w(0.75, 1.0, "hoje"),
            w(1.05, 1.3, "vamos"),
            w(1.35, 1.8, "falar"),
            w(1.85, 2.0, "de"),
            w(2.05, 2.6, "Rust."),
            w(4.0, 4.4, "Bora!"),
        ];
        let g = CaptionPreset::MrBeast.grouping();
        let lines = group_words(&words, &g);
        let texts: Vec<String> = lines.iter().map(|l| l.iter().map(|w| w.word.clone()).collect::<Vec<_>>().join(" ")).collect();
        assert_eq!(texts, vec!["Olá pessoal,", "hoje vamos falar", "de Rust.", "Bora!"]);
        let mut seq = Sequence::new("s", 1080, 1920, 30.0, 1, 1);
        let r = add_captions(&mut seq, &words, CaptionPreset::MrBeast, None);
        assert_eq!(r.lines, 4);
        seq.check().unwrap();
        let tr = seq.track(&r.track_id).unwrap();
        assert_eq!(tr.role, "subtitle");
        assert_eq!(tr.name, "Legendas");
        let c = &tr.clips[1];
        assert!((c.start - 0.75).abs() < 0.034);
        let st = c.text.as_ref().unwrap();
        assert!(st.uppercase && st.highlight.enabled && st.stroke_width > 0.0);
        let ws = st.words.as_ref().unwrap();
        assert_eq!(ws.len(), 3);
        assert!(ws[0].start.abs() < 0.04 && ws[2].end <= c.duration + 1e-9);
        // lines don't overlap and the last one ends after the last word
        assert!(tr.clips.last().unwrap().end() >= 4.4);
        // re-running replaces instead of stacking
        let r2 = add_captions(&mut seq, &words, CaptionPreset::Minimal, None);
        assert_eq!(r2.track_id, r.track_id);
        assert!(seq.track(&r.track_id).unwrap().clips[0].text.as_ref().unwrap().background.enabled);
        for p in CaptionPreset::ALL {
            assert_eq!(CaptionPreset::from_name(p.id()), Some(p));
            let j = serde_json::to_string(&p).unwrap();
            assert_eq!(j, format!("\"{}\"", p.id()));
        }
    }

    #[test]
    fn words_follow_cuts() {
        let (mut p, mid) = project_with_clip(10.0);
        let seq = p.seq_mut();
        remove_ranges(seq, &[(1.0, 2.0)], &CutOptions::default());
        let words = vec![w(0.5, 0.8, "a"), w(1.2, 1.5, "cortada"), w(3.0, 3.5, "b")];
        let tl = words_to_timeline(seq, &mid, &words);
        assert_eq!(tl.len(), 2);
        assert!((tl[1].start - 2.0).abs() < 1e-9);
    }

    #[test]
    fn punch_ins_add_scale_keys() {
        let (mut p, _) = project_with_clip(10.0);
        let seq = p.seq_mut();
        let n = add_punch_ins(seq, &[2.0, 6.0], &ZoomOpts::default());
        assert_eq!(n, 2);
        let c = &seq.tracks[0].clips[0];
        assert!((c.transform.scale.at(1.9) - 1.0).abs() < 1e-9);
        assert!((c.transform.scale.at(2.5) - 1.15).abs() < 1e-9);
        assert!((c.transform.scale.at(4.0) - 1.0).abs() < 1e-9);
        assert!((c.transform.scale.at(6.1) - 1.15).abs() < 1e-9);
        let pts = emphasis_points(&[w(0.0, 0.5, "olha"), w(1.5, 2.0, "incrível!"), w(2.1, 2.4, "isso")], None, 1.0, 5);
        assert_eq!(pts, vec![1.5]);
    }

    #[test]
    fn ducking_keys() {
        let mut seq = Sequence::new("s", 1920, 1080, 30.0, 1, 2);
        let m = MediaItem { name: "song".into(), duration: 30.0, has_audio: true, kind: MediaKind::Audio, ..Default::default() };
        add_music_bed(&mut seq, &m, 0.0, 20.0, -12.0);
        let ti = music_track(&mut seq);
        let k = auto_duck(&mut seq, ti, &[(5.0, 8.0), (8.3, 9.0)], &DuckOpts::default());
        assert!(k >= 4);
        let c = &seq.tracks[ti].clips[0];
        assert!((c.audio.volume_db.at(2.0) + 12.0).abs() < 1e-9);
        assert!((c.audio.volume_db.at(6.0) + 26.0).abs() < 1e-9);
        assert!((c.audio.volume_db.at(8.15) + 26.0).abs() < 1e-9, "gaps shorter than attack+release stay ducked");
        assert!((c.audio.volume_db.at(12.0) + 12.0).abs() < 1e-9);
    }

    #[test]
    fn reframe_keys_pan_towards_subject() {
        let m = media(10.0);
        let mut c = Clip::media(&m.id, "cam", 0.0, 10.0, 0.0);
        let path = CropPath { crop_w: 0.316, crop_h: 1.0, keys: vec![crate::vision::CropKey { t: 0.0, cx: 0.5, cy: 0.5 }, crate::vision::CropKey { t: 5.0, cx: 0.8, cy: 0.5 }] };
        apply_reframe(&mut c, &m, 1080, 1920, Some(&path));
        // fit 1920x1080 into 1080x1920 => 0.5625; crop height must fill 1920
        let s = c.transform.scale.at(0.0);
        assert!((1080.0 * 0.5625 * s - 1920.0).abs() < 1.0, "scale {s}");
        assert!(c.transform.x.at(0.0).abs() < 1e-6);
        // subject on the right => picture moves left
        assert!(c.transform.x.at(5.0) < -900.0);
        assert!((c.transform.x.at(10.0) - c.transform.x.at(5.0)).abs() < 1e-6);
    }

    #[test]
    fn make_short_creates_vertical_sequence() {
        let (mut p, _) = project_with_clip(30.0);
        let words = vec![w(1.0, 1.4, "teste")];
        {
            let seq = p.seq_mut();
            let tl = words.clone();
            add_captions(seq, &tl, CaptionPreset::Hormozi, None);
        }
        let old = p.active_sequence.clone();
        let id = make_short(&mut p, Aspect::Vertical, Some((5.0, 20.0)), &BTreeMap::new());
        assert_ne!(id, old);
        let s = p.seq();
        assert_eq!((s.width, s.height), (1080, 1920));
        assert!((s.duration() - 15.0).abs() < 1e-6);
        s.check().unwrap();
        assert!(s.tracks[0].clips[0].transform.scale.at(0.0) > 3.0);
        // source sequence untouched
        assert!((p.sequence(&old).unwrap().duration() - 30.0).abs() < 1e-6);
    }

    #[test]
    fn montage_and_beats() {
        let (mut p, mid) = project_with_clip(60.0);
        let pieces = vec![MontagePiece { media_id: mid.clone(), start: 10.0, end: 14.0 }, MontagePiece { media_id: mid.clone(), start: 30.0, end: 33.0 }];
        let o = MontageOpts { beats: (0..20).map(|i| i as f64 * 0.5).collect(), ..Default::default() };
        let id = build_montage(&mut p, &pieces, &o);
        let s = p.sequence(&id).unwrap();
        s.check().unwrap();
        av_in_sync(s);
        assert_eq!(s.tracks[0].clips.len(), 2);
        assert!(s.tracks[0].clips[1].transition_in.is_some());
        assert!((s.duration() - 7.0).abs() < 1e-6);
        // beat snapping of cuts on an edited timeline
        let (mut p2, _) = project_with_clip(20.0);
        {
            let seq = p2.seq_mut();
            remove_ranges(seq, &[(4.0, 5.0)], &CutOptions::default());
        }
        let n = snap_cuts_to_beats(&mut p2, &[4.2, 9.0], 0.3);
        assert_eq!(n, 1);
        let s2 = p2.seq();
        s2.check().unwrap();
        assert!((s2.tracks[0].clips[1].start - 4.2).abs() < 0.02);
        av_in_sync(s2);
    }

    #[test]
    fn speed_look_normalize() {
        let (mut p, mid) = project_with_clip(10.0);
        let seq = p.seq_mut();
        add_captions(seq, &[w(4.0, 4.5, "oi")], CaptionPreset::Karaoke, None);
        set_sequence_speed(seq, 2.0);
        seq.check().unwrap();
        assert!((seq.duration() - 5.0).abs() < 1e-6);
        assert!((seq.tracks[0].clips[0].speed.at(0.0) - 2.0).abs() < 1e-9);
        assert!((seq.tracks[0].clips[0].source_span() - 10.0).abs() < 1e-9);
        let cap = &seq.tracks.iter().find(|t| t.role == "subtitle").unwrap().clips[0];
        assert!((cap.start - 2.0).abs() < 1e-6);
        let id = apply_cinematic_look(seq, &LookOpts::default());
        let c = seq.clip(&id).unwrap();
        let kinds: Vec<&str> = c.effects.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, vec!["color_correct", "vignette", "film_grain", "letterbox"]);
        // captions stay above the look
        let ai = seq.tracks.iter().position(|t| t.role == "adjustment").unwrap();
        let si = seq.tracks.iter().position(|t| t.role == "subtitle").unwrap();
        assert!(si > ai);
        let mut l = BTreeMap::new();
        l.insert(mid, -23.0);
        assert_eq!(normalize_audio(seq, &l, -14.0), 1);
        let a = seq.tracks.iter().find(|t| t.kind == TrackKind::Audio).unwrap();
        assert!((a.clips[0].audio.volume_db.at(0.0) - 9.0).abs() < 1e-9);
        seq.check().unwrap();
        assert_eq!(add_transitions(seq, "cross_dissolve", 0.3, None), 0);
    }
}
