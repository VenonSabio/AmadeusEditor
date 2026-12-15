//! Editing operations on the active sequence.
//!
//! Tracks are kept sorted and non-overlapping: every operation that puts a clip
//! somewhere first clears that region (overwrite), or ripples later clips
//! (insert). Locked tracks are never modified.

use std::collections::{BTreeSet, HashSet};

use crate::anim::{Anim, Interp};
use crate::model::*;

pub const EPS: f64 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceMode {
    Overwrite,
    Insert,
}

/// Remove [t0,t1) from a track: clips fully inside are deleted, clips
/// crossing the edges are trimmed or split. `keep` ids are left untouched.
pub fn clear_region(track: &mut Track, t0: f64, t1: f64, keep: &HashSet<String>) {
    if t1 <= t0 + EPS {
        return;
    }
    let mut out: Vec<Clip> = Vec::with_capacity(track.clips.len() + 1);
    for c in track.clips.drain(..) {
        if keep.contains(&c.id) || c.end() <= t0 + EPS || c.start >= t1 - EPS {
            out.push(c);
            continue;
        }
        let covers_start = c.start < t0 - EPS;
        let covers_end = c.end() > t1 + EPS;
        match (covers_start, covers_end) {
            (false, false) => {} // fully inside -> deleted
            (true, false) => out.push(cut_clip(&c, c.start, t0)),
            (false, true) => out.push(cut_clip(&c, t1, c.end())),
            (true, true) => {
                out.push(cut_clip(&c, c.start, t0));
                let mut r = cut_clip(&c, t1, c.end());
                r.fresh_ids();
                r.transition_in = None;
                out.push(r);
            }
        }
    }
    track.clips = out;
    track.sort();
}

/// A copy of `c` restricted to timeline range [a,b) (within the clip),
/// preserving source sync, keyframe curves, speed ramps and reverse.
pub fn cut_clip(c: &Clip, a: f64, b: f64) -> Clip {
    let mut n = c.clone();
    let la = (a - c.start).clamp(0.0, c.duration);
    let lb = (b - c.start).clamp(0.0, c.duration);
    n.start = c.start + la;
    n.duration = (lb - la).max(0.0);
    // source position
    if c.reverse {
        // reverse plays source from (in+span) down to in; the new piece's
        // lowest source time is at its end.
        let total = c.source_span();
        n.source_in = c.source_in + (total - c.source_offset(lb));
    } else {
        n.source_in = c.source_in + c.source_offset(la);
    }
    n.speed = c.speed.window(la, lb);
    n.transform.for_each_anim(|an| *an = an.window(la, lb));
    for an in [&mut n.audio.volume_db, &mut n.audio.pan] {
        *an = an.window(la, lb);
    }
    for e in n.effects.iter_mut().chain(n.audio_effects.iter_mut()) {
        for p in e.params.values_mut() {
            window_param(p, la, lb);
        }
    }
    if let Some(t) = n.text.as_mut() {
        t.size = t.size.window(la, lb);
        t.color = t.color.window(la, lb);
        if let Some(words) = t.words.as_mut() {
            words.retain(|w| w.end > la && w.start < lb);
            for w in words.iter_mut() {
                w.start = (w.start - la).max(0.0);
                w.end = (w.end - la).min(lb - la);
            }
        }
    }
    if let Some(m) = n.multicam.as_mut() {
        m.active = m.active.window(la, lb);
    }
    if la > EPS {
        n.fade_in = 0.0;
        n.audio.fade_in = 0.0;
        n.transition_in = None;
    }
    if lb < c.duration - EPS {
        n.fade_out = 0.0;
        n.audio.fade_out = 0.0;
    }
    n.markers.retain(|m| m.t >= la && m.t < lb);
    for m in n.markers.iter_mut() {
        m.t -= la;
    }
    n
}

fn window_param(p: &mut Param, a: f64, b: f64) {
    match p {
        Param::Num(an) => *an = an.window(a, b),
        Param::Color(an) => *an = an.window(a, b),
        Param::Vec2(an) => *an = an.window(a, b),
        _ => {}
    }
}

fn shift_param(p: &mut Param, dt: f64) {
    match p {
        Param::Num(an) => an.shift(dt),
        Param::Color(an) => an.shift(dt),
        Param::Vec2(an) => an.shift(dt),
        _ => {}
    }
}

/// Shift every clip-local animation by dt (used by trim-start, which moves
/// the clip origin while keyframes must stay on the same source frames).
fn shift_clip_anims(c: &mut Clip, dt: f64) {
    c.transform.for_each_anim(|a| a.shift(dt));
    c.audio.volume_db.shift(dt);
    c.audio.pan.shift(dt);
    c.speed.shift(dt);
    for e in c.effects.iter_mut().chain(c.audio_effects.iter_mut()) {
        for p in e.params.values_mut() {
            shift_param(p, dt);
        }
    }
    if let Some(t) = c.text.as_mut() {
        t.size.shift(dt);
        t.color.shift(dt);
        if let Some(w) = t.words.as_mut() {
            for x in w.iter_mut() {
                x.start += dt;
                x.end += dt;
            }
        }
    }
    if let Some(m) = c.multicam.as_mut() {
        m.active.shift(dt);
    }
}

/// Snapping helper: returns the snapped time and the target, if within `tol`.
pub fn snap_time(t: f64, targets: &[f64], tol: f64) -> (f64, Option<f64>) {
    let mut best: Option<f64> = None;
    let mut bd = tol;
    for &x in targets {
        let d = (x - t).abs();
        if d <= bd {
            bd = d;
            best = Some(x);
        }
    }
    (best.unwrap_or(t), best)
}

impl Sequence {
    /// Edges of all clips (except `exclude`), markers and in/out, for snapping.
    pub fn snap_targets(&self, exclude: &HashSet<String>) -> Vec<f64> {
        let mut v: Vec<f64> = vec![0.0];
        for (_, c) in self.all_clips() {
            if exclude.contains(&c.id) {
                continue;
            }
            v.push(c.start);
            v.push(c.end());
            for m in &c.markers {
                v.push(c.start + m.t);
            }
        }
        for m in &self.markers {
            v.push(m.t);
        }
        if let Some(i) = self.in_point {
            v.push(i);
        }
        if let Some(o) = self.out_point {
            v.push(o);
        }
        v
    }

    /// Ids of clips that move together with `id` (group + link).
    pub fn companions(&self, id: &str) -> Vec<String> {
        let Some(c) = self.clip(id) else { return vec![] };
        let mut out = vec![id.to_string()];
        for (_, o) in self.all_clips() {
            if o.id == id {
                continue;
            }
            let same_group = c.group_id.is_some() && o.group_id == c.group_id;
            let same_link = c.link_id.is_some() && o.link_id == c.link_id;
            if same_group || same_link {
                out.push(o.id.clone());
            }
        }
        out
    }

    pub fn expand_selection(&self, ids: &[String]) -> Vec<String> {
        let mut set: Vec<String> = vec![];
        for id in ids {
            for c in self.companions(id) {
                if !set.contains(&c) {
                    set.push(c);
                }
            }
        }
        set
    }

    fn track_locked(&self, ti: usize) -> bool {
        self.tracks.get(ti).map(|t| t.locked).unwrap_or(true)
    }

    // ------------------------------------------------------------ placing

    /// Put a clip on a track. Overwrite clears the region; insert pushes later
    /// clips on that track to the right. Returns the clip id.
    pub fn place(&mut self, ti: usize, mut clip: Clip, mode: PlaceMode) -> Option<String> {
        if self.track_locked(ti) {
            return None;
        }
        clip.start = clip.start.max(0.0);
        let id = clip.id.clone();
        let track = &mut self.tracks[ti];
        match mode {
            PlaceMode::Overwrite => clear_region(track, clip.start, clip.end(), &HashSet::new()),
            PlaceMode::Insert => {
                // split a clip straddling the insertion point, then ripple
                if let Some(ci) = track.clip_index_at(clip.start) {
                    let c = track.clips[ci].clone();
                    if clip.start > c.start + EPS {
                        let l = cut_clip(&c, c.start, clip.start);
                        let mut r = cut_clip(&c, clip.start, c.end());
                        r.fresh_ids();
                        track.clips[ci] = l;
                        track.clips.push(r);
                    }
                }
                for c in track.clips.iter_mut() {
                    if c.start >= clip.start - EPS {
                        c.start += clip.duration;
                    }
                }
            }
        }
        track.clips.push(clip);
        track.sort();
        Some(id)
    }

    // ------------------------------------------------------------ split

    /// Split a clip at timeline time t. Returns the id of the right part.
    pub fn split(&mut self, clip_id: &str, t: f64) -> Option<String> {
        let (ti, ci) = self.locate(clip_id)?;
        if self.tracks[ti].locked {
            return None;
        }
        let c = self.tracks[ti].clips[ci].clone();
        if t <= c.start + EPS || t >= c.end() - EPS {
            return None;
        }
        let left = cut_clip(&c, c.start, t);
        let mut right = cut_clip(&c, t, c.end());
        right.fresh_ids();
        let rid = right.id.clone();
        let track = &mut self.tracks[ti];
        track.clips[ci] = left;
        track.clips.insert(ci + 1, right);
        Some(rid)
    }

    /// Blade every (unlocked) track at t; linked/grouped right parts keep
    /// sharing new link/group ids so they still move together.
    pub fn split_all(&mut self, t: f64, only: Option<&[String]>) -> Vec<String> {
        let ids: Vec<String> = self
            .all_clips()
            .filter(|(tr, c)| !tr.locked && c.contains(t) && t > c.start + EPS)
            .filter(|(_, c)| only.map(|o| o.contains(&c.id)).unwrap_or(true))
            .map(|(_, c)| c.id.clone())
            .collect();
        let mut new_ids = vec![];
        let mut relink: std::collections::HashMap<String, String> = Default::default();
        let mut regroup: std::collections::HashMap<String, String> = Default::default();
        for id in ids {
            if let Some(r) = self.split(&id, t) {
                if let Some(c) = self.clip_mut(&r) {
                    if let Some(l) = c.link_id.clone() {
                        c.link_id = Some(relink.entry(l).or_insert_with(|| new_id("l")).clone());
                    }
                    if let Some(g) = c.group_id.clone() {
                        c.group_id = Some(regroup.entry(g).or_insert_with(|| new_id("g")).clone());
                    }
                }
                new_ids.push(r);
            }
        }
        new_ids
    }

    // ------------------------------------------------------------ delete

    pub fn delete(&mut self, ids: &[String]) -> usize {
        let set: HashSet<&String> = ids.iter().collect();
        let mut n = 0;
        for t in self.tracks.iter_mut().filter(|t| !t.locked) {
            let before = t.clips.len();
            t.clips.retain(|c| !set.contains(&c.id));
            n += before - t.clips.len();
        }
        n
    }

    /// Delete clips and close the gaps they leave on their own tracks.
    /// When `sync_all` is set, every unlocked track is rippled (keeps A/V sync).
    pub fn ripple_delete(&mut self, ids: &[String], sync_all: bool) -> usize {
        // collect (track, start, end) of removed spans
        let mut spans: Vec<(usize, f64, f64)> = vec![];
        for id in ids {
            if let Some((ti, ci)) = self.locate(id) {
                if !self.tracks[ti].locked {
                    let c = &self.tracks[ti].clips[ci];
                    spans.push((ti, c.start, c.end()));
                }
            }
        }
        let n = self.delete(ids);
        // process from right to left so earlier shifts don't disturb later ones
        spans.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        if sync_all {
            // merge spans across tracks into global holes
            let mut holes: Vec<(f64, f64)> = spans.iter().map(|s| (s.1, s.2)).collect();
            holes.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let mut merged: Vec<(f64, f64)> = vec![];
            for h in holes {
                if let Some(last) = merged.last_mut() {
                    if h.0 <= last.1 + EPS {
                        last.1 = last.1.max(h.1);
                        continue;
                    }
                }
                merged.push(h);
            }
            for (a, b) in merged.into_iter().rev() {
                // only ripple if the hole is empty on every track
                let free = self.tracks.iter().all(|t| t.clips_in(a + EPS, b - EPS).next().is_none());
                if free {
                    self.shift_after(None, a, -(b - a));
                }
            }
        } else {
            for (ti, a, b) in spans {
                let free = self.tracks[ti].clips_in(a + EPS, b - EPS).next().is_none();
                if free {
                    self.shift_after(Some(ti), a, -(b - a));
                }
            }
        }
        n
    }

    /// Move every clip starting at/after `t` by dt (on one track or all unlocked tracks).
    pub fn shift_after(&mut self, ti: Option<usize>, t: f64, dt: f64) {
        for (i, tr) in self.tracks.iter_mut().enumerate() {
            if tr.locked || ti.map(|x| x != i).unwrap_or(false) {
                continue;
            }
            for c in tr.clips.iter_mut() {
                if c.start >= t - EPS {
                    c.start = (c.start + dt).max(0.0);
                }
            }
            tr.sort();
        }
        for m in self.markers.iter_mut() {
            if ti.is_none() && m.t >= t - EPS {
                m.t = (m.t + dt).max(0.0);
            }
        }
    }

    /// Close the gap containing t on track ti (ripple delete of empty space).
    pub fn close_gap_at(&mut self, ti: usize, t: f64) -> bool {
        let tr = &self.tracks[ti];
        if tr.locked || tr.clip_at(t).is_some() {
            return false;
        }
        let prev_end = tr.clips.iter().filter(|c| c.end() <= t + EPS).map(|c| c.end()).fold(0.0, f64::max);
        let next_start = tr.clips.iter().filter(|c| c.start >= t - EPS).map(|c| c.start).fold(f64::INFINITY, f64::min);
        if !next_start.is_finite() {
            return false;
        }
        self.shift_after(Some(ti), next_start, -(next_start - prev_end));
        true
    }

    /// Remove every gap on a track.
    pub fn close_all_gaps(&mut self, ti: usize) {
        if self.tracks[ti].locked {
            return;
        }
        let tr = &mut self.tracks[ti];
        let mut pos = 0.0;
        for c in tr.clips.iter_mut() {
            c.start = pos;
            pos += c.duration;
        }
    }

    // ------------------------------------------------------------ move

    /// Move clips by dt seconds and dtrack tracks (overwriting the destination).
    /// Fails (returns false) if a clip would land on an incompatible or locked track.
    pub fn move_clips(&mut self, ids: &[String], dt: f64, dtrack: i32) -> bool {
        let ids = self.expand_selection(ids);
        let mut moving: Vec<(usize, Clip)> = vec![];
        for id in &ids {
            if let Some((ti, ci)) = self.locate(id) {
                if self.tracks[ti].locked {
                    return false;
                }
                moving.push((ti, self.tracks[ti].clips[ci].clone()));
            }
        }
        if moving.is_empty() {
            return false;
        }
        // clamp so nothing goes before 0
        let min_start = moving.iter().map(|(_, c)| c.start).fold(f64::INFINITY, f64::min);
        let dt = dt.max(-min_start);
        // destination tracks: move within same kind; audio clips of a link stay on audio
        let mut dests = vec![];
        for (ti, c) in &moving {
            let kind = self.tracks[*ti].kind;
            let same_kind: Vec<usize> = (0..self.tracks.len()).filter(|&i| self.tracks[i].kind == kind).collect();
            let pos = same_kind.iter().position(|&i| i == *ti).unwrap() as i32;
            // audio tracks are displayed top->down, video bottom->up; dtrack is
            // "up" positive in display terms for video, down for audio
            let np = (pos + if kind == TrackKind::Video { dtrack } else { -dtrack }).clamp(0, same_kind.len() as i32 - 1);
            let dest = same_kind[np as usize];
            if self.tracks[dest].locked {
                return false;
            }
            dests.push((dest, c.id.clone()));
        }
        self.delete(&ids);
        let keep: HashSet<String> = HashSet::new();
        for ((_, mut c), (dest, _)) in moving.into_iter().zip(dests) {
            c.start = (c.start + dt).max(0.0);
            clear_region(&mut self.tracks[dest], c.start, c.end(), &keep);
            self.tracks[dest].clips.push(c);
            self.tracks[dest].sort();
        }
        true
    }

    /// Insert-move: lift clips and ripple them into position t on their track.
    pub fn move_clip_to_track(&mut self, id: &str, ti: usize, start: f64, mode: PlaceMode) -> bool {
        let Some((oti, ci)) = self.locate(id) else { return false };
        if self.tracks[oti].locked || self.tracks[ti].locked || self.tracks[oti].kind != self.tracks[ti].kind {
            return false;
        }
        let mut c = self.tracks[oti].clips.remove(ci);
        c.start = start.max(0.0);
        self.place(ti, c, mode).is_some()
    }

    // ------------------------------------------------------------ trimming

    /// Max source time available for a clip (None = unlimited, e.g. images/text).
    fn source_limit(c: &Clip, media: &std::collections::BTreeMap<String, MediaItem>) -> Option<f64> {
        if c.kind != ClipKind::Media {
            return None;
        }
        let m = media.get(c.media_id.as_deref()?)?;
        if m.kind == MediaKind::Image {
            None
        } else {
            Some(m.duration)
        }
    }

    /// Move the clip's in-edge to timeline time `new_start` (trim/extend head).
    /// With ripple, the clip's end stays fixed in source and later clips shift.
    pub fn trim_start(&mut self, id: &str, new_start: f64, media: &std::collections::BTreeMap<String, MediaItem>, ripple: bool) -> bool {
        let Some((ti, ci)) = self.locate(id) else { return false };
        if self.tracks[ti].locked {
            return false;
        }
        let c = self.tracks[ti].clips[ci].clone();
        let speed = c.speed.at(0.0).abs().max(1e-9);
        let prev_end = if ci > 0 { self.tracks[ti].clips[ci - 1].end() } else { 0.0 };
        let mut ns = new_start.clamp(if ripple { 0.0 } else { prev_end }, c.end() - self.frame_dur());
        let limit_src = Self::source_limit(&c, media);
        // cannot extend before source 0
        if limit_src.is_some() || c.kind == ClipKind::Media {
            let max_extend = if c.reverse {
                limit_src.map(|l| (l - (c.source_in + c.source_span())) / speed).unwrap_or(f64::INFINITY)
            } else {
                c.source_in / speed
            };
            ns = ns.max(c.start - max_extend.max(0.0));
        }
        let d = ns - c.start; // >0 = trimming in, <0 = extending
        let mut n = c.clone();
        n.start = ns;
        n.duration = c.duration - d;
        if !c.reverse {
            n.source_in = (c.source_in + d * speed).max(0.0);
        }
        shift_clip_anims(&mut n, -d);
        if ripple {
            n.start = c.start;
            let tr = &mut self.tracks[ti];
            tr.clips[ci] = n;
            for x in tr.clips.iter_mut().skip(ci + 1) {
                x.start -= d;
            }
        } else {
            self.tracks[ti].clips[ci] = n;
        }
        true
    }

    /// Move the clip's out-edge to `new_end`.
    pub fn trim_end(&mut self, id: &str, new_end: f64, media: &std::collections::BTreeMap<String, MediaItem>, ripple: bool) -> bool {
        let Some((ti, ci)) = self.locate(id) else { return false };
        if self.tracks[ti].locked {
            return false;
        }
        let c = self.tracks[ti].clips[ci].clone();
        let speed = c.speed.at(c.duration).abs().max(1e-9);
        let next_start = self.tracks[ti].clips.get(ci + 1).map(|x| x.start).unwrap_or(f64::INFINITY);
        let mut ne = new_end.max(c.start + self.frame_dur());
        if !ripple {
            ne = ne.min(next_start);
        }
        if let Some(l) = Self::source_limit(&c, media) {
            let avail = if c.reverse { c.source_in } else { l - (c.source_in + c.source_span()) };
            ne = ne.min(c.end() + avail.max(0.0) / speed);
        }
        let d = ne - c.end();
        let mut n = c.clone();
        n.duration = c.duration + d;
        if c.reverse {
            n.source_in = (c.source_in - d * speed).max(0.0);
        }
        let tr = &mut self.tracks[ti];
        tr.clips[ci] = n;
        if ripple {
            for x in tr.clips.iter_mut().skip(ci + 1) {
                x.start += d;
            }
        }
        true
    }

    /// Rolling edit: move the cut between two adjacent clips on a track.
    pub fn roll(&mut self, left_id: &str, right_id: &str, new_cut: f64, media: &std::collections::BTreeMap<String, MediaItem>) -> bool {
        let (Some(l), Some(r)) = (self.clip(left_id).cloned(), self.clip(right_id).cloned()) else { return false };
        if (l.end() - r.start).abs() > 1e-3 {
            return false;
        }
        let mut cut = new_cut.clamp(l.start + self.frame_dur(), r.end() - self.frame_dur());
        // limits from source availability
        if let Some(lim) = Self::source_limit(&l, media) {
            cut = cut.min(l.end() + (lim - (l.source_in + l.source_span())).max(0.0) / l.speed.at(l.duration).abs().max(1e-9));
        }
        if r.kind == ClipKind::Media && !r.reverse {
            cut = cut.max(r.start - r.source_in / r.speed.at(0.0).abs().max(1e-9));
        }
        let old = l.end();
        // apply: extend/shrink left end, then right start (no gaps in between)
        let (ti, li) = self.locate(left_id).unwrap();
        if self.tracks[ti].locked {
            return false;
        }
        {
            let c = &mut self.tracks[ti].clips[li];
            c.duration += cut - old;
        }
        let (ti2, ri) = self.locate(right_id).unwrap();
        let c = &mut self.tracks[ti2].clips[ri];
        let d = cut - c.start;
        let speed = c.speed.at(0.0).abs();
        c.start = cut;
        c.duration -= d;
        if !c.reverse {
            c.source_in = (c.source_in + d * speed).max(0.0);
        }
        shift_clip_anims(c, -d);
        true
    }

    /// Slip: change which part of the source is shown, keeping position/length.
    pub fn slip(&mut self, id: &str, d_source: f64, media: &std::collections::BTreeMap<String, MediaItem>) -> bool {
        let Some(c) = self.clip(id).cloned() else { return false };
        let (ti, ci) = self.locate(id).unwrap();
        if self.tracks[ti].locked {
            return false;
        }
        let max_in = Self::source_limit(&c, media).map(|l| (l - c.source_span()).max(0.0)).unwrap_or(f64::INFINITY);
        self.tracks[ti].clips[ci].source_in = (c.source_in + d_source).clamp(0.0, max_in);
        true
    }

    /// Slide: move a clip between its neighbours, which are trimmed to keep
    /// the overall timing.
    pub fn slide(&mut self, id: &str, dt: f64, media: &std::collections::BTreeMap<String, MediaItem>) -> bool {
        let Some((ti, ci)) = self.locate(id) else { return false };
        if self.tracks[ti].locked {
            return false;
        }
        let tr = &self.tracks[ti];
        let c = tr.clips[ci].clone();
        let prev = if ci > 0 { Some(tr.clips[ci - 1].clone()) } else { None };
        let next = tr.clips.get(ci + 1).cloned();
        let mut dt = dt;
        // bounds: neighbours keep at least a frame; prev can't extend beyond its source
        let fd = self.frame_dur();
        if let Some(p) = &prev {
            if (p.end() - c.start).abs() < 1e-3 {
                dt = dt.max(-(p.duration - fd));
                if dt > 0.0 {
                    if let Some(l) = Self::source_limit(p, media) {
                        dt = dt.min((l - (p.source_in + p.source_span())).max(0.0) / p.speed.at(0.0).abs().max(1e-9));
                    }
                }
            } else {
                dt = dt.max(p.end() - c.start);
            }
        } else {
            dt = dt.max(-c.start);
        }
        if let Some(n) = &next {
            if (n.start - c.end()).abs() < 1e-3 {
                dt = dt.min(n.duration - fd);
                if dt < 0.0 && n.kind == ClipKind::Media && !n.reverse {
                    dt = dt.max(-n.source_in / n.speed.at(0.0).abs().max(1e-9));
                }
            } else {
                dt = dt.min(n.start - c.end());
            }
        }
        let tr = &mut self.tracks[ti];
        if let Some(p) = &prev {
            if (p.end() - c.start).abs() < 1e-3 {
                tr.clips[ci - 1].duration += dt;
            }
        }
        if let Some(n) = &next {
            if (n.start - c.end()).abs() < 1e-3 {
                let x = &mut tr.clips[ci + 1];
                let sp = x.speed.at(0.0).abs();
                x.start += dt;
                x.duration -= dt;
                if !x.reverse {
                    x.source_in = (x.source_in + dt * sp).max(0.0);
                }
                shift_clip_anims(x, -dt);
            }
        }
        tr.clips[ci].start += dt;
        true
    }

    // ------------------------------------------------------------ misc ops

    /// Duplicate clips right after the selection's end (same tracks).
    pub fn duplicate(&mut self, ids: &[String]) -> Vec<String> {
        let ids = self.expand_selection(ids);
        let clips: Vec<(usize, Clip)> = ids
            .iter()
            .filter_map(|id| self.locate(id).map(|(t, c)| (t, self.tracks[t].clips[c].clone())))
            .collect();
        if clips.is_empty() {
            return vec![];
        }
        let s0 = clips.iter().map(|c| c.1.start).fold(f64::INFINITY, f64::min);
        let s1 = clips.iter().map(|c| c.1.end()).fold(0.0, f64::max);
        let dt = s1 - s0;
        let mut new = vec![];
        let mut relink: std::collections::HashMap<String, String> = Default::default();
        for (ti, mut c) in clips {
            c.fresh_ids();
            if let Some(l) = c.link_id.clone() {
                c.link_id = Some(relink.entry(l).or_insert_with(|| new_id("l")).clone());
            }
            if let Some(g) = c.group_id.clone() {
                c.group_id = Some(relink.entry(g).or_insert_with(|| new_id("g")).clone());
            }
            c.start += dt;
            if let Some(id) = self.place(ti, c, PlaceMode::Overwrite) {
                new.push(id);
            }
        }
        new
    }

    pub fn group(&mut self, ids: &[String]) -> Option<String> {
        if ids.len() < 2 {
            return None;
        }
        let g = new_id("g");
        for id in ids {
            if let Some(c) = self.clip_mut(id) {
                c.group_id = Some(g.clone());
            }
        }
        Some(g)
    }

    pub fn ungroup(&mut self, ids: &[String]) {
        for id in ids {
            if let Some(c) = self.clip_mut(id) {
                c.group_id = None;
            }
        }
    }

    pub fn link(&mut self, ids: &[String]) -> Option<String> {
        if ids.len() < 2 {
            return None;
        }
        let l = new_id("l");
        for id in ids {
            if let Some(c) = self.clip_mut(id) {
                c.link_id = Some(l.clone());
            }
        }
        Some(l)
    }

    pub fn unlink(&mut self, ids: &[String]) {
        for id in ids {
            if let Some(c) = self.clip_mut(id) {
                c.link_id = None;
            }
        }
    }

    /// Change speed keeping the same source span (clip duration changes).
    /// Later clips on the track ripple when `ripple` is set.
    pub fn set_speed(&mut self, id: &str, speed: f64, ripple: bool) -> bool {
        let Some((ti, ci)) = self.locate(id) else { return false };
        if self.tracks[ti].locked || speed.abs() < 1e-6 {
            return false;
        }
        let c = self.tracks[ti].clips[ci].clone();
        let span = c.source_span();
        let new_dur = (span / speed).max(self.frame_dur());
        let d = new_dur - c.duration;
        let ratio = new_dur / c.duration.max(1e-9);
        let mut n = c.clone();
        n.speed = Anim::Const(speed);
        n.duration = new_dur;
        n.transform.for_each_anim(|a| a.scale_time(ratio));
        let tr = &mut self.tracks[ti];
        tr.clips[ci] = n;
        if ripple {
            for x in tr.clips.iter_mut().skip(ci + 1) {
                x.start += d;
            }
        } else if d > 0.0 {
            // overwrite whatever follows
            let end = tr.clips[ci].end();
            let keep: HashSet<String> = [id.to_string()].into_iter().collect();
            clear_region(tr, c.end(), end, &keep);
        }
        true
    }

    /// Speed ramp: set speed keys (clip-local time, speed) and recompute duration
    /// so the clip consumes the same source span.
    pub fn set_speed_ramp(&mut self, id: &str, keys: &[(f64, f64, Interp)]) -> bool {
        let Some(c) = self.clip_mut(id) else { return false };
        if keys.is_empty() {
            return false;
        }
        let span = c.source_span();
        let mut a: Anim<f64> = Anim::Const(keys[0].1);
        for &(t, v, i) in keys {
            a.set_key(t, v.max(0.01), i);
        }
        // find duration d with integral(a, d) == span (monotonic, bisection)
        let (mut lo, mut hi) = (0.0, span / 0.01 + 1.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if a.integrate(mid) < span {
                lo = mid
            } else {
                hi = mid
            }
        }
        c.speed = a;
        c.duration = hi;
        true
    }

    /// Insert a freeze frame of `dur` seconds at timeline time t on the clip.
    pub fn freeze_frame(&mut self, id: &str, t: f64, dur: f64) -> Option<String> {
        let (ti, _) = self.locate(id)?;
        let c = self.clip(id)?.clone();
        if !c.contains(t) {
            return None;
        }
        let src = c.source_time(t);
        let right = if t > c.start + EPS { self.split(id, t) } else { Some(id.to_string()) };
        let mut f = c.clone();
        f.fresh_ids();
        f.start = t;
        f.duration = dur;
        f.source_in = src;
        f.speed = Anim::Const(0.0);
        f.reverse = false;
        f.transition_in = None;
        f.fade_in = 0.0;
        f.fade_out = 0.0;
        f.audio.mute = true;
        f.name = format!("{} (congelado)", c.display_name());
        f.link_id = None;
        f.transform.for_each_anim(|a| {
            let v = a.at(t - c.start);
            *a = Anim::Const(v)
        });
        // ripple the right part on this track
        if let Some(r) = right {
            if let Some((ti2, ci2)) = self.locate(&r) {
                let tr = &mut self.tracks[ti2];
                for x in tr.clips.iter_mut().skip(ci2) {
                    x.start += dur;
                }
            }
        }
        let fid = f.id.clone();
        self.tracks[ti].clips.push(f);
        self.tracks[ti].sort();
        Some(fid)
    }

    pub fn reverse_clip(&mut self, id: &str) -> bool {
        match self.clip_mut(id) {
            Some(c) => {
                c.reverse = !c.reverse;
                true
            }
            None => false,
        }
    }

    pub fn add_track(&mut self, kind: TrackKind) -> String {
        let n = self.tracks.iter().filter(|t| t.kind == kind).count() + 1;
        let name = format!("{}{}", if kind == TrackKind::Video { "V" } else { "A" }, n);
        let t = Track::new(kind, &name);
        let id = t.id.clone();
        // keep video tracks before audio tracks
        let pos = match kind {
            TrackKind::Video => self.tracks.iter().rposition(|t| t.kind == TrackKind::Video).map(|i| i + 1).unwrap_or(0),
            TrackKind::Audio => self.tracks.len(),
        };
        self.tracks.insert(pos, t);
        id
    }

    pub fn remove_track(&mut self, id: &str) -> bool {
        let Some(i) = self.track_index(id) else { return false };
        let kind = self.tracks[i].kind;
        if self.tracks.iter().filter(|t| t.kind == kind).count() <= 1 {
            return false;
        }
        self.tracks.remove(i);
        true
    }

    pub fn add_marker(&mut self, t: f64, name: &str) {
        self.markers.push(Marker { t, name: name.into(), color: [0.2, 0.7, 1.0, 1.0], duration: 0.0 });
        self.markers.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
    }

    pub fn first_free_track(&self, kind: TrackKind, t0: f64, t1: f64) -> Option<usize> {
        self.tracks
            .iter()
            .enumerate()
            .find(|(_, t)| t.kind == kind && !t.locked && t.clips_in(t0, t1).next().is_none())
            .map(|(i, _)| i)
    }

    /// Index of a free track of `kind` for [t0,t1); creates one if needed.
    pub fn free_track_or_new(&mut self, kind: TrackKind, t0: f64, t1: f64) -> usize {
        if let Some(i) = self.first_free_track(kind, t0, t1) {
            return i;
        }
        let id = self.add_track(kind);
        self.track_index(&id).unwrap()
    }

    /// Validate invariants (sorted, no overlaps, positive durations). Used by tests and debug builds.
    pub fn check(&self) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for t in &self.tracks {
            for w in t.clips.windows(2) {
                if w[0].start > w[1].start + EPS {
                    return Err(format!("track {} unsorted", t.name));
                }
                if w[0].end() > w[1].start + 1e-4 {
                    return Err(format!("track {} overlap {} / {}", t.name, w[0].id, w[1].id));
                }
            }
            for c in &t.clips {
                if c.duration <= 0.0 {
                    return Err(format!("clip {} non-positive duration", c.id));
                }
                if !seen.insert(c.id.clone()) {
                    return Err(format!("duplicate clip id {}", c.id));
                }
            }
        }
        Ok(())
    }
}

impl Project {
    /// Add a media item to the active sequence at time t: video goes to a video
    /// track, its audio to a linked audio clip. Returns the created clip ids.
    pub fn insert_media(&mut self, media_id: &str, t: f64, vtrack: Option<usize>, mode: PlaceMode) -> Vec<String> {
        let Some(m) = self.media.get(media_id).cloned() else { return vec![] };
        let dur = m.default_clip_duration();
        let seq = self.seq_mut();
        // first video into an empty sequence: adopt its format (like "new sequence from clip")
        if m.kind == MediaKind::Video && m.width > 0 && m.height > 0 && seq.tracks.iter().all(|t| t.clips.is_empty()) {
            seq.width = m.width + (m.width & 1);
            seq.height = m.height + (m.height & 1);
            if m.fps > 1.0 && m.fps < 241.0 {
                seq.fps = m.fps;
            }
        }
        let mut ids = vec![];
        let link = if m.has_video && m.has_audio { Some(new_id("l")) } else { None };
        let name = if m.name.is_empty() { m.path.clone() } else { m.name.clone() };
        if m.has_video || m.kind == MediaKind::Image {
            let ti = vtrack.filter(|&i| seq.tracks.get(i).map(|t| t.kind == TrackKind::Video).unwrap_or(false))
                .unwrap_or_else(|| seq.tracks.iter().position(|t| t.kind == TrackKind::Video && !t.locked).unwrap_or(0));
            let mut c = Clip::media(media_id, &name, t, dur, 0.0);
            c.link_id = link.clone();
            if let Some(id) = seq.place(ti, c, mode) {
                ids.push(id);
            }
        }
        if m.has_audio {
            let ti = if m.has_video {
                seq.tracks.iter().position(|t| t.kind == TrackKind::Audio && !t.locked)
            } else {
                vtrack.filter(|&i| seq.tracks.get(i).map(|t| t.kind == TrackKind::Audio).unwrap_or(false))
                    .or_else(|| seq.tracks.iter().position(|t| t.kind == TrackKind::Audio && !t.locked))
            };
            let ti = match ti {
                Some(i) => i,
                None => {
                    let id = seq.add_track(TrackKind::Audio);
                    seq.track_index(&id).unwrap()
                }
            };
            let mut c = Clip::media(media_id, &name, t, dur, 0.0);
            c.link_id = link;
            if let Some(id) = seq.place(ti, c, mode) {
                ids.push(id);
            }
        }
        ids
    }

    /// Turn the given clips into a nested sequence, replacing them with one
    /// sequence clip on the lowest video track involved.
    pub fn nest(&mut self, ids: &[String]) -> Option<String> {
        let seq = self.seq().clone();
        let picked: Vec<(usize, Clip)> = ids.iter().filter_map(|id| seq.locate(id).map(|(t, c)| (t, seq.tracks[t].clips[c].clone()))).collect();
        if picked.is_empty() {
            return None;
        }
        let t0 = picked.iter().map(|p| p.1.start).fold(f64::INFINITY, f64::min);
        let t1 = picked.iter().map(|p| p.1.end()).fold(0.0, f64::max);
        let mut nested = Sequence { name: format!("Aninhada {}", self.sequences.len()), width: seq.width, height: seq.height, fps: seq.fps, sample_rate: seq.sample_rate, ..Default::default() };
        for t in &seq.tracks {
            nested.tracks.push(Track::new(t.kind, &t.name));
        }
        for (ti, c) in &picked {
            let mut c = c.clone();
            c.start -= t0;
            c.transition_in = None;
            nested.tracks[*ti].clips.push(c);
        }
        for t in nested.tracks.iter_mut() {
            t.sort();
        }
        let nid = nested.id.clone();
        let lowest_v = picked.iter().filter(|p| seq.tracks[p.0].kind == TrackKind::Video).map(|p| p.0).min();
        self.sequences.push(nested);
        let s = self.seq_mut();
        s.delete(ids);
        let ti = lowest_v.unwrap_or_else(|| s.tracks.iter().position(|t| t.kind == TrackKind::Video).unwrap_or(0));
        let c = Clip { kind: ClipKind::Sequence, sequence_id: Some(nid.clone()), name: "Sequência aninhada".into(), start: t0, duration: t1 - t0, ..Default::default() };
        s.place(ti, c, PlaceMode::Overwrite)
    }

    /// Create a multicam clip from media items (offsets = sync points) on a new
    /// sequence position t.
    pub fn create_multicam(&mut self, media_ids: &[String], offsets: &[f64], t: f64) -> Option<String> {
        if media_ids.len() < 2 {
            return None;
        }
        let durs: Vec<f64> = media_ids.iter().zip(offsets).filter_map(|(id, o)| self.media.get(id).map(|m| m.duration - o)).collect();
        let dur = durs.iter().cloned().fold(f64::INFINITY, f64::min).max(0.1);
        let mc = Multicam {
            angles: media_ids.iter().zip(offsets).map(|(id, o)| Angle { media_id: id.clone(), offset: *o }).collect(),
            active: Anim::Const(0),
            audio_angle: 0,
        };
        let seq = self.seq_mut();
        let ti = seq.free_track_or_new(TrackKind::Video, t, t + dur);
        let c = Clip { kind: ClipKind::Multicam, name: "Multicâmera".into(), start: t, duration: dur, multicam: Some(mc), ..Default::default() };
        seq.place(ti, c, PlaceMode::Overwrite)
    }

    /// Switch the multicam angle from timeline time t onwards.
    pub fn multicam_switch(&mut self, clip_id: &str, t: f64, angle: i64) -> bool {
        let Some(c) = self.seq_mut().clip_mut(clip_id) else { return false };
        let local = t - c.start;
        match c.multicam.as_mut() {
            Some(m) => {
                if !m.active.is_animated() {
                    let a0 = m.active.at(0.0);
                    m.active.set_key(0.0, a0, Interp::Hold);
                }
                m.active.set_key(local, angle, Interp::Hold);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn media() -> BTreeMap<String, MediaItem> {
        let mut m = BTreeMap::new();
        m.insert("m".to_string(), MediaItem { id: "m".into(), duration: 100.0, has_video: true, has_audio: true, ..Default::default() });
        m
    }

    fn seq_with(clips: &[(f64, f64, f64)]) -> Sequence {
        let mut s = Sequence::new("t", 1920, 1080, 30.0, 2, 2);
        for &(st, d, si) in clips {
            s.tracks[0].clips.push(Clip::media("m", "c", st, d, si));
        }
        s.tracks[0].sort();
        s
    }

    #[test]
    fn first_video_sets_sequence_format() {
        let mut p = Project::new("p", 1920, 1080, 30.0);
        let v = MediaItem { kind: MediaKind::Video, duration: 5.0, width: 1080, height: 1920, fps: 60.0, has_video: true, has_audio: true, ..Default::default() };
        let id = p.add_media(v.clone());
        p.insert_media(&id, 0.0, None, PlaceMode::Overwrite);
        assert_eq!((p.seq().width, p.seq().height, p.seq().fps), (1080, 1920, 60.0));
        // a second, different clip does not change it again
        let id2 = p.add_media(MediaItem { width: 640, height: 480, fps: 25.0, ..v });
        p.insert_media(&id2, 5.0, None, PlaceMode::Overwrite);
        assert_eq!((p.seq().width, p.seq().height), (1080, 1920));
        p.seq().check().unwrap();
    }

    #[test]
    fn overwrite_place_splits_underlying() {
        let mut s = seq_with(&[(0.0, 10.0, 0.0)]);
        s.place(0, Clip::solid([1.0; 4], 4.0, 2.0), PlaceMode::Overwrite);
        s.check().unwrap();
        let t = &s.tracks[0];
        assert_eq!(t.clips.len(), 3);
        assert!((t.clips[2].start - 6.0).abs() < 1e-9);
        assert!((t.clips[2].source_in - 6.0).abs() < 1e-9);
    }

    #[test]
    fn insert_place_ripples() {
        let mut s = seq_with(&[(0.0, 10.0, 0.0)]);
        s.place(0, Clip::solid([1.0; 4], 4.0, 2.0), PlaceMode::Insert);
        s.check().unwrap();
        let t = &s.tracks[0];
        assert_eq!(t.clips.len(), 3);
        assert!((t.clips[2].start - 6.0).abs() < 1e-9);
        assert!((t.clips[2].source_in - 4.0).abs() < 1e-9);
        assert!((t.end() - 12.0).abs() < 1e-9);
    }

    #[test]
    fn split_keeps_sync_and_keys() {
        let mut s = seq_with(&[(2.0, 10.0, 5.0)]);
        let id = s.tracks[0].clips[0].id.clone();
        s.clip_mut(&id).unwrap().transform.x.set_key(0.0, 0.0, Interp::Linear);
        s.clip_mut(&id).unwrap().transform.x.set_key(10.0, 100.0, Interp::Linear);
        let r = s.split(&id, 6.0).unwrap();
        s.check().unwrap();
        let rc = s.clip(&r).unwrap();
        assert!((rc.source_in - 9.0).abs() < 1e-9);
        assert!((rc.transform.x.at(0.0) - 40.0).abs() < 1e-6);
        assert!((rc.transform.x.at(6.0) - 100.0).abs() < 1e-6);
        let lc = s.clip(&id).unwrap();
        assert!((lc.duration - 4.0).abs() < 1e-9);
    }

    #[test]
    fn split_reverse_clip() {
        let mut s = seq_with(&[(0.0, 10.0, 0.0)]);
        let id = s.tracks[0].clips[0].id.clone();
        s.clip_mut(&id).unwrap().reverse = true;
        // at t=0 shows source 10, at t=10 source 0
        let r = s.split(&id, 4.0).unwrap();
        let l = s.clip(&id).unwrap();
        let rc = s.clip(&r).unwrap();
        assert!((l.source_time(0.0) - 10.0).abs() < 1e-9);
        assert!((l.source_time(3.999999) - 6.0).abs() < 1e-4);
        assert!((rc.source_time(4.0) - 6.0).abs() < 1e-9);
        assert!((rc.source_time(10.0) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn ripple_delete_closes_gap() {
        let mut s = seq_with(&[(0.0, 2.0, 0.0), (2.0, 3.0, 10.0), (5.0, 1.0, 20.0)]);
        let mid = s.tracks[0].clips[1].id.clone();
        s.ripple_delete(&[mid], false);
        s.check().unwrap();
        assert_eq!(s.tracks[0].clips.len(), 2);
        assert!((s.tracks[0].clips[1].start - 2.0).abs() < 1e-9);
    }

    #[test]
    fn trims_respect_media_and_neighbours() {
        let m = media();
        let mut s = seq_with(&[(0.0, 2.0, 0.0), (5.0, 3.0, 10.0)]);
        let b = s.tracks[0].clips[1].id.clone();
        // extend head of b: limited by previous clip end (2.0)
        s.trim_start(&b, 0.0, &m, false);
        let c = s.clip(&b).unwrap();
        assert!((c.start - 2.0).abs() < 1e-9);
        assert!((c.source_in - 7.0).abs() < 1e-9);
        // extend tail limited by media duration 100
        s.trim_end(&b, 1000.0, &m, false);
        let c = s.clip(&b).unwrap();
        assert!((c.source_in + c.source_span() - 100.0).abs() < 1e-6);
        s.check().unwrap();
    }

    #[test]
    fn roll_slip_slide() {
        let m = media();
        let mut s = seq_with(&[(0.0, 2.0, 10.0), (2.0, 2.0, 30.0), (4.0, 2.0, 50.0)]);
        let a = s.tracks[0].clips[0].id.clone();
        let b = s.tracks[0].clips[1].id.clone();
        assert!(s.roll(&a, &b, 2.5, &m));
        assert!((s.clip(&a).unwrap().duration - 2.5).abs() < 1e-9);
        assert!((s.clip(&b).unwrap().source_in - 30.5).abs() < 1e-9);
        s.check().unwrap();
        assert!(s.slip(&b, 1.0, &m));
        assert!((s.clip(&b).unwrap().source_in - 31.5).abs() < 1e-9);
        assert!(s.slide(&b, 0.5, &m));
        s.check().unwrap();
        assert!((s.clip(&b).unwrap().start - 3.0).abs() < 1e-9);
        assert!((s.tracks[0].clips[0].duration - 3.0).abs() < 1e-9);
        assert!((s.tracks[0].clips[2].start - 4.5).abs() < 1e-9);
        assert!((s.tracks[0].clips[2].source_in - 50.5).abs() < 1e-9);
    }

    #[test]
    fn speed_and_ramp() {
        let mut s = seq_with(&[(0.0, 4.0, 0.0), (4.0, 2.0, 50.0)]);
        let a = s.tracks[0].clips[0].id.clone();
        s.set_speed(&a, 2.0, true);
        assert!((s.clip(&a).unwrap().duration - 2.0).abs() < 1e-9);
        assert!((s.tracks[0].clips[1].start - 2.0).abs() < 1e-9);
        s.set_speed_ramp(&a, &[(0.0, 1.0, Interp::Linear), (1.0, 3.0, Interp::Linear)]);
        let c = s.clip(&a).unwrap();
        assert!((c.source_span() - 4.0).abs() < 1e-3);
    }

    #[test]
    fn move_and_duplicate_linked() {
        let mut p = Project::default();
        p.media.insert("m".into(), MediaItem { id: "m".into(), duration: 10.0, has_video: true, has_audio: true, ..Default::default() });
        let ids = p.insert_media("m", 0.0, None, PlaceMode::Overwrite);
        assert_eq!(ids.len(), 2);
        let s = p.seq_mut();
        assert!(s.move_clips(&ids[..1], 3.0, 0));
        for id in &ids {
            assert!((s.clip(id).unwrap().start - 3.0).abs() < 1e-9, "linked audio follows");
        }
        let d = s.duplicate(&ids[..1]);
        assert_eq!(d.len(), 2);
        s.check().unwrap();
        assert!((s.clip(&d[0]).unwrap().start - 13.0).abs() < 1e-9);
    }

    #[test]
    fn freeze_and_nest() {
        let mut p = Project::default();
        p.media.insert("m".into(), MediaItem { id: "m".into(), duration: 10.0, has_video: true, ..Default::default() });
        let ids = p.insert_media("m", 0.0, None, PlaceMode::Overwrite);
        let f = p.seq_mut().freeze_frame(&ids[0], 4.0, 2.0).unwrap();
        let s = p.seq();
        s.check().unwrap();
        let fc = s.clip(&f).unwrap();
        assert!((fc.source_time(5.0) - 4.0).abs() < 1e-9);
        assert!((s.duration() - 12.0).abs() < 1e-9);
        let all: Vec<String> = s.tracks[0].clips.iter().map(|c| c.id.clone()).collect();
        let n = p.nest(&all).unwrap();
        assert_eq!(p.sequences.len(), 2);
        assert_eq!(p.seq().tracks[0].clips.len(), 1);
        assert_eq!(p.seq().clip(&n).unwrap().kind, ClipKind::Sequence);
    }

    #[test]
    fn snapping() {
        let (t, hit) = snap_time(4.97, &[0.0, 5.0, 10.0], 0.1);
        assert_eq!(t, 5.0);
        assert_eq!(hit, Some(5.0));
        let (t, hit) = snap_time(4.5, &[0.0, 5.0], 0.1);
        assert_eq!(t, 4.5);
        assert!(hit.is_none());
    }
}
