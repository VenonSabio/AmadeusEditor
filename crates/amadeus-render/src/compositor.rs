//! Timeline compositor: renders a sequence at a time into a premultiplied
//! RGBA f32 [`Image`].
//!
//! Pipeline per visible clip (video tracks bottom -> top):
//! 1. build a *layer* (decoded frame, solid, text raster or nested sequence),
//! 2. run the clip's effects in layer space (padding the layer when an effect
//!    needs room around it),
//! 3. map it to the output with one inverse-affine bilinear warp (fit mode,
//!    anchor, scale, rotation, flip, crop, position) and blend it onto the
//!    canvas with the clip's blend mode and opacity in the same pass.
//!
//! Transitions render the outgoing and incoming clips into full-canvas
//! layers and hand them to the registered `TransitionDef`. Adjustment clips
//! run their effects on everything composited below them.
//!
//! The output may be a preview scale of the sequence: every sequence-pixel
//! quantity is multiplied by `out_w / seq.width`, and effects receive the
//! matching `FxContext::scale`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use amadeus_core::model::{BlendMode, Clip, ClipKind, Effect, Fit, MediaItem, MediaKind, Project, Sequence, TrackKind};
use amadeus_media::{MediaPool, VideoFrame};
use parking_lot::Mutex;
use rayon::prelude::*;

use crate::image::{premul, Image, LUT_U8};
use crate::registry::{effect_def, seed_of, transition_def, FxContext};
use crate::text::{self, TextLayer};

/// Maximum nesting depth of sequence clips (guards against cycles).
pub const MAX_NEST_DEPTH: u32 = 8;
const TEXT_CACHE_MAX: usize = 256;
/// Tolerance for "clip A ends where clip B starts".
const ADJACENT_EPS: f64 = 1e-3;

// ------------------------------------------------------------------ affine

/// 2D affine map: x' = a x + c y + e, y' = b x + d y + f.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine {
    pub const IDENTITY: Affine = Affine { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 };

    pub fn translate(x: f64, y: f64) -> Affine {
        Affine { e: x, f: y, ..Self::IDENTITY }
    }
    pub fn scale(x: f64, y: f64) -> Affine {
        Affine { a: x, d: y, ..Self::IDENTITY }
    }
    /// Rotation by `deg` degrees, clockwise on a y-down screen.
    pub fn rotate(deg: f64) -> Affine {
        let (s, c) = deg.to_radians().sin_cos();
        Affine { a: c, b: s, c: -s, d: c, e: 0.0, f: 0.0 }
    }
    /// `self` followed by `n`.
    pub fn then(self, n: Affine) -> Affine {
        Affine {
            a: n.a * self.a + n.c * self.b,
            b: n.b * self.a + n.d * self.b,
            c: n.a * self.c + n.c * self.d,
            d: n.b * self.c + n.d * self.d,
            e: n.a * self.e + n.c * self.f + n.e,
            f: n.b * self.e + n.d * self.f + n.f,
        }
    }
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f)
    }
    pub fn invert(&self) -> Option<Affine> {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-12 || !det.is_finite() {
            return None;
        }
        let id = 1.0 / det;
        let a = self.d * id;
        let b = -self.b * id;
        let c = -self.c * id;
        let d = self.a * id;
        Some(Affine { a, b, c, d, e: -(a * self.e + c * self.f), f: -(b * self.e + d * self.f) })
    }
}

// ------------------------------------------------------------------ blending

#[inline]
fn blend_channel(mode: BlendMode, cb: f32, cs: f32) -> f32 {
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Add => (cb + cs).min(1.0),
        BlendMode::Subtract => (cb - cs).max(0.0),
        BlendMode::Multiply => cb * cs,
        BlendMode::Screen => cb + cs - cb * cs,
        BlendMode::Overlay => hard_light(cs, cb),
        BlendMode::Darken => cb.min(cs),
        BlendMode::Lighten => cb.max(cs),
        BlendMode::Difference => (cb - cs).abs(),
        BlendMode::HardLight => hard_light(cb, cs),
        BlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 { ((16.0 * cb - 12.0) * cb + 4.0) * cb } else { cb.max(0.0).sqrt() };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        BlendMode::ColorDodge => {
            if cb <= 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if cb >= 1.0 {
                1.0
            } else if cs <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs).min(1.0)
            }
        }
    }
}

#[inline]
fn hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb * 2.0 * cs
    } else {
        let s2 = 2.0 * cs - 1.0;
        cb + s2 - cb * s2
    }
}

/// Composite premultiplied `s` onto premultiplied `d` with a blend mode
/// (W3C compositing: separable blend + source-over).
#[inline]
pub fn blend_pixel(mode: BlendMode, d: [f32; 4], s: [f32; 4]) -> [f32; 4] {
    let mut o = d;
    blend_into(&mut o, s, mode);
    o
}

#[inline]
fn blend_into(d: &mut [f32], s: [f32; 4], mode: BlendMode) {
    let sa = s[3];
    if sa <= 0.0 {
        return;
    }
    if mode == BlendMode::Normal {
        let ia = 1.0 - sa;
        d[0] = s[0] + d[0] * ia;
        d[1] = s[1] + d[1] * ia;
        d[2] = s[2] + d[2] * ia;
        d[3] = sa + d[3] * ia;
        return;
    }
    let da = d[3];
    let isa = 1.0 / sa;
    let ida = if da > 1e-6 { 1.0 / da } else { 0.0 };
    for i in 0..3 {
        let cs = s[i] * isa;
        let cb = d[i] * ida;
        let b = blend_channel(mode, cb, cs);
        d[i] = (1.0 - da) * s[i] + (1.0 - sa) * d[i] + sa * da * b;
    }
    d[3] = sa + da - sa * da;
}

/// Blend a same-size image onto `dst`.
pub fn composite_image(dst: &mut Image, src: &Image, mode: BlendMode, opacity: f32) {
    if opacity <= 0.0 || dst.width != src.width || dst.height != src.height {
        return;
    }
    dst.data.par_chunks_exact_mut(4).zip(src.data.par_chunks_exact(4)).for_each(|(d, s)| {
        let s = [s[0] * opacity, s[1] * opacity, s[2] * opacity, s[3] * opacity];
        blend_into(d, s, mode);
    });
}

// ------------------------------------------------------------------ layers

/// Pixel source of a layer.
enum Src {
    Frame(Arc<VideoFrame>),
    Img(Image),
    Text(Arc<TextLayer>),
    /// premultiplied colour over a w x h rectangle
    Solid([f32; 4], f32, f32),
}

impl Src {
    fn size(&self) -> (f32, f32) {
        match self {
            Src::Frame(f) => (f.width as f32, f.height as f32),
            Src::Img(i) => (i.width as f32, i.height as f32),
            Src::Text(t) => (t.image.width as f32, t.image.height as f32),
            Src::Solid(_, w, h) => (*w, *h),
        }
    }

    /// Bilinear sample with edge clamping (edges are anti-aliased by coverage).
    #[inline]
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        match self {
            Src::Frame(f) => sample_frame(f, u, v),
            Src::Img(i) => i.sample(u, v, true),
            Src::Text(t) => t.image.sample(u, v, true),
            Src::Solid(c, _, _) => *c,
        }
    }

    fn into_image(self) -> Image {
        match self {
            Src::Frame(f) => Image::from_frame(&f),
            Src::Img(i) => i,
            Src::Text(t) => t.image.clone(),
            Src::Solid(c, w, h) => {
                let mut img = Image::new(w.round().max(1.0) as u32, h.round().max(1.0) as u32);
                img.data.par_chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&c));
                img
            }
        }
    }
}

#[inline]
fn texel_u8(f: &VideoFrame, x: i64, y: i64) -> [f32; 4] {
    let x = x.clamp(0, f.width as i64 - 1) as usize;
    let y = y.clamp(0, f.height as i64 - 1) as usize;
    let i = (y * f.width as usize + x) * 4;
    let p = &f.data[i..i + 4];
    let a = LUT_U8[p[3] as usize];
    [LUT_U8[p[0] as usize] * a, LUT_U8[p[1] as usize] * a, LUT_U8[p[2] as usize] * a, a]
}

/// Bilinear sample of a straight RGBA8 frame, premultiplying each tap.
#[inline]
fn sample_frame(f: &VideoFrame, u: f32, v: f32) -> [f32; 4] {
    if f.width == 0 || f.height == 0 {
        return [0.0; 4];
    }
    let x = u - 0.5;
    let y = v - 0.5;
    let x0 = x.floor();
    let y0 = y.floor();
    let tx = x - x0;
    let ty = y - y0;
    let (xi, yi) = (x0 as i64, y0 as i64);
    let a = texel_u8(f, xi, yi);
    let b = texel_u8(f, xi + 1, yi);
    let c = texel_u8(f, xi, yi + 1);
    let d = texel_u8(f, xi + 1, yi + 1);
    let mut o = [0.0; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bot - top) * ty;
    }
    o
}

struct Layer {
    src: Src,
    /// content box (x, y, w, h) in source pixels
    content: [f32; 4],
    /// content size in sequence pixels
    size: (f64, f64),
    /// extra uniform scale / offset (sequence px) applied before the clip
    /// transform (text animations)
    anim_scale: f64,
    anim_dx: f64,
    anim_dy: f64,
    opacity: f64,
}

impl Layer {
    /// Source pixels per sequence pixel.
    fn px_per_seq(&self) -> f32 {
        if self.size.0 > 0.0 {
            (self.content[2] as f64 / self.size.0) as f32
        } else {
            1.0
        }
    }
}

/// Uniform/non-uniform factors mapping a native size into the frame.
pub fn fit_factors(native: (f64, f64), frame: (f64, f64), fit: Fit) -> (f64, f64) {
    let (nw, nh) = (native.0.max(1e-9), native.1.max(1e-9));
    match fit {
        Fit::Fit => {
            let k = (frame.0 / nw).min(frame.1 / nh);
            (k, k)
        }
        Fit::Fill => {
            let k = (frame.0 / nw).max(frame.1 / nh);
            (k, k)
        }
        Fit::Stretch => (frame.0 / nw, frame.1 / nh),
        Fit::None => (1.0, 1.0),
    }
}

/// Round a resolution factor (<= 1) up to a quarter-octave step so animated
/// zooms reuse decoded frames instead of decoding every size.
fn quant_factor_up(f: f64) -> f64 {
    if !(f > 0.0) {
        return 1.0 / 64.0;
    }
    if f >= 1.0 {
        return 1.0;
    }
    let k = (-f.log2() * 4.0).floor();
    2f64.powf(-k / 4.0).max(1.0 / 64.0)
}

/// Round a raster scale up to a quarter-octave step.
fn quant_scale_up(x: f64) -> f64 {
    let x = x.clamp(1.0 / 64.0, 16.0);
    let k = (x.log2() * 4.0 - 1e-9).ceil();
    2f64.powf(k / 4.0)
}

/// Source time of a clip at clip-local time `local`. Unlike
/// `Clip::source_time` it does not clamp `local` to the clip, so a clip can
/// be extended into its handles (transitions).
pub fn source_time_unclamped(clip: &Clip, local: f64) -> f64 {
    let t = if clip.reverse {
        clip.source_in + clip.source_span() - clip.speed.integrate(local)
    } else {
        clip.source_in + clip.speed.integrate(local)
    };
    t.max(0.0)
}

fn clamp_to_media(m: &MediaItem, t: f64) -> f64 {
    if m.kind == MediaKind::Video && m.duration > 0.0 {
        let fd = if m.fps > 0.0 { 0.5 / m.fps } else { 1e-3 };
        t.clamp(0.0, (m.duration - fd).max(0.0))
    } else {
        t.max(0.0)
    }
}

fn warn_once(key: &str, msg: &str) {
    static WARNED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let mut w = WARNED.get_or_init(|| Mutex::new(HashSet::new())).lock();
    if w.insert(key.to_string()) {
        log::warn!("{msg}");
    }
}

// ------------------------------------------------------------------ warp

/// Interval of pixel indices x (centres x+0.5) where g0 + gx*(x+0.5) is in [lo, hi].
#[inline]
fn span_for(g0: f64, gx: f64, lo: f64, hi: f64) -> (f64, f64) {
    if gx.abs() < 1e-12 {
        if g0 >= lo && g0 <= hi {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (1.0, 0.0)
        }
    } else {
        let a = (lo - g0) / gx - 0.5;
        let b = (hi - g0) / gx - 0.5;
        (a.min(b), a.max(b))
    }
}

/// Warp `src` through `fwd` (source px -> output px) onto `dst`, restricted
/// to `rect` (x0, y0, x1, y1 in source px), with anti-aliased rect edges.
fn warp_blend(dst: &mut Image, src: &Src, fwd: Affine, rect: [f32; 4], opacity: f32, mode: BlendMode) {
    if opacity <= 0.0 || rect[2] <= rect[0] || rect[3] <= rect[1] || dst.is_empty() {
        return;
    }
    let Some(inv) = fwd.invert() else { return };
    let corners = [(rect[0], rect[1]), (rect[2], rect[1]), (rect[0], rect[3]), (rect[2], rect[3])];
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (x, y) in corners {
        let (px, py) = fwd.apply(x as f64, y as f64);
        bx0 = bx0.min(px);
        by0 = by0.min(py);
        bx1 = bx1.max(px);
        by1 = by1.max(py);
    }
    if !(bx0.is_finite() && by0.is_finite() && bx1.is_finite() && by1.is_finite()) {
        return;
    }
    let (w, h) = (dst.width as i64, dst.height as i64);
    let x_lo = (bx0.floor() as i64 - 1).clamp(0, w);
    let x_hi = (bx1.ceil() as i64 + 1).clamp(0, w);
    let y_lo = (by0.floor() as i64 - 1).clamp(0, h);
    let y_hi = (by1.ceil() as i64 + 1).clamp(0, h);
    if x_lo >= x_hi || y_lo >= y_hi {
        return;
    }
    // output-space length of one source pixel step along u / v (for edge AA)
    let gu = (inv.a * inv.a + inv.c * inv.c).sqrt().max(1e-9) as f32;
    let gv = (inv.b * inv.b + inv.d * inv.d).sqrt().max(1e-9) as f32;
    let (rx0, ry0, rx1, ry1) = (rect[0], rect[1], rect[2], rect[3]);
    let margin_u = gu as f64;
    let margin_v = gv as f64;
    let row_len = dst.width as usize * 4;
    let rows = &mut dst.data[(y_lo as usize) * row_len..(y_hi as usize) * row_len];
    rows.par_chunks_exact_mut(row_len).enumerate().for_each(|(ri, row)| {
        let py = (y_lo as usize + ri) as f64 + 0.5;
        // u(x) = u0 + a*(x+0.5), v(x) = v0 + b*(x+0.5)
        let u0 = inv.c * py + inv.e;
        let v0 = inv.d * py + inv.f;
        let su = span_for(u0, inv.a, rx0 as f64 - margin_u, rx1 as f64 + margin_u);
        let sv = span_for(v0, inv.b, ry0 as f64 - margin_v, ry1 as f64 + margin_v);
        let lo = su.0.max(sv.0).floor().max(x_lo as f64) as i64;
        let hi = (su.1.min(sv.1).ceil() + 1.0).min(x_hi as f64) as i64;
        if lo >= hi {
            return;
        }
        for x in lo..hi {
            let px = x as f64 + 0.5;
            let u = (u0 + inv.a * px) as f32;
            let v = (v0 + inv.b * px) as f32;
            let cov = ((u - rx0) / gu + 0.5).clamp(0.0, 1.0)
                * ((rx1 - u) / gu + 0.5).clamp(0.0, 1.0)
                * ((v - ry0) / gv + 0.5).clamp(0.0, 1.0)
                * ((ry1 - v) / gv + 0.5).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let k = cov * opacity;
            let s = src.sample(u, v);
            if s[3] <= 0.0 {
                continue;
            }
            let s = [s[0] * k, s[1] * k, s[2] * k, s[3] * k];
            let i = x as usize * 4;
            blend_into(&mut row[i..i + 4], s, mode);
        }
    });
}

// ------------------------------------------------------------------ compositor

struct TextCache {
    map: HashMap<u64, (Arc<TextLayer>, u64)>,
    tick: u64,
}

/// Renders sequences to images. Cheap to share between threads; holds the
/// text raster cache.
pub struct Compositor {
    text_cache: Mutex<TextCache>,
}

impl Default for Compositor {
    fn default() -> Self {
        Compositor::new()
    }
}

struct Ctx<'a> {
    project: &'a Project,
    seq: &'a Sequence,
    pool: &'a MediaPool,
    /// output pixels per sequence pixel
    s: f64,
    out_w: u32,
    out_h: u32,
    depth: u32,
}

impl Compositor {
    /// Fast path for exports/compression: when the only thing on screen at
    /// `t` is one plain video clip (no effects, transform, crop, fade,
    /// transition, speed ramp) whose frame already has the output size, return
    /// the decoded frame as RGBA8 without compositing. None = use `render`.
    pub fn passthrough(project: &Project, seq_id: &str, t: f64, out_w: u32, out_h: u32, pool: &MediaPool) -> Option<Vec<u8>> {
        let seq = project.sequence(seq_id)?;
        let mut found: Option<&Clip> = None;
        for track in seq.tracks.iter().filter(|tr| tr.kind == TrackKind::Video && !tr.hidden) {
            let Some(ci) = track.clip_index_at(t) else { continue };
            let c = &track.clips[ci];
            if !c.enabled {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(c);
        }
        let c = found?;
        let tr = &c.transform;
        let k = |a: &amadeus_core::Anim<f64>, v: f64| !a.is_animated() && (a.at(t) - v).abs() < 1e-9;
        let plain = c.kind == ClipKind::Media
            && c.effects.is_empty()
            && c.blend == BlendMode::Normal
            && c.transition_in.as_ref().map(|x| x.duration <= 0.0 || t >= c.start + x.duration).unwrap_or(true)
            && (c.fade_in <= 0.0 || t >= c.start + c.fade_in)
            && (c.fade_out <= 0.0 || t < c.end() - c.fade_out)
            && !c.speed.is_animated()
            && k(&tr.x, 0.0)
            && k(&tr.y, 0.0)
            && k(&tr.scale, 1.0)
            && k(&tr.scale_x, 1.0)
            && k(&tr.scale_y, 1.0)
            && k(&tr.rotation, 0.0)
            && k(&tr.opacity, 1.0)
            && k(&tr.crop_l, 0.0)
            && k(&tr.crop_r, 0.0)
            && k(&tr.crop_t, 0.0)
            && k(&tr.crop_b, 0.0)
            && !tr.flip_h
            && !tr.flip_v;
        if !plain {
            return None;
        }
        let m = project.media.get(c.media_id.as_ref()?)?;
        if m.kind != MediaKind::Video || m.width == 0 || m.height == 0 {
            return None;
        }
        // the clip must fill the frame exactly: same aspect as the output
        let a_src = m.width as f64 * out_h as f64;
        let a_out = m.height as f64 * out_w as f64;
        if (a_src - a_out).abs() > a_out * 0.004 {
            return None;
        }
        let f = pool.video_frame_seq(m, c.source_time(t), Some((out_w, out_h)))?;
        if f.width != out_w || f.height != out_h || f.data.len() != (out_w * out_h * 4) as usize {
            return None;
        }
        // decoded frames may carry alpha (ProRes 4444, PNG video): only opaque ones pass
        if f.data.chunks_exact(4).step_by(97).any(|p| p[3] != 255) {
            return None;
        }
        Some(f.data.clone())
    }

    pub fn new() -> Compositor {
        Compositor { text_cache: Mutex::new(TextCache { map: HashMap::new(), tick: 0 }) }
    }

    /// Drop cached text rasters (e.g. after fonts change).
    pub fn clear_cache(&self) {
        self.text_cache.lock().map.clear();
    }

    /// Render sequence `seq_id` at timeline time `t` into an `out_w` x
    /// `out_h` image (premultiplied, sRGB). Unknown sequence -> transparent.
    pub fn render(&self, project: &Project, seq_id: &str, t: f64, out_w: u32, out_h: u32, pool: &MediaPool) -> Image {
        match project.sequence(seq_id) {
            Some(seq) => self.render_seq(project, seq, t, out_w, out_h, pool, 0, true),
            None => Image::new(out_w, out_h),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_seq(&self, project: &Project, seq: &Sequence, t: f64, out_w: u32, out_h: u32, pool: &MediaPool, depth: u32, background: bool) -> Image {
        let mut canvas = if background { Image::filled(out_w, out_h, seq.background) } else { Image::new(out_w, out_h) };
        if out_w == 0 || out_h == 0 {
            return canvas;
        }
        let cx = Ctx { project, seq, pool, s: out_w as f64 / seq.width.max(1) as f64, out_w, out_h, depth };
        for track in seq.tracks.iter().filter(|tr| tr.kind == TrackKind::Video && !tr.hidden) {
            let Some(ci) = track.clip_index_at(t) else { continue };
            let clip = &track.clips[ci];
            if !clip.enabled {
                continue;
            }
            if clip.kind == ClipKind::Adjustment {
                self.apply_adjustment(&cx, &mut canvas, clip, t);
                continue;
            }
            if let Some(tr) = clip.transition_in.as_ref().filter(|tr| tr.duration > 0.0 && t < clip.start + tr.duration) {
                match transition_def(&tr.kind) {
                    Some(def) => {
                        let prev = ci
                            .checked_sub(1)
                            .map(|i| &track.clips[i])
                            .filter(|a| (a.end() - clip.start).abs() < ADJACENT_EPS && a.enabled && a.kind != ClipKind::Adjustment);
                        let mut ia = Image::new(out_w, out_h);
                        if let Some(a) = prev {
                            self.draw_clip(&cx, &mut ia, a, t, BlendMode::Normal, true);
                        }
                        let mut ib = Image::new(out_w, out_h);
                        self.draw_clip(&cx, &mut ib, clip, t, BlendMode::Normal, false);
                        let p = ((t - clip.start) / tr.duration).clamp(0.0, 1.0) as f32;
                        let fx = FxContext { t: t - clip.start, time: t, scale: cx.s as f32, fps: seq.fps, seed: seed_of(&clip.id), params: &tr.params };
                        let out = (def.apply)(&ia, &ib, p, &fx);
                        composite_image(&mut canvas, &out, clip.blend, 1.0);
                        continue;
                    }
                    None => warn_once(&format!("tr:{}", tr.kind), &format!("transição desconhecida: {}", tr.kind)),
                }
            }
            self.draw_clip(&cx, &mut canvas, clip, t, clip.blend, false);
        }
        canvas
    }

    fn apply_adjustment(&self, cx: &Ctx, canvas: &mut Image, clip: &Clip, t: f64) {
        let local = t - clip.start;
        let opacity = (clip.transform.opacity.at(local) * clip.fade_factor(t)).clamp(0.0, 1.0) as f32;
        if opacity <= 0.0 {
            return;
        }
        let mut out = canvas.clone();
        if !run_effects(&mut out, &clip.effects, local, t, cx.s as f32, cx.seq.fps) {
            return;
        }
        if opacity >= 1.0 {
            *canvas = out;
        } else {
            canvas.data.par_iter_mut().zip(out.data.par_iter()).for_each(|(d, s)| *d += (*s - *d) * opacity);
        }
    }

    /// Draw one clip at timeline time `t` onto `dst`. `extended` lets a clip
    /// render past its end (outgoing side of a transition).
    fn draw_clip(&self, cx: &Ctx, dst: &mut Image, clip: &Clip, t: f64, mode: BlendMode, extended: bool) {
        let local = t - clip.start;
        let tr = &clip.transform;
        let opacity = tr.opacity.at(local) * clip.fade_factor(t);
        if opacity <= 0.0 {
            return;
        }
        let zoom = (tr.scale.at(local) * tr.scale_x.at(local)).abs().max((tr.scale.at(local) * tr.scale_y.at(local)).abs());
        if zoom <= 0.0 {
            return;
        }
        let Some(mut layer) = self.build_layer(cx, clip, local, extended, zoom) else { return };
        layer.opacity *= opacity;
        if layer.opacity <= 0.0 {
            return;
        }
        // effects in layer space
        if clip.effects.iter().any(|e| e.enabled) {
            layer = apply_layer_effects(layer, &clip.effects, local, t, cx.seq.fps);
        }
        let (sw, sh) = layer.src.size();
        // crop (fractions of the content) -> visible rect in source px
        let [qx, qy, qw, qh] = layer.content;
        let cl = tr.crop_l.at(local).clamp(0.0, 1.0) as f32;
        let cr = tr.crop_r.at(local).clamp(0.0, 1.0) as f32;
        let ct = tr.crop_t.at(local).clamp(0.0, 1.0) as f32;
        let cb = tr.crop_b.at(local).clamp(0.0, 1.0) as f32;
        let mut rect = [0.0f32, 0.0, sw, sh];
        if cl > 0.0 {
            rect[0] = rect[0].max(qx + cl * qw);
        }
        if ct > 0.0 {
            rect[1] = rect[1].max(qy + ct * qh);
        }
        if cr > 0.0 {
            rect[2] = rect[2].min(qx + qw - cr * qw);
        }
        if cb > 0.0 {
            rect[3] = rect[3].min(qy + qh - cb * qh);
        }
        let fwd = clip_affine(cx, clip, local, &layer);
        warp_blend(dst, &layer.src, fwd, rect, layer.opacity.clamp(0.0, 1.0) as f32, mode);
    }

    fn build_layer(&self, cx: &Ctx, clip: &Clip, local: f64, extended: bool, zoom: f64) -> Option<Layer> {
        let seq = cx.seq;
        let frame = (seq.width as f64, seq.height as f64);
        let local_src = if extended { local.max(0.0) } else { local.clamp(0.0, clip.duration) };
        let plain = |src: Src, size: (f64, f64)| {
            let (w, h) = src.size();
            Layer { src, content: [0.0, 0.0, w, h], size, anim_scale: 1.0, anim_dx: 0.0, anim_dy: 0.0, opacity: 1.0 }
        };
        match clip.kind {
            ClipKind::Media | ClipKind::Multicam => {
                let (media, st) = if clip.kind == ClipKind::Multicam {
                    let mc = clip.multicam.as_ref()?;
                    if mc.angles.is_empty() {
                        return None;
                    }
                    let idx = mc.active.at(local_src).clamp(0, mc.angles.len() as i64 - 1) as usize;
                    let angle = &mc.angles[idx];
                    let m = cx.project.media.get(&angle.media_id)?;
                    (m, angle.offset + source_time_unclamped(clip, local_src))
                } else {
                    let m = cx.project.media.get(clip.media_id.as_ref()?)?;
                    (m, source_time_unclamped(clip, local_src))
                };
                if media.kind == MediaKind::Audio {
                    return None;
                }
                let st = clamp_to_media(media, st);
                let native = (media.width as f64, media.height as f64);
                let max = if native.0 > 0.0 && native.1 > 0.0 {
                    let (fx, fy) = fit_factors(native, frame, clip.fit);
                    let need = fx.max(fy) * cx.s * zoom;
                    let f = quant_factor_up(need);
                    Some(((native.0 * f).ceil().max(1.0) as u32, (native.1 * f).ceil().max(1.0) as u32))
                } else {
                    let f = quant_scale_up(zoom.max(1.0));
                    Some(((cx.out_w as f64 * f) as u32, (cx.out_h as f64 * f) as u32))
                };
                let fr = cx.pool.video_frame(media, st, max)?;
                let native = if native.0 > 0.0 && native.1 > 0.0 { native } else { (fr.width as f64, fr.height as f64) };
                let (fx, fy) = fit_factors(native, frame, clip.fit);
                Some(plain(Src::Frame(fr), (native.0 * fx, native.1 * fy)))
            }
            ClipKind::Solid => {
                let (w, h) = ((frame.0 * cx.s) as f32, (frame.1 * cx.s) as f32);
                Some(plain(Src::Solid(premul(clip.color), w.max(1.0), h.max(1.0)), frame))
            }
            ClipKind::Text => {
                let style = clip.text.as_ref()?;
                let rs = quant_scale_up(cx.s * zoom.clamp(0.05, 4.0)) as f32;
                let key = text::text_layer_key(style, local, clip.duration, rs);
                let tl = self.text_layer(key, || text::render_text(style, local, clip.duration, rs));
                if tl.content[2] <= 0.0 || tl.content[3] <= 0.0 {
                    return None;
                }
                let an = text::text_anim_state(style, local, clip.duration);
                if an.opacity <= 0.0 || an.scale.abs() < 1e-6 {
                    return None;
                }
                let content = tl.content;
                let size = ((content[2] / tl.scale) as f64, (content[3] / tl.scale) as f64);
                Some(Layer {
                    src: Src::Text(tl),
                    content,
                    size,
                    anim_scale: an.scale as f64,
                    anim_dx: an.dx as f64,
                    anim_dy: an.dy as f64,
                    opacity: an.opacity as f64,
                })
            }
            ClipKind::Sequence => {
                if cx.depth + 1 >= MAX_NEST_DEPTH {
                    warn_once(&format!("nest:{}", clip.id), "sequência aninhada: profundidade máxima atingida");
                    return None;
                }
                let nested = cx.project.sequence(clip.sequence_id.as_ref()?)?;
                let native = (nested.width.max(1) as f64, nested.height.max(1) as f64);
                let (fx, fy) = fit_factors(native, frame, clip.fit);
                let size = (native.0 * fx, native.1 * fy);
                let k = cx.s * zoom.clamp(0.05, 2.0);
                let rw = (size.0 * k).ceil().clamp(1.0, 16384.0) as u32;
                let rh = (size.1 * k).ceil().clamp(1.0, 16384.0) as u32;
                let nt = source_time_unclamped(clip, local_src);
                let img = self.render_seq(cx.project, nested, nt, rw, rh, cx.pool, cx.depth + 1, false);
                Some(plain(Src::Img(img), size))
            }
            ClipKind::Adjustment => None,
        }
    }

    fn text_layer(&self, key: u64, make: impl FnOnce() -> TextLayer) -> Arc<TextLayer> {
        {
            let mut c = self.text_cache.lock();
            c.tick += 1;
            let tick = c.tick;
            if let Some(e) = c.map.get_mut(&key) {
                e.1 = tick;
                return e.0.clone();
            }
        }
        let tl = Arc::new(make());
        let mut c = self.text_cache.lock();
        if c.map.len() >= TEXT_CACHE_MAX {
            // drop the older half
            let mut ticks: Vec<u64> = c.map.values().map(|v| v.1).collect();
            ticks.sort_unstable();
            let cut = ticks[ticks.len() / 2];
            c.map.retain(|_, v| v.1 > cut);
        }
        let tick = c.tick;
        c.map.insert(key, (tl.clone(), tick));
        tl
    }
}

/// Forward map from layer source pixels to output pixels.
fn clip_affine(cx: &Ctx, clip: &Clip, local: f64, layer: &Layer) -> Affine {
    let tr = &clip.transform;
    let [qx, qy, qw, qh] = layer.content;
    let kx = layer.size.0 / (qw as f64).max(1e-9);
    let ky = layer.size.1 / (qh as f64).max(1e-9);
    let sc = tr.scale.at(local);
    let sx = sc * tr.scale_x.at(local) * if tr.flip_h { -1.0 } else { 1.0 };
    let sy = sc * tr.scale_y.at(local) * if tr.flip_v { -1.0 } else { 1.0 };
    Affine::translate(-(qx as f64 + qw as f64 * 0.5), -(qy as f64 + qh as f64 * 0.5))
        .then(Affine::scale(kx, ky))
        .then(Affine::scale(layer.anim_scale, layer.anim_scale))
        .then(Affine::translate(layer.anim_dx, layer.anim_dy))
        .then(Affine::translate(-tr.anchor_x.at(local), -tr.anchor_y.at(local)))
        .then(Affine::scale(sx, sy))
        .then(Affine::rotate(tr.rotation.at(local)))
        .then(Affine::translate(tr.x.at(local), tr.y.at(local)))
        .then(Affine::scale(cx.s, cx.s))
        .then(Affine::translate(cx.out_w as f64 * 0.5, cx.out_h as f64 * 0.5))
}

/// Run enabled, known effects on an image in place. Returns false when none ran.
fn run_effects(img: &mut Image, effects: &[Effect], local: f64, time: f64, scale: f32, fps: f64) -> bool {
    let mut any = false;
    for e in effects.iter().filter(|e| e.enabled) {
        let Some(def) = effect_def(&e.kind) else {
            warn_once(&format!("fx:{}", e.kind), &format!("efeito desconhecido ignorado: {}", e.kind));
            continue;
        };
        let ctx = FxContext { t: local, time, scale, fps, seed: seed_of(&e.id), params: &e.params };
        (def.apply)(img, &ctx);
        any = true;
    }
    any
}

/// Materialize the layer, pad it for effects that draw outside it, run the effects.
fn apply_layer_effects(layer: Layer, effects: &[Effect], local: f64, time: f64, fps: f64) -> Layer {
    let k = layer.px_per_seq();
    let pad_seq: f32 = effects.iter().filter(|e| e.enabled).filter_map(|e| effect_def(&e.kind)).map(|d| d.pad.max(0.0)).sum();
    let pad = (pad_seq * k).ceil().min(4096.0) as u32;
    let Layer { src, mut content, size, anim_scale, anim_dx, anim_dy, opacity } = layer;
    let mut img = src.into_image();
    if pad > 0 {
        let mut p = Image::new(img.width + 2 * pad, img.height + 2 * pad);
        let (sw, pw) = (img.width as usize * 4, p.width as usize * 4);
        for y in 0..img.height as usize {
            let d0 = (y + pad as usize) * pw + pad as usize * 4;
            p.data[d0..d0 + sw].copy_from_slice(&img.data[y * sw..(y + 1) * sw]);
        }
        img = p;
        content[0] += pad as f32;
        content[1] += pad as f32;
    }
    run_effects(&mut img, effects, local, time, k, fps);
    Layer { src: Src::Img(img), content, size, anim_scale, anim_dx, anim_dy, opacity }
}

#[cfg(test)]
#[path = "compositor_tests.rs"]
mod tests;
