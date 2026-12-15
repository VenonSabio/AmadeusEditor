//! Text rendering: `TextStyle` -> premultiplied layer.
//!
//! Shaping, line breaking and font fallback come from cosmic-text (system
//! fonts through fontdb plus imported TTF/OTF files). Glyph outlines are
//! taken from swash and rasterized with tiny-skia, which gives exact strokes,
//! gradients and rounded boxes. Shadows and glows are blurred in f32.
//!
//! Coordinates: the layout box (all lines, or `box_width` wide) is the
//! "content" of the layer; the compositor centres it on the clip position.
//! Animations that only move/scale/fade the whole block are returned by
//! [`text_anim_state`] and applied by the compositor as an extra transform,
//! so they never force a re-rasterization. Typewriter/word reveal, blur and
//! karaoke highlights change pixels and are part of the layer key.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::OnceLock;

use amadeus_core::model::{Align, TextAnim, TextStyle};
use cosmic_text::{fontdb, Attrs, Buffer, CacheKey, CacheKeyFlags, Command, Family, FontSystem, Metrics, Shaping, Style, SwashCache, Weight, Wrap};
use parking_lot::Mutex;
use tiny_skia::{
    FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Paint, Path, PathBuilder, Pixmap, Point, Rect, Shader,
    SpreadMode, Stroke, Transform,
};

use crate::blur_util;
use crate::image::Image;

/// Largest text layer side, in pixels (protects against absurd sizes).
const MAX_LAYER: f32 = 8192.0;

struct ImportedFont {
    family: String,
    weight: Weight,
    style: Style,
}

struct FontState {
    fs: FontSystem,
    swash: SwashCache,
    files: HashMap<String, ImportedFont>,
}

fn fonts() -> &'static Mutex<FontState> {
    static FONTS: OnceLock<Mutex<FontState>> = OnceLock::new();
    FONTS.get_or_init(|| Mutex::new(FontState { fs: FontSystem::new(), swash: SwashCache::new(), files: HashMap::new() }))
}

/// Family names of all installed fonts (sorted, unique) plus imported ones.
pub fn list_system_fonts() -> Vec<String> {
    let st = fonts().lock();
    let mut v: Vec<String> = st
        .fs
        .db()
        .faces()
        .filter_map(|f| f.families.first().map(|(n, _)| n.clone()))
        .collect();
    v.sort_by_key(|s| s.to_lowercase());
    v.dedup();
    v
}

fn load_font_file(st: &mut FontState, path: &str) -> anyhow::Result<String> {
    if let Some(f) = st.files.get(path) {
        return Ok(f.family.clone());
    }
    // read into memory: a memory-mapped file would stay locked on Windows
    let data = std::fs::read(path).map_err(|e| anyhow::anyhow!("não foi possível ler a fonte {path}: {e}"))?;
    let ids = st.fs.db_mut().load_font_source(fontdb::Source::Binary(std::sync::Arc::new(data)));
    let id = *ids.first().ok_or_else(|| anyhow::anyhow!("arquivo de fonte inválido: {path}"))?;
    let face = st.fs.db().face(id).ok_or_else(|| anyhow::anyhow!("arquivo de fonte inválido: {path}"))?;
    let family = face.families.first().map(|(n, _)| n.clone()).unwrap_or_else(|| face.post_script_name.clone());
    let imp = ImportedFont { family: family.clone(), weight: face.weight, style: face.style };
    st.files.insert(path.to_string(), imp);
    Ok(family)
}

/// Load a TTF/OTF/TTC file so text can use it. Returns its family name.
/// Loading the same path again is free.
pub fn register_font_file(path: impl AsRef<std::path::Path>) -> anyhow::Result<String> {
    let p = path.as_ref().to_string_lossy().to_string();
    let mut st = fonts().lock();
    load_font_file(&mut st, &p)
}

// ------------------------------------------------------------------ animation

/// Whole-block animation state at a clip-local time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextAnimState {
    /// opacity multiplier
    pub opacity: f32,
    /// offset in sequence pixels
    pub dx: f32,
    pub dy: f32,
    /// uniform scale about the block centre
    pub scale: f32,
    /// blur radius in sequence pixels (rasterized into the layer)
    pub blur: f32,
    /// fraction of visible characters (typewriter)
    pub reveal_chars: f32,
    /// fraction of visible words
    pub reveal_words: f32,
}

impl Default for TextAnimState {
    fn default() -> Self {
        TextAnimState { opacity: 1.0, dx: 0.0, dy: 0.0, scale: 1.0, blur: 0.0, reveal_chars: 1.0, reveal_words: 1.0 }
    }
}

fn ease_out_cubic(u: f32) -> f32 {
    1.0 - (1.0 - u).powi(3)
}

fn ease_out_back(u: f32) -> f32 {
    let c1 = 1.70158f32;
    let c3 = c1 + 1.0;
    1.0 + c3 * (u - 1.0).powi(3) + c1 * (u - 1.0).powi(2)
}

fn bounce_out(u: f32) -> f32 {
    let n1 = 7.5625f32;
    let d1 = 2.75f32;
    if u < 1.0 / d1 {
        n1 * u * u
    } else if u < 2.0 / d1 {
        let u = u - 1.5 / d1;
        n1 * u * u + 0.75
    } else if u < 2.5 / d1 {
        let u = u - 2.25 / d1;
        n1 * u * u + 0.9375
    } else {
        let u = u - 2.625 / d1;
        n1 * u * u + 0.984375
    }
}

/// Apply one animation at progress `u` (0 = hidden, 1 = settled).
fn apply_anim(st: &mut TextAnimState, a: &TextAnim, u: f32, size: f32, entering: bool) {
    let u = u.clamp(0.0, 1.0);
    let e = ease_out_cubic(u);
    let d = size * 0.6;
    match a.kind.as_str() {
        "fade" => st.opacity *= e,
        "slide_up" => {
            st.dy += d * (1.0 - e) * if entering { 1.0 } else { -1.0 };
            st.opacity *= e;
        }
        "slide_down" => {
            st.dy -= d * (1.0 - e) * if entering { 1.0 } else { -1.0 };
            st.opacity *= e;
        }
        "slide_left" => {
            st.dx += d * (1.0 - e) * if entering { 1.0 } else { -1.0 };
            st.opacity *= e;
        }
        "slide_right" => {
            st.dx -= d * (1.0 - e) * if entering { 1.0 } else { -1.0 };
            st.opacity *= e;
        }
        "pop" => {
            st.scale *= ease_out_back(u).max(0.0);
            st.opacity *= (u * 3.0).min(1.0);
        }
        "zoom" => {
            st.scale *= 0.4 + 0.6 * e;
            st.opacity *= e;
        }
        "typewriter" => st.reveal_chars = st.reveal_chars.min(u),
        "words" => st.reveal_words = st.reveal_words.min(u),
        "blur" => {
            st.blur = st.blur.max((1.0 - e) * size * 0.3);
            st.opacity *= e;
        }
        "bounce" => {
            let b = bounce_out(u);
            st.dy -= (1.0 - b) * d * 1.5 * if entering { 1.0 } else { -1.0 };
            st.opacity *= (u * 4.0).min(1.0);
        }
        _ => {}
    }
}

/// Animation state of a text clip at clip-local time `local` (clip length `duration`).
pub fn text_anim_state(style: &TextStyle, local: f64, duration: f64) -> TextAnimState {
    let mut st = TextAnimState::default();
    let size = style.size.at(local) as f32;
    let half = (duration * 0.5).max(1e-3);
    if style.anim_in.kind != "none" && style.anim_in.duration > 0.0 {
        let d = style.anim_in.duration.min(half);
        if local < d {
            apply_anim(&mut st, &style.anim_in, (local / d) as f32, size, true);
        }
    }
    if style.anim_out.kind != "none" && style.anim_out.duration > 0.0 {
        let d = style.anim_out.duration.min(half);
        let left = duration - local;
        if left < d {
            apply_anim(&mut st, &style.anim_out, (left / d) as f32, size, false);
        }
    }
    st
}

// ------------------------------------------------------------------ layout

/// Displayed text and its word byte ranges.
fn text_and_words(style: &TextStyle) -> (String, Vec<Range<usize>>) {
    let up = |s: &str| if style.uppercase { s.to_uppercase() } else { s.to_string() };
    if let Some(words) = style.words.as_ref().filter(|w| !w.is_empty()) {
        let mut text = String::new();
        let mut ranges = Vec::with_capacity(words.len());
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                text.push(' ');
            }
            let s = up(w.text.trim());
            let a = text.len();
            text.push_str(&s);
            ranges.push(a..text.len());
        }
        return (text, ranges);
    }
    let text = up(&style.text);
    let mut ranges = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() {
            if let Some(s) = start.take() {
                ranges.push(s..i);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        ranges.push(s..text.len());
    }
    (text, ranges)
}

/// Karaoke word active at `local`.
fn active_word(style: &TextStyle, local: f64) -> Option<usize> {
    if !style.highlight.enabled {
        return None;
    }
    let words = style.words.as_ref()?;
    words.iter().position(|w| local >= w.start && local < w.end)
}

/// Byte index where the visible characters end for a typewriter fraction.
fn char_cut(text: &str, frac: f32) -> usize {
    if frac >= 1.0 {
        return text.len();
    }
    let n = text.chars().filter(|c| !c.is_whitespace()).count();
    let k = (frac.max(0.0) * n as f32).floor() as usize;
    let mut seen = 0;
    for (i, c) in text.char_indices() {
        if !c.is_whitespace() {
            if seen == k {
                return i;
            }
            seen += 1;
        }
    }
    text.len()
}

/// Everything that changes the pixels of a text layer.
#[derive(Clone, Debug, PartialEq)]
struct LayerParams {
    size: f32,
    color: [f32; 4],
    raster_scale: f32,
    char_cut: usize,
    words_visible: usize,
    active_word: Option<usize>,
    blur: f32,
}

fn layer_params(style: &TextStyle, local: f64, duration: f64, raster_scale: f32) -> (LayerParams, String, Vec<Range<usize>>) {
    let (text, words) = text_and_words(style);
    let an = text_anim_state(style, local, duration);
    let words_visible = if an.reveal_words >= 1.0 { usize::MAX } else { (an.reveal_words.max(0.0) * words.len() as f32).floor() as usize };
    let p = LayerParams {
        size: style.size.at(local).max(0.5) as f32,
        color: style.color.at(local),
        raster_scale,
        char_cut: char_cut(&text, an.reveal_chars),
        words_visible,
        active_word: active_word(style, local),
        // quantize so a blur animation reuses layers between close frames
        blur: (an.blur * 4.0).round() / 4.0,
    };
    (p, text, words)
}

/// Cache key of the layer produced by [`render_text`] with the same arguments.
pub fn text_layer_key(style: &TextStyle, local: f64, duration: f64, raster_scale: f32) -> u64 {
    let (p, _, _) = layer_params(style, local, duration, raster_scale);
    let mut h = DefaultHasher::new();
    // static style: serialized form (animated values are re-evaluated below)
    serde_json::to_string(style).unwrap_or_default().hash(&mut h);
    p.size.to_bits().hash(&mut h);
    for c in p.color {
        c.to_bits().hash(&mut h);
    }
    p.raster_scale.to_bits().hash(&mut h);
    p.char_cut.hash(&mut h);
    p.words_visible.hash(&mut h);
    p.active_word.hash(&mut h);
    p.blur.to_bits().hash(&mut h);
    h.finish()
}

/// A rasterized text block.
#[derive(Clone, Debug)]
pub struct TextLayer {
    pub image: Image,
    /// layout box (x, y, w, h) inside `image`, in image pixels; zero size
    /// when there is nothing to draw
    pub content: [f32; 4],
    /// image pixels per sequence pixel
    pub scale: f32,
}

fn sk_color(c: [f32; 4]) -> tiny_skia::Color {
    tiny_skia::Color::from_rgba(c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0), c[3].clamp(0.0, 1.0))
        .unwrap_or(tiny_skia::Color::TRANSPARENT)
}

fn rounded_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    if r <= 0.01 {
        return Some(PathBuilder::from_rect(Rect::from_xywh(x, y, w, h)?));
    }
    let k = 0.552_284_8 * r;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

#[derive(Clone, Copy)]
struct Bounds {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

impl Bounds {
    const EMPTY: Bounds = Bounds { x0: f32::INFINITY, y0: f32::INFINITY, x1: f32::NEG_INFINITY, y1: f32::NEG_INFINITY };
    fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
    fn add(&mut self, o: Bounds) {
        if o.is_empty() {
            return;
        }
        self.x0 = self.x0.min(o.x0);
        self.y0 = self.y0.min(o.y0);
        self.x1 = self.x1.max(o.x1);
        self.y1 = self.y1.max(o.y1);
    }
    fn grow(self, m: f32) -> Bounds {
        if self.is_empty() {
            return self;
        }
        Bounds { x0: self.x0 - m, y0: self.y0 - m, x1: self.x1 + m, y1: self.y1 + m }
    }
    fn shift(self, dx: f32, dy: f32) -> Bounds {
        if self.is_empty() {
            return self;
        }
        Bounds { x0: self.x0 + dx, y0: self.y0 + dy, x1: self.x1 + dx, y1: self.y1 + dy }
    }
    fn of_path(p: &Path) -> Bounds {
        let b = p.bounds();
        Bounds { x0: b.left(), y0: b.top(), x1: b.right(), y1: b.bottom() }
    }
}

/// Composite a tiny-skia pixmap (premultiplied u8) over an f32 image.
fn over_pixmap(acc: &mut Image, pm: &Pixmap) {
    use rayon::prelude::*;
    acc.data.par_chunks_exact_mut(4).zip(pm.data().par_chunks_exact(4)).for_each(|(d, s)| {
        if s[3] == 0 {
            return;
        }
        let sa = s[3] as f32 / 255.0;
        let ia = 1.0 - sa;
        for c in 0..4 {
            d[c] = s[c] as f32 / 255.0 + d[c] * ia;
        }
    });
}

/// Blur an alpha mask, tint it and composite it over `acc`.
fn over_tinted_mask(acc: &mut Image, mut mask: Vec<f32>, sigma: f32, color: [f32; 4], gain: f32) {
    use rayon::prelude::*;
    let (w, h) = (acc.width as usize, acc.height as usize);
    blur_util::gaussian_blur_mask(&mut mask, w, h, sigma);
    acc.data.par_chunks_exact_mut(4).zip(mask.par_iter()).for_each(|(d, &m)| {
        let a = (m * gain).clamp(0.0, 1.0) * color[3];
        if a <= 0.0 {
            return;
        }
        let ia = 1.0 - a;
        d[0] = color[0] * a + d[0] * ia;
        d[1] = color[1] * a + d[1] * ia;
        d[2] = color[2] * a + d[2] * ia;
        d[3] = a + d[3] * ia;
    });
}

fn pixmap_alpha(pm: &Pixmap) -> Vec<f32> {
    pm.data().chunks_exact(4).map(|p| p[3] as f32 / 255.0).collect()
}

fn family_of<'a>(name: &'a str) -> Family<'a> {
    match name.trim().to_lowercase().as_str() {
        "" | "sans-serif" | "sans serif" | "sans" => Family::SansSerif,
        "serif" => Family::Serif,
        "monospace" | "mono" => Family::Monospace,
        "cursive" => Family::Cursive,
        "fantasy" => Family::Fantasy,
        _ => Family::Name(name),
    }
}

fn push_glyph(pb: &mut PathBuilder, cmds: &[Command], ox: f32, oy: f32) {
    // swash outlines are y-up; layer space is y-down
    for c in cmds {
        match *c {
            Command::MoveTo(p) => pb.move_to(ox + p.x, oy - p.y),
            Command::LineTo(p) => pb.line_to(ox + p.x, oy - p.y),
            Command::QuadTo(a, p) => pb.quad_to(ox + a.x, oy - a.y, ox + p.x, oy - p.y),
            Command::CurveTo(a, b, p) => pb.cubic_to(ox + a.x, oy - a.y, ox + b.x, oy - b.y, ox + p.x, oy - p.y),
            Command::Close => pb.close(),
        }
    }
}

/// Rasterize a text clip at clip-local time `local`. `raster_scale` is the
/// number of layer pixels per sequence pixel (preview scale x zoom).
pub fn render_text(style: &TextStyle, local: f64, duration: f64, raster_scale: f32) -> TextLayer {
    let rs = raster_scale.max(0.01);
    let (p, text, word_ranges) = layer_params(style, local, duration, rs);
    let empty = TextLayer { image: Image::new(1, 1), content: [0.0, 0.0, 0.0, 0.0], scale: rs };
    if text.trim().is_empty() {
        return empty;
    }
    let size_px = p.size * rs;

    let mut guard = fonts().lock();
    let st = &mut *guard;

    // font selection
    let mut weight = if style.bold { Weight::BOLD } else { Weight::NORMAL };
    let mut fstyle = if style.italic { Style::Italic } else { Style::Normal };
    let mut family_name = style.font_family.clone();
    if let Some(path) = style.font_file.as_ref().filter(|p| !p.is_empty()) {
        match load_font_file(st, path) {
            Ok(fam) => {
                let imp = &st.files[path];
                family_name = fam;
                if !style.bold {
                    weight = imp.weight;
                }
                if !style.italic {
                    fstyle = imp.style;
                }
            }
            Err(e) => log::warn!("{e}"),
        }
    }
    let attrs = Attrs::new()
        .family(family_of(&family_name))
        .weight(weight)
        .style(fstyle)
        .letter_spacing((style.tracking / 1000.0) as f32)
        .cache_key_flags(CacheKeyFlags::DISABLE_HINTING);

    let line_h = size_px * 1.2 * (style.line_spacing as f32).max(0.1);
    let mut buf = Buffer::new(&mut st.fs, Metrics::new(size_px, line_h.max(1.0)));
    buf.set_wrap(if style.box_width > 0.0 { Wrap::WordOrGlyph } else { Wrap::None });
    let box_w = if style.box_width > 0.0 { Some(style.box_width as f32 * rs) } else { None };
    buf.set_size(box_w, None);
    buf.set_text(&text, &attrs, Shaping::Advanced, Some(cosmic_text::Align::Left));
    buf.shape_until_scroll(&mut st.fs, false);

    // line geometry
    struct LineInfo {
        top: f32,
        height: f32,
        w: f32,
    }
    let mut lines = Vec::new();
    for run in buf.layout_runs() {
        lines.push(LineInfo { top: run.line_top, height: run.line_height, w: run.line_w });
    }
    if lines.is_empty() {
        return empty;
    }
    let max_w = lines.iter().map(|l| l.w).fold(0.0f32, f32::max);
    let block_w = box_w.unwrap_or(max_w).max(1.0);
    let block_h = lines.iter().map(|l| l.top + l.height).fold(0.0f32, f32::max).max(1.0);
    let line_off = |w: f32| match style.align {
        Align::Left => 0.0,
        Align::Center => (block_w - w) * 0.5,
        Align::Right => block_w - w,
    };

    // glyph outlines
    let word_of = |byte: usize| word_ranges.iter().position(|r| byte >= r.start && byte < r.end);
    let mut main_pb = PathBuilder::new();
    let mut hl_pb = PathBuilder::new();
    let mut hl_bounds = Bounds::EMPTY;
    let mut lines_bounds = Bounds::EMPTY;
    let mut underline_pb = PathBuilder::new();
    let FontState { fs, swash, .. } = st;
    for (li, run) in buf.layout_runs().enumerate() {
        let xo = line_off(lines[li].w);
        lines_bounds.add(Bounds { x0: xo, y0: run.line_top, x1: xo + run.line_w, y1: run.line_top + run.line_height });
        let mut ux0 = f32::INFINITY;
        let mut ux1 = f32::NEG_INFINITY;
        for g in run.glyphs {
            if g.start >= p.char_cut {
                continue;
            }
            let wi = word_of(g.start);
            if let Some(wi) = wi {
                if wi >= p.words_visible {
                    continue;
                }
            }
            let ox = xo + g.x + g.font_size * g.x_offset;
            let oy = run.line_y + g.y - g.font_size * g.y_offset;
            let (key, _, _) = CacheKey::new(
                g.font_id,
                g.glyph_id,
                g.font_size,
                (0.0, 0.0),
                g.font_weight,
                g.cache_key_flags | CacheKeyFlags::DISABLE_HINTING,
            );
            let is_hl = wi.is_some() && wi == p.active_word;
            if let Some(cmds) = swash.get_outline_commands(fs, key) {
                if is_hl {
                    push_glyph(&mut hl_pb, cmds, ox, oy);
                } else {
                    push_glyph(&mut main_pb, cmds, ox, oy);
                }
            }
            if is_hl {
                hl_bounds.add(Bounds { x0: ox, y0: run.line_top, x1: ox + g.w, y1: run.line_top + run.line_height });
            }
            ux0 = ux0.min(ox);
            ux1 = ux1.max(ox + g.w);
        }
        if style.underline && ux1 > ux0 {
            let th = (size_px * 0.06).max(1.0);
            if let Some(r) = Rect::from_xywh(ux0, run.line_y + size_px * 0.1, ux1 - ux0, th) {
                underline_pb.push_rect(r);
            }
        }
    }
    drop(guard);
    let underline = underline_pb.finish();
    let main_path = main_pb.finish();
    let mut hl_path = hl_pb.finish();
    // karaoke "word" mode scales the active word about its centre
    let hl_word_mode = style.highlight.mode != "box";
    if let Some(hp) = hl_path.take() {
        let k = if hl_word_mode { style.highlight.scale.clamp(0.2, 4.0) as f32 } else { 1.0 };
        let cx = (hl_bounds.x0 + hl_bounds.x1) * 0.5;
        let cy = (hl_bounds.y0 + hl_bounds.y1) * 0.5;
        let ts = Transform::from_translate(cx, cy).pre_scale(k, k).pre_translate(-cx, -cy);
        hl_path = hp.transform(ts);
        hl_bounds = Bounds { x0: cx + (hl_bounds.x0 - cx) * k, y0: cy + (hl_bounds.y0 - cy) * k, x1: cx + (hl_bounds.x1 - cx) * k, y1: cy + (hl_bounds.y1 - cy) * k };
    }
    let paths: Vec<&Path> = [main_path.as_ref(), hl_path.as_ref(), underline.as_ref()].into_iter().flatten().collect();

    // layer bounds
    let stroke_px = (style.stroke_width.max(0.0) as f32) * rs;
    let content = Bounds { x0: 0.0, y0: 0.0, x1: block_w, y1: block_h };
    let mut ink = Bounds::EMPTY;
    for p in &paths {
        ink.add(Bounds::of_path(p));
    }
    let ink = ink.grow(stroke_px + 1.0);
    let bg_rect = {
        let mut b = lines_bounds;
        b.add(ink);
        b.grow(style.background.padding.max(0.0) as f32 * rs)
    };
    let mut all = content;
    all.add(ink);
    if style.background.enabled {
        all.add(bg_rect);
    }
    if style.highlight.enabled && !hl_word_mode && !hl_bounds.is_empty() {
        all.add(hl_bounds.grow(size_px * 0.15));
    }
    let glow_r = if style.glow.enabled { style.glow.radius.max(0.0) as f32 * rs } else { 0.0 };
    let (sdx, sdy, sblur) = if style.shadow.enabled {
        (style.shadow.dx as f32 * rs, style.shadow.dy as f32 * rs, style.shadow.blur.max(0.0) as f32 * rs)
    } else {
        (0.0, 0.0, 0.0)
    };
    if glow_r > 0.0 {
        all.add(ink.grow(glow_r * 1.6));
    }
    if style.shadow.enabled {
        all.add(ink.shift(sdx, sdy).grow(sblur * 1.6));
    }
    let blur_px = p.blur * rs;
    all = all.grow(blur_px * 1.6 + 2.0);
    let x0 = all.x0.floor().max(-MAX_LAYER);
    let y0 = all.y0.floor().max(-MAX_LAYER);
    let w = ((all.x1.ceil() - x0) as u32).clamp(1, MAX_LAYER as u32 * 2);
    let h = ((all.y1.ceil() - y0) as u32).clamp(1, MAX_LAYER as u32 * 2);
    let (ox, oy) = (-x0, -y0);
    let to_layer = Transform::from_translate(ox, oy);

    let mut acc = Image::new(w, h);
    let Some(mut pm) = Pixmap::new(w, h) else { return empty };

    // 1. background box
    if style.background.enabled && !bg_rect.is_empty() {
        let r = style.background.radius.max(0.0) as f32 * rs;
        if let Some(path) = rounded_rect(bg_rect.x0, bg_rect.y0, bg_rect.x1 - bg_rect.x0, bg_rect.y1 - bg_rect.y0, r) {
            let mut paint = Paint::default();
            paint.set_color(sk_color(style.background.color));
            paint.anti_alias = true;
            pm.fill_path(&path, &paint, FillRule::Winding, to_layer, None);
            over_pixmap(&mut acc, &pm);
            pm.fill(tiny_skia::Color::TRANSPARENT);
        }
    }

    let stroke = Stroke { width: stroke_px * 2.0, line_join: LineJoin::Round, line_cap: LineCap::Round, ..Default::default() };
    let draw_silhouette = |pm: &mut Pixmap, ts: Transform| {
        let mut paint = Paint::default();
        paint.set_color(tiny_skia::Color::WHITE);
        paint.anti_alias = true;
        for p in &paths {
            pm.fill_path(p, &paint, FillRule::Winding, ts, None);
            if stroke_px > 0.0 {
                pm.stroke_path(p, &paint, &stroke, ts, None);
            }
        }
    };

    // 2. shadow
    if style.shadow.enabled && style.shadow.color[3] > 0.0 {
        draw_silhouette(&mut pm, to_layer.post_translate(sdx, sdy));
        let mask = pixmap_alpha(&pm);
        pm.fill(tiny_skia::Color::TRANSPARENT);
        over_tinted_mask(&mut acc, mask, blur_util::sigma_for_radius(sblur), style.shadow.color, 1.0);
    }
    // 3. glow
    if glow_r > 0.0 && style.glow.strength > 0.0 {
        draw_silhouette(&mut pm, to_layer);
        let mask = pixmap_alpha(&pm);
        pm.fill(tiny_skia::Color::TRANSPARENT);
        over_tinted_mask(&mut acc, mask, blur_util::sigma_for_radius(glow_r).max(0.5), style.glow.color, style.glow.strength as f32 * 1.5);
    }
    // 4. karaoke box
    if style.highlight.enabled && !hl_word_mode && !hl_bounds.is_empty() {
        let g = hl_bounds.grow(size_px * 0.1);
        if let Some(path) = rounded_rect(g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0, size_px * 0.18) {
            let mut paint = Paint::default();
            paint.set_color(sk_color(style.highlight.box_color));
            paint.anti_alias = true;
            pm.fill_path(&path, &paint, FillRule::Winding, to_layer, None);
        }
    }
    // 5. stroke (behind the fill)
    if stroke_px > 0.0 && style.stroke_color[3] > 0.0 {
        let mut paint = Paint::default();
        paint.set_color(sk_color(style.stroke_color));
        paint.anti_alias = true;
        for path in &paths {
            pm.stroke_path(path, &paint, &stroke, to_layer, None);
        }
    }
    // 6. fill
    let mut fill = Paint::default();
    fill.anti_alias = true;
    fill.set_color(sk_color(p.color));
    if style.gradient.enabled && !ink.is_empty() {
        let a = (style.gradient.angle as f32).to_radians();
        let (dx, dy) = (a.cos(), a.sin());
        let cx = (ink.x0 + ink.x1) * 0.5;
        let cy = (ink.y0 + ink.y1) * 0.5;
        let ext = ((ink.x1 - ink.x0) * 0.5 * dx).abs() + ((ink.y1 - ink.y0) * 0.5 * dy).abs();
        let ext = ext.max(0.5);
        let mut c2 = style.gradient.color2;
        c2[3] *= p.color[3];
        if let Some(sh) = LinearGradient::new(
            Point::from_xy(cx - dx * ext, cy - dy * ext),
            Point::from_xy(cx + dx * ext, cy + dy * ext),
            vec![GradientStop::new(0.0, sk_color(p.color)), GradientStop::new(1.0, sk_color(c2))],
            SpreadMode::Pad,
            Transform::identity(),
        ) {
            fill.shader = sh;
        }
    }
    for path in [main_path.as_ref(), underline.as_ref()].into_iter().flatten() {
        pm.fill_path(path, &fill, FillRule::Winding, to_layer, None);
    }
    if let Some(hp) = hl_path.as_ref() {
        if hl_word_mode && style.highlight.enabled {
            let mut paint = Paint::default();
            paint.anti_alias = true;
            paint.shader = Shader::SolidColor(sk_color(style.highlight.color));
            pm.fill_path(hp, &paint, FillRule::Winding, to_layer, None);
        } else {
            pm.fill_path(hp, &fill, FillRule::Winding, to_layer, None);
        }
    }
    over_pixmap(&mut acc, &pm);

    // 7. animated blur
    if blur_px > 0.25 {
        blur_util::gaussian_blur(&mut acc, blur_util::sigma_for_radius(blur_px), blur_util::Edge::Zero);
    }

    TextLayer { image: acc, content: [ox, oy, block_w, block_h], scale: rs }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amadeus_core::model::Word;

    fn style(text: &str) -> TextStyle {
        TextStyle { text: text.into(), font_family: "Arial".into(), size: 64.0.into(), ..Default::default() }
    }

    fn coverage(img: &Image) -> f32 {
        img.data.chunks(4).map(|p| p[3]).sum()
    }

    #[test]
    fn text_renders_with_colour() {
        let mut s = style("Olá");
        s.color = amadeus_core::Anim::Const([1.0, 0.0, 0.0, 1.0]);
        let l = render_text(&s, 0.0, 1.0, 1.0);
        assert!(l.content[2] > 40.0 && l.content[3] > 50.0, "{:?}", l.content);
        let mut n = 0;
        for p in l.image.data.chunks(4) {
            if p[3] > 0.99 {
                n += 1;
                assert!(p[0] > 0.99 && p[1] < 0.01 && p[2] < 0.01, "{p:?}");
            }
        }
        assert!(n > 200, "solid pixels {n}");
        // glyphs sit inside the layout box (y-up outlines were flipped)
        let (bx, by, bw, bh) = (l.content[0], l.content[1], l.content[2], l.content[3]);
        let mut ys = (f32::MAX, f32::MIN);
        for y in 0..l.image.height {
            for x in 0..l.image.width {
                if l.image.px(x, y)[3] > 0.5 {
                    ys = (ys.0.min(y as f32), ys.1.max(y as f32));
                    assert!(x as f32 >= bx - 2.0 && x as f32 <= bx + bw + 2.0);
                }
            }
        }
        assert!(ys.0 >= by - 2.0 && ys.1 <= by + bh + 2.0, "{ys:?} vs {by} {bh}");
        // capital letter top is in the upper part of the box
        assert!(ys.0 < by + bh * 0.5);
    }

    #[test]
    fn stroke_widens_coverage() {
        let s = style("ABC");
        let a = render_text(&s, 0.0, 1.0, 1.0);
        let mut s2 = s.clone();
        s2.stroke_width = 4.0;
        s2.stroke_color = [0.0, 0.0, 0.0, 1.0];
        let b = render_text(&s2, 0.0, 1.0, 1.0);
        assert!(coverage(&b.image) > coverage(&a.image) * 1.2, "{} {}", coverage(&b.image), coverage(&a.image));
        // fill stays on top: some white pixels remain
        assert!(b.image.data.chunks(4).any(|p| p[3] > 0.99 && p[0] > 0.99));
        // and black outline pixels exist
        assert!(b.image.data.chunks(4).any(|p| p[3] > 0.99 && p[0] < 0.01));
    }

    #[test]
    fn font_file_import() {
        let path = ["C:\\Windows\\Fonts\\arial.ttf", "C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\tahoma.ttf"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists());
        let Some(path) = path else { return };
        let fam = register_font_file(path).unwrap();
        assert!(!fam.is_empty());
        assert_eq!(register_font_file(path).unwrap(), fam);
        let mut s = style("Fonte");
        s.font_family = "nonexistent".into();
        s.font_file = Some(path.into());
        let l = render_text(&s, 0.0, 1.0, 1.0);
        assert!(coverage(&l.image) > 100.0);
        assert!(register_font_file("C:\\does\\not\\exist.ttf").is_err());
        assert!(list_system_fonts().iter().any(|f| f == &fam));
    }

    #[test]
    fn typewriter_reveals_progressively() {
        let mut s = style("Digitando texto");
        s.anim_in = TextAnim { kind: "typewriter".into(), duration: 1.0 };
        let c0 = coverage(&render_text(&s, 0.0, 4.0, 1.0).image);
        let c1 = coverage(&render_text(&s, 0.5, 4.0, 1.0).image);
        let c2 = coverage(&render_text(&s, 1.5, 4.0, 1.0).image);
        assert!(c0 < 1.0 && c1 > 10.0 && c2 > c1 * 1.3, "{c0} {c1} {c2}");
        // layout box does not jump while typing
        assert_eq!(render_text(&s, 0.5, 4.0, 1.0).content[2], render_text(&s, 1.5, 4.0, 1.0).content[2]);
    }

    #[test]
    fn anim_states() {
        let mut s = style("x");
        s.anim_in = TextAnim { kind: "fade".into(), duration: 1.0 };
        s.anim_out = TextAnim { kind: "slide_up".into(), duration: 1.0 };
        assert!(text_anim_state(&s, 0.0, 10.0).opacity < 1e-3);
        assert!((text_anim_state(&s, 5.0, 10.0).opacity - 1.0).abs() < 1e-6);
        let out = text_anim_state(&s, 9.5, 10.0);
        assert!(out.dy < 0.0 && out.opacity < 1.0);
        s.anim_in.kind = "pop".into();
        assert!(text_anim_state(&s, 0.0, 10.0).scale.abs() < 1e-3);
        s.anim_in.kind = "bounce".into();
        assert!(text_anim_state(&s, 0.05, 10.0).dy < 0.0);
    }

    #[test]
    fn karaoke_highlight_colours_active_word() {
        let mut s = style("");
        s.words = Some(vec![
            Word { start: 0.0, end: 1.0, text: "um".into() },
            Word { start: 1.0, end: 2.0, text: "dois".into() },
        ]);
        s.highlight.enabled = true;
        s.highlight.color = [0.0, 1.0, 0.0, 1.0];
        s.highlight.scale = 1.0;
        let l = render_text(&s, 1.5, 2.0, 1.0);
        let green = l.image.data.chunks(4).filter(|p| p[3] > 0.99 && p[1] > 0.99 && p[0] < 0.01).count();
        let white = l.image.data.chunks(4).filter(|p| p[3] > 0.99 && p[0] > 0.99 && p[1] > 0.99 && p[2] > 0.99).count();
        assert!(green > 50 && white > 50, "{green} {white}");
        // box mode draws a box of box_color
        s.highlight.mode = "box".into();
        let l = render_text(&s, 0.5, 2.0, 1.0);
        let bc = s.highlight.box_color;
        assert!(l.image.data.chunks(4).any(|p| p[3] > 0.99 && (p[0] - bc[0]).abs() < 0.02 && (p[1] - bc[1]).abs() < 0.02));
        assert_ne!(text_layer_key(&s, 0.5, 2.0, 1.0), text_layer_key(&s, 1.5, 2.0, 1.0));
    }

    #[test]
    fn effects_extend_layer() {
        let mut s = style("Sombra");
        let a = render_text(&s, 0.0, 1.0, 1.0);
        s.shadow.enabled = true;
        s.shadow.dx = 20.0;
        s.shadow.dy = 20.0;
        s.glow.enabled = true;
        s.background.enabled = true;
        s.gradient.enabled = true;
        s.underline = true;
        s.uppercase = true;
        let b = render_text(&s, 0.0, 1.0, 1.0);
        assert!(b.image.width > a.image.width + 15 && b.image.height > a.image.height + 15);
        assert!(coverage(&b.image) > coverage(&a.image) * 2.0);
        // gradient: top and bottom of the glyphs have different colours
        let s2 = TextStyle { gradient: amadeus_core::model::Gradient { enabled: true, color2: [0.0, 0.0, 1.0, 1.0], angle: 90.0 }, ..style("HHH") };
        let g = render_text(&s2, 0.0, 1.0, 1.0);
        let solid: Vec<(u32, [f32; 4])> = (0..g.image.height)
            .flat_map(|y| (0..g.image.width).map(move |x| (x, y)))
            .filter_map(|(x, y)| {
                let p = g.image.px(x, y);
                (p[3] > 0.99).then_some((y, p))
            })
            .collect();
        let first = solid.first().unwrap().1;
        let last = solid.last().unwrap().1;
        assert!(first[0] > last[0] + 0.3 && first[1] > last[1] + 0.3, "{first:?} {last:?}");
    }

    #[test]
    fn wrapping_and_alignment() {
        let mut s = style("uma frase longa que precisa quebrar em varias linhas");
        s.box_width = 300.0;
        let l = render_text(&s, 0.0, 1.0, 1.0);
        assert!((l.content[2] - 300.0).abs() < 0.5);
        assert!(l.content[3] > 64.0 * 2.5, "{:?}", l.content);
        // scale doubles the raster
        let l2 = render_text(&s, 0.0, 1.0, 2.0);
        assert!((l2.content[2] - 600.0).abs() < 1.0);
    }
}
