//! Built-in video effects.
//!
//! Every effect reads its parameters through `ctx.params` at the clip-local
//! time `ctx.t` (so keyframes work), multiplies pixel-sized parameters by
//! `ctx.scale` and uses `ctx.time` + `ctx.seed` for procedural animation, so
//! the same frame always renders identically.
//!
//! Images are premultiplied RGBA; helpers here take care of unpremultiplying
//! for colour maths and of keeping `rgb <= alpha` afterwards.

use std::sync::Arc;

use amadeus_core::model::{Effect, Param, ParamsExt};
use amadeus_core::Anim;
use rayon::prelude::*;

use crate::image::Image;
use crate::registry::{EffectDef, FxContext, ParamDef, Registry};

mod blur;
mod colorfx;
mod distort;
mod keying;
mod particles;
mod stylize;
#[cfg(test)]
mod tests;

pub use blur::{box_blur, directional_blur, gaussian_blur, gaussian_blur_xy};

/// Category names (Portuguese, shown in the effects browser).
pub mod cat {
    pub const BLUR: &str = "Desfoque";
    pub const LIGHT: &str = "Luz";
    pub const STYLIZE: &str = "Estilizar";
    pub const DISTORT: &str = "Distorção";
    pub const PARTICLES: &str = "Partículas";
    pub const KEY: &str = "Chave";
    pub const MASK: &str = "Máscara";
    pub const COLOR: &str = "Cor";
}

pub fn register_builtin(r: &mut Registry) {
    blur::register(r);
    stylize::register(r);
    distort::register(r);
    particles::register(r);
    keying::register(r);
    colorfx::register(r);
}

/// Register an effect; the wrapper skips empty images and sanitises the result
/// (no NaN, alpha in 0..1, premultiplied rgb in 0..alpha).
pub(crate) fn def<F>(r: &mut Registry, id: &str, label: &str, category: &str, pad: f32, params: Vec<ParamDef>, f: F)
where
    F: Fn(&mut Image, &FxContext) + Send + Sync + 'static,
{
    r.register_effect(EffectDef {
        id: id.into(),
        label: label.into(),
        category: category.into(),
        params,
        pad,
        apply: Arc::new(move |img: &mut Image, ctx: &FxContext| {
            if img.is_empty() {
                return;
            }
            f(img, ctx);
            sanitize(img);
        }),
    });
}

// ------------------------------------------------------------ param access

/// Short parameter accessors on the effect context.
pub(crate) trait Ctx {
    fn n(&self, k: &str, d: f64) -> f32;
    /// pixel-sized number (multiplied by the preview scale)
    fn px(&self, k: &str, d: f64) -> f32;
    fn c(&self, k: &str, d: [f32; 4]) -> [f32; 4];
    fn v2(&self, k: &str, d: [f64; 2]) -> [f32; 2];
    fn b(&self, k: &str, d: bool) -> bool;
    fn s<'b>(&'b self, k: &str, d: &'b str) -> &'b str;
    /// frame index on the timeline
    fn frame(&self) -> i64;
}

impl Ctx for FxContext<'_> {
    fn n(&self, k: &str, d: f64) -> f32 {
        let v = self.params.num_or(k, self.t, d) as f32;
        if v.is_finite() {
            v
        } else {
            d as f32
        }
    }
    fn px(&self, k: &str, d: f64) -> f32 {
        self.n(k, d) * self.scale.max(0.0)
    }
    fn c(&self, k: &str, d: [f32; 4]) -> [f32; 4] {
        self.params.color_or(k, self.t, d)
    }
    fn v2(&self, k: &str, d: [f64; 2]) -> [f32; 2] {
        let v = self.params.get(k).map(|p| p.vec2(self.t)).unwrap_or(d);
        [v[0] as f32, v[1] as f32]
    }
    fn b(&self, k: &str, d: bool) -> bool {
        self.params.bool_or(k, d)
    }
    fn s<'b>(&'b self, k: &str, d: &'b str) -> &'b str {
        self.params.text_or(k, d)
    }
    fn frame(&self) -> i64 {
        (self.time * self.fps.max(1.0) + 1e-6).floor() as i64
    }
}

// ------------------------------------------------------------ pixel helpers

/// Fix NaN/inf, clamp alpha to 0..1 and premultiplied colour to 0..alpha.
pub(crate) fn sanitize(img: &mut Image) {
    img.data.par_chunks_exact_mut(4).for_each(|p| {
        let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
        p[3] = a;
        for v in &mut p[..3] {
            *v = if v.is_finite() { v.clamp(0.0, a) } else { 0.0 };
        }
    });
}

/// Run `f(y, row)` on every row in parallel (row = width*4 floats).
pub(crate) fn for_rows(img: &mut Image, f: impl Fn(u32, &mut [f32]) + Sync + Send) {
    let w = img.width as usize;
    img.data.par_chunks_exact_mut(w * 4).enumerate().for_each(|(y, row)| f(y as u32, row));
}

/// Map every premultiplied pixel.
pub(crate) fn map_px(img: &mut Image, f: impl Fn(u32, u32, [f32; 4]) -> [f32; 4] + Sync + Send) {
    for_rows(img, |y, row| {
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let o = f(x as u32, y, [p[0], p[1], p[2], p[3]]);
            p.copy_from_slice(&o);
        }
    });
}

/// Map the straight (unpremultiplied) colour of every visible pixel; alpha is kept.
pub(crate) fn map_straight(img: &mut Image, f: impl Fn(u32, u32, [f32; 3]) -> [f32; 3] + Sync + Send) {
    for_rows(img, |y, row| {
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let a = p[3];
            if a <= 1e-6 {
                continue;
            }
            let inv = 1.0 / a;
            let o = f(x as u32, y, [p[0] * inv, p[1] * inv, p[2] * inv]);
            p[0] = o[0] * a;
            p[1] = o[1] * a;
            p[2] = o[2] * a;
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Edge {
    Transparent,
    Clamp,
    Wrap,
    Mirror,
}

impl Edge {
    pub(crate) fn parse(s: &str) -> Edge {
        match s {
            "clamp" => Edge::Clamp,
            "wrap" => Edge::Wrap,
            "mirror" => Edge::Mirror,
            _ => Edge::Transparent,
        }
    }
}

pub(crate) fn edge_param(default: &str) -> ParamDef {
    ParamDef::choice(
        "edges",
        "Bordas",
        &[("transparent", "Transparente"), ("clamp", "Esticar"), ("wrap", "Repetir"), ("mirror", "Espelhar")],
        default,
    )
}

#[inline]
fn edge_index(i: i64, n: i64, e: Edge) -> Option<i64> {
    if i >= 0 && i < n {
        return Some(i);
    }
    match e {
        Edge::Transparent => None,
        Edge::Clamp => Some(i.clamp(0, n - 1)),
        Edge::Wrap => Some(i.rem_euclid(n)),
        Edge::Mirror => {
            let p = 2 * n;
            let m = i.rem_euclid(p);
            Some(if m < n { m } else { p - 1 - m })
        }
    }
}

#[inline]
pub(crate) fn fetch_edge(img: &Image, x: i64, y: i64, e: Edge) -> [f32; 4] {
    match (edge_index(x, img.width as i64, e), edge_index(y, img.height as i64, e)) {
        (Some(x), Some(y)) => img.px(x as u32, y as u32),
        _ => [0.0; 4],
    }
}

/// Bilinear sample (pixel centres at +0.5) with an edge mode.
#[inline]
pub(crate) fn sample_edge(img: &Image, fx: f32, fy: f32, e: Edge) -> [f32; 4] {
    if !fx.is_finite() || !fy.is_finite() || fx.abs() > 1e7 || fy.abs() > 1e7 {
        return [0.0; 4];
    }
    let x = fx - 0.5;
    let y = fy - 0.5;
    let x0 = x.floor();
    let y0 = y.floor();
    let tx = x - x0;
    let ty = y - y0;
    let (x0, y0) = (x0 as i64, y0 as i64);
    let a = fetch_edge(img, x0, y0, e);
    let b = fetch_edge(img, x0 + 1, y0, e);
    let c = fetch_edge(img, x0, y0 + 1, e);
    let d = fetch_edge(img, x0 + 1, y0 + 1, e);
    let mut o = [0.0; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bot - top) * ty;
    }
    o
}

/// Inverse-mapping warp: `f(x, y)` gets output pixel-centre coordinates and
/// returns the source coordinates to sample.
pub(crate) fn warp(img: &mut Image, e: Edge, f: impl Fn(f32, f32) -> (f32, f32) + Sync + Send) {
    let src = img.clone();
    for_rows(img, |y, row| {
        let fy = y as f32 + 0.5;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let (sx, sy) = f(x as f32 + 0.5, fy);
            p.copy_from_slice(&sample_edge(&src, sx, sy, e));
        }
    });
}

// ------------------------------------------------------------ maths / noise

#[inline]
pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 <= e0 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(crate) fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub(crate) fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// Deterministic hash of up to three integers to 0..1.
#[inline]
pub(crate) fn rand01(seed: u64, a: i64, b: i64, c: i64) -> f32 {
    let h = splitmix(seed ^ splitmix((a as u64).wrapping_mul(0x9E37_79B1) ^ splitmix((b as u64) ^ (c as u64).rotate_left(32))));
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth 1D value noise in -1..1.
pub(crate) fn noise1(seed: u64, t: f64) -> f32 {
    let i = t.floor();
    let f = (t - i) as f32;
    let i = i as i64;
    let a = rand01(seed, i, 0, 0) * 2.0 - 1.0;
    let b = rand01(seed, i + 1, 0, 0) * 2.0 - 1.0;
    let u = f * f * (3.0 - 2.0 * f);
    a + (b - a) * u
}

/// Fractal (3 octave) 1D noise in about -1..1.
pub(crate) fn fbm1(seed: u64, t: f64) -> f32 {
    noise1(seed, t) * 0.57 + noise1(seed ^ 0x55, t * 2.03) * 0.29 + noise1(seed ^ 0xAA, t * 4.11) * 0.14
}

/// Smooth 2D value noise in 0..1.
pub(crate) fn noise2(seed: u64, x: f32, y: f32) -> f32 {
    let xi = x.floor();
    let yi = y.floor();
    let fx = x - xi;
    let fy = y - yi;
    let (xi, yi) = (xi as i64, yi as i64);
    let a = rand01(seed, xi, yi, 7);
    let b = rand01(seed, xi + 1, yi, 7);
    let c = rand01(seed, xi, yi + 1, 7);
    let d = rand01(seed, xi + 1, yi + 1, 7);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let top = a + (b - a) * ux;
    let bot = c + (d - c) * ux;
    top + (bot - top) * uy
}

// ------------------------------------------------------------ presets

fn n(v: f64) -> Param {
    Param::Num(Anim::Const(v))
}
fn col(c: [f32; 4]) -> Param {
    Param::Color(Anim::Const(c))
}
fn txt(s: &str) -> Param {
    Param::Text(s.into())
}

/// Effect stacks offered as one-click presets (Portuguese names).
pub fn effect_presets() -> Vec<(String, Vec<Effect>)> {
    vec![
        (
            "Cinematográfico".into(),
            vec![
                Effect::new("color_correct").with("contrast", n(0.15)).with("saturation", n(0.9)).with("blacks", n(0.05)),
                Effect::new("color_balance").with("sh_cr", n(-0.12)).with("sh_yb", n(0.12)).with("hi_cr", n(0.1)).with("hi_yb", n(-0.1)),
                Effect::new("letterbox").with("aspect", n(2.39)),
                Effect::new("vignette").with("amount", n(0.3)),
                Effect::new("film_grain").with("amount", n(0.06)),
            ],
        ),
        (
            "VHS retrô".into(),
            vec![
                Effect::new("vhs"),
                Effect::new("color_correct").with("saturation", n(1.15)).with("temperature", n(0.1)),
                Effect::new("vignette").with("amount", n(0.25)),
            ],
        ),
        (
            "Sonho / Glow".into(),
            vec![
                Effect::new("glow").with("threshold", n(0.55)).with("radius", n(30.0)).with("intensity", n(0.8)),
                Effect::new("color_correct").with("contrast", n(-0.1)).with("saturation", n(1.1)).with("temperature", n(0.08)),
                Effect::new("light_leaks").with("intensity", n(0.25)),
            ],
        ),
        (
            "P&B dramático".into(),
            vec![
                Effect::new("black_white").with("r", n(0.5)).with("g", n(0.4)).with("b", n(0.1)),
                Effect::new("color_correct").with("contrast", n(0.35)).with("blacks", n(0.08)),
                Effect::new("vignette").with("amount", n(0.45)),
                Effect::new("film_grain").with("amount", n(0.08)),
            ],
        ),
        (
            "Gaming impacto".into(),
            vec![
                Effect::new("color_correct").with("contrast", n(0.25)).with("saturation", n(1.35)).with("vibrance", n(0.3)),
                Effect::new("sharpen").with("amount", n(0.6)),
                Effect::new("chromatic_aberration").with("amount", n(4.0)),
                Effect::new("zoom_pulse").with("amount", n(0.06)).with("bpm", n(120.0)),
            ],
        ),
        (
            "Glitch digital".into(),
            vec![Effect::new("glitch").with("intensity", n(0.6)), Effect::new("rgb_split").with("amount", n(6.0)), Effect::new("noise").with("amount", n(0.05))],
        ),
        (
            "Filme antigo".into(),
            vec![
                Effect::new("sepia").with("amount", n(0.8)),
                Effect::new("film_grain").with("amount", n(0.15)).with("size", n(2.0)),
                Effect::new("vignette").with("amount", n(0.55)),
                Effect::new("camera_shake").with("amplitude", n(2.0)).with("rotation", n(0.2)).with("frequency", n(6.0)),
            ],
        ),
        (
            "Verão quente".into(),
            vec![
                Effect::new("color_correct").with("temperature", n(0.25)).with("tint", n(0.05)).with("vibrance", n(0.25)).with("exposure", n(0.1)),
                Effect::new("light_leaks").with("intensity", n(0.3)),
            ],
        ),
        (
            "Noite azul".into(),
            vec![
                Effect::new("color_correct").with("temperature", n(-0.35)).with("exposure", n(-0.5)).with("saturation", n(0.7)).with("contrast", n(0.15)),
                Effect::new("vignette").with("amount", n(0.4)),
            ],
        ),
        (
            "Neve suave".into(),
            vec![Effect::new("particles").with("kind", txt("snow")).with("count", n(250.0)), Effect::new("color_correct").with("temperature", n(-0.15))],
        ),
        (
            "Pôster pop".into(),
            vec![
                Effect::new("posterize").with("levels", n(5.0)),
                Effect::new("color_correct").with("saturation", n(1.5)),
                Effect::new("duotone").with("shadow", col([0.15, 0.05, 0.35, 1.0])).with("highlight", col([1.0, 0.8, 0.2, 1.0])).with("amount", n(0.35)),
            ],
        ),
        (
            "Miniatura (tilt-shift)".into(),
            vec![Effect::new("tilt_shift"), Effect::new("color_correct").with("saturation", n(1.3)).with("contrast", n(0.1))],
        ),
    ]
}
