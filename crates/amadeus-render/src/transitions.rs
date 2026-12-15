//! Built-in transitions.
//!
//! Every transition receives the outgoing (A) and incoming (B) layers at the
//! output size, already transformed, plus the progress `p` in 0..1. The
//! registered function is wrapped so `p <= 0` returns exactly A and `p >= 1`
//! exactly B; the math of each transition also converges to those images.
//! Pixel-sized parameters are multiplied by `FxContext::scale`.

use std::sync::Arc;

use amadeus_core::model::{Params, ParamsExt};
use rayon::prelude::*;

use crate::blur_util;
use crate::image::{luma, premul, unpremul, Image};
use crate::registry::{FxContext, ParamDef, Registry, TransitionDef};

type RawFn = fn(&Image, &Image, f32, &FxContext) -> Image;

const DIRECTIONS: [(&str, &str); 4] = [("left", "Para a esquerda"), ("right", "Para a direita"), ("up", "Para cima"), ("down", "Para baixo")];

fn def(id: &str, label: &str, category: &str, params: Vec<ParamDef>, f: RawFn) -> TransitionDef {
    TransitionDef {
        id: id.into(),
        label: label.into(),
        category: category.into(),
        params,
        apply: Arc::new(move |a: &Image, b: &Image, p: f32, ctx: &FxContext| {
            let a_fit;
            let a = if a.width != b.width || a.height != b.height {
                a_fit = a.resized(b.width, b.height);
                &a_fit
            } else {
                a
            };
            if !(p > 0.0) {
                return a.clone();
            }
            if p >= 1.0 {
                return b.clone();
            }
            f(a, b, p, ctx)
        }),
    }
}

pub fn register_builtin(r: &mut Registry) {
    let dir = || ParamDef::choice("direction", "Direção", &DIRECTIONS, "left");
    let soft = |d: f64| ParamDef::num("softness", "Suavidade", 0.0, 1.0, d);
    let list = vec![
        def("cross_dissolve", "Dissolução cruzada", "Dissolver", vec![], cross_dissolve),
        def("dip_black", "Mergulho no preto", "Dissolver", vec![ParamDef::color("color", "Cor", [0.0, 0.0, 0.0, 1.0])], dip_color),
        def("dip_white", "Mergulho no branco", "Dissolver", vec![ParamDef::color("color", "Cor", [1.0, 1.0, 1.0, 1.0])], dip_color),
        def("additive_dissolve", "Dissolução aditiva", "Dissolver", vec![], additive_dissolve),
        def("blur_dissolve", "Dissolução com desfoque", "Dissolver", vec![ParamDef::num("radius", "Raio do desfoque", 0.0, 200.0, 40.0)], blur_dissolve),
        def(
            "luma_fade",
            "Dissolução por luminância",
            "Dissolver",
            vec![soft(0.2), ParamDef::boolean("invert", "Inverter", false)],
            luma_fade,
        ),
        def("wipe", "Limpar", "Limpar", vec![dir(), soft(0.05)], wipe),
        def("clock_wipe", "Limpar em relógio", "Limpar", vec![soft(0.02)], clock_wipe),
        def(
            "iris",
            "Íris",
            "Limpar",
            vec![ParamDef::choice("shape", "Forma", &[("circle", "Círculo"), ("diamond", "Losango"), ("square", "Retângulo")], "circle"), soft(0.05)],
            iris,
        ),
        def("slide", "Deslizar", "Movimento", vec![dir()], slide),
        def("push", "Empurrar", "Movimento", vec![dir()], push),
        def("whip_pan", "Chicote (whip pan)", "Movimento", vec![dir(), ParamDef::num("blur", "Desfoque de movimento", 0.0, 1.0, 0.5)], whip_pan),
        def("zoom_in", "Zoom de aproximação", "Zoom", vec![], zoom_in),
        def("zoom_out", "Zoom de afastamento", "Zoom", vec![], zoom_out),
        def("spin", "Giro", "Zoom", vec![ParamDef::num("turns", "Voltas", -4.0, 4.0, 0.5)], spin),
        def("glitch", "Glitch", "Estilizar", vec![ParamDef::num("intensity", "Intensidade", 0.0, 1.0, 0.6)], glitch),
        def("cube_rotate", "Cubo 3D", "3D", vec![dir()], cube_rotate),
        def(
            "flip_3d",
            "Virar 3D",
            "3D",
            vec![ParamDef::choice("axis", "Eixo", &[("horizontal", "Horizontal"), ("vertical", "Vertical")], "horizontal")],
            flip_3d,
        ),
        def("page_fold", "Dobra de página", "3D", vec![], page_fold),
    ];
    for d in list {
        r.register_transition(d);
    }
}

// ------------------------------------------------------------------ helpers

#[inline]
fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
fn lerp4(a: &[f32], b: &[f32], w: f32) -> [f32; 4] {
    [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w, a[3] + (b[3] - a[3]) * w]
}

/// Per-pixel combine of A and B: f(x, y, a_px, b_px) -> out_px.
fn per_pixel(a: &Image, b: &Image, f: impl Fn(u32, u32, &[f32], &[f32]) -> [f32; 4] + Sync) -> Image {
    let mut out = Image::new(b.width, b.height);
    let w = b.width as usize;
    if w == 0 {
        return out;
    }
    out.data.par_chunks_exact_mut(w * 4).enumerate().for_each(|(y, row)| {
        let ra = &a.data[y * w * 4..(y + 1) * w * 4];
        let rb = &b.data[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let i = x * 4;
            let o = f(x as u32, y as u32, &ra[i..i + 4], &rb[i..i + 4]);
            row[i..i + 4].copy_from_slice(&o);
        }
    });
    out
}

fn mix(a: &Image, b: &Image, w: f32) -> Image {
    per_pixel(a, b, |_, _, pa, pb| lerp4(pa, pb, w))
}

/// Mix with a per-pixel weight function m(x, y) (0 = A, 1 = B).
fn mask_mix(a: &Image, b: &Image, m: impl Fn(f32, f32) -> f32 + Sync) -> Image {
    per_pixel(a, b, |x, y, pa, pb| lerp4(pa, pb, m(x as f32 + 0.5, y as f32 + 0.5)))
}

fn direction(ctx: &FxContext) -> (f32, f32) {
    match ctx.params.text_or("direction", "left") {
        "right" => (1.0, 0.0),
        "up" => (0.0, -1.0),
        "down" => (0.0, 1.0),
        _ => (-1.0, 0.0),
    }
}

/// Inverse of a 3x3 matrix (row-major).
fn inv3(m: [f64; 9]) -> Option<[f64; 9]> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det.abs() < 1e-14 || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * id,
        (m[2] * m[7] - m[1] * m[8]) * id,
        (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id,
        (m[0] * m[8] - m[2] * m[6]) * id,
        (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id,
        (m[1] * m[6] - m[0] * m[7]) * id,
        (m[0] * m[4] - m[1] * m[3]) * id,
    ])
}

/// Projective map from the unit square (0,0),(1,0),(1,1),(0,1) to a quad.
fn square_to_quad(q: [(f64, f64); 4]) -> [f64; 9] {
    let (x0, y0) = q[0];
    let (x1, y1) = q[1];
    let (x2, y2) = q[2];
    let (x3, y3) = q[3];
    let dx1 = x1 - x2;
    let dx2 = x3 - x2;
    let dy1 = y1 - y2;
    let dy2 = y3 - y2;
    let sx = x0 - x1 + x2 - x3;
    let sy = y0 - y1 + y2 - y3;
    let (g, h) = if sx.abs() < 1e-12 && sy.abs() < 1e-12 {
        (0.0, 0.0)
    } else {
        let den = dx1 * dy2 - dx2 * dy1;
        if den.abs() < 1e-12 {
            (0.0, 0.0)
        } else {
            ((sx * dy2 - dx2 * sy) / den, (dx1 * sy - sx * dy1) / den)
        }
    };
    [x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h, 1.0]
}

/// Signed area (positive = same winding as the source rect on a y-down screen).
fn quad_area(q: &[(f64, f64); 4]) -> f64 {
    let mut s = 0.0;
    for i in 0..4 {
        let (x0, y0) = q[i];
        let (x1, y1) = q[(i + 1) % 4];
        s += x0 * y1 - x1 * y0;
    }
    s * 0.5
}

/// Draw `src` mapped onto the quad (corners: top-left, top-right,
/// bottom-right, bottom-left) over `dst`, multiplying colour by `shade`.
/// Back-facing (mirrored) quads are skipped when `cull` is set.
fn draw_quad(dst: &mut Image, src: &Image, q: [(f64, f64); 4], shade: f32, cull: bool) {
    let area = quad_area(&q);
    if area.abs() < 0.5 || (cull && area < 0.0) {
        return;
    }
    let Some(hinv) = inv3(square_to_quad(q)) else { return };
    let (sw, sh) = (src.width as f32, src.height as f32);
    let x_lo = q.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
    let x_hi = (q.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).ceil() + 1.0).min(dst.width as f64).max(0.0) as usize;
    let y_lo = q.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
    let y_hi = (q.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil() + 1.0).min(dst.height as f64).max(0.0) as usize;
    if x_lo >= x_hi || y_lo >= y_hi {
        return;
    }
    let row_len = dst.width as usize * 4;
    dst.data[y_lo * row_len..y_hi * row_len].par_chunks_exact_mut(row_len).enumerate().for_each(|(ri, row)| {
        let py = (y_lo + ri) as f64 + 0.5;
        for x in x_lo..x_hi {
            let px = x as f64 + 0.5;
            let w = hinv[6] * px + hinv[7] * py + hinv[8];
            if w.abs() < 1e-12 {
                continue;
            }
            let u = ((hinv[0] * px + hinv[1] * py + hinv[2]) / w) as f32 * sw;
            let v = ((hinv[3] * px + hinv[4] * py + hinv[5]) / w) as f32 * sh;
            if u < -1.0 || v < -1.0 || u > sw + 1.0 || v > sh + 1.0 {
                continue;
            }
            let s = src.sample(u, v, false);
            if s[3] <= 0.0 {
                continue;
            }
            let d = &mut row[x * 4..x * 4 + 4];
            let ia = 1.0 - s[3];
            d[0] = s[0] * shade + d[0] * ia;
            d[1] = s[1] * shade + d[1] * ia;
            d[2] = s[2] * shade + d[2] * ia;
            d[3] = s[3] + d[3] * ia;
        }
    });
}

/// Quad of the full image after scale `k` and rotation `deg` about the centre, plus offset.
fn affine_quad(w: f64, h: f64, k: f64, deg: f64, dx: f64, dy: f64) -> [(f64, f64); 4] {
    let (s, c) = deg.to_radians().sin_cos();
    let (cx, cy) = (w * 0.5, h * 0.5);
    let pt = |x: f64, y: f64| {
        let (x, y) = ((x - cx) * k, (y - cy) * k);
        (cx + x * c - y * s + dx, cy + x * s + y * c + dy)
    };
    [pt(0.0, 0.0), pt(w, 0.0), pt(w, h), pt(0.0, h)]
}

/// Perspective projection of a point relative to the screen centre (z into the screen).
fn project(w: f64, h: f64, p: [f64; 3]) -> (f64, f64) {
    let dist = 2.0 * w.max(h);
    let k = dist / (dist + p[2]).max(1e-3);
    (w * 0.5 + p[0] * k, h * 0.5 + p[1] * k)
}

// ------------------------------------------------------------------ dissolves

fn cross_dissolve(a: &Image, b: &Image, p: f32, _: &FxContext) -> Image {
    mix(a, b, p)
}

fn dip_color(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let c = premul(ctx.params.color_or("color", ctx.t, [0.0, 0.0, 0.0, 1.0]));
    if p < 0.5 {
        let w = p * 2.0;
        per_pixel(a, b, |_, _, pa, _| lerp4(pa, &c, w))
    } else {
        let w = p * 2.0 - 1.0;
        per_pixel(a, b, |_, _, _, pb| lerp4(&c, pb, w))
    }
}

fn additive_dissolve(a: &Image, b: &Image, p: f32, _: &FxContext) -> Image {
    let wa = (2.0 * (1.0 - p)).min(1.0);
    let wb = (2.0 * p).min(1.0);
    per_pixel(a, b, |_, _, pa, pb| {
        let al = (pa[3] * wa + pb[3] * wb).min(1.0);
        let ch = |i: usize| (pa[i] * wa + pb[i] * wb).clamp(0.0, al);
        [ch(0), ch(1), ch(2), al]
    })
}

fn blur_dissolve(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let r = ctx.params.num_or("radius", ctx.t, 40.0) as f32 * ctx.scale;
    let mut ab = a.clone();
    let mut bb = b.clone();
    blur_util::gaussian_blur(&mut ab, blur_util::sigma_for_radius(r * (2.0 * p).min(1.0)), blur_util::Edge::Clamp);
    blur_util::gaussian_blur(&mut bb, blur_util::sigma_for_radius(r * (2.0 * (1.0 - p)).min(1.0)), blur_util::Edge::Clamp);
    mix(&ab, &bb, smoothstep(p))
}

fn luma_fade(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let s = (ctx.params.num_or("softness", ctx.t, 0.2) as f32).max(1e-3);
    let invert = ctx.params.bool_or("invert", false);
    per_pixel(a, b, |_, _, pa, pb| {
        let u = unpremul([pa[0], pa[1], pa[2], pa[3]]);
        let mut l = luma(u[0], u[1], u[2]).clamp(0.0, 1.0);
        if invert {
            l = 1.0 - l;
        }
        let m = ((p * (1.0 + s) - (1.0 - l)) / s).clamp(0.0, 1.0);
        lerp4(pa, pb, m)
    })
}

// ------------------------------------------------------------------ wipes

fn wipe(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let s = (ctx.params.num_or("softness", ctx.t, 0.05) as f32).max(1e-4);
    let (w, h) = (b.width as f32, b.height as f32);
    let (dx, dy) = direction(ctx);
    mask_mix(a, b, |x, y| {
        // position along the motion, 0 where the wipe starts
        let pos = if dx > 0.0 {
            x / w
        } else if dx < 0.0 {
            1.0 - x / w
        } else if dy > 0.0 {
            y / h
        } else {
            1.0 - y / h
        };
        ((p * (1.0 + s) - pos) / s).clamp(0.0, 1.0)
    })
}

fn clock_wipe(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let s = (ctx.params.num_or("softness", ctx.t, 0.02) as f32).max(1e-4);
    let (cx, cy) = (b.width as f32 * 0.5, b.height as f32 * 0.5);
    mask_mix(a, b, |x, y| {
        let mut ang = (x - cx).atan2(-(y - cy));
        if ang < 0.0 {
            ang += std::f32::consts::TAU;
        }
        let frac = ang / std::f32::consts::TAU;
        ((p * (1.0 + s) - frac) / s).clamp(0.0, 1.0)
    })
}

fn iris(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let s = (ctx.params.num_or("softness", ctx.t, 0.05) as f32).max(1e-4);
    let (hw, hh) = (b.width as f32 * 0.5, b.height as f32 * 0.5);
    let shape = ctx.params.text_or("shape", "circle").to_string();
    let rmax = (hw * hw + hh * hh).sqrt().max(1.0);
    mask_mix(a, b, |x, y| {
        let (dx, dy) = ((x - hw).abs(), (y - hh).abs());
        let r = match shape.as_str() {
            "diamond" => (dx / hw.max(1.0) + dy / hh.max(1.0)) * 0.5,
            "square" => (dx / hw.max(1.0)).max(dy / hh.max(1.0)),
            _ => (dx * dx + dy * dy).sqrt() / rmax,
        };
        ((p * (1.0 + s) - r) / s).clamp(0.0, 1.0)
    })
}

// ------------------------------------------------------------------ motion

fn slide(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let (dx, dy) = direction(ctx);
    let (w, h) = (b.width as f64, b.height as f64);
    let e = smoothstep(p) as f64;
    let mut out = a.clone();
    let q = affine_quad(w, h, 1.0, 0.0, -(dx as f64) * w * (1.0 - e), -(dy as f64) * h * (1.0 - e));
    draw_quad(&mut out, b, q, 1.0, false);
    out
}

fn push_frames(a: &Image, b: &Image, e: f64, dir: (f32, f32)) -> Image {
    let (w, h) = (b.width as f64, b.height as f64);
    let (dx, dy) = (dir.0 as f64, dir.1 as f64);
    let mut out = Image::new(b.width, b.height);
    draw_quad(&mut out, a, affine_quad(w, h, 1.0, 0.0, dx * w * e, dy * h * e), 1.0, false);
    draw_quad(&mut out, b, affine_quad(w, h, 1.0, 0.0, -dx * w * (1.0 - e), -dy * h * (1.0 - e)), 1.0, false);
    out
}

fn push(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    push_frames(a, b, smoothstep(p) as f64, direction(ctx))
}

fn whip_pan(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let dir = direction(ctx);
    // fast in the middle: steeper easing than push
    let e = smoothstep(smoothstep(p)) as f64;
    let frame = push_frames(a, b, e, dir);
    let amount = ctx.params.num_or("blur", ctx.t, 0.5) as f32;
    let len = (std::f32::consts::PI * p).sin() * amount * 0.35 * if dir.0 != 0.0 { b.width as f32 } else { b.height as f32 };
    blur_util::directional_blur(&frame, dir.0 * len, dir.1 * len)
}

// ------------------------------------------------------------------ zoom / spin

fn zoom_in(a: &Image, b: &Image, p: f32, _: &FxContext) -> Image {
    let (w, h) = (b.width as f64, b.height as f64);
    let e = smoothstep(p) as f64;
    let mut av = Image::new(b.width, b.height);
    draw_quad(&mut av, a, affine_quad(w, h, 1.0 + 2.0 * e, 0.0, 0.0, 0.0), 1.0, false);
    let mut bv = Image::new(b.width, b.height);
    draw_quad(&mut bv, b, affine_quad(w, h, 0.5 + 0.5 * e, 0.0, 0.0, 0.0), 1.0, false);
    mix(&av, &bv, smoothstep((p - 0.2) / 0.6))
}

fn zoom_out(a: &Image, b: &Image, p: f32, _: &FxContext) -> Image {
    let (w, h) = (b.width as f64, b.height as f64);
    let e = smoothstep(p) as f64;
    let mut av = Image::new(b.width, b.height);
    draw_quad(&mut av, a, affine_quad(w, h, 1.0 - 0.6 * e, 0.0, 0.0, 0.0), 1.0, false);
    let mut bv = Image::new(b.width, b.height);
    draw_quad(&mut bv, b, affine_quad(w, h, 2.0 - e, 0.0, 0.0, 0.0), 1.0, false);
    mix(&av, &bv, smoothstep((p - 0.2) / 0.6))
}

fn spin(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let turns = ctx.params.num_or("turns", ctx.t, 0.5);
    let (w, h) = (b.width as f64, b.height as f64);
    let e = smoothstep(p) as f64;
    let mut out = Image::new(b.width, b.height);
    draw_quad(&mut out, a, affine_quad(w, h, 1.0 - e, turns * 360.0 * e, 0.0, 0.0), 1.0, false);
    draw_quad(&mut out, b, affine_quad(w, h, e, -turns * 360.0 * (1.0 - e), 0.0, 0.0), 1.0, false);
    out
}

// ------------------------------------------------------------------ stylize

fn hash3(a: u64, b: u64, c: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

fn rand01(a: u64, b: u64, c: u64) -> f32 {
    (hash3(a, b, c) >> 40) as f32 / (1u64 << 24) as f32
}

fn glitch(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let k = (std::f32::consts::PI * p).sin() * (ctx.params.num_or("intensity", ctx.t, 0.6) as f32).clamp(0.0, 1.0);
    let base = if p < 0.5 { a } else { b };
    let (w, h) = (b.width as f32, b.height as f32);
    let frame = (ctx.time * ctx.fps.max(1.0)).floor() as u64;
    let seed = ctx.seed;
    let bands = 6 + (rand01(seed, frame, 999) * 18.0) as u64;
    let band_h = (h / bands as f32).max(1.0);
    let split = k * w * 0.012;
    per_pixel(a, b, |x, y, _, _| {
        let band = (y as f32 / band_h) as u64;
        let r = rand01(seed, frame, band);
        let off = if r < k * 0.8 { (rand01(seed ^ 7, frame, band) - 0.5) * k * w * 0.2 } else { 0.0 };
        let (fx, fy) = (x as f32 + 0.5 - off, y as f32 + 0.5);
        let pr = base.sample(fx + split, fy, true);
        let pg = base.sample(fx, fy, true);
        let pb = base.sample(fx - split, fy, true);
        [pr[0], pg[1], pb[2], pr[3].max(pg[3]).max(pb[3])]
    })
}

// ------------------------------------------------------------------ 3D

fn cube_rotate(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let (w, h) = (b.width as f64, b.height as f64);
    let (dx, dy) = direction(ctx);
    let th = smoothstep(p) as f64 * std::f64::consts::FRAC_PI_2;
    let mut out = Image::new(b.width, b.height);
    let horizontal = dx != 0.0;
    // the incoming face sits on the side opposite to the motion
    let sgn = if horizontal { -(dx as f64) } else { -(dy as f64) };
    let half = if horizontal { w * 0.5 } else { h * 0.5 };
    let (s, c) = (th.sin(), th.cos());
    let ang = sgn * th;
    let (sa, ca) = ang.sin_cos();
    // rotate a point relative to the cube centre, then put the centre at z = half
    let rot = |x: f64, y: f64, z: f64| -> [f64; 3] {
        if horizontal {
            [x * ca + z * sa, y, -x * sa + z * ca + half]
        } else {
            [x, y * ca + z * sa, -y * sa + z * ca + half]
        }
    };
    let (hw, hh) = (w * 0.5, h * 0.5);
    // face A: the front face (z = -half relative to the centre)
    let qa = [
        project(w, h, rot(-hw, -hh, -half)),
        project(w, h, rot(hw, -hh, -half)),
        project(w, h, rot(hw, hh, -half)),
        project(w, h, rot(-hw, hh, -half)),
    ];
    // face B: the side face that becomes the front after a quarter turn
    let e = sgn * half;
    let (z0, z1) = if sgn > 0.0 { (-half, half) } else { (half, -half) };
    let qb = if horizontal {
        [project(w, h, rot(e, -hh, z0)), project(w, h, rot(e, -hh, z1)), project(w, h, rot(e, hh, z1)), project(w, h, rot(e, hh, z0))]
    } else {
        [project(w, h, rot(-hw, e, z0)), project(w, h, rot(hw, e, z0)), project(w, h, rot(hw, e, z1)), project(w, h, rot(-hw, e, z1))]
    };
    let shade_a = (0.55 + 0.45 * c) as f32;
    let shade_b = (0.55 + 0.45 * s) as f32;
    // farther face first
    if c >= s {
        draw_quad(&mut out, b, qb, shade_b, false);
        draw_quad(&mut out, a, qa, shade_a, false);
    } else {
        draw_quad(&mut out, a, qa, shade_a, false);
        draw_quad(&mut out, b, qb, shade_b, false);
    }
    out
}

fn flip_3d(a: &Image, b: &Image, p: f32, ctx: &FxContext) -> Image {
    let (w, h) = (b.width as f64, b.height as f64);
    let vertical = ctx.params.text_or("axis", "horizontal") == "vertical";
    let th = smoothstep(p) as f64 * std::f64::consts::PI;
    let (img, ang) = if th < std::f64::consts::FRAC_PI_2 { (a, th) } else { (b, th - std::f64::consts::PI) };
    let (sa, ca) = ang.sin_cos();
    let (hw, hh) = (w * 0.5, h * 0.5);
    let rot = |x: f64, y: f64| -> [f64; 3] {
        if vertical {
            [x, y * ca, -y * sa]
        } else {
            [x * ca, y, -x * sa]
        }
    };
    let q = [project(w, h, rot(-hw, -hh)), project(w, h, rot(hw, -hh)), project(w, h, rot(hw, hh)), project(w, h, rot(-hw, hh))];
    let mut out = Image::new(b.width, b.height);
    draw_quad(&mut out, img, q, (0.5 + 0.5 * ca.abs()) as f32, false);
    out
}

fn page_fold(a: &Image, b: &Image, p: f32, _: &FxContext) -> Image {
    let (w, h) = (b.width as f64, b.height as f64);
    let th = smoothstep(p) as f64 * std::f64::consts::FRAC_PI_2;
    let (s, c) = th.sin_cos();
    let (hw, hh) = (w * 0.5, h * 0.5);
    // B lies underneath, slightly shadowed by the turning page
    let shadow = 1.0 - 0.35 * (std::f32::consts::PI * p).sin();
    let mut out = per_pixel(a, b, |_, _, _, pb| [pb[0] * shadow, pb[1] * shadow, pb[2] * shadow, pb[3]]);
    // A turns into the screen around its left edge
    let pt = |x: f64, y: f64| {
        let r = x + hw;
        project(w, h, [-hw + r * c, y, r * s])
    };
    let q = [pt(-hw, -hh), pt(hw, -hh), pt(hw, hh), pt(-hw, hh)];
    draw_quad(&mut out, a, q, (1.0 - 0.5 * s) as f32, false);
    out
}

/// Every parameter of a transition at its default (UI, tests, templates).
pub fn default_params(id: &str) -> Params {
    let mut p = Params::new();
    if let Some(d) = crate::registry::transition_def(id) {
        for pd in &d.params {
            p.insert(pd.key.clone(), pd.default_param());
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::registry;

    fn pattern(w: u32, h: u32, seed: u32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 7 + y * 13 + seed * 31) % 97) as f32 / 96.0;
                let c = [v, 1.0 - v, (seed as f32 * 0.3) % 1.0, 1.0];
                img.set_px(x, y, premul(c));
            }
        }
        img
    }

    fn diff(a: &Image, b: &Image) -> f32 {
        a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.data.len() as f32
    }

    #[test]
    fn every_transition_has_exact_endpoints() {
        let a = pattern(64, 36, 1);
        let b = pattern(64, 36, 2);
        let ids: Vec<String> = registry().read().transitions.keys().cloned().collect();
        for must in [
            "cross_dissolve", "dip_black", "dip_white", "additive_dissolve", "wipe", "clock_wipe", "iris", "slide", "push",
            "zoom_in", "zoom_out", "blur_dissolve", "spin", "whip_pan", "glitch", "luma_fade", "cube_rotate", "flip_3d",
            "page_fold",
        ] {
            assert!(ids.iter().any(|i| i == must), "missing {must}");
        }
        for id in ids {
            let d = crate::registry::transition_def(&id).unwrap();
            let params = default_params(&id);
            let ctx = FxContext { t: 0.0, time: 1.0, scale: 1.0, fps: 30.0, seed: 42, params: &params };
            assert_eq!((d.apply)(&a, &b, 0.0, &ctx), a, "{id} p=0");
            assert_eq!((d.apply)(&a, &b, 1.0, &ctx), b, "{id} p=1");
            let mid = (d.apply)(&a, &b, 0.5, &ctx);
            assert_eq!((mid.width, mid.height), (64, 36));
            assert!(mid.data.iter().all(|v| v.is_finite() && *v >= -1e-4 && *v <= 1.0 + 1e-4), "{id} range");
            assert!(diff(&mid, &a) > 1e-3 && diff(&mid, &b) > 1e-3, "{id} does nothing at p=0.5");
            // continuity near the ends
            let near0 = (d.apply)(&a, &b, 0.01, &ctx);
            let near1 = (d.apply)(&a, &b, 0.99, &ctx);
            assert!(diff(&near0, &a) < 0.08, "{id} jumps at start: {}", diff(&near0, &a));
            assert!(diff(&near1, &b) < 0.08, "{id} jumps at end: {}", diff(&near1, &b));
        }
    }

    #[test]
    fn dissolve_midpoint_values() {
        let a = Image::filled(4, 4, [1.0, 0.0, 0.0, 1.0]);
        let b = Image::filled(4, 4, [0.0, 0.0, 1.0, 1.0]);
        let ps = Params::new();
        let ctx = FxContext { t: 0.0, time: 0.0, scale: 1.0, fps: 30.0, seed: 1, params: &ps };
        let m = (crate::registry::transition_def("cross_dissolve").unwrap().apply)(&a, &b, 0.25, &ctx);
        assert!((m.px(1, 1)[0] - 0.75).abs() < 1e-5 && (m.px(1, 1)[2] - 0.25).abs() < 1e-5);
        let params = default_params("dip_black");
        let ctx = FxContext { params: &params, ..ctx };
        let m = (crate::registry::transition_def("dip_black").unwrap().apply)(&a, &b, 0.5, &ctx);
        assert!(m.px(0, 0)[0].abs() < 1e-5 && (m.px(0, 0)[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn wipe_direction() {
        let a = Image::filled(100, 10, [1.0, 0.0, 0.0, 1.0]);
        let b = Image::filled(100, 10, [0.0, 1.0, 0.0, 1.0]);
        let mut params = default_params("wipe");
        params.insert("direction".into(), amadeus_core::model::Param::Text("right".into()));
        let ctx = FxContext { t: 0.0, time: 0.0, scale: 1.0, fps: 30.0, seed: 1, params: &params };
        let m = (crate::registry::transition_def("wipe").unwrap().apply)(&a, &b, 0.5, &ctx);
        assert!(m.px(5, 5)[1] > 0.99, "left side already B");
        assert!(m.px(95, 5)[0] > 0.99, "right side still A");
    }

    #[test]
    fn cube_shows_both_faces_midway() {
        let a = Image::filled(80, 40, [1.0, 0.0, 0.0, 1.0]);
        let b = Image::filled(80, 40, [0.0, 0.0, 1.0, 1.0]);
        let params = default_params("cube_rotate");
        let ctx = FxContext { t: 0.0, time: 0.0, scale: 1.0, fps: 30.0, seed: 1, params: &params };
        let m = (crate::registry::transition_def("cube_rotate").unwrap().apply)(&a, &b, 0.5, &ctx);
        // moving left: A on the left, B on the right
        assert!(m.px(20, 20)[0] > 0.3 && m.px(20, 20)[2] < 0.01);
        assert!(m.px(60, 20)[2] > 0.3 && m.px(60, 20)[0] < 0.01);
    }
}
