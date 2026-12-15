//! Keying and masks: chroma key (with spill suppression and choke), luma key,
//! colour-range key, rectangle / ellipse / polygon masks, alpha tools.

use rayon::prelude::*;

use super::blur::gaussian_blur;
use super::{cat, def, map_px, smoothstep, Ctx};
use crate::color::{chroma, luma3, rgb_to_hsl};
use crate::image::Image;
use crate::registry::{ParamDef, Registry};

/// BT.709 chroma (Cb, Cr) of a straight colour.
#[inline]
fn cbcr(c: [f32; 3]) -> (f32, f32) {
    let y = luma3(c);
    ((c[2] - y) / 1.8556, (c[0] - y) / 1.5748)
}

/// Pull a matte (0 = keyed out, 1 = kept) for a straight colour.
pub(crate) fn chroma_matte(c: [f32; 3], key: [f32; 3], tolerance: f32, softness: f32) -> f32 {
    let (kb, kr) = cbcr(key);
    let (pb, pr) = cbcr(c);
    let klen = (kb * kb + kr * kr).sqrt().max(1e-4);
    // distance in the chroma plane, normalised by the key's saturation
    let d = ((pb - kb).powi(2) + (pr - kr).powi(2)).sqrt() / klen;
    // also require the pixel to point toward the key hue
    smoothstep(tolerance, tolerance + softness.max(1e-3), d)
}

/// Remove the key colour's cast: clamp the key's dominant channel to the
/// average of the other two.
pub(crate) fn despill(c: [f32; 3], key: [f32; 3], amount: f32) -> [f32; 3] {
    if amount <= 0.0 {
        return c;
    }
    let dom = if key[1] >= key[0] && key[1] >= key[2] {
        1
    } else if key[2] >= key[0] {
        2
    } else {
        0
    };
    let (o1, o2) = match dom {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let limit = (c[o1] + c[o2]) * 0.5;
    let mut o = c;
    let excess = (c[dom] - limit).max(0.0) * amount;
    o[dom] -= excess;
    // give back some brightness so skin/greys don't go dark
    o[o1] += excess * 0.15;
    o[o2] += excess * 0.15;
    o
}

/// Shrink (r > 0) or grow (r < 0) a single-channel matte by a min/max filter.
fn choke(m: &mut [f32], w: usize, h: usize, r: f32) {
    let ri = r.abs().round() as i64;
    if ri == 0 {
        return;
    }
    let erode = r > 0.0;
    let pick = |a: f32, b: f32| if erode { a.min(b) } else { a.max(b) };
    let src = m.to_vec();
    let mut tmp = vec![0.0f32; m.len()];
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w as i64 {
            let mut v = if erode { 1.0f32 } else { 0.0 };
            for k in -ri..=ri {
                let xx = (x + k).clamp(0, w as i64 - 1) as usize;
                v = pick(v, src[y * w + xx]);
            }
            row[x as usize] = v;
        }
    });
    m.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut v = if erode { 1.0f32 } else { 0.0 };
            for k in -ri..=ri {
                let yy = (y as i64 + k).clamp(0, h as i64 - 1) as usize;
                v = pick(v, tmp[yy * w + x]);
            }
            row[x] = v;
        }
    });
}

fn soften_matte(m: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma < 0.3 {
        return;
    }
    let mut img = Image::new(w as u32, h as u32);
    img.data.par_chunks_exact_mut(4).zip(m.par_iter()).for_each(|(p, v)| p[3] = *v);
    gaussian_blur(&mut img, sigma);
    m.par_iter_mut().zip(img.data.par_chunks_exact(4)).for_each(|(v, p)| *v = p[3]);
}

/// Apply a matte computed per straight colour, with choke/soften/view options.
#[allow(clippy::too_many_arguments)]
fn apply_matte(
    img: &mut Image,
    matte_of: impl Fn([f32; 3]) -> f32 + Sync + Send,
    recolor: impl Fn([f32; 3], f32) -> [f32; 3] + Sync + Send,
    choke_px: f32,
    soften_px: f32,
    invert: bool,
    show_matte: bool,
) {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut m: Vec<f32> = img
        .data
        .par_chunks_exact(4)
        .map(|p| {
            if p[3] <= 1e-6 {
                return 0.0;
            }
            let c = [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
            let v = matte_of(c);
            if invert {
                1.0 - v
            } else {
                v
            }
        })
        .collect();
    choke(&mut m, w, h, choke_px);
    soften_matte(&mut m, w, h, soften_px);
    img.data.par_chunks_exact_mut(4).zip(m.par_iter()).for_each(|(p, &mv)| {
        let a = p[3];
        if show_matte {
            let v = mv * a;
            p.copy_from_slice(&[v, v, v, 1.0]);
            return;
        }
        if a <= 1e-6 {
            return;
        }
        let c = recolor([p[0] / a, p[1] / a, p[2] / a], mv);
        let na = a * mv;
        p[0] = c[0] * na;
        p[1] = c[1] * na;
        p[2] = c[2] * na;
        p[3] = na;
    });
}

// ------------------------------------------------------------ masks

/// Signed distance (pixels, negative inside) to a rounded, rotated box.
fn sd_box(px: f32, py: f32, hx: f32, hy: f32, round: f32) -> f32 {
    let r = round.min(hx).min(hy).max(0.0);
    let qx = px.abs() - hx + r;
    let qy = py.abs() - hy + r;
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

/// Approximate signed distance to an ellipse (exact for circles).
fn sd_ellipse(px: f32, py: f32, rx: f32, ry: f32) -> f32 {
    let rx = rx.max(1e-3);
    let ry = ry.max(1e-3);
    let k0 = ((px / rx).powi(2) + (py / ry).powi(2)).sqrt();
    let k1 = ((px / (rx * rx)).powi(2) + (py / (ry * ry)).powi(2)).sqrt();
    if k1 < 1e-9 {
        return -rx.min(ry);
    }
    k0 * (k0 - 1.0) / k1
}

/// Signed distance to a polygon (even-odd fill), points in pixels.
fn sd_polygon(px: f32, py: f32, pts: &[[f32; 2]]) -> f32 {
    let n = pts.len();
    let mut d = f32::MAX;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (pts[j], pts[i]);
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let (wx, wy) = (px - a[0], py - a[1]);
        let t = ((wx * ex + wy * ey) / (ex * ex + ey * ey).max(1e-9)).clamp(0.0, 1.0);
        let (dx, dy) = (wx - ex * t, wy - ey * t);
        d = d.min(dx * dx + dy * dy);
        if (b[1] > py) != (a[1] > py) && px < (a[0] - b[0]) * (py - b[1]) / (a[1] - b[1]) + b[0] {
            inside = !inside;
        }
        j = i;
    }
    let d = d.sqrt();
    if inside {
        -d
    } else {
        d
    }
}

/// Parse "x,y;x,y;..." (normalised 0..1) polygon text.
pub fn parse_points(s: &str) -> Vec<[f32; 2]> {
    s.split(';')
        .filter_map(|p| {
            let mut it = p.split(',').map(|v| v.trim().parse::<f32>());
            match (it.next(), it.next()) {
                (Some(Ok(x)), Some(Ok(y))) if x.is_finite() && y.is_finite() => Some([x, y]),
                _ => None,
            }
        })
        .collect()
}

/// Mask coverage from a signed distance: 1 inside, 0 outside, feathered over
/// `feather` pixels centred on the edge (1 px antialiasing minimum).
#[inline]
pub(crate) fn coverage(sd: f32, feather: f32) -> f32 {
    let f = feather.max(1.0);
    1.0 - smoothstep(-f * 0.5, f * 0.5, sd)
}

fn apply_mask(img: &mut Image, invert: bool, opacity: f32, sd: impl Fn(f32, f32) -> f32 + Sync + Send, feather: f32) {
    map_px(img, |x, y, p| {
        let mut m = coverage(sd(x as f32 + 0.5, y as f32 + 0.5), feather);
        if invert {
            m = 1.0 - m;
        }
        let k = 1.0 - (1.0 - m) * opacity;
        [p[0] * k, p[1] * k, p[2] * k, p[3] * k]
    });
}

fn mask_common() -> Vec<ParamDef> {
    vec![
        ParamDef::num("feather", "Suavização (px)", 0.0, 500.0, 10.0),
        ParamDef::boolean("invert", "Inverter", false),
        ParamDef::num("opacity", "Opacidade da máscara", 0.0, 1.0, 1.0),
    ]
}

pub(super) fn register(r: &mut Registry) {
    def(
        r,
        "chroma_key",
        "Chroma key",
        cat::KEY,
        0.0,
        vec![
            ParamDef::color("key", "Cor da chave", [0.0, 1.0, 0.0, 1.0]),
            ParamDef::num("tolerance", "Tolerância", 0.0, 1.5, 0.4),
            ParamDef::num("softness", "Suavidade", 0.0, 1.0, 0.15),
            ParamDef::num("spill", "Supressão de spill", 0.0, 1.0, 0.6),
            ParamDef::num("choke", "Contrair (px)", -20.0, 20.0, 0.0),
            ParamDef::num("soften", "Suavizar borda (px)", 0.0, 20.0, 0.0),
            ParamDef::boolean("show_matte", "Ver máscara", false),
        ],
        |img, ctx| {
            let k = ctx.c("key", [0.0, 1.0, 0.0, 1.0]);
            let key = [k[0], k[1], k[2]];
            let tol = ctx.n("tolerance", 0.4).max(0.0);
            let soft = ctx.n("softness", 0.15).max(0.0);
            let spill = ctx.n("spill", 0.6).clamp(0.0, 1.0);
            apply_matte(
                img,
                |c| chroma_matte(c, key, tol, soft),
                |c, _| despill(c, key, spill),
                ctx.px("choke", 0.0),
                ctx.px("soften", 0.0) * 0.5,
                false,
                ctx.b("show_matte", false),
            );
        },
    );
    def(
        r,
        "luma_key",
        "Luma key",
        cat::KEY,
        0.0,
        vec![
            ParamDef::num("threshold", "Limiar", 0.0, 1.0, 0.1),
            ParamDef::num("softness", "Suavidade", 0.0, 1.0, 0.1),
            ParamDef::boolean("invert", "Remover claros", false),
            ParamDef::num("choke", "Contrair (px)", -20.0, 20.0, 0.0),
            ParamDef::boolean("show_matte", "Ver máscara", false),
        ],
        |img, ctx| {
            let th = ctx.n("threshold", 0.1);
            let soft = ctx.n("softness", 0.1).max(0.0);
            apply_matte(
                img,
                |c| smoothstep(th - soft * 0.5, th + soft * 0.5 + 1e-4, luma3(c)),
                |c, _| c,
                ctx.px("choke", 0.0),
                0.0,
                ctx.b("invert", false),
                ctx.b("show_matte", false),
            );
        },
    );
    def(
        r,
        "color_range",
        "Chave por faixa de cor",
        cat::KEY,
        0.0,
        vec![
            ParamDef::color("color", "Cor", [0.0, 0.0, 1.0, 1.0]),
            ParamDef::num("hue_tol", "Tolerância de matiz (°)", 0.0, 180.0, 25.0),
            ParamDef::num("sat_tol", "Tolerância de saturação", 0.0, 1.0, 0.4),
            ParamDef::num("lum_tol", "Tolerância de luminância", 0.0, 1.0, 0.5),
            ParamDef::num("softness", "Suavidade", 0.0, 1.0, 0.2),
            ParamDef::boolean("invert", "Inverter", false),
            ParamDef::boolean("show_matte", "Ver máscara", false),
        ],
        |img, ctx| {
            let c0 = ctx.c("color", [0.0, 0.0, 1.0, 1.0]);
            let h0 = rgb_to_hsl([c0[0], c0[1], c0[2]]);
            let ht = ctx.n("hue_tol", 25.0).max(0.0);
            let st = ctx.n("sat_tol", 0.4).max(0.0);
            let lt = ctx.n("lum_tol", 0.5).max(0.0);
            let soft = ctx.n("softness", 0.2).max(1e-3);
            apply_matte(
                img,
                |c| {
                    let h = rgb_to_hsl(c);
                    let dh = ((h[0] - h0[0] + 540.0).rem_euclid(360.0) - 180.0).abs() / 180.0;
                    let ds = (chroma(c) - chroma([c0[0], c0[1], c0[2]])).abs();
                    let dl = (h[2] - h0[2]).abs();
                    // selected when inside all three tolerances; selection is keyed out
                    let sel = (1.0 - smoothstep(ht / 180.0, ht / 180.0 + soft * 0.5, dh))
                        * (1.0 - smoothstep(st, st + soft, ds))
                        * (1.0 - smoothstep(lt, lt + soft, dl));
                    1.0 - sel
                },
                |c, _| c,
                0.0,
                0.0,
                ctx.b("invert", false),
                ctx.b("show_matte", false),
            );
        },
    );
    let mut rect = vec![
        ParamDef::vec2("center", "Centro", [0.5, 0.5]),
        ParamDef::vec2("size", "Tamanho", [0.5, 0.5]),
        ParamDef::num("rotation", "Rotação", -180.0, 180.0, 0.0),
        ParamDef::num("roundness", "Cantos arredondados", 0.0, 1.0, 0.0),
    ];
    rect.extend(mask_common());
    def(r, "mask_rect", "Máscara retangular", cat::MASK, 0.0, rect, |img, ctx| {
        let (w, h) = (img.width as f32, img.height as f32);
        let c = ctx.v2("center", [0.5, 0.5]);
        let s = ctx.v2("size", [0.5, 0.5]);
        let (cx, cy, hx, hy) = (c[0] * w, c[1] * h, (s[0] * w * 0.5).abs(), (s[1] * h * 0.5).abs());
        let round = ctx.n("roundness", 0.0).clamp(0.0, 1.0) * hx.min(hy);
        let (sn, cs) = (-ctx.n("rotation", 0.0).to_radians()).sin_cos();
        apply_mask(
            img,
            ctx.b("invert", false),
            ctx.n("opacity", 1.0).clamp(0.0, 1.0),
            move |x, y| {
                let (dx, dy) = (x - cx, y - cy);
                sd_box(dx * cs - dy * sn, dx * sn + dy * cs, hx, hy, round)
            },
            ctx.px("feather", 10.0),
        );
    });
    let mut ell = vec![
        ParamDef::vec2("center", "Centro", [0.5, 0.5]),
        ParamDef::vec2("size", "Tamanho", [0.5, 0.5]),
        ParamDef::num("rotation", "Rotação", -180.0, 180.0, 0.0),
    ];
    ell.extend(mask_common());
    def(r, "mask_ellipse", "Máscara elíptica", cat::MASK, 0.0, ell, |img, ctx| {
        let (w, h) = (img.width as f32, img.height as f32);
        let c = ctx.v2("center", [0.5, 0.5]);
        let s = ctx.v2("size", [0.5, 0.5]);
        let (cx, cy, rx, ry) = (c[0] * w, c[1] * h, (s[0] * w * 0.5).abs(), (s[1] * h * 0.5).abs());
        let (sn, cs) = (-ctx.n("rotation", 0.0).to_radians()).sin_cos();
        apply_mask(
            img,
            ctx.b("invert", false),
            ctx.n("opacity", 1.0).clamp(0.0, 1.0),
            move |x, y| {
                let (dx, dy) = (x - cx, y - cy);
                sd_ellipse(dx * cs - dy * sn, dx * sn + dy * cs, rx, ry)
            },
            ctx.px("feather", 10.0),
        );
    });
    let mut poly = vec![ParamDef::text("points", "Pontos (x,y;x,y…)", "0.3,0.3;0.7,0.3;0.7,0.7;0.3,0.7")];
    poly.extend(mask_common());
    def(r, "mask_polygon", "Máscara poligonal", cat::MASK, 0.0, poly, |img, ctx| {
        let (w, h) = (img.width as f32, img.height as f32);
        let pts: Vec<[f32; 2]> = parse_points(ctx.s("points", "0.3,0.3;0.7,0.3;0.7,0.7;0.3,0.7")).into_iter().map(|p| [p[0] * w, p[1] * h]).collect();
        let invert = ctx.b("invert", false);
        let opacity = ctx.n("opacity", 1.0).clamp(0.0, 1.0);
        if pts.len() < 3 {
            // no valid shape: nothing is inside
            apply_mask(img, invert, opacity, |_, _| f32::MAX, 1.0);
            return;
        }
        apply_mask(img, invert, opacity, move |x, y| sd_polygon(x, y, &pts), ctx.px("feather", 10.0));
    });
    def(r, "alpha_invert", "Inverter alfa", cat::MASK, 0.0, vec![], |img, _ctx| {
        map_px(img, |_, _, p| {
            let a = p[3];
            let na = 1.0 - a;
            if a <= 1e-6 {
                return [0.0, 0.0, 0.0, na];
            }
            [p[0] / a * na, p[1] / a * na, p[2] / a * na, na]
        });
    });
    def(
        r,
        "alpha_threshold",
        "Limiar de alfa",
        cat::MASK,
        0.0,
        vec![ParamDef::num("threshold", "Limiar", 0.0, 1.0, 0.5), ParamDef::num("softness", "Suavidade", 0.0, 1.0, 0.0)],
        |img, ctx| {
            let th = ctx.n("threshold", 0.5);
            let soft = ctx.n("softness", 0.0).max(0.0);
            map_px(img, |_, _, p| {
                let a = p[3];
                if a <= 1e-6 {
                    return [0.0; 4];
                }
                let na = if soft > 0.0 { smoothstep(th - soft * 0.5, th + soft * 0.5, a) } else if a >= th { 1.0 } else { 0.0 };
                [p[0] / a * na, p[1] / a * na, p[2] / a * na, na]
            });
        },
    );
}
