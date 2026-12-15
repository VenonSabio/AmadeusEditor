//! Blur family: separable gaussian (true kernel for small sigma, 3x running
//! box for large), box, directional (motion), zoom, spin, sharpen, tilt-shift.

use rayon::prelude::*;

use super::{cat, def, for_rows, sample_edge, smoothstep, Ctx, Edge};
use crate::image::Image;
use crate::registry::{ParamDef, Registry};

// ------------------------------------------------------------ primitives

fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    // out has width h, height w
    out.par_chunks_exact_mut(h * 4).enumerate().for_each(|(x, row)| {
        for y in 0..h {
            let s = (y * w + x) * 4;
            row[y * 4..y * 4 + 4].copy_from_slice(&src[s..s + 4]);
        }
    });
    out
}

fn pass_rows(data: &mut [f32], w: usize, f: impl Fn(&[f32], &mut [f32]) + Sync + Send) {
    data.par_chunks_exact_mut(w * 4).for_each_init(
        || vec![0.0f32; w * 4],
        |tmp, row| {
            tmp.copy_from_slice(row);
            f(tmp, row);
        },
    );
}

fn gauss_kernel(sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil().max(1.0) as i32;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k
}

fn row_kernel(src: &[f32], dst: &mut [f32], k: &[f32]) {
    let w = src.len() / 4;
    let r = (k.len() / 2) as i64;
    for x in 0..w as i64 {
        let mut acc = [0.0f32; 4];
        if x - r >= 0 && x + r < w as i64 {
            let base = ((x - r) * 4) as usize;
            for (j, &kw) in k.iter().enumerate() {
                let i = base + j * 4;
                acc[0] += src[i] * kw;
                acc[1] += src[i + 1] * kw;
                acc[2] += src[i + 2] * kw;
                acc[3] += src[i + 3] * kw;
            }
        } else {
            for (j, &kw) in k.iter().enumerate() {
                let i = ((x + j as i64 - r).clamp(0, w as i64 - 1) * 4) as usize;
                acc[0] += src[i] * kw;
                acc[1] += src[i + 1] * kw;
                acc[2] += src[i + 2] * kw;
                acc[3] += src[i + 3] * kw;
            }
        }
        dst[x as usize * 4..x as usize * 4 + 4].copy_from_slice(&acc);
    }
}

/// Running-sum box filter of radius `r` (window 2r+1) with clamped edges.
fn row_box(src: &[f32], dst: &mut [f32], r: usize) {
    let w = src.len() / 4;
    if w == 0 {
        return;
    }
    let ri = r as i64;
    let last = w as i64 - 1;
    let inv = 1.0 / (2 * r + 1) as f32;
    let mut s = [0.0f32; 4];
    for k in -ri..=ri {
        let i = (k.clamp(0, last) * 4) as usize;
        for c in 0..4 {
            s[c] += src[i + c];
        }
    }
    for x in 0..w as i64 {
        let o = x as usize * 4;
        for c in 0..4 {
            dst[o + c] = s[c] * inv;
        }
        let add = ((x + ri + 1).clamp(0, last) * 4) as usize;
        let sub = ((x - ri).clamp(0, last) * 4) as usize;
        for c in 0..4 {
            s[c] += src[add + c] - src[sub + c];
        }
    }
}

/// Box sizes (odd) whose 3-pass convolution approximates a gaussian.
fn boxes_for_gauss(sigma: f32, n: usize) -> Vec<usize> {
    let s2 = sigma * sigma;
    let w_ideal = (12.0 * s2 / n as f32 + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal = (12.0 * s2 - (n as i64 * wl * wl) as f32 - (4 * n as i64 * wl) as f32 - 3.0 * n as f32) / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round() as i64;
    (0..n as i64).map(|i| if i < m { wl as usize } else { wu as usize }).collect()
}

fn blur_rows_gauss(data: &mut [f32], w: usize, sigma: f32) {
    if sigma < 0.2 {
        return;
    }
    if sigma <= 6.0 {
        let k = gauss_kernel(sigma);
        pass_rows(data, w, |s, d| row_kernel(s, d, &k));
    } else {
        let boxes = boxes_for_gauss(sigma, 3);
        pass_rows(data, w, |s, d| {
            let mut a = s.to_vec();
            for (i, b) in boxes.iter().enumerate() {
                let r = (b - 1) / 2;
                if i % 2 == 0 {
                    row_box(&a, d, r);
                } else {
                    row_box(d, &mut a, r);
                }
            }
            // 3 passes: last write went to `d` (i = 2)
            if boxes.len() % 2 == 0 {
                d.copy_from_slice(&a);
            }
        });
    }
}

/// Gaussian blur with independent horizontal/vertical sigma (pixels).
pub fn gaussian_blur_xy(img: &mut Image, sigma_x: f32, sigma_y: f32) {
    if img.is_empty() {
        return;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    blur_rows_gauss(&mut img.data, w, sigma_x);
    if sigma_y >= 0.2 {
        let mut t = transpose(&img.data, w, h);
        blur_rows_gauss(&mut t, h, sigma_y);
        img.data = transpose(&t, h, w);
    }
}

/// Isotropic gaussian blur (sigma in pixels).
pub fn gaussian_blur(img: &mut Image, sigma: f32) {
    gaussian_blur_xy(img, sigma, sigma);
}

/// Box blur with radius in pixels, repeated `iterations` times (3 ≈ gaussian).
pub fn box_blur(img: &mut Image, rx: usize, ry: usize, iterations: usize) {
    if img.is_empty() {
        return;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    for _ in 0..iterations.max(1) {
        if rx > 0 {
            pass_rows(&mut img.data, w, |s, d| row_box(s, d, rx));
        }
    }
    if ry > 0 {
        let mut t = transpose(&img.data, w, h);
        for _ in 0..iterations.max(1) {
            pass_rows(&mut t, h, |s, d| row_box(s, d, ry));
        }
        img.data = transpose(&t, h, w);
    }
}

fn line_pass(img: &mut Image, dx: f32, dy: f32, len: f32, n: usize) {
    let src = img.clone();
    let n = n.max(2);
    for_rows(img, |y, row| {
        let fy = y as f32 + 0.5;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 + 0.5;
            let mut acc = [0.0f32; 4];
            for i in 0..n {
                let o = (i as f32 / (n - 1) as f32 - 0.5) * len;
                let s = sample_edge(&src, fx + dx * o, fy + dy * o, Edge::Clamp);
                for c in 0..4 {
                    acc[c] += s[c];
                }
            }
            let inv = 1.0 / n as f32;
            for c in 0..4 {
                p[c] = acc[c] * inv;
            }
        }
    });
}

/// Linear motion blur of `length` pixels along `angle_deg` (centred).
/// Long blurs use two passes (fine box then comb) so samples stay ~1 px apart.
pub fn directional_blur(img: &mut Image, length: f32, angle_deg: f32) {
    if img.is_empty() || length < 0.5 {
        return;
    }
    let a = angle_deg.to_radians();
    let (dx, dy) = (a.cos(), a.sin());
    if length <= 48.0 {
        line_pass(img, dx, dy, length, length.ceil() as usize + 1);
    } else {
        let n2 = (length / 32.0).ceil().max(2.0);
        let seg = length / n2;
        line_pass(img, dx, dy, seg, seg.ceil() as usize + 1);
        line_pass(img, dx, dy, length - seg, n2 as usize);
    }
}

fn zoom_pass(img: &mut Image, cx: f32, cy: f32, amount: f32, max_n: usize) {
    let src = img.clone();
    for_rows(img, |y, row| {
        let fy = y as f32 + 0.5;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 + 0.5;
            let (vx, vy) = (fx - cx, fy - cy);
            let dist = (vx * vx + vy * vy).sqrt();
            let n = ((dist * amount).ceil() as usize + 1).clamp(2, max_n);
            let mut acc = [0.0f32; 4];
            for i in 0..n {
                let s = 1.0 - amount * i as f32 / (n - 1) as f32;
                let v = sample_edge(&src, cx + vx * s, cy + vy * s, Edge::Clamp);
                for c in 0..4 {
                    acc[c] += v[c];
                }
            }
            let inv = 1.0 / n as f32;
            for c in 0..4 {
                p[c] = acc[c] * inv;
            }
        }
    });
}

/// Zoom (radial) blur toward a centre (pixels); amount 0..1 = fraction of the radius.
pub fn zoom_blur(img: &mut Image, cx: f32, cy: f32, amount: f32) {
    if amount <= 0.0005 {
        return;
    }
    let amount = amount.min(0.95);
    // two passes with square-rooted amounts approximate one long ray with fewer samples
    let a1 = 1.0 - (1.0 - amount).sqrt();
    zoom_pass(img, cx, cy, a1, 32);
    zoom_pass(img, cx, cy, a1, 32);
}

/// Rotational blur around a centre, total angle in degrees.
pub fn spin_blur(img: &mut Image, cx: f32, cy: f32, angle_deg: f32) {
    let total = angle_deg.to_radians();
    if total.abs() < 1e-4 {
        return;
    }
    let src = img.clone();
    for_rows(img, |y, row| {
        let fy = y as f32 + 0.5;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 + 0.5;
            let (vx, vy) = (fx - cx, fy - cy);
            let dist = (vx * vx + vy * vy).sqrt();
            let n = ((dist * total.abs()).ceil() as usize + 1).clamp(2, 64);
            let mut acc = [0.0f32; 4];
            for i in 0..n {
                let a = (i as f32 / (n - 1) as f32 - 0.5) * total;
                let (s, c) = a.sin_cos();
                let v = sample_edge(&src, cx + vx * c - vy * s, cy + vx * s + vy * c, Edge::Clamp);
                for k in 0..4 {
                    acc[k] += v[k];
                }
            }
            let inv = 1.0 / n as f32;
            for k in 0..4 {
                p[k] = acc[k] * inv;
            }
        }
    });
}

/// Unsharp mask: original + amount * (original - blurred), ignoring
/// differences below `threshold` (0..1).
pub fn unsharp(img: &mut Image, sigma: f32, amount: f32, threshold: f32) {
    if amount.abs() < 1e-5 || sigma < 0.2 {
        return;
    }
    let mut b = img.clone();
    gaussian_blur(&mut b, sigma);
    img.data.par_chunks_exact_mut(4).zip(b.data.par_chunks_exact(4)).for_each(|(p, q)| {
        for c in 0..3 {
            let d = p[c] - q[c];
            let k = if threshold > 0.0 { smoothstep(threshold * 0.5, threshold, d.abs()) } else { 1.0 };
            p[c] += d * amount * k;
        }
    });
}

// ------------------------------------------------------------ registration

pub(super) fn register(r: &mut Registry) {
    def(
        r,
        "gaussian_blur",
        "Desfoque gaussiano",
        cat::BLUR,
        60.0,
        vec![
            ParamDef::num("radius", "Raio", 0.0, 250.0, 10.0),
            ParamDef::choice("direction", "Direção", &[("both", "Ambas"), ("horizontal", "Horizontal"), ("vertical", "Vertical")], "both"),
        ],
        |img, ctx| {
            let s = ctx.px("radius", 10.0).max(0.0) * 0.5;
            match ctx.s("direction", "both") {
                "horizontal" => gaussian_blur_xy(img, s, 0.0),
                "vertical" => gaussian_blur_xy(img, 0.0, s),
                _ => gaussian_blur(img, s),
            }
        },
    );
    def(
        r,
        "box_blur",
        "Desfoque de caixa",
        cat::BLUR,
        40.0,
        vec![ParamDef::num("radius", "Raio", 0.0, 200.0, 8.0), ParamDef::num("iterations", "Iterações", 1.0, 5.0, 1.0)],
        |img, ctx| {
            let r = ctx.px("radius", 8.0).max(0.0).round() as usize;
            let it = ctx.n("iterations", 1.0).round().clamp(1.0, 5.0) as usize;
            box_blur(img, r, r, it);
        },
    );
    def(
        r,
        "directional_blur",
        "Desfoque de movimento",
        cat::BLUR,
        40.0,
        vec![ParamDef::num("length", "Comprimento", 0.0, 500.0, 20.0), ParamDef::num("angle", "Ângulo", -180.0, 180.0, 0.0)],
        |img, ctx| directional_blur(img, ctx.px("length", 20.0).max(0.0), ctx.n("angle", 0.0)),
    );
    let zoom_params = || {
        vec![
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 0.15),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
        ]
    };
    def(r, "zoom_blur", "Desfoque de zoom", cat::BLUR, 0.0, zoom_params(), |img, ctx| {
        let c = ctx.v2("center", [0.5, 0.5]);
        zoom_blur(img, c[0] * img.width as f32, c[1] * img.height as f32, ctx.n("amount", 0.15).clamp(0.0, 1.0));
    });
    def(
        r,
        "radial_blur",
        "Desfoque radial",
        cat::BLUR,
        0.0,
        vec![
            ParamDef::choice("type", "Tipo", &[("zoom", "Zoom"), ("spin", "Giro")], "zoom"),
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 0.15),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
        ],
        |img, ctx| {
            let c = ctx.v2("center", [0.5, 0.5]);
            let (cx, cy) = (c[0] * img.width as f32, c[1] * img.height as f32);
            let a = ctx.n("amount", 0.15).clamp(0.0, 1.0);
            if ctx.s("type", "zoom") == "spin" {
                spin_blur(img, cx, cy, a * 60.0);
            } else {
                zoom_blur(img, cx, cy, a);
            }
        },
    );
    def(
        r,
        "spin_blur",
        "Desfoque giratório",
        cat::BLUR,
        0.0,
        vec![ParamDef::num("angle", "Ângulo", 0.0, 90.0, 8.0), ParamDef::vec2("center", "Centro", [0.5, 0.5])],
        |img, ctx| {
            let c = ctx.v2("center", [0.5, 0.5]);
            spin_blur(img, c[0] * img.width as f32, c[1] * img.height as f32, ctx.n("angle", 8.0));
        },
    );
    def(
        r,
        "sharpen",
        "Nitidez",
        cat::BLUR,
        0.0,
        vec![ParamDef::num("amount", "Intensidade", 0.0, 3.0, 0.5), ParamDef::num("radius", "Raio", 0.5, 10.0, 1.0)],
        |img, ctx| unsharp(img, ctx.px("radius", 1.0).max(0.3), ctx.n("amount", 0.5), 0.0),
    );
    def(
        r,
        "unsharp_mask",
        "Máscara de nitidez",
        cat::BLUR,
        0.0,
        vec![
            ParamDef::num("amount", "Intensidade", 0.0, 5.0, 1.0),
            ParamDef::num("radius", "Raio", 0.5, 50.0, 3.0),
            ParamDef::num("threshold", "Limiar", 0.0, 0.5, 0.0),
        ],
        |img, ctx| unsharp(img, ctx.px("radius", 3.0).max(0.3), ctx.n("amount", 1.0), ctx.n("threshold", 0.0)),
    );
    def(
        r,
        "tilt_shift",
        "Tilt-shift (miniatura)",
        cat::BLUR,
        0.0,
        vec![
            ParamDef::num("focus", "Posição do foco", 0.0, 1.0, 0.5),
            ParamDef::num("width", "Largura do foco", 0.0, 1.0, 0.2),
            ParamDef::num("falloff", "Transição", 0.01, 1.0, 0.25),
            ParamDef::num("radius", "Desfoque", 0.0, 100.0, 16.0),
            ParamDef::num("angle", "Ângulo", -90.0, 90.0, 0.0),
        ],
        |img, ctx| {
            let focus = ctx.n("focus", 0.5);
            let width = ctx.n("width", 0.2).max(0.0);
            let fall = ctx.n("falloff", 0.25).max(0.001);
            let sigma = ctx.px("radius", 16.0).max(0.0) * 0.5;
            let ang = ctx.n("angle", 0.0).to_radians();
            let (sn, cs) = ang.sin_cos();
            // two blur levels blended by distance from the focus band
            let mut mid = img.clone();
            gaussian_blur(&mut mid, sigma * 0.45);
            let mut far = img.clone();
            gaussian_blur(&mut far, sigma);
            let (w, h) = (img.width as f32, img.height as f32);
            let wi = img.width as usize;
            img.data.par_chunks_exact_mut(wi * 4).enumerate().for_each(|(y, row)| {
                for x in 0..wi {
                    let nx = (x as f32 + 0.5) / w - 0.5;
                    let ny = (y as f32 + 0.5) / h - (focus);
                    // distance across the (rotated) focus band
                    let d = (-nx * sn + ny * cs).abs();
                    let m = smoothstep(width * 0.5, width * 0.5 + fall, d);
                    let i = (y * wi + x) * 4;
                    for c in 0..4 {
                        let a = row[x * 4 + c];
                        let b = mid.data[i + c];
                        let f = far.data[i + c];
                        row[x * 4 + c] = if m < 0.5 { a + (b - a) * (m * 2.0) } else { b + (f - b) * (m * 2.0 - 1.0) };
                    }
                }
            });
        },
    );
}
