//! Light and stylize effects: glow, bloom, VHS, grain, glitch, RGB split,
//! chromatic aberration, light leaks, vignette, noise, pixelate, posterize,
//! halftone, edges, emboss, mirror, kaleidoscope, letterbox, film look.

use rayon::prelude::*;

use super::blur::gaussian_blur;
use super::{cat, def, for_rows, map_px, map_straight, mix, noise2, rand01, sample_edge, smoothstep, warp, Ctx, Edge};
use crate::color::{luma3, saturate, CurveLut};
use crate::image::{luma, premul, Image};
use crate::registry::{ParamDef, Registry};

const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// Bright-pass copy of `img` (premultiplied), smooth threshold on luma.
fn bright_pass(img: &Image, threshold: f32, soft: f32) -> Image {
    let mut g = img.clone();
    g.data.par_chunks_exact_mut(4).for_each(|p| {
        let a = p[3];
        if a <= 1e-6 {
            return;
        }
        let l = luma(p[0] / a, p[1] / a, p[2] / a);
        let f = smoothstep(threshold - soft, threshold + soft, l);
        for v in p.iter_mut() {
            *v *= f;
        }
    });
    g
}

/// Screen-like additive composite of a premultiplied glow layer.
fn add_glow(img: &mut Image, g: &Image, tint: [f32; 4], k: f32) {
    img.data.par_chunks_exact_mut(4).zip(g.data.par_chunks_exact(4)).for_each(|(p, q)| {
        let ga = (q[3] * k).min(1.0);
        let a = 1.0 - (1.0 - p[3]) * (1.0 - ga);
        for c in 0..3 {
            let add = q[c] * tint[c] * k;
            // screen in premultiplied space: p + add - p*add (bounded by alpha)
            p[c] = (p[c] + add - p[c] * add.min(1.0)).min(a);
        }
        p[3] = a;
    });
}

fn shift_channels(src: &Image, img: &mut Image, f: impl Fn(f32, f32, usize) -> (f32, f32) + Sync + Send, edge: Edge) {
    for_rows(img, |y, row| {
        let fy = y as f32 + 0.5;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 + 0.5;
            let mut a: f32 = 0.0;
            for c in 0..3 {
                let (sx, sy) = f(fx, fy, c);
                let s = sample_edge(src, sx, sy, edge);
                p[c] = s[c];
                a = a.max(s[3]);
            }
            p[3] = a;
        }
    });
}

pub(super) fn register(r: &mut Registry) {
    // ---------------------------------------------------------------- light
    def(
        r,
        "glow",
        "Brilho (glow)",
        cat::LIGHT,
        80.0,
        vec![
            ParamDef::num("threshold", "Limiar", 0.0, 1.0, 0.6),
            ParamDef::num("radius", "Raio", 0.0, 200.0, 20.0),
            ParamDef::num("intensity", "Intensidade", 0.0, 4.0, 1.0),
            ParamDef::color("color", "Cor", WHITE),
        ],
        |img, ctx| {
            let th = ctx.n("threshold", 0.6);
            let mut g = bright_pass(img, th, 0.1);
            gaussian_blur(&mut g, ctx.px("radius", 20.0).max(0.0) * 0.5);
            add_glow(img, &g, ctx.c("color", WHITE), ctx.n("intensity", 1.0).max(0.0));
        },
    );
    def(
        r,
        "bloom",
        "Bloom",
        cat::LIGHT,
        120.0,
        vec![
            ParamDef::num("threshold", "Limiar", 0.0, 1.0, 0.7),
            ParamDef::num("radius", "Raio", 1.0, 300.0, 40.0),
            ParamDef::num("intensity", "Intensidade", 0.0, 4.0, 0.8),
            ParamDef::color("color", "Cor", WHITE),
        ],
        |img, ctx| {
            let th = ctx.n("threshold", 0.7);
            let rad = ctx.px("radius", 40.0).max(0.0) * 0.5;
            let bp = bright_pass(img, th, 0.15);
            // three octaves summed for a natural falloff
            let mut acc = Image::new(img.width, img.height);
            for (s, w) in [(0.15f32, 0.5f32), (0.4, 0.3), (1.0, 0.2)] {
                let mut g = bp.clone();
                gaussian_blur(&mut g, rad * s);
                acc.data.par_iter_mut().zip(g.data.par_iter()).for_each(|(a, b)| *a += b * w);
            }
            add_glow(img, &acc, ctx.c("color", WHITE), ctx.n("intensity", 0.8).max(0.0) * 1.5);
        },
    );
    def(
        r,
        "light_leaks",
        "Vazamento de luz",
        cat::LIGHT,
        0.0,
        vec![
            ParamDef::num("intensity", "Intensidade", 0.0, 1.0, 0.5),
            ParamDef::num("speed", "Velocidade", 0.0, 3.0, 0.4),
            ParamDef::num("size", "Tamanho", 0.1, 2.0, 0.7),
            ParamDef::color("color1", "Cor 1", [1.0, 0.45, 0.1, 1.0]),
            ParamDef::color("color2", "Cor 2", [1.0, 0.15, 0.35, 1.0]),
        ],
        |img, ctx| {
            let k = ctx.n("intensity", 0.5).clamp(0.0, 1.0);
            let sp = ctx.n("speed", 0.4) as f64;
            let size = ctx.n("size", 0.7).max(0.05);
            let c1 = ctx.c("color1", [1.0, 0.45, 0.1, 1.0]);
            let c2 = ctx.c("color2", [1.0, 0.15, 0.35, 1.0]);
            let seed = ctx.seed;
            let t = ctx.time * sp;
            // four drifting blobs along the frame edges
            let blobs: Vec<([f32; 2], f32, [f32; 3], f32)> = (0..4)
                .map(|i| {
                    let bx = super::fbm1(seed ^ (i * 31 + 1), t * 0.5 + i as f64 * 7.0) * 0.6 + if i % 2 == 0 { 0.05 } else { 0.95 };
                    let by = super::fbm1(seed ^ (i * 31 + 2), t * 0.4 + i as f64 * 3.0) * 0.6 + 0.5;
                    let pulse = 0.65 + 0.35 * super::fbm1(seed ^ (i * 31 + 3), t * 0.8);
                    let c = if i % 2 == 0 { c1 } else { c2 };
                    ([bx, by], size * (0.6 + 0.25 * i as f32 * 0.5), [c[0], c[1], c[2]], pulse)
                })
                .collect();
            let (w, h) = (img.width as f32, img.height as f32);
            let asp = w / h;
            map_px(img, |x, y, p| {
                if p[3] <= 0.0 {
                    return p;
                }
                let u = (x as f32 + 0.5) / w;
                let v = (y as f32 + 0.5) / h;
                let mut l = [0.0f32; 3];
                for (c, rad, col, pulse) in &blobs {
                    let dx = (u - c[0]) * asp;
                    let dy = v - c[1];
                    let d2 = (dx * dx + dy * dy) / (rad * rad);
                    let f = (-d2 * 2.5).exp() * pulse;
                    for k in 0..3 {
                        l[k] = 1.0 - (1.0 - l[k]) * (1.0 - col[k] * f);
                    }
                }
                let a = p[3];
                // screen in premultiplied space keeps alpha
                [p[0] + (a - p[0]) * l[0] * k, p[1] + (a - p[1]) * l[1] * k, p[2] + (a - p[2]) * l[2] * k, a]
            });
        },
    );
    def(
        r,
        "vignette",
        "Vinheta",
        cat::LIGHT,
        0.0,
        vec![
            ParamDef::num("amount", "Intensidade", -1.0, 1.0, 0.4),
            ParamDef::num("size", "Tamanho", 0.0, 1.5, 0.6),
            ParamDef::num("feather", "Suavidade", 0.01, 1.0, 0.5),
            ParamDef::num("roundness", "Arredondamento", 0.0, 1.0, 0.5),
            ParamDef::color("color", "Cor", [0.0, 0.0, 0.0, 1.0]),
        ],
        |img, ctx| {
            let amount = ctx.n("amount", 0.4).clamp(-1.0, 1.0);
            let size = ctx.n("size", 0.6).max(0.0);
            let feather = ctx.n("feather", 0.5).max(0.01);
            let round = ctx.n("roundness", 0.5).clamp(0.0, 1.0);
            let col = ctx.c("color", [0.0, 0.0, 0.0, 1.0]);
            let target = if amount >= 0.0 { [col[0], col[1], col[2]] } else { [1.0, 1.0, 1.0] };
            let k = amount.abs();
            let (w, h) = (img.width as f32, img.height as f32);
            let asp = mix(1.0, w / h, round);
            map_px(img, |x, y, p| {
                let u = ((x as f32 + 0.5) / w - 0.5) * 2.0;
                let v = ((y as f32 + 0.5) / h - 0.5) * 2.0;
                let d = ((u * asp).powi(2) + v.powi(2)).sqrt() / mix(1.0, asp, 0.5).max(1e-3) * 0.85;
                let m = smoothstep(size, size + feather, d) * k;
                let a = p[3];
                [p[0] + (target[0] * a - p[0]) * m, p[1] + (target[1] * a - p[1]) * m, p[2] + (target[2] * a - p[2]) * m, a]
            });
        },
    );

    // -------------------------------------------------------------- stylize
    def(
        r,
        "vhs",
        "VHS",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("intensity", "Intensidade", 0.0, 1.0, 0.6),
            ParamDef::num("scanlines", "Linhas", 0.0, 1.0, 0.35),
            ParamDef::num("bleed", "Sangramento de cor", 0.0, 20.0, 4.0),
            ParamDef::num("tracking", "Ruído de tracking", 0.0, 1.0, 0.4),
            ParamDef::num("noise", "Ruído", 0.0, 1.0, 0.15),
        ],
        |img, ctx| {
            let k = ctx.n("intensity", 0.6).clamp(0.0, 1.0);
            let scan = ctx.n("scanlines", 0.35).clamp(0.0, 1.0);
            let bleed = ctx.px("bleed", 4.0).max(0.0);
            let track = ctx.n("tracking", 0.4).clamp(0.0, 1.0) * k;
            let noise = ctx.n("noise", 0.15).clamp(0.0, 1.0) * k;
            let frame = ctx.frame();
            let seed = ctx.seed;
            let (w, h) = (img.width as f32, img.height as f32);
            let src = img.clone();
            // rolling tracking band position (moves down the frame)
            let band_y = ((ctx.time * 0.15 + rand01(seed, 9, 0, 0) as f64).fract() as f32) * (h * 1.3) - h * 0.15;
            let band_h = h * 0.06;
            let jitter_amp = w * 0.004 * k;
            let bleed_n = (bleed.ceil() as i32).max(1);
            for_rows(img, |y, row| {
                let fy = y as f32 + 0.5;
                let line_noise = rand01(seed, frame, y as i64, 1) * 2.0 - 1.0;
                let in_band = 1.0 - smoothstep(0.0, band_h, (fy - band_y).abs());
                let shift = line_noise * jitter_amp + in_band * track * w * 0.03 * (rand01(seed, frame, y as i64 / 3, 2) - 0.3);
                for x in 0..row.len() / 4 {
                    let fx = x as f32 + 0.5 + shift;
                    let s = sample_edge(&src, fx, fy, Edge::Clamp);
                    let a = s[3];
                    if a <= 1e-6 {
                        continue;
                    }
                    // YIQ: luma sharp, chroma smeared to the right
                    let c = [s[0] / a, s[1] / a, s[2] / a];
                    let yy = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    let (mut i_acc, mut q_acc, mut wsum) = (0.0f32, 0.0f32, 0.0f32);
                    if bleed > 0.0 {
                        for j in 0..=bleed_n {
                            let t = sample_edge(&src, fx - j as f32 * bleed / bleed_n as f32 - bleed * 0.3, fy, Edge::Clamp);
                            let ta = t[3].max(1e-6);
                            let tc = [t[0] / ta, t[1] / ta, t[2] / ta];
                            let ww = 1.0 - j as f32 / (bleed_n as f32 + 1.0);
                            i_acc += (0.596 * tc[0] - 0.274 * tc[1] - 0.322 * tc[2]) * ww;
                            q_acc += (0.211 * tc[0] - 0.523 * tc[1] + 0.312 * tc[2]) * ww;
                            wsum += ww;
                        }
                        i_acc /= wsum;
                        q_acc /= wsum;
                    } else {
                        i_acc = 0.596 * c[0] - 0.274 * c[1] - 0.322 * c[2];
                        q_acc = 0.211 * c[0] - 0.523 * c[1] + 0.312 * c[2];
                    }
                    let i0 = 0.596 * c[0] - 0.274 * c[1] - 0.322 * c[2];
                    let q0 = 0.211 * c[0] - 0.523 * c[1] + 0.312 * c[2];
                    let ii = mix(i0, i_acc, k) * (1.0 + 0.15 * k);
                    let qq = mix(q0, q_acc, k) * (1.0 + 0.15 * k);
                    let n = (rand01(seed, frame, y as i64, x as i64) - 0.5) * noise * 0.5 + in_band * track * (rand01(seed, frame + 7, y as i64, x as i64 / 2) - 0.5) * 0.8;
                    let sl = if y % 2 == 1 { 1.0 - scan * 0.5 * k } else { 1.0 };
                    let yv = (yy + n) * sl;
                    let o = [yv + 0.956 * ii + 0.621 * qq, yv - 0.272 * ii - 0.647 * qq, yv - 1.106 * ii + 1.703 * qq];
                    let p = &mut row[x * 4..x * 4 + 4];
                    p[0] = o[0].clamp(0.0, 1.0) * a;
                    p[1] = o[1].clamp(0.0, 1.0) * a;
                    p[2] = o[2].clamp(0.0, 1.0) * a;
                    p[3] = a;
                }
            });
        },
    );
    def(
        r,
        "film_grain",
        "Granulação de filme",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 0.1),
            ParamDef::num("size", "Tamanho do grão", 0.5, 6.0, 1.2),
            ParamDef::boolean("color", "Grão colorido", false),
            ParamDef::boolean("animated", "Animado", true),
        ],
        |img, ctx| {
            let amt = ctx.n("amount", 0.1).max(0.0);
            let size = ctx.px("size", 1.2).max(0.35);
            let colored = ctx.b("color", false);
            let frame = if ctx.b("animated", true) { ctx.frame() } else { 0 };
            let seed = ctx.seed ^ (frame as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            map_straight(img, |x, y, c| {
                let (fx, fy) = (x as f32 / size, y as f32 / size);
                let l = luma3(c).clamp(0.0, 1.0);
                // grain is strongest in the midtones
                let wgt = amt * (0.35 + 2.6 * l * (1.0 - l));
                if colored {
                    let n = [noise2(seed, fx, fy) - 0.5, noise2(seed ^ 1, fx, fy) - 0.5, noise2(seed ^ 2, fx, fy) - 0.5];
                    [c[0] + n[0] * wgt, c[1] + n[1] * wgt, c[2] + n[2] * wgt]
                } else {
                    let n = (noise2(seed, fx, fy) - 0.5) * wgt;
                    [c[0] + n, c[1] + n, c[2] + n]
                }
            });
        },
    );
    def(
        r,
        "noise",
        "Ruído",
        cat::STYLIZE,
        0.0,
        vec![ParamDef::num("amount", "Intensidade", 0.0, 1.0, 0.1), ParamDef::boolean("mono", "Monocromático", true), ParamDef::boolean("animated", "Animado", true)],
        |img, ctx| {
            let amt = ctx.n("amount", 0.1).max(0.0);
            let mono = ctx.b("mono", true);
            let frame = if ctx.b("animated", true) { ctx.frame() } else { 0 };
            let seed = ctx.seed;
            map_straight(img, |x, y, c| {
                let r = rand01(seed, frame, y as i64, x as i64) - 0.5;
                if mono {
                    [c[0] + r * amt, c[1] + r * amt, c[2] + r * amt]
                } else {
                    let g = rand01(seed ^ 1, frame, y as i64, x as i64) - 0.5;
                    let b = rand01(seed ^ 2, frame, y as i64, x as i64) - 0.5;
                    [c[0] + r * amt, c[1] + g * amt, c[2] + b * amt]
                }
            });
        },
    );
    def(
        r,
        "glitch",
        "Glitch",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("intensity", "Intensidade", 0.0, 1.0, 0.5),
            ParamDef::num("rate", "Frequência (por s)", 1.0, 30.0, 12.0),
            ParamDef::num("block", "Tamanho dos blocos", 2.0, 200.0, 24.0),
            ParamDef::num("shift", "Deslocamento RGB", 0.0, 60.0, 8.0),
        ],
        |img, ctx| {
            let k = ctx.n("intensity", 0.5).clamp(0.0, 1.0);
            if k <= 0.0 {
                return;
            }
            let rate = ctx.n("rate", 12.0).max(0.1) as f64;
            let block = ctx.px("block", 24.0).max(1.0);
            let shift = ctx.px("shift", 8.0);
            let step = (ctx.time * rate).floor() as i64;
            let seed = ctx.seed;
            let w = img.width as f32;
            let src = img.clone();
            // whether this step glitches at all (bursty)
            // bursty: on quiet steps only a faint RGB fringe remains
            let burst = rand01(seed, step, 0, 3) < 0.35 + 0.6 * k;
            for_rows(img, |y, row| {
                let by = (y as f32 / block) as i64;
                let r1 = rand01(seed, step, by, 0);
                let active = burst && r1 < k * 0.6;
                let dx = if active { (rand01(seed, step, by, 1) - 0.5) * w * 0.25 * k } else { 0.0 };
                let cs = if active { shift * (1.0 + 2.0 * rand01(seed, step, by, 2)) } else { shift * 0.3 * k };
                let fy = y as f32 + 0.5;
                for x in 0..row.len() / 4 {
                    let fx = x as f32 + 0.5 - dx;
                    let rr = sample_edge(&src, fx + cs, fy, Edge::Clamp);
                    let gg = sample_edge(&src, fx, fy, Edge::Clamp);
                    let bb = sample_edge(&src, fx - cs, fy, Edge::Clamp);
                    let p = &mut row[x * 4..x * 4 + 4];
                    let a = rr[3].max(gg[3]).max(bb[3]);
                    p[0] = rr[0];
                    p[1] = gg[1];
                    p[2] = bb[2];
                    p[3] = a;
                    // occasional colour-inverted blocks
                    if active && rand01(seed, step, by, 5) < 0.15 * k {
                        let bx = (x as f32 / block) as i64;
                        if rand01(seed, step, by, bx + 10) < 0.3 {
                            p[0] = a - p[0];
                            p[1] = a - p[1];
                            p[2] = a - p[2];
                        }
                    }
                }
            });
        },
    );
    def(
        r,
        "rgb_split",
        "Separação RGB",
        cat::STYLIZE,
        20.0,
        vec![ParamDef::num("amount", "Distância", 0.0, 100.0, 6.0), ParamDef::num("angle", "Ângulo", -180.0, 180.0, 0.0)],
        |img, ctx| {
            let d = ctx.px("amount", 6.0);
            let a = ctx.n("angle", 0.0).to_radians();
            let (dx, dy) = (a.cos() * d, a.sin() * d);
            let src = img.clone();
            shift_channels(
                &src,
                img,
                |x, y, c| match c {
                    0 => (x - dx, y - dy),
                    2 => (x + dx, y + dy),
                    _ => (x, y),
                },
                Edge::Transparent,
            );
        },
    );
    def(
        r,
        "chromatic_aberration",
        "Aberração cromática",
        cat::STYLIZE,
        0.0,
        vec![ParamDef::num("amount", "Intensidade", 0.0, 50.0, 3.0), ParamDef::vec2("center", "Centro", [0.5, 0.5])],
        |img, ctx| {
            let amt = ctx.px("amount", 3.0);
            let c = ctx.v2("center", [0.5, 0.5]);
            let (w, h) = (img.width as f32, img.height as f32);
            let (cx, cy) = (c[0] * w, c[1] * h);
            let diag = (w * w + h * h).sqrt() * 0.5;
            let src = img.clone();
            shift_channels(
                &src,
                img,
                |x, y, ch| {
                    let s = match ch {
                        0 => 1.0 + amt / diag,
                        2 => 1.0 - amt / diag,
                        _ => 1.0,
                    };
                    // red scaled out, blue in: inverse map divides
                    (cx + (x - cx) / s, cy + (y - cy) / s)
                },
                Edge::Clamp,
            );
        },
    );
    def(
        r,
        "pixelate",
        "Pixelizar",
        cat::STYLIZE,
        0.0,
        vec![ParamDef::num("size", "Tamanho do bloco", 1.0, 200.0, 16.0)],
        |img, ctx| {
            let b = ctx.px("size", 16.0).round().max(1.0) as usize;
            if b <= 1 {
                return;
            }
            let w = img.width as usize;
            let src = img.data.clone();
            img.data.par_chunks_mut(w * 4 * b).enumerate().for_each(|(by, band)| {
                let y0 = by * b;
                let rows = band.len() / (w * 4);
                let mut bx = 0;
                while bx < w {
                    let x1 = (bx + b).min(w);
                    let mut acc = [0.0f32; 4];
                    for y in y0..y0 + rows {
                        for x in bx..x1 {
                            let i = (y * w + x) * 4;
                            for c in 0..4 {
                                acc[c] += src[i + c];
                            }
                        }
                    }
                    let n = ((x1 - bx) * rows) as f32;
                    for v in &mut acc {
                        *v /= n;
                    }
                    for y in 0..rows {
                        for x in bx..x1 {
                            band[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&acc);
                        }
                    }
                    bx = x1;
                }
            });
        },
    );
    def(
        r,
        "posterize",
        "Posterizar",
        cat::STYLIZE,
        0.0,
        vec![ParamDef::num("levels", "Níveis", 2.0, 32.0, 6.0)],
        |img, ctx| {
            let l = ctx.n("levels", 6.0).round().clamp(2.0, 256.0) - 1.0;
            map_straight(img, |_, _, c| [(c[0] * l).round() / l, (c[1] * l).round() / l, (c[2] * l).round() / l]);
        },
    );
    def(
        r,
        "halftone",
        "Meio-tom (retícula)",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("size", "Tamanho da célula", 2.0, 80.0, 10.0),
            ParamDef::num("angle", "Ângulo", -90.0, 90.0, 45.0),
            ParamDef::boolean("keep_color", "Manter cores", false),
            ParamDef::color("ink", "Tinta", [0.0, 0.0, 0.0, 1.0]),
            ParamDef::color("paper", "Papel", [1.0, 1.0, 1.0, 1.0]),
        ],
        |img, ctx| {
            let cell = ctx.px("size", 10.0).max(1.5);
            let (s, c) = ctx.n("angle", 45.0).to_radians().sin_cos();
            let keep = ctx.b("keep_color", false);
            let ink = ctx.c("ink", [0.0, 0.0, 0.0, 1.0]);
            let paper = ctx.c("paper", [1.0, 1.0, 1.0, 1.0]);
            let src = img.clone();
            map_px(img, |x, y, p| {
                if p[3] <= 1e-6 {
                    return p;
                }
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                // rotate into the screen grid
                let u = (fx * c + fy * s) / cell;
                let v = (-fx * s + fy * c) / cell;
                let (cu, cv) = (u.floor() + 0.5, v.floor() + 0.5);
                // cell centre back in image space
                let (ix, iy) = ((cu * c - cv * s) * cell, (cu * s + cv * c) * cell);
                let sp = sample_edge(&src, ix, iy, Edge::Clamp);
                let sa = sp[3].max(1e-6);
                let sc = [sp[0] / sa, sp[1] / sa, sp[2] / sa];
                let dark = 1.0 - luma3(sc).clamp(0.0, 1.0);
                let radius = dark.sqrt() * 0.70711;
                let d = ((u - cu).powi(2) + (v - cv).powi(2)).sqrt();
                let aa = 1.0 / cell;
                let m = 1.0 - smoothstep(radius - aa, radius + aa, d);
                let a = p[3];
                let ic = if keep { [sc[0] * 0.6, sc[1] * 0.6, sc[2] * 0.6] } else { [ink[0], ink[1], ink[2]] };
                let pc = if keep { [1.0, 1.0, 1.0] } else { [paper[0], paper[1], paper[2]] };
                [mix(pc[0], ic[0], m) * a, mix(pc[1], ic[1], m) * a, mix(pc[2], ic[2], m) * a, a]
            });
        },
    );
    def(
        r,
        "edge_detect",
        "Detectar bordas",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("strength", "Intensidade", 0.0, 5.0, 1.5),
            ParamDef::boolean("invert", "Inverter (traço escuro)", false),
            ParamDef::num("mix", "Mistura com original", 0.0, 1.0, 0.0),
        ],
        |img, ctx| {
            let k = ctx.n("strength", 1.5);
            let inv = ctx.b("invert", false);
            let mx = ctx.n("mix", 0.0).clamp(0.0, 1.0);
            let src = img.clone();
            let lum = |x: i64, y: i64| {
                let p = src.fetch(x, y, true);
                luma(p[0], p[1], p[2])
            };
            map_px(img, |x, y, p| {
                let (x, y) = (x as i64, y as i64);
                let gx = -lum(x - 1, y - 1) - 2.0 * lum(x - 1, y) - lum(x - 1, y + 1) + lum(x + 1, y - 1) + 2.0 * lum(x + 1, y) + lum(x + 1, y + 1);
                let gy = -lum(x - 1, y - 1) - 2.0 * lum(x, y - 1) - lum(x + 1, y - 1) + lum(x - 1, y + 1) + 2.0 * lum(x, y + 1) + lum(x + 1, y + 1);
                let e = ((gx * gx + gy * gy).sqrt() * k).clamp(0.0, 1.0);
                let e = if inv { 1.0 - e } else { e };
                let a = p[3];
                [mix(e * a, p[0], mx), mix(e * a, p[1], mx), mix(e * a, p[2], mx), a]
            });
        },
    );
    def(
        r,
        "emboss",
        "Relevo",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("strength", "Intensidade", 0.0, 10.0, 2.0),
            ParamDef::num("angle", "Ângulo da luz", -180.0, 180.0, 135.0),
            ParamDef::num("mix", "Mistura com original", 0.0, 1.0, 0.0),
        ],
        |img, ctx| {
            let k = ctx.n("strength", 2.0);
            let a = ctx.n("angle", 135.0).to_radians();
            let (dx, dy) = (a.cos(), a.sin());
            let mx = ctx.n("mix", 0.0).clamp(0.0, 1.0);
            let src = img.clone();
            map_px(img, |x, y, p| {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let s1 = sample_edge(&src, fx + dx, fy + dy, Edge::Clamp);
                let s0 = sample_edge(&src, fx - dx, fy - dy, Edge::Clamp);
                let e = (0.5 + (luma(s1[0], s1[1], s1[2]) - luma(s0[0], s0[1], s0[2])) * k).clamp(0.0, 1.0);
                let al = p[3];
                [mix(e * al, p[0], mx), mix(e * al, p[1], mx), mix(e * al, p[2], mx), al]
            });
        },
    );
    def(
        r,
        "mirror",
        "Espelhar",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::choice(
                "mode",
                "Modo",
                &[("left", "Esquerda → direita"), ("right", "Direita → esquerda"), ("top", "Cima → baixo"), ("bottom", "Baixo → cima"), ("quad", "Quatro cantos")],
                "left",
            ),
            ParamDef::num("position", "Posição", 0.0, 1.0, 0.5),
        ],
        |img, ctx| {
            let mode = ctx.s("mode", "left").to_string();
            let (w, h) = (img.width as f32, img.height as f32);
            let pos = ctx.n("position", 0.5).clamp(0.0, 1.0);
            let (px, py) = (pos * w, pos * h);
            warp(img, Edge::Clamp, move |x, y| match mode.as_str() {
                "right" => (if x < px { 2.0 * px - x } else { x }, y),
                "top" => (x, if y > py { 2.0 * py - y } else { y }),
                "bottom" => (x, if y < py { 2.0 * py - y } else { y }),
                "quad" => (if x > w * 0.5 { w - x } else { x }, if y > h * 0.5 { h - y } else { y }),
                _ => (if x > px { 2.0 * px - x } else { x }, y),
            });
        },
    );
    def(
        r,
        "kaleidoscope",
        "Caleidoscópio",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("segments", "Segmentos", 2.0, 24.0, 6.0),
            ParamDef::num("angle", "Rotação", -180.0, 180.0, 0.0),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
        ],
        |img, ctx| {
            let n = ctx.n("segments", 6.0).round().max(2.0);
            let rot = ctx.n("angle", 0.0).to_radians();
            let c = ctx.v2("center", [0.5, 0.5]);
            let (cx, cy) = (c[0] * img.width as f32, c[1] * img.height as f32);
            let seg = std::f32::consts::TAU / n;
            warp(img, Edge::Mirror, move |x, y| {
                let (dx, dy) = (x - cx, y - cy);
                let r = (dx * dx + dy * dy).sqrt();
                let mut a = dy.atan2(dx) - rot;
                a = a.rem_euclid(seg);
                if a > seg * 0.5 {
                    a = seg - a;
                }
                let a = a + rot;
                (cx + r * a.cos(), cy + r * a.sin())
            });
        },
    );
    def(
        r,
        "letterbox",
        "Letterbox (barras)",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("aspect", "Proporção", 0.5, 4.0, 2.39),
            ParamDef::color("color", "Cor", [0.0, 0.0, 0.0, 1.0]),
            ParamDef::num("offset", "Deslocamento", -0.5, 0.5, 0.0),
        ],
        |img, ctx| {
            let target = ctx.n("aspect", 2.39).max(0.05);
            let col = premul(ctx.c("color", [0.0, 0.0, 0.0, 1.0]));
            let off = ctx.n("offset", 0.0);
            let (w, h) = (img.width as f32, img.height as f32);
            let cur = w / h;
            // visible window in pixels (fractional edges antialiased)
            let (x0, x1, y0, y1) = if target > cur {
                let vh = w / target;
                let top = (h - vh) * 0.5 + off * (h - vh);
                (0.0, w, top, top + vh)
            } else {
                let vw = h * target;
                let left = (w - vw) * 0.5 + off * (w - vw);
                (left, left + vw, 0.0, h)
            };
            let cover = |a0: f32, a1: f32, p: f32| -> f32 { ((p + 1.0).min(a1) - p.max(a0)).clamp(0.0, 1.0) };
            map_px(img, |x, y, p| {
                let vis = cover(x0, x1, x as f32) * cover(y0, y1, y as f32);
                if vis >= 1.0 {
                    return p;
                }
                let b = 1.0 - vis;
                // bars drawn over the image
                [p[0] * vis + col[0] * b, p[1] * vis + col[1] * b, p[2] * vis + col[2] * b, p[3] * vis + col[3] * b]
            });
        },
    );
    def(
        r,
        "film_look",
        "Look de cinema",
        cat::STYLIZE,
        0.0,
        vec![
            ParamDef::num("strength", "Intensidade", 0.0, 1.0, 0.7),
            ParamDef::num("fade", "Pretos lavados", 0.0, 0.3, 0.06),
            ParamDef::num("split", "Split-tone", 0.0, 1.0, 0.5),
            ParamDef::num("grain", "Granulação", 0.0, 0.5, 0.05),
            ParamDef::num("vignette", "Vinheta", 0.0, 1.0, 0.3),
        ],
        |img, ctx| {
            let k = ctx.n("strength", 0.7).clamp(0.0, 1.0);
            let fade = ctx.n("fade", 0.06).clamp(0.0, 0.5);
            let split = ctx.n("split", 0.5).clamp(0.0, 1.0);
            let grain = ctx.n("grain", 0.05).max(0.0);
            let vig = ctx.n("vignette", 0.3).clamp(0.0, 1.0);
            let curve = CurveLut::from_points(&[[0.0, fade], [0.25, 0.2 + fade * 0.5], [0.75, 0.82], [1.0, 0.97]]);
            let frame = ctx.frame();
            let seed = ctx.seed ^ (frame as u64).wrapping_mul(0xA24B_AED4_963E_E407);
            let size = ctx.scale.max(0.25) * 1.2;
            let (w, h) = (img.width as f32, img.height as f32);
            map_straight(img, |x, y, c| {
                let mut o = [curve.eval(c[0]), curve.eval(c[1]), curve.eval(c[2])];
                let l = luma3(o).clamp(0.0, 1.0);
                // teal shadows, warm highlights
                let sh = (1.0 - l * 2.0).clamp(0.0, 1.0) * split * 0.08;
                let hi = (l * 2.0 - 1.0).clamp(0.0, 1.0) * split * 0.08;
                o = [o[0] - sh + hi, o[1] + sh * 0.3 + hi * 0.3, o[2] + sh - hi];
                o = saturate(o, 0.9);
                let u = (x as f32 + 0.5) / w - 0.5;
                let v = (y as f32 + 0.5) / h - 0.5;
                let vm = 1.0 - smoothstep(0.3, 0.85, (u * u + v * v).sqrt() * 1.3) * vig * 0.6;
                let n = (noise2(seed, x as f32 / size, y as f32 / size) - 0.5) * grain * (0.35 + 2.6 * l * (1.0 - l));
                o = [o[0] * vm + n, o[1] * vm + n, o[2] * vm + n];
                [mix(c[0], o[0], k), mix(c[1], o[1], k), mix(c[2], o[2], k)]
            });
        },
    );
}
