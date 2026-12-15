//! Deterministic procedural particle overlays: snow, dust, sparks, bokeh.
//!
//! Each particle's state is a pure function of (seed, index, time), so any
//! frame renders the same no matter the order frames are requested in.

use super::{cat, def, for_rows, rand01, smoothstep, Ctx};
use crate::registry::{ParamDef, Registry};

#[derive(Clone, Copy)]
struct Sprite {
    x: f32,
    y: f32,
    r: f32,
    col: [f32; 3],
    a: f32,
    /// soft-edge fraction of the radius (1 = gaussian-ish blob)
    soft: f32,
    /// additive (light) or over (matter)
    add: bool,
    /// ring-shaped (bokeh) brightness profile
    ring: bool,
}

#[allow(clippy::too_many_arguments)]
fn build(kind: &str, count: usize, seed: u64, t: f32, w: f32, h: f32, size: f32, speed: f32, wind: f32, col: [f32; 4], opacity: f32) -> Vec<Sprite> {
    let mut v = Vec::with_capacity(count);
    let margin = size * 8.0 + 20.0;
    let (ww, hh) = (w + margin * 2.0, h + margin * 2.0);
    for i in 0..count as i64 {
        let r = |k: i64| rand01(seed, i, k, 0x5157);
        let depth = 0.3 + 0.7 * r(0); // 1 = near
        match kind {
            "dust" => {
                let vx = (r(1) - 0.5) * 20.0 * speed + wind * 30.0;
                let vy = (r(2) - 0.5) * 20.0 * speed;
                let x = (r(3) * ww + vx * t + (t * 0.7 + r(4) * 6.0).sin() * 6.0).rem_euclid(ww) - margin;
                let y = (r(5) * hh + vy * t + (t * 0.5 + r(6) * 6.0).cos() * 6.0).rem_euclid(hh) - margin;
                let tw = 0.5 + 0.5 * (t * (1.0 + r(7) * 2.0) + r(8) * 6.28).sin();
                v.push(Sprite { x, y, r: size * (0.4 + depth * 0.8), col: [col[0], col[1], col[2]], a: opacity * (0.25 + 0.5 * tw) * depth, soft: 0.8, add: true, ring: false });
            }
            "sparks" => {
                // sparks rise and fade; each one lives for `life` seconds and respawns
                let life = 0.8 + r(1) * 1.6;
                let ph = t / life + r(2);
                let cycle = ph.floor() as i64;
                let age = ph - ph.floor();
                let rr = |k: i64| rand01(seed, i, k, cycle);
                let x0 = rr(3) * w;
                let vy = -(80.0 + rr(4) * 220.0) * speed;
                let vx = (rr(5) - 0.5) * 60.0 * speed + wind * 60.0;
                let tt = age * life;
                let x = x0 + vx * tt + (tt * 8.0 + rr(6) * 6.0).sin() * 4.0;
                let y = h + 10.0 + vy * tt;
                let fade = (1.0 - age).powf(1.5) * smoothstep(0.0, 0.08, age);
                let warm = [col[0], col[1] * (0.6 + 0.4 * (1.0 - age)), col[2] * (1.0 - age)];
                v.push(Sprite { x, y, r: size * (0.35 + rr(7) * 0.5), col: warm, a: opacity * fade, soft: 0.6, add: true, ring: false });
            }
            "bokeh" => {
                let vx = (r(1) - 0.5) * 12.0 * speed + wind * 20.0;
                let vy = -(r(2) * 10.0 + 3.0) * speed;
                let x = (r(3) * ww + vx * t).rem_euclid(ww) - margin;
                let y = (r(4) * hh + vy * t).rem_euclid(hh) - margin;
                let pulse = 0.6 + 0.4 * (t * (0.3 + r(5)) + r(6) * 6.28).sin();
                let hue_shift = r(7);
                let c = [col[0] * (0.8 + 0.2 * hue_shift), col[1] * (0.7 + 0.3 * (1.0 - hue_shift)), col[2]];
                v.push(Sprite { x, y, r: size * (3.0 + depth * 6.0), col: c, a: opacity * 0.35 * pulse, soft: 0.12, add: true, ring: true });
            }
            _ => {
                // snow: falls with depth-dependent speed, sways sideways
                let vy = (30.0 + depth * 90.0) * speed;
                let vx = wind * 60.0 * depth;
                let sway = (t * (0.6 + r(1)) + r(2) * 6.28).sin() * 12.0 * depth;
                let x = (r(3) * ww + vx * t + sway).rem_euclid(ww) - margin;
                let y = (r(4) * hh + vy * t).rem_euclid(hh) - margin;
                v.push(Sprite { x, y, r: size * (0.5 + depth * 1.2), col: [col[0], col[1], col[2]], a: opacity * (0.5 + 0.5 * depth), soft: 0.5, add: false, ring: false });
            }
        }
    }
    v
}

pub(super) fn register(r: &mut Registry) {
    def(
        r,
        "particles",
        "Partículas",
        cat::PARTICLES,
        0.0,
        vec![
            ParamDef::choice("kind", "Tipo", &[("snow", "Neve"), ("dust", "Poeira"), ("sparks", "Faíscas"), ("bokeh", "Bokeh")], "snow"),
            ParamDef::num("count", "Quantidade", 0.0, 3000.0, 200.0),
            ParamDef::num("size", "Tamanho", 0.5, 40.0, 3.0),
            ParamDef::num("speed", "Velocidade", 0.0, 5.0, 1.0),
            ParamDef::num("wind", "Vento", -3.0, 3.0, 0.2),
            ParamDef::num("opacity", "Opacidade", 0.0, 1.0, 0.9),
            ParamDef::color("color", "Cor", [1.0, 1.0, 1.0, 1.0]),
            ParamDef::num("variation", "Semente", 0.0, 1000.0, 0.0),
        ],
        |img, ctx| {
            let kind = ctx.s("kind", "snow").to_string();
            let count = ctx.n("count", 200.0).round().clamp(0.0, 20000.0) as usize;
            if count == 0 {
                return;
            }
            let (w, h) = (img.width as f32, img.height as f32);
            // particle counts are defined for 1080p; scale with the frame area
            let size = ctx.px("size", 3.0).max(0.3);
            let sc = ctx.scale.max(0.01);
            let seed = ctx.seed ^ (ctx.n("variation", 0.0).round() as u64).wrapping_mul(0x9E37_79B9);
            let sprites = build(
                &kind,
                count,
                seed,
                ctx.time as f32,
                w / sc,
                h / sc,
                size / sc,
                ctx.n("speed", 1.0).max(0.0),
                ctx.n("wind", 0.2),
                ctx.c("color", [1.0, 1.0, 1.0, 1.0]),
                ctx.n("opacity", 0.9).clamp(0.0, 1.0),
            );
            // back to output pixels
            let sprites: Vec<Sprite> = sprites.into_iter().map(|mut s| {
                s.x *= sc;
                s.y *= sc;
                s.r *= sc;
                s
            }).filter(|s| s.a > 0.002 && s.x + s.r * 2.0 >= 0.0 && s.x - s.r * 2.0 <= w && s.y + s.r * 2.0 >= 0.0 && s.y - s.r * 2.0 <= h).collect();
            // bucket by 32-row bands
            const BAND: usize = 32;
            let nb = (img.height as usize).div_ceil(BAND);
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nb];
            for (i, s) in sprites.iter().enumerate() {
                let ext = s.r * 1.6 + 1.0;
                let b0 = ((s.y - ext).max(0.0) as usize) / BAND;
                let b1 = (((s.y + ext).max(0.0) as usize) / BAND).min(nb - 1);
                for b in b0..=b1.max(b0).min(nb - 1) {
                    buckets[b].push(i);
                }
            }
            for_rows(img, |y, row| {
                let fy = y as f32 + 0.5;
                for &si in &buckets[y as usize / BAND] {
                    let s = &sprites[si];
                    let ext = s.r * 1.6 + 1.0;
                    if (fy - s.y).abs() > ext {
                        continue;
                    }
                    let x0 = ((s.x - ext).floor().max(0.0)) as usize;
                    let x1 = ((s.x + ext).ceil().max(0.0) as usize).min(row.len() / 4);
                    for x in x0..x1 {
                        let fx = x as f32 + 0.5;
                        let d = ((fx - s.x).powi(2) + (fy - s.y).powi(2)).sqrt() / s.r.max(0.3);
                        let mut m = 1.0 - smoothstep(1.0 - s.soft, 1.0 + 0.5 / s.r.max(0.5), d);
                        if s.ring {
                            m *= 0.65 + 0.35 * smoothstep(0.55, 0.95, d);
                        }
                        let a = (m * s.a).clamp(0.0, 1.0);
                        if a <= 0.0 {
                            continue;
                        }
                        let p = &mut row[x * 4..x * 4 + 4];
                        if s.add {
                            let na = 1.0 - (1.0 - p[3]) * (1.0 - a);
                            for c in 0..3 {
                                p[c] = (p[c] + s.col[c] * a).min(na);
                            }
                            p[3] = na;
                        } else {
                            for c in 0..3 {
                                p[c] = s.col[c] * a + p[c] * (1.0 - a);
                            }
                            p[3] = a + p[3] * (1.0 - a);
                        }
                    }
                }
            });
        },
    );
}
