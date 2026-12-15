//! Distortion effects (inverse-mapped warps with selectable edge handling).

use std::f32::consts::{PI, TAU};

use super::{cat, def, edge_param, fbm1, warp, Ctx, Edge};
use crate::registry::{ParamDef, Registry};

pub(super) fn register(r: &mut Registry) {
    def(
        r,
        "wave",
        "Onda",
        cat::DISTORT,
        0.0,
        vec![
            ParamDef::num("amplitude", "Amplitude", 0.0, 200.0, 10.0),
            ParamDef::num("wavelength", "Comprimento de onda", 2.0, 2000.0, 120.0),
            ParamDef::num("speed", "Velocidade (ciclos/s)", -10.0, 10.0, 1.0),
            ParamDef::choice("direction", "Direção", &[("horizontal", "Horizontal"), ("vertical", "Vertical"), ("both", "Ambas")], "horizontal"),
            edge_param("clamp"),
        ],
        |img, ctx| {
            let amp = ctx.px("amplitude", 10.0);
            let wl = ctx.px("wavelength", 120.0).max(1.0);
            let ph = (ctx.time as f32 * ctx.n("speed", 1.0)) * TAU;
            let dir = ctx.s("direction", "horizontal").to_string();
            let e = Edge::parse(ctx.s("edges", "clamp"));
            warp(img, e, move |x, y| {
                let ox = (y / wl * TAU + ph).sin() * amp;
                let oy = (x / wl * TAU + ph).sin() * amp;
                match dir.as_str() {
                    "vertical" => (x, y + oy),
                    "both" => (x + ox, y + oy),
                    _ => (x + ox, y),
                }
            });
        },
    );
    def(
        r,
        "ripple",
        "Ondulação",
        cat::DISTORT,
        0.0,
        vec![
            ParamDef::num("amplitude", "Amplitude", 0.0, 100.0, 8.0),
            ParamDef::num("wavelength", "Comprimento de onda", 2.0, 1000.0, 60.0),
            ParamDef::num("speed", "Velocidade (ciclos/s)", -10.0, 10.0, 1.5),
            ParamDef::num("decay", "Atenuação", 0.0, 10.0, 1.0),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
            edge_param("clamp"),
        ],
        |img, ctx| {
            let amp = ctx.px("amplitude", 8.0);
            let wl = ctx.px("wavelength", 60.0).max(1.0);
            let ph = ctx.time as f32 * ctx.n("speed", 1.5) * TAU;
            let decay = ctx.n("decay", 1.0).max(0.0);
            let c = ctx.v2("center", [0.5, 0.5]);
            let (w, h) = (img.width as f32, img.height as f32);
            let (cx, cy) = (c[0] * w, c[1] * h);
            let diag = (w * w + h * h).sqrt();
            let e = Edge::parse(ctx.s("edges", "clamp"));
            warp(img, e, move |x, y| {
                let (dx, dy) = (x - cx, y - cy);
                let d = (dx * dx + dy * dy).sqrt();
                if d < 1e-3 {
                    return (x, y);
                }
                let att = (-decay * d / diag * 3.0).exp();
                let o = (d / wl * TAU - ph).sin() * amp * att;
                (x + dx / d * o, y + dy / d * o)
            });
        },
    );
    let bulge = |img: &mut crate::image::Image, ctx: &crate::registry::FxContext, sign: f32| {
        let strength = ctx.n("strength", 0.5).clamp(-1.0, 1.0) * sign;
        let c = ctx.v2("center", [0.5, 0.5]);
        let (w, h) = (img.width as f32, img.height as f32);
        let rad = ctx.n("radius", 0.35).max(0.001) * w.min(h);
        let (cx, cy) = (c[0] * w, c[1] * h);
        let e = Edge::parse(ctx.s("edges", "clamp"));
        warp(img, e, move |x, y| {
            let (dx, dy) = (x - cx, y - cy);
            let d = (dx * dx + dy * dy).sqrt() / rad;
            if d >= 1.0 || d < 1e-6 {
                return (x, y);
            }
            // bulge (>0) samples closer to the centre; pinch (<0) further away
            let f = if strength >= 0.0 { d.powf(1.0 + strength * 1.5) / d } else { d.powf(1.0 / (1.0 - strength * 1.5)) / d };
            (cx + dx * f, cy + dy * f)
        });
    };
    let bulge_params = || {
        vec![
            ParamDef::num("strength", "Intensidade", -1.0, 1.0, 0.5),
            ParamDef::num("radius", "Raio", 0.01, 2.0, 0.35),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
            edge_param("clamp"),
        ]
    };
    def(r, "bulge", "Inflar", cat::DISTORT, 0.0, bulge_params(), move |img, ctx| bulge(img, ctx, 1.0));
    def(r, "pinch", "Comprimir (pinch)", cat::DISTORT, 0.0, bulge_params(), move |img, ctx| bulge(img, ctx, -1.0));
    def(
        r,
        "twirl",
        "Redemoinho",
        cat::DISTORT,
        0.0,
        vec![
            ParamDef::num("angle", "Ângulo", -1080.0, 1080.0, 90.0),
            ParamDef::num("radius", "Raio", 0.01, 2.0, 0.4),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
            edge_param("clamp"),
        ],
        |img, ctx| {
            let ang = ctx.n("angle", 90.0).to_radians();
            let c = ctx.v2("center", [0.5, 0.5]);
            let (w, h) = (img.width as f32, img.height as f32);
            let rad = ctx.n("radius", 0.4).max(0.001) * w.min(h);
            let (cx, cy) = (c[0] * w, c[1] * h);
            let e = Edge::parse(ctx.s("edges", "clamp"));
            warp(img, e, move |x, y| {
                let (dx, dy) = (x - cx, y - cy);
                let d = (dx * dx + dy * dy).sqrt() / rad;
                if d >= 1.0 {
                    return (x, y);
                }
                let t = (1.0 - d).powi(2) * ang;
                let (s, co) = (-t).sin_cos();
                (cx + dx * co - dy * s, cy + dx * s + dy * co)
            });
        },
    );
    def(
        r,
        "lens_distortion",
        "Distorção de lente",
        cat::DISTORT,
        0.0,
        vec![
            ParamDef::num("amount", "Curvatura (− barril, + almofada)", -1.0, 1.0, -0.2),
            ParamDef::num("zoom", "Zoom", 0.5, 2.0, 1.0),
            edge_param("transparent"),
        ],
        |img, ctx| {
            let k = ctx.n("amount", -0.2);
            let zoom = ctx.n("zoom", 1.0).max(0.05);
            let (w, h) = (img.width as f32, img.height as f32);
            let (cx, cy) = (w * 0.5, h * 0.5);
            let norm = (cx * cx + cy * cy).sqrt();
            let e = Edge::parse(ctx.s("edges", "transparent"));
            warp(img, e, move |x, y| {
                let (dx, dy) = ((x - cx) / norm, (y - cy) / norm);
                let r2 = dx * dx + dy * dy;
                // inverse model: barrel (k<0) samples further out at the edges
                let f = (1.0 - k * r2 * 0.5) / zoom;
                (cx + dx * f * norm, cy + dy * f * norm)
            });
        },
    );
    def(
        r,
        "camera_shake",
        "Tremor de câmera",
        cat::DISTORT,
        0.0,
        vec![
            ParamDef::num("amplitude", "Amplitude", 0.0, 200.0, 10.0),
            ParamDef::num("rotation", "Rotação (graus)", 0.0, 20.0, 1.0),
            ParamDef::num("frequency", "Frequência (Hz)", 0.1, 30.0, 4.0),
            ParamDef::num("zoom", "Zoom para esconder bordas", 1.0, 1.5, 1.05),
            edge_param("mirror"),
        ],
        |img, ctx| {
            let amp = ctx.px("amplitude", 10.0);
            let rot = ctx.n("rotation", 1.0).to_radians();
            let f = ctx.n("frequency", 4.0).max(0.01) as f64;
            let zoom = ctx.n("zoom", 1.05).max(0.1);
            let t = ctx.time * f;
            let s = ctx.seed;
            let ox = fbm1(s ^ 0x1111, t) * amp;
            let oy = fbm1(s ^ 0x2222, t + 17.3) * amp;
            let a = fbm1(s ^ 0x3333, t + 41.7) * rot;
            let (w, h) = (img.width as f32, img.height as f32);
            let (cx, cy) = (w * 0.5, h * 0.5);
            let (sn, cs) = (-a).sin_cos();
            let e = Edge::parse(ctx.s("edges", "mirror"));
            warp(img, e, move |x, y| {
                let (dx, dy) = ((x - cx - ox) / zoom, (y - cy - oy) / zoom);
                (cx + dx * cs - dy * sn, cy + dx * sn + dy * cs)
            });
        },
    );
    def(
        r,
        "zoom_pulse",
        "Pulso de zoom",
        cat::DISTORT,
        0.0,
        vec![
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 0.08),
            ParamDef::num("bpm", "Batidas por minuto", 10.0, 300.0, 120.0),
            ParamDef::num("decay", "Decaimento", 0.5, 20.0, 6.0),
            ParamDef::num("phase", "Fase (s)", 0.0, 5.0, 0.0),
            ParamDef::vec2("center", "Centro", [0.5, 0.5]),
            edge_param("clamp"),
        ],
        |img, ctx| {
            let amt = ctx.n("amount", 0.08).max(0.0);
            let period = 60.0 / ctx.n("bpm", 120.0).max(1.0) as f64;
            let decay = ctx.n("decay", 6.0).max(0.01);
            let ph = ctx.n("phase", 0.0) as f64;
            // pulses follow clip-local time so they line up with the clip start
            let local = ((ctx.t - ph).rem_euclid(period)) as f32;
            let z = 1.0 + amt * (-decay * local).exp();
            let c = ctx.v2("center", [0.5, 0.5]);
            let (cx, cy) = (c[0] * img.width as f32, c[1] * img.height as f32);
            let e = Edge::parse(ctx.s("edges", "clamp"));
            warp(img, e, move |x, y| (cx + (x - cx) / z, cy + (y - cy) / z));
        },
    );
    def(
        r,
        "offset",
        "Deslocamento",
        cat::DISTORT,
        0.0,
        vec![ParamDef::vec2("shift", "Deslocamento (px)", [0.0, 0.0]), edge_param("wrap")],
        |img, ctx| {
            let s = ctx.v2("shift", [0.0, 0.0]);
            let (dx, dy) = (s[0] * ctx.scale, s[1] * ctx.scale);
            let e = Edge::parse(ctx.s("edges", "wrap"));
            warp(img, e, move |x, y| (x - dx, y - dy));
        },
    );
    def(
        r,
        "polar",
        "Coordenadas polares",
        cat::DISTORT,
        0.0,
        vec![ParamDef::choice("mode", "Modo", &[("to_polar", "Retangular → polar"), ("to_rect", "Polar → retangular")], "to_polar")],
        |img, ctx| {
            let to_polar = ctx.s("mode", "to_polar") == "to_polar";
            let (w, h) = (img.width as f32, img.height as f32);
            let (cx, cy) = (w * 0.5, h * 0.5);
            let rmax = cx.min(cy);
            warp(img, Edge::Clamp, move |x, y| {
                if to_polar {
                    let (dx, dy) = (x - cx, y - cy);
                    let a = (dy.atan2(dx) + PI) / TAU;
                    let r = (dx * dx + dy * dy).sqrt() / rmax;
                    (a * w, r * h)
                } else {
                    let a = x / w * TAU - PI;
                    let r = y / h * rmax;
                    (cx + r * a.cos(), cy + r * a.sin())
                }
            });
        },
    );
}
