//! Colour effects: thin wrappers over `crate::color` / `crate::lut` that read
//! the (animatable) parameters.

use super::{cat, def, mix, smoothstep, Ctx};
use crate::color::{self, apply_straight, luma3, mat3, ColorBalance, ColorCorrect, CurveLut, Curves, HslAdjust, HueRange, LiftGammaGain};
use crate::lut::{cached_lut, LutInterp};
use crate::registry::{FxContext, ParamDef, Registry};

/// Read every `ColorCorrect` field from effect params.
pub(crate) fn color_correct_from(ctx: &FxContext) -> ColorCorrect {
    ColorCorrect {
        exposure: ctx.n("exposure", 0.0),
        contrast: ctx.n("contrast", 0.0),
        pivot: ctx.n("pivot", 0.435),
        saturation: ctx.n("saturation", 1.0),
        vibrance: ctx.n("vibrance", 0.0),
        temperature: ctx.n("temperature", 0.0),
        tint: ctx.n("tint", 0.0),
        highlights: ctx.n("highlights", 0.0),
        shadows: ctx.n("shadows", 0.0),
        whites: ctx.n("whites", 0.0),
        blacks: ctx.n("blacks", 0.0),
    }
}

fn wheel(ctx: &FxContext, k: &str) -> [f32; 3] {
    color::wheel_offset(ctx.v2(k, [0.0, 0.0]))
}

pub(crate) fn lgg_from(ctx: &FxContext) -> LiftGammaGain {
    LiftGammaGain {
        lift: wheel(ctx, "lift"),
        lift_master: ctx.n("lift_master", 0.0),
        gamma: wheel(ctx, "gamma"),
        gamma_master: ctx.n("gamma_master", 0.0),
        gain: wheel(ctx, "gain"),
        gain_master: ctx.n("gain_master", 0.0),
        offset: wheel(ctx, "offset"),
        offset_master: ctx.n("offset_master", 0.0),
    }
}

fn curve_of(ctx: &FxContext, k: &str) -> CurveLut {
    ctx.params.get(k).and_then(|p| if let amadeus_core::model::Param::Curve(c) = p { Some(CurveLut::from_points(c)) } else { None }).unwrap_or_else(CurveLut::identity)
}

pub(super) fn register(r: &mut Registry) {
    def(
        r,
        "color_correct",
        "Correção de cor",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("exposure", "Exposição (EV)", -5.0, 5.0, 0.0),
            ParamDef::num("contrast", "Contraste", -1.0, 1.0, 0.0),
            ParamDef::num("pivot", "Pivô do contraste", 0.0, 1.0, 0.435),
            ParamDef::num("saturation", "Saturação", 0.0, 3.0, 1.0),
            ParamDef::num("vibrance", "Vibração", -1.0, 1.0, 0.0),
            ParamDef::num("temperature", "Temperatura", -1.0, 1.0, 0.0),
            ParamDef::num("tint", "Matiz (verde/magenta)", -1.0, 1.0, 0.0),
            ParamDef::num("highlights", "Realces", -1.0, 1.0, 0.0),
            ParamDef::num("shadows", "Sombras", -1.0, 1.0, 0.0),
            ParamDef::num("whites", "Brancos", -1.0, 1.0, 0.0),
            ParamDef::num("blacks", "Pretos", -1.0, 1.0, 0.0),
        ],
        |img, ctx| color_correct_from(ctx).apply_image(img),
    );
    def(
        r,
        "lift_gamma_gain",
        "Rodas de cor (Lift/Gamma/Gain)",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::vec2("lift", "Lift (sombras)", [0.0, 0.0]),
            ParamDef::num("lift_master", "Lift mestre", -1.0, 1.0, 0.0),
            ParamDef::vec2("gamma", "Gamma (meios-tons)", [0.0, 0.0]),
            ParamDef::num("gamma_master", "Gamma mestre", -1.0, 1.0, 0.0),
            ParamDef::vec2("gain", "Gain (realces)", [0.0, 0.0]),
            ParamDef::num("gain_master", "Gain mestre", -1.0, 1.0, 0.0),
            ParamDef::vec2("offset", "Offset", [0.0, 0.0]),
            ParamDef::num("offset_master", "Offset mestre", -1.0, 1.0, 0.0),
        ],
        |img, ctx| {
            let l = lgg_from(ctx);
            if !l.is_identity() {
                apply_straight(img, |c| l.apply(c));
            }
        },
    );
    def(
        r,
        "curves",
        "Curvas",
        cat::COLOR,
        0.0,
        vec![ParamDef::curve("master", "Mestre"), ParamDef::curve("r", "Vermelho"), ParamDef::curve("g", "Verde"), ParamDef::curve("b", "Azul")],
        |img, ctx| {
            let c = Curves { master: curve_of(ctx, "master"), r: curve_of(ctx, "r"), g: curve_of(ctx, "g"), b: curve_of(ctx, "b") };
            if !c.is_identity() {
                apply_straight(img, |v| c.apply(v));
            }
        },
    );
    def(
        r,
        "hsl_adjust",
        "Matiz / Saturação / Luminosidade",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("hue", "Matiz (°)", -180.0, 180.0, 0.0),
            ParamDef::num("saturation", "Saturação", -1.0, 1.0, 0.0),
            ParamDef::num("lightness", "Luminosidade", -1.0, 1.0, 0.0),
            ParamDef::boolean("qualify", "Limitar a uma faixa de matiz", false),
            ParamDef::num("range_center", "Centro da faixa (°)", 0.0, 360.0, 0.0),
            ParamDef::num("range_width", "Largura da faixa (°)", 0.0, 360.0, 60.0),
            ParamDef::num("range_soft", "Suavidade da faixa (°)", 0.0, 180.0, 30.0),
        ],
        |img, ctx| {
            let h = HslAdjust {
                hue: ctx.n("hue", 0.0),
                saturation: ctx.n("saturation", 0.0),
                lightness: ctx.n("lightness", 0.0),
                range: if ctx.b("qualify", false) {
                    Some(HueRange { center: ctx.n("range_center", 0.0), width: ctx.n("range_width", 60.0), softness: ctx.n("range_soft", 30.0) })
                } else {
                    None
                },
            };
            if h.hue != 0.0 || h.saturation != 0.0 || h.lightness != 0.0 {
                apply_straight(img, |c| h.apply(c));
            }
        },
    );
    def(
        r,
        "lut",
        "LUT (.cube)",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::file("path", "Arquivo LUT", &["cube"]),
            ParamDef::num("intensity", "Intensidade", 0.0, 1.0, 1.0),
            ParamDef::choice("interp", "Interpolação", &[("tetrahedral", "Tetraédrica"), ("trilinear", "Trilinear")], "tetrahedral"),
        ],
        |img, ctx| {
            if let Some(l) = cached_lut(ctx.s("path", "")) {
                let i = if ctx.s("interp", "tetrahedral") == "trilinear" { LutInterp::Trilinear } else { LutInterp::Tetrahedral };
                l.apply_image(img, ctx.n("intensity", 1.0), i);
            }
        },
    );
    def(r, "invert", "Inverter cores", cat::COLOR, 0.0, vec![ParamDef::num("amount", "Intensidade", 0.0, 1.0, 1.0)], |img, ctx| {
        let k = ctx.n("amount", 1.0).clamp(0.0, 1.0);
        apply_straight(img, |c| [mix(c[0], 1.0 - c[0], k), mix(c[1], 1.0 - c[1], k), mix(c[2], 1.0 - c[2], k)]);
    });
    def(
        r,
        "black_white",
        "Preto e branco",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("r", "Vermelhos", -1.0, 2.0, 0.2126),
            ParamDef::num("g", "Verdes", -1.0, 2.0, 0.7152),
            ParamDef::num("b", "Azuis", -1.0, 2.0, 0.0722),
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 1.0),
            ParamDef::color("tint", "Tonalizar", [1.0, 1.0, 1.0, 1.0]),
        ],
        |img, ctx| {
            let (wr, wg, wb) = (ctx.n("r", 0.2126), ctx.n("g", 0.7152), ctx.n("b", 0.0722));
            let k = ctx.n("amount", 1.0).clamp(0.0, 1.0);
            let t = ctx.c("tint", [1.0, 1.0, 1.0, 1.0]);
            apply_straight(img, |c| {
                let l = c[0] * wr + c[1] * wg + c[2] * wb;
                [mix(c[0], l * t[0], k), mix(c[1], l * t[1], k), mix(c[2], l * t[2], k)]
            });
        },
    );
    def(r, "sepia", "Sépia", cat::COLOR, 0.0, vec![ParamDef::num("amount", "Intensidade", 0.0, 1.0, 1.0)], |img, ctx| {
        let k = ctx.n("amount", 1.0).clamp(0.0, 1.0);
        let m = [[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]];
        apply_straight(img, |c| color::blend(c, mat3(&m, c), k));
    });
    def(
        r,
        "duotone",
        "Duotone",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::color("shadow", "Cor das sombras", [0.1, 0.05, 0.3, 1.0]),
            ParamDef::color("highlight", "Cor dos realces", [1.0, 0.75, 0.3, 1.0]),
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 1.0),
        ],
        |img, ctx| {
            let s = ctx.c("shadow", [0.1, 0.05, 0.3, 1.0]);
            let h = ctx.c("highlight", [1.0, 0.75, 0.3, 1.0]);
            let k = ctx.n("amount", 1.0).clamp(0.0, 1.0);
            apply_straight(img, |c| {
                let l = luma3(c).clamp(0.0, 1.0);
                let d = [mix(s[0], h[0], l), mix(s[1], h[1], l), mix(s[2], h[2], l)];
                color::blend(c, d, k)
            });
        },
    );
    def(
        r,
        "threshold",
        "Limiar (alto contraste)",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("level", "Nível", 0.0, 1.0, 0.5),
            ParamDef::num("softness", "Suavidade", 0.0, 0.5, 0.0),
            ParamDef::color("dark", "Cor escura", [0.0, 0.0, 0.0, 1.0]),
            ParamDef::color("light", "Cor clara", [1.0, 1.0, 1.0, 1.0]),
        ],
        |img, ctx| {
            let lv = ctx.n("level", 0.5);
            let soft = ctx.n("softness", 0.0).max(0.0);
            let d = ctx.c("dark", [0.0, 0.0, 0.0, 1.0]);
            let l = ctx.c("light", [1.0, 1.0, 1.0, 1.0]);
            apply_straight(img, |c| {
                let y = luma3(c);
                let t = if soft > 0.0 { smoothstep(lv - soft, lv + soft, y) } else if y >= lv { 1.0 } else { 0.0 };
                [mix(d[0], l[0], t), mix(d[1], l[1], t), mix(d[2], l[2], t)]
            });
        },
    );
    def(r, "hue_rotate", "Girar matiz", cat::COLOR, 0.0, vec![ParamDef::num("angle", "Ângulo (°)", -180.0, 180.0, 90.0)], |img, ctx| {
        let a = ctx.n("angle", 90.0);
        if a != 0.0 {
            apply_straight(img, |c| color::hue_rotate(c, a));
        }
    });
    def(
        r,
        "channel_mixer",
        "Mixer de canais",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("rr", "Vermelho ← R", -2.0, 2.0, 1.0),
            ParamDef::num("rg", "Vermelho ← G", -2.0, 2.0, 0.0),
            ParamDef::num("rb", "Vermelho ← B", -2.0, 2.0, 0.0),
            ParamDef::num("gr", "Verde ← R", -2.0, 2.0, 0.0),
            ParamDef::num("gg", "Verde ← G", -2.0, 2.0, 1.0),
            ParamDef::num("gb", "Verde ← B", -2.0, 2.0, 0.0),
            ParamDef::num("br", "Azul ← R", -2.0, 2.0, 0.0),
            ParamDef::num("bg", "Azul ← G", -2.0, 2.0, 0.0),
            ParamDef::num("bb", "Azul ← B", -2.0, 2.0, 1.0),
            ParamDef::boolean("mono", "Monocromático (usa linha vermelha)", false),
        ],
        |img, ctx| {
            let m = [
                [ctx.n("rr", 1.0), ctx.n("rg", 0.0), ctx.n("rb", 0.0)],
                [ctx.n("gr", 0.0), ctx.n("gg", 1.0), ctx.n("gb", 0.0)],
                [ctx.n("br", 0.0), ctx.n("bg", 0.0), ctx.n("bb", 1.0)],
            ];
            let mono = ctx.b("mono", false);
            apply_straight(img, |c| {
                let o = mat3(&m, c);
                if mono {
                    [o[0], o[0], o[0]]
                } else {
                    o
                }
            });
        },
    );
    def(
        r,
        "color_balance",
        "Equilíbrio de cores",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("sh_cr", "Sombras: ciano ↔ vermelho", -1.0, 1.0, 0.0),
            ParamDef::num("sh_mg", "Sombras: magenta ↔ verde", -1.0, 1.0, 0.0),
            ParamDef::num("sh_yb", "Sombras: amarelo ↔ azul", -1.0, 1.0, 0.0),
            ParamDef::num("mid_cr", "Meios-tons: ciano ↔ vermelho", -1.0, 1.0, 0.0),
            ParamDef::num("mid_mg", "Meios-tons: magenta ↔ verde", -1.0, 1.0, 0.0),
            ParamDef::num("mid_yb", "Meios-tons: amarelo ↔ azul", -1.0, 1.0, 0.0),
            ParamDef::num("hi_cr", "Realces: ciano ↔ vermelho", -1.0, 1.0, 0.0),
            ParamDef::num("hi_mg", "Realces: magenta ↔ verde", -1.0, 1.0, 0.0),
            ParamDef::num("hi_yb", "Realces: amarelo ↔ azul", -1.0, 1.0, 0.0),
            ParamDef::boolean("preserve", "Preservar luminosidade", true),
        ],
        |img, ctx| {
            let tr = |p: &str| [ctx.n(&format!("{p}_cr"), 0.0), ctx.n(&format!("{p}_mg"), 0.0), ctx.n(&format!("{p}_yb"), 0.0)];
            let b = ColorBalance { shadows: tr("sh"), midtones: tr("mid"), highlights: tr("hi"), preserve_luminosity: ctx.b("preserve", true) };
            if b.shadows != [0.0; 3] || b.midtones != [0.0; 3] || b.highlights != [0.0; 3] {
                apply_straight(img, |c| b.apply(c));
            }
        },
    );
    def(
        r,
        "white_balance",
        "Balanço de branco",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::color("neutral", "Cor neutra (conta-gotas)", [1.0, 1.0, 1.0, 1.0]),
            ParamDef::num("temperature", "Temperatura", -1.0, 1.0, 0.0),
            ParamDef::num("tint", "Matiz (verde/magenta)", -1.0, 1.0, 0.0),
        ],
        |img, ctx| {
            let n = ctx.c("neutral", [1.0, 1.0, 1.0, 1.0]);
            let g1 = color::neutral_gains([n[0], n[1], n[2]]);
            let g2 = color::temp_tint_gains(ctx.n("temperature", 0.0), ctx.n("tint", 0.0));
            let g = [g1[0] * g2[0], g1[1] * g2[1], g1[2] * g2[2]];
            if g.iter().all(|v| (v - 1.0).abs() < 1e-5) {
                return;
            }
            apply_straight(img, |c| {
                [
                    color::linear_to_srgb(color::srgb_to_linear(c[0]) * g[0]),
                    color::linear_to_srgb(color::srgb_to_linear(c[1]) * g[1]),
                    color::linear_to_srgb(color::srgb_to_linear(c[2]) * g[2]),
                ]
            });
        },
    );
    def(
        r,
        "auto_contrast",
        "Contraste automático",
        cat::COLOR,
        0.0,
        vec![
            ParamDef::num("amount", "Intensidade", 0.0, 1.0, 1.0),
            ParamDef::num("clip", "Recorte (%)", 0.0, 5.0, 0.5),
            ParamDef::boolean("per_channel", "Por canal (corrige dominante)", false),
        ],
        |img, ctx| {
            let k = ctx.n("amount", 1.0).clamp(0.0, 1.0);
            let clip = ctx.n("clip", 0.5).clamp(0.0, 20.0) / 100.0;
            let per = ctx.b("per_channel", false);
            let (lo, hi) = color::percentiles(img, clip, 1.0 - clip);
            let (lo, hi) = if per { ([lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]) } else { ([lo[3]; 3], [hi[3]; 3]) };
            apply_straight(img, |c| {
                let mut o = c;
                for i in 0..3 {
                    let r = (hi[i] - lo[i]).max(0.02);
                    o[i] = mix(c[i], (c[i] - lo[i]) / r, k);
                }
                o
            });
        },
    );
}
