use amadeus_core::model::{Effect, Param, Params};
use amadeus_core::{Anim, Key, Interp};

use crate::color::{ColorCorrect, CurveLut, Curves};
use crate::image::Image;
use crate::lut::{Lut, LutInterp};
use crate::registry::{effect_def, new_effect, registry, seed_of, FxContext};
use crate::scopes;

fn ctx<'a>(params: &'a Params, t: f64) -> FxContext<'a> {
    FxContext { t, time: t + 1.25, scale: 1.0, fps: 30.0, seed: 42, params }
}

/// Gradient test card with a transparent corner and a half-transparent band.
fn card(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / (w - 1) as f32;
            let v = y as f32 / (h - 1) as f32;
            let a = if x < w / 5 && y < h / 5 {
                0.0
            } else if y > h * 4 / 5 {
                0.5
            } else {
                1.0
            };
            let c = [u, v, (u * 7.0 + v * 3.0).sin() * 0.5 + 0.5];
            img.set_px(x, y, [c[0] * a, c[1] * a, c[2] * a, a]);
        }
    }
    img
}

fn run(id: &str, img: &mut Image, e: &Effect, t: f64) {
    let d = effect_def(id).unwrap_or_else(|| panic!("missing {id}"));
    (d.apply)(img, &ctx(&e.params, t));
}

fn run_default(id: &str, img: &mut Image) {
    let e = new_effect(id).unwrap();
    run(id, img, &e, 0.5);
}

fn with(id: &str, kv: &[(&str, Param)]) -> Effect {
    let mut e = new_effect(id).unwrap();
    for (k, v) in kv {
        e.params.insert(k.to_string(), v.clone());
    }
    e
}

fn num(v: f64) -> Param {
    Param::Num(Anim::Const(v))
}

fn assert_valid(id: &str, img: &Image, w: u32, h: u32) {
    assert_eq!((img.width, img.height), (w, h), "{id} changed size");
    assert_eq!(img.data.len(), (w * h * 4) as usize);
    for p in img.data.chunks_exact(4) {
        assert!(p.iter().all(|v| v.is_finite()), "{id} produced NaN/inf");
        assert!((0.0..=1.0).contains(&p[3]), "{id} alpha out of range");
        for c in &p[..3] {
            assert!(*c >= 0.0 && *c <= p[3] + 1e-5, "{id} broke premultiplication: {p:?}");
        }
    }
}

#[test]
fn every_effect_at_defaults() {
    let ids: Vec<String> = registry().read().effects.keys().cloned().collect();
    assert!(ids.len() >= 60, "only {} effects", ids.len());
    for id in &ids {
        for (w, h) in [(64u32, 48u32), (1, 1), (3, 17)] {
            let mut img = card(w.max(2), h.max(2));
            let (w, h) = (img.width, img.height);
            run_default(id, &mut img);
            assert_valid(id, &img, w, h);
        }
        // empty image must not panic
        let mut e = Image::new(0, 0);
        run_default(id, &mut e);
    }
}

#[test]
fn transparent_stays_transparent() {
    // effects that draw new content where there was none
    let generators = ["particles", "letterbox", "alpha_invert", "chroma_key", "luma_key", "color_range"];
    let ids: Vec<String> = registry().read().effects.keys().cloned().collect();
    for id in ids.iter().filter(|i| !generators.contains(&i.as_str())) {
        let mut img = Image::new(32, 24);
        run_default(id, &mut img);
        assert!(img.data.iter().all(|v| *v == 0.0), "{id} painted on a transparent image");
    }
    // keys with "show matte" off keep transparency too
    for id in ["chroma_key", "luma_key", "color_range"] {
        let mut img = Image::new(8, 8);
        run_default(id, &mut img);
        assert!(img.data.iter().all(|v| *v == 0.0), "{id}");
    }
}

#[test]
fn deterministic() {
    let ids: Vec<String> = registry().read().effects.keys().cloned().collect();
    for id in &ids {
        let mut a = card(40, 30);
        let mut b = card(40, 30);
        run_default(id, &mut a);
        run_default(id, &mut b);
        assert_eq!(a, b, "{id} is not deterministic");
    }
    // procedural effects change over time
    for id in ["film_grain", "vhs", "noise", "particles", "camera_shake"] {
        let e = new_effect(id).unwrap();
        let mut a = card(64, 48);
        let mut b = card(64, 48);
        run(id, &mut a, &e, 0.0);
        run(id, &mut b, &e, 0.77);
        assert_ne!(a, b, "{id} does not animate");
    }
}

fn mean(img: &Image) -> [f64; 4] {
    let mut m = [0.0f64; 4];
    for p in img.data.chunks_exact(4) {
        for k in 0..4 {
            m[k] += p[k] as f64;
        }
    }
    let n = (img.width * img.height) as f64;
    m.map(|v| v / n)
}

#[test]
fn gaussian_preserves_mean_and_blurs_edges() {
    for sigma in [1.5f32, 4.0, 12.0, 30.0] {
        // noisy opaque image
        let mut img = Image::new(120, 80);
        for (i, p) in img.data.chunks_exact_mut(4).enumerate() {
            let v = super::rand01(7, i as i64, 0, 0);
            p.copy_from_slice(&[v, v * 0.5, 1.0 - v, 1.0]);
        }
        let m0 = mean(&img);
        super::gaussian_blur(&mut img, sigma);
        let m1 = mean(&img);
        for k in 0..4 {
            assert!((m0[k] - m1[k]).abs() < 0.01, "sigma {sigma}: mean {m0:?} -> {m1:?}");
        }
    }
    // hard vertical edge becomes a ramp, symmetric around the edge
    let mut img = Image::new(100, 10);
    for y in 0..10 {
        for x in 50..100 {
            img.set_px(x, y, [1.0, 1.0, 1.0, 1.0]);
        }
    }
    super::gaussian_blur(&mut img, 5.0);
    let row: Vec<f32> = (0..100).map(|x| img.px(x, 5)[0]).collect();
    assert!(row[45] > 0.05 && row[45] < 0.5, "{}", row[45]);
    assert!(row[54] > 0.5 && row[54] < 0.95);
    assert!((row[49] + row[50] - 1.0).abs() < 0.02);
    for x in 1..100 {
        assert!(row[x] >= row[x - 1] - 1e-5, "blur not monotonic");
    }
    // big-radius box path behaves the same way
    let mut img2 = Image::new(300, 4);
    for y in 0..4 {
        for x in 150..300 {
            img2.set_px(x, y, [1.0; 4]);
        }
    }
    super::gaussian_blur(&mut img2, 25.0);
    let r: Vec<f32> = (0..300).map(|x| img2.px(x, 2)[0]).collect();
    assert!((r[149] + r[150] - 1.0).abs() < 0.03);
    assert!(r[120] > 0.05 && r[120] < 0.25, "{}", r[120]);
}

#[test]
fn exposure_behaviour() {
    let base = Image::filled(4, 4, [0.4, 0.4, 0.4, 1.0]);
    let get = |ev: f64| {
        let mut i = base.clone();
        run("color_correct", &mut i, &with("color_correct", &[("exposure", num(ev))]), 0.0);
        i.px(1, 1)[0]
    };
    assert!((get(0.0) - 0.4).abs() < 1e-6);
    let up = get(1.0);
    let down = get(-1.0);
    assert!(up > 0.4 && down < 0.4);
    // +1 EV doubles linear light
    let lin = |v: f32| crate::color::srgb_to_linear(v);
    assert!((lin(up) / lin(0.4) - 2.0).abs() < 1e-3, "{up}");
    assert!((lin(down) / lin(0.4) - 0.5).abs() < 1e-3);
    // monotonic in EV
    assert!(get(0.5) < up && get(-0.5) > down);
    // the struct API is the identity at default
    let c = ColorCorrect::default();
    assert!(c.is_identity());
    let v = c.apply([0.1, 0.5, 0.9]);
    assert_eq!(v, [0.1, 0.5, 0.9]);
}

#[test]
fn keyframed_param_is_used() {
    let mut e = new_effect("color_correct").unwrap();
    e.params.insert(
        "exposure".into(),
        Param::Num(Anim::Keys { kf: vec![Key { t: 0.0, v: 0.0, i: Interp::Linear }, Key { t: 1.0, v: 2.0, i: Interp::Linear }] }),
    );
    let mut a = Image::filled(2, 2, [0.3, 0.3, 0.3, 1.0]);
    let mut b = a.clone();
    run("color_correct", &mut a, &e, 0.0);
    run("color_correct", &mut b, &e, 1.0);
    assert!((a.px(0, 0)[0] - 0.3).abs() < 1e-6);
    assert!(b.px(0, 0)[0] > 0.5);
}

#[test]
fn lut_identity_roundtrip() {
    let lut = Lut::identity(17);
    let text = lut.write_cube();
    let back = Lut::parse_cube(&text).unwrap();
    assert_eq!(back.size, 17);
    let img0 = card(37, 23);
    for interp in [LutInterp::Trilinear, LutInterp::Tetrahedral] {
        let mut img = img0.clone();
        back.apply_image(&mut img, 1.0, interp);
        let a = img0.to_rgba8();
        let b = img.to_rgba8();
        for (x, y) in a.iter().zip(&b) {
            assert!((*x as i32 - *y as i32).abs() <= 1, "{x} vs {y}");
        }
    }
    // file round trip through disk + cache
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("ident.cube");
    let warm = Lut::from_fn(9, |c| [c[0] * 0.9 + 0.1, c[1], c[2] * 0.8]);
    warm.save_cube(&p).unwrap();
    let cached = crate::lut::cached_lut(p.to_str().unwrap()).unwrap();
    let o = cached.apply([0.5, 0.5, 0.5], LutInterp::Tetrahedral);
    assert!((o[0] - 0.55).abs() < 1e-4 && (o[2] - 0.4).abs() < 1e-4, "{o:?}");
    // and the lut effect uses it
    let mut img = Image::filled(2, 2, [0.5, 0.5, 0.5, 1.0]);
    run("lut", &mut img, &with("lut", &[("path", Param::Text(p.to_str().unwrap().into()))]), 0.0);
    assert!((img.px(0, 0)[0] - 0.55).abs() < 1e-3);
}

#[test]
fn lut_parser_features() {
    let txt = "# comment\nTITLE \"Teste\"\nLUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n\n0 0 0 # black\n1 0.5 0.25\n";
    let l = Lut::parse_cube(txt).unwrap();
    assert_eq!(l.title, "Teste");
    assert_eq!(l.kind, crate::lut::LutKind::D1);
    // input 1.0 is half way through the 0..2 domain
    let o = l.apply([1.0, 1.0, 1.0], LutInterp::Trilinear);
    assert!((o[0] - 0.5).abs() < 1e-5 && (o[1] - 0.25).abs() < 1e-5);
    assert!(Lut::parse_cube("LUT_3D_SIZE 2\n0 0 0\n").is_err());
    assert!(Lut::parse_cube("0 0 0\n").is_err());
    // tetrahedral and trilinear agree on a non-linear lattice within reason
    let l3 = Lut::from_fn(33, |c| [c[0] * c[0], c[1].sqrt(), (c[0] + c[2]) * 0.5]);
    let p = [0.31, 0.62, 0.17];
    let a = l3.apply(p, LutInterp::Trilinear);
    let b = l3.apply(p, LutInterp::Tetrahedral);
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 2e-3);
    }
    assert!((b[0] - 0.31 * 0.31).abs() < 2e-3);
}

#[test]
fn bake_and_builtin_looks() {
    let looks = crate::lut::builtin_looks();
    assert_eq!(looks.len(), 6);
    for (id, name, stack) in &looks {
        assert!(!name.is_empty());
        for e in stack {
            assert!(effect_def(&e.kind).is_some(), "look {id} uses unknown {}", e.kind);
        }
        let l = crate::lut::bake_effects(stack, 9);
        assert_eq!(l.data.len(), 729);
        assert!(l.data.iter().all(|c| c.iter().all(|v| v.is_finite())));
    }
    // baking nothing gives identity
    let l = crate::lut::bake_effects(&[], 5);
    assert_eq!(l, Lut::identity(5));
}

#[test]
fn curves_identity_is_noop() {
    let c = CurveLut::from_points(&[[0.0, 0.0], [1.0, 1.0]]);
    assert!(c.identity);
    let c2 = CurveLut::from_points(&[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]);
    for i in 0..=100 {
        let v = i as f32 / 100.0;
        assert!((c2.eval(v) - v).abs() < 1e-5);
    }
    let img0 = card(20, 20);
    let mut img = img0.clone();
    run_default("curves", &mut img);
    assert_eq!(img, img0);
    assert!(Curves::default().is_identity());
    // an S-curve stays monotone and within range
    let s = CurveLut::from_points(&[[0.0, 0.0], [0.25, 0.15], [0.75, 0.9], [1.0, 1.0]]);
    let mut prev = -1.0;
    for i in 0..=200 {
        let v = s.eval(i as f32 / 200.0);
        assert!(v >= prev - 1e-6 && (0.0..=1.0).contains(&v));
        prev = v;
    }
    assert!(s.eval(0.25) < 0.2 && s.eval(0.75) > 0.85);
}

#[test]
fn chroma_key_removes_green_keeps_red() {
    let mut img = Image::new(4, 1);
    img.set_px(0, 0, [0.0, 1.0, 0.0, 1.0]);
    img.set_px(1, 0, [0.1, 0.85, 0.15, 1.0]);
    img.set_px(2, 0, [1.0, 0.0, 0.0, 1.0]);
    img.set_px(3, 0, [0.8, 0.6, 0.5, 1.0]); // skin-ish
    run_default("chroma_key", &mut img);
    assert!(img.px(0, 0)[3] < 0.01);
    assert!(img.px(1, 0)[3] < 0.05);
    assert!(img.px(2, 0)[3] > 0.99 && img.px(2, 0)[0] > 0.95);
    assert!(img.px(3, 0)[3] > 0.99);
    // spill suppression: a greenish grey loses its green cast
    let mut g = Image::filled(1, 1, [0.5, 0.65, 0.5, 1.0]);
    run_default("chroma_key", &mut g);
    let p = g.px(0, 0);
    if p[3] > 0.0 {
        assert!(p[1] / p[3] < 0.6);
    }
}

#[test]
fn mask_feather_is_monotonic() {
    for id in ["mask_rect", "mask_ellipse", "mask_polygon"] {
        let mut img = Image::filled(200, 100, [1.0, 1.0, 1.0, 1.0]);
        let e = with(id, &[("feather", num(40.0))]);
        run(id, &mut img, &e, 0.0);
        let row: Vec<f32> = (100..200).map(|x| img.px(x, 50)[3]).collect();
        assert!(row[0] > 0.99, "{id} centre {}", row[0]);
        assert!(row[99] < 0.01, "{id} edge {}", row[99]);
        for i in 1..row.len() {
            assert!(row[i] <= row[i - 1] + 1e-5, "{id} not monotonic at {i}");
        }
        // there is a real soft zone
        assert!(row.iter().filter(|v| **v > 0.05 && **v < 0.95).count() > 15, "{id}");
        // invert flips it
        let mut inv = Image::filled(200, 100, [1.0, 1.0, 1.0, 1.0]);
        run(id, &mut inv, &with(id, &[("feather", num(40.0)), ("invert", Param::Bool(true))]), 0.0);
        assert!((inv.px(150, 50)[3] + img.px(150, 50)[3] - 1.0).abs() < 1e-4);
    }
}

#[test]
fn histogram_counts_and_stats() {
    let img = card(123, 77);
    let h = scopes::histogram(&img, 0);
    assert_eq!(h.total, 123 * 77);
    for ch in [&h.r, &h.g, &h.b, &h.luma] {
        assert_eq!(ch.iter().map(|&v| v as u64).sum::<u64>(), 123 * 77);
    }
    let big = Image::filled(1920, 1080, [0.5, 0.5, 0.5, 1.0]);
    let hb = scopes::histogram(&big, 100_000);
    assert!(hb.total <= 100_000 && hb.total > 50_000);
    assert_eq!(hb.luma[128], hb.total as u32);
    let s = scopes::stats(&big, 0);
    assert!((s.avg_luma - 0.5).abs() < 1e-4 && s.clip_high_pct == 0.0 && s.clip_low_pct == 0.0);
    let white = Image::filled(10, 10, [1.0; 4]);
    assert!((scopes::stats(&white, 0).clip_high_pct - 100.0).abs() < 1e-4);
    let pic = scopes::render_histogram(&h, 256, 100, scopes::HistogramMode::Rgb);
    assert_eq!(pic.data.len(), 256 * 100 * 4);
}

#[test]
fn vectorscope_grey_at_centre() {
    let grey = Image::filled(50, 50, [0.5, 0.5, 0.5, 1.0]);
    let size = 64;
    let d = scopes::vectorscope_density(&grey, size, 0);
    let (imax, _) = d.iter().enumerate().max_by_key(|(_, v)| **v).unwrap();
    let (x, y) = (imax % size as usize, imax / size as usize);
    assert!((x as i32 - 32).abs() <= 1 && (y as i32 - 32).abs() <= 1, "{x},{y}");
    assert_eq!(d.iter().map(|&v| v as u64).sum::<u64>(), 2500);
    // red lands up-right of centre (positive Cr, slightly negative Cb)
    let p = scopes::vectorscope_point([1.0, 0.0, 0.0], 100);
    assert!(p[1] < 50.0 - 20.0);
    let v = scopes::vectorscope(&grey, 128, 0);
    assert_eq!(v.data.len(), 128 * 128 * 4);
    for m in [scopes::WaveformMode::Luma, scopes::WaveformMode::RgbParade, scopes::WaveformMode::RgbOverlay] {
        let w = scopes::waveform(&card(80, 60), 300, 128, m, 0);
        assert_eq!((w.width, w.height), (300, 128));
    }
}

#[test]
fn presets_reference_real_effects() {
    let p = super::effect_presets();
    assert!(p.len() >= 8);
    for (name, stack) in &p {
        for e in stack {
            let d = effect_def(&e.kind).unwrap_or_else(|| panic!("preset {name}: unknown {}", e.kind));
            for k in e.params.keys() {
                assert!(d.params.iter().any(|pd| &pd.key == k), "preset {name}: {} has no param {k}", e.kind);
            }
            let mut img = card(32, 24);
            run(&e.kind, &mut img, e, 0.3);
            assert_valid(&e.kind, &img, 32, 24);
        }
    }
    for (id, _, stack) in crate::lut::builtin_looks() {
        for e in stack {
            let d = effect_def(&e.kind).unwrap();
            for k in e.params.keys() {
                assert!(d.params.iter().any(|pd| &pd.key == k), "look {id}: {} has no param {k}", e.kind);
            }
        }
    }
}

#[test]
fn defaults_are_meaningful() {
    // every non-generator effect should visibly change the card at defaults
    // (except pure no-op-by-default tools)
    let noop = ["curves", "color_correct", "lift_gamma_gain", "hsl_adjust", "lut", "channel_mixer", "color_balance", "white_balance", "offset", "mask_polygon", "alpha_threshold"];
    let ids: Vec<String> = registry().read().effects.keys().cloned().collect();
    for id in ids.iter().filter(|i| !noop.contains(&i.as_str())) {
        let img0 = card(64, 48);
        let mut img = img0.clone();
        run_default(id, &mut img);
        assert_ne!(img, img0, "{id} does nothing at defaults");
    }
    let _ = seed_of("x");
}

#[test]
#[ignore]
fn perf_1080p() {
    let mut img = card(1920, 1080);
    let t = std::time::Instant::now();
    super::gaussian_blur(&mut img, 15.0);
    let g = t.elapsed();
    let e = with("gaussian_blur", &[("radius", num(30.0))]);
    let t = std::time::Instant::now();
    run("gaussian_blur", &mut img, &e, 0.0);
    let g2 = t.elapsed();
    let cc = with("color_correct", &[("exposure", num(0.5)), ("contrast", num(0.2)), ("saturation", num(1.2)), ("shadows", num(0.2))]);
    let t = std::time::Instant::now();
    run("color_correct", &mut img, &cc, 0.0);
    let c = t.elapsed();
    let t = std::time::Instant::now();
    let _ = scopes::waveform(&img, 512, 256, scopes::WaveformMode::RgbParade, scopes::DEFAULT_SAMPLES);
    let _ = scopes::vectorscope(&img, 256, scopes::DEFAULT_SAMPLES);
    let s = t.elapsed();
    println!("gaussian sigma15 {g:?}, gaussian r30 effect {g2:?}, color_correct {c:?}, scopes {s:?}");
    let mut timings = Vec::new();
    let ids: Vec<String> = registry().read().effects.keys().cloned().collect();
    for id in ids {
        let mut im = card(1920, 1080);
        let t = std::time::Instant::now();
        run_default(&id, &mut im);
        timings.push((t.elapsed(), id));
    }
    timings.sort();
    for (d, id) in timings.iter().rev().take(15) {
        println!("{id:24} {d:?}");
    }
}
