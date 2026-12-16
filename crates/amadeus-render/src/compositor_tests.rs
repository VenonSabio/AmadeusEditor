//! Compositor tests (solids, images written as BMP files, text, nesting,
//! transitions, blend modes). Included from `compositor.rs`.

use super::*;
use crate::registry::{registry, EffectDef};
use amadeus_core::model::{Angle, Multicam, Transition};
use amadeus_core::{Anim, Interp};

fn project(w: u32, h: u32) -> Project {
    let mut p = Project::new("teste", w, h, 30.0);
    // these tests stack clips on three video tracks
    let seq = p.seq_mut();
    while seq.tracks.iter().filter(|t| t.kind == amadeus_core::model::TrackKind::Video).count() < 3 {
        seq.add_track(amadeus_core::model::TrackKind::Video);
    }
    seq.background = [0.0, 0.0, 0.0, 1.0];
    p
}

fn render(p: &Project, t: f64, w: u32, h: u32) -> Image {
    let c = Compositor::new();
    let pool = MediaPool::default();
    c.render(p, &p.active_sequence.clone(), t, w, h, &pool)
}

fn close(a: [f32; 4], b: [f32; 4], tol: f32) -> bool {
    (0..4).all(|i| (a[i] - b[i]).abs() <= tol)
}

#[track_caller]
fn assert_px(img: &Image, x: u32, y: u32, want: [f32; 4], tol: f32) {
    let got = img.px(x, y);
    assert!(close(got, want, tol), "pixel ({x},{y}) = {got:?}, want {want:?}");
}

/// Write a 24-bit BMP; `f(x, y)` gives RGB 0..255.
fn write_bmp(path: &std::path::Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) {
    let row = (w * 3).div_ceil(4) * 4;
    let size = 54 + row * h;
    let mut d = Vec::with_capacity(size as usize);
    d.extend_from_slice(b"BM");
    d.extend_from_slice(&size.to_le_bytes());
    d.extend_from_slice(&0u32.to_le_bytes());
    d.extend_from_slice(&54u32.to_le_bytes());
    d.extend_from_slice(&40u32.to_le_bytes());
    d.extend_from_slice(&(w as i32).to_le_bytes());
    d.extend_from_slice(&(h as i32).to_le_bytes());
    d.extend_from_slice(&1u16.to_le_bytes());
    d.extend_from_slice(&24u16.to_le_bytes());
    d.extend_from_slice(&0u32.to_le_bytes());
    d.extend_from_slice(&(row * h).to_le_bytes());
    d.extend_from_slice(&2835u32.to_le_bytes());
    d.extend_from_slice(&2835u32.to_le_bytes());
    d.extend_from_slice(&0u32.to_le_bytes());
    d.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..h).rev() {
        let start = d.len();
        for x in 0..w {
            let [r, g, b] = f(x, y);
            d.extend_from_slice(&[b, g, r]);
        }
        while d.len() - start < row as usize {
            d.push(0);
        }
    }
    std::fs::write(path, d).unwrap();
}

fn image_media(p: &mut Project, path: &std::path::Path, w: u32, h: u32) -> String {
    let m = MediaItem {
        path: path.to_string_lossy().to_string(),
        kind: MediaKind::Image,
        name: "img".into(),
        width: w,
        height: h,
        has_video: true,
        ..Default::default()
    };
    p.add_media(m)
}

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

#[test]
fn affine_roundtrip() {
    let m = Affine::translate(3.0, -2.0).then(Affine::rotate(30.0)).then(Affine::scale(2.0, 0.5));
    let inv = m.invert().unwrap();
    let (x, y) = m.apply(5.0, 7.0);
    let (bx, by) = inv.apply(x, y);
    assert!((bx - 5.0).abs() < 1e-9 && (by - 7.0).abs() < 1e-9);
    // clockwise on a y-down screen: +x axis goes to +y
    let (x, y) = Affine::rotate(90.0).apply(1.0, 0.0);
    assert!(x.abs() < 1e-12 && (y - 1.0).abs() < 1e-12);
}

#[test]
fn background_and_track_order() {
    let mut p = project(64, 32);
    p.seq_mut().background = [0.2, 0.3, 0.4, 1.0];
    let img = render(&p, 0.0, 64, 32);
    assert_px(&img, 10, 10, [0.2, 0.3, 0.4, 1.0], 1e-6);

    p.seq_mut().tracks[0].clips.push(Clip::solid(RED, 0.0, 2.0));
    p.seq_mut().tracks[1].clips.push(Clip::solid(GREEN, 0.0, 2.0));
    assert_px(&render(&p, 1.0, 64, 32), 32, 16, GREEN, 1e-6);
    // hidden top track -> bottom shows
    p.seq_mut().tracks[1].hidden = true;
    assert_px(&render(&p, 1.0, 64, 32), 32, 16, RED, 1e-6);
    p.seq_mut().tracks[1].hidden = false;
    // disabled clip skipped
    p.seq_mut().tracks[1].clips[0].enabled = false;
    assert_px(&render(&p, 1.0, 64, 32), 32, 16, RED, 1e-6);
    // outside the clips -> background
    assert_px(&render(&p, 3.0, 64, 32), 5, 5, [0.2, 0.3, 0.4, 1.0], 1e-6);
    // unknown sequence -> transparent
    let pool = MediaPool::default();
    let img = Compositor::new().render(&p, "nope", 0.0, 8, 8, &pool);
    assert_eq!(img.px(0, 0), [0.0; 4]);
}

#[test]
fn transform_math_on_solids() {
    let mut p = project(200, 100);
    let mut c = Clip::solid(RED, 0.0, 1.0);
    c.transform.scale = 0.5.into();
    p.seq_mut().tracks[0].clips.push(c);
    let img = render(&p, 0.0, 200, 100);
    // covers x 50..150, y 25..75
    assert_px(&img, 51, 26, RED, 1e-5);
    assert_px(&img, 148, 73, RED, 1e-5);
    assert_px(&img, 48, 50, BLACK, 1e-5);
    assert_px(&img, 100, 23, BLACK, 1e-5);
    // edge pixel exactly on the boundary is fully in (no half-covered pixel)
    assert_px(&img, 50, 50, RED, 1e-4);
    assert_px(&img, 49, 50, BLACK, 1e-4);

    // position
    p.seq_mut().tracks[0].clips[0].transform.x = 30.0.into();
    p.seq_mut().tracks[0].clips[0].transform.y = (-10.0).into();
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 81, 16, RED, 1e-5);
    assert_px(&img, 78, 50, BLACK, 1e-5);
    assert_px(&img, 178, 50, RED, 1e-5);

    // rotation 90 deg: 100x50 becomes 50x100
    let c = &mut p.seq_mut().tracks[0].clips[0];
    c.transform.x = 0.0.into();
    c.transform.y = 0.0.into();
    c.transform.rotation = 90.0.into();
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 100, 2, RED, 1e-4);
    assert_px(&img, 77, 50, RED, 1e-4);
    assert_px(&img, 72, 50, BLACK, 1e-4);
    assert_px(&img, 130, 50, BLACK, 1e-4);

    // 45 deg: a pixel near the rotated corner is partially covered (AA)
    p.seq_mut().tracks[0].clips[0].transform.rotation = 45.0.into();
    let img = render(&p, 0.0, 200, 100);
    let partial = img.data.chunks(4).filter(|px| px[0] > 0.05 && px[0] < 0.95).count();
    assert!(partial > 50, "anti-aliased edges expected, got {partial}");

    // anchor: anchor (50, 0) with scale 0.5 shifts left by 25
    let c = &mut p.seq_mut().tracks[0].clips[0];
    c.transform.rotation = 0.0.into();
    c.transform.anchor_x = 50.0.into();
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 27, 50, RED, 1e-5);
    assert_px(&img, 23, 50, BLACK, 1e-5);
    assert_px(&img, 127, 50, BLACK, 1e-5);

    // scale_x / scale_y and crop
    let c = &mut p.seq_mut().tracks[0].clips[0];
    c.transform.anchor_x = 0.0.into();
    c.transform.scale = 1.0.into();
    c.transform.scale_x = 0.5.into();
    c.transform.crop_t = 0.5.into();
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 60, 70, RED, 1e-5);
    assert_px(&img, 60, 30, BLACK, 1e-5);
    assert_px(&img, 40, 70, BLACK, 1e-5);

    // opacity
    let c = &mut p.seq_mut().tracks[0].clips[0];
    c.transform.crop_t = 0.0.into();
    c.transform.opacity = 0.25.into();
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 100, 50, [0.25, 0.0, 0.0, 1.0], 1e-5);
    p.seq_mut().tracks[0].clips[0].transform.opacity = 0.0.into();
    assert_px(&render(&p, 0.0, 200, 100), 100, 50, BLACK, 0.0);
}

#[test]
fn animated_position_follows_keyframes() {
    let mut p = project(200, 100);
    let mut c = Clip::solid(RED, 0.0, 2.0);
    c.transform.scale = 0.1.into();
    c.transform.x.set_key(0.0, -50.0, Interp::Linear);
    c.transform.x.set_key(2.0, 50.0, Interp::Linear);
    p.seq_mut().tracks[0].clips.push(c);
    let img = render(&p, 1.0, 200, 100);
    assert_px(&img, 100, 50, RED, 1e-5);
    let img = render(&p, 0.5, 200, 100);
    assert_px(&img, 75, 50, RED, 1e-5);
    assert_px(&img, 100, 50, BLACK, 1e-5);
}

#[test]
fn image_fit_modes_flip_and_crop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lr.bmp");
    // left half red, right half blue, 100x100
    write_bmp(&path, 100, 100, |x, _| if x < 50 { [255, 0, 0] } else { [0, 0, 255] });
    let mut p = project(200, 100);
    let mid = image_media(&mut p, &path, 100, 100);
    p.seq_mut().tracks[0].clips.push(Clip::media(&mid, "img", 0.0, 5.0, 0.0));

    // Fit: 100x100 centred -> x 50..150
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 60, 50, RED, 1e-5);
    assert_px(&img, 140, 50, BLUE, 1e-5);
    assert_px(&img, 40, 50, BLACK, 1e-5);
    // Fill: 200x200 -> left half red
    p.seq_mut().tracks[0].clips[0].fit = Fit::Fill;
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 10, 5, RED, 1e-5);
    assert_px(&img, 190, 95, BLUE, 1e-5);
    // Stretch: 200x100
    p.seq_mut().tracks[0].clips[0].fit = Fit::Stretch;
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 98, 50, RED, 1e-5);
    assert_px(&img, 102, 50, BLUE, 1e-5);
    // None at half preview: 100x100 native -> 50x50 on a 100x50 output
    p.seq_mut().tracks[0].clips[0].fit = Fit::None;
    let img = render(&p, 0.0, 100, 50);
    assert_px(&img, 27, 25, RED, 1e-5);
    assert_px(&img, 73, 25, BLUE, 1e-5);
    assert_px(&img, 23, 25, BLACK, 1e-5);
    // flip
    p.seq_mut().tracks[0].clips[0].fit = Fit::Fit;
    p.seq_mut().tracks[0].clips[0].transform.flip_h = true;
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 60, 50, BLUE, 1e-5);
    assert_px(&img, 140, 50, RED, 1e-5);
    // crop right half away (crop is in source space, applied before the flip)
    p.seq_mut().tracks[0].clips[0].transform.flip_h = false;
    p.seq_mut().tracks[0].clips[0].transform.crop_r = 0.5.into();
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 60, 50, RED, 1e-5);
    assert_px(&img, 140, 50, BLACK, 1e-5);
}

#[test]
fn blend_modes_match_hand_computed_values() {
    let cb = [0.6f32, 0.2, 0.9];
    let cs = [0.3f32, 0.7, 0.5];
    let table: [(BlendMode, [f32; 3]); 13] = [
        (BlendMode::Normal, [0.3, 0.7, 0.5]),
        (BlendMode::Add, [0.9, 0.9, 1.0]),
        (BlendMode::Subtract, [0.3, 0.0, 0.4]),
        (BlendMode::Multiply, [0.18, 0.14, 0.45]),
        (BlendMode::Screen, [0.72, 0.76, 0.95]),
        (BlendMode::Overlay, [0.44, 0.28, 0.9]),
        (BlendMode::Darken, [0.3, 0.2, 0.5]),
        (BlendMode::Lighten, [0.6, 0.7, 0.9]),
        (BlendMode::Difference, [0.3, 0.5, 0.4]),
        (BlendMode::HardLight, [0.36, 0.52, 0.9]),
        (BlendMode::SoftLight, [0.504, 0.2992, 0.9]),
        (BlendMode::ColorDodge, [0.6 / 0.7, 0.2 / 0.3, 1.0]),
        (BlendMode::ColorBurn, [0.0, 0.0, 0.8]),
    ];
    assert_eq!(table.len(), BlendMode::ALL.len());
    for (mode, want) in table {
        // opaque over opaque: exactly B(cb, cs)
        let o = blend_pixel(mode, [cb[0], cb[1], cb[2], 1.0], [cs[0], cs[1], cs[2], 1.0]);
        assert!(close(o, [want[0], want[1], want[2], 1.0], 1e-5), "{mode:?}: {o:?} want {want:?}");
        // at 50% opacity: half B, half backdrop
        let half = blend_pixel(mode, [cb[0], cb[1], cb[2], 1.0], [cs[0] * 0.5, cs[1] * 0.5, cs[2] * 0.5, 0.5]);
        for i in 0..3 {
            assert!((half[i] - (0.5 * cb[i] + 0.5 * want[i])).abs() < 1e-5, "{mode:?} half {half:?}");
        }
        // over a transparent backdrop every mode is plain source-over
        let t = blend_pixel(mode, [0.0; 4], [0.15, 0.35, 0.25, 0.5]);
        assert!(close(t, [0.15, 0.35, 0.25, 0.5], 1e-6), "{mode:?} on transparent: {t:?}");
    }

    // through the renderer: bottom solid cb, top solid cs with the mode
    for (mode, want) in [(BlendMode::Multiply, [0.18, 0.14, 0.45]), (BlendMode::Screen, [0.72, 0.76, 0.95])] {
        let mut p = project(16, 16);
        p.seq_mut().tracks[0].clips.push(Clip::solid([cb[0], cb[1], cb[2], 1.0], 0.0, 1.0));
        let mut top = Clip::solid([cs[0], cs[1], cs[2], 1.0], 0.0, 1.0);
        top.blend = mode;
        p.seq_mut().tracks[1].clips.push(top);
        assert_px(&render(&p, 0.0, 16, 16), 8, 8, [want[0], want[1], want[2], 1.0], 1e-5);
    }
}

#[test]
fn fades_scale_opacity() {
    let mut p = project(16, 16);
    let mut c = Clip::solid([1.0, 1.0, 1.0, 1.0], 0.0, 4.0);
    c.fade_in = 1.0;
    c.fade_out = 2.0;
    p.seq_mut().tracks[0].clips.push(c);
    assert_px(&render(&p, 0.0, 16, 16), 8, 8, BLACK, 1e-6);
    assert_px(&render(&p, 0.5, 16, 16), 8, 8, [0.5, 0.5, 0.5, 1.0], 1e-5);
    assert_px(&render(&p, 2.0, 16, 16), 8, 8, [1.0; 4], 1e-5);
    assert_px(&render(&p, 3.5, 16, 16), 8, 8, [0.25, 0.25, 0.25, 1.0], 1e-5);
}

fn register_test_effects() {
    let mut r = registry().write();
    r.register_effect(EffectDef {
        id: "test_invert".into(),
        label: "Inverter (teste)".into(),
        category: "Teste".into(),
        params: vec![],
        apply: Arc::new(|img: &mut Image, _ctx: &FxContext| {
            for px in img.data.chunks_exact_mut(4) {
                let a = px[3];
                px[0] = a - px[0];
                px[1] = a - px[1];
                px[2] = a - px[2];
            }
        }),
        pad: 0.0,
    });
    // paints a 1 px frame around the layer: needs padding to be visible
    r.register_effect(EffectDef {
        id: "test_outline".into(),
        label: "Contorno (teste)".into(),
        category: "Teste".into(),
        params: vec![],
        apply: Arc::new(|img: &mut Image, ctx: &FxContext| {
            assert!(ctx.scale > 0.0);
            let src = img.clone();
            let (w, h) = (img.width as i64, img.height as i64);
            let reach = (10.0 * ctx.scale).round() as i64;
            for y in 0..h {
                for x in 0..w {
                    if src.px(x as u32, y as u32)[3] > 0.0 {
                        continue;
                    }
                    let near = (-reach..=reach).any(|d| src.fetch(x + d, y, false)[3] > 0.5 || src.fetch(x, y + d, false)[3] > 0.5);
                    if near {
                        img.set_px(x as u32, y as u32, [0.0, 1.0, 0.0, 1.0]);
                    }
                }
            }
        }),
        pad: 10.0,
    });
}

#[test]
fn clip_effects_and_padding() {
    register_test_effects();
    let mut p = project(200, 100);
    let mut c = Clip::solid([0.25, 0.5, 1.0, 1.0], 0.0, 1.0);
    c.transform.scale = 0.5.into();
    c.effects.push(Effect::new("test_invert"));
    c.effects.push(Effect::new("unknown_effect_id"));
    p.seq_mut().tracks[0].clips.push(c);
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 100, 50, [0.75, 0.5, 0.0, 1.0], 1e-5);
    // disabled effects do nothing
    p.seq_mut().tracks[0].clips[0].effects[0].enabled = false;
    assert_px(&render(&p, 0.0, 200, 100), 100, 50, [0.25, 0.5, 1.0, 1.0], 1e-5);
    // padded effect draws outside the original layer (x 50..150): 10 seq px * scale 0.5 = 5 px
    p.seq_mut().tracks[0].clips[0].effects = vec![Effect::new("test_outline")];
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 47, 50, GREEN, 1e-4);
    assert_px(&img, 40, 50, BLACK, 1e-4);
    // at half preview scale the outline is half as wide in output pixels
    let img = render(&p, 0.0, 100, 50);
    assert_px(&img, 24, 25, GREEN, 1e-4);
    assert_px(&img, 21, 25, BLACK, 1e-4);
}

#[test]
fn adjustment_layer_affects_only_below() {
    register_test_effects();
    let mut p = project(32, 16);
    p.seq_mut().tracks[0].clips.push(Clip::solid([0.2, 0.4, 0.6, 1.0], 0.0, 2.0));
    let mut adj = Clip::adjustment(0.0, 2.0);
    adj.effects.push(Effect::new("test_invert"));
    p.seq_mut().tracks[1].clips.push(adj);
    let mut top = Clip::solid(RED, 0.0, 2.0);
    top.transform.scale_x = 0.25.into();
    p.seq_mut().tracks[2].clips.push(top);
    let img = render(&p, 1.0, 32, 16);
    assert_px(&img, 2, 8, [0.8, 0.6, 0.4, 1.0], 1e-5);
    assert_px(&img, 16, 8, RED, 1e-5);
    // opacity mixes the adjusted result
    p.seq_mut().tracks[1].clips[0].transform.opacity = 0.5.into();
    assert_px(&render(&p, 1.0, 32, 16), 2, 8, [0.5, 0.5, 0.5, 1.0], 1e-5);
}

#[test]
fn nested_sequence_renders_at_local_time() {
    let mut p = project(200, 100);
    let mut inner = Sequence::new("Interna", 100, 50, 30.0, 1, 0);
    inner.tracks[0].clips.push(Clip::solid(RED, 0.0, 1.0));
    inner.tracks[0].clips.push(Clip::solid(BLUE, 1.0, 1.0));
    let inner_id = inner.id.clone();
    p.sequences.push(inner);
    let c = Clip { kind: ClipKind::Sequence, sequence_id: Some(inner_id.clone()), start: 0.0, duration: 2.0, source_in: 0.5, ..Default::default() };
    p.seq_mut().tracks[0].clips.push(c);
    // inner time 0.5 -> red, scaled 2x to fill the frame
    let img = render(&p, 0.0, 200, 100);
    assert_px(&img, 1, 1, RED, 1e-5);
    assert_px(&img, 198, 98, RED, 1e-5);
    // inner time 1.5 -> blue
    assert_px(&render(&p, 1.0, 200, 100), 100, 50, BLUE, 1e-5);
    // inner empty time is transparent: outer background shows
    let c = &mut p.seq_mut().tracks[0].clips[0];
    c.source_in = 5.0;
    assert_px(&render(&p, 0.0, 200, 100), 100, 50, BLACK, 1e-6);
    // self-nesting is cut by the depth limit instead of recursing forever
    let outer_id = p.active_sequence.clone();
    let self_clip = Clip { kind: ClipKind::Sequence, sequence_id: Some(outer_id), start: 0.0, duration: 2.0, ..Default::default() };
    p.seq_mut().tracks[1].clips.push(self_clip);
    let _ = render(&p, 0.0, 40, 20);
}

#[test]
fn transitions_between_adjacent_clips() {
    let mut p = project(32, 16);
    let a = Clip::solid(RED, 0.0, 1.0);
    let mut b = Clip::solid(BLUE, 1.0, 1.0);
    b.transition_in = Some(Transition { kind: "cross_dissolve".into(), duration: 0.5, params: Default::default() });
    p.seq_mut().tracks[0].clips.push(a);
    p.seq_mut().tracks[0].clips.push(b);
    assert_px(&render(&p, 0.99, 32, 16), 16, 8, RED, 1e-6);
    assert_px(&render(&p, 1.0, 32, 16), 16, 8, RED, 1e-5);
    assert_px(&render(&p, 1.25, 32, 16), 16, 8, [0.5, 0.0, 0.5, 1.0], 1e-5);
    assert_px(&render(&p, 1.5, 32, 16), 16, 8, BLUE, 1e-6);
    // no outgoing clip: B dissolves in from transparent over the background
    p.seq_mut().tracks[0].clips.remove(0);
    assert_px(&render(&p, 1.25, 32, 16), 16, 8, [0.0, 0.0, 0.5, 1.0], 1e-5);
    // unknown transition: plain cut
    p.seq_mut().tracks[0].clips[0].transition_in.as_mut().unwrap().kind = "nao_existe".into();
    assert_px(&render(&p, 1.25, 32, 16), 16, 8, BLUE, 1e-6);
}

#[test]
fn transition_extends_outgoing_media_into_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g.bmp");
    write_bmp(&path, 8, 8, |_, _| [0, 255, 0]);
    let mut p = project(32, 16);
    let mid = image_media(&mut p, &path, 8, 8);
    let mut a = Clip::media(&mid, "a", 0.0, 1.0, 0.0);
    a.fit = Fit::Stretch;
    let mut b = Clip::solid(BLUE, 1.0, 1.0);
    b.transition_in = Some(Transition { kind: "wipe".into(), duration: 1.0, params: Default::default() });
    p.seq_mut().tracks[0].clips.push(a);
    p.seq_mut().tracks[0].clips.push(b);
    // wipe moving left: the right side shows B first, the left keeps A (extended past its end)
    let img = render(&p, 1.5, 32, 16);
    assert_px(&img, 1, 8, GREEN, 1e-5);
    assert_px(&img, 30, 8, BLUE, 1e-5);
}

#[test]
fn text_clip_renders_with_colour() {
    let mut p = project(320, 180);
    let mut c = Clip::text("Olá", 0.0, 2.0);
    let st = c.text.as_mut().unwrap();
    st.font_family = "Arial".into();
    st.size = 60.0.into();
    st.color = Anim::Const([0.0, 1.0, 0.0, 1.0]);
    p.seq_mut().tracks[0].clips.push(c);
    let img = render(&p, 1.0, 320, 180);
    let green: Vec<(u32, u32)> = (0..180u32)
        .flat_map(|y| (0..320u32).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let px = img.px(x, y);
            px[1] > 0.99 && px[0] < 0.01 && px[2] < 0.01
        })
        .collect();
    assert!(green.len() > 150, "green pixels: {}", green.len());
    // centred on the frame
    let cx = green.iter().map(|p| p.0 as f64).sum::<f64>() / green.len() as f64;
    let cy = green.iter().map(|p| p.1 as f64).sum::<f64>() / green.len() as f64;
    assert!((cx - 160.0).abs() < 25.0 && (cy - 90.0).abs() < 25.0, "centroid {cx} {cy}");
    // moving the clip moves the text
    p.seq_mut().tracks[0].clips[0].transform.x = 100.0.into();
    let img2 = render(&p, 1.0, 320, 180);
    let n_right = (0..180u32).flat_map(|y| (200..320u32).map(move |x| (x, y))).filter(|&(x, y)| img2.px(x, y)[1] > 0.99).count();
    assert!(n_right > 100);
    // fade-in animation halves nothing at t = 0
    let st = p.seq_mut().tracks[0].clips[0].text.as_mut().unwrap();
    st.anim_in = amadeus_core::model::TextAnim { kind: "fade".into(), duration: 0.5 };
    let img3 = render(&p, 0.0, 320, 180);
    assert!(img3.data.chunks(4).all(|px| px[1] < 1e-6));
}

#[test]
fn multicam_switches_angles() {
    let dir = tempfile::tempdir().unwrap();
    let pr = dir.path().join("r.bmp");
    let pg = dir.path().join("g.bmp");
    write_bmp(&pr, 4, 4, |_, _| [255, 0, 0]);
    write_bmp(&pg, 4, 4, |_, _| [0, 255, 0]);
    let mut p = project(16, 16);
    let r = image_media(&mut p, &pr, 4, 4);
    let g = image_media(&mut p, &pg, 4, 4);
    let mut active = Anim::Const(0i64);
    active.set_key(0.0, 0, Interp::Hold);
    active.set_key(1.0, 1, Interp::Hold);
    let c = Clip {
        kind: ClipKind::Multicam,
        start: 0.0,
        duration: 2.0,
        multicam: Some(Multicam { angles: vec![Angle { media_id: r, offset: 0.0 }, Angle { media_id: g, offset: 0.0 }], active, audio_angle: 0 }),
        ..Default::default()
    };
    p.seq_mut().tracks[0].clips.push(c);
    assert_px(&render(&p, 0.5, 16, 16), 8, 8, RED, 1e-5);
    assert_px(&render(&p, 1.5, 16, 16), 8, 8, GREEN, 1e-5);
}

fn scene(dir: &std::path::Path) -> Project {
    let path = dir.join("grad.bmp");
    write_bmp(&path, 160, 90, |x, y| [(x * 255 / 159) as u8, (y * 255 / 89) as u8, 128]);
    let mut p = project(400, 200);
    let mid = image_media(&mut p, &path, 160, 90);
    let mut m = Clip::media(&mid, "grad", 0.0, 5.0, 0.0);
    m.transform.scale = 0.7.into();
    m.transform.rotation = 12.0.into();
    m.transform.x = (-40.0).into();
    p.seq_mut().tracks[0].clips.push(m);
    let mut s = Clip::solid([0.9, 0.8, 0.1, 1.0], 0.0, 5.0);
    s.transform.scale = 0.3.into();
    s.transform.x = 120.0.into();
    s.transform.rotation = (-20.0).into();
    s.blend = BlendMode::Screen;
    p.seq_mut().tracks[1].clips.push(s);
    let mut t = Clip::text("Amadeus", 0.0, 5.0);
    let st = t.text.as_mut().unwrap();
    st.font_family = "Arial".into();
    st.size = 40.0.into();
    st.stroke_width = 3.0;
    t.transform.y = 60.0.into();
    p.seq_mut().tracks[2].clips.push(t);
    p
}

#[test]
fn preview_scale_is_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let p = scene(dir.path());
    let full = render(&p, 1.0, 400, 200);
    let half = render(&p, 1.0, 200, 100);
    // box-downscale the full render and compare
    let mut total = 0.0f64;
    for y in 0..100u32 {
        for x in 0..200u32 {
            let mut acc = [0.0f32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let q = full.px(x * 2 + dx, y * 2 + dy);
                for c in 0..4 {
                    acc[c] += q[c] * 0.25;
                }
            }
            let h = half.px(x, y);
            total += (0..4).map(|c| (acc[c] - h[c]).abs() as f64).sum::<f64>();
        }
    }
    let mean = total / (200.0 * 100.0 * 4.0);
    assert!(mean < 0.02, "mean abs diff {mean}");
}

#[test]
#[ignore]
fn perf_1080p_five_layers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.bmp");
    write_bmp(&path, 1920, 1080, |x, y| [(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]);
    let mut p = project(1920, 1080);
    let mid = image_media(&mut p, &path, 1920, 1080);
    let seq = p.seq_mut();
    for i in 0..5 {
        while seq.tracks.iter().filter(|t| t.kind == TrackKind::Video).count() <= i {
            seq.tracks.insert(0, amadeus_core::model::Track::new(TrackKind::Video, "V"));
        }
    }
    let vids: Vec<usize> = seq.tracks.iter().enumerate().filter(|(_, t)| t.kind == TrackKind::Video).map(|(i, _)| i).collect();
    for (k, &ti) in vids.iter().take(5).enumerate() {
        let mut c = Clip::media(&mid, "big", 0.0, 10.0, 0.0);
        c.transform.scale = (1.0 - k as f64 * 0.12).into();
        c.transform.rotation = (k as f64 * 7.0).into();
        c.transform.x = (k as f64 * 40.0 - 80.0).into();
        c.transform.opacity = 0.8.into();
        c.blend = [BlendMode::Normal, BlendMode::Screen, BlendMode::Multiply, BlendMode::Overlay, BlendMode::Normal][k];
        seq.tracks[ti].clips.push(c);
    }
    let comp = Compositor::new();
    let pool = MediaPool::default();
    let id = p.active_sequence.clone();
    let _ = comp.render(&p, &id, 0.0, 1920, 1080, &pool);
    let n = 20;
    let t0 = std::time::Instant::now();
    for i in 0..n {
        let img = comp.render(&p, &id, i as f64 * 0.04, 1920, 1080, &pool);
        assert_eq!(img.width, 1920);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let t1 = std::time::Instant::now();
    for i in 0..n {
        let _ = comp.render(&p, &id, i as f64 * 0.04, 960, 540, &pool);
    }
    let ms_half = t1.elapsed().as_secs_f64() * 1000.0 / n as f64;
    println!("1080p, 5 transformed image layers: {ms:.2} ms/frame; 540p preview: {ms_half:.2} ms/frame");
}
