//! Amadeus visual identity: dark professional theme.

use egui::{Color32, CornerRadius, Stroke, Visuals};

pub const BG_DARK: Color32 = Color32::from_rgb(18, 19, 23);
pub const PANEL: Color32 = Color32::from_rgb(26, 27, 33);
pub const HEADER: Color32 = Color32::from_rgb(34, 36, 44);
pub const LANE: Color32 = Color32::from_rgb(22, 23, 28);
pub const LANE_SEL: Color32 = Color32::from_rgb(28, 30, 38);
pub const BORDER: Color32 = Color32::from_rgb(48, 50, 60);
pub const BUTTON: Color32 = Color32::from_rgb(52, 55, 66);
pub const TEXT: Color32 = Color32::from_rgb(228, 230, 236);
pub const TEXT_DIM: Color32 = Color32::from_rgb(140, 145, 158);
/// Amadeus red (logo colour)
pub const ACCENT: Color32 = Color32::from_rgb(214, 58, 78);
pub const WARN: Color32 = Color32::from_rgb(255, 176, 72);
pub const DANGER: Color32 = Color32::from_rgb(190, 48, 60);
pub const OK: Color32 = Color32::from_rgb(90, 200, 130);
pub const SELECT: Color32 = Color32::from_rgb(255, 196, 64);
pub const PLAYHEAD: Color32 = Color32::from_rgb(255, 70, 80);
pub const KEYFRAME: Color32 = Color32::from_rgb(255, 214, 90);
pub const CLIP_VIDEO: Color32 = Color32::from_rgb(54, 96, 166);
pub const CLIP_AUDIO: Color32 = Color32::from_rgb(40, 128, 92);
pub const CLIP_TEXT: Color32 = Color32::from_rgb(150, 82, 170);
pub const CLIP_ADJUST: Color32 = Color32::from_rgb(120, 110, 60);
pub const CLIP_SOLID: Color32 = Color32::from_rgb(90, 90, 100);
pub const CLIP_NESTED: Color32 = Color32::from_rgb(170, 100, 50);

pub fn c32(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8, (c[3] * 255.0) as u8)
}

pub fn from_c32(c: Color32) -> [f32; 4] {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0]
}

pub fn apply(ctx: &egui::Context, ui_scale: f32) {
    let mut v = Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = BG_DARK;
    v.faint_bg_color = HEADER;
    v.selection.bg_fill = ACCENT.gamma_multiply(0.8);
    v.selection.stroke = Stroke::new(1.0, TEXT);
    v.hyperlink_color = ACCENT;
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.inactive.bg_fill = BUTTON;
    v.widgets.inactive.weak_bg_fill = BUTTON;
    v.widgets.hovered.bg_fill = Color32::from_rgb(70, 74, 88);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(70, 74, 88);
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT;
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = CornerRadius::same(4);
    }
    v.window_corner_radius = CornerRadius::same(6);
    ctx.set_visuals(v);
    ctx.set_zoom_factor(ui_scale);
}

/// Add Windows/Linux symbol + emoji fonts as fallbacks so icons like ◆ ▶ ⏮ 🔁 render.
pub fn install_fonts(ctx: &egui::Context) {
    let mut defs = egui::FontDefinitions::default();
    let cands = [
        "C:/Windows/Fonts/seguisym.ttf",
        "C:/Windows/Fonts/seguiemj.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
        "/System/Library/Fonts/Apple Symbols.ttf",
    ];
    for (i, path) in cands.iter().enumerate() {
        if let Ok(bytes) = std::fs::read(path) {
            let name = format!("fallback{i}");
            defs.font_data.insert(name.clone(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
            for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                defs.families.entry(fam).or_default().push(name.clone());
            }
        }
    }
    ctx.set_fonts(defs);
}
