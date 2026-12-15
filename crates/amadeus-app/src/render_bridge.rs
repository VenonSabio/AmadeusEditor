//! Glue to the render engine (fonts, presets).

use amadeus_core::model::Effect;

pub fn system_fonts() -> Vec<String> {
    amadeus_render::text::list_system_fonts()
}

/// Load a font file; returns its family name.
pub fn register_font(path: &str) -> anyhow::Result<String> {
    amadeus_render::text::register_font_file(path)
}

pub fn builtin_presets() -> Vec<(String, Vec<Effect>)> {
    amadeus_render::effects::effect_presets()
}
