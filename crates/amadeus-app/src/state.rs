//! Editor UI state that is not part of the project (playhead, selection,
//! zoom, tools...). Saved per session, never in the project file.

use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Select,
    Blade,
    Ripple,
    Roll,
    Slip,
    Slide,
    Hand,
}

impl Tool {
    pub const ALL: [Tool; 7] = [Tool::Select, Tool::Blade, Tool::Ripple, Tool::Roll, Tool::Slip, Tool::Slide, Tool::Hand];
    pub fn label(self) -> &'static str {
        match self {
            Tool::Select => "Seleção (V)",
            Tool::Blade => "Lâmina (C)",
            Tool::Ripple => "Ripple (B)",
            Tool::Roll => "Rolagem (N)",
            Tool::Slip => "Slip (Y)",
            Tool::Slide => "Slide (U)",
            Tool::Hand => "Mão (H)",
        }
    }
    pub fn icon(self) -> &'static str {
        match self {
            Tool::Select => "⬉",
            Tool::Blade => "✂",
            Tool::Ripple => "⇤",
            Tool::Roll => "⇔",
            Tool::Slip => "⇆",
            Tool::Slide => "⇄",
            Tool::Hand => "✋",
        }
    }
}

#[derive(Clone, Debug)]
pub struct EditorState {
    pub playhead: f64,
    pub playing: bool,
    /// shuttle speed for J/K/L
    pub rate: f64,
    pub selection: HashSet<String>,
    pub selected_track: Option<String>,
    pub tool: Tool,
    /// timeline zoom: pixels per second
    pub px_per_sec: f32,
    /// timeline horizontal scroll (seconds at left edge)
    pub scroll_t: f64,
    /// vertical scroll in px
    pub scroll_y: f32,
    pub snapping: bool,
    pub loop_play: bool,
    /// selected media in the browser
    pub media_selection: HashSet<String>,
    pub media_folder: String,
    pub media_search: String,
    pub status: String,
    pub status_time: f64,
    pub show_palette: bool,
    pub palette_query: String,
    pub preview_scale: f32,
    pub show_safe_areas: bool,
    /// clipboard: serialized clips (track kind index, clip)
    pub clipboard: Vec<(usize, amadeus_core::Clip)>,
}

impl Default for EditorState {
    fn default() -> Self {
        EditorState {
            playhead: 0.0,
            playing: false,
            rate: 1.0,
            selection: HashSet::new(),
            selected_track: None,
            tool: Tool::Select,
            px_per_sec: 60.0,
            scroll_t: 0.0,
            scroll_y: 0.0,
            snapping: true,
            loop_play: false,
            media_selection: HashSet::new(),
            media_folder: String::new(),
            media_search: String::new(),
            status: String::new(),
            status_time: 0.0,
            show_palette: false,
            palette_query: String::new(),
            preview_scale: 0.5,
            show_safe_areas: false,
            clipboard: vec![],
        }
    }
}

impl EditorState {
    pub fn selected_ids(&self) -> Vec<String> {
        self.selection.iter().cloned().collect()
    }
}
