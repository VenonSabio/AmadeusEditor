//! Project data model. Plain serializable data; editing logic lives in `edit`.
//!
//! Times are seconds (f64). Positions are in sequence pixels measured from the
//! frame centre. Colours are sRGB floats 0..1 with straight alpha.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::anim::{Anim, Interp};

pub const PROJECT_VERSION: u32 = 1;

pub fn new_id(prefix: &str) -> String {
    let u = uuid::Uuid::new_v4().simple().to_string();
    format!("{prefix}{}", &u[..12])
}

pub type Color = [f32; 4];

// ---------------------------------------------------------------- parameters

/// A typed, possibly animated, effect/transition parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Param {
    Num(Anim<f64>),
    Color(Anim<Color>),
    Vec2(Anim<[f64; 2]>),
    Bool(bool),
    Text(String),
    /// Curve control points (x,y in 0..1), e.g. colour curves.
    Curve(Vec<[f32; 2]>),
}

impl Param {
    pub fn num(&self, t: f64) -> f64 {
        match self {
            Param::Num(a) => a.at(t),
            Param::Bool(b) => *b as i32 as f64,
            _ => 0.0,
        }
    }
    pub fn color(&self, t: f64) -> Color {
        match self {
            Param::Color(a) => a.at(t),
            _ => [1.0; 4],
        }
    }
    pub fn vec2(&self, t: f64) -> [f64; 2] {
        match self {
            Param::Vec2(a) => a.at(t),
            Param::Num(a) => {
                let v = a.at(t);
                [v, v]
            }
            _ => [0.0; 2],
        }
    }
    pub fn boolean(&self) -> bool {
        match self {
            Param::Bool(b) => *b,
            Param::Num(a) => a.at(0.0) != 0.0,
            _ => false,
        }
    }
    pub fn text(&self) -> &str {
        match self {
            Param::Text(s) => s,
            _ => "",
        }
    }
    pub fn is_animated(&self) -> bool {
        match self {
            Param::Num(a) => a.is_animated(),
            Param::Color(a) => a.is_animated(),
            Param::Vec2(a) => a.is_animated(),
            _ => false,
        }
    }
}

pub type Params = BTreeMap<String, Param>;

/// Helpers to read params with defaults.
pub trait ParamsExt {
    fn num_or(&self, k: &str, t: f64, d: f64) -> f64;
    fn color_or(&self, k: &str, t: f64, d: Color) -> Color;
    fn bool_or(&self, k: &str, d: bool) -> bool;
    fn text_or<'a>(&'a self, k: &str, d: &'a str) -> &'a str;
    fn curve(&self, k: &str) -> Option<&Vec<[f32; 2]>>;
}

impl ParamsExt for Params {
    fn num_or(&self, k: &str, t: f64, d: f64) -> f64 {
        self.get(k).map(|p| p.num(t)).unwrap_or(d)
    }
    fn color_or(&self, k: &str, t: f64, d: Color) -> Color {
        match self.get(k) {
            Some(Param::Color(a)) => a.at(t),
            _ => d,
        }
    }
    fn bool_or(&self, k: &str, d: bool) -> bool {
        self.get(k).map(|p| p.boolean()).unwrap_or(d)
    }
    fn text_or<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        match self.get(k) {
            Some(Param::Text(s)) => s,
            _ => d,
        }
    }
    fn curve(&self, k: &str) -> Option<&Vec<[f32; 2]>> {
        match self.get(k) {
            Some(Param::Curve(c)) => Some(c),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Effect {
    pub id: String,
    /// Registry id, e.g. "gaussian_blur", "color_correct", "audio.eq".
    pub kind: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default)]
    pub params: Params,
}

fn yes() -> bool {
    true
}

impl Effect {
    pub fn new(kind: &str) -> Self {
        Effect { id: new_id("fx"), kind: kind.into(), enabled: true, params: Params::new() }
    }
    pub fn with(mut self, k: &str, p: Param) -> Self {
        self.params.insert(k.into(), p);
        self
    }
}

// ---------------------------------------------------------------- clip parts

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Transform {
    pub x: Anim<f64>,
    pub y: Anim<f64>,
    pub scale: Anim<f64>,
    pub scale_x: Anim<f64>,
    pub scale_y: Anim<f64>,
    /// degrees, clockwise
    pub rotation: Anim<f64>,
    pub anchor_x: Anim<f64>,
    pub anchor_y: Anim<f64>,
    pub opacity: Anim<f64>,
    /// fractions of the source size
    pub crop_l: Anim<f64>,
    pub crop_r: Anim<f64>,
    pub crop_t: Anim<f64>,
    pub crop_b: Anim<f64>,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl Default for Transform {
    fn default() -> Self {
        Transform {
            x: 0.0.into(),
            y: 0.0.into(),
            scale: 1.0.into(),
            scale_x: 1.0.into(),
            scale_y: 1.0.into(),
            rotation: 0.0.into(),
            anchor_x: 0.0.into(),
            anchor_y: 0.0.into(),
            opacity: 1.0.into(),
            crop_l: 0.0.into(),
            crop_r: 0.0.into(),
            crop_t: 0.0.into(),
            crop_b: 0.0.into(),
            flip_h: false,
            flip_v: false,
        }
    }
}

impl Transform {
    pub fn is_identity(&self) -> bool {
        *self == Transform::default()
    }

    /// Mutable access by property name (used by the inspector, AI and templates).
    pub fn prop_mut(&mut self, name: &str) -> Option<&mut Anim<f64>> {
        Some(match name {
            "x" => &mut self.x,
            "y" => &mut self.y,
            "scale" => &mut self.scale,
            "scale_x" => &mut self.scale_x,
            "scale_y" => &mut self.scale_y,
            "rotation" => &mut self.rotation,
            "anchor_x" => &mut self.anchor_x,
            "anchor_y" => &mut self.anchor_y,
            "opacity" => &mut self.opacity,
            "crop_l" => &mut self.crop_l,
            "crop_r" => &mut self.crop_r,
            "crop_t" => &mut self.crop_t,
            "crop_b" => &mut self.crop_b,
            _ => return None,
        })
    }

    pub const PROPS: [&'static str; 13] = [
        "x", "y", "scale", "scale_x", "scale_y", "rotation", "anchor_x", "anchor_y", "opacity", "crop_l",
        "crop_r", "crop_t", "crop_b",
    ];

    pub fn for_each_anim(&mut self, mut f: impl FnMut(&mut Anim<f64>)) {
        for p in Self::PROPS {
            f(self.prop_mut(p).unwrap());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioProps {
    pub volume_db: Anim<f64>,
    /// -1 (left) .. 1 (right)
    pub pan: Anim<f64>,
    pub fade_in: f64,
    pub fade_out: f64,
    pub mute: bool,
    pub preserve_pitch: bool,
}

impl Default for AudioProps {
    fn default() -> Self {
        AudioProps { volume_db: 0.0.into(), pan: 0.0.into(), fade_in: 0.0, fade_out: 0.0, mute: false, preserve_pitch: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Align {
    Left,
    #[default]
    Center,
    Right,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Shadow {
    pub enabled: bool,
    pub color: Color,
    pub dx: f64,
    pub dy: f64,
    pub blur: f64,
}
impl Default for Shadow {
    fn default() -> Self {
        Shadow { enabled: false, color: [0.0, 0.0, 0.0, 0.7], dx: 4.0, dy: 4.0, blur: 6.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Glow {
    pub enabled: bool,
    pub color: Color,
    pub radius: f64,
    pub strength: f64,
}
impl Default for Glow {
    fn default() -> Self {
        Glow { enabled: false, color: [1.0, 0.86, 0.47, 1.0], radius: 12.0, strength: 1.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gradient {
    pub enabled: bool,
    pub color2: Color,
    /// degrees; 90 = top to bottom
    pub angle: f64,
}
impl Default for Gradient {
    fn default() -> Self {
        Gradient { enabled: false, color2: [1.0, 0.63, 0.0, 1.0], angle: 90.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextBackground {
    pub enabled: bool,
    pub color: Color,
    pub padding: f64,
    pub radius: f64,
}
impl Default for TextBackground {
    fn default() -> Self {
        TextBackground { enabled: false, color: [0.0, 0.0, 0.0, 0.63], padding: 18.0, radius: 10.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextAnim {
    /// none, fade, slide_up, slide_down, slide_left, slide_right, pop, zoom,
    /// typewriter, words, blur, bounce
    pub kind: String,
    pub duration: f64,
}
impl Default for TextAnim {
    fn default() -> Self {
        TextAnim { kind: "none".into(), duration: 0.4 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Highlight {
    pub enabled: bool,
    pub color: Color,
    pub scale: f64,
    /// "word" = colour the active word, "box" = box behind it
    pub mode: String,
    pub box_color: Color,
}
impl Default for Highlight {
    fn default() -> Self {
        Highlight { enabled: false, color: [1.0, 0.9, 0.0, 1.0], scale: 1.12, mode: "word".into(), box_color: [0.9, 0.1, 0.3, 1.0] }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextStyle {
    pub text: String,
    pub font_family: String,
    /// Path of an imported font file (TTF/OTF); takes precedence over family.
    pub font_file: Option<String>,
    pub size: Anim<f64>,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub color: Anim<Color>,
    pub align: Align,
    /// extra spacing between letters, in em/1000 (like tracking in DTP apps)
    pub tracking: f64,
    pub line_spacing: f64,
    /// wrap width in px; 0 = no wrapping
    pub box_width: f64,
    pub stroke_color: Color,
    pub stroke_width: f64,
    pub shadow: Shadow,
    pub glow: Glow,
    pub gradient: Gradient,
    pub background: TextBackground,
    pub anim_in: TextAnim,
    pub anim_out: TextAnim,
    /// Word timings (clip-local) for karaoke style captions.
    pub words: Option<Vec<Word>>,
    pub highlight: Highlight,
    pub uppercase: bool,
}

impl Default for TextStyle {
    fn default() -> Self {
        TextStyle {
            text: "Título".into(),
            font_family: "Segoe UI".into(),
            font_file: None,
            size: 96.0.into(),
            bold: true,
            italic: false,
            underline: false,
            color: Anim::Const([1.0, 1.0, 1.0, 1.0]),
            align: Align::Center,
            tracking: 0.0,
            line_spacing: 1.0,
            box_width: 0.0,
            stroke_color: [0.0, 0.0, 0.0, 1.0],
            stroke_width: 0.0,
            shadow: Shadow::default(),
            glow: Glow::default(),
            gradient: Gradient::default(),
            background: TextBackground::default(),
            anim_in: TextAnim::default(),
            anim_out: TextAnim::default(),
            words: None,
            highlight: Highlight::default(),
            uppercase: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    /// Registry id: "cross_dissolve", "dip_black", "wipe_left", "slide", "zoom", ...
    pub kind: String,
    pub duration: f64,
    #[serde(default)]
    pub params: Params,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Angle {
    pub media_id: String,
    /// source time aligned with multicam time 0
    pub offset: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Multicam {
    pub angles: Vec<Angle>,
    /// active angle index over clip-local time (hold keys)
    pub active: Anim<i64>,
    /// which angle feeds the audio
    pub audio_angle: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Marker {
    pub t: f64,
    #[serde(default)]
    pub name: String,
    #[serde(default = "marker_color")]
    pub color: Color,
    #[serde(default)]
    pub duration: f64,
}
fn marker_color() -> Color {
    [0.2, 0.7, 1.0, 1.0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ClipKind {
    #[default]
    Media,
    Text,
    Solid,
    Adjustment,
    Sequence,
    Multicam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    #[default]
    Fit,
    Fill,
    Stretch,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default, Hash)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Add,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    Difference,
    SoftLight,
    HardLight,
    ColorDodge,
    ColorBurn,
    Subtract,
}

impl BlendMode {
    pub const ALL: [BlendMode; 13] = [
        BlendMode::Normal,
        BlendMode::Add,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::Difference,
        BlendMode::SoftLight,
        BlendMode::HardLight,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::Subtract,
    ];
    pub fn label(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Add => "Adição",
            BlendMode::Multiply => "Multiplicar",
            BlendMode::Screen => "Tela",
            BlendMode::Overlay => "Sobrepor",
            BlendMode::Darken => "Escurecer",
            BlendMode::Lighten => "Clarear",
            BlendMode::Difference => "Diferença",
            BlendMode::SoftLight => "Luz suave",
            BlendMode::HardLight => "Luz forte",
            BlendMode::ColorDodge => "Subexposição de cor",
            BlendMode::ColorBurn => "Superexposição de cor",
            BlendMode::Subtract => "Subtrair",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Clip {
    pub id: String,
    pub kind: ClipKind,
    /// timeline position (s)
    pub start: f64,
    /// timeline length (s)
    pub duration: f64,
    /// source time at the clip start (s)
    pub source_in: f64,
    pub media_id: Option<String>,
    pub sequence_id: Option<String>,
    pub name: String,
    /// playback speed; animated = speed ramp; 0 = freeze frame
    pub speed: Anim<f64>,
    pub reverse: bool,
    pub enabled: bool,
    pub fit: Fit,
    pub blend: BlendMode,
    pub transform: Transform,
    pub effects: Vec<Effect>,
    pub audio: AudioProps,
    pub audio_effects: Vec<Effect>,
    /// video opacity fades (s)
    pub fade_in: f64,
    pub fade_out: f64,
    /// transition from the previous clip on the same track, ending at start+duration
    pub transition_in: Option<Transition>,
    pub text: Option<TextStyle>,
    pub color: Color,
    pub multicam: Option<Multicam>,
    pub group_id: Option<String>,
    /// clips with the same link id (video + its audio) move together
    pub link_id: Option<String>,
    pub label_color: Option<Color>,
    pub markers: Vec<Marker>,
}

impl Default for Clip {
    fn default() -> Self {
        Clip {
            id: new_id("c"),
            kind: ClipKind::Media,
            start: 0.0,
            duration: 1.0,
            source_in: 0.0,
            media_id: None,
            sequence_id: None,
            name: String::new(),
            speed: 1.0.into(),
            reverse: false,
            enabled: true,
            fit: Fit::Fit,
            blend: BlendMode::Normal,
            transform: Transform::default(),
            effects: vec![],
            audio: AudioProps::default(),
            audio_effects: vec![],
            fade_in: 0.0,
            fade_out: 0.0,
            transition_in: None,
            text: None,
            color: [0.0, 0.0, 0.0, 1.0],
            multicam: None,
            group_id: None,
            link_id: None,
            label_color: None,
            markers: vec![],
        }
    }
}

impl Clip {
    pub fn media(media_id: &str, name: &str, start: f64, duration: f64, source_in: f64) -> Clip {
        Clip { media_id: Some(media_id.into()), name: name.into(), start, duration, source_in, ..Default::default() }
    }

    pub fn text(text: &str, start: f64, duration: f64) -> Clip {
        let mut st = TextStyle::default();
        st.text = text.into();
        Clip { kind: ClipKind::Text, name: text.chars().take(32).collect(), start, duration, text: Some(st), ..Default::default() }
    }

    pub fn solid(color: Color, start: f64, duration: f64) -> Clip {
        Clip { kind: ClipKind::Solid, name: "Cor sólida".into(), start, duration, color, ..Default::default() }
    }

    pub fn adjustment(start: f64, duration: f64) -> Clip {
        Clip { kind: ClipKind::Adjustment, name: "Camada de ajuste".into(), start, duration, ..Default::default() }
    }

    pub fn end(&self) -> f64 {
        self.start + self.duration
    }

    pub fn contains(&self, t: f64) -> bool {
        t >= self.start && t < self.end()
    }

    /// Source media consumed over [0, local_t].
    pub fn source_offset(&self, local_t: f64) -> f64 {
        self.speed.integrate(local_t)
    }

    /// Total source span used by the clip.
    pub fn source_span(&self) -> f64 {
        self.speed.integrate(self.duration)
    }

    /// Source time for a timeline time `t`.
    pub fn source_time(&self, t: f64) -> f64 {
        let local = (t - self.start).clamp(0.0, self.duration);
        if self.reverse {
            self.source_in + self.source_span() - self.source_offset(local)
        } else {
            self.source_in + self.source_offset(local)
        }
    }

    /// Regenerate ids (for duplicates/paste).
    pub fn fresh_ids(&mut self) {
        self.id = new_id("c");
        for e in self.effects.iter_mut().chain(self.audio_effects.iter_mut()) {
            e.id = new_id("fx");
        }
    }

    pub fn is_visual(&self) -> bool {
        !matches!(self.kind, ClipKind::Media) || self.media_id.is_some()
    }

    /// Video opacity multiplier from fades at timeline time t.
    pub fn fade_factor(&self, t: f64) -> f64 {
        let local = t - self.start;
        let mut f = 1.0;
        if self.fade_in > 0.0 && local < self.fade_in {
            f *= (local / self.fade_in).clamp(0.0, 1.0);
        }
        if self.fade_out > 0.0 && local > self.duration - self.fade_out {
            f *= ((self.duration - local) / self.fade_out).clamp(0.0, 1.0);
        }
        f
    }

    pub fn display_name(&self) -> String {
        if !self.name.is_empty() {
            return self.name.clone();
        }
        match self.kind {
            ClipKind::Text => self.text.as_ref().map(|t| t.text.clone()).unwrap_or_default(),
            ClipKind::Solid => "Cor sólida".into(),
            ClipKind::Adjustment => "Ajuste".into(),
            ClipKind::Sequence => "Sequência aninhada".into(),
            ClipKind::Multicam => "Multicâmera".into(),
            ClipKind::Media => "Clipe".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrackKind {
    #[default]
    Video,
    Audio,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Track {
    pub id: String,
    pub kind: TrackKind,
    pub name: String,
    /// sorted by start, non-overlapping
    pub clips: Vec<Clip>,
    pub muted: bool,
    pub locked: bool,
    pub hidden: bool,
    pub solo: bool,
    pub volume_db: f64,
    pub pan: f64,
    pub effects: Vec<Effect>,
    pub height: f32,
    /// "", "subtitle", "music", "voice", "sfx", "text", "adjustment"
    pub role: String,
}

impl Default for Track {
    fn default() -> Self {
        Track {
            id: new_id("t"),
            kind: TrackKind::Video,
            name: String::new(),
            clips: vec![],
            muted: false,
            locked: false,
            hidden: false,
            solo: false,
            volume_db: 0.0,
            pan: 0.0,
            effects: vec![],
            height: 56.0,
            role: String::new(),
        }
    }
}

impl Track {
    pub fn new(kind: TrackKind, name: &str) -> Track {
        Track { kind, name: name.into(), ..Default::default() }
    }
    pub fn sort(&mut self) {
        self.clips.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    }
    pub fn clip_at(&self, t: f64) -> Option<&Clip> {
        // clips are sorted: binary search on start
        let i = self.clips.partition_point(|c| c.start <= t);
        if i == 0 {
            return None;
        }
        let c = &self.clips[i - 1];
        if c.contains(t) { Some(c) } else { None }
    }
    pub fn clip_index_at(&self, t: f64) -> Option<usize> {
        let i = self.clips.partition_point(|c| c.start <= t);
        if i == 0 {
            return None;
        }
        if self.clips[i - 1].contains(t) { Some(i - 1) } else { None }
    }
    /// Clips intersecting [t0, t1).
    pub fn clips_in(&self, t0: f64, t1: f64) -> impl Iterator<Item = &Clip> {
        let first = self.clips.partition_point(|c| c.end() <= t0);
        self.clips[first..].iter().take_while(move |c| c.start < t1).filter(move |c| c.end() > t0)
    }
    pub fn end(&self) -> f64 {
        self.clips.iter().map(|c| c.end()).fold(0.0, f64::max)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sequence {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub sample_rate: u32,
    /// video tracks listed bottom -> top, then audio tracks
    pub tracks: Vec<Track>,
    pub markers: Vec<Marker>,
    pub background: Color,
    pub master_volume_db: f64,
    pub master_effects: Vec<Effect>,
    pub in_point: Option<f64>,
    pub out_point: Option<f64>,
}

impl Default for Sequence {
    fn default() -> Self {
        Sequence {
            id: new_id("s"),
            name: "Sequência 1".into(),
            width: 1920,
            height: 1080,
            fps: 30.0,
            sample_rate: 48000,
            tracks: vec![],
            markers: vec![],
            background: [0.0, 0.0, 0.0, 1.0],
            master_volume_db: 0.0,
            master_effects: vec![],
            in_point: None,
            out_point: None,
        }
    }
}

impl Sequence {
    pub fn new(name: &str, width: u32, height: u32, fps: f64, vtracks: usize, atracks: usize) -> Sequence {
        let mut s = Sequence { name: name.into(), width, height, fps, ..Default::default() };
        for i in 0..vtracks {
            s.tracks.push(Track::new(TrackKind::Video, &format!("V{}", i + 1)));
        }
        for i in 0..atracks {
            s.tracks.push(Track::new(TrackKind::Audio, &format!("A{}", i + 1)));
        }
        s
    }
    pub fn duration(&self) -> f64 {
        self.tracks.iter().map(|t| t.end()).fold(0.0, f64::max)
    }
    pub fn frame_dur(&self) -> f64 {
        1.0 / self.fps
    }
    pub fn snap(&self, t: f64) -> f64 {
        (t * self.fps).round() / self.fps
    }
    pub fn frame_of(&self, t: f64) -> i64 {
        (t * self.fps + 1e-6).floor() as i64
    }
    pub fn video_tracks(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|t| t.kind == TrackKind::Video)
    }
    pub fn audio_tracks(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|t| t.kind == TrackKind::Audio)
    }
    pub fn track(&self, id: &str) -> Option<&Track> {
        self.tracks.iter().find(|t| t.id == id)
    }
    pub fn track_mut(&mut self, id: &str) -> Option<&mut Track> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }
    pub fn track_index(&self, id: &str) -> Option<usize> {
        self.tracks.iter().position(|t| t.id == id)
    }
    /// (track index, clip index)
    pub fn locate(&self, clip_id: &str) -> Option<(usize, usize)> {
        for (ti, t) in self.tracks.iter().enumerate() {
            if let Some(ci) = t.clips.iter().position(|c| c.id == clip_id) {
                return Some((ti, ci));
            }
        }
        None
    }
    pub fn clip(&self, clip_id: &str) -> Option<&Clip> {
        self.locate(clip_id).map(|(t, c)| &self.tracks[t].clips[c])
    }
    pub fn clip_mut(&mut self, clip_id: &str) -> Option<&mut Clip> {
        self.locate(clip_id).map(move |(t, c)| &mut self.tracks[t].clips[c])
    }
    pub fn all_clips(&self) -> impl Iterator<Item = (&Track, &Clip)> {
        self.tracks.iter().flat_map(|t| t.clips.iter().map(move |c| (t, c)))
    }
    pub fn timecode(&self, t: f64) -> String {
        timecode(t, self.fps)
    }
}

pub fn timecode(t: f64, fps: f64) -> String {
    let neg = t < 0.0;
    let t = t.abs();
    let fr = (t * fps + 1e-6).floor() as i64;
    let fpsi = fps.round().max(1.0) as i64;
    let f = fr % fpsi;
    let s = fr / fpsi;
    format!("{}{:02}:{:02}:{:02}:{:02}", if neg { "-" } else { "" }, s / 3600, (s / 60) % 60, s % 60, f)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    #[default]
    Video,
    Audio,
    Image,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaItem {
    pub id: String,
    pub path: String,
    pub kind: MediaKind,
    pub name: String,
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_video: bool,
    pub has_audio: bool,
    pub audio_channels: u32,
    pub sample_rate: u32,
    pub codec: String,
    pub size_bytes: u64,
    /// bin path, e.g. "Vídeos/B-roll"
    pub folder: String,
    pub tags: Vec<String>,
    pub proxy_path: Option<String>,
    pub offline: bool,
    pub rotation: i32,
    pub rating: u8,
    pub notes: String,
}

impl Default for MediaItem {
    fn default() -> Self {
        MediaItem {
            id: new_id("m"),
            path: String::new(),
            kind: MediaKind::Video,
            name: String::new(),
            duration: 0.0,
            width: 0,
            height: 0,
            fps: 0.0,
            has_video: false,
            has_audio: false,
            audio_channels: 0,
            sample_rate: 0,
            codec: String::new(),
            size_bytes: 0,
            folder: String::new(),
            tags: vec![],
            proxy_path: None,
            offline: false,
            rotation: 0,
            rating: 0,
            notes: String::new(),
        }
    }
}

impl MediaItem {
    /// Default clip length on the timeline (images get 5 s).
    pub fn default_clip_duration(&self) -> f64 {
        match self.kind {
            MediaKind::Image => 5.0,
            _ => self.duration.max(1.0 / 30.0),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectSettings {
    pub proxy_enabled: bool,
    /// preview render scale 0.25..1
    pub preview_scale: f64,
    pub snapping: bool,
    pub autosave_secs: u32,
    pub ripple_mode: bool,
}

impl Default for ProjectSettings {
    fn default() -> Self {
        ProjectSettings { proxy_enabled: false, preview_scale: 0.5, snapping: true, autosave_secs: 60, ripple_mode: false }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub version: u32,
    pub id: String,
    pub name: String,
    pub sequences: Vec<Sequence>,
    pub media: BTreeMap<String, MediaItem>,
    pub folders: Vec<String>,
    pub fonts: Vec<String>,
    pub luts: Vec<String>,
    pub active_sequence: String,
    pub settings: ProjectSettings,
    /// saved effect stacks: name -> effects
    pub effect_presets: BTreeMap<String, Vec<Effect>>,
}

impl Default for Project {
    fn default() -> Self {
        Project::new("Sem título", 1920, 1080, 30.0)
    }
}

impl Project {
    pub fn new(name: &str, width: u32, height: u32, fps: f64) -> Project {
        let seq = Sequence::new("Sequência 1", width, height, fps, 1, 1);
        Project {
            version: PROJECT_VERSION,
            id: new_id("p"),
            name: name.into(),
            active_sequence: seq.id.clone(),
            sequences: vec![seq],
            media: BTreeMap::new(),
            folders: vec![],
            fonts: vec![],
            luts: vec![],
            settings: ProjectSettings::default(),
            effect_presets: BTreeMap::new(),
        }
    }

    pub fn seq(&self) -> &Sequence {
        self.sequences.iter().find(|s| s.id == self.active_sequence).unwrap_or(&self.sequences[0])
    }

    pub fn seq_mut(&mut self) -> &mut Sequence {
        let id = self.active_sequence.clone();
        let i = self.sequences.iter().position(|s| s.id == id).unwrap_or(0);
        &mut self.sequences[i]
    }

    pub fn sequence(&self, id: &str) -> Option<&Sequence> {
        self.sequences.iter().find(|s| s.id == id)
    }

    pub fn sequence_mut(&mut self, id: &str) -> Option<&mut Sequence> {
        self.sequences.iter_mut().find(|s| s.id == id)
    }

    pub fn add_media(&mut self, m: MediaItem) -> String {
        let id = m.id.clone();
        self.media.insert(id.clone(), m);
        id
    }

    /// Set a keyframe or constant on a clip transform property at timeline time t.
    pub fn set_transform_prop(clip: &mut Clip, prop: &str, t: f64, v: f64, key: bool) -> bool {
        let local = t - clip.start;
        match clip.transform.prop_mut(prop) {
            Some(a) => {
                if key {
                    a.set_key(local, v, Interp::Linear)
                } else {
                    a.set(local, v)
                }
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_roundtrip() {
        let mut p = Project::default();
        let mut c = Clip::text("Olá", 1.0, 2.0);
        c.effects.push(Effect::new("gaussian_blur").with("radius", Param::Num(Anim::Const(4.0))));
        c.transform.x.set_key(0.0, -100.0, Interp::Ease);
        c.transform.x.set_key(1.0, 100.0, Interp::Linear);
        p.seq_mut().tracks[0].clips.push(c);
        let s = serde_json::to_string_pretty(&p).unwrap();
        let back: Project = serde_json::from_str(&s).unwrap();
        assert_eq!(back, p);
        let clip = &back.seq().tracks[0].clips[0];
        assert!((clip.transform.x.at(0.5) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn source_time_speed_reverse() {
        let mut c = Clip::media("m", "a", 10.0, 4.0, 2.0);
        assert!((c.source_time(11.0) - 3.0).abs() < 1e-9);
        c.speed = 2.0.into();
        assert!((c.source_time(11.0) - 4.0).abs() < 1e-9);
        assert!((c.source_span() - 8.0).abs() < 1e-9);
        c.reverse = true;
        assert!((c.source_time(10.0) - 10.0).abs() < 1e-9);
        assert!((c.source_time(14.0) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn track_lookup() {
        let mut t = Track::new(TrackKind::Video, "V1");
        t.clips.push(Clip::solid([1.0; 4], 0.0, 1.0));
        t.clips.push(Clip::solid([1.0; 4], 2.0, 1.0));
        assert!(t.clip_at(0.5).is_some());
        assert!(t.clip_at(1.5).is_none());
        assert_eq!(t.clip_index_at(2.5), Some(1));
        assert_eq!(t.clips_in(0.5, 2.1).count(), 2);
        assert_eq!(timecode(61.5, 30.0), "00:01:01:15");
    }
}
