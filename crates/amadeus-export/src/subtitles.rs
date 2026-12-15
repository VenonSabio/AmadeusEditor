//! Subtitle files: SRT, WebVTT and ASS/SSA, read and written.
//!
//! Readers are forgiving: UTF-8/UTF-16 BOMs, Latin-1 files, CRLF or CR line
//! ends, missing cue numbers, `,` or `.` before the milliseconds, hours
//! omitted, extra spaces. Formatting tags are removed from the text; the
//! alignment (`{\an8}`, VTT `line:`/`align:`, ASS styles) and ASS `\pos`
//! are kept in [`SubtitleCue::align`] / [`SubtitleCue::pos`].

use std::path::Path;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubtitleCue {
    /// seconds
    pub start: f64,
    pub end: f64,
    /// plain text, lines separated by '\n'
    pub text: String,
    /// ASS style name or WebVTT voice
    pub style: Option<String>,
    /// numpad alignment 1..9 (2 = bottom centre, 8 = top centre)
    pub align: Option<u8>,
    /// ASS `\pos(x, y)` in script resolution
    pub pos: Option<(f32, f32)>,
}

/// An ASS/SSA style (the fields an editor needs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubtitleStyle {
    pub name: String,
    pub font: String,
    pub size: f32,
    /// RGBA
    pub primary: [u8; 4],
    pub outline_color: [u8; 4],
    pub back_color: [u8; 4],
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub outline: f32,
    pub shadow: f32,
    /// numpad alignment 1..9
    pub alignment: u8,
    pub margin_l: i32,
    pub margin_r: i32,
    pub margin_v: i32,
}

impl Default for SubtitleStyle {
    fn default() -> Self {
        SubtitleStyle {
            name: "Default".into(),
            font: "Arial".into(),
            size: 48.0,
            primary: [255, 255, 255, 255],
            outline_color: [0, 0, 0, 255],
            back_color: [0, 0, 0, 128],
            bold: false,
            italic: false,
            underline: false,
            outline: 2.0,
            shadow: 1.0,
            alignment: 2,
            margin_l: 20,
            margin_r: 20,
            margin_v: 40,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubtitleFormat {
    Srt,
    Vtt,
    Ass,
}

impl SubtitleFormat {
    pub fn from_path(path: &Path) -> Option<SubtitleFormat> {
        match path.extension()?.to_string_lossy().to_lowercase().as_str() {
            "srt" => Some(SubtitleFormat::Srt),
            "vtt" | "webvtt" => Some(SubtitleFormat::Vtt),
            "ass" | "ssa" => Some(SubtitleFormat::Ass),
            _ => None,
        }
    }
    /// Guess from the content.
    pub fn detect(text: &str) -> SubtitleFormat {
        let t = text.trim_start_matches('\u{feff}').trim_start();
        if t.starts_with("WEBVTT") {
            SubtitleFormat::Vtt
        } else if t.starts_with("[Script Info]") || t.contains("\nDialogue:") || t.contains("[Events]") {
            SubtitleFormat::Ass
        } else {
            SubtitleFormat::Srt
        }
    }
}

/// Cues plus styles (styles only come from ASS/SSA).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubtitleDoc {
    pub cues: Vec<SubtitleCue>,
    pub styles: Vec<SubtitleStyle>,
    /// ASS PlayResX/PlayResY
    pub play_res: Option<(u32, u32)>,
}

// ------------------------------------------------------------ text helpers

/// Bytes -> text: BOMs, UTF-16, UTF-8, else Windows-1252/Latin-1.
pub fn decode_text(bytes: &[u8]) -> String {
    if let Some(b) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(b).into_owned();
    }
    let utf16 = |b: &[u8], le: bool| -> String {
        let units: Vec<u16> = b.chunks_exact(2).map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect();
        String::from_utf16_lossy(&units)
    };
    if let Some(b) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        return utf16(b, true);
    }
    if let Some(b) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        return utf16(b, false);
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => bytes.iter().map(|&b| cp1252(b)).collect(),
    }
}

fn cp1252(b: u8) -> char {
    const HI: [u16; 32] = [
        0x20AC, 0x81, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x8D, 0x017D, 0x8F, 0x90, 0x2018,
        0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x9D, 0x017E, 0x0178,
    ];
    if (0x80..0xA0).contains(&b) {
        char::from_u32(HI[(b - 0x80) as usize] as u32).unwrap_or('?')
    } else {
        b as char
    }
}

fn normalize(text: &str) -> String {
    text.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n")
}

/// "01:02:03,456", "02:03.456", "1:02:03.45", "3.5" -> seconds.
pub fn parse_timestamp(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let parts: Vec<&str> = s.split(':').map(|p| p.trim()).collect();
    if parts.len() > 3 {
        return None;
    }
    let (secs_part, rest) = parts.split_last()?;
    let sp = secs_part.replace(',', ".");
    let (whole, frac) = match sp.split_once('.') {
        Some((w, f)) => (w, f),
        None => (sp.as_str(), ""),
    };
    if !whole.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) || whole.is_empty() {
        return None;
    }
    let mut t: f64 = whole.parse::<f64>().ok()?;
    if !frac.is_empty() {
        t += format!("0.{frac}").parse::<f64>().ok()?;
    }
    let mut mul = 60.0;
    for p in rest.iter().rev() {
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        t += p.parse::<f64>().ok()? * mul;
        mul *= 60.0;
    }
    Some(t)
}

fn split_ms(t: f64) -> (u64, u64, u64, u64) {
    let ms = (t.max(0.0) * 1000.0).round() as u64;
    (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

fn fmt_srt_time(t: f64) -> String {
    let (h, m, s, ms) = split_ms(t);
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn fmt_vtt_time(t: f64) -> String {
    let (h, m, s, ms) = split_ms(t);
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

fn fmt_ass_time(t: f64) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    format!("{}:{:02}:{:02}.{:02}", cs / 360_000, cs / 6000 % 60, cs / 100 % 60, cs % 100)
}

/// Remove `<...>` tags and decode the basic HTML entities.
fn strip_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for (i, c) in s.char_indices() {
        match c {
            // a '<' only opens a tag when a '>' closes it on the same line ("<3" stays)
            '<' if !in_tag && s[i..].split('\n').next().is_some_and(|l| l.contains('>')) => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", "\u{a0}").replace("&lrm;", "").replace("&rlm;", "").replace("&amp;", "&")
}

/// Override blocks `{...}`: returns text without them plus \an / \a / \pos.
fn strip_ass_overrides(s: &str) -> (String, Option<u8>, Option<(f32, f32)>) {
    let mut out = String::with_capacity(s.len());
    let mut align = None;
    let mut pos = None;
    let mut rest = s;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let Some(j) = after.find('}') else {
            out.push_str(&rest[i..]);
            rest = "";
            break;
        };
        let block = &after[..j];
        for tag in block.split('\\').skip(1) {
            let tag = tag.trim();
            if let Some(v) = tag.strip_prefix("an") {
                if let Ok(a) = v.trim().parse::<u8>() {
                    if (1..=9).contains(&a) {
                        align = Some(a);
                    }
                }
            } else if let Some(v) = tag.strip_prefix("pos(") {
                let v = v.trim_end_matches(')');
                let mut it = v.split(',').map(|x| x.trim().parse::<f32>());
                if let (Some(Ok(x)), Some(Ok(y))) = (it.next(), it.next()) {
                    pos = Some((x, y));
                }
            } else if let Some(v) = tag.strip_prefix('a') {
                if let Ok(a) = v.trim().parse::<u8>() {
                    align = Some(legacy_align(a));
                }
            }
        }
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    (out, align, pos)
}

/// SSA v4 alignment (1-3 bottom, 5-7 top, 9-11 middle) -> numpad.
fn legacy_align(a: u8) -> u8 {
    match a {
        9..=11 => a - 5,
        5..=7 => a + 2,
        1..=3 => a,
        _ => 2,
    }
}

// ------------------------------------------------------------ SRT

pub fn parse_srt(text: &str) -> Vec<SubtitleCue> {
    let text = normalize(text);
    let lines: Vec<&str> = text.lines().collect();
    let timing: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].contains("-->")).collect();
    let mut cues = Vec::new();
    for (k, &li) in timing.iter().enumerate() {
        let Some((a, b)) = lines[li].split_once("-->") else { continue };
        // VTT-style settings may follow the end time
        let b = b.split_whitespace().next().unwrap_or("");
        let (Some(start), Some(end)) = (parse_timestamp(a), parse_timestamp(b)) else { continue };
        let stop = timing.get(k + 1).copied().unwrap_or(lines.len());
        let mut body: Vec<&str> = Vec::new();
        for l in &lines[li + 1..stop] {
            if l.trim().is_empty() {
                break;
            }
            body.push(l);
        }
        // a cue number right before the next timing line is not text
        if stop < lines.len() && body.len() + li + 1 == stop {
            if let Some(last) = body.last() {
                if last.trim().chars().all(|c| c.is_ascii_digit()) {
                    body.pop();
                }
            }
        }
        let raw = body.join("\n");
        let (t, align, pos) = strip_ass_overrides(&raw);
        let t = strip_html(&t);
        cues.push(SubtitleCue { start, end: end.max(start), text: t.trim_end().to_string(), style: None, align, pos });
    }
    cues
}

pub fn write_srt(cues: &[SubtitleCue]) -> String {
    let mut s = String::new();
    for (i, c) in cues.iter().enumerate() {
        s += &format!("{}\n{} --> {}\n", i + 1, fmt_srt_time(c.start), fmt_srt_time(c.end));
        if let Some(a) = c.align.filter(|a| *a != 2) {
            s += &format!("{{\\an{a}}}");
        }
        s += c.text.trim_end();
        s += "\n\n";
    }
    s
}

// ------------------------------------------------------------ WebVTT

fn vtt_align(settings: &str) -> Option<u8> {
    let mut top = None;
    let mut horiz = None;
    for kv in settings.split_whitespace() {
        let Some((k, v)) = kv.split_once(':') else { continue };
        match k {
            "line" => {
                let v = v.split(',').next().unwrap_or("");
                top = if let Some(p) = v.strip_suffix('%') {
                    p.parse::<f32>().ok().map(|p| if p < 34.0 { 2 } else if p < 67.0 { 1 } else { 0 })
                } else {
                    v.parse::<i32>().ok().map(|n| if n >= 0 && n <= 3 { 2 } else { 0 })
                };
            }
            "align" => {
                horiz = match v {
                    "start" | "left" => Some(1),
                    "end" | "right" => Some(3),
                    _ => Some(2),
                }
            }
            _ => {}
        }
    }
    if top.is_none() && horiz.is_none() {
        return None;
    }
    let h = horiz.unwrap_or(2);
    // row: 0 bottom, 1 middle, 2 top
    Some(h + 3 * top.unwrap_or(0))
}

pub fn parse_vtt(text: &str) -> Vec<SubtitleCue> {
    let text = normalize(text);
    let mut cues = Vec::new();
    let blocks = text.split("\n\n");
    for (bi, block) in blocks.enumerate() {
        let block = block.trim_matches('\n');
        if block.is_empty() {
            continue;
        }
        let first = block.lines().next().unwrap_or("");
        if bi == 0 && first.starts_with("WEBVTT") && !block.contains("-->") {
            continue;
        }
        if first.starts_with("NOTE") || first.starts_with("STYLE") || first.starts_with("REGION") {
            continue;
        }
        let lines: Vec<&str> = block.lines().collect();
        let Some(ti) = lines.iter().position(|l| l.contains("-->")) else { continue };
        let (a, rest) = lines[ti].split_once("-->").unwrap();
        let rest = rest.trim();
        let (b, settings) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        let (Some(start), Some(end)) = (parse_timestamp(a), parse_timestamp(b)) else { continue };
        let raw = lines[ti + 1..].join("\n");
        let style = raw.find("<v").and_then(|i| {
            let r = &raw[i + 2..];
            let r = r.strip_prefix(|c: char| c == ' ' || c == '.').map(|_| r).unwrap_or(r);
            let end = r.find('>')?;
            let name = r[..end].trim_start_matches(|c: char| c != ' ').trim();
            if name.is_empty() {
                None
            } else {
                Some(name.to_string())
            }
        });
        let (t, an, pos) = strip_ass_overrides(&raw);
        let t = strip_html(&t);
        cues.push(SubtitleCue { start, end: end.max(start), text: t.trim_end().to_string(), style, align: an.or_else(|| vtt_align(settings)), pos });
    }
    cues
}

pub fn write_vtt(cues: &[SubtitleCue]) -> String {
    let mut s = String::from("WEBVTT\n\n");
    for c in cues {
        s += &format!("{} --> {}", fmt_vtt_time(c.start), fmt_vtt_time(c.end));
        if let Some(a) = c.align.filter(|a| *a != 2) {
            let row = (a - 1) / 3;
            let col = (a - 1) % 3;
            s += match row {
                2 => " line:0",
                1 => " line:50%",
                _ => "",
            };
            s += match col {
                0 => " align:start",
                2 => " align:end",
                _ => " align:center",
            };
        }
        s += "\n";
        let esc = c.text.trim_end().replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        match &c.style {
            Some(v) => s += &format!("<v {v}>{esc}"),
            None => s += &esc,
        }
        s += "\n\n";
    }
    s
}

// ------------------------------------------------------------ ASS / SSA

fn parse_ass_color(s: &str) -> Option<[u8; 4]> {
    let s = s.trim();
    // "&HAABBGGRR" (hex) or a decimal number (SSA v4)
    let v = match s.strip_prefix("&H").or_else(|| s.strip_prefix("&h")) {
        Some(h) => u32::from_str_radix(h.trim_end_matches('&'), 16).ok()?,
        None => s.parse::<i64>().ok()? as u32,
    };
    let (a, b, g, r) = ((v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8);
    Some([r, g, b, 255 - a])
}

fn fmt_ass_color(c: [u8; 4]) -> String {
    format!("&H{:02X}{:02X}{:02X}{:02X}", 255 - c[3], c[2], c[1], c[0])
}

fn ass_bool(s: &str) -> bool {
    s.trim() != "0" && !s.trim().is_empty()
}

struct AssSections {
    styles: Vec<SubtitleStyle>,
    cues: Vec<SubtitleCue>,
    play_res: (Option<u32>, Option<u32>),
}

fn parse_ass_all(text: &str) -> AssSections {
    let text = normalize(text);
    let mut section = String::new();
    let mut style_fmt: Vec<String> = vec![];
    let mut event_fmt: Vec<String> = vec![];
    let mut legacy = false;
    let mut out = AssSections { styles: vec![], cues: vec![], play_res: (None, None) };
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') && l.ends_with(']') {
            section = l.to_lowercase();
            if section == "[v4 styles]" {
                legacy = true;
            }
            continue;
        }
        let Some((key, val)) = l.split_once(':') else { continue };
        let key = key.trim();
        let val = val.trim_start();
        match section.as_str() {
            "[script info]" => match key {
                "PlayResX" => out.play_res.0 = val.trim().parse().ok(),
                "PlayResY" => out.play_res.1 = val.trim().parse().ok(),
                "ScriptType" if val.to_lowercase().contains("v4.00") && !val.contains('+') => legacy = true,
                _ => {}
            },
            "[v4+ styles]" | "[v4 styles]" => {
                if key == "Format" {
                    style_fmt = val.split(',').map(|s| s.trim().to_lowercase()).collect();
                } else if key == "Style" {
                    let fields: Vec<&str> = val.splitn(style_fmt.len().max(1), ',').collect();
                    let get = |name: &str| style_fmt.iter().position(|f| f == name).and_then(|i| fields.get(i)).map(|s| s.trim());
                    let mut st = SubtitleStyle::default();
                    if let Some(v) = get("name") {
                        st.name = v.to_string();
                    }
                    if let Some(v) = get("fontname") {
                        st.font = v.to_string();
                    }
                    if let Some(v) = get("fontsize").and_then(|v| v.parse().ok()) {
                        st.size = v;
                    }
                    if let Some(c) = get("primarycolour").and_then(parse_ass_color) {
                        st.primary = c;
                    }
                    if let Some(c) = get("outlinecolour").or(get("tertiarycolour")).and_then(parse_ass_color) {
                        st.outline_color = c;
                    }
                    if let Some(c) = get("backcolour").and_then(parse_ass_color) {
                        st.back_color = c;
                    }
                    st.bold = get("bold").map(ass_bool).unwrap_or(false);
                    st.italic = get("italic").map(ass_bool).unwrap_or(false);
                    st.underline = get("underline").map(ass_bool).unwrap_or(false);
                    if let Some(v) = get("outline").and_then(|v| v.parse().ok()) {
                        st.outline = v;
                    }
                    if let Some(v) = get("shadow").and_then(|v| v.parse().ok()) {
                        st.shadow = v;
                    }
                    if let Some(v) = get("alignment").and_then(|v| v.parse::<u8>().ok()) {
                        st.alignment = if legacy { legacy_align(v) } else { v.clamp(1, 9) };
                    }
                    if let Some(v) = get("marginl").and_then(|v| v.parse().ok()) {
                        st.margin_l = v;
                    }
                    if let Some(v) = get("marginr").and_then(|v| v.parse().ok()) {
                        st.margin_r = v;
                    }
                    if let Some(v) = get("marginv").and_then(|v| v.parse().ok()) {
                        st.margin_v = v;
                    }
                    out.styles.push(st);
                }
            }
            "[events]" => {
                if key == "Format" {
                    event_fmt = val.split(',').map(|s| s.trim().to_lowercase()).collect();
                } else if key == "Dialogue" {
                    if event_fmt.is_empty() {
                        event_fmt = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
                            .iter()
                            .map(|s| s.to_string())
                            .collect();
                    }
                    let fields: Vec<&str> = val.splitn(event_fmt.len(), ',').collect();
                    let get = |name: &str| event_fmt.iter().position(|f| f == name).and_then(|i| fields.get(i)).copied();
                    let (Some(start), Some(end)) = (get("start").and_then(parse_timestamp), get("end").and_then(parse_timestamp)) else { continue };
                    let raw = get("text").unwrap_or("");
                    let (t, align, pos) = strip_ass_overrides(raw);
                    let t = t.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", "\u{a0}");
                    let style = get("style").map(|s| s.trim().trim_start_matches('*').to_string()).filter(|s| !s.is_empty());
                    out.cues.push(SubtitleCue { start, end: end.max(start), text: t, style, align, pos });
                }
            }
            _ => {}
        }
    }
    // cues without explicit alignment inherit their style's
    for c in out.cues.iter_mut() {
        if c.align.is_none() {
            if let Some(st) = out.styles.iter().find(|s| Some(&s.name) == c.style.as_ref()) {
                if st.alignment != 2 {
                    c.align = Some(st.alignment);
                }
            }
        }
    }
    out
}

/// Dialogue lines of an ASS/SSA script (styles: [`parse_ass_styles`]).
pub fn parse_ass(text: &str) -> Vec<SubtitleCue> {
    parse_ass_all(text).cues
}

pub fn parse_ass_styles(text: &str) -> Vec<SubtitleStyle> {
    parse_ass_all(text).styles
}

/// ASS script with the given styles (a Default style is added when missing).
pub fn write_ass(cues: &[SubtitleCue], styles: &[SubtitleStyle], play_res: (u32, u32)) -> String {
    let mut s = String::new();
    s += "[Script Info]\n; Amadeus Editor\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n";
    s += &format!("PlayResX: {}\nPlayResY: {}\n\n", play_res.0, play_res.1);
    s += "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n";
    let mut all: Vec<SubtitleStyle> = styles.to_vec();
    if !all.iter().any(|st| st.name == "Default") {
        all.insert(0, SubtitleStyle::default());
    }
    for st in &all {
        s += &format!(
            "Style: {},{},{},{},&H000000FF,{},{},{},{},{},0,100,100,0,0,1,{},{},{},{},{},{},1\n",
            st.name.replace(',', ";"),
            st.font.replace(',', ";"),
            st.size,
            fmt_ass_color(st.primary),
            fmt_ass_color(st.outline_color),
            fmt_ass_color(st.back_color),
            if st.bold { -1 } else { 0 },
            if st.italic { -1 } else { 0 },
            if st.underline { -1 } else { 0 },
            st.outline,
            st.shadow,
            st.alignment,
            st.margin_l,
            st.margin_r,
            st.margin_v
        );
    }
    s += "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";
    for c in cues {
        let style = c.style.clone().unwrap_or_else(|| "Default".into());
        let style_align = all.iter().find(|st| st.name == style).map(|st| st.alignment).unwrap_or(2);
        let mut tags = String::new();
        if let Some(a) = c.align.filter(|a| *a != style_align) {
            tags += &format!("\\an{a}");
        }
        if let Some((x, y)) = c.pos {
            tags += &format!("\\pos({x},{y})");
        }
        let text = c.text.trim_end().replace('\n', "\\N");
        let text = if tags.is_empty() { text } else { format!("{{{tags}}}{text}") };
        s += &format!("Dialogue: 0,{},{},{},,0,0,0,,{}\n", fmt_ass_time(c.start), fmt_ass_time(c.end), style.replace(',', ";"), text);
    }
    s
}

// ------------------------------------------------------------ files

/// Parse text in the given (or detected) format.
pub fn parse(text: &str, format: Option<SubtitleFormat>) -> SubtitleDoc {
    match format.unwrap_or_else(|| SubtitleFormat::detect(text)) {
        SubtitleFormat::Srt => SubtitleDoc { cues: parse_srt(text), ..Default::default() },
        SubtitleFormat::Vtt => SubtitleDoc { cues: parse_vtt(text), ..Default::default() },
        SubtitleFormat::Ass => {
            let a = parse_ass_all(text);
            let play_res = match a.play_res {
                (Some(x), Some(y)) => Some((x, y)),
                _ => None,
            };
            SubtitleDoc { cues: a.cues, styles: a.styles, play_res }
        }
    }
}

pub fn write(doc: &SubtitleDoc, format: SubtitleFormat) -> String {
    match format {
        SubtitleFormat::Srt => write_srt(&doc.cues),
        SubtitleFormat::Vtt => write_vtt(&doc.cues),
        SubtitleFormat::Ass => write_ass(&doc.cues, &doc.styles, doc.play_res.unwrap_or((1920, 1080))),
    }
}

pub fn load(path: &Path) -> Result<SubtitleDoc> {
    let bytes = std::fs::read(path)?;
    let text = decode_text(&bytes);
    let fmt = SubtitleFormat::from_path(path).unwrap_or_else(|| SubtitleFormat::detect(&text));
    let doc = parse(&text, Some(fmt));
    if doc.cues.is_empty() && !text.trim().is_empty() {
        // wrong extension? try the detected format
        let d2 = parse(&text, None);
        if !d2.cues.is_empty() {
            return Ok(d2);
        }
    }
    Ok(doc)
}

pub fn save(path: &Path, doc: &SubtitleDoc) -> Result<()> {
    let Some(fmt) = SubtitleFormat::from_path(path) else { bail!("extensão de legenda desconhecida: {}", path.display()) };
    std::fs::write(path, write(doc, fmt))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<SubtitleCue> {
        vec![
            SubtitleCue { start: 1.0, end: 2.5, text: "Olá, mundo!".into(), ..Default::default() },
            SubtitleCue { start: 3.04, end: 5.999, text: "Duas\nlinhas".into(), align: Some(8), ..Default::default() },
            SubtitleCue { start: 3661.123, end: 3662.0, text: "Ação & reação <3".into(), ..Default::default() },
        ]
    }

    fn same(a: &[SubtitleCue], b: &[SubtitleCue], tol: f64, check_align: bool) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x.start - y.start).abs() <= tol && (x.end - y.end).abs() <= tol, "{x:?} vs {y:?}");
            assert_eq!(x.text, y.text);
            if check_align {
                assert_eq!(x.align, y.align, "{x:?} vs {y:?}");
            }
        }
    }

    #[test]
    fn timestamps() {
        assert_eq!(parse_timestamp("00:00:01,500"), Some(1.5));
        assert_eq!(parse_timestamp("00:00:01.5"), Some(1.5));
        assert_eq!(parse_timestamp("01:02.250"), Some(62.25));
        assert_eq!(parse_timestamp("1:00:00.00"), Some(3600.0));
        assert_eq!(parse_timestamp(" 0:00:02.05 "), Some(2.05));
        assert_eq!(parse_timestamp("abc"), None);
        assert_eq!(fmt_srt_time(3661.1235), "01:01:01,124");
        assert_eq!(fmt_ass_time(62.256), "0:01:02.26");
    }

    #[test]
    fn round_trips() {
        let c = sample();
        same(&c, &parse_srt(&write_srt(&c)), 0.0006, true);
        same(&c, &parse_vtt(&write_vtt(&c)), 0.0006, true);
        let mut st = SubtitleStyle { name: "Topo".into(), alignment: 8, bold: true, primary: [255, 200, 0, 255], ..Default::default() };
        st.size = 60.0;
        let mut ca = c.clone();
        ca[0].style = Some("Topo".into());
        ca[0].align = Some(8);
        ca[2].pos = Some((960.0, 540.0));
        let text = write_ass(&ca, &[st.clone()], (1920, 1080));
        let doc = parse(&text, None);
        same(&ca, &doc.cues, 0.006, true);
        assert_eq!(doc.cues[0].style.as_deref(), Some("Topo"));
        assert_eq!(doc.cues[2].pos, Some((960.0, 540.0)));
        assert_eq!(doc.play_res, Some((1920, 1080)));
        let back = doc.styles.iter().find(|s| s.name == "Topo").unwrap();
        assert_eq!(back.primary, st.primary);
        assert!(back.bold && back.alignment == 8 && back.size == 60.0);
        // format conversion keeps text and timing
        let vtt = write(&doc, SubtitleFormat::Vtt);
        same(&doc.cues, &parse_vtt(&vtt), 0.0006, true);
    }

    #[test]
    fn messy_srt() {
        let text = "\u{feff}1\r\n00:00:01,000 --> 00:00:02,000\r\n<i>Primeira</i> linha\r\n\r\n\r\n00:00:03.5 --> 00:00:04.250\r\n{\\an8}Sem número\r\n2\r\n00:00:05,000 --> 00:00:06,000 X1:10\r\n<font color=\"#ff0000\">Última</font>\r\n";
        let c = parse_srt(text);
        assert_eq!(c.len(), 3);
        assert_eq!(c[0].text, "Primeira linha");
        assert_eq!((c[1].start, c[1].end), (3.5, 4.25));
        assert_eq!(c[1].text, "Sem número");
        assert_eq!(c[1].align, Some(8));
        assert_eq!(c[2].text, "Última");
        // CR-only and latin-1 bytes
        let mut bytes = b"1\r00:00:01,000 --> 00:00:02,000\rS".to_vec();
        bytes.extend_from_slice(&[0xE3, 0x6F]); // "ão" in Latin-1
        let c = parse_srt(&decode_text(&bytes));
        assert_eq!(c[0].text, "São");
        // UTF-16 LE with BOM
        let s = "1\n00:00:01,000 --> 00:00:02,000\nOi\n";
        let mut b16 = vec![0xFF, 0xFE];
        for u in s.encode_utf16() {
            b16.extend_from_slice(&u.to_le_bytes());
        }
        assert_eq!(parse_srt(&decode_text(&b16))[0].text, "Oi");
    }

    #[test]
    fn vtt_features() {
        let text = "WEBVTT - legenda\nKind: captions\n\nNOTE comentário\nque continua\n\nSTYLE\n::cue { color: red }\n\nintro\n00:01.000 --> 00:02.000 line:0 align:start\n<v Maria>Oi <b>você</b> &amp; eu\n\n00:00:03.000 --> 00:00:04.000\n<c.yellow>Amarelo</c> <00:00:03.500>fim\n";
        let c = parse_vtt(text);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].text, "Oi você & eu");
        assert_eq!(c[0].style.as_deref(), Some("Maria"));
        assert_eq!(c[0].align, Some(7));
        assert_eq!(c[1].text, "Amarelo fim");
        assert_eq!(SubtitleFormat::detect(text), SubtitleFormat::Vtt);
    }

    #[test]
    fn ssa_v4_and_ass_details() {
        let ssa = "[Script Info]\nScriptType: v4.00\n\n[V4 Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, TertiaryColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, AlphaLevel, Encoding\nStyle: Cima,Arial,20,16777215,65535,65535,0,-1,0,1,2,0,6,10,10,10,0,0\n\n[Events]\nFormat: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: Marked=0,0:00:01.00,0:00:02.00,Cima,,0000,0000,0000,,Texto, com vírgula\\Nlinha 2\nDialogue: Marked=0,0:00:03.00,0:00:04.00,*Default,,0000,0000,0000,,{\\a10}meio\n";
        let doc = parse(ssa, None);
        assert_eq!(doc.cues.len(), 2);
        assert_eq!(doc.cues[0].text, "Texto, com vírgula\nlinha 2");
        assert_eq!(doc.cues[0].style.as_deref(), Some("Cima"));
        assert_eq!(doc.cues[0].align, Some(8)); // legacy 6 = top centre
        assert_eq!(doc.cues[1].align, Some(5)); // legacy 10 = middle centre
        assert_eq!(doc.cues[1].style.as_deref(), Some("Default"));
        assert!(doc.styles[0].bold);
        assert_eq!(doc.styles[0].primary, [255, 255, 255, 255]);
    }

    #[test]
    fn files_by_extension() {
        let dir = tempfile::tempdir().unwrap();
        let doc = SubtitleDoc { cues: sample(), ..Default::default() };
        for ext in ["srt", "vtt", "ass"] {
            let p = dir.path().join(format!("a.{ext}"));
            save(&p, &doc).unwrap();
            let back = load(&p).unwrap();
            same(&doc.cues, &back.cues, 0.006, true);
        }
        assert!(save(&dir.path().join("a.txt"), &doc).is_err());
    }
}
