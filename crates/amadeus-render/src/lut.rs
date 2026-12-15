//! Look-up tables: Adobe/Resolve `.cube` parsing and writing (1D and 3D,
//! DOMAIN_MIN/MAX, comments), trilinear / tetrahedral application, a
//! per-path cache, LUT baking from effect stacks and the built-in looks.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use amadeus_core::model::{Effect, Param};
use amadeus_core::Anim;
use anyhow::{anyhow, bail, Context, Result};
use parking_lot::Mutex;

use crate::color::apply_straight;
use crate::image::Image;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutKind {
    /// per-channel curve with `size` entries
    D1,
    /// size^3 lattice, red fastest
    D3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LutInterp {
    Trilinear,
    #[default]
    Tetrahedral,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lut {
    pub title: String,
    pub kind: LutKind,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// D1: size entries; D3: size^3 entries, index = r + g*size + b*size^2
    pub data: Vec<[f32; 3]>,
}

impl Lut {
    /// Identity 3D LUT.
    pub fn identity(size: usize) -> Lut {
        Lut::from_fn(size, |c| c)
    }

    /// 3D LUT sampled from a colour function.
    pub fn from_fn(size: usize, f: impl Fn([f32; 3]) -> [f32; 3]) -> Lut {
        let size = size.clamp(2, 256);
        let s = (size - 1) as f32;
        let mut data = Vec::with_capacity(size * size * size);
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    data.push(f([r as f32 / s, g as f32 / s, b as f32 / s]));
                }
            }
        }
        Lut { title: String::new(), kind: LutKind::D3, size, domain_min: [0.0; 3], domain_max: [1.0; 3], data }
    }

    /// Parse a `.cube` file's text.
    pub fn parse_cube(text: &str) -> Result<Lut> {
        let mut title = String::new();
        let mut kind = None;
        let mut size = 0usize;
        let mut dmin = [0.0f32; 3];
        let mut dmax = [1.0f32; 3];
        let mut data = Vec::new();
        for (ln, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let first = it.next().unwrap();
            let up = first.to_ascii_uppercase();
            match up.as_str() {
                "TITLE" => {
                    let rest = line[first.len()..].trim();
                    title = rest.trim_matches('"').to_string();
                }
                "LUT_3D_SIZE" | "LUT_1D_SIZE" => {
                    size = it.next().ok_or_else(|| anyhow!("linha {}: tamanho ausente", ln + 1))?.parse().context("tamanho inválido")?;
                    if !(2..=256).contains(&size) && up == "LUT_3D_SIZE" || !(2..=65536).contains(&size) {
                        bail!("tamanho de LUT fora do limite: {size}");
                    }
                    kind = Some(if up == "LUT_3D_SIZE" { LutKind::D3 } else { LutKind::D1 });
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" | "LUT_3D_INPUT_RANGE" | "LUT_1D_INPUT_RANGE" => {
                    let v: Vec<f32> = it.map(|s| s.parse::<f32>()).collect::<std::result::Result<_, _>>().context("domínio inválido")?;
                    match (up.as_str(), v.len()) {
                        ("DOMAIN_MIN", 3) => dmin = [v[0], v[1], v[2]],
                        ("DOMAIN_MAX", 3) => dmax = [v[0], v[1], v[2]],
                        (_, 2) => {
                            dmin = [v[0]; 3];
                            dmax = [v[1]; 3];
                        }
                        _ => bail!("linha {}: domínio inválido", ln + 1),
                    }
                }
                _ => {
                    if first.parse::<f32>().is_err() {
                        // unknown keyword (e.g. LUT_IN_VIDEO_RANGE): ignore
                        continue;
                    }
                    let v: Vec<f32> = line.split_whitespace().map(|s| s.parse::<f32>()).collect::<std::result::Result<_, _>>().with_context(|| format!("linha {}: número inválido", ln + 1))?;
                    if v.len() != 3 {
                        bail!("linha {}: esperado 3 valores", ln + 1);
                    }
                    data.push([v[0], v[1], v[2]]);
                }
            }
        }
        let kind = kind.ok_or_else(|| anyhow!("LUT sem LUT_3D_SIZE / LUT_1D_SIZE"))?;
        let want = match kind {
            LutKind::D1 => size,
            LutKind::D3 => size * size * size,
        };
        if data.len() != want {
            bail!("LUT com {} entradas, esperado {}", data.len(), want);
        }
        for k in 0..3 {
            if dmax[k] <= dmin[k] {
                bail!("DOMAIN_MAX deve ser maior que DOMAIN_MIN");
            }
        }
        Ok(Lut { title, kind, size, domain_min: dmin, domain_max: dmax, data })
    }

    pub fn load_cube(path: &Path) -> Result<Lut> {
        let text = std::fs::read_to_string(path).with_context(|| format!("não foi possível ler {}", path.display()))?;
        Lut::parse_cube(&text)
    }

    /// Serialise as `.cube` text.
    pub fn write_cube(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        if !self.title.is_empty() {
            let _ = writeln!(s, "TITLE \"{}\"", self.title.replace('"', "'"));
        }
        let _ = writeln!(s, "# Amadeus Editor");
        match self.kind {
            LutKind::D1 => {
                let _ = writeln!(s, "LUT_1D_SIZE {}", self.size);
            }
            LutKind::D3 => {
                let _ = writeln!(s, "LUT_3D_SIZE {}", self.size);
            }
        }
        if self.domain_min != [0.0; 3] || self.domain_max != [1.0; 3] {
            let _ = writeln!(s, "DOMAIN_MIN {} {} {}", self.domain_min[0], self.domain_min[1], self.domain_min[2]);
            let _ = writeln!(s, "DOMAIN_MAX {} {} {}", self.domain_max[0], self.domain_max[1], self.domain_max[2]);
        }
        for v in &self.data {
            let _ = writeln!(s, "{:.6} {:.6} {:.6}", v[0], v[1], v[2]);
        }
        s
    }

    pub fn save_cube(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.write_cube()).with_context(|| format!("não foi possível gravar {}", path.display()))
    }

    #[inline]
    fn norm(&self, c: [f32; 3]) -> [f32; 3] {
        let mut o = [0.0; 3];
        for k in 0..3 {
            o[k] = ((c[k] - self.domain_min[k]) / (self.domain_max[k] - self.domain_min[k])).clamp(0.0, 1.0);
        }
        o
    }

    #[inline]
    fn at(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        self.data[r + self.size * (g + self.size * b)]
    }

    /// Apply to one straight colour.
    pub fn apply(&self, c: [f32; 3], interp: LutInterp) -> [f32; 3] {
        let n = self.norm(c);
        let s = (self.size - 1) as f32;
        match self.kind {
            LutKind::D1 => {
                let mut o = [0.0; 3];
                for k in 0..3 {
                    let x = n[k] * s;
                    let i = (x as usize).min(self.size - 2);
                    let f = x - i as f32;
                    o[k] = self.data[i][k] + (self.data[i + 1][k] - self.data[i][k]) * f;
                }
                o
            }
            LutKind::D3 => {
                let (x, y, z) = (n[0] * s, n[1] * s, n[2] * s);
                let (r0, g0, b0) = ((x as usize).min(self.size - 2), (y as usize).min(self.size - 2), (z as usize).min(self.size - 2));
                let (fr, fg, fb) = (x - r0 as f32, y - g0 as f32, z - b0 as f32);
                let c000 = self.at(r0, g0, b0);
                let c111 = self.at(r0 + 1, g0 + 1, b0 + 1);
                match interp {
                    LutInterp::Trilinear => {
                        let c100 = self.at(r0 + 1, g0, b0);
                        let c010 = self.at(r0, g0 + 1, b0);
                        let c110 = self.at(r0 + 1, g0 + 1, b0);
                        let c001 = self.at(r0, g0, b0 + 1);
                        let c101 = self.at(r0 + 1, g0, b0 + 1);
                        let c011 = self.at(r0, g0 + 1, b0 + 1);
                        let mut o = [0.0; 3];
                        for k in 0..3 {
                            let c00 = c000[k] + (c100[k] - c000[k]) * fr;
                            let c10 = c010[k] + (c110[k] - c010[k]) * fr;
                            let c01 = c001[k] + (c101[k] - c001[k]) * fr;
                            let c11 = c011[k] + (c111[k] - c011[k]) * fr;
                            let c0 = c00 + (c10 - c00) * fg;
                            let c1 = c01 + (c11 - c01) * fg;
                            o[k] = c0 + (c1 - c0) * fb;
                        }
                        o
                    }
                    LutInterp::Tetrahedral => {
                        let mut o = [0.0; 3];
                        // pick the tetrahedron containing the point
                        let (a, b, wa, wb, w0, w1) = if fr > fg {
                            if fg > fb {
                                (self.at(r0 + 1, g0, b0), self.at(r0 + 1, g0 + 1, b0), fr - fg, fg - fb, 1.0 - fr, fb)
                            } else if fr > fb {
                                (self.at(r0 + 1, g0, b0), self.at(r0 + 1, g0, b0 + 1), fr - fb, fb - fg, 1.0 - fr, fg)
                            } else {
                                (self.at(r0, g0, b0 + 1), self.at(r0 + 1, g0, b0 + 1), fb - fr, fr - fg, 1.0 - fb, fg)
                            }
                        } else if fb > fg {
                            (self.at(r0, g0, b0 + 1), self.at(r0, g0 + 1, b0 + 1), fb - fg, fg - fr, 1.0 - fb, fr)
                        } else if fb > fr {
                            (self.at(r0, g0 + 1, b0), self.at(r0, g0 + 1, b0 + 1), fg - fb, fb - fr, 1.0 - fg, fr)
                        } else {
                            (self.at(r0, g0 + 1, b0), self.at(r0 + 1, g0 + 1, b0), fg - fr, fr - fb, 1.0 - fg, fb)
                        };
                        for k in 0..3 {
                            o[k] = w0 * c000[k] + wa * a[k] + wb * b[k] + w1 * c111[k];
                        }
                        o
                    }
                }
            }
        }
    }

    /// Apply to a premultiplied image, blended by `intensity` (0..1).
    pub fn apply_image(&self, img: &mut Image, intensity: f32, interp: LutInterp) {
        let k = intensity.clamp(0.0, 1.0);
        if k <= 0.0 {
            return;
        }
        apply_straight(img, |c| {
            let l = self.apply(c, interp);
            [c[0] + (l[0] - c[0]) * k, c[1] + (l[1] - c[1]) * k, c[2] + (l[2] - c[2]) * k]
        });
    }
}

/// Bake a stack of colour effects (registry ids) into a 3D LUT, e.g. to export
/// a grade as `.cube`. Spatial effects (blur, grain) obviously don't bake.
pub fn bake_effects(effects: &[Effect], size: usize) -> Lut {
    let size = size.clamp(2, 129);
    let ident = Lut::identity(size);
    let n = ident.data.len();
    // lay the lattice out as a 1-row-per-size image
    let w = size * size;
    let mut img = Image::new(w as u32, size as u32);
    for (i, c) in ident.data.iter().enumerate() {
        img.data[i * 4..i * 4 + 4].copy_from_slice(&[c[0], c[1], c[2], 1.0]);
    }
    for e in effects.iter().filter(|e| e.enabled) {
        if let Some(d) = crate::registry::effect_def(&e.kind) {
            let ctx = crate::registry::FxContext { t: 0.0, time: 0.0, scale: 1.0, fps: 30.0, seed: crate::registry::seed_of(&e.id), params: &e.params };
            (d.apply)(&mut img, &ctx);
        }
    }
    let mut out = ident;
    for i in 0..n {
        let a = img.data[i * 4 + 3].max(1e-6);
        out.data[i] = [img.data[i * 4] / a, img.data[i * 4 + 1] / a, img.data[i * 4 + 2] / a];
    }
    out
}

// ------------------------------------------------------------ cache

struct CacheEntry {
    modified: Option<SystemTime>,
    lut: Arc<Lut>,
}

fn cache() -> &'static Mutex<HashMap<PathBuf, CacheEntry>> {
    static C: OnceLock<Mutex<HashMap<PathBuf, CacheEntry>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Load a `.cube` once and reuse it (reloaded if the file changes on disk).
/// Errors are logged and return None.
pub fn cached_lut(path: &str) -> Option<Arc<Lut>> {
    if path.trim().is_empty() {
        return None;
    }
    let p = PathBuf::from(path);
    let modified = std::fs::metadata(&p).and_then(|m| m.modified()).ok();
    {
        let c = cache().lock();
        if let Some(e) = c.get(&p) {
            if e.modified == modified {
                return Some(e.lut.clone());
            }
        }
    }
    match Lut::load_cube(&p) {
        Ok(l) => {
            let l = Arc::new(l);
            cache().lock().insert(p, CacheEntry { modified, lut: l.clone() });
            Some(l)
        }
        Err(e) => {
            log::warn!("LUT {}: {e:#}", path);
            None
        }
    }
}

// ------------------------------------------------------------ built-in looks

fn n(v: f64) -> Param {
    Param::Num(Anim::Const(v))
}
fn col(c: [f32; 4]) -> Param {
    Param::Color(Anim::Const(c))
}

/// Built-in looks: (id, Portuguese name, effect stack). Every stack uses
/// only colour effects, so it can also be baked with `bake_effects`.
pub fn builtin_looks() -> Vec<(&'static str, &'static str, Vec<Effect>)> {
    vec![
        (
            "teal_orange",
            "Azul-petróleo e laranja",
            vec![
                Effect::new("color_balance")
                    .with("sh_cr", n(-0.35))
                    .with("sh_yb", n(0.3))
                    .with("hi_cr", n(0.3))
                    .with("hi_yb", n(-0.3))
                    .with("preserve", Param::Bool(true)),
                Effect::new("color_correct").with("contrast", n(0.12)).with("vibrance", n(0.2)),
            ],
        ),
        (
            "bleach_bypass",
            "Bleach bypass",
            vec![Effect::new("color_correct").with("contrast", n(0.4)).with("saturation", n(0.45)).with("blacks", n(-0.1)).with("whites", n(0.1))],
        ),
        (
            "warm_film",
            "Filme quente",
            vec![
                Effect::new("color_correct").with("temperature", n(0.3)).with("tint", n(0.05)).with("contrast", n(0.08)).with("blacks", n(0.12)),
                Effect::new("curves").with("master", Param::Curve(vec![[0.0, 0.04], [0.25, 0.22], [0.75, 0.8], [1.0, 0.96]])),
            ],
        ),
        (
            "cold_blue",
            "Azul frio",
            vec![
                Effect::new("color_correct").with("temperature", n(-0.4)).with("saturation", n(0.85)).with("contrast", n(0.1)),
                Effect::new("color_balance").with("sh_yb", n(0.25)).with("mid_cr", n(-0.1)),
            ],
        ),
        (
            "vintage",
            "Vintage",
            vec![
                Effect::new("curves")
                    .with("master", Param::Curve(vec![[0.0, 0.1], [0.5, 0.5], [1.0, 0.9]]))
                    .with("b", Param::Curve(vec![[0.0, 0.15], [1.0, 0.85]])),
                Effect::new("color_correct").with("saturation", n(0.75)).with("temperature", n(0.15)),
                Effect::new("duotone").with("shadow", col([0.2, 0.1, 0.25, 1.0])).with("highlight", col([1.0, 0.92, 0.75, 1.0])).with("amount", n(0.15)),
            ],
        ),
        (
            "noir",
            "Noir",
            vec![
                Effect::new("black_white").with("r", n(0.4)).with("g", n(0.45)).with("b", n(0.15)),
                Effect::new("curves").with("master", Param::Curve(vec![[0.0, 0.0], [0.25, 0.15], [0.75, 0.88], [1.0, 1.0]])),
            ],
        ),
    ]
}
