//! Voice / music / effects separation through the Demucs sidecar
//! (`tools/ai/separate.py`, HTDemucs, CUDA when available).
//!
//! The app gets WAV stems back and imports them as media: `vocals` (voice),
//! `instrumental` (music + effects = drums + bass + other), and the raw
//! `drums`, `bass`, `other` stems. HTDemucs has no separate "effects" stem;
//! effects end up in `other`/`instrumental`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use amadeus_core::{MediaItem, Project};

use crate::jobs::JobCtx;
use crate::sidecar;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Stems {
    pub model: String,
    pub device: String,
    /// stem name ("vocals", "drums", "bass", "other", "instrumental") -> WAV path
    pub stems: BTreeMap<String, String>,
}

impl Stems {
    pub fn vocals(&self) -> Option<&str> {
        self.stems.get("vocals").map(|s| s.as_str())
    }
    pub fn instrumental(&self) -> Option<&str> {
        self.stems.get("instrumental").map(|s| s.as_str())
    }
    /// Portuguese label for a stem.
    pub fn label(name: &str) -> &'static str {
        match name {
            "vocals" => "Voz",
            "drums" => "Bateria",
            "bass" => "Baixo",
            "other" => "Outros",
            "instrumental" => "Música + efeitos",
            _ => "Stem",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SeparateOptions {
    pub model: String,
    /// "cuda" / "cpu" / None = auto from the hardware
    pub device: Option<String>,
    pub python: Option<PathBuf>,
    /// output folder; None = AI cache
    pub outdir: Option<PathBuf>,
    pub range: Option<(f64, f64)>,
}

impl Default for SeparateOptions {
    fn default() -> Self {
        SeparateOptions { model: "htdemucs".into(), device: None, python: None, outdir: None, range: None }
    }
}

/// Check that Python + demucs are available.
pub fn backend_status(python: Option<&Path>) -> Result<sidecar::PythonCmd, String> {
    let py = sidecar::find_python(python).ok_or_else(|| "Python 3 não encontrado".to_string())?;
    if !py.has_module("demucs") {
        return Err(format!("Python {} encontrado, mas falta o pacote demucs (pip install demucs)", py.version));
    }
    Ok(py)
}

/// Separate a media file's audio into stems. Cached per file version + options
/// (the stem WAVs are kept in the cache folder unless `outdir` is given).
pub fn separate(pool: &amadeus_media::MediaPool, media_path: &str, duration: f64, o: &SeparateOptions, ctx: &JobCtx) -> Result<Stems> {
    let (t0, t1) = o.range.unwrap_or((0.0, duration));
    let params = format!("{}|{t0:.3}|{t1:.3}|{:?}", o.model, o.outdir);
    if let Some(s) = crate::jobs::load_cached::<Stems>("stems", media_path, &params) {
        if s.stems.values().all(|p| Path::new(p).exists()) {
            return Ok(s);
        }
    }
    let py = backend_status(o.python.as_deref()).map_err(anyhow::Error::msg)?;
    let script = sidecar::script_path("separate.py")?;
    let outdir = match &o.outdir {
        Some(d) => d.clone(),
        None => {
            let key = amadeus_media::file_key(media_path);
            amadeus_media::cache_dir().join("ai").join("stems").join(format!("{key}-{:08x}", crate::jobs::fnv64(&params) as u32))
        }
    };
    std::fs::create_dir_all(&outdir)?;
    ctx.set_status("Extraindo áudio (44,1 kHz)…");
    let wav = sidecar::temp_path("demucs", "wav");
    sidecar::extract_wav(pool, media_path, t0, t1 - t0, 44100, false, &wav, ctx, 0.0, 0.05)?;
    let device = o.device.clone().unwrap_or_else(|| crate::hardware::detect().demucs_device().to_string());
    // the sidecar writes into a temp folder (see `sidecar::temp_path`), then
    // the stems are moved to their final place
    let tmp_out = sidecar::temp_path("stems", "dir");
    std::fs::create_dir_all(&tmp_out)?;
    let args = vec!["--audio".to_string(), wav.display().to_string(), "--outdir".into(), tmp_out.display().to_string(), "--model".into(), o.model.clone(), "--device".into(), device];
    let r = sidecar::run_script(&py, &script, &args, ctx, 0.05, 1.0);
    let _ = std::fs::remove_file(&wav);
    r?;
    let s = std::fs::read_to_string(tmp_out.join("stems.json")).context("ler stems.json")?;
    let mut stems: Stems = serde_json::from_str(&s)?;
    for p in stems.stems.values_mut() {
        let from = PathBuf::from(&*p);
        let to = outdir.join(from.file_name().unwrap_or_default());
        sidecar::move_file(&from, &to)?;
        *p = to.display().to_string();
    }
    let _ = std::fs::remove_dir_all(&tmp_out);
    crate::jobs::store_cached("stems", media_path, &params, &stems);
    Ok(stems)
}

/// Import stems into the project as media items (in a "Stems" bin), using the
/// media prober. Returns stem name -> media id.
pub fn import_stems(project: &mut Project, stems: &Stems, source_name: &str) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for (name, path) in &stems.stems {
        if let Some(existing) = project.media.values().find(|m| m.path == *path) {
            out.insert(name.clone(), existing.id.clone());
            continue;
        }
        let mut m: MediaItem = amadeus_media::probe(path).with_context(|| format!("importar {path}"))?;
        m.name = format!("{source_name} — {}", Stems::label(name));
        m.folder = "Stems".into();
        m.tags.push("ia:stem".into());
        m.tags.push(format!("stem:{name}"));
        out.insert(name.clone(), project.add_media(m));
    }
    if !project.folders.iter().any(|f| f == "Stems") {
        project.folders.push("Stems".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels() {
        assert_eq!(Stems::label("vocals"), "Voz");
        let s = Stems { stems: [("vocals".to_string(), "a.wav".to_string())].into_iter().collect(), ..Default::default() };
        assert_eq!(s.vocals(), Some("a.wav"));
        assert!(s.instrumental().is_none());
    }

    /// Needs Python + demucs + cached HTDemucs weights:
    /// `cargo test -p amadeus-ai -- --ignored sidecar_separate`
    #[test]
    #[ignore]
    fn sidecar_separate() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("in.wav");
        let mut w = sidecar::WavWriter::create(&wav, 44100, 2).unwrap();
        let s: Vec<f32> = (0..44100 * 3).flat_map(|i| {
            let v = 0.2 * (i as f32 * 2.0 * std::f32::consts::PI * 220.0 / 44100.0).sin();
            [v, v]
        }).collect();
        w.write(&s).unwrap();
        w.finish(44100).unwrap();
        let py = backend_status(None).expect("python+demucs");
        let out = dir.path().join("stems");
        let args = vec!["--audio".to_string(), wav.display().to_string(), "--outdir".into(), out.display().to_string()];
        sidecar::run_script(&py, &sidecar::script_path("separate.py").unwrap(), &args, &JobCtx::new(), 0.0, 1.0).unwrap();
        let st: Stems = serde_json::from_str(&std::fs::read_to_string(out.join("stems.json")).unwrap()).unwrap();
        for p in st.stems.values() {
            let (x, rate, ch) = sidecar::read_wav(Path::new(p)).unwrap();
            assert_eq!((rate, ch), (44100, 2));
            assert_eq!(x.len(), 44100 * 3 * 2);
        }
    }
}
