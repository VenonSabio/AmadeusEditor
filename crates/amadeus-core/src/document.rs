//! Document = project + undo history + persistence.
//!
//! Undo is snapshot based: `doc.edit("label", |p| ...)` serializes the project
//! before the change (LZ4-compressed JSON). Snapshots of big projects are a
//! few KB, so hundreds of undo levels are cheap and undo can never drift out
//! of sync with the model. Saving is atomic (temp file + rename) and keeps a
//! rolling version history next to the project file.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::model::Project;

pub const PROJECT_EXT: &str = "amadeus";

pub fn app_data_dir() -> PathBuf {
    let base = std::env::var_os("AMADEUS_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("AmadeusEditor"));
    let _ = fs::create_dir_all(&base);
    base
}

fn pack(p: &Project) -> Vec<u8> {
    lz4_flex::compress_prepend_size(&serde_json::to_vec(p).expect("serialize"))
}

fn unpack(b: &[u8]) -> Project {
    let raw = lz4_flex::decompress_size_prepended(b).expect("snapshot");
    serde_json::from_slice(&raw).expect("snapshot json")
}

#[derive(Serialize, Deserialize)]
struct FileHeader {
    app: String,
    saved: String,
    original_path: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct ProjectFile {
    #[serde(rename = "_meta")]
    meta: FileHeader,
    project: Project,
}

#[derive(Debug, Clone)]
pub struct Recovery {
    pub file: PathBuf,
    pub name: String,
    pub saved: String,
    pub original: Option<String>,
}

pub struct Document {
    pub project: Project,
    pub path: Option<PathBuf>,
    undo: Vec<(String, Vec<u8>)>,
    redo: Vec<(String, Vec<u8>)>,
    pub dirty: bool,
    /// bumps on every change; views compare it to know when to refresh
    pub revision: u64,
    pub max_undo: usize,
    /// open transaction (for drags: begin on mouse down, commit on release)
    pending: Option<(String, Vec<u8>)>,
}

impl Default for Document {
    fn default() -> Self {
        Document::new(Project::default())
    }
}

impl Document {
    pub fn new(project: Project) -> Self {
        Document { project, path: None, undo: vec![], redo: vec![], dirty: false, revision: 0, max_undo: 500, pending: None }
    }

    /// Run an undoable edit. If the closure returns Err the project is rolled back.
    pub fn edit<R>(&mut self, label: &str, f: impl FnOnce(&mut Project) -> R) -> R {
        let before = pack(&self.project);
        let r = f(&mut self.project);
        self.commit_from(label, before);
        r
    }

    pub fn try_edit<R, E>(&mut self, label: &str, f: impl FnOnce(&mut Project) -> std::result::Result<R, E>) -> std::result::Result<R, E> {
        let before = pack(&self.project);
        match f(&mut self.project) {
            Ok(r) => {
                self.commit_from(label, before);
                Ok(r)
            }
            Err(e) => {
                self.project = unpack(&before);
                Err(e)
            }
        }
    }

    fn commit_from(&mut self, label: &str, before: Vec<u8>) {
        let after = pack(&self.project);
        if after != before {
            self.undo.push((label.to_string(), before));
            if self.undo.len() > self.max_undo {
                self.undo.remove(0);
            }
            self.redo.clear();
            self.dirty = true;
        }
        self.revision += 1;
    }

    /// Start a long interaction (drag). Mutate `project` freely, then `end_interaction`.
    pub fn begin_interaction(&mut self, label: &str) {
        if self.pending.is_none() {
            self.pending = Some((label.to_string(), pack(&self.project)));
        }
    }

    /// Mark live changes during an interaction (views refresh, no undo step yet).
    pub fn touch(&mut self) {
        self.revision += 1;
    }

    pub fn end_interaction(&mut self) {
        if let Some((label, before)) = self.pending.take() {
            self.commit_from(&label, before);
        }
    }

    pub fn cancel_interaction(&mut self) {
        if let Some((_, before)) = self.pending.take() {
            self.project = unpack(&before);
            self.revision += 1;
        }
    }

    pub fn in_interaction(&self) -> bool {
        self.pending.is_some()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|u| u.0.as_str())
    }
    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|u| u.0.as_str())
    }
    pub fn history(&self) -> Vec<String> {
        self.undo.iter().map(|u| u.0.clone()).collect()
    }

    pub fn undo(&mut self) -> bool {
        self.end_interaction();
        let Some((label, state)) = self.undo.pop() else { return false };
        self.redo.push((label, pack(&self.project)));
        self.project = unpack(&state);
        self.dirty = true;
        self.revision += 1;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some((label, state)) = self.redo.pop() else { return false };
        self.undo.push((label, pack(&self.project)));
        self.project = unpack(&state);
        self.dirty = true;
        self.revision += 1;
        true
    }

    // ------------------------------------------------------------ files

    fn file_json(&self, original: Option<String>) -> Result<String> {
        let f = ProjectFile {
            meta: FileHeader { app: "Amadeus Editor".into(), saved: now_string(), original_path: original },
            project: self.project.clone(),
        };
        Ok(serde_json::to_string_pretty(&f)?)
    }

    pub fn save_as(&mut self, path: &Path) -> Result<PathBuf> {
        let mut path = path.to_path_buf();
        if path.extension().map(|e| e != PROJECT_EXT).unwrap_or(true) {
            path.set_extension(PROJECT_EXT);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if path.exists() {
            // version history: <stem>.versions/<stem>-<stamp>.amadeus, keep 20
            let vdir = path.with_extension("versions");
            fs::create_dir_all(&vdir)?;
            let stem = path.file_stem().unwrap().to_string_lossy().to_string();
            let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S%3f");
            let _ = fs::copy(&path, vdir.join(format!("{stem}-{stamp}.{PROJECT_EXT}")));
            let mut olds: Vec<PathBuf> = fs::read_dir(&vdir)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
            olds.sort();
            if olds.len() > 20 {
                for o in &olds[..olds.len() - 20] {
                    let _ = fs::remove_file(o);
                }
            }
        }
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, self.file_json(None)?)?;
        fs::rename(&tmp, &path).context("atomic rename")?;
        self.path = Some(path.clone());
        self.dirty = false;
        self.clear_recovery();
        Ok(path)
    }

    pub fn save(&mut self) -> Result<PathBuf> {
        let p = self.path.clone().context("project has no path yet")?;
        self.save_as(&p)
    }

    pub fn load(path: &Path) -> Result<Document> {
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let project = parse_project(&text)?;
        let mut d = Document::new(project);
        d.path = Some(path.to_path_buf());
        d.relink_check();
        Ok(d)
    }

    pub fn versions(&self) -> Vec<PathBuf> {
        let Some(p) = &self.path else { return vec![] };
        let vdir = p.with_extension("versions");
        let mut v: Vec<PathBuf> = fs::read_dir(vdir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
        v.sort();
        v
    }

    // ------------------------------------------------------------ recovery

    pub fn recovery_path(&self) -> PathBuf {
        let d = app_data_dir().join("recovery");
        let _ = fs::create_dir_all(&d);
        d.join(format!("{}.{PROJECT_EXT}", self.project.id))
    }

    /// Write a crash-recovery copy (never touches the user's file).
    pub fn autosave(&self) -> Result<Option<PathBuf>> {
        if !self.dirty {
            return Ok(None);
        }
        let rp = self.recovery_path();
        let tmp = rp.with_extension("tmp");
        fs::write(&tmp, self.file_json(self.path.as_ref().map(|p| p.display().to_string()))?)?;
        fs::rename(&tmp, &rp)?;
        Ok(Some(rp))
    }

    pub fn clear_recovery(&self) {
        let _ = fs::remove_file(self.recovery_path());
    }

    pub fn pending_recoveries() -> Vec<Recovery> {
        let d = app_data_dir().join("recovery");
        let mut out = vec![];
        if let Ok(rd) = fs::read_dir(&d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().map(|x| x == PROJECT_EXT).unwrap_or(false) {
                    if let Ok(text) = fs::read_to_string(&p) {
                        if let Ok(f) = serde_json::from_str::<ProjectFile>(&text) {
                            out.push(Recovery { file: p, name: f.project.name, saved: f.meta.saved, original: f.meta.original_path });
                        }
                    }
                }
            }
        }
        out
    }

    pub fn recover(file: &Path) -> Result<Document> {
        let text = fs::read_to_string(file)?;
        let f: ProjectFile = serde_json::from_str(&text)?;
        let mut d = Document::new(f.project);
        d.path = f.meta.original_path.map(PathBuf::from);
        d.dirty = true;
        let _ = fs::remove_file(file);
        Ok(d)
    }

    // ------------------------------------------------------------ media management

    /// Mark offline media; returns ids of missing files.
    pub fn relink_check(&mut self) -> Vec<String> {
        let mut missing = vec![];
        for m in self.project.media.values_mut() {
            m.offline = !Path::new(&m.path).exists();
            if m.offline {
                missing.push(m.id.clone());
            }
        }
        missing
    }

    /// Search a folder recursively for offline media by file name.
    pub fn relink_folder(&mut self, folder: &Path) -> usize {
        let names: Vec<(String, String)> = self
            .project
            .media
            .values()
            .filter(|m| !Path::new(&m.path).exists())
            .map(|m| (m.id.clone(), Path::new(&m.path).file_name().map(|f| f.to_string_lossy().to_lowercase()).unwrap_or_default()))
            .collect();
        if names.is_empty() {
            return 0;
        }
        let mut found: Vec<(String, PathBuf)> = vec![];
        walk(folder, &mut |p| {
            if let Some(f) = p.file_name() {
                let f = f.to_string_lossy().to_lowercase();
                for (id, n) in &names {
                    if *n == f && !found.iter().any(|x| &x.0 == id) {
                        found.push((id.clone(), p.to_path_buf()));
                    }
                }
            }
        });
        let n = found.len();
        if n > 0 {
            self.edit("Reconectar mídia", |p| {
                for (id, path) in found {
                    if let Some(m) = p.media.get_mut(&id) {
                        m.path = path.display().to_string();
                        m.offline = false;
                    }
                }
            });
        }
        n
    }

    pub fn relink_one(&mut self, media_id: &str, new_path: &Path) -> bool {
        let ok = new_path.exists();
        if ok {
            self.edit("Reconectar mídia", |p| {
                if let Some(m) = p.media.get_mut(media_id) {
                    m.path = new_path.display().to_string();
                    m.offline = false;
                }
            });
        }
        ok
    }

    /// Copy every media file into `dest` and point the project at the copies.
    pub fn consolidate(&mut self, dest: &Path) -> Result<usize> {
        fs::create_dir_all(dest)?;
        let mut moves = vec![];
        for m in self.project.media.values() {
            let src = Path::new(&m.path);
            if !src.exists() {
                continue;
            }
            let name = src.file_name().unwrap();
            let mut target = dest.join(name);
            let mut i = 1;
            while target.exists() && fs::metadata(&target)?.len() != fs::metadata(src)?.len() {
                let stem = src.file_stem().unwrap().to_string_lossy();
                let ext = src.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
                target = dest.join(format!("{stem}_{i}{ext}"));
                i += 1;
            }
            if !target.exists() {
                fs::copy(src, &target)?;
            }
            moves.push((m.id.clone(), target));
        }
        let n = moves.len();
        self.edit("Consolidar mídia", |p| {
            for (id, t) in moves {
                if let Some(m) = p.media.get_mut(&id) {
                    m.path = t.display().to_string();
                }
            }
        });
        Ok(n)
    }
}

/// Accept both the wrapped file format and a bare Project JSON.
pub fn parse_project(text: &str) -> Result<Project> {
    if let Ok(f) = serde_json::from_str::<ProjectFile>(text) {
        return Ok(f.project);
    }
    Ok(serde_json::from_str::<Project>(text).context("not an Amadeus project")?)
}

fn walk(dir: &Path, f: &mut dyn FnMut(&Path)) {
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, f);
            } else {
                f(&p);
            }
        }
    }
}

fn now_string() -> String {
    let _ = SystemTime::now();
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::*;

    #[test]
    fn undo_redo() {
        let mut d = Document::default();
        d.edit("add", |p| p.seq_mut().tracks[0].clips.push(Clip::solid([1.0; 4], 0.0, 2.0)));
        d.edit("move", |p| p.seq_mut().tracks[0].clips[0].start = 5.0);
        assert_eq!(d.history(), vec!["add", "move"]);
        assert!(d.undo());
        assert_eq!(d.project.seq().tracks[0].clips[0].start, 0.0);
        assert!(d.undo());
        assert!(d.project.seq().tracks[0].clips.is_empty());
        assert!(!d.undo());
        assert!(d.redo());
        assert!(d.redo());
        assert_eq!(d.project.seq().tracks[0].clips[0].start, 5.0);
        // no-op edits make no history
        d.edit("nothing", |_| {});
        assert_eq!(d.history().len(), 2);
    }

    #[test]
    fn rollback_on_error() {
        let mut d = Document::default();
        let r: std::result::Result<(), &str> = d.try_edit("bad", |p| {
            p.name = "changed".into();
            Err("nope")
        });
        assert!(r.is_err());
        assert_eq!(d.project.name, "Sem título");
        assert!(!d.can_undo());
    }

    #[test]
    fn interaction_is_one_step() {
        let mut d = Document::default();
        d.begin_interaction("drag");
        for i in 0..10 {
            d.project.name = format!("n{i}");
            d.touch();
        }
        d.end_interaction();
        assert_eq!(d.history(), vec!["drag"]);
        d.undo();
        assert_eq!(d.project.name, "Sem título");
    }

    #[test]
    fn save_load_versions_recovery() {
        let dir = tempfile::tempdir().unwrap();
        std::env::set_var("AMADEUS_HOME", dir.path().join("home"));
        let mut d = Document::default();
        d.edit("x", |p| p.name = "Meu projeto".into());
        let path = d.save_as(&dir.path().join("proj")).unwrap();
        assert!(path.to_string_lossy().ends_with(".amadeus"));
        d.edit("y", |p| p.name = "Meu projeto 2".into());
        d.save().unwrap();
        assert_eq!(d.versions().len(), 1);
        let l = Document::load(&path).unwrap();
        assert_eq!(l.project.name, "Meu projeto 2");
        // autosave + recovery
        d.edit("z", |p| p.name = "unsaved".into());
        let rp = d.autosave().unwrap().unwrap();
        assert!(rp.exists());
        let recs = Document::pending_recoveries();
        assert!(recs.iter().any(|r| r.name == "unsaved"));
        let r = Document::recover(&rp).unwrap();
        assert_eq!(r.project.name, "unsaved");
        assert_eq!(r.path.as_deref(), Some(path.as_path()));
    }
}
