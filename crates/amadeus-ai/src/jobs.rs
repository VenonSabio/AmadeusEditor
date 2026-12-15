//! Background jobs with progress, status text, cancellation and an on-disk
//! result cache.
//!
//! A [`Job`] runs a closure on its own thread. The closure receives a
//! [`JobCtx`] to report progress (0..1), a status line, and to poll the cancel
//! flag. The UI polls `progress()`, `status()` and `try_take()` every frame.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Result;
use parking_lot::Mutex;
use serde::de::DeserializeOwned;
use serde::Serialize;

/// Error returned by work that stopped because the user cancelled it.
#[derive(Debug, Clone, Copy)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cancelado pelo usuário")
    }
}
impl std::error::Error for Cancelled {}

pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Cancelled>().is_some()
}

/// Shared progress/status/cancel state handed to job closures.
#[derive(Clone, Default)]
pub struct JobCtx {
    progress: Arc<AtomicU32>,
    status: Arc<Mutex<String>>,
    cancel: Arc<AtomicBool>,
}

impl JobCtx {
    pub fn new() -> JobCtx {
        JobCtx::default()
    }
    /// Progress in 0..1 (clamped).
    pub fn set_progress(&self, p: f32) {
        self.progress.store(p.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
    pub fn progress(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }
    pub fn set_status(&self, s: impl Into<String>) {
        *self.status.lock() = s.into();
    }
    pub fn status(&self) -> String {
        self.status.lock().clone()
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    /// `Err(Cancelled)` once cancel was requested; use with `?` in loops.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Cancelled.into())
        } else {
            Ok(())
        }
    }
    /// A view mapping 0..1 of a sub-step into [a, b] of this job's progress.
    pub fn sub(&self, a: f32, b: f32) -> SubProgress<'_> {
        SubProgress { ctx: self, a, b }
    }
}

/// Progress mapper for a sub-range of a job.
pub struct SubProgress<'a> {
    pub ctx: &'a JobCtx,
    a: f32,
    b: f32,
}

impl SubProgress<'_> {
    pub fn set(&self, p: f32) {
        self.ctx.set_progress(self.a + (self.b - self.a) * p.clamp(0.0, 1.0));
    }
}

/// A background job producing `T`.
pub struct Job<T: Send + 'static> {
    pub name: String,
    ctx: JobCtx,
    result: Arc<Mutex<Option<Result<T, String>>>>,
    done: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Job<T> {
    /// Start `f` on a new thread.
    pub fn spawn(name: &str, f: impl FnOnce(&JobCtx) -> Result<T> + Send + 'static) -> Job<T> {
        let ctx = JobCtx::new();
        ctx.set_status("Iniciando…");
        let result = Arc::new(Mutex::new(None));
        let done = Arc::new(AtomicBool::new(false));
        let (c2, r2, d2) = (ctx.clone(), result.clone(), done.clone());
        let handle = std::thread::Builder::new()
            .name(format!("ai-job-{name}"))
            .spawn(move || {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&c2)));
                let r = match r {
                    Ok(Ok(v)) => {
                        c2.set_progress(1.0);
                        c2.set_status("Concluído");
                        Ok(v)
                    }
                    Ok(Err(e)) => {
                        let msg = if is_cancelled(&e) { "Cancelado".to_string() } else { format!("{e:#}") };
                        c2.set_status(msg.clone());
                        Err(msg)
                    }
                    Err(_) => {
                        c2.set_status("Falha interna (panic)");
                        Err("falha interna (panic)".into())
                    }
                };
                *r2.lock() = Some(r);
                d2.store(true, Ordering::Release);
            })
            .expect("spawn job thread");
        Job { name: name.into(), ctx, result, done, handle: Some(handle) }
    }

    pub fn ctx(&self) -> &JobCtx {
        &self.ctx
    }
    pub fn progress(&self) -> f32 {
        self.ctx.progress()
    }
    pub fn status(&self) -> String {
        self.ctx.status()
    }
    pub fn cancel(&self) {
        self.ctx.cancel()
    }
    pub fn is_finished(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
    /// The result once finished (taken once).
    pub fn try_take(&mut self) -> Option<Result<T, String>> {
        if !self.is_finished() {
            return None;
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.result.lock().take()
    }
    /// Block until finished.
    pub fn wait(mut self) -> Result<T, String> {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.result.lock().take().unwrap_or_else(|| Err("sem resultado".into()))
    }
}

// ------------------------------------------------------------------ cache

/// Stable FNV-1a 64-bit hash (std's hasher is not stable across releases).
pub fn fnv64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn cache_root() -> PathBuf {
    let d = amadeus_media::cache_dir().join("ai");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Cache file for an analysis `kind` of a media file with the given params.
/// Keyed by the file version (path+size+mtime) so edits invalidate it.
pub fn cache_path(kind: &str, media_path: &str, params: &str) -> PathBuf {
    let key = amadeus_media::file_key(media_path);
    cache_root().join(format!("{kind}-{key}-{:016x}.json", fnv64(params)))
}

pub fn load_cached<T: DeserializeOwned>(kind: &str, media_path: &str, params: &str) -> Option<T> {
    let p = cache_path(kind, media_path, params);
    let s = std::fs::read_to_string(p).ok()?;
    serde_json::from_str(&s).ok()
}

pub fn store_cached<T: Serialize>(kind: &str, media_path: &str, params: &str, v: &T) {
    let p = cache_path(kind, media_path, params);
    if let Ok(s) = serde_json::to_string(v) {
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, s).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
}

/// Return the cached value or compute and store it.
pub fn cached<T: Serialize + DeserializeOwned>(kind: &str, media_path: &str, params: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if let Some(v) = load_cached(kind, media_path, params) {
        return Ok(v);
    }
    let v = f()?;
    store_cached(kind, media_path, params, &v);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_progress_and_result() {
        let j = Job::spawn("t", |ctx| {
            for i in 0..10 {
                ctx.check()?;
                ctx.set_progress(i as f32 / 10.0);
            }
            Ok(42)
        });
        assert_eq!(j.wait(), Ok(42));
    }

    #[test]
    fn job_cancel() {
        let j = Job::spawn("t", |ctx| loop {
            ctx.check()?;
            std::thread::sleep(std::time::Duration::from_millis(2));
            let _: () = ();
            if false {
                return Ok(());
            }
        });
        j.cancel();
        let r = j.wait();
        assert_eq!(r, Err("Cancelado".to_string()));
    }

    #[test]
    fn subprogress_maps() {
        let c = JobCtx::new();
        c.sub(0.5, 1.0).set(0.5);
        assert!((c.progress() - 0.75).abs() < 1e-6);
    }
}
