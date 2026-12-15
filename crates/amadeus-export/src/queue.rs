//! Render queue: export jobs run one at a time, in order, on a worker thread.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use crate::settings::ExportSettings;
use crate::{export, is_cancelled, AudioSource, FrameSource};

#[derive(Clone, Debug, PartialEq)]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed(String),
    Cancelled,
}

impl JobStatus {
    pub fn is_finished(&self) -> bool {
        matches!(self, JobStatus::Done | JobStatus::Failed(_) | JobStatus::Cancelled)
    }
    pub fn label(&self) -> &'static str {
        match self {
            JobStatus::Queued => "Na fila",
            JobStatus::Running => "Renderizando",
            JobStatus::Done => "Concluído",
            JobStatus::Failed(_) => "Falhou",
            JobStatus::Cancelled => "Cancelado",
        }
    }
}

/// What a job renders. `duration` is the timeline length in seconds
/// (the settings' `range` picks a part of it).
pub struct JobSources {
    pub video: Option<Box<dyn FrameSource>>,
    pub audio: Option<Box<dyn AudioSource>>,
    pub duration: f64,
}

/// Snapshot of a job for the UI.
#[derive(Clone, Debug)]
pub struct JobInfo {
    pub id: u64,
    pub name: String,
    pub settings: ExportSettings,
    pub output: PathBuf,
    pub status: JobStatus,
    /// 0..1
    pub progress: f32,
    /// seconds left (None until known)
    pub eta_secs: Option<f64>,
    /// frames per second achieved
    pub fps: f64,
    pub elapsed_secs: f64,
    pub video_encoder: Option<String>,
    pub audio_encoder: Option<String>,
    /// files written (sequences have many)
    pub outputs: Vec<PathBuf>,
}

struct Job {
    info: JobInfo,
    sources: Option<JobSources>,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct State {
    jobs: Vec<Job>,
    next_id: u64,
    shutdown: bool,
}

struct Shared {
    state: Mutex<State>,
    /// wakes the worker (new job / shutdown)
    work: Condvar,
    /// wakes waiters (a job finished)
    done: Condvar,
}

/// Background render queue. Jobs run sequentially in the order they were
/// added; each can be cancelled while queued or running.
pub struct RenderQueue {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl Default for RenderQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderQueue {
    pub fn new() -> RenderQueue {
        let shared = Arc::new(Shared { state: Mutex::new(State { next_id: 1, ..Default::default() }), work: Condvar::new(), done: Condvar::new() });
        let s2 = shared.clone();
        let worker = std::thread::Builder::new().name("render-queue".into()).spawn(move || worker(s2)).expect("spawn render queue");
        RenderQueue { shared, worker: Some(worker) }
    }

    /// Add a job; returns its id.
    pub fn push(&self, name: &str, settings: ExportSettings, output: PathBuf, sources: JobSources) -> u64 {
        let mut st = self.shared.state.lock();
        let id = st.next_id;
        st.next_id += 1;
        st.jobs.push(Job {
            info: JobInfo {
                id,
                name: name.to_string(),
                settings,
                output,
                status: JobStatus::Queued,
                progress: 0.0,
                eta_secs: None,
                fps: 0.0,
                elapsed_secs: 0.0,
                video_encoder: None,
                audio_encoder: None,
                outputs: vec![],
            },
            sources: Some(sources),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        drop(st);
        self.shared.work.notify_all();
        id
    }

    pub fn jobs(&self) -> Vec<JobInfo> {
        self.shared.state.lock().jobs.iter().map(|j| j.info.clone()).collect()
    }

    pub fn job(&self, id: u64) -> Option<JobInfo> {
        self.shared.state.lock().jobs.iter().find(|j| j.info.id == id).map(|j| j.info.clone())
    }

    /// Cancel a queued or running job. Returns false if it already finished.
    pub fn cancel(&self, id: u64) -> bool {
        let mut st = self.shared.state.lock();
        let Some(j) = st.jobs.iter_mut().find(|j| j.info.id == id) else { return false };
        match j.info.status {
            JobStatus::Queued => {
                j.info.status = JobStatus::Cancelled;
                j.sources = None;
                drop(st);
                self.shared.done.notify_all();
                true
            }
            JobStatus::Running => {
                j.cancel.store(true, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    pub fn cancel_all(&self) {
        let ids: Vec<u64> = self.jobs().iter().filter(|j| !j.status.is_finished()).map(|j| j.id).collect();
        for id in ids {
            self.cancel(id);
        }
    }

    /// Forget finished jobs.
    pub fn clear_finished(&self) {
        self.shared.state.lock().jobs.retain(|j| !j.info.status.is_finished());
    }

    /// Block until the job finishes (or `timeout`); returns its final info.
    pub fn wait(&self, id: u64, timeout: Option<Duration>) -> Option<JobInfo> {
        let deadline = timeout.map(|t| std::time::Instant::now() + t);
        let mut st = self.shared.state.lock();
        loop {
            let info = st.jobs.iter().find(|j| j.info.id == id).map(|j| j.info.clone())?;
            if info.status.is_finished() {
                return Some(info);
            }
            match deadline {
                Some(d) => {
                    if self.shared.done.wait_until(&mut st, d).timed_out() {
                        return st.jobs.iter().find(|j| j.info.id == id).map(|j| j.info.clone());
                    }
                }
                None => self.shared.done.wait(&mut st),
            }
        }
    }

    /// Block until no job is queued or running.
    pub fn wait_idle(&self) {
        let mut st = self.shared.state.lock();
        while st.jobs.iter().any(|j| !j.info.status.is_finished()) {
            self.shared.done.wait(&mut st);
        }
    }

    pub fn is_idle(&self) -> bool {
        self.shared.state.lock().jobs.iter().all(|j| j.info.status.is_finished())
    }
}

impl Drop for RenderQueue {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock();
            st.shutdown = true;
            for j in st.jobs.iter() {
                j.cancel.store(true, Ordering::Relaxed);
            }
        }
        self.shared.work.notify_all();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

fn worker(shared: Arc<Shared>) {
    loop {
        // next queued job, in insertion order
        let (id, settings, output, mut sources, cancel) = {
            let mut st = shared.state.lock();
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(j) = st.jobs.iter_mut().find(|j| j.info.status == JobStatus::Queued) {
                    j.info.status = JobStatus::Running;
                    let src = j.sources.take().expect("queued job has sources");
                    break (j.info.id, j.info.settings.clone(), j.info.output.clone(), src, j.cancel.clone());
                }
                shared.work.wait(&mut st);
            }
        };
        let sh = shared.clone();
        let mut on_progress = move |p: &crate::ExportProgress| {
            let mut st = sh.state.lock();
            if let Some(j) = st.jobs.iter_mut().find(|j| j.info.id == id) {
                j.info.progress = p.fraction;
                j.info.fps = p.fps;
                j.info.elapsed_secs = p.elapsed_secs;
                j.info.eta_secs = if p.done > 0 { Some(p.eta_secs) } else { None };
            }
        };
        let result = {
            let video: Option<&mut dyn FrameSource> = match sources.video.as_mut() {
                Some(v) => Some(v.as_mut()),
                None => None,
            };
            let audio: Option<&mut dyn AudioSource> = match sources.audio.as_mut() {
                Some(a) => Some(a.as_mut()),
                None => None,
            };
            // a panic in app code (sources) must not kill the queue
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| export(&settings, &output, sources.duration, video, audio, &mut on_progress, &cancel)))
        };
        drop(sources);
        let mut st = shared.state.lock();
        if let Some(j) = st.jobs.iter_mut().find(|j| j.info.id == id) {
            match result {
                Ok(Ok(r)) => {
                    j.info.status = JobStatus::Done;
                    j.info.progress = 1.0;
                    j.info.eta_secs = Some(0.0);
                    j.info.fps = r.fps;
                    j.info.elapsed_secs = r.elapsed_secs;
                    j.info.video_encoder = r.video_encoder;
                    j.info.audio_encoder = r.audio_encoder;
                    j.info.outputs = r.outputs;
                }
                Ok(Err(e)) if is_cancelled(&e) => j.info.status = JobStatus::Cancelled,
                Ok(Err(e)) => {
                    log::warn!("render \"{}\" falhou: {e:#}", j.info.name);
                    j.info.status = JobStatus::Failed(format!("{e:#}"))
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&output);
                    j.info.status = JobStatus::Failed("falha interna (panic) durante a exportação".into())
                }
            }
        }
        drop(st);
        shared.done.notify_all();
    }
}
