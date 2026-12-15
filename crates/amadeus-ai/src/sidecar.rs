//! Python sidecar plumbing: finding a working Python, locating the scripts in
//! `tools/ai`, running a script with progress parsing and cancellation, and
//! writing WAV files for the sidecars to read.
//!
//! Sidecar protocol (stdout, one message per line):
//! * `PROGRESS <0..1>` — progress of the whole run
//! * `STATUS <text>` — status line for the UI
//! * `ERROR <text>` — fatal error (the script then exits non-zero)
//! * anything else is logged.
//!
//! The result is written by the script as JSON to the `--out` path.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use parking_lot::Mutex;

use crate::jobs::{Cancelled, JobCtx};

/// A `Command` that does not flash a console window on Windows.
pub fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

/// How to launch Python: program plus leading args (e.g. `py -3`).
#[derive(Clone, Debug, PartialEq)]
pub struct PythonCmd {
    pub program: PathBuf,
    pub pre_args: Vec<String>,
    pub version: String,
}

impl PythonCmd {
    pub fn command(&self) -> Command {
        let mut c = hidden_command(&self.program);
        c.args(&self.pre_args);
        c.env("PYTHONIOENCODING", "utf-8").env("PYTHONUNBUFFERED", "1");
        c
    }

    /// Whether `import <module>` works.
    pub fn has_module(&self, module: &str) -> bool {
        let code = format!("import {module}");
        self.command().args(["-c", &code]).stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
    }
}

/// Run `cmd` and return stdout if it succeeds within `timeout`.
fn output_with_timeout(mut cmd: Command, timeout: Duration) -> Option<String> {
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::null()).stdin(Stdio::null()).spawn().ok()?;
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                if !st.success() {
                    return None;
                }
                let mut s = String::new();
                use std::io::Read;
                child.stdout.take()?.read_to_string(&mut s).ok()?;
                return Some(s);
            }
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                return None;
            }
        }
    }
}

fn probe_python(program: &Path, pre: &[&str]) -> Option<PythonCmd> {
    let cand = PythonCmd { program: program.to_path_buf(), pre_args: pre.iter().map(|s| s.to_string()).collect(), version: String::new() };
    // The Microsoft Store python stub fails intermittently on first launch:
    // try twice before giving up on a candidate.
    for _ in 0..2 {
        let mut c = cand.command();
        c.args(["-c", "import sys; print(sys.version.split()[0]); print(sys.version_info[0])"]);
        if let Some(out) = output_with_timeout(c, Duration::from_secs(20)) {
            let mut l = out.lines();
            let ver = l.next().unwrap_or("").trim().to_string();
            if l.next().map(|s| s.trim() == "3").unwrap_or(false) {
                return Some(PythonCmd { version: ver, ..cand });
            }
        }
    }
    None
}

/// Candidate Python launchers, most specific first.
pub fn python_candidates(configured: Option<&Path>) -> Vec<(PathBuf, Vec<&'static str>)> {
    let mut v: Vec<(PathBuf, Vec<&'static str>)> = vec![];
    if let Some(p) = configured {
        v.push((p.to_path_buf(), vec![]));
    }
    if let Ok(p) = std::env::var("AMADEUS_PYTHON") {
        v.push((PathBuf::from(p), vec![]));
    }
    v.push((PathBuf::from("py"), vec!["-3"]));
    v.push((PathBuf::from("python"), vec![]));
    v.push((PathBuf::from("python3"), vec![]));
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        let la = PathBuf::from(la);
        v.push((la.join("Microsoft").join("WindowsApps").join("python.exe"), vec![]));
        v.push((la.join("Microsoft").join("WindowsApps").join("python3.exe"), vec![]));
        if let Ok(rd) = std::fs::read_dir(la.join("Programs").join("Python")) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for d in dirs.into_iter().rev() {
                v.push((d.join("python.exe"), vec![]));
            }
        }
    }
    v
}

static PYTHON: OnceLock<Mutex<Option<Option<PythonCmd>>>> = OnceLock::new();

/// Find a working Python 3 (cached after the first successful probe; a
/// failed probe is retried on the next call). `configured` comes from the
/// app settings and always wins.
pub fn find_python(configured: Option<&Path>) -> Option<PythonCmd> {
    let cell = PYTHON.get_or_init(|| Mutex::new(None));
    if configured.is_none() {
        if let Some(Some(p)) = cell.lock().as_ref() {
            return Some(p.clone());
        }
    }
    for (prog, pre) in python_candidates(configured) {
        if let Some(p) = probe_python(&prog, &pre) {
            if configured.is_none() {
                *cell.lock() = Some(Some(p.clone()));
            }
            return Some(p);
        }
    }
    None
}

/// Directory holding the sidecar scripts (`tools/ai`).
pub fn tools_dir() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = vec![];
    if let Ok(d) = std::env::var("AMADEUS_TOOLS_DIR") {
        cands.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe() {
        for a in exe.ancestors().skip(1).take(5) {
            cands.push(a.join("tools").join("ai"));
        }
    }
    cands.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("tools").join("ai"));
    cands.into_iter().find(|d| d.join("transcribe.py").exists())
}

pub fn script_path(name: &str) -> Result<PathBuf> {
    let d = tools_dir().ok_or_else(|| anyhow!("pasta tools/ai não encontrada (defina AMADEUS_TOOLS_DIR)"))?;
    let p = d.join(name);
    if !p.exists() {
        bail!("script {} não encontrado", p.display());
    }
    Ok(p)
}

/// One parsed protocol line.
#[derive(Clone, Debug, PartialEq)]
pub enum SidecarMsg {
    Progress(f32),
    Status(String),
    Error(String),
    Other(String),
}

pub fn parse_line(l: &str) -> SidecarMsg {
    let l = l.trim_end();
    if let Some(r) = l.strip_prefix("PROGRESS ") {
        if let Ok(p) = r.trim().parse::<f32>() {
            return SidecarMsg::Progress(p);
        }
    }
    if let Some(r) = l.strip_prefix("STATUS ") {
        return SidecarMsg::Status(r.to_string());
    }
    if let Some(r) = l.strip_prefix("ERROR ") {
        return SidecarMsg::Error(r.to_string());
    }
    SidecarMsg::Other(l.to_string())
}

/// Run a sidecar script. Progress lines are mapped into [p0, p1] of the job.
/// The child is killed when the job is cancelled.
pub fn run_script(py: &PythonCmd, script: &Path, args: &[String], ctx: &JobCtx, p0: f32, p1: f32) -> Result<()> {
    let mut cmd = py.command();
    cmd.arg(script).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().with_context(|| format!("iniciar {}", script.display()))?;
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    // lossy line reader: a stray non-UTF-8 byte must not stop draining the
    // pipe (the child would block on a full pipe)
    fn lossy_lines(r: impl std::io::Read, mut f: impl FnMut(String)) {
        let mut br = BufReader::new(r);
        let mut buf = vec![];
        loop {
            buf.clear();
            match br.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => f(String::from_utf8_lossy(&buf).trim_end_matches(['\r', '\n']).to_string()),
            }
        }
    }
    let t_out = std::thread::spawn(move || {
        lossy_lines(stdout, |l| {
            let _ = tx.send(l);
        });
    });
    let err_tail = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
    let et = err_tail.clone();
    let t_err = std::thread::spawn(move || {
        lossy_lines(stderr, |l| {
            log::debug!("sidecar stderr: {l}");
            let mut v = et.lock();
            v.push(l);
            if v.len() > 30 {
                v.remove(0);
            }
        });
    });
    let mut error: Option<String> = None;
    let status = loop {
        if ctx.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Cancelled.into());
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(l) => match parse_line(&l) {
                SidecarMsg::Progress(p) => ctx.set_progress(p0 + (p1 - p0) * p.clamp(0.0, 1.0)),
                SidecarMsg::Status(s) => ctx.set_status(s),
                SidecarMsg::Error(e) => error = Some(e),
                SidecarMsg::Other(o) => log::debug!("sidecar: {o}"),
            },
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(Some(st)) = child.try_wait() {
                    // drain what is left
                    while let Ok(l) = rx.recv_timeout(Duration::from_millis(200)) {
                        if let SidecarMsg::Error(e) = parse_line(&l) {
                            error = Some(e);
                        }
                    }
                    break st;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break child.wait()?,
        }
    };
    let _ = t_out.join();
    let _ = t_err.join();
    if !status.success() {
        let tail = err_tail.lock().join("\n");
        bail!("{} falhou: {}\n{}", script.file_name().unwrap_or_default().to_string_lossy(), error.unwrap_or_else(|| format!("código {status}")), tail);
    }
    if let Some(e) = error {
        bail!("{e}");
    }
    Ok(())
}

// ------------------------------------------------------------------ WAV

/// Streaming 16-bit PCM WAV writer.
pub struct WavWriter {
    f: std::io::BufWriter<std::fs::File>,
    channels: u16,
    frames: u32,
}

impl WavWriter {
    pub fn create(path: &Path, rate: u32, channels: u16) -> Result<WavWriter> {
        let f = std::fs::File::create(path).with_context(|| format!("criar {}", path.display()))?;
        let mut w = WavWriter { f: std::io::BufWriter::new(f), channels, frames: 0 };
        w.header(rate, 0)?;
        Ok(w)
    }
    fn header(&mut self, rate: u32, frames: u32) -> Result<()> {
        let data = frames * self.channels as u32 * 2;
        let f = &mut self.f;
        f.write_all(b"RIFF")?;
        f.write_all(&(36 + data).to_le_bytes())?;
        f.write_all(b"WAVEfmt ")?;
        f.write_all(&16u32.to_le_bytes())?;
        f.write_all(&1u16.to_le_bytes())?;
        f.write_all(&self.channels.to_le_bytes())?;
        f.write_all(&rate.to_le_bytes())?;
        f.write_all(&(rate * self.channels as u32 * 2).to_le_bytes())?;
        f.write_all(&(self.channels * 2).to_le_bytes())?;
        f.write_all(&16u16.to_le_bytes())?;
        f.write_all(b"data")?;
        f.write_all(&data.to_le_bytes())?;
        Ok(())
    }
    /// Interleaved samples.
    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        for s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            self.f.write_all(&v.to_le_bytes())?;
        }
        self.frames += (samples.len() / self.channels as usize) as u32;
        Ok(())
    }
    pub fn finish(mut self, rate: u32) -> Result<()> {
        use std::io::Seek;
        self.f.flush()?;
        self.f.seek(std::io::SeekFrom::Start(0))?;
        let frames = self.frames;
        self.header(rate, frames)?;
        self.f.flush()?;
        Ok(())
    }
}

/// Read a 16-bit PCM or 32-bit float WAV into interleaved f32 + (rate, channels).
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32, u16)> {
    let b = std::fs::read(path)?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        bail!("não é WAV");
    }
    let (mut fmt, mut rate, mut ch, mut bits) = (1u16, 0u32, 0u16, 16u16);
    let mut i = 12;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let sz = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        let body = &b[i + 8..(i + 8 + sz).min(b.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt = u16::from_le_bytes([body[0], body[1]]);
            ch = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
            if fmt == 0xFFFE && body.len() >= 26 {
                fmt = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            let s: Vec<f32> = match (fmt, bits) {
                (1, 16) => body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
                (3, 32) => body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                _ => bail!("formato WAV não suportado ({fmt}/{bits})"),
            };
            return Ok((s, rate, ch));
        }
        i += 8 + sz + (sz & 1);
    }
    bail!("WAV sem dados")
}

/// Extract `[t0, t0+dur)` of a media file as a WAV at `rate` (mono or stereo),
/// streaming through `MediaPool::audio` in 30 s chunks.
pub fn extract_wav(pool: &amadeus_media::MediaPool, media_path: &str, t0: f64, dur: f64, rate: u32, mono: bool, out: &Path, ctx: &JobCtx, p0: f32, p1: f32) -> Result<()> {
    let ch = if mono { 1 } else { 2 };
    let mut w = WavWriter::create(out, rate, ch)?;
    let total = (dur * rate as f64).round().max(0.0) as usize;
    let chunk = rate as usize * 30;
    let mut done = 0usize;
    while done < total {
        ctx.check()?;
        let n = chunk.min(total - done);
        let st = pool.audio(media_path, t0 + done as f64 / rate as f64, n, rate);
        if mono {
            let m: Vec<f32> = st.chunks_exact(2).map(|c| 0.5 * (c[0] + c[1])).collect();
            w.write(&m)?;
        } else {
            w.write(&st)?;
        }
        done += n;
        ctx.set_progress(p0 + (p1 - p0) * done as f32 / total.max(1) as f32);
    }
    w.finish(rate)
}

/// Unique temp file path for sidecar I/O. Lives in the system temp folder:
/// the Microsoft Store Python virtualises writes under %LOCALAPPDATA%
/// (except Temp), so files it wrote into the app cache would be invisible to
/// us. Results that must persist are moved by the Rust side.
pub fn temp_path(stem: &str, ext: &str) -> PathBuf {
    let d = std::env::temp_dir().join("amadeus-ai");
    let _ = std::fs::create_dir_all(&d);
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    d.join(format!("{stem}-{}-{n}.{ext}", std::process::id()))
}

/// Move a file, falling back to copy + delete across volumes.
pub fn move_file(from: &Path, to: &Path) -> Result<()> {
    if std::fs::rename(from, to).is_ok() {
        return Ok(());
    }
    std::fs::copy(from, to).with_context(|| format!("copiar {} -> {}", from.display(), to.display()))?;
    let _ = std::fs::remove_file(from);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_lines() {
        assert_eq!(parse_line("PROGRESS 0.5"), SidecarMsg::Progress(0.5));
        assert_eq!(parse_line("STATUS Carregando modelo"), SidecarMsg::Status("Carregando modelo".into()));
        assert_eq!(parse_line("ERROR boom"), SidecarMsg::Error("boom".into()));
        assert!(matches!(parse_line("hello"), SidecarMsg::Other(_)));
    }

    #[test]
    fn wav_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.wav");
        let mut w = WavWriter::create(&p, 16000, 1).unwrap();
        let s: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        w.write(&s).unwrap();
        w.finish(16000).unwrap();
        let (r, rate, ch) = read_wav(&p).unwrap();
        assert_eq!((rate, ch, r.len()), (16000, 1, 1600));
        assert!((r[100] - s[100]).abs() < 1e-3);
    }
}
