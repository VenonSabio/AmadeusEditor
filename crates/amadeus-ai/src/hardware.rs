//! Hardware detection (GPU via nvidia-smi, CPU cores, RAM) and default
//! choices for the AI backends.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::sidecar::hidden_command;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_free_mb: u64,
    pub driver: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hardware {
    pub gpus: Vec<GpuInfo>,
    pub cpu_cores: usize,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
}

/// Defaults picked from the hardware for faster-whisper.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WhisperDefaults {
    /// "large-v3", "medium", "small", "base"
    pub model: String,
    /// "cuda" or "cpu"
    pub device: String,
    /// "float16", "int8_float16", "int8"
    pub compute_type: String,
}

impl Hardware {
    pub fn has_cuda(&self) -> bool {
        !self.gpus.is_empty()
    }

    pub fn best_gpu(&self) -> Option<&GpuInfo> {
        self.gpus.iter().max_by_key(|g| g.vram_total_mb)
    }

    pub fn whisper_defaults(&self) -> WhisperDefaults {
        match self.best_gpu() {
            Some(g) if g.vram_free_mb >= 5500 || (g.vram_free_mb == 0 && g.vram_total_mb >= 8000) => {
                WhisperDefaults { model: "large-v3".into(), device: "cuda".into(), compute_type: "float16".into() }
            }
            Some(g) if g.vram_free_mb >= 3000 => WhisperDefaults { model: "medium".into(), device: "cuda".into(), compute_type: "float16".into() },
            Some(g) if g.vram_free_mb >= 1500 => WhisperDefaults { model: "small".into(), device: "cuda".into(), compute_type: "int8_float16".into() },
            _ => WhisperDefaults {
                model: if self.cpu_cores >= 8 && self.ram_total_mb >= 12000 { "small".into() } else { "base".into() },
                device: "cpu".into(),
                compute_type: "int8".into(),
            },
        }
    }

    /// "cuda" when a GPU with ≥ 3 GB free is present (HTDemucs needs ~3 GB).
    pub fn demucs_device(&self) -> &'static str {
        match self.best_gpu() {
            Some(g) if g.vram_free_mb >= 2500 || g.vram_free_mb == 0 => "cuda",
            _ => "cpu",
        }
    }

    /// One-line Portuguese summary for the UI.
    pub fn summary(&self) -> String {
        let gpu = match self.best_gpu() {
            Some(g) => format!("{} ({} MB VRAM, {} MB livres)", g.name, g.vram_total_mb, g.vram_free_mb),
            None => "sem GPU NVIDIA".into(),
        };
        format!("{gpu} · {} núcleos · {} MB RAM", self.cpu_cores, self.ram_total_mb)
    }
}

/// Parse `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version
/// --format=csv,noheader,nounits` output.
pub fn parse_nvidia_smi(out: &str) -> Vec<GpuInfo> {
    out.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(|s| s.trim()).collect();
            if f.len() < 3 || f[0].is_empty() {
                return None;
            }
            Some(GpuInfo {
                name: f[0].to_string(),
                vram_total_mb: f[1].parse().ok()?,
                vram_free_mb: f[2].parse().unwrap_or(0),
                driver: f.get(3).unwrap_or(&"").to_string(),
            })
        })
        .collect()
}

fn query_gpus() -> Vec<GpuInfo> {
    let out = hidden_command("nvidia-smi")
        .args(["--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"])
        .output();
    match out {
        Ok(o) if o.status.success() => parse_nvidia_smi(&String::from_utf8_lossy(&o.stdout)),
        _ => vec![],
    }
}

#[cfg(windows)]
fn ram_mb() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page: u64,
        avail_page: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_ext_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut m = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page: 0,
        avail_page: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_ext_virtual: 0,
    };
    // SAFETY: plain FFI call with a correctly sized, initialised struct.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
    if ok != 0 {
        (m.total_phys / (1024 * 1024), m.avail_phys / (1024 * 1024))
    } else {
        (0, 0)
    }
}

#[cfg(not(windows))]
fn ram_mb() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let get = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            / 1024
    };
    (get("MemTotal:"), get("MemAvailable:"))
}

/// Detect now (runs nvidia-smi; ~100 ms).
pub fn detect_now() -> Hardware {
    let (ram_total_mb, ram_free_mb) = ram_mb();
    Hardware {
        gpus: query_gpus(),
        cpu_cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
        ram_total_mb,
        ram_free_mb,
    }
}

/// Detected once per process.
pub fn detect() -> &'static Hardware {
    static HW: OnceLock<Hardware> = OnceLock::new();
    HW.get_or_init(detect_now)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_smi() {
        let g = parse_nvidia_smi("NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 11800, 566.03\n");
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].vram_total_mb, 16376);
        let hw = Hardware { gpus: g, cpu_cores: 20, ram_total_mb: 32000, ram_free_mb: 16000 };
        assert_eq!(hw.whisper_defaults().model, "large-v3");
        assert_eq!(hw.whisper_defaults().device, "cuda");
        let cpu = Hardware { gpus: vec![], cpu_cores: 4, ram_total_mb: 8000, ram_free_mb: 4000 };
        assert_eq!(cpu.whisper_defaults().device, "cpu");
        assert_eq!(cpu.demucs_device(), "cpu");
    }

    #[test]
    fn detect_runs() {
        let hw = detect_now();
        assert!(hw.cpu_cores >= 1);
        assert!(!hw.summary().is_empty());
    }
}
