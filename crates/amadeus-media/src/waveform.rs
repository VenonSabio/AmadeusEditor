//! Waveform peaks (min/max per bucket), computed once and cached on disk.

use std::io::{Read, Write};
use std::path::PathBuf;

use anyhow::Result;

/// Peak buckets per second stored on disk; views downsample from this.
pub const PEAKS_PER_SEC: u32 = 200;

#[derive(Clone, Debug, Default)]
pub struct Peaks {
    pub per_sec: u32,
    /// (min, max) of the mono mix per bucket, -1..1
    pub data: Vec<(f32, f32)>,
}

impl Peaks {
    pub fn duration(&self) -> f64 {
        self.data.len() as f64 / self.per_sec.max(1) as f64
    }

    /// Envelope over source range [t0,t1): min/max across buckets.
    pub fn range(&self, t0: f64, t1: f64) -> (f32, f32) {
        let a = (t0 * self.per_sec as f64).floor().max(0.0) as usize;
        let b = ((t1 * self.per_sec as f64).ceil() as usize).min(self.data.len());
        if a >= b {
            return (0.0, 0.0);
        }
        self.data[a..b].iter().fold((0.0f32, 0.0f32), |(lo, hi), &(mn, mx)| (lo.min(mn), hi.max(mx)))
    }

    pub fn from_samples(stereo: &[f32], rate: u32) -> Peaks {
        let per = (rate / PEAKS_PER_SEC).max(1) as usize;
        let frames = stereo.len() / 2;
        let mut data = Vec::with_capacity(frames / per + 1);
        let mut i = 0;
        while i < frames {
            let e = (i + per).min(frames);
            let (mut mn, mut mx) = (0.0f32, 0.0f32);
            for f in i..e {
                let v = 0.5 * (stereo[f * 2] + stereo[f * 2 + 1]);
                mn = mn.min(v);
                mx = mx.max(v);
            }
            data.push((mn, mx));
            i = e;
        }
        Peaks { per_sec: rate / per as u32, data }
    }

    fn cache_path(key: &str) -> PathBuf {
        crate::cache_dir().join(format!("{key}.peaks"))
    }

    pub fn load(key: &str) -> Option<Peaks> {
        let mut f = std::fs::File::open(Self::cache_path(key)).ok()?;
        let mut buf = vec![];
        f.read_to_end(&mut buf).ok()?;
        if buf.len() < 8 {
            return None;
        }
        let per_sec = u32::from_le_bytes(buf[0..4].try_into().ok()?);
        let n = u32::from_le_bytes(buf[4..8].try_into().ok()?) as usize;
        if buf.len() != 8 + n * 2 {
            return None;
        }
        let data = (0..n).map(|i| (buf[8 + i * 2] as i8 as f32 / 127.0, buf[9 + i * 2] as i8 as f32 / 127.0)).collect();
        Some(Peaks { per_sec, data })
    }

    pub fn save(&self, key: &str) -> Result<()> {
        let mut buf = Vec::with_capacity(8 + self.data.len() * 2);
        buf.extend_from_slice(&self.per_sec.to_le_bytes());
        buf.extend_from_slice(&(self.data.len() as u32).to_le_bytes());
        for &(mn, mx) in &self.data {
            buf.push((mn.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
            buf.push((mx.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
        }
        let mut f = std::fs::File::create(Self::cache_path(key))?;
        f.write_all(&buf)?;
        Ok(())
    }
}
