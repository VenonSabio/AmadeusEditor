//! Audio decoding with Symphonia (pure Rust) and high quality resampling.

use std::fs::File;

use anyhow::{anyhow, Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{Decoder, DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymErr;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::core::units::{Time, TimeBase};

#[derive(Clone, Debug, Default)]
pub struct AudioInfo {
    pub sample_rate: u32,
    pub channels: u32,
    pub duration: f64,
    pub codec: String,
}

pub struct AudioDecoder {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    time_base: Option<TimeBase>,
    pub info: AudioInfo,
    /// source time of the next sample the decoder will produce (sequential reads)
    cursor: f64,
}

fn open_format(path: &str) -> Result<(Box<dyn FormatReader>, Hint)> {
    let file = File::open(path).with_context(|| format!("open {path}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = std::path::Path::new(path).extension() {
        hint.with_extension(&ext.to_string_lossy());
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default())
        .map_err(|e| anyhow!("unsupported audio container: {e}"))?;
    Ok((probed.format, hint))
}

impl AudioDecoder {
    pub fn open(path: &str) -> Result<AudioDecoder> {
        let (format, _) = open_format(path)?;
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some())
            .ok_or_else(|| anyhow!("no audio track"))?;
        let cp = track.codec_params.clone();
        let decoder = symphonia::default::get_codecs()
            .make(&cp, &DecoderOptions::default())
            .map_err(|e| anyhow!("unsupported audio codec: {e}"))?;
        let sample_rate = cp.sample_rate.unwrap_or(48000);
        let channels = cp.channels.map(|c| c.count() as u32).unwrap_or(2);
        let duration = match (cp.n_frames, cp.time_base) {
            (Some(n), Some(tb)) => {
                let t = tb.calc_time(n);
                t.seconds as f64 + t.frac
            }
            (Some(n), None) => n as f64 / sample_rate as f64,
            _ => 0.0,
        };
        let codec = symphonia::default::get_codecs().get_codec(cp.codec).map(|d| d.short_name.to_string()).unwrap_or_default();
        let track_id = track.id;
        Ok(AudioDecoder { format, decoder, track_id, time_base: cp.time_base, info: AudioInfo { sample_rate, channels, duration, codec }, cursor: 0.0 })
    }

    fn ts_to_secs(&self, ts: u64) -> f64 {
        match self.time_base {
            Some(tb) => {
                let t = tb.calc_time(ts);
                t.seconds as f64 + t.frac
            }
            None => ts as f64 / self.info.sample_rate as f64,
        }
    }

    fn seek(&mut self, t: f64) -> Result<()> {
        let t = t.max(0.0);
        let time = Time::new(t.floor() as u64, t.fract());
        match self.format.seek(SeekMode::Accurate, SeekTo::Time { time, track_id: Some(self.track_id) }) {
            Ok(_) => {}
            Err(SymErr::SeekError(_)) | Err(SymErr::IoError(_)) => {
                // some streams can't seek: reopen at 0 is handled by caller
                return Err(anyhow!("seek failed"));
            }
            Err(e) => return Err(anyhow!("seek: {e}")),
        }
        self.decoder.reset();
        self.cursor = t;
        Ok(())
    }

    /// Decode source-rate stereo samples covering [t0, t1). Returns interleaved
    /// L/R f32 with exactly round((t1-t0)*rate) frames (silence where nothing decodes).
    pub fn decode_range(&mut self, t0: f64, t1: f64) -> Result<Vec<f32>> {
        let rate = self.info.sample_rate as f64;
        let frames = ((t1 - t0) * rate).round().max(0.0) as usize;
        let mut out = vec![0.0f32; frames * 2];
        if frames == 0 {
            return Ok(out);
        }
        // seek unless we are already positioned right before t0 (sequential playback)
        if !(self.cursor <= t0 + 1e-3 && t0 - self.cursor < 0.5) {
            if self.seek(t0).is_err() {
                return Ok(out);
            }
        }
        let mut sb: Option<SampleBuffer<f32>> = None;
        loop {
            let packet = match self.format.next_packet() {
                Ok(p) => p,
                Err(SymErr::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(SymErr::ResetRequired) => {
                    self.decoder.reset();
                    continue;
                }
                Err(_) => break,
            };
            if packet.track_id() != self.track_id {
                continue;
            }
            let pts = self.ts_to_secs(packet.ts());
            let decoded = match self.decoder.decode(&packet) {
                Ok(d) => d,
                Err(SymErr::DecodeError(_)) => continue,
                Err(_) => break,
            };
            let spec = *decoded.spec();
            let ch = spec.channels.count().max(1);
            let need = decoded.capacity() as u64;
            if sb.as_ref().map(|b| b.capacity() < need as usize * ch).unwrap_or(true) {
                sb = Some(SampleBuffer::<f32>::new(need, spec));
            }
            let buf = sb.as_mut().unwrap();
            buf.copy_interleaved_ref(decoded);
            let samples = buf.samples();
            let n = samples.len() / ch;
            let start_idx = ((pts - t0) * rate).round() as i64;
            for i in 0..n {
                let oi = start_idx + i as i64;
                if oi < 0 {
                    continue;
                }
                if oi as usize >= frames {
                    break;
                }
                let s = &samples[i * ch..i * ch + ch];
                let (l, r) = downmix(s);
                out[oi as usize * 2] = l;
                out[oi as usize * 2 + 1] = r;
            }
            let pend = pts + n as f64 / rate;
            self.cursor = pend;
            if pend >= t1 {
                break;
            }
        }
        Ok(out)
    }
}

/// Any channel layout to stereo (ITU style downmix for 5.1).
fn downmix(s: &[f32]) -> (f32, f32) {
    match s.len() {
        1 => (s[0], s[0]),
        2 => (s[0], s[1]),
        3 => (s[0] + 0.707 * s[2], s[1] + 0.707 * s[2]),
        4 => (s[0] + 0.707 * s[2], s[1] + 0.707 * s[3]),
        n if n >= 6 => {
            // FL FR FC LFE SL SR
            let l = s[0] + 0.707 * s[2] + 0.707 * s[4];
            let r = s[1] + 0.707 * s[2] + 0.707 * s[5];
            (l * 0.6, r * 0.6)
        }
        _ => (s[0], s[1]),
    }
}

pub fn probe_audio(path: &str) -> Result<AudioInfo> {
    let mut d = AudioDecoder::open(path)?;
    if d.info.duration <= 0.0 {
        // unknown length (some VBR MP3/OGG): scan packets
        let mut last = 0.0;
        while let Ok(p) = d.format.next_packet() {
            if p.track_id() == d.track_id {
                last = d.ts_to_secs(p.ts() + p.dur());
            }
        }
        d.info.duration = last;
    }
    Ok(d.info.clone())
}

// ---------------------------------------------------------------- resampling

const HALF_TAPS: i64 = 24;

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Windowed-sinc resampler (Blackman window, anti-aliased when downsampling).
/// `src` is interleaved stereo starting at source time `src_t0`; returns
/// `out_frames` stereo frames starting at `out_t0` at `out_rate`.
pub fn resample(src: &[f32], src_rate: u32, src_t0: f64, out_rate: u32, out_t0: f64, out_frames: usize) -> Vec<f32> {
    let n_src = (src.len() / 2) as i64;
    let mut out = vec![0.0f32; out_frames * 2];
    if n_src == 0 {
        return out;
    }
    if src_rate == out_rate {
        let off = ((out_t0 - src_t0) * src_rate as f64).round() as i64;
        for i in 0..out_frames as i64 {
            let j = off + i;
            if j >= 0 && j < n_src {
                out[i as usize * 2] = src[j as usize * 2];
                out[i as usize * 2 + 1] = src[j as usize * 2 + 1];
            }
        }
        return out;
    }
    let ratio = out_rate as f64 / src_rate as f64;
    let cutoff = ratio.min(1.0) * 0.97;
    let half = (HALF_TAPS as f64 / cutoff).ceil() as i64;
    for i in 0..out_frames {
        let t = out_t0 + i as f64 / out_rate as f64;
        let pos = (t - src_t0) * src_rate as f64;
        let center = pos.floor() as i64;
        let (mut l, mut r, mut wsum) = (0.0f64, 0.0f64, 0.0f64);
        for j in (center - half + 1)..=(center + half) {
            if j < 0 || j >= n_src {
                continue;
            }
            let x = pos - j as f64;
            let wx = x / half as f64;
            if wx.abs() >= 1.0 {
                continue;
            }
            // Blackman window
            let a = std::f64::consts::PI * (wx + 1.0);
            let win = 0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos();
            let k = cutoff * sinc(cutoff * x) * win;
            l += k * src[j as usize * 2] as f64;
            r += k * src[j as usize * 2 + 1] as f64;
            wsum += k;
        }
        // normalize DC gain (keeps edges from dipping)
        let g = if wsum.abs() > 1e-6 { 1.0 / wsum } else { 0.0 };
        out[i * 2] = (l * g) as f32;
        out[i * 2 + 1] = (r * g) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav(path: &std::path::Path, rate: u32, secs: f64, freq: f64, channels: u16) {
        let spec = hound::WavSpec { channels, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        let n = (rate as f64 * secs) as usize;
        for i in 0..n {
            let v = (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin() * 0.5;
            for _ in 0..channels {
                w.write_sample((v * 32767.0) as i16).unwrap();
            }
        }
        w.finalize().unwrap();
    }

    #[test]
    fn decode_wav_and_seek() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.wav");
        write_wav(&p, 44100, 3.0, 440.0, 1);
        let info = probe_audio(p.to_str().unwrap()).unwrap();
        assert_eq!(info.sample_rate, 44100);
        assert!((info.duration - 3.0).abs() < 0.01);
        let mut d = AudioDecoder::open(p.to_str().unwrap()).unwrap();
        let s = d.decode_range(1.0, 1.5).unwrap();
        assert_eq!(s.len(), 22050 * 2);
        // the decoded slice must match the sine at that time (seek accuracy)
        let expect = (2.0 * std::f64::consts::PI * 440.0 * 1.0).sin() * 0.5;
        assert!((s[0] as f64 - expect).abs() < 0.01, "{} vs {}", s[0], expect);
        let rms: f64 = (s.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt();
        assert!((rms - 0.3535).abs() < 0.01);
    }

    #[test]
    fn resample_keeps_tone() {
        let rate = 44100;
        let n = rate as usize;
        let mut src = vec![0.0f32; n * 2];
        for i in 0..n {
            let v = (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / rate as f64).sin() as f32 * 0.5;
            src[i * 2] = v;
            src[i * 2 + 1] = v;
        }
        let out = resample(&src, rate, 0.0, 48000, 0.25, 4800);
        for i in 0..4800 {
            let t = 0.25 + i as f64 / 48000.0;
            let e = (2.0 * std::f64::consts::PI * 1000.0 * t).sin() * 0.5;
            assert!((out[i * 2] as f64 - e).abs() < 0.01, "i={i} {} vs {e}", out[i * 2]);
        }
    }
}
