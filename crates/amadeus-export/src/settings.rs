//! Export settings, presets and size estimates.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Container {
    Mp4,
    Mov,
    Mkv,
    Webm,
    Gif,
    PngSeq,
    JpgSeq,
    /// audio only
    Wav,
    Mp3,
    /// AAC in .m4a
    Aac,
    Flac,
    Opus,
}

impl Container {
    pub const ALL: [Container; 12] = [
        Container::Mp4,
        Container::Mov,
        Container::Mkv,
        Container::Webm,
        Container::Gif,
        Container::PngSeq,
        Container::JpgSeq,
        Container::Wav,
        Container::Mp3,
        Container::Aac,
        Container::Flac,
        Container::Opus,
    ];

    pub fn extension(self) -> &'static str {
        match self {
            Container::Mp4 => "mp4",
            Container::Mov => "mov",
            Container::Mkv => "mkv",
            Container::Webm => "webm",
            Container::Gif => "gif",
            Container::PngSeq => "png",
            Container::JpgSeq => "jpg",
            Container::Wav => "wav",
            Container::Mp3 => "mp3",
            Container::Aac => "m4a",
            Container::Flac => "flac",
            Container::Opus => "opus",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Container::Mp4 => "MP4",
            Container::Mov => "QuickTime (MOV)",
            Container::Mkv => "Matroska (MKV)",
            Container::Webm => "WebM",
            Container::Gif => "GIF animado",
            Container::PngSeq => "Sequência de PNG",
            Container::JpgSeq => "Sequência de JPG",
            Container::Wav => "Áudio WAV",
            Container::Mp3 => "Áudio MP3",
            Container::Aac => "Áudio AAC (M4A)",
            Container::Flac => "Áudio FLAC",
            Container::Opus => "Áudio Opus",
        }
    }

    pub fn is_audio_only(self) -> bool {
        matches!(self, Container::Wav | Container::Mp3 | Container::Aac | Container::Flac | Container::Opus)
    }
    pub fn is_image_sequence(self) -> bool {
        matches!(self, Container::PngSeq | Container::JpgSeq)
    }
    pub fn has_video(self) -> bool {
        !self.is_audio_only()
    }
    pub fn has_audio(self) -> bool {
        !matches!(self, Container::Gif | Container::PngSeq | Container::JpgSeq)
    }
    /// Written without FFmpeg.
    pub fn is_native(self) -> bool {
        matches!(self, Container::Gif | Container::PngSeq | Container::JpgSeq | Container::Wav)
    }
    /// FFmpeg muxer name.
    pub fn ffmpeg_format(self) -> Option<&'static str> {
        Some(match self {
            Container::Mp4 => "mp4",
            Container::Mov => "mov",
            Container::Mkv => "matroska",
            Container::Webm => "webm",
            Container::Mp3 => "mp3",
            Container::Aac => "ipod",
            Container::Flac => "flac",
            Container::Opus => "ogg",
            Container::Wav => "wav",
            _ => return None,
        })
    }
    fn allows_video(self, c: VideoCodec) -> bool {
        use VideoCodec::*;
        match self {
            Container::Mp4 => matches!(c, H264 | Hevc | Av1 | Vp9),
            Container::Mov => matches!(c, H264 | Hevc | Prores),
            Container::Mkv => true,
            Container::Webm => matches!(c, Vp9 | Av1),
            _ => true,
        }
    }
    fn allows_audio(self, a: AudioCodec) -> bool {
        use AudioCodec::*;
        match self {
            Container::Mp4 => matches!(a, Aac | Opus | Flac | Mp3 | None),
            Container::Mov => matches!(a, Aac | Pcm16 | Pcm24 | None),
            Container::Mkv => true,
            Container::Webm => matches!(a, Opus | None),
            Container::Gif | Container::PngSeq | Container::JpgSeq => a == None,
            Container::Wav => matches!(a, Pcm16 | Pcm24),
            Container::Mp3 => a == Mp3,
            Container::Aac => a == Aac,
            Container::Flac => a == Flac,
            Container::Opus => a == Opus,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoCodec {
    H264,
    Hevc,
    Av1,
    Prores,
    Vp9,
}

impl VideoCodec {
    pub fn label(self) -> &'static str {
        match self {
            VideoCodec::H264 => "H.264",
            VideoCodec::Hevc => "H.265 / HEVC",
            VideoCodec::Av1 => "AV1",
            VideoCodec::Prores => "Apple ProRes",
            VideoCodec::Vp9 => "VP9",
        }
    }
    pub fn software_encoder(self) -> &'static str {
        match self {
            VideoCodec::H264 => "libx264",
            VideoCodec::Hevc => "libx265",
            VideoCodec::Av1 => "libsvtav1",
            VideoCodec::Prores => "prores_ks",
            VideoCodec::Vp9 => "libvpx-vp9",
        }
    }
    pub fn hardware_encoder(self) -> Option<&'static str> {
        match self {
            VideoCodec::H264 => Some("h264_nvenc"),
            VideoCodec::Hevc => Some("hevc_nvenc"),
            VideoCodec::Av1 => Some("av1_nvenc"),
            _ => None,
        }
    }
    /// Quality value comparable to x264 CRF 23 on this codec's scale.
    fn reference_crf(self) -> f32 {
        match self {
            VideoCodec::H264 => 23.0,
            VideoCodec::Hevc => 28.0,
            VideoCodec::Av1 => 35.0,
            VideoCodec::Vp9 => 33.0,
            VideoCodec::Prores => 23.0,
        }
    }
}

/// CRF/CQ (codec scale: x264/x265/NVENC 0-51, SVT-AV1/VP9 0-63) or bitrate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateControl {
    Crf(f32),
    BitrateKbps(u32),
}

/// Speed/quality trade-off, x264 names (mapped to NVENC p1-p7, SVT presets, VP9 cpu-used).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    Ultrafast,
    Superfast,
    Veryfast,
    Faster,
    Fast,
    Medium,
    Slow,
    Slower,
    Veryslow,
}

impl Preset {
    pub fn x264(self) -> &'static str {
        match self {
            Preset::Ultrafast => "ultrafast",
            Preset::Superfast => "superfast",
            Preset::Veryfast => "veryfast",
            Preset::Faster => "faster",
            Preset::Fast => "fast",
            Preset::Medium => "medium",
            Preset::Slow => "slow",
            Preset::Slower => "slower",
            Preset::Veryslow => "veryslow",
        }
    }
    pub fn nvenc(self) -> &'static str {
        match self {
            Preset::Ultrafast => "p1",
            Preset::Superfast => "p2",
            Preset::Veryfast | Preset::Faster => "p3",
            Preset::Fast => "p4",
            Preset::Medium => "p5",
            Preset::Slow => "p6",
            Preset::Slower | Preset::Veryslow => "p7",
        }
    }
    pub fn svtav1(self) -> u32 {
        match self {
            Preset::Ultrafast => 12,
            Preset::Superfast => 11,
            Preset::Veryfast => 10,
            Preset::Faster => 9,
            Preset::Fast => 8,
            Preset::Medium => 7,
            Preset::Slow => 5,
            Preset::Slower => 4,
            Preset::Veryslow => 2,
        }
    }
    pub fn vp9_cpu_used(self) -> u32 {
        match self {
            Preset::Ultrafast | Preset::Superfast => 8,
            Preset::Veryfast => 6,
            Preset::Faster | Preset::Fast => 5,
            Preset::Medium => 4,
            Preset::Slow => 2,
            Preset::Slower | Preset::Veryslow => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    Yuv420p,
    Yuv420p10,
    Yuv422p10,
    Yuv444p,
}

impl PixelFormat {
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            PixelFormat::Yuv420p => "yuv420p",
            PixelFormat::Yuv420p10 => "yuv420p10le",
            PixelFormat::Yuv422p10 => "yuv422p10le",
            PixelFormat::Yuv444p => "yuv444p",
        }
    }
    /// chroma subsampled horizontally / vertically
    fn needs_even(self) -> (bool, bool) {
        match self {
            PixelFormat::Yuv420p | PixelFormat::Yuv420p10 => (true, true),
            PixelFormat::Yuv422p10 => (true, false),
            PixelFormat::Yuv444p => (false, false),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioCodec {
    Aac,
    Opus,
    Flac,
    Pcm16,
    Pcm24,
    Mp3,
    None,
}

impl AudioCodec {
    pub fn encoder(self) -> Option<&'static str> {
        Some(match self {
            AudioCodec::Aac => "aac",
            AudioCodec::Opus => "libopus",
            AudioCodec::Flac => "flac",
            AudioCodec::Pcm16 => "pcm_s16le",
            AudioCodec::Pcm24 => "pcm_s24le",
            AudioCodec::Mp3 => "libmp3lame",
            AudioCodec::None => return None,
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            AudioCodec::Aac => "AAC",
            AudioCodec::Opus => "Opus",
            AudioCodec::Flac => "FLAC (sem perdas)",
            AudioCodec::Pcm16 => "PCM 16 bits",
            AudioCodec::Pcm24 => "PCM 24 bits",
            AudioCodec::Mp3 => "MP3",
            AudioCodec::None => "Sem áudio",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportSettings {
    pub container: Container,
    pub video_codec: VideoCodec,
    /// use NVENC when it is available
    pub hw: bool,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub rate: RateControl,
    pub preset: Preset,
    pub pix_fmt: PixelFormat,
    pub audio_codec: AudioCodec,
    pub audio_bitrate_kbps: u32,
    pub sample_rate: u32,
    pub channels: u32,
    /// timeline range (in, out) in seconds; None = everything
    pub range: Option<(f64, f64)>,
    /// two-pass encoding (not implemented: always single pass)
    pub two_pass: bool,
    /// keyframe interval in seconds (0 = encoder default)
    pub keyframe_secs: f64,
    /// JPG sequence quality 1-100
    pub jpeg_quality: u8,
    /// GIF Floyd-Steinberg dithering
    pub gif_dither: bool,
}

impl Default for ExportSettings {
    fn default() -> Self {
        ExportSettings {
            container: Container::Mp4,
            video_codec: VideoCodec::H264,
            hw: true,
            width: 1920,
            height: 1080,
            fps: 30.0,
            rate: RateControl::Crf(20.0),
            preset: Preset::Medium,
            pix_fmt: PixelFormat::Yuv420p,
            audio_codec: AudioCodec::Aac,
            audio_bitrate_kbps: 192,
            sample_rate: 48000,
            channels: 2,
            range: None,
            two_pass: false,
            keyframe_secs: 2.0,
            jpeg_quality: 92,
            gif_dither: true,
        }
    }
}

impl ExportSettings {
    /// Fix incompatible combinations (codec vs container, odd sizes for
    /// subsampled chroma, ranges of numbers).
    pub fn normalized(&self) -> ExportSettings {
        let mut s = self.clone();
        let c = s.container;
        if !c.allows_video(s.video_codec) {
            s.video_codec = match c {
                Container::Webm => VideoCodec::Vp9,
                _ => VideoCodec::H264,
            };
        }
        if s.video_codec == VideoCodec::Prores && !matches!(s.pix_fmt, PixelFormat::Yuv422p10 | PixelFormat::Yuv444p) {
            s.pix_fmt = PixelFormat::Yuv422p10;
        }
        if s.video_codec == VideoCodec::Vp9 && s.pix_fmt == PixelFormat::Yuv422p10 {
            s.pix_fmt = PixelFormat::Yuv420p10;
        }
        if !c.allows_audio(s.audio_codec) {
            s.audio_codec = match c {
                Container::Webm | Container::Opus => AudioCodec::Opus,
                Container::Mov if s.video_codec == VideoCodec::Prores => AudioCodec::Pcm24,
                Container::Mov | Container::Mp4 | Container::Aac => AudioCodec::Aac,
                Container::Wav => AudioCodec::Pcm16,
                Container::Mp3 => AudioCodec::Mp3,
                Container::Flac => AudioCodec::Flac,
                Container::Gif | Container::PngSeq | Container::JpgSeq => AudioCodec::None,
                Container::Mkv => s.audio_codec,
            };
        }
        s.fps = if s.fps.is_finite() { s.fps.clamp(1.0, 240.0) } else { 30.0 };
        s.width = s.width.clamp(2, 16384);
        s.height = s.height.clamp(2, 16384);
        if c.has_video() && !matches!(c, Container::Gif | Container::PngSeq | Container::JpgSeq) {
            let (ew, eh) = s.pix_fmt.needs_even();
            if ew {
                s.width &= !1;
            }
            if eh {
                s.height &= !1;
            }
        }
        s.channels = s.channels.clamp(1, 2);
        s.sample_rate = s.sample_rate.clamp(8000, 192000);
        if s.audio_codec == AudioCodec::Opus {
            s.sample_rate = 48000;
        }
        if s.audio_codec == AudioCodec::Mp3 && s.sample_rate > 48000 {
            s.sample_rate = 48000;
        }
        s.audio_bitrate_kbps = s.audio_bitrate_kbps.clamp(32, 512);
        s.jpeg_quality = s.jpeg_quality.clamp(1, 100);
        s.two_pass = false;
        s
    }

    /// Output frame count for a duration (after `range`).
    pub fn frame_count(&self, duration: f64) -> u64 {
        let (a, b) = self.span(duration);
        (((b - a) * self.fps) - 1e-6).ceil().max(0.0) as u64
    }

    /// Effective (start, end) in seconds.
    pub fn span(&self, duration: f64) -> (f64, f64) {
        let d = duration.max(0.0);
        match self.range {
            Some((a, b)) => {
                let a = a.clamp(0.0, d);
                let b = b.clamp(a, d);
                (a, b)
            }
            None => (0.0, d),
        }
    }
}

fn base(container: Container, codec: VideoCodec, w: u32, h: u32, fps: f64, crf: f32) -> ExportSettings {
    ExportSettings { container, video_codec: codec, width: w, height: h, fps, rate: RateControl::Crf(crf), ..Default::default() }
}

/// Built-in presets with Portuguese labels.
pub fn presets() -> Vec<(String, ExportSettings)> {
    use Container::*;
    use VideoCodec::*;
    let mut v = vec![
        ("YouTube 1080p (H.264)".to_string(), base(Mp4, H264, 1920, 1080, 30.0, 18.0)),
        ("YouTube 1440p (H.264)".to_string(), ExportSettings { audio_bitrate_kbps: 256, ..base(Mp4, H264, 2560, 1440, 30.0, 18.0) }),
        ("YouTube 4K (HEVC)".to_string(), ExportSettings { audio_bitrate_kbps: 320, ..base(Mp4, Hevc, 3840, 2160, 30.0, 20.0) }),
        ("TikTok / Reels / Shorts (1080x1920)".to_string(), base(Mp4, H264, 1080, 1920, 30.0, 18.0)),
        ("Instagram Feed retrato (1080x1350)".to_string(), base(Mp4, H264, 1080, 1350, 30.0, 19.0)),
        ("Instagram Quadrado (1080x1080)".to_string(), base(Mp4, H264, 1080, 1080, 30.0, 19.0)),
        (
            "Twitter / X (1280x720)".to_string(),
            ExportSettings { rate: RateControl::BitrateKbps(5000), audio_bitrate_kbps: 128, ..base(Mp4, H264, 1280, 720, 30.0, 0.0) },
        ),
        (
            "ProRes 422 HQ (master)".to_string(),
            ExportSettings {
                pix_fmt: PixelFormat::Yuv422p10,
                audio_codec: AudioCodec::Pcm24,
                hw: false,
                keyframe_secs: 0.0,
                ..base(Mov, Prores, 1920, 1080, 30.0, 0.0)
            },
        ),
        (
            "Arquivo quase sem perdas (MKV, HEVC 10 bits + FLAC)".to_string(),
            ExportSettings {
                pix_fmt: PixelFormat::Yuv420p10,
                audio_codec: AudioCodec::Flac,
                preset: Preset::Slow,
                hw: false,
                ..base(Mkv, Hevc, 1920, 1080, 30.0, 12.0)
            },
        ),
        (
            "Web (WebM VP9 + Opus)".to_string(),
            ExportSettings { audio_codec: AudioCodec::Opus, audio_bitrate_kbps: 128, preset: Preset::Fast, hw: false, ..base(Webm, Vp9, 1920, 1080, 30.0, 32.0) },
        ),
        ("GIF 480p".to_string(), ExportSettings { audio_codec: AudioCodec::None, ..base(Gif, H264, 854, 480, 15.0, 0.0) }),
        ("Sequência de PNG".to_string(), ExportSettings { audio_codec: AudioCodec::None, ..base(PngSeq, H264, 1920, 1080, 30.0, 0.0) }),
        ("Sequência de JPG".to_string(), ExportSettings { audio_codec: AudioCodec::None, ..base(JpgSeq, H264, 1920, 1080, 30.0, 0.0) }),
        ("Áudio WAV (16 bits)".to_string(), ExportSettings { audio_codec: AudioCodec::Pcm16, ..base(Wav, H264, 1920, 1080, 30.0, 0.0) }),
        ("Áudio MP3 (320 kbps)".to_string(), ExportSettings { audio_codec: AudioCodec::Mp3, audio_bitrate_kbps: 320, ..base(Mp3, H264, 1920, 1080, 30.0, 0.0) }),
    ];
    for (_, s) in v.iter_mut() {
        *s = s.normalized();
    }
    v
}

/// Rough output size in bytes (for the export dialog).
pub fn estimate_size(settings: &ExportSettings, duration: f64) -> u64 {
    let s = settings.normalized();
    let (a, b) = s.span(duration);
    let secs = (b - a).max(0.0);
    let frames = s.frame_count(duration) as f64;
    let px = s.width as f64 * s.height as f64;
    let c = s.container;
    let video_bytes = if !c.has_video() {
        0.0
    } else {
        match c {
            Container::Gif => px * frames * 0.25,
            Container::PngSeq => px * 4.0 * 0.45 * frames,
            Container::JpgSeq => px * frames * (0.08 + 0.004 * s.jpeg_quality as f64),
            _ => match s.rate {
                RateControl::BitrateKbps(k) => k as f64 * 1000.0 / 8.0 * secs,
                RateControl::Crf(q) => {
                    let bpp = match s.video_codec {
                        VideoCodec::Prores => 3.5,
                        VideoCodec::H264 => 0.085,
                        VideoCodec::Hevc => 0.055,
                        VideoCodec::Vp9 => 0.06,
                        VideoCodec::Av1 => 0.045,
                    };
                    let bpp = if s.video_codec == VideoCodec::Prores {
                        bpp
                    } else {
                        // 6 CRF steps halve the size (0-63 scales move half as fast)
                        let step = if matches!(s.video_codec, VideoCodec::Av1 | VideoCodec::Vp9) { 8.0 } else { 6.0 };
                        bpp * 2f64.powf((s.video_codec.reference_crf() - q) as f64 / step)
                    };
                    let tenbit = if matches!(s.pix_fmt, PixelFormat::Yuv420p10 | PixelFormat::Yuv422p10) { 1.1 } else { 1.0 };
                    bpp * tenbit * px * s.fps * secs / 8.0
                }
            },
        }
    };
    let ch = s.channels as f64;
    let sr = s.sample_rate as f64;
    let audio_bytes = if !c.has_audio() {
        0.0
    } else {
        match s.audio_codec {
            AudioCodec::None => 0.0,
            AudioCodec::Pcm16 => sr * ch * 2.0 * secs,
            AudioCodec::Pcm24 => sr * ch * 3.0 * secs,
            AudioCodec::Flac => sr * ch * 2.0 * 0.6 * secs,
            _ => s.audio_bitrate_kbps as f64 * 1000.0 / 8.0 * secs,
        }
    };
    ((video_bytes + audio_bytes) * 1.01 + 4096.0) as u64
}
