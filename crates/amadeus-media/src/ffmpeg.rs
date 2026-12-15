//! FFmpeg backend (feature `ffmpeg`).
//!
//! * [`probe`]: streams, duration, frame rate, display rotation, codecs.
//! * [`VideoDecoder`]: hardware (CUDA / D3D11VA) or multithreaded software
//!   decoding, frame-accurate seeking, RGBA output at any size.
//! * [`AudioReader`]: sequential audio decoding to f32 stereo.
//! * [`MediaWriter`]: encoder + muxer used by proxies and the exporter.
//! * [`make_proxy`]: low resolution editing proxies.
//!
//! Most of this talks to libav* directly through `ffmpeg_next::ffi`, wrapped
//! in small RAII types, because hardware decoding, colour matrices and index
//! lookups are not exposed by the safe bindings.

use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::Once;

use anyhow::{anyhow, bail, Result};
pub use ffmpeg_next;
use ffmpeg_next::ffi;

mod decode;
mod encode;
mod proxy;
#[cfg(test)]
mod tests;

pub use decode::{AudioReader, DecodeStats, HwAccel, VideoDecoder};
pub use encode::{
    encoder_available, fps_rational, supported_pix_fmts, supported_sample_rates, AudioEncoderConfig, MediaWriter, VideoEncoderConfig,
};
pub use proxy::make_proxy;

/// Result of [`probe`]. `width`/`height` are the *display* size (after the
/// rotation metadata is applied), which is also the size decoded frames have.
#[derive(Clone, Debug, Default)]
pub struct FfInfo {
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    /// average frame rate (0 when unknown / still image)
    pub fps: f64,
    pub has_video: bool,
    pub has_audio: bool,
    pub channels: u32,
    pub sample_rate: u32,
    pub video_codec: String,
    pub audio_codec: String,
    /// clockwise degrees applied for display: 0, 90, 180 or 270
    pub rotation: i32,
    /// coded (storage) size before rotation
    pub coded_width: u32,
    pub coded_height: u32,
    pub pix_fmt: String,
    /// bits per component of the video (8, 10, 12...)
    pub bit_depth: u32,
    /// frames in the video stream when the container says (0 = unknown)
    pub frame_count: u64,
    pub container: String,
    pub bit_rate: u64,
}

/// Initialise libav* once (quiet logging).
pub fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SVT-AV1 (inside avcodec) prints info lines unless SVT_LOG says
        // otherwise; it reads the C runtime's environment, which
        // std::env::set_var does not update on Windows.
        if std::env::var_os("SVT_LOG").is_none() {
            std::env::set_var("SVT_LOG", "1");
            #[cfg(windows)]
            {
                extern "C" {
                    fn _putenv_s(name: *const std::os::raw::c_char, value: *const std::os::raw::c_char) -> i32;
                }
                unsafe {
                    _putenv_s(c"SVT_LOG".as_ptr(), c"1".as_ptr());
                }
            }
        }
        let _ = ffmpeg_next::init();
        let level = if std::env::var_os("AMADEUS_FFMPEG_LOG").is_some() { 32 } else { ffi::AV_LOG_ERROR };
        unsafe { ffi::av_log_set_level(level) };
    });
}

pub(crate) fn err_str(code: i32) -> String {
    ffmpeg_next::Error::from(code).to_string()
}

pub(crate) fn ck(code: i32, what: &str) -> Result<i32> {
    if code < 0 {
        bail!("{what}: {}", err_str(code))
    }
    Ok(code)
}

pub(crate) fn cstr(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap()
}

pub(crate) fn path_c(path: &Path) -> Result<CString> {
    let s = path.to_str().ok_or_else(|| anyhow!("caminho não UTF-8: {}", path.display()))?;
    Ok(cstr(s))
}

pub(crate) fn q2d(r: ffi::AVRational) -> f64 {
    if r.den == 0 {
        0.0
    } else {
        r.num as f64 / r.den as f64
    }
}

pub(crate) unsafe fn c_name(p: *const std::os::raw::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

pub(crate) fn pix_fmt_from_i32(v: i32) -> ffi::AVPixelFormat {
    // SAFETY: values come from libav* built against these headers
    unsafe { std::mem::transmute::<i32, ffi::AVPixelFormat>(v) }
}

pub(crate) fn sample_fmt_from_i32(v: i32) -> ffi::AVSampleFormat {
    unsafe { std::mem::transmute::<i32, ffi::AVSampleFormat>(v) }
}

pub(crate) fn pix_fmt_name(f: ffi::AVPixelFormat) -> String {
    unsafe { c_name(ffi::av_get_pix_fmt_name(f)) }
}

pub(crate) fn pix_fmt_by_name(name: &str) -> Option<ffi::AVPixelFormat> {
    let c = cstr(name);
    let f = unsafe { ffi::av_get_pix_fmt(c.as_ptr()) };
    if f == ffi::AVPixelFormat::AV_PIX_FMT_NONE {
        None
    } else {
        Some(f)
    }
}

/// Bits per component and whether the format is a hardware surface.
pub(crate) fn pix_fmt_info(f: ffi::AVPixelFormat) -> (u32, bool, bool) {
    unsafe {
        let d = ffi::av_pix_fmt_desc_get(f);
        if d.is_null() {
            return (8, false, false);
        }
        let depth = (*d).comp[0].depth as u32;
        let hw = (*d).flags & ffi::AV_PIX_FMT_FLAG_HWACCEL as u64 != 0;
        let rgb = (*d).flags & ffi::AV_PIX_FMT_FLAG_RGB as u64 != 0;
        (depth, hw, rgb)
    }
}

// ------------------------------------------------------------------ RAII

pub(crate) struct AvFrame(pub *mut ffi::AVFrame);
impl AvFrame {
    pub fn new() -> AvFrame {
        let f = unsafe { ffi::av_frame_alloc() };
        assert!(!f.is_null(), "av_frame_alloc");
        AvFrame(f)
    }
}
impl Drop for AvFrame {
    fn drop(&mut self) {
        unsafe { ffi::av_frame_free(&mut self.0) }
    }
}
unsafe impl Send for AvFrame {}

pub(crate) struct AvPacket(pub *mut ffi::AVPacket);
impl AvPacket {
    pub fn new() -> AvPacket {
        let p = unsafe { ffi::av_packet_alloc() };
        assert!(!p.is_null(), "av_packet_alloc");
        AvPacket(p)
    }
}
impl Drop for AvPacket {
    fn drop(&mut self) {
        unsafe { ffi::av_packet_free(&mut self.0) }
    }
}
unsafe impl Send for AvPacket {}

pub(crate) struct CodecCtx(pub *mut ffi::AVCodecContext);
impl Drop for CodecCtx {
    fn drop(&mut self) {
        unsafe { ffi::avcodec_free_context(&mut self.0) }
    }
}
unsafe impl Send for CodecCtx {}

pub(crate) struct InputCtx(pub *mut ffi::AVFormatContext);
impl InputCtx {
    pub fn open(path: &str) -> Result<InputCtx> {
        init();
        if !Path::new(path).exists() {
            bail!("arquivo não encontrado: {path}");
        }
        let c = cstr(path);
        let mut ctx: *mut ffi::AVFormatContext = ptr::null_mut();
        unsafe {
            ck(ffi::avformat_open_input(&mut ctx, c.as_ptr(), ptr::null(), ptr::null_mut()), "abrir arquivo")?;
            let me = InputCtx(ctx);
            ck(ffi::avformat_find_stream_info(ctx, ptr::null_mut()), "ler streams")?;
            Ok(me)
        }
    }
    pub fn stream(&self, i: usize) -> *mut ffi::AVStream {
        unsafe { *(*self.0).streams.add(i) }
    }
    pub fn nb_streams(&self) -> usize {
        unsafe { (*self.0).nb_streams as usize }
    }
    /// Container start time in seconds (0 when unknown). Used as source t=0.
    pub fn start_time(&self) -> f64 {
        let s = unsafe { (*self.0).start_time };
        if s == ffi::AV_NOPTS_VALUE {
            0.0
        } else {
            s as f64 / ffi::AV_TIME_BASE as f64
        }
    }
    /// Main video stream: largest picture that is not cover art.
    pub fn best_video(&self) -> Option<usize> {
        let mut best: Option<(usize, i64)> = None;
        for i in 0..self.nb_streams() {
            unsafe {
                let st = self.stream(i);
                let par = (*st).codecpar;
                if (*par).codec_type != ffi::AVMediaType::AVMEDIA_TYPE_VIDEO {
                    continue;
                }
                if (*st).disposition & ffi::AV_DISPOSITION_ATTACHED_PIC != 0 {
                    continue;
                }
                let area = (*par).width as i64 * (*par).height as i64;
                if best.map(|b| area > b.1).unwrap_or(true) {
                    best = Some((i, area));
                }
            }
        }
        best.map(|b| b.0)
    }
    pub fn best_audio(&self) -> Option<usize> {
        let r = unsafe {
            ffi::av_find_best_stream(self.0, ffi::AVMediaType::AVMEDIA_TYPE_AUDIO, -1, -1, ptr::null_mut(), 0)
        };
        if r >= 0 {
            Some(r as usize)
        } else {
            None
        }
    }
}
impl Drop for InputCtx {
    fn drop(&mut self) {
        unsafe { ffi::avformat_close_input(&mut self.0) }
    }
}
unsafe impl Send for InputCtx {}

/// Clockwise display rotation (0/90/180/270) from the stream's display matrix.
pub(crate) fn stream_rotation(st: *const ffi::AVStream) -> i32 {
    unsafe {
        let par = (*st).codecpar;
        let sd = ffi::av_packet_side_data_get(
            (*par).coded_side_data,
            (*par).nb_coded_side_data,
            ffi::AVPacketSideDataType::AV_PKT_DATA_DISPLAYMATRIX,
        );
        if sd.is_null() || (*sd).size < 36 {
            return 0;
        }
        let a = ffi::av_display_rotation_get((*sd).data as *const i32);
        if a.is_nan() {
            return 0;
        }
        let theta = -a;
        let r = ((theta / 90.0).round() as i32 * 90).rem_euclid(360);
        r
    }
}

/// Average frame rate of a stream (avg_frame_rate, then r_frame_rate).
pub(crate) fn stream_fps(st: *const ffi::AVStream) -> f64 {
    unsafe {
        let a = q2d((*st).avg_frame_rate);
        if a > 0.0 && a < 1000.0 {
            return a;
        }
        let r = q2d((*st).r_frame_rate);
        if r > 0.0 && r < 1000.0 {
            return r;
        }
        0.0
    }
}

/// Read stream and container information.
pub fn probe(path: &str) -> Result<FfInfo> {
    let ic = InputCtx::open(path)?;
    let mut info = FfInfo::default();
    unsafe {
        let fmt = (*ic.0).iformat;
        if !fmt.is_null() {
            info.container = c_name((*fmt).name);
        }
        info.bit_rate = (*ic.0).bit_rate.max(0) as u64;
        let d = (*ic.0).duration;
        if d != ffi::AV_NOPTS_VALUE && d > 0 {
            info.duration = d as f64 / ffi::AV_TIME_BASE as f64;
        }
        if let Some(vi) = ic.best_video() {
            let st = ic.stream(vi);
            let par = (*st).codecpar;
            info.has_video = true;
            info.coded_width = (*par).width.max(0) as u32;
            info.coded_height = (*par).height.max(0) as u32;
            info.rotation = stream_rotation(st);
            let (w, h) = (info.coded_width, info.coded_height);
            (info.width, info.height) = if info.rotation % 180 == 90 { (h, w) } else { (w, h) };
            info.fps = stream_fps(st);
            info.video_codec = c_name(ffi::avcodec_get_name((*par).codec_id));
            if (*par).format >= 0 {
                let pf = pix_fmt_from_i32((*par).format);
                info.pix_fmt = pix_fmt_name(pf);
                info.bit_depth = pix_fmt_info(pf).0;
            }
            if (*par).bits_per_raw_sample > 0 && info.bit_depth == 0 {
                info.bit_depth = (*par).bits_per_raw_sample as u32;
            }
            info.frame_count = (*st).nb_frames.max(0) as u64;
            if info.duration <= 0.0 && (*st).duration != ffi::AV_NOPTS_VALUE {
                info.duration = (*st).duration as f64 * q2d((*st).time_base);
            }
        }
        if let Some(ai) = ic.best_audio() {
            let st = ic.stream(ai);
            let par = (*st).codecpar;
            info.has_audio = true;
            info.channels = (*par).ch_layout.nb_channels.max(0) as u32;
            info.sample_rate = (*par).sample_rate.max(0) as u32;
            info.audio_codec = c_name(ffi::avcodec_get_name((*par).codec_id));
            if info.duration <= 0.0 && (*st).duration != ffi::AV_NOPTS_VALUE {
                info.duration = (*st).duration as f64 * q2d((*st).time_base);
            }
        }
    }
    if !info.has_video && !info.has_audio {
        bail!("nenhum stream de vídeo ou áudio: {path}");
    }
    Ok(info)
}
