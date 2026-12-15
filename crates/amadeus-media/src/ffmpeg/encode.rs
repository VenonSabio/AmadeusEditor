//! Encoding + muxing (`MediaWriter`) and encoder capability probes.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use ffmpeg_next::ffi;
use ffmpeg_next::util::error::EAGAIN;
use parking_lot::Mutex;

use super::decode::{FrameScaler, Sws, SwsKey};
use super::{c_name, ck, cstr, init, path_c, pix_fmt_by_name, pix_fmt_info, pix_fmt_name, AvFrame, AvPacket, CodecCtx};

const AVERROR_EAGAIN: i32 = ffi::AVERROR(EAGAIN);

/// Video stream settings for [`MediaWriter`].
#[derive(Clone, Debug)]
pub struct VideoEncoderConfig {
    /// FFmpeg encoder name: libx264, h264_nvenc, libx265, hevc_nvenc,
    /// libsvtav1, av1_nvenc, prores_ks, libvpx-vp9...
    pub encoder: String,
    pub width: u32,
    pub height: u32,
    pub fps_num: i32,
    pub fps_den: i32,
    /// encoder time base override (for variable frame rate writing with
    /// [`MediaWriter::write_rgba_pts`]); default 1/fps
    pub time_base: Option<(i32, i32)>,
    /// wanted pixel format; the closest one the encoder supports is used
    pub pix_fmt: String,
    pub bitrate_kbps: Option<u32>,
    pub max_bitrate_kbps: Option<u32>,
    pub gop: Option<u32>,
    pub max_b_frames: Option<i32>,
    /// private encoder options (crf, preset, cq, rc, tune...)
    pub options: Vec<(String, String)>,
    /// clockwise display rotation stored as metadata (0 = none)
    pub rotation: i32,
}

impl VideoEncoderConfig {
    pub fn new(encoder: &str, width: u32, height: u32, fps: f64) -> VideoEncoderConfig {
        let (n, d) = fps_rational(fps);
        VideoEncoderConfig {
            encoder: encoder.into(),
            width,
            height,
            fps_num: n,
            fps_den: d,
            time_base: None,
            pix_fmt: "yuv420p".into(),
            bitrate_kbps: None,
            max_bitrate_kbps: None,
            gop: None,
            max_b_frames: None,
            options: vec![],
            rotation: 0,
        }
    }
    pub fn opt(mut self, k: &str, v: impl ToString) -> Self {
        self.options.push((k.into(), v.to_string()));
        self
    }
}

/// Audio stream settings for [`MediaWriter`].
#[derive(Clone, Debug)]
pub struct AudioEncoderConfig {
    /// aac, libopus, flac, libmp3lame, pcm_s16le, pcm_s24le...
    pub encoder: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub bitrate_kbps: Option<u32>,
    pub options: Vec<(String, String)>,
}

impl AudioEncoderConfig {
    pub fn new(encoder: &str, sample_rate: u32, channels: u32, bitrate_kbps: Option<u32>) -> AudioEncoderConfig {
        AudioEncoderConfig { encoder: encoder.into(), sample_rate, channels, bitrate_kbps, options: vec![] }
    }
}

/// Exact rational for common frame rates (23.976 -> 24000/1001...).
pub fn fps_rational(fps: f64) -> (i32, i32) {
    if !(fps > 0.0) {
        return (30, 1);
    }
    for base in [24.0, 30.0, 48.0, 60.0, 120.0, 240.0] {
        let ntsc = base * 1000.0 / 1001.0;
        if (fps - ntsc).abs() < 0.005 {
            return ((base * 1000.0) as i32, 1001);
        }
    }
    if (fps - fps.round()).abs() < 0.001 {
        return (fps.round() as i32, 1);
    }
    ((fps * 1000.0).round() as i32, 1000)
}

unsafe fn supported_list<T: Copy + PartialEq>(codec: *const ffi::AVCodec, cfg: ffi::AVCodecConfig, end: T) -> Vec<T> {
    let mut out: *const std::ffi::c_void = ptr::null();
    let mut n: i32 = 0;
    if ffi::avcodec_get_supported_config(ptr::null(), codec, cfg, 0, &mut out, &mut n) < 0 || out.is_null() {
        return vec![];
    }
    let p = out as *const T;
    let mut v = Vec::new();
    for i in 0..n.max(0) as usize {
        let x = *p.add(i);
        if x == end {
            break;
        }
        v.push(x);
    }
    v
}

fn find_encoder(name: &str) -> Option<*const ffi::AVCodec> {
    init();
    let c = cstr(name);
    let codec = unsafe { ffi::avcodec_find_encoder_by_name(c.as_ptr()) };
    if codec.is_null() {
        None
    } else {
        Some(codec)
    }
}

/// Pixel formats an encoder accepts (empty = unknown / any).
pub fn supported_pix_fmts(encoder: &str) -> Vec<String> {
    let Some(codec) = find_encoder(encoder) else { return vec![] };
    unsafe {
        supported_list(codec, ffi::AVCodecConfig::AV_CODEC_CONFIG_PIX_FORMAT, ffi::AVPixelFormat::AV_PIX_FMT_NONE)
            .into_iter()
            .map(pix_fmt_name)
            .collect()
    }
}

/// Sample rates an audio encoder accepts (empty = any).
pub fn supported_sample_rates(encoder: &str) -> Vec<u32> {
    let Some(codec) = find_encoder(encoder) else { return vec![] };
    unsafe { supported_list::<i32>(codec, ffi::AVCodecConfig::AV_CODEC_CONFIG_SAMPLE_RATE, 0).into_iter().map(|r| r as u32).collect() }
}

/// Choose the pixel format closest to `want` that the encoder accepts.
fn choose_pix_fmt(codec: *const ffi::AVCodec, want: &str) -> ffi::AVPixelFormat {
    let want_f = pix_fmt_by_name(want).unwrap_or(ffi::AVPixelFormat::AV_PIX_FMT_YUV420P);
    let list = unsafe { supported_list(codec, ffi::AVCodecConfig::AV_CODEC_CONFIG_PIX_FORMAT, ffi::AVPixelFormat::AV_PIX_FMT_NONE) };
    if list.is_empty() || list.contains(&want_f) {
        return want_f;
    }
    let depth = pix_fmt_info(want_f).0;
    let prefs: &[&str] = match want {
        "yuv422p10le" | "yuv422p10" => &["yuv422p10le", "p210le", "yuv420p10le", "p010le"],
        "yuv420p10le" | "yuv420p10" => &["yuv420p10le", "p010le"],
        "yuv444p" => &["yuv444p", "yuv444p10le"],
        _ => &["yuv420p", "nv12"],
    };
    for p in prefs {
        if let Some(f) = pix_fmt_by_name(p) {
            if list.contains(&f) {
                return f;
            }
        }
    }
    list.iter().copied().find(|f| pix_fmt_info(*f).0 == depth && !pix_fmt_info(*f).1).unwrap_or(list[0])
}

fn choose_sample_fmt(codec: *const ffi::AVCodec, encoder: &str) -> ffi::AVSampleFormat {
    use ffi::AVSampleFormat::*;
    let list = unsafe { supported_list(codec, ffi::AVCodecConfig::AV_CODEC_CONFIG_SAMPLE_FORMAT, AV_SAMPLE_FMT_NONE) };
    if list.is_empty() {
        return AV_SAMPLE_FMT_FLTP;
    }
    let prefs: &[ffi::AVSampleFormat] = if encoder.contains("flac") || encoder.starts_with("pcm_s16") {
        &[AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32]
    } else if encoder.starts_with("pcm_s24") || encoder.starts_with("pcm_s32") {
        &[AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P]
    } else {
        &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S32]
    };
    prefs.iter().copied().find(|f| list.contains(f)).unwrap_or(list[0])
}

fn choose_sample_rate(codec: *const ffi::AVCodec, want: u32) -> u32 {
    let list = unsafe { supported_list::<i32>(codec, ffi::AVCodecConfig::AV_CODEC_CONFIG_SAMPLE_RATE, 0) };
    if list.is_empty() || list.contains(&(want as i32)) {
        return want;
    }
    // closest rate not below the wanted one, else the highest
    let mut l: Vec<u32> = list.iter().map(|r| *r as u32).collect();
    l.sort();
    l.iter().copied().find(|r| *r >= want).unwrap_or(*l.last().unwrap())
}

unsafe fn set_opts(dict: &mut *mut ffi::AVDictionary, opts: &[(String, String)]) {
    for (k, v) in opts {
        let (k, v) = (cstr(k), cstr(v));
        ffi::av_dict_set(dict, k.as_ptr(), v.as_ptr(), 0);
    }
}

/// Does this encoder open on this machine (driver / GPU present)? Cached.
pub fn encoder_available(name: &str) -> bool {
    static CACHE: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let m = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = m.lock().get(name) {
        return *v;
    }
    let ok = unsafe { try_open_encoder(name) };
    m.lock().insert(name.to_string(), ok);
    ok
}

unsafe fn try_open_encoder(name: &str) -> bool {
    let Some(codec) = find_encoder(name) else { return false };
    let ctx = CodecCtx(ffi::avcodec_alloc_context3(codec));
    if ctx.0.is_null() {
        return false;
    }
    let c = ctx.0;
    match (*codec).type_ {
        ffi::AVMediaType::AVMEDIA_TYPE_VIDEO => {
            (*c).width = 640;
            (*c).height = 360;
            (*c).pix_fmt = choose_pix_fmt(codec, "yuv420p");
            (*c).time_base = ffi::AVRational { num: 1, den: 30 };
            (*c).framerate = ffi::AVRational { num: 30, den: 1 };
        }
        ffi::AVMediaType::AVMEDIA_TYPE_AUDIO => {
            (*c).sample_fmt = choose_sample_fmt(codec, name);
            (*c).sample_rate = choose_sample_rate(codec, 48000) as i32;
            ffi::av_channel_layout_default(&mut (*c).ch_layout, 2);
            (*c).time_base = ffi::AVRational { num: 1, den: (*c).sample_rate };
            (*c).bit_rate = 128_000;
        }
        _ => return false,
    }
    let mut d: *mut ffi::AVDictionary = ptr::null_mut();
    if name == "libx265" {
        set_opts(&mut d, &[("x265-params".into(), "log-level=error".into())]);
    }
    if name == "libsvtav1" {
        set_opts(&mut d, &[("preset".into(), "12".into())]);
    }
    let r = ffi::avcodec_open2(c, codec, &mut d);
    ffi::av_dict_free(&mut d);
    r >= 0
}

// ------------------------------------------------------------ writer

struct VStream {
    ctx: CodecCtx,
    st: i32,
    frame: AvFrame,
    sws: Sws,
    scaler: FrameScaler,
    next_pts: i64,
    name: String,
    yuv: bool,
    written: u64,
}

struct AStream {
    ctx: CodecCtx,
    st: i32,
    swr: *mut ffi::SwrContext,
    fifo: *mut ffi::AVAudioFifo,
    frame_size: i32,
    small_last: bool,
    next_pts: i64,
    name: String,
    planes: Vec<Vec<u8>>,
    written: u64,
}

impl Drop for AStream {
    fn drop(&mut self) {
        unsafe {
            ffi::swr_free(&mut self.swr);
            if !self.fifo.is_null() {
                ffi::av_audio_fifo_free(self.fifo);
            }
        }
    }
}

/// Encoder + muxer: RGBA frames and f32 stereo audio in, a media file out.
///
/// Packets are written with `av_interleaved_write_frame`; feed audio for
/// each video frame as you go. MP4/MOV get `+faststart`.
pub struct MediaWriter {
    oc: *mut ffi::AVFormatContext,
    v: Option<VStream>,
    a: Option<AStream>,
    pkt: AvPacket,
    header: bool,
    finished: bool,
    path: PathBuf,
}
unsafe impl Send for MediaWriter {}

impl Drop for MediaWriter {
    fn drop(&mut self) {
        unsafe {
            self.v = None;
            self.a = None;
            if !self.oc.is_null() {
                let of = (*self.oc).oformat;
                if !of.is_null() && (*of).flags & ffi::AVFMT_NOFILE == 0 {
                    ffi::avio_closep(&mut (*self.oc).pb);
                }
                ffi::avformat_free_context(self.oc);
                self.oc = ptr::null_mut();
            }
        }
    }
}

unsafe fn write_packets(oc: *mut ffi::AVFormatContext, ctx: *mut ffi::AVCodecContext, st: i32, pkt: *mut ffi::AVPacket) -> Result<()> {
    loop {
        let r = ffi::avcodec_receive_packet(ctx, pkt);
        if r == AVERROR_EAGAIN || r == ffi::AVERROR_EOF {
            return Ok(());
        }
        ck(r, "codificar")?;
        let s = *(*oc).streams.add(st as usize);
        ffi::av_packet_rescale_ts(pkt, (*ctx).time_base, (*s).time_base);
        (*pkt).stream_index = st;
        ck(ffi::av_interleaved_write_frame(oc, pkt), "gravar pacote")?;
    }
}

impl MediaWriter {
    /// Create the file. `format` is a muxer name (mp4, mov, matroska, webm,
    /// mp3, flac, ogg, ipod, wav...); None guesses from the extension.
    pub fn create(path: &Path, format: Option<&str>, video: Option<VideoEncoderConfig>, audio: Option<AudioEncoderConfig>) -> Result<MediaWriter> {
        init();
        if video.is_none() && audio.is_none() {
            bail!("nada para gravar");
        }
        let pc = path_c(path)?;
        let mut oc: *mut ffi::AVFormatContext = ptr::null_mut();
        let fc = format.map(cstr);
        unsafe {
            ck(
                ffi::avformat_alloc_output_context2(&mut oc, ptr::null(), fc.as_ref().map(|c| c.as_ptr()).unwrap_or(ptr::null()), pc.as_ptr()),
                "formato de saída",
            )?;
        }
        let mut w = MediaWriter { oc, v: None, a: None, pkt: AvPacket::new(), header: false, finished: false, path: path.to_path_buf() };
        let global = unsafe { (*(*oc).oformat).flags & ffi::AVFMT_GLOBALHEADER != 0 };
        if let Some(vc) = video {
            w.v = Some(unsafe { open_video(oc, &vc, global)? });
        }
        if let Some(ac) = audio {
            w.a = Some(unsafe { open_audio(oc, &ac, global)? });
        }
        unsafe {
            let of = (*oc).oformat;
            if (*of).flags & ffi::AVFMT_NOFILE == 0 {
                ck(ffi::avio_open(&mut (*oc).pb, pc.as_ptr(), ffi::AVIO_FLAG_WRITE), "criar arquivo")?;
            }
            let mut d: *mut ffi::AVDictionary = ptr::null_mut();
            let fname = c_name((*of).name);
            if fname.contains("mp4") || fname.contains("mov") || fname.contains("ipod") {
                set_opts(&mut d, &[("movflags".into(), "+faststart".into())]);
            }
            let r = ffi::avformat_write_header(oc, &mut d);
            ffi::av_dict_free(&mut d);
            ck(r, "cabeçalho do arquivo")?;
        }
        w.header = true;
        Ok(w)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn video_encoder(&self) -> Option<&str> {
        self.v.as_ref().map(|v| v.name.as_str())
    }
    pub fn audio_encoder(&self) -> Option<&str> {
        self.a.as_ref().map(|a| a.name.as_str())
    }
    pub fn video_pix_fmt(&self) -> Option<String> {
        self.v.as_ref().map(|v| unsafe { pix_fmt_name((*v.ctx.0).pix_fmt) })
    }
    /// Rate the audio passed to [`write_audio`](Self::write_audio) must have.
    pub fn audio_sample_rate(&self) -> Option<u32> {
        self.a.as_ref().map(|a| unsafe { (*a.ctx.0).sample_rate as u32 })
    }
    pub fn video_frames_written(&self) -> u64 {
        self.v.as_ref().map(|v| v.written).unwrap_or(0)
    }
    pub fn audio_samples_written(&self) -> u64 {
        self.a.as_ref().map(|a| a.written).unwrap_or(0)
    }

    /// Encode one RGBA8 frame (any size: it is scaled to the stream size).
    pub fn write_rgba(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<()> {
        let pts = self.v.as_ref().map(|v| v.next_pts).ok_or_else(|| anyhow!("sem stream de vídeo"))?;
        self.write_rgba_pts(rgba, w, h, pts)
    }

    /// Encode one RGBA8 frame with an explicit pts in the encoder time base.
    pub fn write_rgba_pts(&mut self, rgba: &[u8], w: u32, h: u32, pts: i64) -> Result<()> {
        let oc = self.oc;
        let pkt = self.pkt.0;
        let v = self.v.as_mut().ok_or_else(|| anyhow!("sem stream de vídeo"))?;
        if rgba.len() < (w * h * 4) as usize {
            bail!("quadro RGBA menor que {w}x{h}");
        }
        unsafe {
            let c = v.ctx.0;
            let f = v.frame.0;
            ck(ffi::av_frame_make_writable(f), "quadro")?;
            let flags = ffi::SwsFlags::SWS_BICUBIC as i32 | ffi::SwsFlags::SWS_ACCURATE_RND as i32;
            let mut done = false;
            if !v.scaler.broken {
                let src = AvFrame::new();
                let sp = src.0;
                (*sp).width = w as i32;
                (*sp).height = h as i32;
                (*sp).format = ffi::AVPixelFormat::AV_PIX_FMT_RGBA as i32;
                (*sp).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
                (*sp).colorspace = ffi::AVColorSpace::AVCOL_SPC_RGB;
                (*sp).color_primaries = (*f).color_primaries;
                (*sp).color_trc = (*f).color_trc;
                (*sp).data[0] = rgba.as_ptr() as *mut u8;
                (*sp).linesize[0] = w as i32 * 4;
                match v.scaler.scale(f, sp, flags as u32) {
                    Ok(()) => done = true,
                    Err(e) => {
                        log::warn!("sws_scale_frame: {e:#}; usando sws_scale");
                        v.scaler.broken = true;
                    }
                }
                (*sp).data[0] = ptr::null_mut();
            }
            if !done {
                let key = SwsKey {
                    sw: w as i32,
                    sh: h as i32,
                    sf: ffi::AVPixelFormat::AV_PIX_FMT_RGBA as i32,
                    dw: (*c).width,
                    dh: (*c).height,
                    df: (*c).pix_fmt as i32,
                    flags,
                    cs: ffi::SWS_CS_ITU709,
                    src_range: 1,
                    dst_range: if v.yuv { 0 } else { 1 },
                };
                let sws = v.sws.get(key)?;
                let src = [rgba.as_ptr(), ptr::null(), ptr::null(), ptr::null()];
                let stride = [w as i32 * 4, 0, 0, 0];
                ffi::sws_scale(sws, src.as_ptr(), stride.as_ptr(), 0, h as i32, (*f).data.as_ptr() as *const *mut u8, (*f).linesize.as_ptr());
            }
            (*f).pts = pts;
            v.next_pts = pts + 1;
            ck(ffi::avcodec_send_frame(c, f), "enviar quadro")?;
            write_packets(oc, c, v.st, pkt)?;
        }
        v.written += 1;
        Ok(())
    }

    /// Append interleaved f32 stereo samples at [`audio_sample_rate`](Self::audio_sample_rate).
    pub fn write_audio(&mut self, stereo: &[f32]) -> Result<()> {
        let oc = self.oc;
        let pkt = self.pkt.0;
        let a = self.a.as_mut().ok_or_else(|| anyhow!("sem stream de áudio"))?;
        let n = stereo.len() / 2;
        if n == 0 {
            return Ok(());
        }
        unsafe {
            convert_into_fifo(a, Some((stereo.as_ptr() as *const u8, n as i32)))?;
            encode_fifo(oc, a, pkt, false)?;
        }
        a.written += n as u64;
        Ok(())
    }

    /// Flush encoders and write the trailer.
    pub fn finish(mut self) -> Result<()> {
        let oc = self.oc;
        let pkt = self.pkt.0;
        unsafe {
            if let Some(a) = self.a.as_mut() {
                convert_into_fifo(a, None)?;
                encode_fifo(oc, a, pkt, true)?;
                let r = ffi::avcodec_send_frame(a.ctx.0, ptr::null());
                if r < 0 && r != ffi::AVERROR_EOF {
                    ck(r, "flush áudio")?;
                }
                write_packets(oc, a.ctx.0, a.st, pkt)?;
            }
            if let Some(v) = self.v.as_mut() {
                let r = ffi::avcodec_send_frame(v.ctx.0, ptr::null());
                if r < 0 && r != ffi::AVERROR_EOF {
                    ck(r, "flush vídeo")?;
                }
                write_packets(oc, v.ctx.0, v.st, pkt)?;
            }
            ck(ffi::av_write_trailer(oc), "finalizar arquivo")?;
        }
        self.finished = true;
        Ok(())
    }
}

unsafe fn open_video(oc: *mut ffi::AVFormatContext, vc: &VideoEncoderConfig, global: bool) -> Result<VStream> {
    let codec = find_encoder(&vc.encoder).ok_or_else(|| anyhow!("codificador indisponível: {}", vc.encoder))?;
    if (*codec).type_ != ffi::AVMediaType::AVMEDIA_TYPE_VIDEO {
        bail!("{} não é um codificador de vídeo", vc.encoder);
    }
    if vc.width == 0 || vc.height == 0 {
        bail!("tamanho de vídeo inválido");
    }
    let ctx = CodecCtx(ffi::avcodec_alloc_context3(codec));
    let c = ctx.0;
    (*c).width = vc.width as i32;
    (*c).height = vc.height as i32;
    (*c).pix_fmt = choose_pix_fmt(codec, &vc.pix_fmt);
    let (tn, td) = vc.time_base.unwrap_or((vc.fps_den, vc.fps_num));
    (*c).time_base = ffi::AVRational { num: tn, den: td };
    (*c).framerate = ffi::AVRational { num: vc.fps_num, den: vc.fps_den };
    (*c).sample_aspect_ratio = ffi::AVRational { num: 1, den: 1 };
    if let Some(g) = vc.gop {
        (*c).gop_size = g as i32;
    }
    if let Some(b) = vc.max_b_frames {
        (*c).max_b_frames = b;
    }
    if let Some(b) = vc.bitrate_kbps {
        (*c).bit_rate = b as i64 * 1000;
    }
    if let Some(b) = vc.max_bitrate_kbps {
        (*c).rc_max_rate = b as i64 * 1000;
        (*c).rc_buffer_size = (b as i64 * 2000) as i32;
    }
    let (_, _, rgb) = pix_fmt_info((*c).pix_fmt);
    let yuv = !rgb && (*c).pix_fmt != ffi::AVPixelFormat::AV_PIX_FMT_PAL8 && (*c).pix_fmt != ffi::AVPixelFormat::AV_PIX_FMT_GRAY8;
    if yuv {
        (*c).color_range = ffi::AVColorRange::AVCOL_RANGE_MPEG;
        (*c).colorspace = ffi::AVColorSpace::AVCOL_SPC_BT709;
        (*c).color_primaries = ffi::AVColorPrimaries::AVCOL_PRI_BT709;
        (*c).color_trc = ffi::AVColorTransferCharacteristic::AVCOL_TRC_BT709;
    }
    (*c).thread_count = 0;
    if global {
        (*c).flags |= ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
    }
    let mut d: *mut ffi::AVDictionary = ptr::null_mut();
    set_opts(&mut d, &vc.options);
    let r = ffi::avcodec_open2(c, codec, &mut d);
    ffi::av_dict_free(&mut d);
    ck(r, &format!("abrir codificador {}", vc.encoder))?;
    let st = ffi::avformat_new_stream(oc, ptr::null());
    if st.is_null() {
        bail!("avformat_new_stream");
    }
    ck(ffi::avcodec_parameters_from_context((*st).codecpar, c), "parâmetros do stream")?;
    (*st).time_base = (*c).time_base;
    (*st).avg_frame_rate = (*c).framerate;
    if vc.rotation % 360 != 0 {
        let par = (*st).codecpar;
        let sd = ffi::av_packet_side_data_new(
            &mut (*par).coded_side_data,
            &mut (*par).nb_coded_side_data,
            ffi::AVPacketSideDataType::AV_PKT_DATA_DISPLAYMATRIX,
            36,
            0,
        );
        if !sd.is_null() {
            // the matrix rotates clockwise by this angle (av_display_rotation_get then reports -angle)
            ffi::av_display_rotation_set((*sd).data as *mut i32, vc.rotation as f64);
        }
    }
    let frame = AvFrame::new();
    (*frame.0).format = (*c).pix_fmt as i32;
    (*frame.0).width = (*c).width;
    (*frame.0).height = (*c).height;
    (*frame.0).color_range = (*c).color_range;
    (*frame.0).colorspace = (*c).colorspace;
    (*frame.0).color_primaries = (*c).color_primaries;
    (*frame.0).color_trc = (*c).color_trc;
    ck(ffi::av_frame_get_buffer(frame.0, 0), "alocar quadro")?;
    let threads = FrameScaler::threads_for((*c).width as u64 * (*c).height as u64);
    Ok(VStream { ctx, st: (*st).index, frame, sws: Sws::new(), scaler: FrameScaler::new(threads), next_pts: 0, name: vc.encoder.clone(), yuv, written: 0 })
}

unsafe fn open_audio(oc: *mut ffi::AVFormatContext, ac: &AudioEncoderConfig, global: bool) -> Result<AStream> {
    let codec = find_encoder(&ac.encoder).ok_or_else(|| anyhow!("codificador indisponível: {}", ac.encoder))?;
    if (*codec).type_ != ffi::AVMediaType::AVMEDIA_TYPE_AUDIO {
        bail!("{} não é um codificador de áudio", ac.encoder);
    }
    let ctx = CodecCtx(ffi::avcodec_alloc_context3(codec));
    let c = ctx.0;
    let channels = ac.channels.clamp(1, 8) as i32;
    (*c).sample_fmt = choose_sample_fmt(codec, &ac.encoder);
    (*c).sample_rate = choose_sample_rate(codec, ac.sample_rate.max(8000)) as i32;
    ffi::av_channel_layout_default(&mut (*c).ch_layout, channels);
    (*c).time_base = ffi::AVRational { num: 1, den: (*c).sample_rate };
    if let Some(b) = ac.bitrate_kbps {
        (*c).bit_rate = b as i64 * 1000;
    }
    if ac.encoder.starts_with("pcm_s24") || ac.encoder == "flac" && (*c).sample_fmt == ffi::AVSampleFormat::AV_SAMPLE_FMT_S32 {
        (*c).bits_per_raw_sample = 24;
    }
    if global {
        (*c).flags |= ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
    }
    let mut d: *mut ffi::AVDictionary = ptr::null_mut();
    set_opts(&mut d, &ac.options);
    let r = ffi::avcodec_open2(c, codec, &mut d);
    ffi::av_dict_free(&mut d);
    ck(r, &format!("abrir codificador {}", ac.encoder))?;
    let st = ffi::avformat_new_stream(oc, ptr::null());
    if st.is_null() {
        bail!("avformat_new_stream");
    }
    ck(ffi::avcodec_parameters_from_context((*st).codecpar, c), "parâmetros do stream")?;
    (*st).time_base = (*c).time_base;
    // swr: f32 stereo interleaved at the encoder rate -> encoder format/layout
    let mut swr: *mut ffi::SwrContext = ptr::null_mut();
    let mut in_l: ffi::AVChannelLayout = std::mem::zeroed();
    ffi::av_channel_layout_default(&mut in_l, 2);
    let r = ffi::swr_alloc_set_opts2(
        &mut swr,
        &(*c).ch_layout,
        (*c).sample_fmt,
        (*c).sample_rate,
        &in_l,
        ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT,
        (*c).sample_rate,
        0,
        ptr::null_mut(),
    );
    ffi::av_channel_layout_uninit(&mut in_l);
    ck(r, "swresample")?;
    let fifo = ffi::av_audio_fifo_alloc((*c).sample_fmt, channels, 4096);
    let caps = (*codec).capabilities as u32;
    let variable = caps & ffi::AV_CODEC_CAP_VARIABLE_FRAME_SIZE != 0;
    let frame_size = if (*c).frame_size > 0 && !variable { (*c).frame_size } else { 1024 };
    let a = AStream {
        ctx,
        st: (*st).index,
        swr,
        fifo,
        frame_size,
        small_last: variable || caps & ffi::AV_CODEC_CAP_SMALL_LAST_FRAME != 0,
        next_pts: 0,
        name: ac.encoder.clone(),
        planes: vec![],
        written: 0,
    };
    ck(ffi::swr_init(a.swr), "swresample init")?;
    if a.fifo.is_null() {
        bail!("av_audio_fifo_alloc");
    }
    Ok(a)
}

/// Convert interleaved f32 stereo (or flush with None) into the fifo.
unsafe fn convert_into_fifo(a: &mut AStream, input: Option<(*const u8, i32)>) -> Result<()> {
    let c = a.ctx.0;
    let n_in = input.map(|i| i.1).unwrap_or(0);
    let cap = ffi::swr_get_out_samples(a.swr, n_in).max(0) + 64;
    let ch = (*c).ch_layout.nb_channels as usize;
    let bps = ffi::av_get_bytes_per_sample((*c).sample_fmt) as usize;
    let planar = ffi::av_sample_fmt_is_planar((*c).sample_fmt) != 0;
    let nplanes = if planar { ch } else { 1 };
    let plane_bytes = cap as usize * bps * if planar { 1 } else { ch };
    a.planes.resize(nplanes, Vec::new());
    for p in a.planes.iter_mut() {
        if p.len() < plane_bytes {
            p.resize(plane_bytes, 0);
        }
    }
    let ptrs: Vec<*mut u8> = a.planes.iter_mut().map(|p| p.as_mut_ptr()).collect();
    let in_ptrs = [input.map(|i| i.0).unwrap_or(ptr::null())];
    let got = ffi::swr_convert(
        a.swr,
        ptrs.as_ptr(),
        cap,
        if input.is_some() { in_ptrs.as_ptr() } else { ptr::null() },
        n_in,
    );
    let got = ck(got, "swr_convert")?;
    if got > 0 && ffi::av_audio_fifo_write(a.fifo, ptrs.as_ptr() as *const *mut std::ffi::c_void, got) < got {
        bail!("av_audio_fifo_write");
    }
    Ok(())
}

unsafe fn encode_fifo(oc: *mut ffi::AVFormatContext, a: &mut AStream, pkt: *mut ffi::AVPacket, last: bool) -> Result<()> {
    let c = a.ctx.0;
    loop {
        let avail = ffi::av_audio_fifo_size(a.fifo);
        if avail <= 0 || (avail < a.frame_size && !last) {
            return Ok(());
        }
        let n = avail.min(a.frame_size);
        let nb = if n < a.frame_size && !a.small_last { a.frame_size } else { n };
        let f = AvFrame::new();
        (*f.0).nb_samples = nb;
        (*f.0).format = (*c).sample_fmt as i32;
        (*f.0).sample_rate = (*c).sample_rate;
        ck(ffi::av_channel_layout_copy(&mut (*f.0).ch_layout, &(*c).ch_layout), "layout")?;
        ck(ffi::av_frame_get_buffer(f.0, 0), "quadro de áudio")?;
        ffi::av_audio_fifo_read(a.fifo, (*f.0).extended_data as *const *mut std::ffi::c_void, n);
        if nb > n {
            ffi::av_samples_set_silence((*f.0).extended_data as *const *mut u8, n, nb - n, (*c).ch_layout.nb_channels, (*c).sample_fmt);
        }
        (*f.0).pts = a.next_pts;
        a.next_pts += nb as i64;
        ck(ffi::avcodec_send_frame(c, f.0), "enviar áudio")?;
        write_packets(oc, c, a.st, pkt)?;
    }
}
