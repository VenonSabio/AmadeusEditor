//! Video and audio decoding.

use std::ptr;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use ffmpeg_next::ffi;
use ffmpeg_next::util::error::EAGAIN;
use parking_lot::Mutex;

use super::{ck, pix_fmt_from_i32, pix_fmt_info, q2d, stream_fps, stream_rotation, AvFrame, AvPacket, CodecCtx, InputCtx};
use crate::frame::VideoFrame;

const AVERROR_EAGAIN: i32 = ffi::AVERROR(EAGAIN);

/// Hardware decoding preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwAccel {
    /// software only
    None,
    /// CUDA (NVDEC), then D3D11VA, then software
    Auto,
    Cuda,
    D3d11va,
}

impl HwAccel {
    fn device_types(self) -> &'static [ffi::AVHWDeviceType] {
        use ffi::AVHWDeviceType::*;
        match self {
            HwAccel::None => &[],
            HwAccel::Auto => &[AV_HWDEVICE_TYPE_CUDA, AV_HWDEVICE_TYPE_D3D11VA],
            HwAccel::Cuda => &[AV_HWDEVICE_TYPE_CUDA],
            HwAccel::D3d11va => &[AV_HWDEVICE_TYPE_D3D11VA],
        }
    }
    /// `AMADEUS_HWDEC=none|cuda|d3d11va|auto` overrides the automatic choice.
    fn from_env(default: HwAccel) -> HwAccel {
        if default == HwAccel::None {
            return HwAccel::None;
        }
        match std::env::var("AMADEUS_HWDEC").ok().as_deref() {
            Some("none") | Some("sw") => HwAccel::None,
            Some("cuda") => HwAccel::Cuda,
            Some("d3d11va") => HwAccel::D3d11va,
            _ => default,
        }
    }
}

fn hw_type_name(t: ffi::AVHWDeviceType) -> &'static str {
    match t {
        ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA => "cuda",
        ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA => "d3d11va",
        _ => "hw",
    }
}

// ------------------------------------------------------------ hw devices

struct HwDev(*mut ffi::AVBufferRef);
unsafe impl Send for HwDev {}
unsafe impl Sync for HwDev {}

/// One device per type, shared by all decoders (creating a CUDA context is slow).
fn hw_device(t: ffi::AVHWDeviceType) -> Option<*mut ffi::AVBufferRef> {
    static DEVS: OnceLock<Mutex<Vec<(ffi::AVHWDeviceType, Option<HwDev>)>>> = OnceLock::new();
    let m = DEVS.get_or_init(|| Mutex::new(Vec::new()));
    let mut g = m.lock();
    if let Some((_, d)) = g.iter().find(|(k, _)| *k == t) {
        return d.as_ref().map(|d| d.0);
    }
    let mut buf: *mut ffi::AVBufferRef = ptr::null_mut();
    let r = unsafe { ffi::av_hwdevice_ctx_create(&mut buf, t, ptr::null(), ptr::null_mut(), 0) };
    let d = if r >= 0 && !buf.is_null() {
        Some(HwDev(buf))
    } else {
        log::info!("hw device {} unavailable: {}", hw_type_name(t), super::err_str(r));
        None
    };
    let out = d.as_ref().map(|d| d.0);
    g.push((t, d));
    out
}

/// Hardware pixel format a decoder can output for a device type.
unsafe fn hw_config(codec: *const ffi::AVCodec, t: ffi::AVHWDeviceType) -> Option<ffi::AVPixelFormat> {
    let mut i = 0;
    loop {
        let c = ffi::avcodec_get_hw_config(codec, i);
        if c.is_null() {
            return None;
        }
        if (*c).methods & ffi::AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX as i32 != 0 && (*c).device_type == t {
            return Some((*c).pix_fmt);
        }
        i += 1;
    }
}

unsafe extern "C" fn get_hw_format(ctx: *mut ffi::AVCodecContext, fmts: *const ffi::AVPixelFormat) -> ffi::AVPixelFormat {
    let want = (*ctx).opaque as isize as i32;
    let mut p = fmts;
    let mut first_sw = ffi::AVPixelFormat::AV_PIX_FMT_NONE;
    while *p != ffi::AVPixelFormat::AV_PIX_FMT_NONE {
        if *p as i32 == want {
            return *p;
        }
        if first_sw == ffi::AVPixelFormat::AV_PIX_FMT_NONE && !pix_fmt_info(*p).1 {
            first_sw = *p;
        }
        p = p.add(1);
    }
    first_sw
}

/// Open a decoder for a stream; returns the context and the hw device used.
unsafe fn open_decoder(st: *const ffi::AVStream, pref: HwAccel) -> Result<(CodecCtx, Option<&'static str>, i32)> {
    let par = (*st).codecpar;
    let id = (*par).codec_id;
    for &t in pref.device_types() {
        // the default decoder may be an external one without hwaccel (libdav1d),
        // so look at every decoder for this codec id
        let mut it: *mut std::ffi::c_void = ptr::null_mut();
        loop {
            let codec = ffi::av_codec_iterate(&mut it);
            if codec.is_null() {
                break;
            }
            if (*codec).id != id || ffi::av_codec_is_decoder(codec) == 0 {
                continue;
            }
            let Some(hw_pix) = hw_config(codec, t) else { continue };
            let Some(dev) = hw_device(t) else { break };
            let ctx = CodecCtx(ffi::avcodec_alloc_context3(codec));
            if ctx.0.is_null() {
                break;
            }
            if ffi::avcodec_parameters_to_context(ctx.0, par) < 0 {
                break;
            }
            (*ctx.0).pkt_timebase = (*st).time_base;
            (*ctx.0).hw_device_ctx = ffi::av_buffer_ref(dev);
            (*ctx.0).opaque = hw_pix as i32 as isize as *mut std::ffi::c_void;
            (*ctx.0).get_format = Some(get_hw_format);
            (*ctx.0).extra_hw_frames = 4;
            (*ctx.0).thread_count = 1;
            if ffi::avcodec_open2(ctx.0, codec, ptr::null_mut()) >= 0 {
                return Ok((ctx, Some(hw_type_name(t)), hw_pix as i32));
            }
            break;
        }
    }
    let codec = ffi::avcodec_find_decoder(id);
    if codec.is_null() {
        bail!("codec de vídeo não suportado: {}", super::c_name(ffi::avcodec_get_name(id)));
    }
    let ctx = CodecCtx(ffi::avcodec_alloc_context3(codec));
    if ctx.0.is_null() {
        bail!("avcodec_alloc_context3");
    }
    ck(ffi::avcodec_parameters_to_context(ctx.0, par), "parâmetros do codec")?;
    (*ctx.0).pkt_timebase = (*st).time_base;
    // frame threads add latency and memory per decoder; many decoders can be
    // open at once (timeline clips, thumbnails), so cap them
    (*ctx.0).thread_count = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12) as i32;
    (*ctx.0).thread_type = ffi::FF_THREAD_FRAME | ffi::FF_THREAD_SLICE;
    ck(ffi::avcodec_open2(ctx.0, codec, ptr::null_mut()), "abrir decodificador")?;
    Ok((ctx, None, -1))
}

// ------------------------------------------------------------ swscale

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SwsKey {
    pub sw: i32,
    pub sh: i32,
    pub sf: i32,
    pub dw: i32,
    pub dh: i32,
    pub df: i32,
    pub flags: i32,
    /// SWS_CS_* matrix of the YUV side
    pub cs: i32,
    pub src_range: i32,
    pub dst_range: i32,
}

pub(crate) struct Sws {
    ctx: *mut ffi::SwsContext,
    key: Option<SwsKey>,
}
unsafe impl Send for Sws {}

impl Sws {
    pub fn new() -> Sws {
        Sws { ctx: ptr::null_mut(), key: None }
    }
    pub fn get(&mut self, k: SwsKey) -> Result<*mut ffi::SwsContext> {
        if self.key != Some(k) {
            unsafe {
                self.ctx = ffi::sws_getCachedContext(
                    self.ctx,
                    k.sw,
                    k.sh,
                    pix_fmt_from_i32(k.sf),
                    k.dw,
                    k.dh,
                    pix_fmt_from_i32(k.df),
                    k.flags,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                if self.ctx.is_null() {
                    self.key = None;
                    bail!("swscale: conversão não suportada ({k:?})");
                }
                let coef = ffi::sws_getCoefficients(k.cs);
                ffi::sws_setColorspaceDetails(self.ctx, coef, k.src_range, coef, k.dst_range, 0, 1 << 16, 1 << 16);
            }
            self.key = Some(k);
        }
        Ok(self.ctx)
    }
}

impl Drop for Sws {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { ffi::sws_freeContext(self.ctx) }
        }
    }
}

/// Threaded scaler on the frame API (`sws_scale_frame`): colour matrix and
/// range come from the frames' metadata, slices run on `threads` threads.
pub(crate) struct FrameScaler {
    ctx: *mut ffi::SwsContext,
    flags: u32,
    threads: i32,
    /// sws_scale_frame failed once: use the legacy path from now on
    pub broken: bool,
}
unsafe impl Send for FrameScaler {}

impl FrameScaler {
    pub fn new(threads: i32) -> FrameScaler {
        FrameScaler { ctx: ptr::null_mut(), flags: 0, threads, broken: false }
    }
    /// Threads worth using for a picture of `pixels` (small pictures: 1).
    pub fn threads_for(pixels: u64) -> i32 {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) as i32;
        if pixels < 640 * 360 {
            1
        } else if pixels < 1920 * 1080 {
            (n / 2).clamp(1, 4)
        } else {
            (n / 2).clamp(1, 8)
        }
    }
    pub unsafe fn scale(&mut self, dst: *mut ffi::AVFrame, src: *const ffi::AVFrame, flags: u32) -> Result<()> {
        if self.ctx.is_null() || self.flags != flags {
            ffi::sws_free_context(&mut self.ctx);
            self.ctx = ffi::sws_alloc_context();
            if self.ctx.is_null() {
                bail!("sws_alloc_context");
            }
            (*self.ctx).flags = flags;
            (*self.ctx).threads = self.threads;
            self.flags = flags;
        }
        ck(ffi::sws_scale_frame(self.ctx, dst, src), "swscale")?;
        Ok(())
    }
}

impl Drop for FrameScaler {
    fn drop(&mut self) {
        unsafe { ffi::sws_free_context(&mut self.ctx) }
    }
}

/// AVColorSpace guess for untagged YUV (HD = BT.709, SD = BT.601).
pub(crate) fn guess_colorspace(cs: ffi::AVColorSpace, height: i32) -> ffi::AVColorSpace {
    if cs == ffi::AVColorSpace::AVCOL_SPC_UNSPECIFIED || cs == ffi::AVColorSpace::AVCOL_SPC_RESERVED {
        if height >= 720 {
            ffi::AVColorSpace::AVCOL_SPC_BT709
        } else {
            ffi::AVColorSpace::AVCOL_SPC_SMPTE170M
        }
    } else {
        cs
    }
}

/// SWS_CS_* constant for a frame's colour matrix (guess from size when unset).
pub(crate) fn sws_colorspace(cs: ffi::AVColorSpace, height: i32) -> i32 {
    use ffi::AVColorSpace::*;
    match cs {
        AVCOL_SPC_BT709 => ffi::SWS_CS_ITU709,
        AVCOL_SPC_BT470BG | AVCOL_SPC_SMPTE170M => ffi::SWS_CS_ITU601,
        AVCOL_SPC_FCC => 4,
        AVCOL_SPC_SMPTE240M => 7,
        AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => ffi::SWS_CS_BT2020,
        _ => {
            if height >= 720 {
                ffi::SWS_CS_ITU709
            } else {
                ffi::SWS_CS_ITU601
            }
        }
    }
}

/// Rotate a tightly packed RGBA image clockwise by 90/180/270 degrees.
pub(crate) fn rotate_rgba(src: &[u8], w: usize, h: usize, rot: i32) -> (Vec<u8>, usize, usize) {
    let px = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * w + x) * 4;
        [src[i], src[i + 1], src[i + 2], src[i + 3]]
    };
    match rot {
        90 | 270 => {
            let (nw, nh) = (h, w);
            let mut out = vec![0u8; nw * nh * 4];
            for (yo, row) in out.chunks_exact_mut(nw * 4).enumerate() {
                for xo in 0..nw {
                    let p = if rot == 90 { px(yo, h - 1 - xo) } else { px(w - 1 - yo, xo) };
                    row[xo * 4..xo * 4 + 4].copy_from_slice(&p);
                }
            }
            (out, nw, nh)
        }
        180 => {
            let mut out = vec![0u8; w * h * 4];
            for (yo, row) in out.chunks_exact_mut(w * 4).enumerate() {
                for xo in 0..w {
                    row[xo * 4..xo * 4 + 4].copy_from_slice(&px(w - 1 - xo, h - 1 - yo));
                }
            }
            (out, w, h)
        }
        _ => (src.to_vec(), w, h),
    }
}

// ------------------------------------------------------------ video

/// Counters for tests and diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeStats {
    pub seeks: u64,
    pub frames_decoded: u64,
    pub conversions: u64,
}

/// Frame-accurate video decoder with RGBA output.
///
/// * `frame_at(t)` returns the frame whose presentation interval covers `t`
///   (source seconds from the container start).
/// * Requests slightly ahead of the last one decode forward without seeking;
///   requests far ahead seek only when a keyframe lies between.
/// * Past the end it keeps returning the last frame.
pub struct VideoDecoder {
    path: String,
    ic: InputCtx,
    si: usize,
    tb: f64,
    t0: f64,
    ctx: CodecCtx,
    pref: HwAccel,
    hw: Option<&'static str>,
    hw_pix: i32,
    hw_seen: bool,
    pkt: AvPacket,
    cur: Option<(AvFrame, f64)>,
    ahead: Option<(AvFrame, f64)>,
    /// None = position unknown (must seek); NEG_INFINITY = at file start
    pos: Option<f64>,
    /// `cur` is the first frame and lies after the requested time
    cur_is_first: bool,
    demux_eof: bool,
    dec_eof: bool,
    last_pts: f64,
    sws: Sws,
    scaler: Option<FrameScaler>,
    xfer: AvFrame,
    rgba: Option<VideoFrame>,
    out_w: u32,
    out_h: u32,
    rotation: i32,
    fps: f64,
    frame_dur: f64,
    duration: f64,
    /// fast sequential window: requests up to this far ahead decode forward
    pub forward_window: f64,
    pub stats: DecodeStats,
}

// SAFETY: all libav objects are owned exclusively by the decoder.
unsafe impl Send for VideoDecoder {}

impl VideoDecoder {
    /// Open the main video stream of `path`. Frames come out at
    /// `target_w x target_h` (display orientation; 0 = native size).
    /// `hw` tries CUDA, then D3D11VA, falling back to software.
    pub fn open(path: &str, target_w: u32, target_h: u32, hw: bool) -> Result<VideoDecoder> {
        Self::open_with(path, target_w, target_h, HwAccel::from_env(if hw { HwAccel::Auto } else { HwAccel::None }))
    }

    pub fn open_with(path: &str, target_w: u32, target_h: u32, pref: HwAccel) -> Result<VideoDecoder> {
        let ic = InputCtx::open(path)?;
        let si = ic.best_video().ok_or_else(|| anyhow!("sem stream de vídeo: {path}"))?;
        // drop packets of other streams early in the demuxer
        for i in 0..ic.nb_streams() {
            if i != si {
                unsafe { (*ic.stream(i)).discard = ffi::AVDiscard::AVDISCARD_ALL };
            }
        }
        let st = ic.stream(si);
        let (tb, rotation, fps, cw, ch) = unsafe {
            let par = (*st).codecpar;
            (q2d((*st).time_base), stream_rotation(st), stream_fps(st), (*par).width.max(1) as u32, (*par).height.max(1) as u32)
        };
        let duration = unsafe {
            let d = (*ic.0).duration;
            if d != ffi::AV_NOPTS_VALUE && d > 0 {
                d as f64 / ffi::AV_TIME_BASE as f64
            } else if (*st).duration != ffi::AV_NOPTS_VALUE {
                (*st).duration as f64 * tb
            } else {
                0.0
            }
        };
        let (dw, dh) = if rotation % 180 == 90 { (ch, cw) } else { (cw, ch) };
        let (out_w, out_h) = if target_w == 0 || target_h == 0 { (dw, dh) } else { (target_w, target_h) };
        let (ctx, hw, hw_pix) = unsafe { open_decoder(st, pref)? };
        let t0 = ic.start_time();
        Ok(VideoDecoder {
            path: path.to_string(),
            ic,
            si,
            tb,
            t0,
            ctx,
            pref,
            hw,
            hw_pix,
            hw_seen: false,
            pkt: AvPacket::new(),
            cur: None,
            ahead: None,
            pos: Some(f64::NEG_INFINITY),
            cur_is_first: false,
            demux_eof: false,
            dec_eof: false,
            last_pts: -1.0 / fps.max(1.0),
            sws: Sws::new(),
            scaler: None,
            xfer: AvFrame::new(),
            rgba: None,
            out_w,
            out_h,
            rotation,
            fps,
            frame_dur: if fps > 0.0 { 1.0 / fps } else { 1.0 / 30.0 },
            duration,
            forward_window: 2.0,
            stats: DecodeStats::default(),
        })
    }

    pub fn path(&self) -> &str {
        &self.path
    }
    /// Output size of the frames.
    pub fn size(&self) -> (u32, u32) {
        (self.out_w, self.out_h)
    }
    pub fn fps(&self) -> f64 {
        self.fps
    }
    pub fn duration(&self) -> f64 {
        self.duration
    }
    pub fn rotation(&self) -> i32 {
        self.rotation
    }
    /// Hardware device the decoder was opened with ("cuda", "d3d11va"), if any.
    pub fn hw_device(&self) -> Option<&'static str> {
        self.hw
    }
    /// True once frames actually came out of the hardware decoder.
    pub fn is_hw(&self) -> bool {
        self.hw.is_some() && self.hw_seen
    }

    /// Change the output size (keeps the decoder state).
    pub fn set_output_size(&mut self, w: u32, h: u32) {
        if (w, h) != (self.out_w, self.out_h) && w > 0 && h > 0 {
            self.out_w = w;
            self.out_h = h;
            self.rgba = None;
        }
    }

    fn reopen_software(&mut self) -> Result<()> {
        log::warn!("{}: decodificação por hardware falhou, usando software", self.path);
        let st = self.ic.stream(self.si);
        let (ctx, _, _) = unsafe { open_decoder(st, HwAccel::None)? };
        self.ctx = ctx;
        self.pref = HwAccel::None;
        self.hw = None;
        self.hw_pix = -1;
        self.cur = None;
        self.ahead = None;
        self.rgba = None;
        self.pos = None;
        Ok(())
    }

    fn seek(&mut self, t: f64) -> Result<()> {
        self.stats.seeks += 1;
        if std::env::var_os("AMADEUS_DEBUG_SEEK").is_some() {
            eprintln!("seek {t:.3}");
        }
        let ts = ((t.max(0.0) + self.t0) / self.tb).floor() as i64;
        unsafe {
            let mut r = ffi::av_seek_frame(self.ic.0, self.si as i32, ts, ffi::AVSEEK_FLAG_BACKWARD);
            if r < 0 {
                r = ffi::avformat_seek_file(self.ic.0, self.si as i32, i64::MIN, ts, ts, 0);
            }
            if r < 0 {
                // last resort: back to the start
                r = ffi::av_seek_frame(self.ic.0, -1, (*self.ic.0).start_time.max(0), ffi::AVSEEK_FLAG_BACKWARD);
            }
            ck(r, "seek")?;
            ffi::avcodec_flush_buffers(self.ctx.0);
        }
        self.cur = None;
        self.ahead = None;
        self.rgba = None;
        self.demux_eof = false;
        self.dec_eof = false;
        self.pos = Some(f64::NEG_INFINITY);
        self.last_pts = t - self.frame_dur;
        Ok(())
    }

    /// Timestamp (seconds) of the index keyframe at or before t, if the
    /// container has an index.
    fn keyframe_before(&self, t: f64) -> Option<f64> {
        unsafe {
            let st = self.ic.stream(self.si);
            let ts = ((t + self.t0) / self.tb).floor() as i64;
            let i = ffi::av_index_search_timestamp(st, ts, ffi::AVSEEK_FLAG_BACKWARD);
            if i < 0 {
                return None;
            }
            let e = ffi::avformat_index_get_entry(st, i);
            if e.is_null() {
                return None;
            }
            // Some demuxers (Matroska before its Cues are read, MPEG-TS) build the
            // index while reading, so it only knows keyframes already passed.
            // If it does not reach past t it cannot tell — report unknown so the
            // caller seeks instead of decoding everything in between.
            let n = ffi::avformat_index_get_entries_count(st);
            let last = ffi::avformat_index_get_entry(st, n - 1);
            if last.is_null() || (*last).timestamp < ts {
                return None;
            }
            Some((*e).timestamp as f64 * self.tb - self.t0)
        }
    }

    /// Next frame in presentation order (None at end of stream).
    fn decode_next(&mut self) -> Result<Option<(AvFrame, f64)>> {
        let mut errors = 0;
        loop {
            let f = AvFrame::new();
            let r = unsafe { ffi::avcodec_receive_frame(self.ctx.0, f.0) };
            if r >= 0 {
                let p = unsafe {
                    if self.hw_pix >= 0 && (*f.0).format == self.hw_pix {
                        self.hw_seen = true;
                    }
                    let ts = if (*f.0).best_effort_timestamp != ffi::AV_NOPTS_VALUE { (*f.0).best_effort_timestamp } else { (*f.0).pts };
                    if ts == ffi::AV_NOPTS_VALUE {
                        self.last_pts + self.frame_dur
                    } else {
                        ts as f64 * self.tb - self.t0
                    }
                };
                self.last_pts = p;
                self.stats.frames_decoded += 1;
                return Ok(Some((f, p)));
            }
            if r == ffi::AVERROR_EOF {
                self.dec_eof = true;
                return Ok(None);
            }
            if r != AVERROR_EAGAIN {
                if self.hw.is_some() {
                    bail!("decodificação por hardware: {}", super::err_str(r));
                }
                errors += 1;
                if errors > 64 {
                    ck(r, "decodificar")?;
                }
                continue;
            }
            if self.demux_eof {
                // decoder wants input after EOF was signalled: treat as end
                self.dec_eof = true;
                return Ok(None);
            }
            // feed one packet of our stream
            loop {
                let r = unsafe { ffi::av_read_frame(self.ic.0, self.pkt.0) };
                if r < 0 {
                    self.demux_eof = true;
                    unsafe { ffi::avcodec_send_packet(self.ctx.0, ptr::null()) };
                    break;
                }
                let (idx, s) = unsafe {
                    let idx = (*self.pkt.0).stream_index as usize;
                    let s = if idx == self.si { ffi::avcodec_send_packet(self.ctx.0, self.pkt.0) } else { 0 };
                    ffi::av_packet_unref(self.pkt.0);
                    (idx, s)
                };
                if idx != self.si {
                    continue;
                }
                if s < 0 && s != AVERROR_EAGAIN {
                    if self.hw.is_some() {
                        bail!("decodificação por hardware: {}", super::err_str(s));
                    }
                    errors += 1;
                    if errors > 64 {
                        ck(s, "decodificar")?;
                    }
                    continue; // corrupt packet: skip
                }
                break;
            }
        }
    }

    fn eps(&self) -> f64 {
        (0.3 * self.frame_dur).min(0.002)
    }

    /// Move `cur` to the frame covering t.
    fn locate(&mut self, t: f64) -> Result<()> {
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let target = t + self.eps();
        if let (Some((_, cp)), Some(_)) = (&self.cur, self.pos) {
            if self.cur_is_first && target < *cp {
                return Ok(());
            }
            if *cp <= target {
                let covered = match &self.ahead {
                    Some((_, ap)) => target < *ap,
                    None => self.dec_eof,
                };
                if covered {
                    return Ok(());
                }
            }
        }
        let need_seek = match self.pos {
            None => true,
            Some(p) => {
                let base = if p.is_finite() { p } else { 0.0 };
                if p.is_finite() && target < p {
                    true
                } else if t - base <= self.forward_window {
                    false
                } else {
                    // far ahead: seeking only helps if a keyframe lies between
                    match self.keyframe_before(target) {
                        Some(k) => k > base + self.eps(),
                        None => true,
                    }
                }
            }
        };
        let mut seek_t = target;
        let mut retries = 0;
        if need_seek {
            self.seek(seek_t)?;
        }
        self.cur_is_first = false;
        loop {
            let next = match self.ahead.take() {
                Some(a) => Some(a),
                None => self.decode_next()?,
            };
            match next {
                None => break,
                Some((f, p)) if p <= target => {
                    self.cur = Some((f, p));
                    self.rgba = None;
                    self.pos = Some(p);
                }
                Some((f, p)) => {
                    if std::env::var_os("AMADEUS_DEBUG_SEEK").is_some() && self.cur.is_none() {
                        eprintln!("  first frame after seek: pts {p:.3} (target {target:.3})");
                    }
                    if self.cur.is_none() && need_seek && seek_t > 0.0 && retries < 4 {
                        // landed after the target (bad index / open GOP): go further back
                        retries += 1;
                        seek_t = if retries >= 3 { 0.0 } else { (seek_t - 1.5 * retries as f64).max(0.0) };
                        self.seek(seek_t)?;
                        continue;
                    }
                    self.ahead = Some((f, p));
                    break;
                }
            }
        }
        if self.cur.is_none() {
            // t is before the first frame: show the first frame
            match self.ahead.take() {
                Some((f, p)) => {
                    self.cur = Some((f, p));
                    self.rgba = None;
                    self.pos = Some(p);
                    self.cur_is_first = true;
                }
                None => bail!("nenhum quadro decodificado em {:.3}s", t),
            }
        }
        Ok(())
    }

    fn convert_cur(&mut self) -> Result<()> {
        if self.rgba.is_some() {
            return Ok(());
        }
        let (frame, pts) = match &self.cur {
            Some((f, p)) => (f.0, *p),
            None => bail!("sem quadro"),
        };
        self.stats.conversions += 1;
        unsafe {
            let mut src = frame as *const ffi::AVFrame;
            if pix_fmt_info(pix_fmt_from_i32((*src).format)).1 {
                ffi::av_frame_unref(self.xfer.0);
                ck(ffi::av_hwframe_transfer_data(self.xfer.0, src, 0), "transferir quadro da GPU")?;
                ffi::av_frame_copy_props(self.xfer.0, src);
                src = self.xfer.0;
            }
            let (sw, sh) = ((*src).width, (*src).height);
            let rot = self.rotation;
            let (cw, chh) = if rot % 180 == 90 { (self.out_h, self.out_w) } else { (self.out_w, self.out_h) };
            let scaled = (cw as i32, chh as i32) != (sw, sh);
            let flags = if !scaled {
                ffi::SwsFlags::SWS_BICUBIC as i32 | ffi::SwsFlags::SWS_ACCURATE_RND as i32 | ffi::SwsFlags::SWS_FULL_CHR_H_INT as i32
            } else if (cw as i64 * chh as i64) * 4 <= sw as i64 * sh as i64 {
                ffi::SwsFlags::SWS_BILINEAR as i32
            } else {
                ffi::SwsFlags::SWS_BICUBIC as i32
            };
            let mut data = vec![0u8; cw as usize * chh as usize * 4];
            let (_, _, src_rgb) = pix_fmt_info(pix_fmt_from_i32((*src).format));
            let mut done = false;
            let scaler = self.scaler.get_or_insert_with(|| FrameScaler::new(FrameScaler::threads_for(cw as u64 * chh as u64)));
            if !scaler.broken {
                // fill in untagged colour metadata so the matrix is right
                let s_mut = src as *mut ffi::AVFrame;
                if !src_rgb {
                    (*s_mut).colorspace = guess_colorspace((*src).colorspace, sh);
                    if (*src).color_range == ffi::AVColorRange::AVCOL_RANGE_UNSPECIFIED {
                        (*s_mut).color_range = ffi::AVColorRange::AVCOL_RANGE_MPEG;
                    }
                }
                let dst = AvFrame::new();
                let d = dst.0;
                (*d).width = cw as i32;
                (*d).height = chh as i32;
                (*d).format = ffi::AVPixelFormat::AV_PIX_FMT_RGBA as i32;
                (*d).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
                (*d).colorspace = ffi::AVColorSpace::AVCOL_SPC_RGB;
                (*d).color_primaries = (*src).color_primaries;
                (*d).color_trc = (*src).color_trc;
                (*d).data[0] = data.as_mut_ptr();
                (*d).linesize[0] = cw as i32 * 4;
                match scaler.scale(d, src, flags as u32) {
                    Ok(()) => done = true,
                    Err(e) => {
                        log::warn!("sws_scale_frame: {e:#}; usando sws_scale");
                        scaler.broken = true;
                    }
                }
                (*d).data[0] = ptr::null_mut();
            }
            if !done {
                let full = (*src).color_range == ffi::AVColorRange::AVCOL_RANGE_JPEG;
                let key = SwsKey {
                    sw,
                    sh,
                    sf: (*src).format,
                    dw: cw as i32,
                    dh: chh as i32,
                    df: ffi::AVPixelFormat::AV_PIX_FMT_RGBA as i32,
                    flags,
                    cs: sws_colorspace((*src).colorspace, sh),
                    src_range: full as i32,
                    dst_range: 1,
                };
                let ctx = self.sws.get(key)?;
                let dst = [data.as_mut_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()];
                let stride = [cw as i32 * 4, 0, 0, 0];
                let h = ffi::sws_scale(
                    ctx,
                    (*src).data.as_ptr() as *const *const u8,
                    (*src).linesize.as_ptr(),
                    0,
                    sh,
                    dst.as_ptr(),
                    stride.as_ptr(),
                );
                if h <= 0 {
                    bail!("swscale falhou");
                }
            }
            if rot != 0 {
                let (d, w2, h2) = rotate_rgba(&data, cw as usize, chh as usize, rot);
                data = d;
                debug_assert_eq!((w2 as u32, h2 as u32), (self.out_w, self.out_h));
            }
            self.rgba = Some(VideoFrame { width: self.out_w, height: self.out_h, data, pts });
        }
        Ok(())
    }

    fn frame_at_inner(&mut self, t: f64) -> Result<&VideoFrame> {
        self.locate(t)?;
        self.convert_cur()?;
        Ok(self.rgba.as_ref().unwrap())
    }

    /// Frame covering source time `t`, by reference (no copy).
    pub fn frame_at_ref(&mut self, t: f64) -> Result<&VideoFrame> {
        if self.hw.is_some() {
            if let Err(e) = self.locate(t).and_then(|_| self.convert_cur()) {
                log::warn!("{}: {e:#}", self.path);
                self.reopen_software()?;
            }
        }
        self.frame_at_inner(t)
    }

    /// Frame covering source time `t` (seconds from the container start).
    pub fn frame_at(&mut self, t: f64) -> Result<VideoFrame> {
        self.frame_at_ref(t).cloned()
    }

    /// Next frame in presentation order (native frame rate, VFR kept).
    /// Returns None at the end of the stream.
    pub fn next_frame(&mut self) -> Result<Option<VideoFrame>> {
        if self.pos.is_none() {
            self.seek(0.0)?;
        }
        let next = match self.ahead.take() {
            Some(a) => Some(a),
            None => match self.decode_next() {
                Ok(n) => n,
                Err(e) if self.hw.is_some() => {
                    log::warn!("{}: {e:#}", self.path);
                    let resume = self.cur.as_ref().map(|c| c.1);
                    self.reopen_software()?;
                    if let Some(p) = resume {
                        self.locate(p)?;
                    } else {
                        self.seek(0.0)?;
                    }
                    self.decode_next()?
                }
                Err(e) => return Err(e),
            },
        };
        match next {
            None => Ok(None),
            Some((f, p)) => {
                self.cur = Some((f, p));
                self.pos = Some(p);
                self.cur_is_first = false;
                self.rgba = None;
                self.convert_cur()?;
                Ok(self.rgba.clone())
            }
        }
    }

    /// Sequential decode for export: calls `f(i, frame)` for the frames at
    /// `t0 + i / fps` while `t < t1`; stops early when `f` returns false.
    /// Returns the number of frames delivered.
    pub fn decode_range(&mut self, t0: f64, t1: f64, fps: f64, mut f: impl FnMut(usize, &VideoFrame) -> bool) -> Result<usize> {
        if fps <= 0.0 {
            bail!("fps inválido");
        }
        let n = ((t1 - t0) * fps - 1e-6).ceil().max(0.0) as usize;
        for i in 0..n {
            let t = t0 + i as f64 / fps;
            let fr = self.frame_at_ref(t)?;
            if !f(i, fr) {
                return Ok(i + 1);
            }
        }
        Ok(n)
    }
}

// ------------------------------------------------------------ audio

/// Sequential audio decoding of any FFmpeg-readable file to interleaved
/// f32 stereo at a fixed rate (used for proxies and as a fallback).
pub struct AudioReader {
    ic: InputCtx,
    si: usize,
    tb: f64,
    t0: f64,
    ctx: CodecCtx,
    swr: *mut ffi::SwrContext,
    swr_key: (i32, i32, i32, u64),
    rate: u32,
    pkt: AvPacket,
    frame: AvFrame,
    buf: Vec<f32>,
    read_pos: usize,
    started: bool,
    drop_samples: usize,
    demux_eof: bool,
    dec_eof: bool,
    flushed: bool,
    pub duration: f64,
}
unsafe impl Send for AudioReader {}

impl Drop for AudioReader {
    fn drop(&mut self) {
        unsafe { ffi::swr_free(&mut self.swr) }
    }
}

impl AudioReader {
    /// None when the file has no audio stream.
    pub fn open(path: &str, rate: u32) -> Result<Option<AudioReader>> {
        let ic = InputCtx::open(path)?;
        let Some(si) = ic.best_audio() else { return Ok(None) };
        for i in 0..ic.nb_streams() {
            if i != si {
                unsafe { (*ic.stream(i)).discard = ffi::AVDiscard::AVDISCARD_ALL };
            }
        }
        let st = ic.stream(si);
        let ctx = unsafe {
            let par = (*st).codecpar;
            let codec = ffi::avcodec_find_decoder((*par).codec_id);
            if codec.is_null() {
                bail!("codec de áudio não suportado");
            }
            let ctx = CodecCtx(ffi::avcodec_alloc_context3(codec));
            ck(ffi::avcodec_parameters_to_context(ctx.0, par), "parâmetros de áudio")?;
            (*ctx.0).pkt_timebase = (*st).time_base;
            ck(ffi::avcodec_open2(ctx.0, codec, ptr::null_mut()), "abrir decodificador de áudio")?;
            ctx
        };
        let tb = unsafe { q2d((*st).time_base) };
        let duration = unsafe {
            let d = (*ic.0).duration;
            if d > 0 {
                d as f64 / ffi::AV_TIME_BASE as f64
            } else {
                0.0
            }
        };
        let t0 = ic.start_time();
        Ok(Some(AudioReader {
            ic,
            si,
            tb,
            t0,
            ctx,
            swr: ptr::null_mut(),
            swr_key: (0, 0, 0, 0),
            rate,
            pkt: AvPacket::new(),
            frame: AvFrame::new(),
            buf: Vec::new(),
            read_pos: 0,
            started: false,
            drop_samples: 0,
            demux_eof: false,
            dec_eof: false,
            flushed: false,
            duration,
        }))
    }

    fn ensure_swr(&mut self) -> Result<()> {
        unsafe {
            let f = self.frame.0;
            let mask = if (*f).ch_layout.order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_NATIVE { (*f).ch_layout.u.mask } else { 0 };
            let key = ((*f).format, (*f).sample_rate, (*f).ch_layout.nb_channels, mask);
            if !self.swr.is_null() && key == self.swr_key {
                return Ok(());
            }
            ffi::swr_free(&mut self.swr);
            let mut in_l: ffi::AVChannelLayout = std::mem::zeroed();
            if (*f).ch_layout.order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC || (*f).ch_layout.nb_channels <= 0 {
                ffi::av_channel_layout_default(&mut in_l, (*f).ch_layout.nb_channels.max(1));
            } else {
                ck(ffi::av_channel_layout_copy(&mut in_l, &(*f).ch_layout), "layout")?;
            }
            let mut out_l: ffi::AVChannelLayout = std::mem::zeroed();
            ffi::av_channel_layout_default(&mut out_l, 2);
            let r = ffi::swr_alloc_set_opts2(
                &mut self.swr,
                &out_l,
                ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT,
                self.rate as i32,
                &in_l,
                super::sample_fmt_from_i32((*f).format),
                (*f).sample_rate,
                0,
                ptr::null_mut(),
            );
            ffi::av_channel_layout_uninit(&mut in_l);
            ffi::av_channel_layout_uninit(&mut out_l);
            ck(r, "swresample")?;
            ck(ffi::swr_init(self.swr), "swresample init")?;
            self.swr_key = key;
        }
        Ok(())
    }

    fn push_converted(&mut self, input: Option<(*const *const u8, i32)>) -> Result<()> {
        if self.swr.is_null() {
            return Ok(());
        }
        unsafe {
            let n_in = input.map(|i| i.1).unwrap_or(0);
            let cap = ffi::swr_get_out_samples(self.swr, n_in).max(0) as usize + 32;
            let start = self.buf.len();
            self.buf.resize(start + cap * 2, 0.0);
            let out = [self.buf[start..].as_mut_ptr() as *mut u8];
            let (ip, n) = input.unwrap_or((ptr::null(), 0));
            let got = ffi::swr_convert(self.swr, out.as_ptr(), cap as i32, ip, n);
            let got = ck(got, "swr_convert")? as usize;
            self.buf.truncate(start + got * 2);
            if self.drop_samples > 0 {
                let d = self.drop_samples.min(got);
                self.buf.drain(start..start + d * 2);
                self.drop_samples -= d;
            }
        }
        Ok(())
    }

    /// Decode one more chunk into the buffer; false at the end.
    fn fill(&mut self) -> Result<bool> {
        loop {
            let r = unsafe { ffi::avcodec_receive_frame(self.ctx.0, self.frame.0) };
            if r >= 0 {
                self.ensure_swr()?;
                if !self.started {
                    self.started = true;
                    let ts = unsafe { (*self.frame.0).best_effort_timestamp };
                    if ts != ffi::AV_NOPTS_VALUE {
                        let p = ts as f64 * self.tb - self.t0;
                        let n = (p.abs() * self.rate as f64).round() as usize;
                        if p > 0.0 {
                            self.buf.extend(std::iter::repeat_n(0.0, n * 2));
                        } else {
                            self.drop_samples = n;
                        }
                    }
                }
                unsafe {
                    let f = self.frame.0;
                    let input = ((*f).extended_data as *const *const u8, (*f).nb_samples);
                    self.push_converted(Some(input))?;
                    ffi::av_frame_unref(f);
                }
                return Ok(true);
            }
            if r == ffi::AVERROR_EOF {
                self.dec_eof = true;
                if !self.flushed {
                    self.flushed = true;
                    self.push_converted(None)?;
                    return Ok(true);
                }
                return Ok(false);
            }
            if r != AVERROR_EAGAIN {
                continue; // skip a broken frame
            }
            if self.demux_eof {
                self.dec_eof = true;
                return Ok(false);
            }
            loop {
                let r = unsafe { ffi::av_read_frame(self.ic.0, self.pkt.0) };
                if r < 0 {
                    self.demux_eof = true;
                    unsafe { ffi::avcodec_send_packet(self.ctx.0, ptr::null()) };
                    break;
                }
                let idx = unsafe { (*self.pkt.0).stream_index as usize };
                if idx == self.si {
                    unsafe { ffi::avcodec_send_packet(self.ctx.0, self.pkt.0) };
                }
                unsafe { ffi::av_packet_unref(self.pkt.0) };
                if idx == self.si {
                    break;
                }
            }
        }
    }

    /// Next `frames` stereo frames (interleaved); silence after the end.
    pub fn read(&mut self, frames: usize) -> Result<Vec<f32>> {
        while self.buf.len() - self.read_pos < frames * 2 {
            if self.dec_eof && self.flushed || !self.fill()? {
                break;
            }
        }
        let avail = ((self.buf.len() - self.read_pos) / 2).min(frames);
        let mut out = Vec::with_capacity(frames * 2);
        out.extend_from_slice(&self.buf[self.read_pos..self.read_pos + avail * 2]);
        out.resize(frames * 2, 0.0);
        self.read_pos += avail * 2;
        if self.read_pos > 1 << 20 {
            self.buf.drain(..self.read_pos);
            self.read_pos = 0;
        }
        Ok(out)
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }
}
