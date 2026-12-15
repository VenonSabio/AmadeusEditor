/// A decoded picture: RGBA8, straight alpha, sRGB, tightly packed rows.
#[derive(Clone)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
    /// presentation time in source seconds
    pub pts: f64,
}

impl std::fmt::Debug for VideoFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VideoFrame({}x{} @ {:.3})", self.width, self.height, self.pts)
    }
}

impl VideoFrame {
    pub fn new(width: u32, height: u32) -> Self {
        VideoFrame { width, height, data: vec![0; (width * height * 4) as usize], pts: 0.0 }
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Fit inside (max_w, max_h) keeping aspect; never upscales.
    pub fn fit_size(w: u32, h: u32, max: Option<(u32, u32)>) -> (u32, u32) {
        match max {
            None => (w, h),
            Some((mw, mh)) => {
                if w <= mw && h <= mh {
                    return (w, h);
                }
                let s = (mw as f64 / w as f64).min(mh as f64 / h as f64);
                (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1))
            }
        }
    }

    /// Box/bilinear downscale (fast, good enough for previews and thumbnails).
    pub fn resized(&self, nw: u32, nh: u32) -> VideoFrame {
        if nw == self.width && nh == self.height {
            return self.clone();
        }
        let img = image::RgbaImage::from_raw(self.width, self.height, self.data.clone()).expect("frame size");
        let filter = if nw < self.width / 2 { image::imageops::FilterType::Triangle } else { image::imageops::FilterType::CatmullRom };
        let r = image::imageops::resize(&img, nw, nh, filter);
        VideoFrame { width: nw, height: nh, data: r.into_raw(), pts: self.pts }
    }
}
