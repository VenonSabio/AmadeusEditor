//! Working image type for the render engine.
//!
//! RGBA, f32 per channel, **premultiplied alpha**, sRGB-encoded values 0..1
//! (like most NLEs' "32-bit" mode). Rows are tightly packed.

use amadeus_media::VideoFrame;
use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// len = width * height * 4, premultiplied RGBA
    pub data: Vec<f32>,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Image {
        Image { width, height, data: vec![0.0; (width as usize) * (height as usize) * 4] }
    }

    pub fn filled(width: u32, height: u32, c: [f32; 4]) -> Image {
        let p = premul(c);
        let mut img = Image::new(width, height);
        img.data.par_chunks_exact_mut(4).for_each(|px| px.copy_from_slice(&p));
        img
    }

    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        ((y as usize) * (self.width as usize) + x as usize) * 4
    }

    #[inline]
    pub fn px(&self, x: u32, y: u32) -> [f32; 4] {
        let i = self.idx(x, y);
        [self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]]
    }

    #[inline]
    pub fn set_px(&mut self, x: u32, y: u32, p: [f32; 4]) {
        let i = self.idx(x, y);
        self.data[i..i + 4].copy_from_slice(&p);
    }

    /// Clamped pixel fetch (edge extend); returns transparent outside when `clamp` is false.
    #[inline]
    pub fn fetch(&self, x: i64, y: i64, clamp: bool) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        if !clamp && (x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64) {
            return [0.0; 4];
        }
        let x = x.clamp(0, self.width as i64 - 1) as u32;
        let y = y.clamp(0, self.height as i64 - 1) as u32;
        self.px(x, y)
    }

    /// Bilinear sample at continuous coords (pixel centres at +0.5).
    #[inline]
    pub fn sample(&self, fx: f32, fy: f32, clamp: bool) -> [f32; 4] {
        let x = fx - 0.5;
        let y = fy - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let tx = x - x0;
        let ty = y - y0;
        let (x0, y0) = (x0 as i64, y0 as i64);
        let a = self.fetch(x0, y0, clamp);
        let b = self.fetch(x0 + 1, y0, clamp);
        let c = self.fetch(x0, y0 + 1, clamp);
        let d = self.fetch(x0 + 1, y0 + 1, clamp);
        let mut o = [0.0; 4];
        for k in 0..4 {
            let top = a[k] + (b[k] - a[k]) * tx;
            let bot = c[k] + (d[k] - c[k]) * tx;
            o[k] = top + (bot - top) * ty;
        }
        o
    }

    /// From a decoded frame (straight RGBA8) to premultiplied f32.
    pub fn from_frame(f: &VideoFrame) -> Image {
        Image::from_rgba8(f.width, f.height, &f.data)
    }

    pub fn from_rgba8(width: u32, height: u32, data: &[u8]) -> Image {
        let mut img = Image::new(width, height);
        img.data.par_chunks_exact_mut(4).zip(data.par_chunks_exact(4)).for_each(|(o, s)| {
            let a = s[3] as f32 / 255.0;
            o[0] = LUT_U8[s[0] as usize] * a;
            o[1] = LUT_U8[s[1] as usize] * a;
            o[2] = LUT_U8[s[2] as usize] * a;
            o[3] = a;
        });
        img
    }

    /// To straight RGBA8 (for display/encoding).
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.data.len()];
        out.par_chunks_exact_mut(4).zip(self.data.par_chunks_exact(4)).for_each(|(o, p)| {
            let a = p[3].clamp(0.0, 1.0);
            if a <= 0.0 {
                o.copy_from_slice(&[0, 0, 0, 0]);
                return;
            }
            let inv = 1.0 / a;
            o[0] = to_u8(p[0] * inv);
            o[1] = to_u8(p[1] * inv);
            o[2] = to_u8(p[2] * inv);
            o[3] = to_u8(a);
        });
        out
    }

    /// To RGBA8 composited over an opaque background colour (straight sRGB 0..1).
    pub fn to_rgba8_over(&self, bg: [f32; 3]) -> Vec<u8> {
        let mut out = vec![0u8; self.data.len()];
        out.par_chunks_exact_mut(4).zip(self.data.par_chunks_exact(4)).for_each(|(o, p)| {
            let ia = 1.0 - p[3].clamp(0.0, 1.0);
            o[0] = to_u8(p[0] + bg[0] * ia);
            o[1] = to_u8(p[1] + bg[1] * ia);
            o[2] = to_u8(p[2] + bg[2] * ia);
            o[3] = 255;
        });
        out
    }

    pub fn to_frame(&self) -> VideoFrame {
        VideoFrame { width: self.width, height: self.height, data: self.to_rgba8(), pts: 0.0 }
    }

    /// Multiply all channels (premultiplied) by an opacity.
    pub fn mul_alpha(&mut self, a: f32) {
        if (a - 1.0).abs() < 1e-6 {
            return;
        }
        self.data.par_iter_mut().for_each(|v| *v *= a);
    }

    /// Bilinear resize.
    pub fn resized(&self, nw: u32, nh: u32) -> Image {
        if nw == self.width && nh == self.height {
            return self.clone();
        }
        let mut out = Image::new(nw, nh);
        let sx = self.width as f32 / nw.max(1) as f32;
        let sy = self.height as f32 / nh.max(1) as f32;
        let w = nw as usize;
        out.data.par_chunks_exact_mut(w * 4).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let p = self.sample((x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy, true);
                row[x * 4..x * 4 + 4].copy_from_slice(&p);
            }
        });
        out
    }
}

#[inline]
pub fn premul(c: [f32; 4]) -> [f32; 4] {
    [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
}

#[inline]
pub fn unpremul(p: [f32; 4]) -> [f32; 4] {
    if p[3] <= 1e-6 {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3]]
    }
}

#[inline]
pub fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// u8 -> f32 0..1
pub static LUT_U8: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

/// Rec.709 luma of an (unpremultiplied) sRGB colour.
#[inline]
pub fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba8_roundtrip() {
        let data: Vec<u8> = vec![255, 128, 0, 255, 10, 20, 30, 128, 0, 0, 0, 0, 1, 2, 3, 4];
        let img = Image::from_rgba8(2, 2, &data);
        let back = img.to_rgba8();
        for (a, b) in data.chunks(4).zip(back.chunks(4)) {
            if a[3] == 0 {
                assert_eq!(b[3], 0);
                continue;
            }
            for k in 0..4 {
                // premultiply round trip loses precision at low alpha only
                let tol = if a[3] < 16 { 64 } else { 1 };
                assert!((a[k] as i32 - b[k] as i32).abs() <= tol, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn resize_constant() {
        let img = Image::filled(10, 10, [0.5, 0.25, 1.0, 1.0]);
        let r = img.resized(3, 7);
        assert_eq!(r.width, 3);
        assert!((r.px(1, 3)[0] - 0.5).abs() < 1e-5);
    }
}
