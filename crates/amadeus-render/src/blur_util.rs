//! Blur helpers used by the compositor, text renderer and transitions.
//!
//! Gaussian blur is approximated with three successive box blurs (running
//! sums, O(1) per pixel regardless of radius). The vertical passes run on a
//! transposed copy so every pass walks memory linearly; rows are processed in
//! parallel with rayon.

use rayon::prelude::*;

use crate::image::Image;

/// What lies outside the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// transparent / zero (correct for layers)
    Zero,
    /// repeat the border pixel (full frames, avoids dark borders)
    Clamp,
}

/// Box radii of three box blurs approximating a gaussian of `sigma`.
fn box_radii(sigma: f32) -> [usize; 3] {
    let n = 3.0f32;
    let w_ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - n * (wl * wl) as f32 - 4.0 * n * wl as f32 - 3.0 * n) / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round() as i64;
    let mut out = [0usize; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let w = if (i as i64) < m { wl } else { wu };
        *o = ((w - 1) / 2).max(0) as usize;
    }
    out
}

/// One horizontal box blur pass of radius `r` over every row (C channels).
fn box_rows<const C: usize>(data: &mut [f32], w: usize, h: usize, r: usize, edge: Edge) {
    if r == 0 || w == 0 || h == 0 {
        return;
    }
    let inv = 1.0 / (2 * r + 1) as f32;
    data.par_chunks_exact_mut(w * C).take(h).for_each_init(
        || vec![0.0f32; w * C],
        |tmp, row| {
            tmp.copy_from_slice(row);
            let get = |x: i64, c: usize, tmp: &Vec<f32>| -> f32 {
                if x < 0 || x >= w as i64 {
                    match edge {
                        Edge::Zero => 0.0,
                        Edge::Clamp => tmp[(x.clamp(0, w as i64 - 1) as usize) * C + c],
                    }
                } else {
                    tmp[x as usize * C + c]
                }
            };
            let mut acc = [0.0f32; C];
            for (c, a) in acc.iter_mut().enumerate() {
                for x in -(r as i64)..=(r as i64) {
                    *a += get(x, c, tmp);
                }
            }
            for x in 0..w {
                for c in 0..C {
                    row[x * C + c] = acc[c] * inv;
                    let add = get(x as i64 + r as i64 + 1, c, tmp);
                    let sub = get(x as i64 - r as i64, c, tmp);
                    acc[c] += add - sub;
                }
            }
        },
    );
}

/// Transpose a w x h image of C channels into an h x w one.
fn transpose<const C: usize>(src: &[f32], w: usize, h: usize, dst: &mut [f32]) {
    dst.par_chunks_exact_mut(h * C).enumerate().for_each(|(x, out_row)| {
        for y in 0..h {
            let s = (y * w + x) * C;
            out_row[y * C..y * C + C].copy_from_slice(&src[s..s + C]);
        }
    });
}

/// Gaussian blur of a packed buffer with C channels per pixel.
pub fn gaussian_blur_buf<const C: usize>(data: &mut [f32], w: usize, h: usize, sigma: f32, edge: Edge) {
    if sigma < 0.3 || w == 0 || h == 0 {
        return;
    }
    let radii = box_radii(sigma);
    for r in radii {
        box_rows::<C>(data, w, h, r, edge);
    }
    let mut t = vec![0.0f32; data.len()];
    transpose::<C>(data, w, h, &mut t);
    for r in radii {
        box_rows::<C>(&mut t, h, w, r, edge);
    }
    transpose::<C>(&t, h, w, data);
}

/// Gaussian blur of a premultiplied RGBA image in place.
pub fn gaussian_blur(img: &mut Image, sigma: f32, edge: Edge) {
    let (w, h) = (img.width as usize, img.height as usize);
    gaussian_blur_buf::<4>(&mut img.data, w, h, sigma, edge);
}

/// Gaussian blur of a single channel (masks, alpha).
pub fn gaussian_blur_mask(mask: &mut [f32], w: usize, h: usize, sigma: f32) {
    gaussian_blur_buf::<1>(mask, w, h, sigma, Edge::Zero);
}

/// Blur sigma for a visual "radius" in pixels (radius ~ 3 sigma reach).
pub fn sigma_for_radius(radius: f32) -> f32 {
    radius.max(0.0) / 2.0
}

/// Directional (motion) blur along (dx, dy) pixels, centred on each pixel.
/// Returns a new image; edges are clamped.
pub fn directional_blur(img: &Image, dx: f32, dy: f32) -> Image {
    let len = (dx * dx + dy * dy).sqrt();
    if len < 0.5 || img.is_empty() {
        return img.clone();
    }
    let taps = (len.ceil() as usize).clamp(2, 96) | 1;
    let mut out = Image::new(img.width, img.height);
    let w = img.width as usize;
    let inv = 1.0 / taps as f32;
    out.data.par_chunks_exact_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for i in 0..taps {
                let k = i as f32 / (taps - 1) as f32 - 0.5;
                let p = img.sample(x as f32 + 0.5 + dx * k, y as f32 + 0.5 + dy * k, true);
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            for c in 0..4 {
                row[x * 4 + c] = acc[c] * inv;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_preserves_constant_with_clamp() {
        let mut img = Image::filled(31, 17, [0.2, 0.4, 0.6, 1.0]);
        gaussian_blur(&mut img, 5.0, Edge::Clamp);
        for v in img.data.chunks(4) {
            assert!((v[0] - 0.2).abs() < 1e-4 && (v[3] - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn blur_spreads_and_conserves_energy() {
        let (w, h) = (64usize, 64usize);
        let mut m = vec![0.0f32; w * h];
        m[32 * w + 32] = 1.0;
        gaussian_blur_mask(&mut m, w, h, 4.0);
        let sum: f32 = m.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "{sum}");
        assert!(m[32 * w + 32] < 0.05);
        assert!(m[32 * w + 36] > 0.0);
        // symmetric
        assert!((m[32 * w + 28] - m[32 * w + 36]).abs() < 1e-5);
        assert!((m[28 * w + 32] - m[36 * w + 32]).abs() < 1e-5);
    }

    #[test]
    fn directional_blur_only_along_direction() {
        let mut img = Image::new(21, 21);
        img.set_px(10, 10, [1.0; 4]);
        let o = directional_blur(&img, 8.0, 0.0);
        assert!(o.px(13, 10)[3] > 0.0);
        assert!(o.px(10, 13)[3] == 0.0);
    }
}
