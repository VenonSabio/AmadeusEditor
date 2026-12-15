//! Still images (raster + SVG).

use anyhow::{Context, Result};

use crate::frame::VideoFrame;

pub fn is_svg(path: &str) -> bool {
    path.to_lowercase().ends_with(".svg") || path.to_lowercase().ends_with(".svgz")
}

/// Image size without decoding pixels where possible.
pub fn image_size(path: &str) -> Result<(u32, u32)> {
    if is_svg(path) {
        let tree = load_svg(path)?;
        let s = tree.size();
        return Ok((s.width().ceil() as u32, s.height().ceil() as u32));
    }
    let r = image::ImageReader::open(path)?.with_guessed_format()?;
    Ok(r.into_dimensions()?)
}

fn load_svg(path: &str) -> Result<resvg::usvg::Tree> {
    let data = std::fs::read(path)?;
    let mut opt = resvg::usvg::Options::default();
    opt.fontdb_mut().load_system_fonts();
    Ok(resvg::usvg::Tree::from_data(&data, &opt)?)
}

/// Decode an image to RGBA8 (straight alpha). `max` limits the size (aspect kept).
/// SVGs are rasterized directly at the needed size, so they stay sharp.
pub fn load_image(path: &str, max: Option<(u32, u32)>, svg_target: Option<(u32, u32)>) -> Result<VideoFrame> {
    if is_svg(path) {
        let tree = load_svg(path)?;
        let s = tree.size();
        let (w0, h0) = (s.width().max(1.0), s.height().max(1.0));
        // rasterize at the requested target (e.g. sequence size) for crisp vectors
        let (tw, th) = svg_target.map(|(w, h)| {
            let k = (w as f32 / w0).min(h as f32 / h0);
            ((w0 * k).round().max(1.0) as u32, (h0 * k).round().max(1.0) as u32)
        }).unwrap_or((w0.ceil() as u32, h0.ceil() as u32));
        let (tw, th) = VideoFrame::fit_size(tw, th, max);
        let mut pm = resvg::tiny_skia::Pixmap::new(tw, th).context("svg pixmap")?;
        let tf = resvg::tiny_skia::Transform::from_scale(tw as f32 / w0, th as f32 / h0);
        resvg::render(&tree, tf, &mut pm.as_mut());
        // tiny-skia is premultiplied -> straight
        let mut data = pm.take();
        for px in data.chunks_exact_mut(4) {
            let a = px[3] as u32;
            if a > 0 && a < 255 {
                for c in &mut px[..3] {
                    *c = ((*c as u32 * 255 + a / 2) / a).min(255) as u8;
                }
            }
        }
        return Ok(VideoFrame { width: tw, height: th, data, pts: 0.0 });
    }
    let img = image::ImageReader::open(path)?.with_guessed_format()?.decode().with_context(|| format!("decoding {path}"))?;
    let (w, h) = (img.width(), img.height());
    let (nw, nh) = VideoFrame::fit_size(w, h, max);
    let img = if (nw, nh) != (w, h) { img.resize_exact(nw, nh, image::imageops::FilterType::Triangle) } else { img };
    let rgba = img.to_rgba8();
    Ok(VideoFrame { width: rgba.width(), height: rgba.height(), data: rgba.into_raw(), pts: 0.0 })
}
