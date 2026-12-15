//! Asynchronous thumbnail textures: decoding happens on worker threads so
//! scrolling the timeline/media browser never blocks the UI.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use amadeus_core::model::MediaItem;
use amadeus_media::{MediaPool, VideoFrame};
use crossbeam_channel::{unbounded, Receiver, Sender};
use egui::TextureHandle;

type Key = (String, i64, u32);

struct Request {
    key: Key,
    media: MediaItem,
    t: f64,
    h: u32,
}

pub struct ThumbCache {
    tex: HashMap<Key, TextureHandle>,
    pending: HashSet<Key>,
    failed: HashSet<Key>,
    tx: Sender<Request>,
    rx: Receiver<(Key, Option<Arc<VideoFrame>>)>,
}

impl ThumbCache {
    pub fn new(pool: Arc<MediaPool>) -> ThumbCache {
        let (tx, req_rx) = unbounded::<Request>();
        let (res_tx, rx) = unbounded();
        for i in 0..2 {
            let req_rx: Receiver<Request> = req_rx.clone();
            let res_tx = res_tx.clone();
            let pool = pool.clone();
            std::thread::Builder::new()
                .name(format!("thumbs-{i}"))
                .spawn(move || {
                    while let Ok(r) = req_rx.recv() {
                        let f = pool.thumbnail(&r.media, r.t, r.h);
                        if res_tx.send((r.key, f)).is_err() {
                            break;
                        }
                    }
                })
                .ok();
        }
        ThumbCache { tex: HashMap::new(), pending: HashSet::new(), failed: HashSet::new(), tx, rx }
    }

    /// Upload finished decodes as textures (call once per frame).
    pub fn poll(&mut self, ctx: &egui::Context) {
        while let Ok((key, f)) = self.rx.try_recv() {
            self.pending.remove(&key);
            match f {
                Some(f) => {
                    let img = egui::ColorImage::from_rgba_unmultiplied([f.width as usize, f.height as usize], &f.data);
                    let t = ctx.load_texture(format!("thumb-{}-{}-{}", key.0, key.1, key.2), img, egui::TextureOptions::LINEAR);
                    self.tex.insert(key, t);
                }
                None => {
                    self.failed.insert(key);
                }
            }
        }
        // keep memory bounded
        if self.tex.len() > 1500 {
            let drop: Vec<Key> = self.tex.keys().take(500).cloned().collect();
            for k in drop {
                self.tex.remove(&k);
            }
        }
    }

    /// Texture for a media item at source time t (rounded to 1/4 s), or None while decoding.
    pub fn get(&mut self, ctx: &egui::Context, _pool: &Arc<MediaPool>, m: &MediaItem, t: f64, h: u32) -> Option<TextureHandle> {
        let h = ((h.max(16) + 15) / 16) * 16; // bucket heights
        let ti = if m.kind == amadeus_core::model::MediaKind::Image { 0 } else { (t * 4.0).round() as i64 };
        let key = (m.id.clone(), ti, h);
        if let Some(t) = self.tex.get(&key) {
            return Some(t.clone());
        }
        if self.failed.contains(&key) || self.pending.contains(&key) {
            return None;
        }
        self.pending.insert(key.clone());
        let _ = self.tx.send(Request { key, media: m.clone(), t: ti as f64 / 4.0, h });
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        None
    }
}
