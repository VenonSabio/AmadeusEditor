//! Amadeus Editor — free, open-source video editor.
//! Created by VenonSabio (Caio Nazareth). GPL-3.0-or-later.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod actions;
mod app;
mod demo;
mod audio_bridge;
mod effects_panel;
mod inspector;
mod media_panel;
mod mixer_panel;
mod params_ui;
mod preview;
mod render_bridge;
mod state;
mod subtitles_io;
mod theme;
mod thumbs;
mod timeline;

fn icon() -> egui::IconData {
    // procedural logo: red diamond on dark rounded square
    let n = 64u32;
    let mut rgba = vec![0u8; (n * n * 4) as usize];
    for y in 0..n {
        for x in 0..n {
            let i = ((y * n + x) * 4) as usize;
            let (fx, fy) = (x as f32 + 0.5 - 32.0, y as f32 + 0.5 - 32.0);
            let d = fx.abs() + fy.abs();
            let c = if d < 22.0 { [214, 58, 78, 255] } else if d < 25.0 { [240, 240, 245, 255] } else { [22, 23, 28, 255] };
            rgba[i..i + 4].copy_from_slice(&c);
        }
    }
    egui::IconData { rgba, width: n, height: n }
}

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let open = std::env::args().nth(1).map(std::path::PathBuf::from);
    let pool = amadeus_media::MediaPool::shared();
    // warm the font system off the UI thread (loads every system font once)
    std::thread::spawn(|| { let _ = amadeus_render::text::list_system_fonts(); });
    let comp = std::sync::Arc::new(amadeus_render::Compositor::new());
    let pool_r = pool.clone();
    let render: preview::RenderFn = std::sync::Arc::new(move |p, seq, t, w, h| comp.render(p, seq, t, w, h, &pool_r).to_rgba8());
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(app::APP_NAME)
            .with_inner_size([1600.0, 960.0])
            .with_min_inner_size([960.0, 600.0])
            .with_icon(icon()),
        ..Default::default()
    };
    eframe::run_native(app::APP_NAME, opts, Box::new(move |cc| Ok(Box::new(app::AmadeusApp::new(cc, pool, Some(render), open)))))
}
