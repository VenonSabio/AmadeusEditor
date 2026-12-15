//! Amadeus Editor — free, open-source video editor.
//! Created by VenonSabio (Caio Nazareth). GPL-3.0-or-later.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod actions;
mod ai_panel;
mod app;
mod demo;
mod audio_bridge;
mod effects_panel;
mod export_panel;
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

fn cli_export(args: &[String], i: usize, pool: &std::sync::Arc<amadeus_media::MediaPool>) -> anyhow::Result<()> {
    let out = std::path::PathBuf::from(args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--export precisa de um arquivo de saída"))?);
    let project = if args.iter().any(|a| a == "--demo") {
        demo::demo_project()
    } else {
        let p = args.iter().skip(1).find(|a| a.ends_with(".amadeus")).ok_or_else(|| anyhow::anyhow!("informe um projeto .amadeus ou --demo"))?;
        amadeus_core::Document::load(std::path::Path::new(p))?.project
    };
    let list = amadeus_export::presets();
    let n: usize = args.iter().position(|a| a == "--preset").and_then(|k| args.get(k + 1)).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (name, preset) = list.get(n).cloned().ok_or_else(|| anyhow::anyhow!("preset {n} não existe (0..{})", list.len() - 1))?;
    let mut s = export_panel::settings_for(&project, &preset, !args.iter().any(|a| a == "--keep-size"));
    if let Some(ext) = out.extension().and_then(|e| e.to_str()) {
        if let Some(c) = amadeus_export::Container::ALL.into_iter().find(|c| c.extension() == ext) {
            s.container = c;
        }
    }
    eprintln!("Amadeus Editor — exportando \"{}\" com \"{name}\" → {}", project.name, out.display());
    let src = export_panel::sources(&project, pool, &s);
    let (mut v, mut a) = (src.video, src.audio);
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let mut last = -1i32;
    let rep = amadeus_export::export(
        &s,
        &out,
        src.duration,
        v.as_mut().map(|b| b.as_mut() as &mut dyn amadeus_export::FrameSource),
        a.as_mut().map(|b| b.as_mut() as &mut dyn amadeus_export::AudioSource),
        &mut |p| {
            let pct = (p.fraction * 100.0) as i32;
            if pct / 10 != last / 10 {
                last = pct;
                eprintln!("  {pct}%");
            }
        },
        &cancel,
    )?;
    eprintln!("pronto: {rep:?}");
    Ok(())
}

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let open = std::env::args().nth(1).map(std::path::PathBuf::from);
    let pool = amadeus_media::MediaPool::shared();
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--export") {
        // headless render: amadeus [projeto.amadeus | --demo] --export saida.mp4 [--preset N]
        std::process::exit(match cli_export(&args, i, &pool) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("erro: {e:#}");
                1
            }
        });
    }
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
