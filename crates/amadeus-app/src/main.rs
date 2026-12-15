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
mod templates;
mod templates_panel;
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

fn cli_ai(args: &[String], i: usize, pool: &std::sync::Arc<amadeus_media::MediaPool>) -> anyhow::Result<()> {
    let text = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--ai-run precisa do pedido"))?;
    let mut doc = amadeus_core::Document::default();
    for (k, a) in args.iter().enumerate() {
        if a == "--import" {
            if let Some(p) = args.get(k + 1) {
                let m = amadeus_media::probe(p)?;
                let t = doc.project.seq().duration();
                let id = doc.project.add_media(m);
                doc.project.insert_media(&id, t, None, amadeus_core::PlaceMode::Overwrite);
            }
        }
    }
    let plan = amadeus_ai::interpret(text, &doc.project, amadeus_ai::Interpreter::Rules);
    eprintln!("{}", plan.summary());
    if plan.steps.is_empty() {
        anyhow::bail!("nenhuma ação reconhecida");
    }
    let t0 = std::time::Instant::now();
    let ctx = amadeus_ai::JobCtx::new();
    let (set, warnings) = amadeus_ai::analyze_project(pool, &doc.project, plan.needs(), &[], &amadeus_ai::AnalyzeOptions::default(), &ctx)?;
    for w in &warnings {
        eprintln!("aviso: {w}");
    }
    eprintln!("análise: {:.1} s", t0.elapsed().as_secs_f64());
    let before = doc.project.seq().duration();
    let actions = plan.actions();
    let lines = doc.try_edit("Amadeus AI", |p| amadeus_ai::execute(p, &actions, &set))?;
    for l in lines {
        eprintln!("  {l}");
    }
    doc.project.seq().check().map_err(|e| anyhow::anyhow!("sequencia invalida: {e}"))?;
    eprintln!("duração {:.2} s -> {:.2} s; clipes: {}", before, doc.project.seq().duration(), doc.project.seq().all_clips().count());
    if let Some(out) = args.iter().position(|a| a == "--save").and_then(|k| args.get(k + 1)) {
        let p = doc.save_as(std::path::Path::new(out))?;
        eprintln!("salvo em {}", p.display());
    }
    Ok(())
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
    if let Some(i) = args.iter().position(|a| a == "--ai-run") {
        // headless AI: amadeus --import video.mp4 --ai-run "remova as pausas e adicione legendas" --save out.amadeus
        std::process::exit(match cli_ai(&args, i, &pool) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("erro: {e:#}");
                1
            }
        });
    }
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
