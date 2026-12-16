//! Amadeus Editor — free, open-source video editor.
//! Created by VenonSabio (Caio Nazareth). GPL-3.0-or-later.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod actions;
mod ai_panel;
mod app;
mod demo;
mod audio_bridge;
mod compress_panel;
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
    // assets/icon_256.png, drawn by tools/make_icon.py
    let img = image::load_from_memory(include_bytes!("../../../assets/icon_256.png")).map(|i| i.to_rgba8()).ok();
    match img {
        Some(i) => egui::IconData { width: i.width(), height: i.height(), rgba: i.into_raw() },
        None => egui::IconData::default(),
    }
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
    // effects the AI may use (it does not link the renderer itself)
    let _ = amadeus_ai::EFFECT_CATALOG.set(amadeus_render::registry().read().effects.values().map(|d| (d.id.clone(), d.label.clone(), d.category.clone())).collect());
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--compress") {
        // headless: same path as the Comprimir tab (one-clip project → render queue sources)
        let src = args.get(i + 1).cloned().unwrap_or_default();
        let out = std::path::PathBuf::from(args.iter().position(|a| a == "--out").and_then(|k| args.get(k + 1)).cloned().unwrap_or_else(|| "comprimido.mp4".into()));
        let preset = args.iter().position(|a| a == "--preset").and_then(|k| args.get(k + 1)).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
        let secs = args.iter().position(|a| a == "--seconds").and_then(|k| args.get(k + 1)).and_then(|x| x.parse::<f64>().ok());
        let m = amadeus_media::probe(&src).expect("probe");
        let c = (compress_panel::PRESETS[preset].1)();
        let mut s = compress_panel::settings_for(&m, &c);
        if let Some(d) = secs {
            s.range = Some((0.0, d));
        }
        let project = compress_panel::project_for(&m, &s);
        let mut js = export_panel::sources(&project, &pool, &s);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let t0 = std::time::Instant::now();
        let mut last = 0.0f32;
        let r = amadeus_export::export(&s, &out, js.duration, js.video.as_mut().map(|b| b.as_mut() as &mut dyn amadeus_export::FrameSource), js.audio.as_mut().map(|b| b.as_mut() as &mut dyn amadeus_export::AudioSource), &mut |p| {
            if p.fraction - last >= 0.1 {
                last = p.fraction;
                eprintln!("{:.0}%", p.fraction * 100.0);
            }
        }, &cancel);
        let insz = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
        let outsz = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        eprintln!("compress {:?}: {} -> {} ({:?}) em {:.1}s, est {}", r.as_ref().map(|_| "ok").map_err(|e| e.to_string()), compress_panel::fmt_size(insz), compress_panel::fmt_size(outsz), s.video_codec, t0.elapsed().as_secs_f64(), compress_panel::fmt_size(compress_panel::estimate(&m, &c)));
        return Ok(());
    }
    if let Some(i) = args.iter().position(|a| a == "--bench-decode") {
        // random-access decode timing on one file (preview scrubbing)
        let path = args.get(i + 1).cloned().unwrap_or_default();
        let m = amadeus_media::probe(&path).expect("probe");
        for hw in [true, false] {
            let pool = std::sync::Arc::new(amadeus_media::MediaPool::new(amadeus_media::PoolConfig { hw_decode: hw, ..Default::default() }));
            let mut times = vec![];
            for k in 0..12 {
                let t = (k as f64 * 97.3) % m.duration.max(1.0);
                let t0 = std::time::Instant::now();
                let ok = pool.video_frame(&m, t, Some((960, 540))).is_some();
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
                if !ok {
                    eprintln!("falhou em {t:.1}s");
                }
            }
            let seq_t0 = std::time::Instant::now();
            for k in 0..48 {
                pool.video_frame(&m, 300.0 + k as f64 / m.fps.max(1.0), Some((960, 540)));
            }
            let seq_ms = seq_t0.elapsed().as_secs_f64() * 1000.0 / 48.0;
            eprintln!("hw={hw}: seeks {:?} ms; sequencial {seq_ms:.1} ms/quadro", times.iter().map(|x| x.round() as i64).collect::<Vec<_>>());
        }
        return Ok(());
    }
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
