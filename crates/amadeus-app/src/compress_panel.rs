//! "Comprimir vídeo": HandBrake-style compression of whole files, without
//! touching the project. Each file becomes a tiny project (one clip) that
//! goes through the normal render queue, so it gets progress, ETA, cancel,
//! GPU encoding (NVENC) and the same tested encoder path as exports.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use amadeus_core::model::{MediaItem, Project};
use amadeus_export::{AudioCodec, Container, ExportSettings, JobStatus, Preset, RateControl, VideoCodec};
use amadeus_media::MediaPool;
use egui::{Color32, RichText};

use crate::app::Shared;
use crate::theme;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    /// constant quality (CRF/CQ); HandBrake's "RF"
    Quality,
    /// final file size in MB (bitrate computed from the duration)
    TargetSize,
}

#[derive(Clone, PartialEq, Debug)]
pub struct CompressSettings {
    pub codec: VideoCodec,
    pub gpu: bool,
    pub mode: Mode,
    pub rf: f32,
    pub target_mb: f32,
    /// max height (0 = keep)
    pub max_height: u32,
    /// 0 = keep
    pub fps: f64,
    pub speed: Preset,
    pub audio_kbps: u32,
    pub mono: bool,
}

impl Default for CompressSettings {
    fn default() -> Self {
        PRESETS[0].1()
    }
}

type PresetFn = fn() -> CompressSettings;

fn base() -> CompressSettings {
    CompressSettings { codec: VideoCodec::Hevc, gpu: true, mode: Mode::Quality, rf: 28.0, target_mb: 25.0, max_height: 0, fps: 0.0, speed: Preset::Medium, audio_kbps: 128, mono: false }
}

pub const PRESETS: &[(&str, PresetFn, &str)] = &[
    ("Equilibrado", || base(), "H.265, mesma resolução, qualidade boa — costuma reduzir 60–80%"),
    ("Leve 720p", || CompressSettings { rf: 29.0, max_height: 720, audio_kbps: 112, ..base() }, "720p H.265 — ótimo para guardar e mandar"),
    ("Muito leve 480p", || CompressSettings { rf: 31.0, max_height: 480, audio_kbps: 96, ..base() }, "480p — arquivos minúsculos"),
    ("Alta qualidade", || CompressSettings { rf: 23.0, speed: Preset::Slow, audio_kbps: 192, ..base() }, "Quase sem perda visível, ainda bem menor"),
    ("Discord (10 MB)", || CompressSettings { codec: VideoCodec::H264, mode: Mode::TargetSize, target_mb: 9.5, max_height: 720, audio_kbps: 96, ..base() }, "Cabe no limite grátis do Discord; H.264 toca em qualquer lugar"),
    ("WhatsApp (16 MB)", || CompressSettings { codec: VideoCodec::H264, mode: Mode::TargetSize, target_mb: 15.0, max_height: 720, fps: 30.0, audio_kbps: 96, ..base() }, "H.264 720p dentro do limite do WhatsApp"),
    ("AV1 máximo", || CompressSettings { codec: VideoCodec::Av1, rf: 36.0, audio_kbps: 112, ..base() }, "AV1: o menor arquivo com boa qualidade (players mais novos)"),
];

pub struct Item {
    pub media: MediaItem,
    pub size: u64,
    /// queue job id once added
    pub job: Option<u64>,
    pub output: Option<PathBuf>,
}

pub struct CompressState {
    pub items: Vec<Item>,
    pub s: CompressSettings,
    pub preset: usize,
    /// None = next to the original
    pub folder: Option<PathBuf>,
    pub suffix: String,
}

impl Default for CompressState {
    fn default() -> Self {
        CompressState { items: vec![], s: CompressSettings::default(), preset: 0, folder: None, suffix: "_comprimido".into() }
    }
}

impl CompressState {
    pub fn add_files(&mut self, paths: Vec<PathBuf>) -> Vec<String> {
        let mut errors = vec![];
        for p in paths {
            let ps = p.to_string_lossy().to_string();
            if self.items.iter().any(|i| i.media.path == ps) {
                continue;
            }
            match amadeus_media::probe(&ps) {
                Ok(m) if m.has_video => {
                    let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    self.items.push(Item { media: m, size, job: None, output: None });
                }
                Ok(_) => errors.push(format!("{}: não é um vídeo", p.display())),
                Err(e) => errors.push(format!("{}: {e}", p.display())),
            }
        }
        errors
    }
}

/// Output size for a source, keeping the aspect ratio and even dimensions.
fn out_size(m: &MediaItem, max_h: u32) -> (u32, u32) {
    let (w, h) = (m.width.max(2), m.height.max(2));
    let short = w.min(h);
    if max_h == 0 || short <= max_h {
        return (w & !1, h & !1);
    }
    let k = max_h as f64 / short as f64;
    let ev = |x: f64| ((x / 2.0).round() as u32 * 2).max(2);
    (ev(w as f64 * k), ev(h as f64 * k))
}

/// Encoder settings for one source.
pub fn settings_for(m: &MediaItem, c: &CompressSettings) -> ExportSettings {
    let (w, h) = out_size(m, c.max_height);
    let fps = if c.fps > 0.0 && c.fps < m.fps { c.fps } else if m.fps > 1.0 { m.fps } else { 30.0 };
    let dur = m.duration.max(0.1);
    let rate = match c.mode {
        Mode::Quality => RateControl::Crf(c.rf),
        Mode::TargetSize => {
            // keep 3% for the container, the rest split between audio and video
            let total_kbps = c.target_mb as f64 * 8.0 * 1024.0 * 0.97 / dur;
            let audio = if m.has_audio { c.audio_kbps as f64 } else { 0.0 };
            RateControl::BitrateKbps(((total_kbps - audio).max(80.0)) as u32)
        }
    };
    ExportSettings {
        container: Container::Mp4,
        video_codec: c.codec,
        hw: c.gpu,
        width: w,
        height: h,
        fps,
        rate,
        preset: c.speed,
        audio_codec: if m.has_audio { AudioCodec::Aac } else { AudioCodec::None },
        audio_bitrate_kbps: c.audio_kbps,
        sample_rate: if m.sample_rate > 0 { m.sample_rate.min(48000) } else { 48000 },
        channels: if c.mono { 1 } else { 2 },
        keyframe_secs: 4.0,
        ..ExportSettings::default()
    }
}

/// A one-clip project that plays the file as it is.
pub fn project_for(m: &MediaItem, s: &ExportSettings) -> Project {
    let mut p = Project::new(&m.name, s.width, s.height, s.fps);
    p.seq_mut().sample_rate = s.sample_rate;
    let id = p.add_media(m.clone());
    p.insert_media(&id, 0.0, None, amadeus_core::PlaceMode::Overwrite);
    // the sequence keeps the size we asked for (insert_media may adopt the clip's)
    let q = p.seq_mut();
    q.width = s.width;
    q.height = s.height;
    q.fps = s.fps;
    p
}

/// Rough size for constant-quality encodes (bits per pixel per frame by RF),
/// calibrated on 1080p anime/live footage with NVENC HEVC; H.264 is ~35% larger,
/// AV1 ~20% smaller. Shown as an estimate only.
pub fn estimate(m: &MediaItem, c: &CompressSettings) -> u64 {
    let s = settings_for(m, c);
    let dur = m.duration.max(0.0);
    let audio = if m.has_audio { c.audio_kbps as f64 * 1000.0 / 8.0 * dur } else { 0.0 };
    match c.mode {
        Mode::TargetSize => (c.target_mb as f64 * 1024.0 * 1024.0) as u64,
        Mode::Quality => {
            let bpp = 0.11 * (2f64).powf(-(c.rf as f64 - 20.0) / 6.0);
            let codec_k = match c.codec {
                VideoCodec::H264 => 1.35,
                VideoCodec::Av1 => 0.8,
                _ => 1.0,
            };
            let video = s.width as f64 * s.height as f64 * s.fps * dur * bpp * codec_k / 8.0;
            (video + audio) as u64
        }
    }
}

pub fn fmt_size(b: u64) -> String {
    let b = b as f64;
    if b >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB", b / 1024.0 / 1024.0 / 1024.0)
    } else if b >= 1024.0 * 1024.0 {
        format!("{:.1} MB", b / 1024.0 / 1024.0)
    } else {
        format!("{:.0} KB", b / 1024.0)
    }
}

fn output_path(st: &CompressState, m: &MediaItem) -> PathBuf {
    let src = Path::new(&m.path);
    let stem = src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "video".into());
    let dir = st.folder.clone().unwrap_or_else(|| src.parent().map(Path::to_path_buf).unwrap_or_default());
    let mut out = dir.join(format!("{stem}{}.mp4", st.suffix));
    let mut n = 2;
    while out.exists() || out == src {
        out = dir.join(format!("{stem}{} ({n}).mp4", st.suffix));
        n += 1;
    }
    out
}

/// Add every pending item to the render queue.
pub fn start(sh: &mut Shared) {
    let pool: Arc<MediaPool> = sh.pool.clone();
    let c = sh.compress.s.clone();
    let mut started = 0;
    for i in 0..sh.compress.items.len() {
        if sh.compress.items[i].job.is_some() {
            continue;
        }
        let m = sh.compress.items[i].media.clone();
        let s = settings_for(&m, &c);
        let project = project_for(&m, &s);
        let out = output_path(&sh.compress, &m);
        let src = crate::export_panel::sources(&project, &pool, &s);
        let id = sh.export.queue.push(&format!("Comprimir: {}", m.name), s, out.clone(), src);
        let it = &mut sh.compress.items[i];
        it.job = Some(id);
        it.output = Some(out);
        started += 1;
    }
    sh.status(format!("{started} vídeo(s) na fila de compressão"));
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("🗜 Comprimir vídeo").strong().size(16.0).color(theme::ACCENT));
        ui.label(RichText::new("deixa o arquivo leve, sem mexer no projeto").small().color(theme::TEXT_DIM));
    });
    ui.add_space(4.0);

    // ---- files
    let mut add: Vec<PathBuf> = vec![];
    ui.horizontal(|ui| {
        if ui.button(RichText::new("➕ Adicionar vídeos").strong()).clicked() {
            if let Some(f) = rfd::FileDialog::new().add_filter("Vídeo", amadeus_media::VIDEO_EXTS).pick_files() {
                add = f;
            }
        }
        let media: Vec<PathBuf> = sh.doc.project.media.values().filter(|m| m.has_video && !m.offline).map(|m| PathBuf::from(&m.path)).collect();
        if ui.add_enabled(!media.is_empty(), egui::Button::new("Vídeos do projeto")).on_hover_text("Adiciona os vídeos importados no projeto").clicked() {
            add = media;
        }
        if !sh.compress.items.is_empty() && ui.button("Limpar lista").clicked() {
            let live: Vec<Option<u64>> = sh.compress.items.iter().map(|i| i.job).filter(|j| matches!(job_status(sh, *j), Some(JobStatus::Running | JobStatus::Queued))).collect();
            sh.compress.items.retain(|i| i.job.is_some() && live.contains(&i.job));
        }
    });
    if !add.is_empty() {
        let errs = sh.compress.add_files(add);
        if !errs.is_empty() {
            sh.status(errs.join("; "));
        }
    }
    ui.label(RichText::new("Dica: arraste vídeos do Windows para esta aba.").small().color(theme::TEXT_DIM));

    // ---- presets
    ui.add_space(6.0);
    ui.label(RichText::new("Predefinição").strong());
    ui.horizontal_wrapped(|ui| {
        for (i, (name, f, tip)) in PRESETS.iter().enumerate() {
            let sel = sh.compress.preset == i && sh.compress.s == f();
            if ui.selectable_label(sel, *name).on_hover_text(*tip).clicked() {
                sh.compress.preset = i;
                sh.compress.s = f();
            }
        }
    });

    // ---- manual settings
    egui::CollapsingHeader::new("Ajustes (como no HandBrake)").default_open(true).show(ui, |ui| {
        let c = &mut sh.compress.s;
        egui::Grid::new("compress_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Codec");
            ui.horizontal(|ui| {
                for (v, l) in [(VideoCodec::H264, "H.264 (compatível)"), (VideoCodec::Hevc, "H.265 (menor)"), (VideoCodec::Av1, "AV1 (mínimo)")] {
                    ui.selectable_value(&mut c.codec, v, l);
                }
            });
            ui.end_row();
            ui.label("Placa de vídeo");
            ui.checkbox(&mut c.gpu, "Usar a GPU (NVENC) — muito mais rápido");
            ui.end_row();
            ui.label("Controle");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut c.mode, Mode::Quality, "Qualidade constante");
                ui.selectable_value(&mut c.mode, Mode::TargetSize, "Tamanho final");
            });
            ui.end_row();
            match c.mode {
                Mode::Quality => {
                    ui.label("Qualidade (RF)");
                    ui.add(egui::Slider::new(&mut c.rf, 14.0..=40.0).step_by(1.0).text("menor = melhor"));
                }
                Mode::TargetSize => {
                    ui.label("Tamanho (MB)");
                    ui.add(egui::DragValue::new(&mut c.target_mb).range(1.0..=100000.0).speed(0.5).suffix(" MB"));
                }
            }
            ui.end_row();
            ui.label("Resolução máx.");
            egui::ComboBox::from_id_salt("cmp_res").selected_text(if c.max_height == 0 { "Original".to_string() } else { format!("{}p", c.max_height) }).show_ui(ui, |ui| {
                for h in [0, 2160, 1440, 1080, 720, 540, 480, 360] {
                    ui.selectable_value(&mut c.max_height, h, if h == 0 { "Original".to_string() } else { format!("{h}p") });
                }
            });
            ui.end_row();
            ui.label("Quadros/s");
            egui::ComboBox::from_id_salt("cmp_fps").selected_text(if c.fps == 0.0 { "Original".to_string() } else { format!("{} fps", c.fps) }).show_ui(ui, |ui| {
                for f in [0.0, 60.0, 30.0, 25.0, 24.0] {
                    ui.selectable_value(&mut c.fps, f, if f == 0.0 { "Original".to_string() } else { format!("{f} fps") });
                }
            });
            ui.end_row();
            ui.label("Velocidade");
            egui::ComboBox::from_id_salt("cmp_speed").selected_text(speed_label(c.speed)).show_ui(ui, |ui| {
                for p in [Preset::Veryfast, Preset::Fast, Preset::Medium, Preset::Slow, Preset::Veryslow] {
                    ui.selectable_value(&mut c.speed, p, speed_label(p));
                }
            });
            ui.end_row();
            ui.label("Áudio");
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("cmp_ab").selected_text(format!("AAC {} kbps", c.audio_kbps)).show_ui(ui, |ui| {
                    for k in [64, 96, 112, 128, 160, 192, 256] {
                        ui.selectable_value(&mut c.audio_kbps, k, format!("AAC {k} kbps"));
                    }
                });
                ui.checkbox(&mut c.mono, "Mono");
            });
            ui.end_row();
            ui.label("Salvar em");
            ui.horizontal(|ui| {
                let label = sh.compress.folder.as_ref().map(|f| f.display().to_string()).unwrap_or_else(|| "mesma pasta do original".into());
                ui.label(RichText::new(label).small());
                if ui.small_button("Escolher…").clicked() {
                    if let Some(f) = rfd::FileDialog::new().pick_folder() {
                        sh.compress.folder = Some(f);
                    }
                }
                if sh.compress.folder.is_some() && ui.small_button("Original").clicked() {
                    sh.compress.folder = None;
                }
            });
            ui.end_row();
        });
    });

    // ---- list
    ui.add_space(6.0);
    let jobs = sh.export.queue.jobs();
    let mut remove = None;
    let mut total_in = 0u64;
    let mut total_est = 0u64;
    egui::ScrollArea::vertical().max_height((ui.available_height() - 50.0).max(80.0)).auto_shrink([false, true]).show(ui, |ui| {
        if sh.compress.items.is_empty() {
            ui.label(RichText::new("Nenhum vídeo na lista.").color(theme::TEXT_DIM));
        }
        for (i, it) in sh.compress.items.iter().enumerate() {
            let m = &it.media;
            let est = estimate(m, &sh.compress.s);
            total_in += it.size;
            let s = settings_for(m, &sh.compress.s);
            egui::Frame::new().fill(theme::BG_DARK).corner_radius(6.0).inner_margin(6.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&m.name).strong());
                    if it.job.is_none() && ui.small_button("✖").on_hover_text("Tirar da lista").clicked() {
                        remove = Some(i);
                    }
                });
                ui.label(RichText::new(format!("{}×{} · {:.0} fps · {} · {}  →  {}×{} {} ", m.width, m.height, m.fps, fmt_dur(m.duration), fmt_size(it.size), s.width, s.height, s.video_codec.label())).small().color(theme::TEXT_DIM));
                let job = it.job.and_then(|id| jobs.iter().find(|j| j.id == id));
                match job.map(|j| (&j.status, j)) {
                    None => {
                        total_est += est;
                        let pct = if it.size > 0 { 100.0 * (1.0 - est as f64 / it.size as f64) } else { 0.0 };
                        let tag = if sh.compress.s.mode == Mode::TargetSize { "" } else { "≈ " };
                        ui.label(RichText::new(format!("{tag}{}  ({:+.0}%)", fmt_size(est), -pct)).color(if pct > 0.0 { theme::OK } else { theme::WARN }));
                    }
                    Some((JobStatus::Queued, _)) => {
                        ui.label("Na fila…");
                    }
                    Some((JobStatus::Running, j)) => {
                        let eta = j.eta_secs.map(|e| format!(" · faltam {}", fmt_dur(e))).unwrap_or_default();
                        ui.add(egui::ProgressBar::new(j.progress).text(format!("{:.0}% · {:.0} fps{eta}", j.progress * 100.0, j.fps)).animate(true));
                    }
                    Some((JobStatus::Done, _)) => {
                        let out_size = it.output.as_ref().and_then(|o| std::fs::metadata(o).ok()).map(|m| m.len()).unwrap_or(0);
                        let pct = if it.size > 0 { 100.0 * (1.0 - out_size as f64 / it.size as f64) } else { 0.0 };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("✔ {} → {} (−{:.0}%)", fmt_size(it.size), fmt_size(out_size), pct)).strong().color(theme::OK));
                            if let Some(o) = &it.output {
                                if ui.small_button("Mostrar").clicked() {
                                    let _ = std::process::Command::new("explorer").arg(format!("/select,{}", o.display())).spawn();
                                }
                            }
                        });
                    }
                    Some((JobStatus::Failed(e), _)) => {
                        ui.label(RichText::new(format!("Falhou: {e}")).color(theme::DANGER));
                    }
                    Some((JobStatus::Cancelled, _)) => {
                        ui.label(RichText::new("Cancelado").color(theme::TEXT_DIM));
                    }
                }
            });
            ui.add_space(3.0);
        }
    });
    if let Some(i) = remove {
        sh.compress.items.remove(i);
    }

    // ---- footer
    let pending = sh.compress.items.iter().filter(|i| i.job.is_none()).count();
    let running: Vec<u64> = sh.compress.items.iter().filter_map(|i| i.job).filter(|id| jobs.iter().any(|j| j.id == *id && matches!(j.status, JobStatus::Running | JobStatus::Queued))).collect();
    ui.horizontal(|ui| {
        if pending > 0 && total_in > 0 {
            ui.label(RichText::new(format!("{} → ≈ {}", fmt_size(total_in), fmt_size(total_est))).small());
        }
        if ui.add_enabled(pending > 0, egui::Button::new(RichText::new(format!("🗜 Comprimir {pending} vídeo(s)")).strong().color(Color32::WHITE)).fill(theme::ACCENT).min_size(egui::vec2(160.0, 30.0))).clicked() {
            start(sh);
        }
        if !running.is_empty() && ui.add(egui::Button::new(RichText::new("⏹ Parar").color(Color32::WHITE)).fill(theme::DANGER)).clicked() {
            for id in &running {
                sh.export.queue.cancel(*id);
            }
        }
    });
    if !running.is_empty() {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(300));
    }
}

fn job_status(sh: &Shared, id: Option<u64>) -> Option<JobStatus> {
    let id = id?;
    sh.export.queue.jobs().into_iter().find(|j| j.id == id).map(|j| j.status)
}

fn speed_label(p: Preset) -> &'static str {
    match p {
        Preset::Ultrafast | Preset::Superfast | Preset::Veryfast => "Muito rápido (arquivo maior)",
        Preset::Faster | Preset::Fast => "Rápido",
        Preset::Medium => "Normal",
        Preset::Slow => "Lento (arquivo menor)",
        Preset::Slower | Preset::Veryslow => "Muito lento (o menor arquivo)",
    }
}

fn fmt_dur(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn media(w: u32, h: u32, dur: f64) -> MediaItem {
        MediaItem { width: w, height: h, fps: 23.976, duration: dur, has_video: true, has_audio: true, sample_rate: 48000, ..Default::default() }
    }

    #[test]
    fn sizes_keep_aspect_and_even() {
        assert_eq!(out_size(&media(1920, 1080, 1.0), 720), (1280, 720));
        assert_eq!(out_size(&media(1080, 1920, 1.0), 720), (720, 1280));
        assert_eq!(out_size(&media(1920, 1080, 1.0), 0), (1920, 1080));
        assert_eq!(out_size(&media(640, 360, 1.0), 720), (640, 360));
        let (w, h) = out_size(&media(1918, 1078, 1.0), 480);
        assert!(w % 2 == 0 && h % 2 == 0 && h == 480);
    }

    #[test]
    fn target_size_bitrate() {
        let m = media(1920, 1080, 100.0);
        let c = CompressSettings { mode: Mode::TargetSize, target_mb: 10.0, audio_kbps: 96, ..base() };
        let s = settings_for(&m, &c);
        match s.rate {
            RateControl::BitrateKbps(k) => {
                // 10 MB over 100 s = 794 kbps total after 3% margin, minus 96 audio
                assert!((690..=710).contains(&k), "{k}");
            }
            _ => panic!(),
        }
        assert_eq!(estimate(&m, &c), 10 * 1024 * 1024);
    }

    #[test]
    fn presets_are_distinct_and_project_matches() {
        let names: std::collections::BTreeSet<_> = PRESETS.iter().map(|p| p.0).collect();
        assert_eq!(names.len(), PRESETS.len());
        let m = media(1920, 1080, 60.0);
        let s = settings_for(&m, &PRESETS[1].1());
        let p = project_for(&m, &s);
        assert_eq!((p.seq().width, p.seq().height), (1280, 720));
        assert!((p.seq().duration() - 60.0).abs() < 0.05);
    }
}
