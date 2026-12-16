//! Export panel + render queue. The compositor and the mixer are wrapped as
//! `FrameSource` / `AudioSource` over a frozen copy of the project, so the
//! user can keep editing while exports run in the background.

use std::path::PathBuf;
use std::sync::Arc;

use amadeus_core::model::Project;
use amadeus_export::{estimate_size, presets, Container, ExportSettings, JobSources, JobStatus, RateControl, RenderQueue, VideoCodec};
use amadeus_media::MediaPool;
use egui::RichText;

use crate::app::Shared;
use crate::theme;

pub struct CompSource {
    comp: amadeus_render::Compositor,
    project: Arc<Project>,
    seq: String,
    pool: Arc<MediaPool>,
    w: u32,
    h: u32,
}

impl amadeus_export::FrameSource for CompSource {
    fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }
    fn frame(&mut self, t: f64) -> Vec<u8> {
        if let Some(px) = amadeus_render::Compositor::passthrough(&self.project, &self.seq, t, self.w, self.h, &self.pool) {
            return px;
        }
        self.comp.render(&self.project, &self.seq, t, self.w, self.h, &self.pool).to_rgba8()
    }
}

pub struct MixSource {
    mixer: amadeus_audio::Mixer,
    project: Arc<Project>,
    seq: String,
    pool: Arc<MediaPool>,
}

impl amadeus_export::AudioSource for MixSource {
    fn render(&mut self, t0: f64, frames: usize, rate: u32) -> Vec<f32> {
        self.mixer.render(&self.project, &self.seq, t0, frames, rate, &self.pool)
    }
}

/// Build the sources for one export of `project`'s active sequence.
pub fn sources(project: &Project, pool: &Arc<MediaPool>, s: &ExportSettings) -> JobSources {
    let project = Arc::new(project.clone());
    let seq = project.active_sequence.clone();
    let duration = project.seq().duration();
    let video: Option<Box<dyn amadeus_export::FrameSource>> = if s.container.has_video() {
        Some(Box::new(CompSource { comp: amadeus_render::Compositor::new(), project: project.clone(), seq: seq.clone(), pool: pool.clone(), w: s.width, h: s.height }))
    } else {
        None
    };
    let audio: Option<Box<dyn amadeus_export::AudioSource>> =
        if s.container.has_audio() { Some(Box::new(MixSource { mixer: amadeus_audio::Mixer::new(), project, seq, pool: pool.clone() })) } else { None };
    JobSources { video, audio, duration }
}

/// Settings matching the sequence (size + fps), starting from a preset.
pub fn settings_for(project: &Project, preset: &ExportSettings, match_seq: bool) -> ExportSettings {
    let mut s = preset.clone();
    if match_seq {
        let q = project.seq();
        s.width = q.width;
        s.height = q.height;
        s.fps = q.fps;
    }
    s.sample_rate = project.seq().sample_rate;
    s
}

pub struct ExportState {
    pub queue: RenderQueue,
    preset: usize,
    settings: Option<ExportSettings>,
    match_seq: bool,
    only_inout: bool,
    folder: PathBuf,
    name: String,
}

impl ExportState {
    pub fn is_busy(&self) -> bool {
        self.queue.jobs().iter().any(|j| matches!(j.status, JobStatus::Running | JobStatus::Queued))
    }
}

impl Default for ExportState {
    fn default() -> Self {
        ExportState {
            queue: RenderQueue::new(),
            preset: 0,
            settings: None,
            match_seq: true,
            only_inout: false,
            folder: dirs_videos(),
            name: String::new(),
        }
    }
}

fn dirs_videos() -> PathBuf {
    std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("Videos")).filter(|p| p.exists()).unwrap_or_else(|| std::env::temp_dir())
}

fn human_bytes(b: u64) -> String {
    let f = b as f64;
    if f > 1e9 {
        format!("{:.2} GB", f / 1e9)
    } else if f > 1e6 {
        format!("{:.1} MB", f / 1e6)
    } else {
        format!("{:.0} KB", f / 1e3)
    }
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    let list = presets();
    let ex = &mut sh.export;
    if ex.name.is_empty() {
        ex.name = sh.doc.project.name.clone();
    }
    if ex.settings.is_none() {
        ex.settings = Some(settings_for(&sh.doc.project, &list[ex.preset.min(list.len() - 1)].1, ex.match_seq));
    }
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.heading("Exportar");
        egui::ComboBox::from_label("Predefinição").selected_text(&list[ex.preset.min(list.len() - 1)].0).width(260.0).show_ui(ui, |ui| {
            for (i, (name, _)) in list.iter().enumerate() {
                if ui.selectable_label(ex.preset == i, name).clicked() {
                    ex.preset = i;
                    // platform presets keep their size; generic ones follow the sequence
                    let vertical_or_fixed = name.contains("TikTok") || name.contains("Instagram") || name.contains("Twitter") || name.contains("1440") || name.contains("4K") || name.contains("GIF");
                    ex.match_seq = !vertical_or_fixed;
                    ex.settings = Some(settings_for(&sh.doc.project, &list[i].1, ex.match_seq));
                }
            }
        });
        let s = ex.settings.as_mut().unwrap();
        egui::Grid::new("export_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Formato");
            egui::ComboBox::from_id_salt("container").selected_text(s.container.label()).show_ui(ui, |ui| {
                for c in Container::ALL {
                    ui.selectable_value(&mut s.container, c, c.label());
                }
            });
            ui.end_row();
            if s.container.has_video() && !s.container.is_native() {
                ui.label("Codec de vídeo");
                egui::ComboBox::from_id_salt("vcodec").selected_text(s.video_codec.label()).show_ui(ui, |ui| {
                    for c in [VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1, VideoCodec::Prores, VideoCodec::Vp9] {
                        ui.selectable_value(&mut s.video_codec, c, c.label());
                    }
                });
                ui.end_row();
                ui.label("Aceleração por GPU");
                ui.checkbox(&mut s.hw, "NVENC quando disponível");
                ui.end_row();
                ui.label("Qualidade");
                ui.horizontal(|ui| {
                    let mut crf = matches!(s.rate, RateControl::Crf(_));
                    if ui.radio_value(&mut crf, true, "CRF").changed() || ui.radio_value(&mut crf, false, "Bitrate").changed() {
                        s.rate = if crf { RateControl::Crf(20.0) } else { RateControl::BitrateKbps(12000) };
                    }
                    match &mut s.rate {
                        RateControl::Crf(v) => {
                            ui.add(egui::Slider::new(v, 0.0..=51.0).step_by(1.0)).on_hover_text("Menor = mais qualidade, arquivo maior");
                        }
                        RateControl::BitrateKbps(b) => {
                            ui.add(egui::DragValue::new(b).range(100..=400_000).suffix(" kbps").speed(50.0));
                        }
                    }
                });
                ui.end_row();
            }
            if s.container.has_video() {
                ui.label("Resolução");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut s.width).range(16..=8192));
                    ui.label("×");
                    ui.add(egui::DragValue::new(&mut s.height).range(16..=8192));
                    for (l, w, h) in [("720p", 1280, 720), ("1080p", 1920, 1080), ("1440p", 2560, 1440), ("4K", 3840, 2160), ("8K", 7680, 4320)] {
                        if ui.small_button(l).clicked() {
                            s.width = w;
                            s.height = h;
                        }
                    }
                });
                ui.end_row();
                ui.label("Quadros/s");
                ui.add(egui::DragValue::new(&mut s.fps).range(1.0..=240.0).speed(0.1));
                ui.end_row();
            }
            if s.container.has_audio() {
                ui.label("Áudio");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut s.audio_bitrate_kbps).range(32..=512).suffix(" kbps"));
                    egui::ComboBox::from_id_salt("sr").selected_text(format!("{} Hz", s.sample_rate)).show_ui(ui, |ui| {
                        for r in [44100u32, 48000, 96000] {
                            ui.selectable_value(&mut s.sample_rate, r, format!("{r} Hz"));
                        }
                    });
                });
                ui.end_row();
            }
            ui.label("Intervalo");
            ui.checkbox(&mut ex.only_inout, "Só entre os pontos de entrada/saída");
            ui.end_row();
            ui.label("Pasta");
            ui.horizontal(|ui| {
                ui.label(ex.folder.display().to_string());
                if ui.button("…").clicked() {
                    if let Some(f) = rfd::FileDialog::new().pick_folder() {
                        ex.folder = f;
                    }
                }
            });
            ui.end_row();
            ui.label("Nome do arquivo");
            ui.text_edit_singleline(&mut ex.name);
            ui.end_row();
        });

        let seq = sh.doc.project.seq();
        let range = if ex.only_inout { Some((seq.in_point.unwrap_or(0.0), seq.out_point.unwrap_or_else(|| seq.duration()))) } else { None };
        s.range = range;
        let dur = seq.duration();
        let span = range.map(|r| r.1 - r.0).unwrap_or(dur);
        ui.label(RichText::new(format!("Duração {:.1} s · tamanho estimado {}", span, human_bytes(estimate_size(s, dur)))).color(theme::TEXT_DIM));

        let s_final = s.clone();
        let out = ex.folder.join(format!("{}.{}", sanitize(&ex.name), s_final.container.extension()));
        if ui.add_enabled(dur > 0.0, egui::Button::new(RichText::new("⬇ Adicionar à fila de renderização").strong())).clicked() {
            let src = sources(&sh.doc.project, &sh.pool, &s_final);
            let id = ex.queue.push(&ex.name, s_final, out.clone(), src);
            sh.st.status = format!("Exportação #{id} na fila → {}", out.display());
        }

        ui.separator();
        ui.label(RichText::new("Fila de renderização").strong());
        let jobs = ex.queue.jobs();
        if jobs.is_empty() {
            ui.label(RichText::new("Nada na fila").color(theme::TEXT_DIM));
        }
        let mut cancel = None;
        let mut any_running = false;
        for j in jobs.iter().rev() {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("#{} {}", j.id, j.name)).strong());
                    ui.label(RichText::new(j.output.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default()).small().color(theme::TEXT_DIM));
                });
                match &j.status {
                    JobStatus::Queued => {
                        ui.horizontal(|ui| {
                            ui.label("Na fila");
                            if ui.small_button("Cancelar").clicked() {
                                cancel = Some(j.id);
                            }
                        });
                    }
                    JobStatus::Running => {
                        any_running = true;
                        let eta = j.eta_secs.map(|e| format!(" · faltam {:.0} s", e)).unwrap_or_default();
                        ui.add(egui::ProgressBar::new(j.progress).text(format!("{:.0}% · {:.1} fps{eta}", j.progress * 100.0, j.fps)).animate(true));
                        ui.horizontal(|ui| {
                            if let Some(v) = &j.video_encoder {
                                ui.label(RichText::new(format!("vídeo: {v}")).small().color(theme::TEXT_DIM));
                            }
                            if ui.small_button("Cancelar").clicked() {
                                cancel = Some(j.id);
                            }
                        });
                    }
                    JobStatus::Done => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("✔ Pronto em {:.1} s ({:.0} fps)", j.elapsed_secs, j.fps)).color(egui::Color32::from_rgb(90, 200, 120)));
                            if ui.small_button("Mostrar na pasta").clicked() {
                                let _ = std::process::Command::new("explorer").arg("/select,").arg(&j.output).spawn();
                            }
                        });
                    }
                    JobStatus::Failed(e) => {
                        ui.label(RichText::new(format!("✖ Falhou: {e}")).color(theme::SELECT));
                    }
                    JobStatus::Cancelled => {
                        ui.label(RichText::new("Cancelado").color(theme::TEXT_DIM));
                    }
                }
            });
        }
        if let Some(id) = cancel {
            ex.queue.cancel(id);
        }
        if !jobs.is_empty() && ui.small_button("Limpar concluídos").clicked() {
            ex.queue.clear_finished();
        }
        if any_running || jobs.iter().any(|j| j.status == JobStatus::Queued) {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        }
    });
}

fn sanitize(name: &str) -> String {
    let s: String = name.chars().map(|c| if "\\/:*?\"<>|".contains(c) { '_' } else { c }).collect();
    if s.trim().is_empty() { "amadeus".into() } else { s }
}
