//! Main window: dockable panels, menus, shortcuts, command palette,
//! playback clock, autosave and crash recovery.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use amadeus_core::model::*;
use amadeus_core::Document;
use amadeus_media::MediaPool;
use amadeus_render::ParamDef;
use egui::RichText;
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};

use crate::media_panel::{self, ImportBatch, ImportMsg, KindFilter};
use crate::preview::{PreviewRenderer, RenderFn};
use crate::state::{EditorState, Tool};
use crate::thumbs::ThumbCache;
use crate::timeline::DragOp;
use crate::{actions, effects_panel, inspector, preview, theme, timeline};

pub const APP_NAME: &str = "Amadeus Editor";
pub const CREDITS: &str = "Criado por VenonSabio (Caio Nazareth)";

/// Unified effect schema (video registry + audio registry).
#[derive(Clone)]
pub struct EffectSchema {
    pub label: String,
    pub category: String,
    pub params: Vec<ParamDef>,
}

/// Everything panels need, borrowed mutably while the dock is drawn.
pub struct Shared {
    pub doc: Document,
    pub st: EditorState,
    pub pool: Arc<MediaPool>,
    pub drag: Option<DragOp>,
    pub thumbs: ThumbCache,
    pub fit_timeline: bool,
    pub import: Option<ImportBatch>,
    pub media_filter: KindFilter,
    pub media_grid: bool,
    pub preview: PreviewRenderer,
    pub fonts: Vec<String>,
    pub play_anchor: Option<(Instant, f64)>,
    pub status_at: Option<Instant>,
    pub effect_search: String,
    pub last_autosave: Instant,
    pub pending_close: bool,
    /// audio device + playback clock (None if the audio engine failed)
    pub player: Option<amadeus_audio::Player>,
    player_rev: u64,
    pub ai: crate::ai_panel::AiState,
    pub export: crate::export_panel::ExportState,
    pub templates: crate::templates_panel::TemplatesState,
    pub compress: crate::compress_panel::CompressState,
    /// screen area of the Compress tab (files dropped there go to its list)
    pub compress_rect: Option<egui::Rect>,
    /// commands asked by panels (run by the app after the dock)
    pub ui_cmds: Vec<&'static str>,
    pub focus_tab: Option<Tab>,
    pub open_recent: Option<PathBuf>,
}

/// Recently opened/saved projects (newest first).
pub fn recent_projects() -> Vec<PathBuf> {
    let f = amadeus_core::document::app_data_dir().join("recent.txt");
    std::fs::read_to_string(f).unwrap_or_default().lines().map(PathBuf::from).filter(|p| p.exists()).take(8).collect()
}

pub fn add_recent(path: &std::path::Path) {
    let mut v = recent_projects();
    v.retain(|p| p != path);
    v.insert(0, path.to_path_buf());
    let dir = amadeus_core::document::app_data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("recent.txt"), v.iter().take(8).map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n"));
}

impl Shared {
    pub fn status(&mut self, msg: String) {
        self.st.status = msg;
        self.status_at = Some(Instant::now());
    }

    pub fn seek(&mut self, t: f64) {
        self.st.playhead = t.max(0.0);
        if self.st.playing {
            self.play_anchor = Some((Instant::now(), self.st.playhead));
            if let Some(p) = &self.player {
                p.seek(self.st.playhead);
            }
        }
    }

    /// Hand the current project to the audio thread when it changed.
    pub fn sync_player(&mut self) {
        if let Some(p) = &self.player {
            if self.player_rev != self.doc.revision || self.player_rev == 0 {
                self.player_rev = self.doc.revision.max(1);
                p.set_project(Arc::new(self.doc.project.clone()), &self.doc.project.active_sequence);
            }
        }
    }

    pub fn set_rate(&mut self, rate: f64) {
        self.st.rate = rate;
        self.play_anchor = Some((Instant::now(), self.st.playhead));
        if let Some(p) = &self.player {
            p.set_rate(rate.clamp(-4.0, 4.0));
        }
    }

    pub fn toggle_play(&mut self) {
        self.st.playing = !self.st.playing;
        if self.st.playing {
            let dur = self.doc.project.seq().duration();
            if self.st.playhead >= dur - 1e-3 {
                self.st.playhead = 0.0;
            }
            self.play_anchor = Some((Instant::now(), self.st.playhead));
            self.sync_player();
            if let Some(p) = &self.player {
                p.set_rate(self.st.rate.clamp(-4.0, 4.0));
                p.play_from(self.st.playhead);
            }
        } else {
            self.play_anchor = None;
            self.st.rate = 1.0;
            if let Some(p) = &self.player {
                p.pause();
                p.set_rate(1.0);
            }
        }
    }

    /// Mutate the project as part of a continuous interaction (drag/typing).
    /// The undo step is committed when the mouse is released and no widget has focus.
    pub fn live_edit(&mut self, label: &str, f: impl FnOnce(&mut Project)) {
        self.doc.begin_interaction(label);
        f(&mut self.doc.project);
        self.doc.touch();
    }

    pub fn import_dialog(&mut self, folder: bool) {
        let paths: Vec<PathBuf> = if folder {
            rfd::FileDialog::new().set_title("Importar pasta").pick_folder().into_iter().collect()
        } else {
            rfd::FileDialog::new()
                .set_title("Importar mídia")
                .add_filter("Mídia", &[amadeus_media::VIDEO_EXTS, amadeus_media::AUDIO_EXTS, amadeus_media::IMAGE_EXTS, amadeus_media::SUBTITLE_EXTS, &["ttf", "otf", "cube"]].concat())
                .pick_files()
                .unwrap_or_default()
        };
        if !paths.is_empty() {
            self.import_paths(paths);
        }
    }

    pub fn import_paths(&mut self, paths: Vec<PathBuf>) {
        let (batch, extras) = media_panel::start_import(paths, self.st.media_folder.clone());
        if batch.total > 0 {
            self.import = Some(batch);
        }
        for e in extras {
            let s = e.to_string_lossy().to_string();
            match amadeus_media::classify_path(&s) {
                amadeus_media::FileClass::Font => {
                    self.register_font(&s);
                    self.doc.edit("Importar fonte", |p| {
                        if !p.fonts.contains(&s) {
                            p.fonts.push(s.clone())
                        }
                    });
                }
                amadeus_media::FileClass::Lut => {
                    self.doc.edit("Importar LUT", |p| {
                        if !p.luts.contains(&s) {
                            p.luts.push(s.clone())
                        }
                    });
                    self.status(format!("LUT importada: {}", e.display()));
                }
                amadeus_media::FileClass::Project => {
                    self.open_project(&e);
                }
                amadeus_media::FileClass::Subtitle => {
                    crate::subtitles_io::import_subtitles(self, &e);
                }
                _ => {}
            }
        }
    }

    fn poll_import(&mut self) {
        let Some(b) = &mut self.import else { return };
        while let Ok(m) = b.rx.try_recv() {
            b.done += 1;
            match m {
                ImportMsg::Item(mut it) => {
                    it.folder = b.folder.clone();
                    b.items.push(it);
                }
                ImportMsg::Error(e) => b.errors.push(e),
            }
        }
        if b.done >= b.total {
            let b = self.import.take().unwrap();
            let n = b.items.len();
            let items = b.items;
            self.doc.edit("Importar mídia", |p| {
                for it in items {
                    // skip duplicates of the same path
                    if !p.media.values().any(|m| m.path == it.path) {
                        p.add_media(it);
                    }
                }
            });
            if b.errors.is_empty() {
                self.status(format!("{n} arquivo(s) importado(s)"));
            } else {
                log::warn!("import errors: {:?}", b.errors);
                self.status(format!("{n} importado(s), {} com erro: {}", b.errors.len(), b.errors[0]));
            }
        }
    }

    pub fn open_project(&mut self, path: &std::path::Path) {
        match Document::load(path) {
            Ok(d) => {
                let missing = d.project.media.values().filter(|m| m.offline).count();
                self.doc = d;
                self.st = EditorState::default();
                self.pool.clear_frames();
                for f in self.doc.project.fonts.clone() {
                    self.register_font(&f);
                }
                add_recent(path);
                self.status(if missing > 0 { format!("Projeto aberto — {missing} mídia(s) offline: use Arquivo → Reconectar") } else { "Projeto aberto".into() });
            }
            Err(e) => self.status(format!("Erro ao abrir: {e}")),
        }
    }

    pub fn save(&mut self, save_as: bool) {
        if save_as || self.doc.path.is_none() {
            let name = format!("{}.amadeus", self.doc.project.name);
            if let Some(p) = rfd::FileDialog::new().set_title("Salvar projeto").set_file_name(name).add_filter("Projeto Amadeus", &["amadeus"]).save_file() {
                match self.doc.save_as(&p) {
                    Ok(p) => {
                        add_recent(&p);
                        self.status(format!("Salvo em {}", p.display()))
                    }
                    Err(e) => self.status(format!("Erro ao salvar: {e}")),
                }
            }
        } else {
            match self.doc.save() {
                Ok(_) => self.status("Projeto salvo".into()),
                Err(e) => self.status(format!("Erro ao salvar: {e}")),
            }
        }
    }

    // ---------------------------------------------------------------- registries

    pub fn effect_schema(&self, id: &str) -> Option<EffectSchema> {
        if let Some(d) = amadeus_render::effect_def(id) {
            return Some(EffectSchema { label: d.label, category: d.category, params: d.params });
        }
        crate::audio_bridge::audio_schema(id)
    }

    pub fn all_effect_schemas(&self) -> Vec<(String, EffectSchema)> {
        let mut v: Vec<(String, EffectSchema)> = amadeus_render::registry()
            .read()
            .effects
            .values()
            .map(|d| (d.id.clone(), EffectSchema { label: d.label.clone(), category: d.category.clone(), params: d.params.clone() }))
            .collect();
        v.extend(crate::audio_bridge::all_audio_schemas());
        v
    }

    pub fn new_effect(&self, id: &str) -> Option<Effect> {
        amadeus_render::new_effect(id).or_else(|| crate::audio_bridge::new_audio_effect(id))
    }

    pub fn transition_list(&self) -> Vec<(String, String, String)> {
        amadeus_render::registry().read().transitions.values().map(|d| (d.id.clone(), d.label.clone(), d.category.clone())).collect()
    }

    pub fn builtin_presets(&self) -> Vec<(String, Vec<Effect>)> {
        crate::render_bridge::builtin_presets()
    }

    pub fn font_families(&mut self) -> Vec<String> {
        if self.fonts.is_empty() {
            self.fonts = crate::render_bridge::system_fonts();
        }
        self.fonts.clone()
    }

    pub fn register_font(&mut self, path: &str) {
        match crate::render_bridge::register_font(path) {
            Ok(fam) => {
                if !self.fonts.contains(&fam) {
                    self.fonts.push(fam.clone());
                    self.fonts.sort();
                }
                self.status(format!("Fonte importada: {fam}"));
            }
            Err(e) => self.status(format!("Fonte inválida: {e}")),
        }
    }
}

// -------------------------------------------------------------------- tabs

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tab {
    Media,
    Effects,
    Preview,
    Timeline,
    Inspector,
    History,
    Mixer,
    Ai,
    Export,
    Templates,
    Compress,
}

impl Tab {
    fn title(self) -> &'static str {
        match self {
            Tab::Media => "🎞 Mídia",
            Tab::Effects => "✨ Efeitos",
            Tab::Preview => "▶ Preview",
            Tab::Timeline => "☰ Timeline",
            Tab::Inspector => "🔧 Inspector",
            Tab::History => "🕘 Histórico",
            Tab::Mixer => "🎚 Mixer",
            Tab::Ai => "◆ Amadeus AI",
            Tab::Export => "⬆ Exportar",
            Tab::Templates => "▦ Templates",
            Tab::Compress => "🗜 Comprimir",
        }
    }
}

struct Viewer<'a> {
    sh: &'a mut Shared,
}

impl TabViewer for Viewer<'_> {
    type Tab = Tab;
    fn title(&mut self, tab: &mut Tab) -> egui::WidgetText {
        tab.title().into()
    }
    fn id(&mut self, tab: &mut Tab) -> egui::Id {
        egui::Id::new(("tab", *tab as u8))
    }
    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Tab) {
        match tab {
            Tab::Media => media_panel::show(ui, self.sh),
            Tab::Effects => {
                let mut q = std::mem::take(&mut self.sh.effect_search);
                effects_panel::show(ui, self.sh, &mut q);
                self.sh.effect_search = q;
            }
            Tab::Preview => preview::show(ui, self.sh),
            Tab::Timeline => timeline::show(ui, self.sh),
            Tab::Inspector => inspector::show(ui, self.sh),
            Tab::History => history(ui, self.sh),
            Tab::Mixer => crate::mixer_panel::show(ui, self.sh),
            Tab::Ai => crate::ai_panel::show(ui, self.sh),
            Tab::Export => crate::export_panel::show(ui, self.sh),
            Tab::Templates => crate::templates_panel::show(ui, self.sh),
            Tab::Compress => {
                self.sh.compress_rect = Some(ui.max_rect());
                crate::compress_panel::show(ui, self.sh)
            }
        }
    }
    fn is_closeable(&self, _tab: &Tab) -> bool {
        true
    }
}

fn history(ui: &mut egui::Ui, sh: &mut Shared) {
    let h = sh.doc.history();
    ui.label(format!("{} passos (máx. {})", h.len(), sh.doc.max_undo));
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        let n = h.len();
        for (i, l) in h.iter().enumerate().rev() {
            if ui.selectable_label(i + 1 == n, format!("{}. {l}", i + 1)).on_hover_text("Clique para voltar até este passo").clicked() {
                for _ in 0..(n - 1 - i) {
                    sh.doc.undo();
                }
            }
        }
        if let Some(r) = sh.doc.redo_label() {
            ui.label(RichText::new(format!("(refazer: {r})")).color(theme::TEXT_DIM));
        }
    });
}

pub fn default_layout() -> DockState<Tab> {
    let mut dock = DockState::new(vec![Tab::Preview]);
    let tree = dock.main_surface_mut();
    let [top, bottom] = tree.split_below(NodeIndex::root(), 0.56, vec![Tab::Timeline]);
    // old node keeps `fraction` of the area: Media | Preview | Inspector
    let [preview, _media] = tree.split_left(top, 0.20, vec![Tab::Media, Tab::Effects, Tab::Templates]);
    let _ = tree.split_right(preview, 0.74, vec![Tab::Inspector, Tab::Ai, Tab::Export, Tab::Compress, Tab::Mixer, Tab::History]);
    let _ = bottom;
    dock
}

// -------------------------------------------------------------------- commands

pub struct Command {
    pub name: &'static str,
    pub keys: &'static str,
    pub run: fn(&mut AmadeusApp),
}

pub fn commands() -> Vec<Command> {
    vec![
        Command { name: "Novo projeto", keys: "Ctrl+N", run: |a| a.ask(Confirm::NewProject) },
        Command { name: "Abrir projeto", keys: "Ctrl+O", run: |a| a.ask(Confirm::Open) },
        Command { name: "Salvar", keys: "Ctrl+S", run: |a| a.sh.save(false) },
        Command { name: "Salvar como", keys: "Ctrl+Shift+S", run: |a| a.sh.save(true) },
        Command { name: "Importar mídia", keys: "Ctrl+I", run: |a| a.sh.import_dialog(false) },
        Command { name: "Importar pasta", keys: "", run: |a| a.sh.import_dialog(true) },
        Command { name: "Desfazer", keys: "Ctrl+Z", run: |a| { a.sh.doc.undo(); } },
        Command { name: "Refazer", keys: "Ctrl+Y", run: |a| { a.sh.doc.redo(); } },
        Command { name: "Dividir no playhead", keys: "S", run: |a| actions::split_at_playhead(&mut a.sh) },
        Command { name: "Excluir", keys: "Del", run: |a| actions::delete_selection(&mut a.sh, false) },
        Command { name: "Excluir com ripple", keys: "Shift+Del", run: |a| actions::delete_selection(&mut a.sh, true) },
        Command { name: "Copiar", keys: "Ctrl+C", run: |a| actions::copy(&mut a.sh) },
        Command { name: "Recortar", keys: "Ctrl+X", run: |a| actions::cut(&mut a.sh) },
        Command { name: "Colar", keys: "Ctrl+V", run: |a| actions::paste(&mut a.sh) },
        Command { name: "Duplicar", keys: "Ctrl+D", run: |a| actions::duplicate(&mut a.sh) },
        Command { name: "Selecionar tudo", keys: "Ctrl+A", run: |a| actions::select_all(&mut a.sh) },
        Command { name: "Agrupar", keys: "Ctrl+G", run: |a| actions::group(&mut a.sh, true) },
        Command { name: "Desagrupar", keys: "Ctrl+Shift+G", run: |a| actions::group(&mut a.sh, false) },
        Command { name: "Aninhar seleção", keys: "", run: |a| actions::nest(&mut a.sh) },
        Command { name: "Reverter clipe", keys: "", run: |a| actions::reverse(&mut a.sh) },
        Command { name: "Congelar quadro", keys: "", run: |a| actions::freeze(&mut a.sh, 2.0) },
        Command { name: "Velocidade 2x", keys: "", run: |a| actions::set_speed(&mut a.sh, 2.0) },
        Command { name: "Câmera lenta 50%", keys: "", run: |a| actions::set_speed(&mut a.sh, 0.5) },
        Command { name: "Fade in/out (0,5 s)", keys: "", run: |a| actions::fade_selected(&mut a.sh, 0.5) },
        Command { name: "Adicionar título", keys: "T", run: |a| actions::add_text(&mut a.sh, "Título") },
        Command { name: "Adicionar cor sólida", keys: "", run: |a| actions::add_solid(&mut a.sh, [0.1, 0.1, 0.12, 1.0]) },
        Command { name: "Adicionar camada de ajuste", keys: "", run: |a| actions::add_adjustment(&mut a.sh) },
        Command { name: "Adicionar marcador", keys: "M", run: |a| actions::add_marker(&mut a.sh) },
        Command { name: "Marcar entrada", keys: "I", run: |a| actions::set_in(&mut a.sh) },
        Command { name: "Marcar saída", keys: "O", run: |a| actions::set_out(&mut a.sh) },
        Command { name: "Limpar entrada/saída", keys: "Alt+X", run: |a| actions::clear_in_out(&mut a.sh) },
        Command { name: "Reproduzir/pausar", keys: "Espaço", run: |a| a.sh.toggle_play() },
        Command { name: "Ir para o início", keys: "Home", run: |a| a.sh.seek(0.0) },
        Command { name: "Ponto de edição anterior", keys: "↑", run: |a| actions::jump_edit(&mut a.sh, false) },
        Command { name: "Próximo ponto de edição", keys: "↓", run: |a| actions::jump_edit(&mut a.sh, true) },
        Command { name: "Ferramenta seleção", keys: "V", run: |a| a.sh.st.tool = Tool::Select },
        Command { name: "Ferramenta lâmina", keys: "C", run: |a| a.sh.st.tool = Tool::Blade },
        Command { name: "Ferramenta ripple", keys: "B", run: |a| a.sh.st.tool = Tool::Ripple },
        Command { name: "Ferramenta rolagem", keys: "N", run: |a| a.sh.st.tool = Tool::Roll },
        Command { name: "Ferramenta slip", keys: "Y", run: |a| a.sh.st.tool = Tool::Slip },
        Command { name: "Ferramenta slide", keys: "U", run: |a| a.sh.st.tool = Tool::Slide },
        Command { name: "Ajustar timeline à janela", keys: "Shift+Z", run: |a| a.sh.fit_timeline = true },
        Command { name: "Restaurar layout", keys: "", run: |a| a.dock = default_layout() },
        Command { name: "Nova sequência", keys: "", run: |a| a.new_sequence() },
        Command { name: "Reconectar mídia (pasta)", keys: "", run: |a| a.relink_folder() },
        Command { name: "Consolidar mídia", keys: "", run: |a| a.consolidate() },
        Command { name: "Sobre o Amadeus Editor", keys: "F1", run: |a| a.show_about = true },
        Command { name: "Comprimir vídeo", keys: "", run: |a| a.sh.focus_tab = Some(Tab::Compress) },
        Command { name: "Amadeus AI", keys: "", run: |a| a.sh.focus_tab = Some(Tab::Ai) },
        Command { name: "Exportar vídeo", keys: "Ctrl+E", run: |a| a.sh.focus_tab = Some(Tab::Export) },
        Command { name: "Projeto de exemplo", keys: "", run: |a| {
            a.sh.doc = Document::new(crate::demo::demo_project());
            a.sh.st = EditorState::default();
            a.sh.fit_timeline = true;
        } },
    ]
}

// -------------------------------------------------------------------- app

pub struct AmadeusApp {
    pub sh: Shared,
    pub dock: DockState<Tab>,
    pub show_about: bool,
    recoveries: Vec<amadeus_core::document::Recovery>,
    ui_scale: f32,
    /// `--snapshot <png>`: save the window once the preview settles, then exit
    snapshot: Option<(PathBuf, u32, Arc<std::sync::atomic::AtomicBool>)>,
    /// question shown before leaving the app or the project
    confirm: Option<Confirm>,
    allow_close: bool,
    /// `--bench`: scroll/zoom/scrub the timeline for N frames and print frame times
    bench: Option<(u32, Vec<f64>)>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Confirm {
    Quit,
    NewProject,
    Open,
}

impl AmadeusApp {
    pub fn new(cc: &eframe::CreationContext<'_>, pool: Arc<MediaPool>, render: Option<RenderFn>, open: Option<PathBuf>) -> AmadeusApp {
        let ui_scale = 1.0;
        theme::apply(&cc.egui_ctx, ui_scale);
        theme::install_fonts(&cc.egui_ctx);
        let sh = Shared {
            doc: Document::default(),
            st: EditorState::default(),
            thumbs: ThumbCache::new(pool.clone()),
            pool,
            drag: None,
            fit_timeline: false,
            import: None,
            media_filter: KindFilter::All,
            media_grid: true,
            preview: PreviewRenderer::new(render),
            fonts: vec![],
            play_anchor: None,
            status_at: None,
            effect_search: String::new(),
            last_autosave: Instant::now(),
            pending_close: false,
            player: None,
            player_rev: 0,
            ai: Default::default(),
            export: Default::default(),
            templates: Default::default(),
            compress: Default::default(),
            compress_rect: None,
            ui_cmds: vec![],
            focus_tab: None,
            open_recent: None,
        };
        let mut app = AmadeusApp { sh, dock: default_layout(), show_about: false, recoveries: amadeus_core::Document::pending_recoveries(), ui_scale, snapshot: None, confirm: None, allow_close: false, bench: std::env::args().any(|a| a == "--bench").then(|| (0, vec![])) };
        let args: Vec<String> = std::env::args().collect();
        let arg_after = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
        if let Some(p) = arg_after("--snapshot") {
            app.snapshot = Some((PathBuf::from(p), 0, Arc::new(Default::default())));
            app.recoveries.clear();
        }
        // audio output (silent clock in snapshot mode or when no device exists)
        app.sh.player = if app.snapshot.is_some() {
            amadeus_audio::Player::new_silent(app.sh.pool.clone()).ok()
        } else {
            amadeus_audio::Player::new(app.sh.pool.clone())
                .or_else(|e| {
                    log::warn!("audio device unavailable: {e}");
                    amadeus_audio::Player::new_silent(app.sh.pool.clone())
                })
                .ok()
        };
        if let Some(name) = arg_after("--tab") {
            let tab = match name.as_str() {
                "ai" => Some(Tab::Ai),
                "mixer" => Some(Tab::Mixer),
                "export" => Some(Tab::Export),
                "templates" => Some(Tab::Templates),
                "compress" => Some(Tab::Compress),
                "effects" => Some(Tab::Effects),
                "history" => Some(Tab::History),
                _ => None,
            };
            if let Some(path) = tab.and_then(|t| app.dock.find_tab(&t)) {
                let _ = app.dock.set_active_tab(path);
            }
        }
        // --import <file>: probe + put on the timeline (used for scripted checks)
        for (i, a) in args.iter().enumerate() {
            if a == "--import" {
                if let Some(path) = args.get(i + 1) {
                    match amadeus_media::probe(path) {
                        Ok(m) => {
                            let t = app.sh.doc.project.seq().duration();
                            app.sh.doc.edit("Importar", |p| {
                                let id = p.add_media(m);
                                p.insert_media(&id, t, None, amadeus_core::PlaceMode::Overwrite);
                            });
                            app.sh.fit_timeline = true;
                        }
                        Err(e) => eprintln!("import {path}: {e}"),
                    }
                }
            }
        }
        if let Some(text) = arg_after("--ask") {
            app.sh.ai.prefill(&text);
        }
        if args.iter().any(|a| a == "--demo") {
            app.sh.doc = Document::default();
            app.sh.doc.project = crate::demo::demo_project();
            app.sh.st.playhead = arg_after("--at").and_then(|s| s.parse().ok()).unwrap_or(1.8);
            app.sh.fit_timeline = true;
            if let Some(c) = app.sh.doc.project.seq().all_clips().find(|(_, c)| c.kind == ClipKind::Text).map(|(_, c)| c.id.clone()) {
                if args.iter().any(|a| a == "--select") {
                    app.sh.st.selection.insert(c);
                }
            }
        } else if let Some(p) = open.filter(|p| p.extension().map(|e| e == "amadeus").unwrap_or(false)) {
            app.sh.open_project(&p);
        }
        if let Some(t) = arg_after("--at").and_then(|s| s.parse::<f64>().ok()) {
            app.sh.st.playhead = t;
        }
        if std::env::args().any(|a| a == "--ask-quit") {
            // test hook: show the leave dialog as if the window was closed
            app.sh.doc.dirty = true;
            app.confirm = Some(Confirm::Quit);
        }
        app
    }

    fn snapshot_tick(&mut self, ctx: &egui::Context) {
        let Some((path, frames, done)) = &mut self.snapshot else { return };
        *frames += 1;
        ctx.request_repaint();
        if done.load(std::sync::atomic::Ordering::SeqCst) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        // shoot once the preview shows the requested frame (or after ~400 frames)
        let settled = self.sh.preview.texture.is_some() && self.sh.preview.is_current();
        if *frames < 100_000 && (*frames >= 400 || (*frames > 60 && settled)) {
            *frames = 100_000;
            let path = path.clone();
            let done = done.clone();
            ctx.request_screenshot(move |img| {
                let [w, h] = img.size();
                let bytes: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
                match image::save_buffer(&path, &bytes, w as u32, h as u32, image::ColorType::Rgba8) {
                    Ok(_) => eprintln!("snapshot saved {w}x{h} -> {}", path.display()),
                    Err(e) => eprintln!("snapshot failed: {e}"),
                }
                done.store(true, std::sync::atomic::Ordering::SeqCst);
            });
        }
    }

    /// Ask before leaving the app or the current project.
    fn ask(&mut self, what: Confirm) {
        let empty = !self.sh.doc.dirty && self.sh.doc.project.seq().tracks.iter().all(|t| t.clips.is_empty());
        if what != Confirm::Quit && empty {
            self.proceed(what);
        } else {
            self.confirm = Some(what);
        }
    }

    fn proceed(&mut self, what: Confirm) {
        match what {
            Confirm::Quit => self.allow_close = true,
            Confirm::NewProject => self.new_project(),
            Confirm::Open => self.open_dialog(),
        }
    }

    fn confirm_dialog(&mut self, ctx: &egui::Context) {
        let Some(what) = self.confirm else { return };
        let dirty = self.sh.doc.dirty;
        let (title, verb) = match what {
            Confirm::Quit => ("Sair do Amadeus Editor?", "Sair"),
            Confirm::NewProject => ("Fechar este projeto e criar um novo?", "Criar novo"),
            Confirm::Open => ("Fechar este projeto e abrir outro?", "Abrir outro"),
        };
        let mut choice: Option<u8> = None; // 0 cancel, 1 discard, 2 save
        let busy_ai = self.sh.ai.is_busy();
        let busy_export = self.sh.export.is_busy();
        egui::Modal::new(egui::Id::new("confirm_leave")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.label(RichText::new(title).strong().size(17.0));
            ui.add_space(6.0);
            if dirty {
                ui.label(RichText::new(format!("\"{}\" tem alterações que não foram salvas.", self.sh.doc.project.name)).color(theme::WARN));
            } else {
                ui.label(RichText::new("Todas as alterações estão salvas.").color(theme::TEXT_DIM));
            }
            if busy_ai {
                ui.label(RichText::new("A Amadeus AI ainda está trabalhando — o trabalho será cancelado.").color(theme::WARN));
            }
            if busy_export && what == Confirm::Quit {
                ui.label(RichText::new("Há uma exportação em andamento — ela será interrompida.").color(theme::WARN));
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if dirty && ui.button(RichText::new(format!("💾 Salvar e {}", verb.to_lowercase())).strong()).clicked() {
                    choice = Some(2);
                }
                let discard = if dirty { format!("{verb} sem salvar") } else { verb.to_string() };
                let b = egui::Button::new(RichText::new(discard).color(egui::Color32::WHITE)).fill(if dirty { theme::DANGER } else { theme::ACCENT });
                if ui.add(b).clicked() {
                    choice = Some(1);
                }
                if ui.button("Cancelar").clicked() {
                    choice = Some(0);
                }
            });
        });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            choice = Some(0);
        }
        match choice {
            Some(0) => self.confirm = None,
            Some(1) => {
                self.confirm = None;
                self.proceed(what);
            }
            Some(2) => {
                self.sh.save(false);
                self.confirm = None;
                if !self.sh.doc.dirty {
                    self.proceed(what);
                }
            }
            _ => {}
        }
        if self.allow_close {
            self.sh.ai.cancel_all();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn new_project(&mut self) {
        self.sh.doc = Document::default();
        self.sh.st = EditorState::default();
        self.sh.status("Novo projeto".into());
    }

    fn open_dialog(&mut self) {
        if let Some(p) = rfd::FileDialog::new().add_filter("Projeto Amadeus", &["amadeus"]).pick_file() {
            self.sh.open_project(&p);
        }
    }

    fn new_sequence(&mut self) {
        let (w, h, fps) = {
            let s = self.sh.doc.project.seq();
            (s.width, s.height, s.fps)
        };
        let n = self.sh.doc.project.sequences.len() + 1;
        self.sh.doc.edit("Nova sequência", |p| {
            let s = Sequence::new(&format!("Sequência {n}"), w, h, fps, 3, 3);
            p.active_sequence = s.id.clone();
            p.sequences.push(s);
        });
    }

    fn relink_folder(&mut self) {
        if let Some(f) = rfd::FileDialog::new().set_title("Pasta onde procurar a mídia offline").pick_folder() {
            let n = self.sh.doc.relink_folder(&f);
            self.sh.pool.clear_frames();
            self.sh.status(format!("{n} arquivo(s) reconectado(s)"));
        }
    }

    fn consolidate(&mut self) {
        if let Some(f) = rfd::FileDialog::new().set_title("Copiar toda a mídia para…").pick_folder() {
            match self.sh.doc.consolidate(&f) {
                Ok(n) => self.sh.status(format!("{n} arquivo(s) consolidados em {}", f.display())),
                Err(e) => self.sh.status(format!("Erro: {e}")),
            }
        }
    }

    fn run_command(&mut self, name: &str) {
        if let Some(c) = commands().into_iter().find(|c| c.name == name) {
            (c.run)(self);
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        use egui::{Key, Modifiers};
        let mut run: Vec<&'static str> = vec![];
        ctx.input_mut(|i| {
            let ctrl = Modifiers::COMMAND;
            let cs = Modifiers::COMMAND | Modifiers::SHIFT;
            let table: &[(Modifiers, Key, &'static str)] = &[
                (ctrl, Key::N, "Novo projeto"),
                (ctrl, Key::E, "Exportar vídeo"),
                (ctrl, Key::O, "Abrir projeto"),
                (cs, Key::S, "Salvar como"),
                (ctrl, Key::S, "Salvar"),
                (ctrl, Key::I, "Importar mídia"),
                (cs, Key::Z, "Refazer"),
                (ctrl, Key::Z, "Desfazer"),
                (ctrl, Key::Y, "Refazer"),
                (ctrl, Key::C, "Copiar"),
                (ctrl, Key::X, "Recortar"),
                (ctrl, Key::V, "Colar"),
                (ctrl, Key::D, "Duplicar"),
                (ctrl, Key::A, "Selecionar tudo"),
                (cs, Key::G, "Desagrupar"),
                (ctrl, Key::G, "Agrupar"),
                (Modifiers::SHIFT, Key::Delete, "Excluir com ripple"),
                (Modifiers::NONE, Key::Delete, "Excluir"),
                (Modifiers::NONE, Key::Backspace, "Excluir"),
                (Modifiers::NONE, Key::S, "Dividir no playhead"),
                (Modifiers::NONE, Key::Space, "Reproduzir/pausar"),
                (Modifiers::NONE, Key::Home, "Ir para o início"),
                (Modifiers::NONE, Key::M, "Adicionar marcador"),
                (Modifiers::NONE, Key::I, "Marcar entrada"),
                (Modifiers::NONE, Key::O, "Marcar saída"),
                (Modifiers::ALT, Key::X, "Limpar entrada/saída"),
                (Modifiers::NONE, Key::T, "Adicionar título"),
                (Modifiers::NONE, Key::V, "Ferramenta seleção"),
                (Modifiers::NONE, Key::C, "Ferramenta lâmina"),
                (Modifiers::NONE, Key::B, "Ferramenta ripple"),
                (Modifiers::NONE, Key::N, "Ferramenta rolagem"),
                (Modifiers::NONE, Key::Y, "Ferramenta slip"),
                (Modifiers::NONE, Key::U, "Ferramenta slide"),
                (Modifiers::SHIFT, Key::Z, "Ajustar timeline à janela"),
                (Modifiers::NONE, Key::ArrowUp, "Ponto de edição anterior"),
                (Modifiers::NONE, Key::ArrowDown, "Próximo ponto de edição"),
                (Modifiers::NONE, Key::F1, "Sobre o Amadeus Editor"),
            ];
            for (m, k, name) in table {
                if i.consume_key(*m, *k) {
                    run.push(name);
                }
            }
            if i.consume_key(cs, Key::P) || i.consume_key(ctrl, Key::K) {
                run.push("__palette");
            }
            if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
                run.push("__left");
            }
            if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
                run.push("__right");
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowLeft) {
                run.push("__left10");
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowRight) {
                run.push("__right10");
            }
            if i.consume_key(Modifiers::NONE, Key::End) {
                run.push("__end");
            }
            if i.consume_key(Modifiers::NONE, Key::J) {
                run.push("__j");
            }
            if i.consume_key(Modifiers::NONE, Key::K) {
                run.push("__k");
            }
            if i.consume_key(Modifiers::NONE, Key::L) {
                run.push("__l");
            }
            if i.consume_key(Modifiers::NONE, Key::Plus) || i.consume_key(Modifiers::NONE, Key::Equals) {
                run.push("__zin");
            }
            if i.consume_key(Modifiers::NONE, Key::Minus) {
                run.push("__zout");
            }
        });
        for r in run {
            match r {
                "__palette" => self.sh.st.show_palette = true,
                "__left" => actions::step_frames(&mut self.sh, -1),
                "__right" => actions::step_frames(&mut self.sh, 1),
                "__left10" => actions::step_frames(&mut self.sh, -10),
                "__right10" => actions::step_frames(&mut self.sh, 10),
                "__end" => {
                    let d = self.sh.doc.project.seq().duration();
                    self.sh.seek(d)
                }
                "__k" => {
                    if self.sh.st.playing {
                        self.sh.toggle_play()
                    }
                }
                "__l" | "__j" => {
                    let fwd = r == "__l";
                    let cur = if self.sh.st.playing { self.sh.st.rate } else { 0.0 };
                    let next = if fwd {
                        if cur <= 0.0 { 1.0 } else { (cur * 2.0).min(8.0) }
                    } else if cur >= 0.0 {
                        -1.0
                    } else {
                        (cur * 2.0).max(-8.0)
                    };
                    self.sh.st.rate = next;
                    if !self.sh.st.playing {
                        self.sh.toggle_play();
                    }
                    self.sh.set_rate(next);
                }
                "__zin" => self.sh.st.px_per_sec = (self.sh.st.px_per_sec * 1.5).min(4000.0),
                "__zout" => self.sh.st.px_per_sec = (self.sh.st.px_per_sec / 1.5).max(0.5),
                name => self.run_command(name),
            }
        }
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.label(RichText::new("◆ AMADEUS").strong().color(theme::ACCENT));
            ui.menu_button("Arquivo", |ui| {
                for n in ["Novo projeto", "Abrir projeto", "Salvar", "Salvar como", "Importar mídia", "Importar pasta", "Reconectar mídia (pasta)", "Consolidar mídia"] {
                    if ui.button(n).clicked() {
                        self.run_command(n);
                        ui.close();
                    }
                }
                let versions = self.sh.doc.versions();
                ui.menu_button(format!("Versões anteriores ({})", versions.len()), |ui| {
                    for v in versions.iter().rev().take(20) {
                        if ui.button(v.file_name().unwrap().to_string_lossy()).clicked() {
                            let p = v.clone();
                            let cur = self.sh.doc.path.clone();
                            self.sh.open_project(&p);
                            self.sh.doc.path = cur; // keep saving to the main file
                            self.sh.doc.dirty = true;
                            ui.close();
                        }
                    }
                });
                ui.separator();
                if ui.button("Sair").clicked() {
                    self.confirm = Some(Confirm::Quit);
                    ui.close();
                }
            });
            ui.menu_button("Editar", |ui| {
                let ul = self.sh.doc.undo_label().map(|s| format!("Desfazer: {s}")).unwrap_or_else(|| "Desfazer".into());
                if ui.add_enabled(self.sh.doc.can_undo(), egui::Button::new(ul)).clicked() {
                    self.sh.doc.undo();
                    ui.close();
                }
                let rl = self.sh.doc.redo_label().map(|s| format!("Refazer: {s}")).unwrap_or_else(|| "Refazer".into());
                if ui.add_enabled(self.sh.doc.can_redo(), egui::Button::new(rl)).clicked() {
                    self.sh.doc.redo();
                    ui.close();
                }
                ui.separator();
                for n in ["Recortar", "Copiar", "Colar", "Duplicar", "Excluir", "Excluir com ripple", "Selecionar tudo", "Dividir no playhead"] {
                    if ui.button(n).clicked() {
                        self.run_command(n);
                        ui.close();
                    }
                }
            });
            ui.menu_button("Clipe", |ui| {
                crate::timeline::clip_menu(ui, &mut self.sh);
            });
            ui.menu_button("Sequência", |ui| {
                for n in ["Adicionar título", "Adicionar cor sólida", "Adicionar camada de ajuste", "Adicionar marcador", "Marcar entrada", "Marcar saída", "Limpar entrada/saída", "Nova sequência"] {
                    if ui.button(n).clicked() {
                        self.run_command(n);
                        ui.close();
                    }
                }
                ui.separator();
                let seqs: Vec<(String, String)> = self.sh.doc.project.sequences.iter().map(|s| (s.id.clone(), s.name.clone())).collect();
                for (id, name) in seqs {
                    if ui.selectable_label(self.sh.doc.project.active_sequence == id, &name).clicked() {
                        self.sh.doc.project.active_sequence = id;
                        self.sh.doc.touch();
                        self.sh.st.selection.clear();
                        ui.close();
                    }
                }
            });
            ui.menu_button("Janela", |ui| {
                for t in [Tab::Media, Tab::Effects, Tab::Templates, Tab::Preview, Tab::Timeline, Tab::Inspector, Tab::Ai, Tab::Export, Tab::Compress, Tab::Mixer, Tab::History] {
                    let open = self.dock.find_tab(&t).is_some();
                    if ui.selectable_label(open, t.title()).clicked() {
                        if let Some(loc) = self.dock.find_tab(&t) {
                            self.dock.remove_tab(loc);
                        } else {
                            self.dock.push_to_focused_leaf(t);
                        }
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Restaurar layout").clicked() {
                    self.dock = default_layout();
                    ui.close();
                }
                ui.horizontal(|ui| {
                    ui.label("Escala da interface");
                    if ui.add(egui::Slider::new(&mut self.ui_scale, 0.75..=2.0).step_by(0.05)).changed() {
                        ui.ctx().set_zoom_factor(self.ui_scale);
                    }
                });
            });
            ui.menu_button("Ajuda", |ui| {
                if ui.button("Paleta de comandos (Ctrl+K)").clicked() {
                    self.sh.st.show_palette = true;
                    ui.close();
                }
                if ui.button("Sobre o Amadeus Editor").clicked() {
                    self.show_about = true;
                    ui.close();
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let name = self.sh.doc.project.name.clone();
                ui.label(RichText::new(format!("{}{}", name, if self.sh.doc.dirty { " •" } else { "" })).color(theme::TEXT_DIM));
            });
        });
    }

    /// Big, labelled buttons for the things people do most.
    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let mut run: Option<&'static str> = None;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let b = |ui: &mut egui::Ui, icon: &str, label: &str, tip: &str| ui.add(egui::Button::new(RichText::new(format!("{icon} {label}"))).min_size(egui::vec2(0.0, 28.0))).on_hover_text(tip).clicked();
            if b(ui, "📄", "Novo", "Novo projeto (Ctrl+N)") {
                run = Some("Novo projeto");
            }
            if b(ui, "📂", "Abrir", "Abrir projeto (Ctrl+O)") {
                run = Some("Abrir projeto");
            }
            if b(ui, "💾", "Salvar", "Salvar (Ctrl+S)") {
                run = Some("Salvar");
            }
            ui.separator();
            if b(ui, "➕", "Importar", "Importar vídeos, áudios, imagens, fontes, LUTs (Ctrl+I) — ou arraste do Windows") {
                run = Some("Importar mídia");
            }
            ui.separator();
            let can_undo = self.sh.doc.can_undo();
            if ui.add_enabled(can_undo, egui::Button::new("↶").min_size(egui::vec2(30.0, 28.0))).on_hover_text(self.sh.doc.undo_label().map(|l| format!("Desfazer: {l} (Ctrl+Z)")).unwrap_or_else(|| "Desfazer (Ctrl+Z)".into())).clicked() {
                run = Some("Desfazer");
            }
            if ui.add_enabled(self.sh.doc.can_redo(), egui::Button::new("↷").min_size(egui::vec2(30.0, 28.0))).on_hover_text("Refazer (Ctrl+Y)").clicked() {
                run = Some("Refazer");
            }
            ui.separator();
            if b(ui, "✂", "Dividir", "Corta os clipes no playhead (S)") {
                run = Some("Dividir no playhead");
            }
            if b(ui, "🗑", "Excluir", "Apaga a seleção (Del) — Shift+Del fecha o buraco") {
                run = Some("Excluir");
            }
            if b(ui, "T", "Texto", "Adiciona um título no playhead (T)") {
                run = Some("Adicionar título");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(RichText::new("⬆ Exportar").strong().color(egui::Color32::WHITE)).fill(theme::ACCENT).min_size(egui::vec2(96.0, 28.0))).on_hover_text("Exportar o vídeo (Ctrl+E)").clicked() {
                    run = Some("Exportar vídeo");
                }
                if b(ui, "🗜", "Comprimir", "Deixar um vídeo leve (estilo HandBrake)") {
                    run = Some("Comprimir vídeo");
                }
                if ui.add(egui::Button::new(RichText::new("◆ Amadeus AI").color(theme::ACCENT)).min_size(egui::vec2(0.0, 28.0))).on_hover_text("Peça edições em português").clicked() {
                    run = Some("Amadeus AI");
                }
            });
        });
        if let Some(c) = run {
            self.run_command(c);
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let s = &self.sh.st.status;
            let fresh = self.sh.status_at.map(|t| t.elapsed().as_secs_f32() < 8.0).unwrap_or(false);
            ui.label(RichText::new(if fresh { s.as_str() } else { "" }).color(theme::TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(CREDITS).small().color(theme::TEXT_DIM));
                ui.separator();
                let seq = self.sh.doc.project.seq();
                ui.label(RichText::new(format!("{}×{} · {} fps · {} Hz", seq.width, seq.height, seq.fps, seq.sample_rate)).small().color(theme::TEXT_DIM));
                ui.separator();
                let mb = self.sh.pool.frame_cache_bytes() as f64 / 1e6;
                ui.label(RichText::new(format!("cache {mb:.0} MB")).small().color(theme::TEXT_DIM));
                if !amadeus_media::HAS_FFMPEG {
                    ui.separator();
                    ui.label(RichText::new("sem FFmpeg: vídeo indisponível").small().color(theme::SELECT));
                }
            });
        });
    }

    fn palette(&mut self, ctx: &egui::Context) {
        if !self.sh.st.show_palette {
            return;
        }
        let mut open = true;
        let mut chosen: Option<&'static str> = None;
        egui::Window::new("Paleta de comandos").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_TOP, [0.0, 60.0]).open(&mut open).show(ctx, |ui| {
            let r = ui.add(egui::TextEdit::singleline(&mut self.sh.st.palette_query).hint_text("Digite um comando…").desired_width(420.0));
            r.request_focus();
            let q = self.sh.st.palette_query.to_lowercase();
            let list: Vec<Command> = commands().into_iter().filter(|c| q.is_empty() || c.name.to_lowercase().contains(&q)).collect();
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                for (i, c) in list.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(i == 0, c.name).clicked() {
                            chosen = Some(c.name);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(c.keys).small().color(theme::TEXT_DIM));
                        });
                    });
                }
            });
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                chosen = list.first().map(|c| c.name);
            }
        });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        if let Some(c) = chosen {
            open = false;
            self.run_command(c);
        }
        if !open {
            self.sh.st.show_palette = false;
            self.sh.st.palette_query.clear();
        }
    }

    fn about(&mut self, ctx: &egui::Context) {
        let mut open = self.show_about;
        egui::Window::new("Sobre").collapsible(false).resizable(false).open(&mut open).show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("◆ AMADEUS EDITOR").size(26.0).strong().color(theme::ACCENT));
                ui.label(format!("Versão {}", env!("CARGO_PKG_VERSION")));
                ui.add_space(6.0);
                ui.label(RichText::new(CREDITS).strong());
                ui.label("VenonSabio e Caio Nazareth são a mesma pessoa.");
                ui.hyperlink_to("github.com/VenonSabio/AmadeusEditor", "https://github.com/VenonSabio/AmadeusEditor");
                ui.add_space(6.0);
                ui.label("Software livre sob a licença GNU GPL v3 ou posterior.");
                ui.label(RichText::new("Usa FFmpeg (GPL), Symphonia, egui e outras bibliotecas livres — veja NOTICE.md.").small().color(theme::TEXT_DIM));
            });
        });
        self.show_about = open;
    }

    fn recovery_prompt(&mut self, ctx: &egui::Context) {
        if self.recoveries.is_empty() {
            return;
        }
        let mut act: Option<(usize, bool)> = None;
        egui::Window::new("Recuperar projetos").collapsible(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
            ui.label("O Amadeus Editor foi fechado sem salvar. Estas cópias automáticas foram encontradas:");
            for (i, r) in self.recoveries.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(format!("{} — {}", r.name, r.saved));
                    if ui.button("Recuperar").clicked() {
                        act = Some((i, true));
                    }
                    if ui.button("Descartar").clicked() {
                        act = Some((i, false));
                    }
                });
            }
        });
        if let Some((i, recover)) = act {
            let r = self.recoveries.remove(i);
            if recover {
                match Document::recover(&r.file) {
                    Ok(d) => {
                        self.sh.doc = d;
                        self.sh.status("Projeto recuperado — salve para manter as alterações".into());
                    }
                    Err(e) => self.sh.status(format!("Falha ao recuperar: {e}")),
                }
            } else {
                let _ = std::fs::remove_file(&r.file);
            }
        }
    }

    fn tick_playback(&mut self, ctx: &egui::Context) {
        if !self.sh.st.playing {
            return;
        }
        let seq = self.sh.doc.project.seq();
        let end = seq.out_point.unwrap_or_else(|| seq.duration());
        let start = seq.in_point.unwrap_or(0.0);
        self.sh.sync_player();
        let audio_clock = self.sh.player.as_ref().filter(|p| p.is_playing()).map(|p| p.position());
        if let Some((t0, p0)) = self.sh.play_anchor {
            // the audio device is the master clock when it is running
            let t = audio_clock.unwrap_or_else(|| p0 + t0.elapsed().as_secs_f64() * self.sh.st.rate);
            if t >= end || t < 0.0 {
                if self.sh.st.loop_play && self.sh.st.rate > 0.0 {
                    self.sh.seek(start);
                } else {
                    self.sh.st.playhead = t.clamp(0.0, end);
                    self.sh.toggle_play();
                }
            } else {
                self.sh.st.playhead = t;
            }
        }
        ctx.request_repaint();
    }
}

impl eframe::App for AmadeusApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let frame_start = Instant::now();
        let ctx = ui.ctx().clone();
        if let Some((n, _)) = &self.bench {
            // a user scrubbing and zooming around a long timeline
            let n = *n as f64;
            let d = self.sh.doc.project.seq().duration().max(1.0);
            self.sh.st.playhead = (n * 7.3) % d;
            self.sh.st.px_per_sec = (2.0 + 60.0 * (0.5 + 0.5 * (n / 40.0).sin())) as f32;
            self.sh.st.scroll_t = (self.sh.st.playhead - 10.0).max(0.0);
            ctx.request_repaint();
        }
        self.sh.thumbs.poll(&ctx);
        self.sh.poll_import();
        if self.sh.import.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        // files dropped from the OS
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if !dropped.is_empty() {
            let over_compress = match (self.sh.compress_rect, ctx.pointer_latest_pos()) {
                (Some(r), Some(p)) => r.contains(p),
                _ => false,
            };
            if over_compress {
                let errs = self.sh.compress.add_files(dropped);
                if !errs.is_empty() {
                    self.sh.status(errs.join("; "));
                }
            } else {
                self.sh.import_paths(dropped);
            }
        }
        self.sh.compress_rect = None;
        // closing the window asks first (the --snapshot test mode closes by itself)
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close && self.snapshot.is_none() && self.bench.is_none() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.confirm = Some(Confirm::Quit);
        }
        if self.confirm.is_none() {
            self.shortcuts(&ctx);
        }
        self.tick_playback(&ctx);

        egui::Panel::top("menu").show_inside(ui, |ui| self.menu_bar(ui));
        egui::Panel::top("toolbar").frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(8, 4))).show_inside(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").show_inside(ui, |ui| self.status_bar(ui));
        egui::CentralPanel::default().frame(egui::Frame::NONE).show_inside(ui, |ui| {
            let mut style = Style::from_egui(ui.style().as_ref());
            style.tab_bar.bg_fill = theme::BG_DARK;
            let mut viewer = Viewer { sh: &mut self.sh };
            DockArea::new(&mut self.dock).style(style).show_close_buttons(true).show_inside(ui, &mut viewer);
        });

        for c in std::mem::take(&mut self.sh.ui_cmds) {
            self.run_command(c);
        }
        if let Some(p) = self.sh.open_recent.take() {
            self.sh.open_project(&p);
            self.sh.fit_timeline = true;
        }
        if let Some(t) = self.sh.focus_tab.take() {
            match self.dock.find_tab(&t) {
                Some(path) => {
                    let _ = self.dock.set_active_tab(path);
                }
                None => self.dock.push_to_focused_leaf(t),
            }
        }
        if self.sh.fit_timeline {
            self.sh.fit_timeline = false;
            let d = self.sh.doc.project.seq().duration().max(5.0);
            let w = ctx.content_rect().width() - timeline::HEADER_W - 40.0;
            self.sh.st.px_per_sec = (w / d as f32).clamp(0.5, 4000.0);
            self.sh.st.scroll_t = 0.0;
        }

        // commit live edits once the user lets go
        let pointer_down = ctx.input(|i| i.pointer.any_down());
        let focused = ctx.memory(|m| m.focused().is_some());
        if self.sh.doc.in_interaction() && !pointer_down && !focused && self.sh.drag.is_none() {
            self.sh.doc.end_interaction();
        }

        self.palette(&ctx);
        self.about(&ctx);
        self.snapshot_tick(&ctx);
        self.recovery_prompt(&ctx);
        self.confirm_dialog(&ctx);

        // autosave (crash recovery copy)
        let every = self.sh.doc.project.settings.autosave_secs.max(10) as u64;
        if self.sh.last_autosave.elapsed().as_secs() >= every {
            self.sh.last_autosave = Instant::now();
            if let Err(e) = self.sh.doc.autosave() {
                log::warn!("autosave: {e}");
            }
        }
        if let Some((n, times)) = &mut self.bench {
            *n += 1;
            if *n > 30 {
                times.push(frame_start.elapsed().as_secs_f64() * 1000.0);
            }
            if *n >= 330 {
                let mut t = times.clone();
                t.sort_by(|a, b| a.total_cmp(b));
                let avg = t.iter().sum::<f64>() / t.len() as f64;
                eprintln!("bench: {} frames, ui avg {:.2} ms, p95 {:.2} ms, max {:.2} ms", t.len(), avg, t[t.len() * 95 / 100], t[t.len() - 1]);
                let mut pv = self.sh.preview.stats.clone();
                pv.sort_by(|a, b| a.total_cmp(b));
                if !pv.is_empty() {
                    eprintln!("bench preview: {} frames shown, render avg {:.0} ms, p95 {:.0} ms, max {:.0} ms", pv.len(), pv.iter().sum::<f32>() / pv.len() as f32, pv[pv.len() * 95 / 100], pv[pv.len() - 1]);
                }
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        let title = format!("{} — {}{}", APP_NAME, self.sh.doc.project.name, if self.sh.doc.dirty { " *" } else { "" });
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.sh.doc.autosave();
    }
}
