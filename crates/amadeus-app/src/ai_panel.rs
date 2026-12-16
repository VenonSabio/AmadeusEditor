//! Amadeus AI panel: type anything you want done to the video, review the
//! plan, run it. A local language model (Ollama) understands free-form
//! requests; without it a rule parser (PT/EN) is used. Analysis runs in a
//! background job with progress and a Stop button; the result is ONE undo step.

use std::time::Instant;

use amadeus_ai::{AnalyzeOptions, Interpreter, Job, Ollama, Plan};
use amadeus_core::model::Project;
use egui::{Color32, RichText};

use crate::app::Shared;
use crate::theme;

pub struct RunResult {
    project: Project,
    lines: Vec<String>,
    warnings: Vec<String>,
}

/// Local language model status.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum LlmState {
    #[default]
    Unknown,
    NotInstalled,
    NotRunning,
    NoModel,
    Ready(String),
}

/// Models offered for download (name, label, size).
const MODELS: &[(&str, &str, &str)] = &[("qwen2.5:7b", "Qwen 2.5 7B — melhor qualidade", "4,7 GB"), ("qwen2.5:3b", "Qwen 2.5 3B — mais leve", "1,9 GB")];

#[derive(Default)]
pub struct AiState {
    input: String,
    log: Vec<(bool, String)>,
    plan: Option<Plan>,
    interpreting: Option<(Job<Plan>, Instant)>,
    running: Option<(Job<RunResult>, String, u64, Instant)>,
    auto_send: bool,
    llm: LlmState,
    llm_check: Option<Job<LlmState>>,
    download: Option<(Job<()>, String)>,
    /// use rules only, even when a model is installed
    rules_only: bool,
}

impl AiState {
    /// Put a request in the box and interpret it on the next frame.
    pub fn prefill(&mut self, text: &str) {
        self.input = text.to_string();
        self.auto_send = true;
    }
    pub fn is_busy(&self) -> bool {
        self.interpreting.is_some() || self.running.is_some() || self.download.is_some()
    }
    pub fn cancel_all(&mut self) {
        if let Some((j, ..)) = &self.running {
            j.cancel();
        }
        if let Some((j, _)) = &self.interpreting {
            j.cancel();
        }
        if let Some((j, _)) = &self.download {
            j.cancel();
        }
    }
    fn check_llm(&mut self) {
        if self.llm_check.is_none() {
            self.llm_check = Some(Job::spawn("llm-check", |_| Ok(detect_llm(false))));
        }
    }
}

fn detect_llm(start: bool) -> LlmState {
    let ol = Ollama::default();
    if !ol.is_running() {
        if Ollama::executable().is_none() {
            return LlmState::NotInstalled;
        }
        if !start || ol.start_server().is_err() {
            return LlmState::NotRunning;
        }
    }
    match Ollama::pick_model(&ol.models()) {
        Some(m) => LlmState::Ready(m),
        None => LlmState::NoModel,
    }
}

const QUICK: &[(&str, &str)] = &[
    ("✂ Remover pausas", "remova todas as pausas e silêncios"),
    ("🗨 Legendas MrBeast", "adicione legendas no estilo MrBeast"),
    ("📱 Virar Short 9:16", "transforme esse vídeo horizontal em um short vertical"),
    ("⚡ Mais dinâmico", "deixe a edição mais dinâmica"),
    ("🎬 Cinematográfico", "aplique um color grading cinematográfico"),
    ("🔊 Normalizar áudio", "normalize o áudio para -14 LUFS"),
    ("🥁 Cortes na batida", "sincronize os cortes com a música"),
    ("⭐ Melhores momentos", "faça uma montagem com os melhores momentos de 30 segundos"),
    ("⚫ Preto e branco", "deixe o vídeo preto e branco"),
    ("🌅 Fade início/fim", "coloque um fade de 1 segundo no início e no fim"),
];

fn elapsed(t: Instant) -> String {
    let s = t.elapsed().as_secs();
    if s >= 60 {
        format!("{}:{:02}", s / 60, s % 60)
    } else {
        format!("{s} s")
    }
}

fn stop_button(ui: &mut egui::Ui, label: &str) -> bool {
    ui.add(egui::Button::new(RichText::new(format!("⏹ {label}")).strong().color(Color32::WHITE)).fill(theme::DANGER).min_size(egui::vec2(84.0, 26.0)))
        .on_hover_text("Interrompe o trabalho da IA agora. Nada é alterado no projeto.")
        .clicked()
}

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    poll(sh);
    let ai = &mut sh.ai;
    if ai.llm == LlmState::Unknown {
        ai.check_llm();
    }

    // ---- header
    ui.horizontal(|ui| {
        ui.label(RichText::new("◆ Amadeus AI").strong().size(16.0).color(theme::ACCENT));
        ui.label(RichText::new("local · sem nuvem · sem assinatura").small().color(theme::TEXT_DIM));
    });
    ui.label(RichText::new(amadeus_ai::hardware::detect().summary()).small().color(theme::TEXT_DIM));

    // ---- language model card
    egui::Frame::new().fill(theme::BG_DARK).corner_radius(6.0).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        match ai.llm.clone() {
            LlmState::Unknown => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Procurando o modelo de linguagem local…");
                });
            }
            LlmState::Ready(m) => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(theme::OK));
                    ui.label(RichText::new(format!("Prompt livre ativo · {m}")).strong());
                });
                ui.checkbox(&mut ai.rules_only, "Usar só as regras (mais rápido, menos flexível)");
            }
            state => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(theme::WARN));
                    ui.label(RichText::new("Prompt livre desligado").strong());
                });
                ui.label(RichText::new("Sem um modelo local, a IA entende os pedidos com regras (português e inglês). Com o modelo, entende qualquer pedido.").small().color(theme::TEXT_DIM));
                match state {
                    LlmState::NotInstalled => {
                        ui.horizontal(|ui| {
                            ui.label("1. Instale o Ollama (gratuito):");
                            ui.hyperlink_to("ollama.com/download", "https://ollama.com/download");
                        });
                        if ui.button("Verificar de novo").clicked() {
                            ai.llm = LlmState::Unknown;
                        }
                    }
                    LlmState::NotRunning => {
                        if ui.add_enabled(ai.llm_check.is_none(), egui::Button::new("▶ Iniciar o Ollama")).clicked() {
                            ai.llm_check = Some(Job::spawn("llm-start", |_| Ok(detect_llm(true))));
                        }
                    }
                    LlmState::NoModel => {
                        if ai.download.is_none() {
                            ui.label(RichText::new("Baixe um modelo (uma vez só; fica no seu PC):").small());
                            for (name, label, size) in MODELS {
                                if ui.button(format!("⬇ {label} ({size})")).clicked() {
                                    let model = name.to_string();
                                    let job = Job::spawn("pull", move |ctx| {
                                        let ol = Ollama::default();
                                        ol.start_server()?;
                                        ol.pull(
                                            &model,
                                            |f, st| {
                                                if f >= 0.0 {
                                                    ctx.set_progress(f);
                                                }
                                                ctx.set_status(st);
                                            },
                                            || !ctx.is_cancelled(),
                                        )
                                    });
                                    ai.download = Some((job, label.to_string()));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut stop_dl = false;
        if let Some((job, label)) = &ai.download {
            ui.label(RichText::new(format!("Baixando {label}…")).strong());
            ui.horizontal(|ui| {
                ui.add(egui::ProgressBar::new(job.progress()).text(format!("{:.0}% · {}", job.progress() * 100.0, job.status())).desired_width(ui.available_width() - 100.0));
                stop_dl = stop_button(ui, "Parar");
            });
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
        }
        if stop_dl {
            if let Some((j, _)) = &ai.download {
                j.cancel();
            }
        }
    });
    ui.add_space(4.0);

    // ---- conversation log
    let busy = ai.interpreting.is_some() || ai.running.is_some();
    let log_h = (ui.available_height() - 210.0).max(80.0);
    egui::ScrollArea::vertical().max_height(log_h).stick_to_bottom(true).auto_shrink([false, true]).show(ui, |ui| {
        if ai.log.is_empty() {
            ui.label(RichText::new("Diga o que você quer fazer com o vídeo. Exemplos:").color(theme::TEXT_DIM));
            for ex in ["\"remova as pausas e adicione legendas amarelas\"", "\"deixe preto e branco e escreva 'Capítulo 1' em cima\"", "\"aumente o volume da música e coloque um fade no final\"", "\"corte de 1:10 a 1:20\""] {
                ui.label(RichText::new(format!("  • {ex}")).small().color(theme::TEXT_DIM));
            }
        }
        for (user, msg) in &ai.log {
            let (who, col, bg) = if *user { ("Você", theme::TEXT, theme::HEADER) } else { ("Amadeus", theme::ACCENT, theme::BG_DARK) };
            egui::Frame::new().fill(bg).corner_radius(6.0).inner_margin(6.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(who).small().strong().color(col));
                ui.label(msg);
            });
            ui.add_space(3.0);
        }
    });

    // ---- plan awaiting confirmation
    let mut run_plan = false;
    let mut drop_plan = false;
    if let Some(plan) = &ai.plan {
        egui::Frame::new().stroke(egui::Stroke::new(1.0, theme::ACCENT)).corner_radius(6.0).inner_margin(8.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("Plano ({})", plan.interpreter)).strong());
            for (i, s) in plan.steps.iter().enumerate() {
                ui.label(format!("{}. {}", i + 1, s.description));
            }
            for u in &plan.unknown {
                ui.label(RichText::new(format!("não entendi: \"{u}\"")).color(theme::WARN));
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(!plan.steps.is_empty() && !busy, egui::Button::new(RichText::new("▶ Executar").strong().color(Color32::WHITE)).fill(theme::ACCENT)).clicked() {
                    run_plan = true;
                }
                if ui.button("Descartar").clicked() {
                    drop_plan = true;
                }
            });
        });
    }

    // ---- progress + Stop
    let mut stop = false;
    if let Some((job, label, _, t0)) = &ai.running {
        egui::Frame::new().fill(theme::BG_DARK).corner_radius(6.0).inner_margin(6.0).show(ui, |ui| {
            ui.label(RichText::new(format!("{label} · {}", elapsed(*t0))).small().color(theme::TEXT_DIM));
            ui.horizontal(|ui| {
                ui.add(egui::ProgressBar::new(job.progress()).text(format!("{:.0}% · {}", job.progress() * 100.0, job.status())).animate(true).desired_width(ui.available_width() - 100.0));
                stop = stop_button(ui, "Parar");
            });
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    } else if let Some((_, t0)) = &ai.interpreting {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(format!("Entendendo o pedido… {}", elapsed(*t0)));
            stop = stop_button(ui, "Parar");
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    }
    if stop {
        if let Some((j, ..)) = &ai.running {
            j.cancel();
        }
        if let Some((j, _)) = ai.interpreting.take() {
            j.cancel();
            ai.log.push((false, "Parado.".into()));
        }
    }

    // ---- input
    ui.horizontal_wrapped(|ui| {
        for (label, text) in QUICK {
            if ui.add_enabled(!busy, egui::Button::new(*label).small()).clicked() {
                ai.input = text.to_string();
            }
        }
    });
    let mut send = std::mem::take(&mut ai.auto_send);
    ui.horizontal(|ui| {
        let r = ui.add_enabled(!busy, egui::TextEdit::multiline(&mut ai.input).desired_rows(2).desired_width(ui.available_width() - 76.0).hint_text("O que você quer fazer com o vídeo? (Enter envia)"));
        if r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift) {
            send = true;
        }
        if ui.add_enabled(!busy && !ai.input.trim().is_empty(), egui::Button::new(RichText::new("Enviar").strong().color(Color32::WHITE)).fill(theme::ACCENT).min_size(egui::vec2(66.0, 40.0))).clicked() {
            send = true;
        }
    });

    if drop_plan {
        ai.plan = None;
    }
    if send && !ai.input.trim().is_empty() && !busy {
        let text = ai.input.trim().to_string();
        ai.input.clear();
        ai.log.push((true, text.clone()));
        ai.plan = None;
        let project = sh.doc.project.clone();
        let mode = if matches!(ai.llm, LlmState::Ready(_)) && !ai.rules_only { Interpreter::Auto } else { Interpreter::Rules };
        ai.interpreting = Some((Job::spawn("interpret", move |_ctx| Ok(amadeus_ai::interpret(&text, &project, mode))), Instant::now()));
    }
    if run_plan {
        if let Some(plan) = ai.plan.take() {
            start_run(sh, plan);
        }
    }
}

fn start_run(sh: &mut Shared, plan: Plan) {
    let actions = plan.actions();
    let needs = plan.needs();
    let project = sh.doc.project.clone();
    let pool = sh.pool.clone();
    let label = plan.steps.first().map(|s| s.description.clone()).unwrap_or_else(|| "Amadeus AI".into());
    let rev = sh.doc.revision;
    let job = Job::spawn("run", move |ctx| {
        let (set, warnings) = if needs.any() {
            ctx.set_status("Analisando mídia…");
            amadeus_ai::analyze_project(&pool, &project, needs, &[], &AnalyzeOptions::default(), ctx)?
        } else {
            (Default::default(), vec![])
        };
        ctx.check()?;
        ctx.set_status("Editando a timeline…");
        let mut p = project;
        let lines = amadeus_ai::execute(&mut p, &actions, &set)?;
        ctx.set_progress(1.0);
        Ok(RunResult { project: p, lines, warnings })
    });
    sh.ai.running = Some((job, label, rev, Instant::now()));
}

fn poll(sh: &mut Shared) {
    if let Some(j) = &mut sh.ai.llm_check {
        if let Some(r) = j.try_take() {
            sh.ai.llm_check = None;
            sh.ai.llm = r.unwrap_or(LlmState::NotRunning);
        }
    }
    let dl = match &mut sh.ai.download {
        Some((j, label)) => j.try_take().map(|r| (r, label.clone())),
        None => None,
    };
    if let Some((r, label)) = dl {
        sh.ai.download = None;
        match r {
            Ok(()) => {
                sh.ai.log.push((false, format!("Modelo {label} instalado. Agora você pode pedir qualquer coisa.")));
                sh.ai.llm = LlmState::Unknown;
            }
            Err(e) => sh.ai.log.push((false, if e.contains("cancel") { "Download parado.".into() } else { format!("O download falhou: {e}") })),
        }
    }
    if let Some((j, _)) = &mut sh.ai.interpreting {
        if let Some(r) = j.try_take() {
            sh.ai.interpreting = None;
            match r {
                Ok(plan) => {
                    if plan.steps.is_empty() {
                        sh.ai.log.push((false, "Não encontrei uma ação para esse pedido. Tente algo como \"remova as pausas\", \"deixe preto e branco\", \"escreva 'Olá' em cima\" — ou instale o modelo local para pedidos livres.".into()));
                    } else {
                        sh.ai.log.push((false, plan.summary()));
                        sh.ai.plan = Some(plan);
                    }
                }
                Err(e) => sh.ai.log.push((false, format!("Erro: {e}"))),
            }
        }
    }
    let finished = match &mut sh.ai.running {
        Some((j, label, rev, t0)) => j.try_take().map(|r| (r, label.clone(), *rev, *t0)),
        None => None,
    };
    if let Some((r, label, rev, t0)) = finished {
        sh.ai.running = None;
        match r {
            Ok(res) => {
                let mut msg = res.lines.join("\n");
                if !res.warnings.is_empty() {
                    msg.push_str(&format!("\nAvisos: {}", res.warnings.join("; ")));
                }
                if sh.doc.revision != rev {
                    msg.push_str("\n(o projeto mudou durante a análise; o resultado substituiu essas mudanças — use Desfazer se precisar)");
                }
                let p = res.project;
                sh.doc.edit(&format!("Amadeus AI: {label}"), move |proj| *proj = p);
                sh.st.selection.clear();
                sh.fit_timeline = true;
                sh.ai.log.push((false, format!("Pronto em {} ✔\n{msg}\nTudo continua editável; Ctrl+Z desfaz.", elapsed(t0))));
            }
            Err(e) => {
                let txt = if e.to_lowercase().contains("cancel") { "Parado. O projeto não foi alterado.".to_string() } else { format!("Falhou: {e}") };
                sh.ai.log.push((false, txt));
            }
        }
    }
}
