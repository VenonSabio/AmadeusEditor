//! Amadeus AI panel: type a request in plain language, review the plan,
//! run it. Analysis (transcription, silences, beats, scenes…) runs in a
//! background job with progress and cancel; the result lands as ONE undo step.

use amadeus_ai::{AnalyzeOptions, Interpreter, Job, Plan};
use amadeus_core::model::Project;
use egui::RichText;

use crate::app::Shared;
use crate::theme;

pub struct RunResult {
    project: Project,
    lines: Vec<String>,
    warnings: Vec<String>,
}

#[derive(Default)]
pub struct AiState {
    input: String,
    log: Vec<(bool, String)>,
    plan: Option<Plan>,
    interpreting: Option<Job<Plan>>,
    running: Option<(Job<RunResult>, String, u64)>,
    use_llm: bool,
    auto_send: bool,
}

impl AiState {
    /// Put a request in the box and interpret it on the next frame.
    pub fn prefill(&mut self, text: &str) {
        self.input = text.to_string();
        self.auto_send = true;
    }
}

const QUICK: &[(&str, &str)] = &[
    ("✂ Remover pausas", "remova todas as pausas e silêncios"),
    ("🗨 Legendas MrBeast", "adicione legendas no estilo MrBeast"),
    ("📱 Virar Short 9:16", "transforme esse vídeo horizontal em um short vertical"),
    ("⚡ Edição dinâmica", "deixe a edição mais dinâmica"),
    ("🎬 Look cinematográfico", "aplique um color grading cinematográfico"),
    ("🔊 Normalizar áudio", "normalize o áudio para -14 LUFS"),
    ("🥁 Cortes na batida", "sincronize os cortes com a música"),
    ("⭐ Melhores momentos", "faça uma montagem com os melhores momentos de 30 segundos"),
];

pub fn show(ui: &mut egui::Ui, sh: &mut Shared) {
    poll(sh);
    let ai = &mut sh.ai;
    ui.horizontal(|ui| {
        ui.label(RichText::new("◆ Amadeus AI").strong().color(theme::ACCENT));
        ui.label(RichText::new("local · sem nuvem · sem assinatura").small().color(theme::TEXT_DIM));
    });
    ui.label(RichText::new(amadeus_ai::hardware::detect().summary()).small().color(theme::TEXT_DIM));
    ui.checkbox(&mut ai.use_llm, "Usar modelo de linguagem local (Ollama), se instalado").on_hover_text("Sem modelo, o Amadeus entende os pedidos com regras em português e inglês");
    ui.separator();

    // conversation log
    let busy = ai.interpreting.is_some() || ai.running.is_some();
    let log_h = (ui.available_height() - 190.0).max(80.0);
    egui::ScrollArea::vertical().max_height(log_h).stick_to_bottom(true).auto_shrink([false, true]).show(ui, |ui| {
        if ai.log.is_empty() {
            ui.label(RichText::new("Peça uma edição, por exemplo: \"remova as pausas e adicione legendas\", \"faça um trailer de 30 segundos\", \"corte de 1:10 a 1:20\".").color(theme::TEXT_DIM));
        }
        for (user, msg) in &ai.log {
            let (who, col) = if *user { ("Você", theme::TEXT) } else { ("Amadeus", theme::ACCENT) };
            ui.label(RichText::new(who).small().strong().color(col));
            ui.label(msg);
            ui.add_space(4.0);
        }
    });

    // plan awaiting confirmation
    let mut run_plan = false;
    let mut drop_plan = false;
    if let Some(plan) = &ai.plan {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(RichText::new(format!("Plano ({})", plan.interpreter)).strong());
            for (i, s) in plan.steps.iter().enumerate() {
                ui.label(format!("{}. {}", i + 1, s.description));
            }
            for u in &plan.unknown {
                ui.label(RichText::new(format!("não entendi: \"{u}\"")).color(theme::SELECT));
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(!plan.steps.is_empty() && !busy, egui::Button::new(RichText::new("▶ Executar").strong())).clicked() {
                    run_plan = true;
                }
                if ui.button("Descartar").clicked() {
                    drop_plan = true;
                }
            });
        });
    }

    // progress
    let mut cancel = false;
    if let Some((job, label, _)) = &ai.running {
        ui.horizontal(|ui| {
            ui.add(egui::ProgressBar::new(job.progress()).text(format!("{label}: {}", job.status())).animate(true).desired_width(ui.available_width() - 80.0));
            if ui.button("Cancelar").clicked() {
                cancel = true;
            }
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
    } else if ai.interpreting.is_some() {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label("Interpretando o pedido…");
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
    }
    if cancel {
        if let Some((job, _, _)) = &ai.running {
            job.cancel();
        }
    }

    // input
    ui.horizontal_wrapped(|ui| {
        for (label, text) in QUICK {
            if ui.add_enabled(!busy, egui::Button::new(*label).small()).clicked() {
                ai.input = text.to_string();
            }
        }
    });
    let mut send = std::mem::take(&mut ai.auto_send);
    ui.horizontal(|ui| {
        let r = ui.add_enabled(!busy, egui::TextEdit::multiline(&mut ai.input).desired_rows(2).desired_width(ui.available_width() - 70.0).hint_text("O que você quer fazer com o vídeo?"));
        if r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift) {
            send = true;
        }
        if ui.add_enabled(!busy && !ai.input.trim().is_empty(), egui::Button::new("Enviar")).clicked() {
            send = true;
        }
    });

    if drop_plan {
        ai.plan = None;
    }
    if send && !ai.input.trim().is_empty() {
        let text = ai.input.trim().to_string();
        ai.input.clear();
        ai.log.push((true, text.clone()));
        ai.plan = None;
        let project = sh.doc.project.clone();
        let mode = if ai.use_llm { Interpreter::Auto } else { Interpreter::Rules };
        ai.interpreting = Some(Job::spawn("interpret", move |_ctx| Ok(amadeus_ai::interpret(&text, &project, mode))));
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
    sh.ai.running = Some((job, label, rev));
}

fn poll(sh: &mut Shared) {
    if let Some(j) = &mut sh.ai.interpreting {
        if let Some(r) = j.try_take() {
            sh.ai.interpreting = None;
            match r {
                Ok(plan) => {
                    if plan.steps.is_empty() {
                        sh.ai.log.push((false, "Não encontrei uma ação para esse pedido. Tente algo como \"remova as pausas\", \"legendas estilo karaokê\" ou \"transforme em short\".".into()));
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
        Some((j, label, rev)) => j.try_take().map(|r| (r, label.clone(), *rev)),
        None => None,
    };
    if let Some((r, label, rev)) = finished {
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
                sh.ai.log.push((false, format!("Pronto ✔\n{msg}\nTudo continua editável; Ctrl+Z desfaz.")));
            }
            Err(e) => {
                let txt = if e.contains("cancel") || e.contains("Cancel") { "Cancelado.".to_string() } else { format!("Falhou: {e}") };
                sh.ai.log.push((false, txt));
            }
        }
    }
}
