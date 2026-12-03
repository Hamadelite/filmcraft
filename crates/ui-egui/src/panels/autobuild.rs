//! Auto-build panel: transcript → scene blocks → AI images or stock media →
//! placed on a scene track, with captions. Every action is an `autobuild.*`
//! command, so the panel, MCP and the control channel share one path.
//!
//! Automation ids: `autobuild.mode`, `autobuild.style`, `autobuild.customFrag`,
//! `autobuild.model`, `autobuild.size`, `autobuild.ratio`, `autobuild.count`,
//! `autobuild.captions`, `autobuild.groq`, `autobuild.pexels`, `autobuild.keys`,
//! `autobuild.saveKeys`, `autobuild.run`, `autobuild.retry`, `autobuild.cancel`.

use egui::{Rect, vec2};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::FilmcraftApp;
use crate::theme::Tokens;

const PAD: f32 = 14.0;

/// Panel draft + cached status (UI state, serde so agents can read it).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AutoBuildDraft {
    pub mode: String,
    pub style_id: String,
    pub custom_frag: String,
    pub model: String,
    pub size: String,
    pub ratio: String,
    pub image_count: u64,
    pub captions: bool,
    pub groq_key: String,
    pub pexels_key: String,
    pub image_keys: String,
    /// Last `autobuild.status` reply and when it was fetched (ui seconds).
    pub status: Option<serde_json::Value>,
    pub status_at: f64,
    /// Draft was filled from preferences at least once.
    pub loaded: bool,
}

impl Default for AutoBuildDraft {
    fn default() -> Self {
        AutoBuildDraft {
            mode: "ai-image".into(),
            style_id: "cinematic".into(),
            custom_frag: String::new(),
            model: "agnes-image-2.5-flash".into(),
            size: "2K".into(),
            ratio: "16:9".into(),
            image_count: 0,
            captions: true,
            groq_key: String::new(),
            pexels_key: String::new(),
            image_keys: String::new(),
            status: None,
            status_at: -10.0,
            loaded: false,
        }
    }
}

const MODES: &[(&str, &str)] = &[("ai-image", "AI images"), ("nature-video", "Nature video"), ("nature-image", "Nature photos")];
const MODELS: &[(&str, &str)] = &[
    ("agnes-image-2.5-flash", "Image 2.5 — best detail"),
    ("agnes-image-2.1-flash", "Image 2.1 — high density"),
    ("agnes-image-2.0-flash", "Image 2.0 — fastest"),
];
const SIZES: &[(&str, &str)] = &[("1K", "1K · Fast"), ("2K", "2K · Sharp (~2624px)")];
const RATIOS: &[(&str, &str)] = &[("16:9", "16:9"), ("9:16", "9:16"), ("1:1", "1:1"), ("4:3", "4:3"), ("3:4", "3:4"), ("21:9", "21:9")];

fn styles() -> Vec<(&'static str, &'static str)> {
    filmcraft_autobuild::AI_IMAGE_STYLES.iter().map(|s| (s.id, s.label)).collect()
}

fn label(ui: &mut egui::Ui, t: &Tokens, text: &str) {
    ui.label(egui::RichText::new(text).color(t.text_dim).size(11.0));
}

fn dropdown<'a>(ui: &mut egui::Ui, id: &str, selected: &str, options: &'a [(&'a str, &'a str)], w: f32) -> Option<String> {
    let name = options.iter().find(|(v, _)| *v == selected).map(|(_, n)| *n).unwrap_or(selected);
    let mut picked: Option<String> = None;
    let cb = crate::legacy_dropdown::Dropdown::from_id_salt(id).selected_text(name).width(w).show_ui(ui, |ui| {
        for (v, n) in options {
            if ui.selectable_label(selected == *v, *n).clicked() {
                picked = Some(v.to_string());
            }
        }
    });
    let _ = cb;
    picked
}

fn refresh_status(app: &mut FilmcraftApp, now: f64) {
    if now - app.ui.auto_build.status_at < 1.0 {
        return;
    }
    app.ui.auto_build.status_at = now;
    if let Ok(v) = app.session.execute("autobuild.status", json!({})) {
        app.ui.auto_build.status = Some(v);
    }
}

fn fill_from_status(d: &mut AutoBuildDraft) {
    let Some(st) = d.status.clone() else { return };
    let p = st.get("prefs").cloned().unwrap_or(json!({}));
    let get = |k: &str, cur: &mut String| {
        if let Some(v) = p.get(k).and_then(|v| v.as_str())
            && !v.is_empty()
        {
            *cur = v.to_string();
        }
    };
    get("mode", &mut d.mode);
    get("styleId", &mut d.style_id);
    get("customFrag", &mut d.custom_frag);
    get("model", &mut d.model);
    get("size", &mut d.size);
    get("ratio", &mut d.ratio);
    if let Some(n) = p.get("imageCount").and_then(|v| v.as_u64()) {
        d.image_count = n;
    }
    if let Some(b) = p.get("captions").and_then(|v| v.as_bool()) {
        d.captions = b;
    }
    // keys are write-only over the command surface: never echoed back
    d.loaded = true;
}

fn save_prefs(app: &mut FilmcraftApp) {
    let d = app.ui.auto_build.clone();
    let params = json!({
        "mode": d.mode, "styleId": d.style_id, "customFrag": d.custom_frag,
        "model": d.model, "size": d.size, "ratio": d.ratio,
        "imageCount": d.image_count, "captions": d.captions,
        "groqKey": d.groq_key, "pexelsKey": d.pexels_key, "imageKeys": d.image_keys,
    });
    if let Err(e) = app.session.execute("autobuild.setPrefs", params) {
        app.ui.status = e.to_string();
    }
}

fn running_job(app: &FilmcraftApp) -> Option<u64> {
    app.session.jobs.iter().find(|j| j.label.starts_with("Auto-build") && j.result.lock().unwrap_or_else(|e| e.into_inner()).is_none()).map(|j| j.id)
}

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let body = Rect::from_min_max(egui::pos2(rect.min.x + PAD, rect.min.y + 8.0), egui::pos2(rect.max.x - PAD, rect.max.y - 8.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(body).id_salt("autobuild-body"));
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(&mut child, |ui| {
        ui.set_max_width(ui.available_width() - 6.0);
        let w = ui.available_width();
        let now = ui.input(|i| i.time);
        refresh_status(app, now);
        if !app.ui.auto_build.loaded {
            fill_from_status(&mut app.ui.auto_build);
        }
        let available = app.ui.auto_build.status.as_ref().and_then(|s| s.get("available")).and_then(|v| v.as_bool()).unwrap_or(false);
        let running = running_job(app);

        // ---- media mode ----
        label(ui, &t, "Scene media");
        if let Some(m) = dropdown(ui, "autobuild-mode", &app.ui.auto_build.mode.clone(), MODES, w) {
            app.ui.auto_build.mode = m;
        }
        ui.add_space(8.0);

        if app.ui.auto_build.mode == "ai-image" {
            label(ui, &t, "Image style");
            let st = styles();
            if let Some(s) = dropdown(ui, "autobuild-style", &app.ui.auto_build.style_id.clone(), &st, w) {
                app.ui.auto_build.style_id = s;
            }
            if app.ui.auto_build.style_id == "custom" {
                ui.add_space(4.0);
                let r = ui.add(
                    egui::TextEdit::singleline(&mut app.ui.auto_build.custom_frag)
                        .hint_text("Describe your style, e.g. chalkboard illustration")
                        .desired_width(w),
                );
                app.auto.add("autobuild.customFrag", r.rect, "Custom style");
            }
            ui.add_space(8.0);
            label(ui, &t, "Model");
            if let Some(m) = dropdown(ui, "autobuild-model", &app.ui.auto_build.model.clone(), MODELS, w) {
                app.ui.auto_build.model = m;
            }
            ui.add_space(8.0);
            label(ui, &t, "Resolution");
            if let Some(s) = dropdown(ui, "autobuild-size", &app.ui.auto_build.size.clone(), SIZES, w) {
                app.ui.auto_build.size = s;
            }
            ui.add_space(8.0);
            label(ui, &t, "Aspect");
            if let Some(r) = dropdown(ui, "autobuild-ratio", &app.ui.auto_build.ratio.clone(), RATIOS, w) {
                app.ui.auto_build.ratio = r;
            }
        }
        ui.add_space(8.0);

        // ---- options ----
        ui.horizontal(|ui| {
            label(ui, &t, "Images");
            let r = ui.add(egui::DragValue::new(&mut app.ui.auto_build.image_count).range(0..=500).speed(1));
            app.auto.add("autobuild.count", r.rect, "Image count (0 = auto)");
            ui.label(egui::RichText::new("0 = one per scene").color(t.text_faint).size(10.0));
        });
        let cap = ui.checkbox(&mut app.ui.auto_build.captions, "Create captions from transcript");
        app.auto.add("autobuild.captions", cap.rect, "Create captions");
        ui.add_space(10.0);

        // ---- provider keys ----
        let (hr, open) = crate::widgets::section_header(ui, egui::Id::unique("autobuild-keys"), "API keys", false, &t, true);
        let _ = hr;
        if open || true {
            ui.add_space(4.0);
            label(ui, &t, "Image keys (one per line)");
            let r = ui.add(egui::TextEdit::multiline(&mut app.ui.auto_build.image_keys).password(true).desired_rows(2).desired_width(w));
            app.auto.add("autobuild.keys", r.rect, "Image API keys");
            ui.add_space(6.0);
            ui.columns(2, |cols| {
                label(&mut cols[0], &t, "LLM key");
                let r0 = cols[0].add(egui::TextEdit::singleline(&mut app.ui.auto_build.groq_key).password(true).desired_width(f32::INFINITY));
                app.auto.add("autobuild.groq", r0.rect, "LLM API key");
                label(&mut cols[1], &t, "Stock key");
                let r1 = cols[1].add(egui::TextEdit::singleline(&mut app.ui.auto_build.pexels_key).password(true).desired_width(f32::INFINITY));
                app.auto.add("autobuild.pexels", r1.rect, "Stock API key");
            });
            ui.add_space(6.0);
            if ui.button("Save keys").clicked() {
                save_prefs(app);
                app.ui.auto_build.status_at = -10.0;
            }
        }
        ui.add_space(10.0);

        // ---- status / progress ----
        if let Some(job_id) = running {
            if let Some(j) = app.session.jobs.iter().find(|j| j.id == job_id) {
                let frac = j.progress.fraction();
                let status = j.progress.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
                ui.add(egui::ProgressBar::new(frac).desired_width(w));
                ui.label(egui::RichText::new(status).color(t.text_dim).size(11.0));
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        let _ = app.session.execute("autobuild.cancel", json!({}));
                    }
                });
            }
        } else {
            let last = app.ui.auto_build.status.as_ref().and_then(|s| s.get("last").cloned());
            if let Some(l) = last {
                let ok = l.get("ok").and_then(|v| v.as_u64()).unwrap_or(0);
                let failed = l.get("failed").and_then(|v| v.as_u64()).unwrap_or(0);
                let total = l.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
                ui.label(
                    egui::RichText::new(format!("{ok}/{total} scenes ready · {failed} failed"))
                        .color(if failed > 0 { t.danger } else { t.text_dim })
                        .size(11.0),
                );
            }
        }
        ui.add_space(8.0);

        // ---- actions ----
        let can_run = available && running.is_none() && app.session.state.active_sequence.is_some();
        if ui.add_enabled(can_run, egui::Button::new("Auto-build everything").min_size(vec2(w, 30.0))).clicked() {
            save_prefs(app);
            let d = app.ui.auto_build.clone();
            let params = json!({
                "mode": d.mode, "styleId": d.style_id, "customFrag": d.custom_frag,
                "model": d.model, "size": d.size, "ratio": d.ratio,
                "imageCount": d.image_count, "captions": d.captions,
            });
            match app.session.execute("autobuild.run", params) {
                Ok(_) => app.ui.auto_build.status_at = -10.0,
                Err(e) => app.ui.status = e.to_string(),
            }
        }
        let failed = app.ui.auto_build.status.as_ref().and_then(|s| s.get("last")).and_then(|l| l.get("failed")).and_then(|v| v.as_u64()).unwrap_or(0);
        if failed > 0 && running.is_none() && ui.add_enabled(available, egui::Button::new(format!("Retry failed ({failed})")).min_size(vec2(w, 26.0))).clicked()
        {
            match app.session.execute("autobuild.retry", json!({})) {
                Ok(_) => app.ui.auto_build.status_at = -10.0,
                Err(e) => app.ui.status = e.to_string(),
            }
        }
        if !available {
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Providers unavailable — rebuild with the `auto-build` feature.").color(t.danger).size(10.0));
        }
        if app.ui.auto_build.mode != "ai-image" {
            ui.add_space(4.0);
            ui.label(egui::RichText::new("Stock modes use the curated nature query packs (no LLM needed).").color(t.text_faint).size(10.0));
        }
    });
}
