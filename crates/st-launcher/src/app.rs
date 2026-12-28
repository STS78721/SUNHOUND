use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use egui::{
    Align, Color32, ColorImage, CornerRadius, FontId, Frame, Layout, Margin, RichText, ScrollArea,
    Stroke, TextureHandle, TextureOptions, vec2,
};

use crate::anim;
use crate::ini::{read_ini_settings, save_ini_settings};
use crate::manifest::{Palette, TitleManifest, blend, with_alpha};
use crate::pipeline::{
    InstallStatus, PipelineProgress, SharedProgress, backup_save_profile, inspect_install_status,
    launch_game_process, open_folder_native, reset_save_profile, spawn_prewarm_shaders,
    spawn_relink_pipeline, spawn_setup_pipeline, sync_runtime_assets,
};
use crate::updater::{
    SharedUpdateState, UpdateState, parse_github_owner_repo, spawn_check_update,
    spawn_check_update_silent, spawn_download_and_apply,
};
use crate::vulkan::{VulkanAdapter, enumerate_vulkan_adapters};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Play,
    Setup,
    Settings,
    Diagnostics,
}

impl Tab {
    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "setup" | "build" => Self::Setup,
            "settings" | "config" => Self::Settings,
            "diag" | "diagnostics" | "logs" => Self::Diagnostics,
            _ => Self::Play,
        }
    }
}

pub struct LauncherConfig {
    pub manifest: TitleManifest,
    pub manifest_path: PathBuf,
    pub root_dir: PathBuf,
    pub bundle_dir: PathBuf,
    pub initial_tab: Tab,
    pub screenshot_out: Option<PathBuf>,
}

pub struct LauncherApp {
    manifest: TitleManifest,
    manifest_path: PathBuf,
    root_dir: PathBuf,
    bundle_dir: PathBuf,
    pal: Palette,

    tab: Tab,
    settings: BTreeMap<String, String>,
    settings_dirty: bool,
    status_banner: Option<(String, bool)>,

    adapters: Vec<VulkanAdapter>,
    install: InstallStatus,
    dump_source: String,
    show_console: bool,
    progress: SharedProgress,
    update_state: SharedUpdateState,
    game_log_preview: String,

    icon_tex: Option<TextureHandle>,
    banner_tex: Option<TextureHandle>,
    textures_loaded: bool,

    // Live state tracking & UX polish (YATMB #49, SMPJ #2, #63)
    was_pipeline_running: bool,
    running_game: Option<std::process::Child>,
    gl_guard_cleared: bool,
    console_copied_until: f64,
    confirm_reset_save: bool,

    // Screenshot automation state
    screenshot_out: Option<PathBuf>,
    frame_count: u32,
    screenshot_requested: bool,
    screenshot_saved: bool,
}

impl LauncherApp {
    pub fn new(cfg: LauncherConfig) -> Self {
        let pal = cfg.manifest.palette();
        let ini_path = cfg.root_dir.join(&cfg.manifest.ini_name);
        let mut settings = cfg.manifest.clean_defaults();
        for (k, v) in read_ini_settings(&ini_path) {
            settings.insert(k, v);
        }
        if settings.get("lang").map(String::as_str).unwrap_or("").is_empty() {
            settings.insert("lang".to_owned(), "auto".to_owned());
        }

        let adapters = enumerate_vulkan_adapters();
        let sync_rep = sync_runtime_assets(&cfg.manifest, &cfg.root_dir, &cfg.bundle_dir).ok();
        let install = inspect_install_status(&cfg.manifest, &cfg.root_dir, &cfg.bundle_dir);
        let game_log_preview = read_latest_log_preview(&cfg.manifest, &cfg.root_dir);
        let status_banner = sync_rep.and_then(|r| {
            if r.translator_updated && install.game_built {
                Some((
                    format!(
                        "Synced Pure-Rust SM86 shader compiler ({}) and cleared {} stale cache file(s). Your saves & settings are untouched.",
                        r.new_xlate_id_short, r.stale_caches_cleared
                    ),
                    true,
                ))
            } else {
                None
            }
        });
        let update_state = Arc::new(Mutex::new(UpdateState::Idle));
        let auto_update_disabled = std::env::var("ST_NO_AUTO_UPDATE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if cfg.screenshot_out.is_none()
            && !auto_update_disabled
            && parse_github_owner_repo(&cfg.manifest.repo_url).is_some()
        {
            spawn_check_update_silent(cfg.manifest.clone(), Arc::clone(&update_state));
        }

        Self {
            manifest: cfg.manifest,
            manifest_path: cfg.manifest_path,
            root_dir: cfg.root_dir,
            bundle_dir: cfg.bundle_dir,
            pal,
            tab: cfg.initial_tab,
            settings,
            settings_dirty: false,
            status_banner,
            adapters,
            install,
            dump_source: String::new(),
            show_console: true,
            progress: Arc::new(Mutex::new(PipelineProgress::default())),
            update_state,
            game_log_preview,
            icon_tex: None,
            banner_tex: None,
            textures_loaded: false,
            was_pipeline_running: false,
            running_game: None,
            gl_guard_cleared: false,
            console_copied_until: 0.0,
            confirm_reset_save: false,
            screenshot_out: cfg.screenshot_out,
            frame_count: 0,
            screenshot_requested: false,
            screenshot_saved: false,
        }
    }

    fn apply_theme(&self, ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = self.pal.bg;
        visuals.window_fill = self.pal.panel;
        visuals.extreme_bg_color = self.pal.bg_deep;
        visuals.faint_bg_color = self.pal.raised;
        visuals.override_text_color = Some(self.pal.text);
        visuals.selection.bg_fill = with_alpha(self.pal.accent, 65);
        visuals.selection.stroke = Stroke::new(1.0_f32, self.pal.accent);

        visuals.widgets.noninteractive.bg_fill = self.pal.panel;
        visuals.widgets.noninteractive.weak_bg_fill = self.pal.panel;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, self.pal.line);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, self.pal.text_soft);
        visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

        visuals.widgets.inactive.bg_fill = self.pal.raised;
        visuals.widgets.inactive.weak_bg_fill = self.pal.raised;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, self.pal.line);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, self.pal.text);
        visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

        visuals.widgets.hovered.bg_fill = blend(self.pal.raised, self.pal.accent, 0.16);
        visuals.widgets.hovered.weak_bg_fill = blend(self.pal.raised, self.pal.accent, 0.16);
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.2_f32, self.pal.accent);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(7);

        visuals.widgets.active.bg_fill = blend(self.pal.raised, self.pal.accent, 0.28);
        visuals.widgets.active.weak_bg_fill = blend(self.pal.raised, self.pal.accent, 0.28);
        visuals.widgets.active.bg_stroke = Stroke::new(1.5_f32, self.pal.accent);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
        visuals.widgets.active.corner_radius = CornerRadius::same(7);

        ctx.set_visuals(visuals);

        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(12.0, 6.0);
        style.spacing.combo_width = 215.0;
        ctx.set_style(style);
    }

    fn load_textures_once(&mut self, ctx: &egui::Context) {
        if self.textures_loaded {
            return;
        }
        self.textures_loaded = true;
        let mut search_roots = vec![self.root_dir.clone(), self.bundle_dir.clone()];
        if let Some(mp) = self.manifest_path.parent() {
            search_roots.push(mp.to_path_buf());
            if let Some(p2) = mp.parent() {
                search_roots.push(p2.to_path_buf());
            }
        }
        if let Some(icon_path) = self
            .manifest
            .resolve_asset_path(&self.manifest.theme.icon_rel, &search_roots)
            && let Some(ci) = load_color_image(&icon_path)
        {
            self.icon_tex = Some(ctx.load_texture("title_icon", ci, TextureOptions::LINEAR));
        }
        if let Some(banner_path) = self
            .manifest
            .resolve_asset_path(&self.manifest.theme.banner_rel, &search_roots)
            && let Some(ci) = load_color_image(&banner_path)
        {
            self.banner_tex = Some(ctx.load_texture("title_banner", ci, TextureOptions::LINEAR));
        }
    }

    fn setting(&self, key: &str) -> String {
        self.settings.get(key).cloned().unwrap_or_default()
    }

    fn set_setting(&mut self, key: &str, value: String) {
        if self.settings.get(key).map(String::as_str) != Some(value.as_str()) {
            self.settings.insert(key.to_owned(), value);
            self.settings_dirty = true;
        }
    }

    fn save_current_settings(&mut self) {
        let mut out = self.settings.clone();
        if let Some(ores) = out.get("output_res").cloned() {
            out.insert("window_size".to_owned(), ores);
        }
        let ini_path = self.root_dir.join(&self.manifest.ini_name);
        match save_ini_settings(&ini_path, &out) {
            Ok(()) => {
                self.settings_dirty = false;
                self.install = inspect_install_status(&self.manifest, &self.root_dir, &self.bundle_dir);
                self.status_banner = Some((
                    format!("Saved settings to {}", self.manifest.ini_name),
                    true,
                ));
            }
            Err(e) => {
                self.status_banner = Some((format!("Failed to save INI: {e:#}"), false));
            }
        }
    }

    fn reload_settings_from_disk(&mut self) {
        let ini_path = self.root_dir.join(&self.manifest.ini_name);
        let mut settings = self.manifest.clean_defaults();
        for (k, v) in read_ini_settings(&ini_path) {
            settings.insert(k, v);
        }
        if settings.get("lang").map(String::as_str).unwrap_or("").is_empty() {
            settings.insert("lang".to_owned(), "auto".to_owned());
        }
        self.settings = settings;
        self.settings_dirty = false;
    }

    fn reset_to_clean_defaults(&mut self) {
        self.settings = self.manifest.clean_defaults();
        self.settings_dirty = true;
        self.save_current_settings();
        self.status_banner = Some(("Restored clean hardware-agnostic default profile.".to_owned(), true));
    }

    fn reload_settings(&mut self) {
        let ini_path = self.root_dir.join(&self.manifest.ini_name);
        let mut map = self.manifest.clean_defaults();
        for (k, v) in read_ini_settings(&ini_path) {
            map.insert(k, v);
        }
        if map.get("lang").map(String::as_str).unwrap_or("").is_empty() {
            map.insert("lang".to_owned(), "auto".to_owned());
        }
        self.settings = map;
        self.settings_dirty = false;
        self.install = inspect_install_status(&self.manifest, &self.root_dir, &self.bundle_dir);
    }

    fn active_gpu_summary(&self) -> String {
        let configured = self.setting("gpu_name");
        if !configured.is_empty() {
            return configured;
        }
        if let Some(first) = self.adapters.first() {
            format!("Auto -> {}", first.display_label())
        } else {
            "Auto (Default Vulkan GPU)".to_owned()
        }
    }

    fn draw_hero(&mut self, ui: &mut egui::Ui, t: f64) {
        let hero_h = 122.0;
        let (rect, _resp) = ui.allocate_exact_size(vec2(ui.available_width(), hero_h), egui::Sense::hover());
        let painter = ui.painter_at(rect);

        anim::paint_hero_banner(&painter, rect, &self.manifest.theme.animation_style, &self.pal, t);

        // Right floating emblem/banner graphic with smooth bobbing animation
        if let Some(tex) = &self.banner_tex {
            let bob = (t as f32 * 1.9).sin() * 3.5;
            let sz = vec2(84.0, 84.0);
            let center = egui::pos2(rect.right() - 88.0, rect.center().y - 3.0 + bob);
            // Soft shadow under floating emblem
            painter.circle_filled(
                egui::pos2(center.x, rect.bottom() - 16.0),
                18.0,
                with_alpha(Color32::BLACK, 42),
            );
            let img_rect = egui::Rect::from_center_size(center, sz);
            painter.image(
                tex.id(),
                img_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Left title icon + typography + status pills
        let mut text_x = rect.left() + 24.0;
        if let Some(icon) = &self.icon_tex {
            let icon_rect = egui::Rect::from_min_size(
                egui::pos2(rect.left() + 22.0, rect.top() + 23.0),
                vec2(74.0, 74.0),
            );
            // Subtle glowing icon frame
            let glow_rect = icon_rect.expand(3.0);
            painter.rect_filled(glow_rect, CornerRadius::same(14), with_alpha(self.pal.bg_deep, 175));
            painter.rect_stroke(
                glow_rect,
                CornerRadius::same(14),
                Stroke::new(1.5_f32, with_alpha(self.pal.accent, 150)),
                egui::StrokeKind::Inside,
            );
            painter.image(
                icon.id(),
                icon_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
            text_x = icon_rect.right() + 18.0;
        }

        // Title + Version badge
        let title_pos = egui::pos2(text_x, rect.top() + 20.0);
        let title_galley = painter.layout_no_wrap(
            self.manifest.display_name.clone(),
            FontId::proportional(24.0),
            self.pal.text,
        );
        let title_w = title_galley.size().x;
        painter.galley(title_pos, title_galley, self.pal.text);

        let ver_text = if self.manifest.display_version.is_empty() {
            format!("v{}", self.manifest.port_version)
        } else {
            format!("v{}  ·  Game {}", self.manifest.port_version, self.manifest.display_version)
        };
        let badge_pos = egui::pos2(text_x + title_w + 12.0, rect.top() + 26.0);
        let ver_galley = painter.layout_no_wrap(ver_text, FontId::proportional(11.5), self.pal.accent_secondary);
        let badge_rect = egui::Rect::from_min_size(
            egui::pos2(badge_pos.x - 8.0, badge_pos.y - 3.0),
            vec2(ver_galley.size().x + 16.0, ver_galley.size().y + 6.0),
        );
        painter.rect_filled(badge_rect, CornerRadius::same(10), with_alpha(self.pal.bg_deep, 195));
        painter.rect_stroke(
            badge_rect,
            CornerRadius::same(10),
            Stroke::new(1.0_f32, with_alpha(self.pal.accent_secondary, 145)),
            egui::StrokeKind::Inside,
        );
        painter.galley(badge_pos, ver_galley, self.pal.accent_secondary);

        // Subtitle
        painter.text(
            egui::pos2(text_x, rect.top() + 54.0),
            egui::Align2::LEFT_TOP,
            &self.manifest.subtitle,
            FontId::proportional(12.5),
            self.pal.text_soft,
        );

        // 4 Live Status Pills: ExeFS, RomFS, Game Built, Shaders Ready
        let pills = [
            ("ExeFS", self.install.exefs_ready),
            ("RomFS", self.install.romfs_ready),
            ("Game Built", self.install.game_built),
            ("Shaders", self.install.shaders_ready),
        ];
        let mut px = text_x;
        let py = rect.top() + 82.0;
        for (label, ok) in pills {
            let dot_col = if ok { self.pal.ok } else { self.pal.warn };
            let txt = if ok { format!("{label}: Ready") } else { format!("{label}: Pending") };
            let galley = painter.layout_no_wrap(txt, FontId::proportional(11.0), self.pal.text);
            let pill_w = galley.size().x + 26.0;
            let pill_rect = egui::Rect::from_min_size(egui::pos2(px, py), vec2(pill_w, 23.0));
            painter.rect_filled(pill_rect, CornerRadius::same(11), with_alpha(self.pal.bg_deep, 195));
            painter.rect_stroke(
                pill_rect,
                CornerRadius::same(11),
                Stroke::new(1.0_f32, with_alpha(dot_col, 130)),
                egui::StrokeKind::Inside,
            );
            painter.circle_filled(egui::pos2(px + 10.5, py + 11.5), 4.0, dot_col);
            painter.galley(egui::pos2(px + 19.0, py + 4.5), galley, self.pal.text);
            px += pill_w + 8.0;
        }
    }

    fn draw_nav_bar(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(self.pal.panel)
            .stroke(Stroke::new(1.0_f32, self.pal.line))
            .inner_margin(Margin::symmetric(16, 7))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let tabs = [
                        (Tab::Play, "Play & Overview"),
                        (Tab::Setup, "Setup & Build"),
                        (Tab::Settings, "Settings"),
                        (Tab::Diagnostics, "Diagnostics & Logs"),
                    ];
                    for (tab_id, label) in tabs {
                        let active = self.tab == tab_id;
                        let fill = if active {
                            with_alpha(self.pal.accent, 34)
                        } else {
                            Color32::TRANSPARENT
                        };
                        let stroke = if active {
                            Stroke::new(1.2_f32, self.pal.accent)
                        } else {
                            Stroke::NONE
                        };
                        let text_col = if active { self.pal.accent } else { self.pal.text_soft };
                        let btn = egui::Button::new(RichText::new(label).strong().size(13.0).color(text_col))
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(7))
                            .min_size(vec2(0.0, 28.0));
                        if ui.add(btn).clicked() {
                            self.tab = tab_id;
                            self.confirm_reset_save = false;
                            if tab_id == Tab::Diagnostics {
                                self.game_log_preview =
                                    read_latest_log_preview(&self.manifest, &self.root_dir);
                            }
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let profile_txt = if self.install.ini_exists {
                            format!("{} active", self.manifest.ini_name)
                        } else {
                            "Clean Default Profile".to_owned()
                        };
                        let badge_col = if self.settings_dirty {
                            self.pal.warn
                        } else {
                            self.pal.accent
                        };
                        Frame::new()
                            .fill(self.pal.bg_deep)
                            .stroke(Stroke::new(1.0_f32, with_alpha(badge_col, 130)))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(10, 4))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(if self.settings_dirty {
                                        "Unsaved Changes"
                                    } else {
                                        &profile_txt
                                    })
                                    .size(11.5)
                                    .strong()
                                    .color(badge_col),
                                );
                            });

                        let upd_snap = self
                            .update_state
                            .lock()
                            .map(|u| u.clone())
                            .unwrap_or(UpdateState::Idle);
                        let (upd_lbl, upd_enabled) = match &upd_snap {
                            UpdateState::Checking => ("Checking...".to_owned(), false),
                            UpdateState::Downloading { .. } => ("Updating...".to_owned(), false),
                            UpdateState::Available(info) => (format!("Update {} Ready!", info.tag), true),
                            UpdateState::UpToDate { .. } => ("Up to Date".to_owned(), true),
                            _ => ("Check Updates".to_owned(), true),
                        };
                        let upd_col = if matches!(upd_snap, UpdateState::Available(_)) {
                            self.pal.accent_secondary
                        } else {
                            self.pal.text_soft
                        };
                        let upd_btn = egui::Button::new(
                            RichText::new(upd_lbl).strong().size(11.5).color(upd_col),
                        )
                        .fill(self.pal.bg_deep)
                        .stroke(Stroke::new(1.0_f32, with_alpha(upd_col, 130)))
                        .corner_radius(CornerRadius::same(10));
                        if ui.add_enabled(upd_enabled, upd_btn).clicked() {
                            match upd_snap {
                                UpdateState::Available(info) => {
                                    spawn_download_and_apply(
                                        self.manifest.clone(),
                                        self.root_dir.clone(),
                                        info,
                                        Arc::clone(&self.update_state),
                                    );
                                }
                                _ => {
                                    spawn_check_update(
                                        self.manifest.clone(),
                                        Arc::clone(&self.update_state),
                                    );
                                }
                            }
                        }
                    });
                });
            });
    }

    fn card_frame(&self) -> Frame {
        Frame::new()
            .fill(with_alpha(self.pal.panel, 236))
            .stroke(Stroke::new(1.0_f32, self.pal.line))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(14))
    }

    fn draw_play_tab(&mut self, ui: &mut egui::Ui, t: f64) {
        let prog_snapshot = self.progress.lock().map(|p| p.clone()).unwrap_or_default();

        // Action Deck Card
        self.card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("LAUNCH & PIPELINE DECK")
                        .strong()
                        .size(12.0)
                        .color(self.pal.accent),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let state_str = if self.install.game_built {
                        format!("{} is built and ready to launch", self.manifest.platform_exe_name())
                    } else {
                        format!(
                            "Dump required — select your {} dump or .nup to build {}",
                            self.manifest.display_name,
                            self.manifest.platform_exe_name()
                        )
                    };
                    ui.label(
                        RichText::new(state_str)
                            .size(12.0)
                            .color(if self.install.game_built {
                                self.pal.ok
                            } else {
                                self.pal.text_soft
                            }),
                    );
                });
            });

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                // Big Primary PLAY button
                let pulse = 0.5 + 0.5 * (t as f32 * 3.0).sin();
                let play_enabled = self.install.game_built && !prog_snapshot.running;
                let play_fill = if play_enabled {
                    blend(self.pal.accent, Color32::WHITE, 0.08 * pulse)
                } else {
                    blend(self.pal.raised, self.pal.accent, 0.10)
                };
                let play_text_col = if play_enabled {
                    Color32::from_rgb(8, 18, 12)
                } else {
                    self.pal.text_dim
                };
                let play_label = format!("PLAY {}", self.manifest.display_name.to_uppercase());
                let play_btn = egui::Button::new(
                    RichText::new(play_label)
                        .strong()
                        .size(14.0)
                        .color(play_text_col),
                )
                .fill(play_fill)
                .stroke(Stroke::new(
                    1.5_f32,
                    if play_enabled {
                        self.pal.accent_secondary
                    } else {
                        self.pal.line
                    },
                ))
                .corner_radius(CornerRadius::same(8))
                .min_size(vec2(235.0, 42.0));

                if ui.add_enabled(play_enabled, play_btn).clicked() {
                    if self.settings_dirty {
                        self.save_current_settings();
                    }
                    match launch_game_process(&self.manifest, &self.root_dir, &self.bundle_dir) {
                        Ok(child) => {
                            self.running_game = Some(child);
                            self.status_banner = Some((
                                format!("Launched {}", self.manifest.platform_exe_name()),
                                true,
                            ));
                        }
                        Err(e) => {
                            self.status_banner = Some((format!("{e:#}"), false));
                        }
                    }
                }

                // 1-click UPDATE & RELINK button when runtime/version updated on an existing install
                if self.install.game_needs_relink {
                    let relink_btn = egui::Button::new(
                        RichText::new(format!("UPDATE & RELINK v{}", self.manifest.port_version))
                            .strong()
                            .size(12.5)
                            .color(Color32::from_rgb(8, 18, 12)),
                    )
                    .fill(self.pal.accent_secondary)
                    .corner_radius(CornerRadius::same(8))
                    .min_size(vec2(195.0, 42.0));
                    if ui.add_enabled(!prog_snapshot.running, relink_btn).clicked() {
                        spawn_relink_pipeline(
                            self.manifest.clone(),
                            self.root_dir.clone(),
                            self.bundle_dir.clone(),
                            Arc::clone(&self.progress),
                        );
                        self.tab = Tab::Setup;
                    }
                }

                // SETUP / BUILD GAME button
                let setup_btn = egui::Button::new(
                    RichText::new("SETUP / BUILD GAME")
                        .strong()
                        .size(12.5)
                        .color(if !self.install.game_built {
                            Color32::from_rgb(8, 18, 12)
                        } else {
                            self.pal.text
                        }),
                )
                .fill(if !self.install.game_built {
                    self.pal.accent
                } else {
                    self.pal.raised
                })
                .corner_radius(CornerRadius::same(8))
                .min_size(vec2(175.0, 42.0));
                if ui.add_enabled(!prog_snapshot.running, setup_btn).clicked() {
                    self.tab = Tab::Setup;
                }

                // PREWARM SHADERS button
                let prewarm_btn = egui::Button::new(
                    RichText::new("PREWARM SHADERS")
                        .strong()
                        .size(12.5)
                        .color(self.pal.text),
                )
                .fill(self.pal.raised)
                .corner_radius(CornerRadius::same(8))
                .min_size(vec2(158.0, 42.0));
                if ui
                    .add_enabled(self.install.game_built && !prog_snapshot.running, prewarm_btn)
                    .clicked()
                {
                    spawn_prewarm_shaders(
                        self.manifest.clone(),
                        self.root_dir.clone(),
                        self.bundle_dir.clone(),
                        Arc::clone(&self.progress),
                    );
                    self.tab = Tab::Setup;
                }

                // OPEN FOLDER button
                let open_btn = egui::Button::new(
                    RichText::new("OPEN FOLDER")
                        .strong()
                        .size(12.5)
                        .color(self.pal.text),
                )
                .fill(self.pal.raised)
                .corner_radius(CornerRadius::same(8))
                .min_size(vec2(126.0, 42.0));
                if ui.add(open_btn).clicked() {
                    open_folder_native(&self.root_dir);
                }

                // LOGS button
                let logs_btn = egui::Button::new(
                    RichText::new("LOGS")
                        .strong()
                        .size(12.5)
                        .color(self.pal.text_soft),
                )
                .fill(self.pal.raised)
                .corner_radius(CornerRadius::same(8))
                .min_size(vec2(76.0, 42.0));
                if ui.add(logs_btn).clicked() {
                    self.game_log_preview = read_latest_log_preview(&self.manifest, &self.root_dir);
                    self.tab = Tab::Diagnostics;
                }
            });

            if prog_snapshot.running {
                ui.add_space(8.0);
                ui.add(
                    egui::ProgressBar::new(prog_snapshot.progress)
                        .text(&prog_snapshot.stage)
                        .animate(true)
                        .fill(self.pal.accent),
                );
            }
        });

        ui.add_space(10.0);

        // Two-column body: Quick Settings (left) + Active Hardware & Clean Defaults (right)
        let card_min_h = 266.0_f32;
        ui.columns(2, |cols| {
            // Left: Quick Configuration
            self.card_frame().show(&mut cols[0], |ui| {
                ui.set_min_height(card_min_h);
                ui.label(
                    RichText::new("QUICK CONFIGURATION")
                        .strong()
                        .size(12.0)
                        .color(self.pal.accent),
                );
                ui.add_space(6.0);

                // Game Language selector
                self.draw_language_row(ui, "quick_lang");
                ui.add_space(4.0);

                // Graphics Adapter selector
                self.draw_gpu_adapter_row(ui, "quick_gpu");
                ui.add_space(4.0);

                // Display Mode (Windowed / Borderless / Fullscreen)
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Display Mode").strong().size(12.5));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let cur = self.setting("fullscreen");
                        for (val, lbl) in [("1", "Fullscreen"), ("2", "Borderless"), ("0", "Windowed")] {
                            let sel = cur == val || (val == "0" && cur != "1" && cur != "2");
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lbl)
                                            .size(11.5)
                                            .color(if sel { Color32::from_rgb(8, 18, 12) } else { self.pal.text }),
                                    )
                                    .fill(if sel { self.pal.accent } else { self.pal.raised })
                                    .min_size(vec2(72.0, 24.0)),
                                )
                                .clicked()
                            {
                                self.set_setting("fullscreen", val.to_owned());
                            }
                        }
                    });
                });
                ui.add_space(4.0);

                // V-Sync / Present selector
                ui.horizontal(|ui| {
                    ui.label(RichText::new("V-Sync / Present").strong().size(12.5));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let cur = self.setting("vk_present");
                        for (val, lbl) in [
                            ("immediate", "Immediate"),
                            ("fifo", "V-Sync"),
                            ("mailbox", "Mailbox"),
                        ] {
                            let sel = cur.eq_ignore_ascii_case(val);
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lbl)
                                            .size(11.5)
                                            .color(if sel { Color32::from_rgb(8, 18, 12) } else { self.pal.text }),
                                    )
                                    .fill(if sel { self.pal.accent } else { self.pal.raised })
                                    .min_size(vec2(72.0, 24.0)),
                                )
                                .clicked()
                            {
                                self.set_setting("vk_present", val.to_owned());
                            }
                        }
                    });
                });
                ui.add_space(4.0);

                // Internal Resolution
                self.draw_combo_setting(
                    ui,
                    "quick_res",
                    "Internal Resolution",
                    "resolution",
                    &[
                        ("original", "Original (Console)"),
                        ("720", "720p"),
                        ("900", "900p"),
                        ("1080", "1080p (Full HD)"),
                        ("1440", "1440p (QHD)"),
                        ("2160", "2160p (Native 4K)"),
                        ("3456", "3456p (Native 6K)"),
                        ("4320", "4320p (Native 8K)"),
                    ][..if self.manifest.features.hires { 8 } else { 6 }],
                );
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    let save_btn = egui::Button::new(
                        RichText::new("SAVE TO INI")
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(8, 18, 12)),
                    )
                    .fill(self.pal.accent)
                    .min_size(vec2(110.0, 30.0));
                    if ui.add(save_btn).clicked() {
                        self.save_current_settings();
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("RESET DEFAULTS").size(11.5))
                                .min_size(vec2(115.0, 30.0)),
                        )
                        .clicked()
                    {
                        self.reset_to_clean_defaults();
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new(RichText::new("All Settings ->").size(11.5)))
                            .clicked()
                        {
                            self.tab = Tab::Settings;
                        }
                    });
                });
            });

            // Right: Active Hardware & Clean Baseline Summary
            self.card_frame().show(&mut cols[1], |ui| {
                ui.set_min_height(card_min_h);
                ui.label(
                    RichText::new("HARDWARE & TITLE MANIFEST")
                        .strong()
                        .size(12.0)
                        .color(self.pal.accent),
                );
                ui.add_space(6.0);

                let gpu_txt = self.active_gpu_summary();
                let lang_txt = self
                    .manifest
                    .language_label(&self.setting("lang"))
                    .to_owned();
                let mod_txt = format!(
                    "{} modules ({})",
                    self.manifest.modules.len(),
                    self.manifest.modules.join(", ")
                );
                let recomp_txt = if self.install.st_recomp_path.is_some() {
                    "Detected (Native Rust)".to_owned()
                } else {
                    "Not found in bundle".to_owned()
                };

                self.draw_kv_row(ui, "Vulkan GPU", &gpu_txt, self.pal.text);
                self.draw_kv_row(ui, "Game Language", &lang_txt, self.pal.accent_secondary);
                self.draw_kv_row(ui, "Title ID", &self.manifest.title_id, self.pal.text_soft);
                self.draw_kv_row(ui, "NSO Modules", &mod_txt, self.pal.text_soft);
                self.draw_kv_row(
                    ui,
                    "Supported Locales",
                    &format!("{} languages (+ Auto)", self.manifest.supported_languages.len().saturating_sub(1)),
                    self.pal.text_soft,
                );
                self.draw_kv_row(
                    ui,
                    "Toolchain",
                    &recomp_txt,
                    if self.install.st_recomp_path.is_some() {
                        self.pal.ok
                    } else {
                        self.pal.warn
                    },
                );

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);
                ui.label(
                    RichText::new("CLEAN CLIENT DEFAULTS")
                        .strong()
                        .size(11.0)
                        .color(self.pal.accent_secondary),
                );
                ui.add_space(2.0);
                ui.label(
                    RichText::new(
                        "Starts on a hardware-agnostic baseline: 1920x1080 Windowed, Original internal resolution, FSR upscaling, V-Sync (FIFO) present, Auto system language, and Auto Vulkan discrete GPU selection. Press F1 in-game anytime for live settings.",
                    )
                    .size(11.5)
                    .color(self.pal.text_dim),
                );
            });
        });
    }

    fn draw_setup_tab(&mut self, ui: &mut egui::Ui) {
        let prog_snapshot = self.progress.lock().map(|p| p.clone()).unwrap_or_default();

        self.card_frame().show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "ONE-STEP BUILD PIPELINE  ·  {}",
                    self.manifest.display_name.to_uppercase()
                ))
                .strong()
                .size(12.5)
                .color(self.pal.accent),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "No copyrighted game files are bundled. Select your legally dumped Switch 2 .nup package or dump folder containing exefs/ and romfs/. SteelTemple verifies SHA-256 hashes, packs RomFS, lifts all static NSO modules via st-recomp, and builds the native PC executable locally.",
                )
                .size(12.0)
                .color(self.pal.text_soft),
            );

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Dump / .NUP Path:").strong().size(12.5));
                ui.add(
                    egui::TextEdit::singleline(&mut self.dump_source)
                        .hint_text("Select a .nup file or dump folder (exefs/ + romfs/)...")
                        .desired_width(ui.available_width() - 235.0),
                );
                if ui.button("Pick .NUP").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Switch 2 NUP Container", &["nup"])
                        .pick_file()
                {
                    self.dump_source = path.display().to_string();
                }
                if ui.button("Pick Folder").clicked()
                    && let Some(path) = rfd::FileDialog::new().pick_folder()
                {
                    self.dump_source = path.display().to_string();
                }
            });

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Required Modules:").size(11.5).color(self.pal.text_dim));
                for m in &self.manifest.modules {
                    let present = self.root_dir.join("exefs").join(m).is_file();
                    let col = if present { self.pal.ok } else { self.pal.text_dim };
                    Frame::new()
                        .fill(self.pal.bg_deep)
                        .stroke(Stroke::new(1.0_f32, with_alpha(col, 110)))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(7, 2))
                        .show(ui, |ui| {
                            ui.label(RichText::new(m).monospace().size(11.0).color(col));
                        });
                }
            });

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let can_start = !prog_snapshot.running && !self.dump_source.trim().is_empty();
                let start_btn = egui::Button::new(
                    RichText::new("RUN SETUP & BUILD GAME")
                        .strong()
                        .size(13.0)
                        .color(if can_start {
                            Color32::from_rgb(8, 18, 12)
                        } else {
                            self.pal.text_dim
                        }),
                )
                .fill(if can_start { self.pal.accent } else { self.pal.raised })
                .min_size(vec2(210.0, 36.0));
                if ui.add_enabled(can_start, start_btn).clicked() {
                    spawn_setup_pipeline(
                        self.manifest.clone(),
                        self.root_dir.clone(),
                        self.bundle_dir.clone(),
                        PathBuf::from(self.dump_source.trim()),
                        Arc::clone(&self.progress),
                    );
                }

                let prewarm_btn = egui::Button::new(RichText::new("PREWARM SHADERS").strong().size(12.0))
                    .min_size(vec2(150.0, 36.0));
                if ui
                    .add_enabled(self.install.game_built && !prog_snapshot.running, prewarm_btn)
                    .clicked()
                {
                    spawn_prewarm_shaders(
                        self.manifest.clone(),
                        self.root_dir.clone(),
                        self.bundle_dir.clone(),
                        Arc::clone(&self.progress),
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.checkbox(&mut self.show_console, "Show Console Output");
                });
            });

            ui.add_space(8.0);
            ui.add(
                egui::ProgressBar::new(prog_snapshot.progress)
                    .text(
                        RichText::new(&prog_snapshot.stage).color(
                            if prog_snapshot.progress >= 0.45 {
                                Color32::from_rgb(8, 18, 12)
                            } else {
                                self.pal.text
                            },
                        ),
                    )
                    .animate(prog_snapshot.running)
                    .fill(self.pal.accent),
            );
            if !prog_snapshot.running && prog_snapshot.progress >= 0.99 {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let ok = prog_snapshot.last_error.is_none();
                    ui.label(
                        RichText::new(if ok {
                            format!("Done: {}", prog_snapshot.stage)
                        } else {
                            prog_snapshot.stage.clone()
                        })
                        .strong()
                        .size(12.0)
                        .color(if ok { self.pal.ok } else { self.pal.warn }),
                    );
                    if self.install.game_built {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let play_now = egui::Button::new(
                                RichText::new(format!("Play {}", self.manifest.display_name))
                                    .strong()
                                    .size(11.5)
                                    .color(Color32::from_rgb(8, 18, 12)),
                            )
                            .fill(self.pal.accent)
                            .corner_radius(CornerRadius::same(6));
                            if ui.add(play_now).clicked() {
                                if self.settings_dirty {
                                    self.save_current_settings();
                                }
                                match launch_game_process(
                                    &self.manifest,
                                    &self.root_dir,
                                    &self.bundle_dir,
                                ) {
                                    Ok(child) => {
                                        self.running_game = Some(child);
                                        self.status_banner = Some((
                                            format!(
                                                "Launched {}",
                                                self.manifest.platform_exe_name()
                                            ),
                                            true,
                                        ));
                                    }
                                    Err(e) => {
                                        self.status_banner = Some((format!("{e:#}"), false));
                                    }
                                }
                            }
                        });
                    }
                });
            }
        });

        if self.show_console {
            ui.add_space(10.0);
            self.card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("BUILD CONSOLE OUTPUT")
                            .strong()
                            .size(11.5)
                            .color(self.pal.accent_secondary),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Clear").clicked()
                            && let Ok(mut p) = self.progress.lock()
                        {
                            p.logs.clear();
                        }
                        let now_t = ui.ctx().input(|i| i.time);
                        let copy_lbl = if now_t < self.console_copied_until {
                            "Copied!"
                        } else {
                            "Copy"
                        };
                        if ui
                            .add_enabled(!prog_snapshot.logs.is_empty(), egui::Button::new(RichText::new(copy_lbl).size(11.5)))
                            .clicked()
                        {
                            ui.ctx().copy_text(prog_snapshot.logs.join("\n"));
                            self.console_copied_until = now_t + 2.0;
                        }
                    });
                });
                ui.add_space(4.0);
                Frame::new()
                    .fill(self.pal.bg_deep)
                    .stroke(Stroke::new(1.0_f32, self.pal.line))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .max_height(210.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                if prog_snapshot.logs.is_empty() {
                                    ui.label(
                                        RichText::new("Ready. Select a dump or .nup file above to begin.")
                                            .monospace()
                                            .size(11.5)
                                            .color(self.pal.text_dim),
                                    );
                                } else {
                                    for line in &prog_snapshot.logs {
                                        let col = if line.starts_with("ERROR") {
                                            self.pal.bad
                                        } else if line.starts_with("==>") {
                                            self.pal.accent
                                        } else {
                                            self.pal.text_soft
                                        };
                                        ui.label(RichText::new(line).monospace().size(11.0).color(col));
                                    }
                                }
                            });
                    });
            });
        }
    }

    fn draw_settings_tab(&mut self, ui: &mut egui::Ui) {
        ScrollArea::vertical().show(ui, |ui| {
            ui.columns(2, |cols| {
                // Left card: Display & Graphics
                self.card_frame().show(&mut cols[0], |ui| {
                    ui.label(
                        RichText::new("DISPLAY & GRAPHICS")
                            .strong()
                            .size(12.0)
                            .color(self.pal.accent),
                    );
                    ui.add_space(6.0);

                    self.draw_gpu_adapter_row(ui, "set_gpu");
                    self.draw_combo_setting(
                        ui,
                        "set_res",
                        "Internal Resolution",
                        "resolution",
                        &[
                            ("original", "Original (Console)"),
                            ("720", "720p"),
                            ("900", "900p"),
                            ("1080", "1080p"),
                            ("1440", "1440p"),
                            ("2160", "2160p (4K)"),
                            ("3456", "3456p (6K)"),
                            ("4320", "4320p (8K)"),
                        ][..if self.manifest.features.hires { 8 } else { 6 }],
                    );
                    self.draw_combo_setting(
                        ui,
                        "set_ores",
                        "Output / Window Size",
                        "output_res",
                        &[
                            ("1280x720", "1280x720 (720p)"),
                            ("1280x800", "1280x800 (16:10 Deck)"),
                            ("1600x900", "1600x900"),
                            ("1920x1080", "1920x1080 (1080p)"),
                            ("2560x1080", "2560x1080 (21:9 UW)"),
                            ("2560x1440", "2560x1440 (1440p)"),
                            ("3440x1440", "3440x1440 (21:9 UW)"),
                            ("3840x1080", "3840x1080 (32:9 SUW)"),
                            ("5120x1440", "5120x1440 (32:9 SUW)"),
                            ("3840x2160", "3840x2160 (4K)"),
                            ("7680x2160", "7680x2160 (32:9 SUW)"),
                            ("6144x3456", "6144x3456 (6K)"),
                            ("7680x4320", "7680x4320 (8K)"),
                        ],
                    );
                    let aspect_choices: &[(&str, &str)] = if self.manifest.features.hud_position {
                        &[
                            ("fit", "Fit 16:9 (Default)"),
                            ("auto", "Auto (Match Display)"),
                            ("window", "Window (Hor+/Vert+)"),
                            ("16:9", "16:9 Widescreen"),
                            ("21:9", "21:9 Ultrawide"),
                            ("32:9", "32:9 Super Ultrawide"),
                            ("16:10", "16:10 (Steam Deck)"),
                            ("stretch", "Stretch"),
                        ]
                    } else {
                        &[
                            ("fit", "Fit 16:9 (Default)"),
                            ("stretch", "Stretch"),
                        ]
                    };
                    self.draw_combo_setting(
                        ui,
                        "set_aspect",
                        "Aspect Ratio",
                        "aspect",
                        aspect_choices,
                    );
                    if self.manifest.features.hud_position {
                        self.draw_combo_setting(
                            ui,
                            "set_hud_pos",
                            "HUD Position",
                            "hud_position",
                            &[
                                ("16:9", "Centred 16:9 Area (Default)"),
                                ("edges", "Screen Edges & Corners"),
                            ],
                        );
                    }
                    self.draw_combo_setting(
                        ui,
                        "set_fs",
                        "Window Mode",
                        "fullscreen",
                        &[("0", "Windowed"), ("2", "Borderless"), ("1", "Fullscreen")],
                    );
                    if self.manifest.features.hdr {
                        self.draw_combo_setting(
                            ui,
                            "set_hdr",
                            "HDR Output",
                            "hdr",
                            &[("off", "Off"), ("on", "On (HDR10)")],
                        );
                        self.draw_combo_setting(
                            ui,
                            "set_hdr_peak",
                            "HDR Peak Brightness",
                            "hdr_peak",
                            &[
                                ("400", "400 nits"),
                                ("600", "600 nits"),
                                ("800", "800 nits"),
                                ("1000", "1000 nits"),
                                ("1500", "1500 nits"),
                                ("2000", "2000 nits"),
                                ("4000", "4000 nits"),
                            ],
                        );
                    }
                    if self.manifest.features.stereo {
                        self.draw_combo_setting(
                            ui,
                            "set_stereo",
                            "Stereoscopic 3D",
                            "stereo",
                            &[
                                ("off", "Off"),
                                ("sbs", "Side by Side"),
                                ("ou", "Over/Under"),
                                ("leia", "LeiaSR Display (Glasses-Free)"),
                            ],
                        );
                        self.draw_combo_setting(
                            ui,
                            "set_stereo_depth",
                            "3D Depth",
                            "stereo_depth",
                            &[
                                ("20", "20 (Subtle)"),
                                ("40", "40 (Default)"),
                                ("60", "60"),
                                ("80", "80"),
                                ("100", "100 (Strong)"),
                            ],
                        );
                        self.draw_combo_setting(
                            ui,
                            "set_stereo_convergence",
                            "3D Convergence",
                            "stereo_convergence",
                            &[
                                ("50", "50% (Behind the Screen)"),
                                ("75", "75%"),
                                ("100", "100% (Default)"),
                                ("150", "150%"),
                                ("200", "200% (Out of the Screen)"),
                            ],
                        );
                    }
                    if self.manifest.features.dlss {
                        let up_opts: &[(&str, &str)] = if self.manifest.features.fsr4 {
                            #[cfg(windows)]
                            {
                                &[
                                    ("fsr", "AMD FSR 1.0 (Default)"),
                                    ("fsr4", "AMD FSR 4 (4.1.2 ML)"),
                                    ("fsr3", "AMD FSR 3.1 (Temporal)"),
                                    ("dlss", "NVIDIA DLSS (Streamline)"),
                                    ("xess", "Intel XeSS 2"),
                                    ("nis", "NVIDIA NIS"),
                                    ("mako", "MAKO Scaler"),
                                    ("bilinear", "Bilinear"),
                                    ("off", "Off (Native)"),
                                ]
                            }
                            #[cfg(not(windows))]
                            {
                                &[
                                    ("fsr", "AMD FSR 1.0 (Default)"),
                                    ("fsr4", "AMD FSR 4 (4.1.2 ML / Steam Deck)"),
                                    ("fsr3", "AMD FSR 3.1 (Temporal)"),
                                    ("nis", "NVIDIA NIS"),
                                    ("mako", "MAKO Scaler"),
                                    ("bilinear", "Bilinear"),
                                    ("off", "Off (Native)"),
                                ]
                            }
                        } else if self.manifest.features.nis_mako {
                            &[
                                ("fsr", "AMD FSR 1.0 (Default)"),
                                ("dlss", "NVIDIA DLSS (Streamline)"),
                                ("nis", "NVIDIA NIS"),
                                ("mako", "MAKO Scaler"),
                                ("bilinear", "Bilinear"),
                                ("off", "Off (Native)"),
                            ]
                        } else if self.manifest.features.xess {
                            &[
                                ("off", "Off (Native)"),
                                ("fsr", "AMD FSR 1.0"),
                                ("dlss", "NVIDIA DLSS"),
                                ("xess", "Intel XeSS"),
                                ("bilinear", "Bilinear"),
                            ]
                        } else {
                            &[
                                ("off", "Off (Native)"),
                                ("dlss", "NVIDIA DLSS"),
                                ("smrs", "Nodix SMRS"),
                                ("fsr", "AMD FSR 1"),
                                ("bilinear", "Bilinear"),
                            ]
                        };
                        self.draw_combo_setting(ui, "set_up", "Upscaler", "upscaler", up_opts);
                    } else {
                        self.draw_combo_setting(
                            ui,
                            "set_up",
                            "Upscaler",
                            "upscaler",
                            &[
                                ("fsr", "AMD FSR 1.0"),
                                ("nis", "NVIDIA NIS"),
                                ("mako", "MAKO Scaler"),
                                ("bilinear", "Bilinear"),
                                ("off", "Off (Nearest)"),
                            ],
                        );
                    }
                    if self.manifest.features.upscaler_preset {
                        self.draw_combo_setting(
                            ui,
                            "set_up_preset",
                            "Quality Preset (3D Scale)",
                            "upscaler_preset",
                            &[
                                ("native", "Native / DLAA (100%)"),
                                ("ultra_quality", "Ultra Quality (77%)"),
                                ("quality", "Quality (67%)"),
                                ("balanced", "Balanced (59%)"),
                                ("performance", "Performance (50%)"),
                                ("ultra_performance", "Ultra Performance (33%)"),
                            ],
                        );
                    }
                    if self.manifest.features.dlss_preset {
                        self.draw_combo_setting(
                            ui,
                            "set_dlss_preset",
                            "DLSS AI Model",
                            "dlss_preset",
                            &[
                                ("auto", "Auto (Recommended)"),
                                ("K", "Preset K (DLSS 4)"),
                                ("M", "Preset M (DLSS 4.5)"),
                                ("L", "Preset L (DLSS 4.5 Ultra)"),
                                ("J", "Preset J (Transformer)"),
                            ],
                        );
                    }
                    if self.manifest.features.dlss_model {
                        self.draw_combo_setting(
                            ui,
                            "set_dlss_model",
                            "DLSS AI Model",
                            "dlss_model",
                            &[
                                ("auto", "Auto"),
                                ("transformer2", "Transformer 2 (DLSS 4.5 M/L)"),
                                ("transformer", "Transformer (DLSS 4 K)"),
                                ("cnn", "CNN (Preset F)"),
                            ],
                        );
                    }
                    if self.manifest.features.dlss5 {
                        self.draw_combo_setting(
                            ui,
                            "set_dlss5",
                            "DLSS 5 Neural Rendering",
                            "dlss5",
                            &[
                                ("off", "Off"),
                                ("on", "On (needs your nvngx_dlssnr.dll)"),
                            ],
                        );
                    }
                    if self.manifest.features.fsr4 {
                        self.draw_combo_setting(
                            ui,
                            "set_fsr4_model",
                            "FSR 4 Neural Model",
                            "fsr4_model",
                            &[
                                ("auto", "Auto (GPU Optimal)"),
                                ("lite", "INT8 Lite (Handheld / Fast)"),
                            ],
                        );
                    }
                    if self.manifest.features.render_scale {
                        self.draw_combo_setting(
                            ui,
                            "set_rscale",
                            "3D Render Scale",
                            "render_scale",
                            &[
                                ("game", "Game Default"),
                                ("50", "50% (Performance)"),
                                ("58", "58% (Balanced)"),
                                ("67", "67% (Quality)"),
                                ("75", "75% (Ultra Quality)"),
                                ("85", "85% (High)"),
                                ("100", "100% (Native)"),
                                ("125", "125% (Supersample)"),
                                ("150", "150% (Extreme)"),
                            ],
                        );
                    }
                    let sharp_label = if self.manifest.features.dlss {
                        "FSR Sharpness (FSR Only)"
                    } else {
                        "Upscaler Sharpness"
                    };
                    self.draw_combo_setting(
                        ui,
                        "set_sharp",
                        sharp_label,
                        "sharpness",
                        &[
                            ("0", "0%"),
                            ("40", "40%"),
                            ("60", "60%"),
                            ("80", "80% (Default)"),
                            ("90", "90%"),
                            ("100", "100%"),
                        ],
                    );
                    if self.manifest.features.shadow_scale {
                        self.draw_combo_setting(
                            ui,
                            "set_shadows",
                            "Shadow Quality (Capped)",
                            "shadow_scale",
                            &[
                                ("1", "1x Stock (Default)"),
                                ("2", "2x High (2880/4096)"),
                                ("3", "3x Ultra (3648/4096)"),
                                ("4", "4x Extreme (4096)"),
                            ],
                        );
                    }
                    self.draw_combo_setting(
                        ui,
                        "set_present",
                        "V-Sync / Present Mode",
                        "vk_present",
                        &[
                            ("mailbox", "Mailbox (Low-Latency)"),
                            ("fifo", "FIFO (Strict V-Sync)"),
                            ("immediate", "Immediate (Uncapped)"),
                        ],
                    );
                    if self.manifest.features.reflex {
                        self.draw_combo_setting(
                            ui,
                            "set_reflex",
                            "NVIDIA Reflex Low Latency",
                            "reflex",
                            &[
                                ("off", "Off (Default)"),
                                ("on", "On"),
                                ("boost", "On + Boost"),
                            ],
                        );
                    }
                    if self.manifest.features.antilag2 {
                        self.draw_combo_setting(
                            ui,
                            "set_antilag2",
                            "AMD Anti-Lag 2",
                            "antilag2",
                            &[("off", "Off (Default)"), ("on", "On")],
                        );
                    }
                    if self.manifest.features.xell {
                        self.draw_combo_setting(
                            ui,
                            "set_xell",
                            "Intel XeLL Low Latency",
                            "xell",
                            &[("off", "Off (Default)"), ("on", "On")],
                        );
                    }
                    if self.manifest.features.framewarp {
                        self.draw_combo_setting(
                            ui,
                            "set_framewarp",
                            "Frame Warp (Reflex 2 — Experimental)",
                            "framewarp",
                            &[("0", "Off (Default)"), ("1", "On (Experimental)")],
                        );
                    }
                    if self.manifest.features.smaa {
                        self.draw_combo_setting(
                            ui,
                            "set_smaa",
                            "SMAA 1x Anti-Aliasing",
                            "smaa",
                            &[("0", "Off (Default)"), ("1", "On")],
                        );
                    }
                    if self.manifest.features.frame_gen {
                        let fg_opts: &[(&str, &str)] = if self.manifest.features.dlss {
                            &[
                                ("off", "Off (Default)"),
                                ("dlss_fg", "NVIDIA DLSS FG (Streamline)"),
                                ("fsr3_fg", "AMD FSR FG (4.0 / 3.1 Vulkan)"),
                                ("xefg", "Intel XeSS-FG (DX12 Interop)"),
                                ("optical_flow", "Optical Flow (GPU)"),
                            ]
                        } else {
                            &[
                                ("off", "Off (Default)"),
                                ("fsr3_fg", "AMD FSR FG (4.0 / 3.1 Vulkan)"),
                                ("xefg", "Intel XeSS-FG (DX12 Interop)"),
                                ("optical_flow", "Optical Flow (GPU)"),
                            ]
                        };
                        self.draw_combo_setting(ui, "set_fg", "Frame Generation", "fg_mode", fg_opts);
                    }
                    if self.manifest.features.fg_mult {
                        let mult_opts: &[(&str, &str)] = if self.manifest.features.dlss {
                            &[
                                ("2x", "2x (Default)"),
                                ("3x", "3x"),
                                ("4x", "4x"),
                                ("6x", "6x (RTX 50 Series)"),
                            ]
                        } else {
                            &[("2x", "2x (Default)"), ("3x", "3x"), ("4x", "4x")]
                        };
                        self.draw_combo_setting(
                            ui,
                            "set_fg_mult",
                            "Frame Gen Multiplier",
                            "fg_mult",
                            mult_opts,
                        );
                    }
                });

                // Right card: Language, Performance & Input
                self.card_frame().show(&mut cols[1], |ui| {
                    ui.label(
                        RichText::new("LANGUAGE, PERFORMANCE & INPUT")
                            .strong()
                            .size(12.0)
                            .color(self.pal.accent),
                    );
                    ui.add_space(6.0);

                    self.draw_language_row(ui, "set_lang");

                    if !self.manifest.features.menu_themes.is_empty() {
                        let themes = self.manifest.features.menu_themes.clone();
                        let pairs: Vec<(&str, &str)> = themes
                            .iter()
                            .map(|t| (t.code.as_str(), t.label.as_str()))
                            .collect();
                        self.draw_combo_setting(ui, "set_theme", "F1 Menu Theme", "menu_theme", &pairs);
                    }

                    let fps_owned: Vec<(String, String)> = self
                        .manifest
                        .features
                        .fps_options
                        .iter()
                        .map(|f| (f.clone(), format!("{f} FPS")))
                        .collect();
                    let fps_pairs: Vec<(&str, &str)> = fps_owned
                        .iter()
                        .map(|(a, b)| (a.as_str(), b.as_str()))
                        .collect();
                    self.draw_combo_setting(ui, "set_fps", "FPS Limit", "fps_limit", &fps_pairs);

                    self.draw_combo_setting(
                        ui,
                        "set_aniso",
                        "Anisotropic Filtering",
                        "aniso",
                        &[
                            ("game", "Game Default"),
                            ("2", "2x"),
                            ("4", "4x"),
                            ("8", "8x"),
                            ("16", "16x (Default)"),
                        ],
                    );
                    self.draw_combo_setting(
                        ui,
                        "set_color",
                        "Color Preset",
                        "color_preset",
                        &[
                            ("default", "Default"),
                            ("vivid", "Vivid"),
                            ("clarity", "Clarity"),
                        ],
                    );
                    self.draw_combo_setting(
                        ui,
                        "set_perf",
                        "Performance Overlay",
                        "perf_overlay",
                        &[("off", "Off"), ("fps", "FPS Counter"), ("full", "Full Telemetry")],
                    );
                    self.draw_combo_setting(
                        ui,
                        "set_pad",
                        "Controller Layout",
                        "pad_layout",
                        &[
                            ("auto", "Auto"),
                            ("nintendo", "Nintendo"),
                            ("xbox", "Xbox"),
                            ("xbox_prompts", "Xbox + Prompts"),
                        ],
                    );
                    self.draw_combo_setting(
                        ui,
                        "set_vol",
                        "Master Volume",
                        "volume",
                        &[
                            ("0", "Muted (0%)"),
                            ("50", "50%"),
                            ("75", "75%"),
                            ("100", "100% (Default)"),
                        ],
                    );
                    self.draw_combo_setting(
                        ui,
                        "set_audio_ch",
                        "Audio Channels",
                        "audio_channels",
                        &[
                            ("stereo", "Stereo (2.0)"),
                            ("5.1", "Surround (5.1)"),
                            ("auto", "Auto (Match Windows)"),
                        ],
                    );
                });
            });

            ui.add_space(10.0);
            self.card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("RESET TO DEFAULT PROFILE").strong().size(12.0))
                                .min_size(vec2(200.0, 34.0)),
                        )
                        .clicked()
                    {
                        self.reset_to_clean_defaults();
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let save_btn = egui::Button::new(
                            RichText::new("SAVE SETTINGS")
                                .strong()
                                .size(12.5)
                                .color(Color32::from_rgb(8, 18, 12)),
                        )
                        .fill(self.pal.accent)
                        .min_size(vec2(145.0, 34.0));
                        if ui.add(save_btn).clicked() {
                            self.save_current_settings();
                        }
                        if ui
                            .add(egui::Button::new("RELOAD").min_size(vec2(90.0, 34.0)))
                            .clicked()
                        {
                            self.reload_settings();
                        }
                    });
                });
            });
        });
    }

    fn draw_diagnostics_tab(&mut self, ui: &mut egui::Ui) {
        self.card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("INSTALL PATHS & DIAGNOSTICS")
                    .strong()
                    .size(12.0)
                    .color(self.pal.accent),
            );
            ui.add_space(6.0);
            self.draw_kv_row(ui, "Install Root", &self.root_dir.display().to_string(), self.pal.text);
            self.draw_kv_row(ui, "Title Manifest", &self.manifest_path.display().to_string(), self.pal.text_soft);
            self.draw_kv_row(
                ui,
                "Expected Hashes",
                &self
                    .install
                    .expected_json_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| format!("Not found ({})", self.manifest.expected_json)),
                self.pal.text_soft,
            );
            self.draw_kv_row(
                ui,
                "st-recomp Binary",
                &self
                    .install
                    .st_recomp_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "Not found".to_owned()),
                if self.install.st_recomp_path.is_some() {
                    self.pal.ok
                } else {
                    self.pal.warn
                },
            );
            self.draw_kv_row(
                ui,
                "SM86 Shader Compiler",
                &if self.install.xlate_id_short.is_empty() {
                    "Not synced yet".to_owned()
                } else {
                    format!("Pure-Rust st-sm86-spirv ({})", self.install.xlate_id_short)
                },
                if self.install.xlate_id_short.is_empty() {
                    self.pal.warn
                } else {
                    self.pal.ok
                },
            );
            self.draw_kv_row(
                ui,
                "Detected Vulkan GPUs",
                &if self.adapters.is_empty() {
                    "None enumerated".to_owned()
                } else {
                    self.adapters
                        .iter()
                        .map(VulkanAdapter::display_label)
                        .collect::<Vec<_>>()
                        .join("  |  ")
                },
                self.pal.text_soft,
            );

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Open Install Folder").clicked() {
                    open_folder_native(&self.root_dir);
                }
                if ui.button("Open Saves / Profile").clicked() {
                    open_folder_native(&self.root_dir.join("profile"));
                }
                if ui.button("Backup Saves").clicked() {
                    self.confirm_reset_save = false;
                    match backup_save_profile(&self.root_dir, &self.manifest.id) {
                        Ok(dst) => {
                            self.status_banner = Some((
                                format!("Backed up save profile to {}", dst.display()),
                                true,
                            ));
                        }
                        Err(e) => {
                            self.status_banner =
                                Some((format!("Save backup note: {e:#}"), false));
                        }
                    }
                }
                if !self.confirm_reset_save {
                    if ui.button("Reset Save Profile").clicked() {
                        self.confirm_reset_save = true;
                    }
                } else {
                    let confirm_btn = egui::Button::new(
                        RichText::new("Confirm Reset (Auto-Backups First)")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(self.pal.bad);
                    if ui.add(confirm_btn).clicked() {
                        self.confirm_reset_save = false;
                        match reset_save_profile(&self.root_dir, &self.manifest.id) {
                            Ok(Some(bak)) => {
                                self.status_banner = Some((
                                    format!(
                                        "Reset save profile for a fresh start (backup saved to {}).",
                                        bak.display()
                                    ),
                                    true,
                                ));
                            }
                            Ok(None) => {
                                self.status_banner = Some((
                                    "Reset save profile for a fresh start.".to_owned(),
                                    true,
                                ));
                            }
                            Err(e) => {
                                self.status_banner =
                                    Some((format!("Reset save profile failed: {e:#}"), false));
                            }
                        }
                    }
                    if ui.button("Cancel").clicked() {
                        self.confirm_reset_save = false;
                    }
                }
                if ui.button("Open Mods").clicked() {
                    open_folder_native(&self.root_dir.join("mods"));
                }
                if ui.button("Open Logs").clicked() {
                    open_folder_native(&self.root_dir.join("logs"));
                }
                if ui.button("Refresh Status").clicked() {
                    self.install = inspect_install_status(&self.manifest, &self.root_dir, &self.bundle_dir);
                    self.adapters = enumerate_vulkan_adapters();
                    self.game_log_preview = read_latest_log_preview(&self.manifest, &self.root_dir);
                }
            });
        });

        ui.add_space(10.0);
        self.card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("RECENT RUNTIME LOG")
                    .strong()
                    .size(11.5)
                    .color(self.pal.accent_secondary),
            );
            ui.add_space(4.0);
            Frame::new()
                .fill(self.pal.bg_deep)
                .stroke(Stroke::new(1.0_f32, self.pal.line))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .max_height(205.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(&self.game_log_preview)
                                    .monospace()
                                    .size(11.0)
                                    .color(self.pal.text_soft),
                            );
                        });
                });
        });
    }

    fn draw_language_row(&mut self, ui: &mut egui::Ui, id_salt: &str) {
        let cur_code = self.setting("lang");
        let cur_code = if cur_code.is_empty() {
            "auto".to_owned()
        } else {
            cur_code
        };
        let selected_label = self.manifest.language_label(&cur_code).to_owned();
        let langs = self.manifest.supported_languages.clone();

        ui.horizontal(|ui| {
            ui.label(RichText::new("Game Language").strong().size(12.5));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::ComboBox::from_id_salt(id_salt)
                    .selected_text(&selected_label)
                    .width(222.0)
                    .show_ui(ui, |ui| {
                        for lang in &langs {
                            let is_sel = cur_code.eq_ignore_ascii_case(&lang.code);
                            if ui.selectable_label(is_sel, &lang.label).clicked() {
                                self.set_setting("lang", lang.code.clone());
                            }
                        }
                    });
            });
        });
    }

    fn draw_gpu_adapter_row(&mut self, ui: &mut egui::Ui, id_salt: &str) {
        let cur_gpu = self.setting("gpu_name");
        let selected_text = if cur_gpu.is_empty() {
            "Auto (Default)".to_owned()
        } else {
            self.adapters
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case(&cur_gpu))
                .map(VulkanAdapter::display_label)
                .unwrap_or_else(|| cur_gpu.clone())
        };
        let adapters = self.adapters.clone();

        ui.horizontal(|ui| {
            ui.label(RichText::new("Graphics Adapter").strong().size(12.5));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::ComboBox::from_id_salt(id_salt)
                    .selected_text(&selected_text)
                    .width(222.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(cur_gpu.is_empty(), "Auto (Default)")
                            .clicked()
                        {
                            self.set_setting("gpu_name", String::new());
                        }
                        for adapter in &adapters {
                            let is_sel = cur_gpu.eq_ignore_ascii_case(&adapter.name);
                            if ui
                                .selectable_label(is_sel, adapter.display_label())
                                .clicked()
                            {
                                self.set_setting("gpu_name", adapter.name.clone());
                            }
                        }
                    });
            });
        });
    }

    fn draw_combo_setting(
        &mut self,
        ui: &mut egui::Ui,
        id_salt: &str,
        label: &str,
        key: &str,
        options: &[(&str, &str)],
    ) {
        let cur = self.setting(key);
        let cur_label = options
            .iter()
            .find(|(v, _)| v.eq_ignore_ascii_case(&cur))
            .map(|(_, l)| *l)
            .unwrap_or(if cur.is_empty() { "Default" } else { &cur });

        ui.horizontal(|ui| {
            ui.label(RichText::new(label).strong().size(12.5));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::ComboBox::from_id_salt(id_salt)
                    .selected_text(cur_label)
                    .width(222.0)
                    .show_ui(ui, |ui| {
                        for (val, opt_lbl) in options {
                            let is_sel = cur.eq_ignore_ascii_case(val);
                            if ui.selectable_label(is_sel, *opt_lbl).clicked() {
                                self.set_setting(key, (*val).to_owned());
                            }
                        }
                    });
            });
        });
    }

    fn draw_kv_row(&self, ui: &mut egui::Ui, key: &str, value: &str, val_color: Color32) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(key).size(12.0).color(self.pal.text_dim));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(
                    egui::Label::new(RichText::new(value).strong().size(12.0).color(val_color))
                        .truncate(),
                );
            });
        });
        ui.add_space(2.0);
    }

    fn handle_screenshot_capture(&mut self, ctx: &egui::Context) {
        let Some(out_path) = self.screenshot_out.clone() else {
            return;
        };

        let mut captured: Option<Arc<ColorImage>> = None;
        ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Screenshot { image, .. } = ev {
                    captured = Some(Arc::clone(image));
                }
            }
        });

        if let Some(img) = captured {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            let res = image::save_buffer(
                &out_path,
                img.as_raw(),
                img.width() as u32,
                img.height() as u32,
                image::ColorType::Rgba8,
            );
            if let Err(err) = res {
                eprintln!("screenshot save error: {err}");
            } else {
                println!(
                    "Saved screenshot {} ({}x{})",
                    out_path.display(),
                    img.width(),
                    img.height()
                );
                self.screenshot_saved = true;
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        self.frame_count = self.frame_count.saturating_add(1);
        if self.frame_count >= 20 && !self.screenshot_requested {
            self.screenshot_requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        } else if self.frame_count > 120 {
            eprintln!("screenshot capture timed out after 120 frames");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl eframe::App for LauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.gl_guard_cleared {
            self.gl_guard_cleared = true;
            crate::set_boot_stage(6);
            let _ = fs::remove_file(crate::gl_guard_path(&self.root_dir));
        }

        // Auto-refresh install/shader status right when Setup, Relink, or Pre-warm finishes
        // (keeping Build Console Output intact).
        if let Ok(p) = self.progress.lock() {
            let running = p.running;
            let stage = p.stage.clone();
            let last_err = p.last_error.clone();
            drop(p);
            if self.was_pipeline_running && !running {
                self.install =
                    inspect_install_status(&self.manifest, &self.root_dir, &self.bundle_dir);
                self.game_log_preview = read_latest_log_preview(&self.manifest, &self.root_dir);
                self.status_banner = Some((stage, last_err.is_none()));
            }
            self.was_pipeline_running = running;
        }

        // Auto-reload INI settings & status when the launched game exits so in-game F1 changes appear immediately.
        let mut game_exited = false;
        if let Some(ref mut child) = self.running_game
            && matches!(child.try_wait(), Ok(Some(_)))
        {
            game_exited = true;
        }
        if game_exited {
            self.running_game = None;
            self.reload_settings_from_disk();
            self.install =
                inspect_install_status(&self.manifest, &self.root_dir, &self.bundle_dir);
            self.game_log_preview = read_latest_log_preview(&self.manifest, &self.root_dir);
            self.status_banner = Some((
                format!(
                    "{} closed — refreshed settings from {}.",
                    self.manifest.platform_exe_name(),
                    self.manifest.ini_name
                ),
                true,
            ));
        }

        self.apply_theme(ctx);
        self.load_textures_once(ctx);

        // Smooth 60 FPS live animations
        ctx.request_repaint();

        let t = ctx.input(|i| i.time);

        // Footer bar
        egui::TopBottomPanel::bottom("footer")
            .exact_height(28.0)
            .frame(
                Frame::new()
                    .fill(self.pal.bg_deep)
                    .stroke(Stroke::new(1.0_f32, self.pal.line))
                    .inner_margin(Margin::symmetric(14, 5)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "SteelTemple Launcher  ·  {} v{}  ·  No copyrighted game assets included",
                            self.manifest.display_name, self.manifest.port_version
                        ))
                        .size(11.0)
                        .color(self.pal.text_dim),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("Root: {}", shorten_path(&self.root_dir, 52)))
                                .size(11.0)
                                .color(self.pal.text_dim),
                        );
                    });
                });
            });

        // Hero + Nav Top Panel
        egui::TopBottomPanel::top("header")
            .frame(Frame::NONE)
            .show(ctx, |ui| {
                self.draw_hero(ui, t);
                self.draw_nav_bar(ui);
            });

        // Main Animated Central Panel
        egui::CentralPanel::default()
            .frame(Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                anim::paint_backdrop(
                    ui.painter(),
                    rect,
                    &self.manifest.theme.animation_style,
                    &self.pal,
                    t,
                );

                Frame::new()
                    .inner_margin(Margin::symmetric(18, 12))
                    .show(ui, |ui| {
                        // Auto-updater status banner when an update is available, downloading, or ready
                        let upd_snap = self
                            .update_state
                            .lock()
                            .map(|u| u.clone())
                            .unwrap_or(UpdateState::Idle);
                        match upd_snap {
                            UpdateState::ReadyToRestart { .. } => {
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                            UpdateState::Available(info) => {
                                Frame::new()
                                    .fill(with_alpha(self.pal.accent_secondary, 26))
                                    .stroke(Stroke::new(1.0_f32, with_alpha(self.pal.accent_secondary, 175)))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::symmetric(12, 6))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "New release {} is available ({:.1} MB). Saves, settings, and game dumps are preserved.",
                                                    info.tag,
                                                    info.size_bytes as f64 / (1024.0 * 1024.0)
                                                ))
                                                .size(12.0)
                                                .color(self.pal.text),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                let btn = egui::Button::new(
                                                    RichText::new(format!("Install {}", info.tag))
                                                        .strong()
                                                        .size(11.5)
                                                        .color(Color32::from_rgb(8, 18, 12)),
                                                )
                                                .fill(self.pal.accent_secondary);
                                                if ui.add(btn).clicked() {
                                                    spawn_download_and_apply(
                                                        self.manifest.clone(),
                                                        self.root_dir.clone(),
                                                        info,
                                                        Arc::clone(&self.update_state),
                                                    );
                                                }
                                            });
                                        });
                                    });
                                ui.add_space(8.0);
                            }
                            UpdateState::Downloading { tag, status } => {
                                Frame::new()
                                    .fill(with_alpha(self.pal.accent, 22))
                                    .stroke(Stroke::new(1.0_f32, with_alpha(self.pal.accent, 150)))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::symmetric(12, 6))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(format!("Updating to {tag}: {status}"))
                                                .size(12.0)
                                                .color(self.pal.text),
                                        );
                                    });
                                ui.add_space(8.0);
                            }
                            UpdateState::Error(msg) => {
                                Frame::new()
                                    .fill(with_alpha(self.pal.bad, 22))
                                    .stroke(Stroke::new(1.0_f32, with_alpha(self.pal.bad, 150)))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::symmetric(12, 6))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new(msg).size(12.0).color(self.pal.text));
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                if ui.small_button("Dismiss").clicked()
                                                    && let Ok(mut u) = self.update_state.lock()
                                                {
                                                    *u = UpdateState::Idle;
                                                }
                                            });
                                        });
                                    });
                                ui.add_space(8.0);
                            }
                            _ => {}
                        }

                        if let Some((msg, ok)) = self.status_banner.clone() {
                            let col = if ok { self.pal.ok } else { self.pal.bad };
                            Frame::new()
                                .fill(with_alpha(col, 24))
                                .stroke(Stroke::new(1.0_f32, with_alpha(col, 150)))
                                .corner_radius(CornerRadius::same(7))
                                .inner_margin(Margin::symmetric(12, 6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(msg).size(12.0).color(self.pal.text));
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if ui.small_button("Dismiss").clicked() {
                                                self.status_banner = None;
                                            }
                                        });
                                    });
                                });
                            ui.add_space(8.0);
                        }

                        match self.tab {
                            Tab::Play => self.draw_play_tab(ui, t),
                            Tab::Setup => self.draw_setup_tab(ui),
                            Tab::Settings => self.draw_settings_tab(ui),
                            Tab::Diagnostics => self.draw_diagnostics_tab(ui),
                        }
                    });
            });

        self.handle_screenshot_capture(ctx);
    }
}

pub fn load_window_icon(manifest: &TitleManifest, roots: &[PathBuf]) -> Option<egui::IconData> {
    let path = manifest.resolve_asset_path(&manifest.theme.icon_rel, roots)?;
    let img = image::open(&path).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width: w,
        height: h,
    })
}

fn load_color_image(path: &Path) -> Option<ColorImage> {
    let img = image::open(path).ok()?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, img.as_raw()))
}

fn shorten_path(path: &Path, max_chars: usize) -> String {
    let s = path.display().to_string();
    if s.chars().count() <= max_chars {
        return s;
    }
    let tail: String = s
        .chars()
        .rev()
        .take(max_chars.saturating_sub(3))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("...{tail}")
}

fn read_latest_log_preview(manifest: &TitleManifest, root: &Path) -> String {
    let log_dir = root.join("logs");
    let primary = log_dir.join(format!("{}.log", manifest.short_name));
    let target = if primary.is_file() {
        Some(primary)
    } else {
        fs::read_dir(&log_dir)
            .ok()
            .and_then(|rd| {
                rd.filter_map(Result::ok)
                    .map(|e| e.path())
                    .find(|p| p.extension().and_then(|e| e.to_str()) == Some("log"))
            })
    };

    let Some(path) = target else {
        return format!(
            "No log file found yet in {}.\nLaunch the game or run Setup to generate runtime logs.",
            log_dir.display()
        );
    };

    match fs::read_to_string(&path) {
        Ok(content) => {
            let lines: Vec<&str> = content.lines().collect();
            let start = lines.len().saturating_sub(120);
            lines[start..].join("\n")
        }
        Err(e) => format!("Unable to read {}: {e}", path.display()),
    }
}
