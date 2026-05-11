use bevy::camera::Viewport;
use bevy::ecs::error::Result;
use bevy::ecs::message::{Message, MessageWriter};
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::{egui, EguiContexts};
use meridian_ui::overlay::ViewportTransform;

use crate::config::{CameraPosition, PoolLength, SessionConfig, SourceKind};
use crate::detection::{PoolPosition, TrackedSwimmer};
use crate::export::{ExportConfig, ExportFormat, ExportState};
use crate::overlay::{
    draw_bounding_boxes, draw_metrics_tab, draw_overlay_toggles, draw_speed_trails,
    draw_zone_overlays, LiveMetrics, OverlayConfig, PinnedLane, PositionHistory,
};
use crate::replay::{draw_replay_bar, MetricEventBuffer, ReplayState};
use crate::ring_buffer::VideoRingBufferResource;
use crate::session::{ActiveHeat, CalibrationResource, HeatSheetResource, SessionState};
use crate::start_signal::StrobeRoi;
use crate::state_machine::SwimmerLengthState;
use crate::video::{IngestTelemetry, VideoFrameResource};

// ── Events ────────────────────────────────────────────────────────────────────

/// Fired when the operator clicks "Apply & Connect".
/// Handled in `apply_session_system` (Update).
#[derive(Clone)]
pub struct ApplySessionEvent(pub SessionConfig);
impl Message for ApplySessionEvent {}

// ── Action buffer ─────────────────────────────────────────────────────────────

/// One-frame buffer written by `draw_ui_system` and consumed by
/// `process_ui_actions_system` / `trigger_export_system` in the same Update tick.
#[derive(Resource, Default)]
pub struct UiSessionActions {
    pub start_session: bool,
    pub stop_session: bool,
    pub start_calibration: bool,
    pub confirm_calibration: bool,
    pub cancel_calibration: bool,
    /// Path of a LENEX file to load.
    pub load_lenex: Option<String>,
    /// (event_index, heat_index) pair to set as the active heat.
    pub select_heat: Option<(usize, usize)>,
    /// Operator clicked "Manual Start" in the sidebar or top bar.
    /// Consumed by `manual_start_system`.
    pub manual_start: bool,
    /// Export format requested by the operator.  `None` = no pending export.
    /// Consumed by `trigger_export_system`.
    pub trigger_export: Option<ExportFormat>,
    /// Operator clicked "Replay" — enter replay mode.
    pub enter_replay: bool,
}

// ── Sidebar tab ───────────────────────────────────────────────────────────────

#[derive(Default, PartialEq, Clone, Copy)]
pub enum SidebarTab {
    #[default]
    Session,
    Metrics,
    Export,
}

// ── Resources ─────────────────────────────────────────────────────────────────

/// Layout configuration and runtime geometry for the egui UI shell.
#[derive(Resource)]
pub struct UiLayout {
    pub sidebar_width_px: f32,
    pub top_bar_height_px: f32,
    pub bottom_bar_height_px: f32,
    pub sidebar_open: bool,
    /// Egui rect (logical pixels) of the central video viewport, updated each frame.
    pub video_viewport: egui::Rect,
    pub active_tab: SidebarTab,
    /// Last error from "Apply & Connect", shown inline in the Session tab.
    pub connect_error: Option<String>,
    /// When true the operator is dragging a rectangle to define the strobe ROI.
    pub roi_draw_mode: bool,
    /// Screen-space anchor point of the in-progress ROI drag.
    pub roi_drag_start: Option<egui::Pos2>,
    /// Sync status label written by `camera_sync_system` each frame.
    /// Empty string in single-camera mode.
    pub sync_status_label: String,
    /// True when the two cameras are synced (label turns green).
    pub sync_is_synced: bool,
}

impl Default for UiLayout {
    fn default() -> Self {
        Self {
            sidebar_width_px: 320.0,
            top_bar_height_px: 36.0,
            bottom_bar_height_px: 24.0,
            sidebar_open: true,
            video_viewport: egui::Rect::NOTHING,
            active_tab: SidebarTab::default(),
            connect_error: None,
            roi_draw_mode: false,
            roi_drag_start: None,
            sync_status_label: String::new(),
            sync_is_synced: false,
        }
    }
}

/// Short human-readable label for the active video source, shown in the top bar.
#[derive(Resource, Default)]
pub struct SourceLabel(pub String);

/// Bevy resource wrapping the current session configuration.
#[derive(Resource)]
pub struct SessionConfigRes(pub SessionConfig);

// ── SystemParam bundles (keep draw_ui_system within the 16-param limit) ───────

/// Bundles `LiveMetrics` + `PinnedLane` — used together only in the Metrics tab.
#[derive(SystemParam)]
pub struct MetricsUiParams<'w> {
    pub live_metrics: Res<'w, LiveMetrics>,
    pub pinned_lane:  ResMut<'w, PinnedLane>,
}

/// Bundles per-frame session controls that are always accessed together in the
/// top bar and sidebar, reducing the parameter count of `draw_ui_system`.
#[derive(SystemParam)]
pub struct SessionControlParams<'w> {
    pub actions:       ResMut<'w, UiSessionActions>,
    pub session_state: Res<'w, SessionState>,
    pub source_label:  Res<'w, SourceLabel>,
}

/// Bundles the two export resources needed by both the Export tab and the
/// session-end modal.
#[derive(SystemParam)]
pub struct ExportUiParams<'w> {
    pub cfg:   ResMut<'w, ExportConfig>,
    pub state: ResMut<'w, ExportState>,
}

/// Bundles replay state + metric buffer needed for the transport bar.
#[derive(SystemParam)]
pub struct ReplayUiParams<'w> {
    pub state:      ResMut<'w, ReplayState>,
    pub metric_buf: Res<'w, MetricEventBuffer>,
    pub ring_res:   NonSend<'w, VideoRingBufferResource>,
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Draws all egui shell panels and captures the central-panel rect.
/// Must be scheduled in `EguiPrimaryContextPass` (runs during `PreUpdate`).
///
/// Overlay layer-painters (bounding boxes, trails, zones) are drawn by the
/// companion `draw_overlay_system` to stay within Bevy's 16-parameter limit.
pub fn draw_ui_system(
    mut contexts: EguiContexts,
    mut layout: ResMut<UiLayout>,
    mut config: ResMut<SessionConfigRes>,
    telemetry: Res<IngestTelemetry>,
    mut ctrl: SessionControlParams,
    mut apply_events: MessageWriter<ApplySessionEvent>,
    heat_sheet: Res<HeatSheetResource>,
    mut active_heat: ResMut<ActiveHeat>,
    cal: Res<CalibrationResource>,
    mut strobe_roi: ResMut<StrobeRoi>,
    vfr: Res<VideoFrameResource>,
    mut overlay_cfg: ResMut<OverlayConfig>,
    mut metrics: MetricsUiParams,
    mut export: ExportUiParams,
    mut replay_params: ReplayUiParams,
) -> Result {
    let ctx = contexts.ctx_mut()?;

    // ── Top bar ───────────────────────────────────────────────────────────
    egui::TopBottomPanel::top("top_bar")
        .exact_height(layout.top_bar_height_px)
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.strong("Meridian");
                ui.label(concat!("v", env!("CARGO_PKG_VERSION")));
                ui.separator();
                if ui.button("☰").on_hover_text("Toggle sidebar").clicked() {
                    layout.sidebar_open = !layout.sidebar_open;
                }
                ui.separator();
                ui.label(ctrl.session_state.label());

                // Session control buttons — context-sensitive
                match *ctrl.session_state {
                    SessionState::Configured => {
                        ui.separator();
                        if ui
                            .button("⚙ Calibrate")
                            .on_hover_text("Enter calibration mode")
                            .clicked()
                        {
                            ctrl.actions.start_calibration = true;
                        }
                        if ui
                            .add(egui::Button::new("▶ Start").fill(
                                egui::Color32::from_rgb(40, 140, 60),
                            ))
                            .on_hover_text("Start live session")
                            .clicked()
                        {
                            ctrl.actions.start_session = true;
                        }
                    }
                    SessionState::Live => {
                        ui.separator();
                        if ui
                            .add(egui::Button::new("■ Stop").fill(
                                egui::Color32::from_rgb(180, 50, 50),
                            ))
                            .on_hover_text("Stop session")
                            .clicked()
                        {
                            ctrl.actions.stop_session = true;
                        }
                        if ui
                            .add(egui::Button::new("⚑ Manual Start").fill(
                                egui::Color32::from_rgb(180, 130, 20),
                            ))
                            .on_hover_text("Manually trigger start signal (Space)")
                            .clicked()
                        {
                            ctrl.actions.manual_start = true;
                        }
                        if !replay_params.state.active {
                            if ui
                                .add(egui::Button::new("⏪ Replay").fill(
                                    egui::Color32::from_rgb(50, 80, 160),
                                ))
                                .on_hover_text("Review last heat (live processing continues)")
                                .clicked()
                            {
                                ctrl.actions.enter_replay = true;
                            }
                        }
                    }
                    SessionState::Calibrating => {
                        ui.separator();
                        if ui
                            .add(egui::Button::new("✓ Confirm Cal").fill(
                                egui::Color32::from_rgb(40, 140, 60),
                            ))
                            .clicked()
                        {
                            ctrl.actions.confirm_calibration = true;
                        }
                        if ui
                            .button("✗ Cancel")
                            .on_hover_text("Cancel calibration")
                            .clicked()
                        {
                            ctrl.actions.cancel_calibration = true;
                        }
                    }
                    _ => {}
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(&ctrl.source_label.0);
                    ui.separator();
                    ui.label(format!("{:.0} fps", telemetry.render_fps));
                });
            });
        });

    // ── Bottom status bar ─────────────────────────────────────────────────
    egui::TopBottomPanel::bottom("status_bar")
        .exact_height(layout.bottom_bar_height_px)
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                if telemetry.decode_fps_b > 0.0 {
                    ui.label(format!(
                        "A {:.0} / B {:.0} fps",
                        telemetry.decode_fps, telemetry.decode_fps_b
                    ));
                } else {
                    ui.label(format!("Decode {:.0} fps", telemetry.decode_fps));
                }
                ui.separator();
                ui.label(format!("Render {:.0} fps", telemetry.render_fps));
                ui.separator();
                ui.label(format!("Dropped {}", telemetry.frames_dropped));
                // Sync status — only shown in dual-camera mode (written by camera_sync_system).
                if !layout.sync_status_label.is_empty() {
                    ui.separator();
                    let colour = if layout.sync_is_synced {
                        egui::Color32::from_rgb(100, 200, 100)
                    } else {
                        egui::Color32::from_rgb(220, 160, 60)
                    };
                    ui.colored_label(colour, &layout.sync_status_label);
                }
                ui.separator();
                // Active heat indicator
                if let (Some(ev_idx), Some(heat_idx)) =
                    (active_heat.event_index, active_heat.heat_index)
                {
                    if let Some(ref sheet) = heat_sheet.data {
                        if let Some(ev) = sheet.events.get(ev_idx) {
                            let heat_num = ev
                                .heats
                                .get(heat_idx)
                                .map(|h| h.number)
                                .unwrap_or(0);
                            ui.label(format!("● Ev {} H{}", ev.number, heat_num));
                            ui.separator();
                        }
                    }
                }
                ui.label(cal.status_label());
                ui.separator();
                let src = &ctrl.source_label.0;
                let display = if src.len() > 60 {
                    &src[src.len() - 60..]
                } else {
                    src.as_str()
                };
                ui.label(display);
            });
        });

    // ── Right sidebar ─────────────────────────────────────────────────────
    if layout.sidebar_open {
        let connect_error = layout.connect_error.take();
        let mut new_error: Option<String> = None;
        let mut fired = false;
        let mut fired_config: Option<SessionConfig> = None;

        egui::SidePanel::right("sidebar")
            .default_width(layout.sidebar_width_px)
            .width_range(200.0..=600.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut layout.active_tab, SidebarTab::Session, "Session");
                    ui.selectable_value(&mut layout.active_tab, SidebarTab::Metrics, "Metrics");
                    ui.selectable_value(&mut layout.active_tab, SidebarTab::Export, "Export");
                });
                ui.separator();

                match layout.active_tab {
                    SidebarTab::Session => {
                        draw_session_tab(
                            ui,
                            *ctrl.session_state,
                            &mut config.0,
                            &heat_sheet,
                            &mut active_heat,
                            connect_error.as_deref(),
                            &mut fired,
                            &mut fired_config,
                            &mut new_error,
                            &mut ctrl.actions,
                            &mut strobe_roi,
                            &mut layout.roi_draw_mode,
                            &mut overlay_cfg,
                        );
                    }
                    SidebarTab::Metrics => {
                        draw_metrics_tab(
                            ui,
                            &metrics.live_metrics,
                            &mut metrics.pinned_lane,
                            &ctrl.source_label.0,
                        );
                    }
                    SidebarTab::Export => {
                        draw_export_tab(ui, &mut export, &mut ctrl.actions);
                    }
                }
            });

        layout.connect_error = new_error;
        if fired {
            if let Some(cfg) = fired_config {
                apply_events.write(ApplySessionEvent(cfg));
            }
        }
    }

    // ── Session-end export modal ──────────────────────────────────────────
    if export.state.show_session_end_modal {
        egui::Window::new("Session Ended")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                if export.state.in_progress {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Exporting session data…");
                    });
                } else {
                    if let Some(result) = &export.state.last_result {
                        if result.success {
                            ui.colored_label(
                                egui::Color32::from_rgb(60, 200, 80),
                                format!(
                                    "Export complete in {}ms — {} file(s) written.",
                                    result.duration_ms,
                                    result.files_written.len()
                                ),
                            );
                        } else {
                            ui.colored_label(
                                egui::Color32::from_rgb(220, 80, 80),
                                format!(
                                    "Export error: {}",
                                    result.error.as_deref().unwrap_or("unknown error")
                                ),
                            );
                        }
                    }
                    ui.add_space(8.0);
                    if ui.button("Dismiss").clicked() {
                        export.state.show_session_end_modal = false;
                    }
                }
            });
    }

    // ── Central panel — video viewport + overlays ─────────────────────────
    let frame_resolution = vfr.resolution;
    let roi_draw_mode = layout.roi_draw_mode;
    let central = egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ctx, |ui| {
            if *ctrl.session_state == SessionState::Calibrating {
                draw_calibration_overlay(ui, &config.0);
            }
            // Reborrow layout as &mut UiLayout so the borrow checker can see
            // roi_draw_mode and roi_drag_start as disjoint field borrows.
            let lo: &mut UiLayout = &mut *layout;
            draw_strobe_roi_overlay(
                ui,
                &mut strobe_roi,
                &mut lo.roi_draw_mode,
                &mut lo.roi_drag_start,
                frame_resolution,
                roi_draw_mode,
            );
        });
    layout.video_viewport = central.response.rect;

    // ── Replay transport bar (rendered when replay is active) ─────────────
    if replay_params.state.active {
        draw_replay_bar(ctx, &mut replay_params.state, &replay_params.metric_buf);
    }

    Ok(())
}

// ── Session tab ───────────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn draw_session_tab(
    ui: &mut egui::Ui,
    session_state: SessionState,
    config: &mut SessionConfig,
    heat_sheet: &HeatSheetResource,
    active_heat: &mut ActiveHeat,
    current_error: Option<&str>,
    fired: &mut bool,
    fired_config: &mut Option<SessionConfig>,
    new_error: &mut Option<String>,
    actions: &mut UiSessionActions,
    strobe_roi: &mut StrobeRoi,
    roi_draw_mode: &mut bool,
    overlay_cfg: &mut OverlayConfig,
) {
    // When calibrating, show the calibration panel instead of config.
    if session_state == SessionState::Calibrating {
        draw_calibration_panel(ui, config, actions, strobe_roi, roi_draw_mode);
        return;
    }

    let locked = session_state == SessionState::Live;

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.add_enabled_ui(!locked, |ui| {
            // ── Source selection ──────────────────────────────────────────
            ui.strong("Source");
            ui.horizontal(|ui| {
                ui.radio_value(&mut config.source_kind, SourceKind::Camera, "Camera");
                ui.radio_value(&mut config.source_kind, SourceKind::File, "File");
                ui.radio_value(&mut config.source_kind, SourceKind::Stream, "Stream");
            });
            ui.add_space(4.0);

            match config.source_kind {
                SourceKind::Camera => {
                    ui.horizontal(|ui| {
                        ui.label("Device:");
                        ui.text_edit_singleline(&mut config.device_path);
                    });
                    if ui.button("Scan devices").clicked() {
                        let devices = scan_video_devices();
                        if let Some(first) = devices.into_iter().next() {
                            config.device_path = first;
                        }
                    }
                }
                SourceKind::File => {
                    ui.horizontal(|ui| {
                        ui.label("File:");
                        ui.text_edit_singleline(&mut config.file_path);
                        if ui.button("Browse…").clicked() {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter(
                                    "Video",
                                    &["mp4", "mov", "avi", "mkv", "ogg", "ts", "mxf"],
                                )
                                .pick_file()
                            {
                                config.file_path = path.to_string_lossy().into_owned();
                            }
                        }
                    });
                }
                SourceKind::Stream => {
                    ui.horizontal(|ui| {
                        ui.label("URL:");
                        ui.text_edit_singleline(&mut config.stream_url);
                    });
                    ui.small("RTSP or HTTP stream (e.g. rtsp://192.168.1.10/live)");
                }
            }

            ui.add_space(8.0);
            ui.separator();

            // ── Pool settings ─────────────────────────────────────────────
            ui.strong("Pool");
            ui.horizontal(|ui| {
                ui.label("Length:");
                ui.radio_value(&mut config.pool_length, PoolLength::TwentyFive, "25 m");
                ui.radio_value(&mut config.pool_length, PoolLength::Fifty, "50 m");
            });
            ui.horizontal(|ui| {
                ui.label("Lanes:");
                ui.add(egui::DragValue::new(&mut config.lane_count).range(1u8..=10u8));
            });

            ui.add_space(4.0);

            // ── Camera A position ─────────────────────────────────────────
            ui.strong("Camera A");
            ui.horizontal(|ui| {
                ui.radio_value(&mut config.camera_position, CameraPosition::EndA, "End A");
                ui.radio_value(&mut config.camera_position, CameraPosition::EndB, "End B");
            });

            ui.add_space(8.0);
            ui.separator();

            // ── Camera B (second camera, opposite pool end) ───────────────
            ui.horizontal(|ui| {
                ui.strong("Camera B");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.checkbox(&mut config.dual_camera_enabled, "Enable");
                });
            });

            if config.dual_camera_enabled {
                let opposite_end = match config.camera_position {
                    CameraPosition::EndA => "End B",
                    CameraPosition::EndB => "End A",
                };
                ui.small(format!("Covers {opposite_end} (opposite of camera A)"));
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    ui.radio_value(&mut config.source_kind_b, SourceKind::Camera, "Camera");
                    ui.radio_value(&mut config.source_kind_b, SourceKind::File, "File");
                    ui.radio_value(&mut config.source_kind_b, SourceKind::Stream, "Stream");
                });
                ui.add_space(4.0);

                match config.source_kind_b {
                    SourceKind::Camera => {
                        ui.horizontal(|ui| {
                            ui.label("Device:");
                            ui.text_edit_singleline(&mut config.device_path_b);
                        });
                        if ui.button("Scan devices").clicked() {
                            let devices = scan_video_devices();
                            // Skip the first device (already used by camera A).
                            if let Some(dev) = devices.into_iter().nth(1) {
                                config.device_path_b = dev;
                            }
                        }
                    }
                    SourceKind::File => {
                        ui.horizontal(|ui| {
                            ui.label("File:");
                            ui.text_edit_singleline(&mut config.file_path_b);
                            if ui.button("Browse…").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter(
                                        "Video",
                                        &["mp4", "mov", "avi", "mkv", "ogg", "ts", "mxf"],
                                    )
                                    .pick_file()
                                {
                                    config.file_path_b = path.to_string_lossy().into_owned();
                                }
                            }
                        });
                    }
                    SourceKind::Stream => {
                        ui.horizontal(|ui| {
                            ui.label("URL:");
                            ui.text_edit_singleline(&mut config.stream_url_b);
                        });
                        ui.small("RTSP or HTTP stream");
                    }
                }
            }

            ui.add_space(8.0);
            ui.separator();

            // ── Venue / date ──────────────────────────────────────────────
            ui.strong("Session");
            ui.horizontal(|ui| {
                ui.label("Venue:");
                ui.text_edit_singleline(&mut config.venue_name);
            });
            ui.horizontal(|ui| {
                ui.label("Date: ");
                ui.text_edit_singleline(&mut config.session_date);
            });

            ui.add_space(8.0);
            ui.separator();

            // ── Overlay toggles ───────────────────────────────────────────
            draw_overlay_toggles(ui, overlay_cfg);

            ui.add_space(4.0);

            // ── Error banner ──────────────────────────────────────────────
            if let Some(err) = current_error {
                ui.colored_label(egui::Color32::from_rgb(220, 80, 80), err);
                ui.add_space(4.0);
            }

            // ── Apply & Connect ───────────────────────────────────────────
            let source_filled = match config.source_kind {
                SourceKind::Camera => !config.device_path.is_empty(),
                SourceKind::File => !config.file_path.is_empty(),
                SourceKind::Stream => !config.stream_url.is_empty(),
            };
            ui.add_enabled_ui(source_filled, |ui| {
                if ui
                    .add_sized(
                        [ui.available_width(), 28.0],
                        egui::Button::new("Apply & Connect"),
                    )
                    .clicked()
                {
                    *fired = true;
                    *fired_config = Some(config.clone());
                    *new_error = None;
                }
            });
            if !source_filled {
                ui.small("Enter a source path to connect.");
            }
        }); // add_enabled_ui(!locked)

        if locked {
            ui.small("Stop the session to change configuration.");

            // ── Manual start ──────────────────────────────────────────────
            ui.add_space(8.0);
            ui.separator();
            ui.strong("Heat Control");
            ui.add_space(4.0);
            let arm_label = if strobe_roi.rect.is_some() {
                format!(
                    "Strobe ROI armed (cooldown: {} frames)",
                    strobe_roi.cooldown_frames_remaining
                )
            } else {
                "No strobe ROI — manual trigger only".to_string()
            };
            ui.small(arm_label);
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [ui.available_width(), 28.0],
                    egui::Button::new("⚑ Manual Start")
                        .fill(egui::Color32::from_rgb(180, 130, 20)),
                )
                .on_hover_text("Trigger start signal now (also: Space key)")
                .clicked()
            {
                actions.manual_start = true;
            }
        }

        ui.add_space(8.0);
        ui.separator();

        // ── Heat sheet ────────────────────────────────────────────────────
        draw_heat_sheet_section(ui, heat_sheet, active_heat, actions);
    });
}

// ── Heat sheet section ────────────────────────────────────────────────────────

fn draw_heat_sheet_section(
    ui: &mut egui::Ui,
    heat_sheet: &HeatSheetResource,
    active_heat: &mut ActiveHeat,
    actions: &mut UiSessionActions,
) {
    ui.strong("Heat Sheet");
    ui.add_space(2.0);

    if ui.button("📂 Load Heat Sheet…").clicked() {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("LENEX", &["lef", "xml"])
            .pick_file()
        {
            actions.load_lenex = Some(path.to_string_lossy().into_owned());
        }
    }

    if let Some(ref err) = heat_sheet.load_error {
        ui.colored_label(egui::Color32::from_rgb(220, 80, 80), err);
        return;
    }

    let Some(ref sheet) = heat_sheet.data else {
        ui.small("No heat sheet loaded.");
        return;
    };

    ui.add_space(4.0);
    ui.label(format!("✓ {} — {} events", sheet.meet_name, sheet.events.len()));
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("heat_sheet_scroll")
        .max_height(300.0)
        .show(ui, |ui| {
            for (ev_idx, event) in sheet.events.iter().enumerate() {
                let header_text = event.label();
                egui::CollapsingHeader::new(&header_text)
                    .id_salt(ev_idx)
                    .show(ui, |ui| {
                        for (heat_idx, heat) in event.heats.iter().enumerate() {
                            let is_active = active_heat.event_index == Some(ev_idx)
                                && active_heat.heat_index == Some(heat_idx);
                            ui.horizontal(|ui| {
                                let label = if is_active {
                                    format!("● Heat {}", heat.number)
                                } else {
                                    format!("  Heat {}", heat.number)
                                };
                                ui.label(&label);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if !is_active
                                            && ui.small_button("Set Active").clicked()
                                        {
                                            actions.select_heat = Some((ev_idx, heat_idx));
                                        }
                                        ui.small(format!(
                                            "{} entries",
                                            heat.entries.len()
                                        ));
                                    },
                                );
                            });
                        }
                    });
            }
        });
}


// ── Calibration panel ─────────────────────────────────────────────────────────

fn draw_calibration_panel(
    ui: &mut egui::Ui,
    config: &SessionConfig,
    actions: &mut UiSessionActions,
    strobe_roi: &mut StrobeRoi,
    roi_draw_mode: &mut bool,
) {
    ui.strong("Calibration");
    ui.add_space(4.0);

    ui.label(format!(
        "Pool: {} — {} lanes",
        config.pool_length.label(),
        config.lane_count,
    ));
    ui.add_space(4.0);
    ui.small(
        "Auto-detection of lane ropes and backstroke flags will be available in Phase 4. \
         Confirm to store placeholder calibration from pool dimensions, or Cancel to exit.",
    );
    ui.add_space(8.0);

    ui.label("Reference anchors:");
    ui.small("  5 m marks (backstroke flags) — auto-detect pending");
    ui.small("  Lane rope segments (1 m) — auto-detect pending");
    ui.add_space(8.0);

    // ── Strobe ROI ────────────────────────────────────────────────────────
    ui.separator();
    ui.add_space(4.0);
    ui.strong("Strobe ROI");
    ui.add_space(4.0);
    match &strobe_roi.rect {
        Some(r) => {
            ui.small(format!(
                "ROI set: ({:.0},{:.0})–({:.0},{:.0})",
                r.min.x, r.min.y, r.max.x, r.max.y
            ));
        }
        None => {
            ui.small("No ROI set — start signal detection falls back to manual only.");
        }
    }
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let btn_w = (ui.available_width() - 8.0) / 2.0;
        let set_label = if *roi_draw_mode { "Drawing…" } else { "Set Strobe ROI" };
        if ui
            .add_sized([btn_w, 24.0], egui::Button::new(set_label))
            .on_hover_text("Click and drag on the video to draw the strobe ROI")
            .clicked()
        {
            *roi_draw_mode = !*roi_draw_mode;
        }
        if ui
            .add_sized([btn_w, 24.0], egui::Button::new("Clear ROI"))
            .on_hover_text("Disable strobe detection")
            .clicked()
        {
            strobe_roi.rect = None;
            strobe_roi.last_mean_luma = 0.0;
            *roi_draw_mode = false;
        }
    });
    ui.add_space(8.0);

    ui.horizontal(|ui| {
        if ui
            .add_sized(
                [ui.available_width() / 2.0 - 4.0, 28.0],
                egui::Button::new("✓ Confirm").fill(egui::Color32::from_rgb(40, 140, 60)),
            )
            .clicked()
        {
            *roi_draw_mode = false;
            actions.confirm_calibration = true;
        }
        if ui
            .add_sized(
                [ui.available_width(), 28.0],
                egui::Button::new("✗ Cancel"),
            )
            .clicked()
        {
            *roi_draw_mode = false;
            actions.cancel_calibration = true;
        }
    });
}

// ── Strobe ROI overlay ────────────────────────────────────────────────────────

/// Draw the current strobe ROI rectangle on the video viewport and handle
/// operator drag-to-set when `roi_draw_mode` is active.
///
/// Coordinate system: the `StrobeRoi.rect` is stored in **frame pixel space**.
/// This function converts between screen space (egui logical pixels) and frame
/// space using the video display scale computed from `frame_resolution` and the
/// available panel size.
fn draw_strobe_roi_overlay(
    ui: &mut egui::Ui,
    strobe_roi: &mut StrobeRoi,
    roi_draw_mode: &mut bool,
    roi_drag_start: &mut Option<egui::Pos2>,
    frame_resolution: (u32, u32),
    was_in_draw_mode: bool,
) {
    let panel_rect = ui.max_rect();
    let (fw, fh) = frame_resolution;
    if fw == 0 || fh == 0 {
        return;
    }
    let scale = (panel_rect.width() / fw as f32).min(panel_rect.height() / fh as f32);
    let displayed_w = fw as f32 * scale;
    let displayed_h = fh as f32 * scale;
    let offset_x = panel_rect.min.x + (panel_rect.width() - displayed_w) / 2.0;
    let offset_y = panel_rect.min.y + (panel_rect.height() - displayed_h) / 2.0;

    let screen_to_frame = |p: egui::Pos2| -> egui::Pos2 {
        egui::pos2(
            ((p.x - offset_x) / scale).clamp(0.0, fw as f32),
            ((p.y - offset_y) / scale).clamp(0.0, fh as f32),
        )
    };
    let frame_to_screen = |p: egui::Pos2| -> egui::Pos2 {
        egui::pos2(p.x * scale + offset_x, p.y * scale + offset_y)
    };

    let painter = ui.painter_at(panel_rect);

    // ── ROI drag interaction ──────────────────────────────────────────────
    if was_in_draw_mode {
        let response = ui.interact(panel_rect, ui.id().with("roi_drag"), egui::Sense::drag());

        if response.drag_started() {
            *roi_drag_start = response.interact_pointer_pos();
        }

        if let Some(start) = *roi_drag_start {
            if let Some(current) = response.interact_pointer_pos() {
                // Draw in-progress rectangle.
                let preview = egui::Rect::from_two_pos(start, current);
                painter.rect(
                    preview,
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(255, 200, 0, 30),
                    egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(255, 200, 0, 200)),
                    egui::StrokeKind::Outside,
                );
            }
        }

        if response.drag_stopped() {
            if let (Some(start), Some(end)) = (*roi_drag_start, response.interact_pointer_pos()) {
                let r = egui::Rect::from_two_pos(screen_to_frame(start), screen_to_frame(end));
                if r.width() > 2.0 && r.height() > 2.0 {
                    strobe_roi.rect = Some(r);
                    strobe_roi.last_mean_luma = 0.0;
                }
            }
            *roi_drag_start = None;
            *roi_draw_mode = false;
        }

        // Hint text.
        painter.text(
            panel_rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            "Drag to set Strobe ROI — release to confirm",
            egui::FontId::proportional(12.0),
            egui::Color32::from_rgba_unmultiplied(255, 220, 60, 230),
        );
    }

    // ── Draw confirmed ROI ────────────────────────────────────────────────
    if let Some(roi) = strobe_roi.rect {
        let screen_rect = egui::Rect::from_two_pos(
            frame_to_screen(roi.min),
            frame_to_screen(roi.max),
        );
        let roi_color = if strobe_roi.armed {
            egui::Color32::from_rgba_unmultiplied(60, 220, 60, 180)  // green when armed
        } else {
            egui::Color32::from_rgba_unmultiplied(220, 180, 60, 140)  // amber during cooldown
        };
        painter.rect(
            screen_rect,
            0.0,
            egui::Color32::TRANSPARENT,
            egui::Stroke::new(1.5, roi_color),
            egui::StrokeKind::Outside,
        );
        painter.text(
            screen_rect.left_top() + egui::vec2(2.0, -14.0),
            egui::Align2::LEFT_TOP,
            "Strobe ROI",
            egui::FontId::proportional(10.0),
            roi_color,
        );
    }
}

// ── Calibration overlay ───────────────────────────────────────────────────────

fn draw_calibration_overlay(ui: &mut egui::Ui, config: &SessionConfig) {
    let rect = ui.max_rect();
    let painter = ui.painter_at(rect);
    let lane_count = config.lane_count.max(1) as f32;
    let pool_m = match config.pool_length {
        PoolLength::TwentyFive => 25.0f32,
        PoolLength::Fifty => 50.0f32,
    };

    let lane_stroke = egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(80, 180, 255, 160));
    let flag_stroke = egui::Stroke::new(2.0, egui::Color32::from_rgba_unmultiplied(255, 220, 60, 200));
    let label_color = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 180);

    // Horizontal lane dividers
    for i in 1..config.lane_count {
        let y = rect.top() + rect.height() * (i as f32 / lane_count);
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            lane_stroke,
        );
    }

    // Backstroke flag lines — 5 m from each end
    let flag_frac = 5.0 / pool_m;
    let x_left = rect.left() + rect.width() * flag_frac;
    let x_right = rect.right() - rect.width() * flag_frac;

    painter.line_segment(
        [egui::pos2(x_left, rect.top()), egui::pos2(x_left, rect.bottom())],
        flag_stroke,
    );
    painter.line_segment(
        [egui::pos2(x_right, rect.top()), egui::pos2(x_right, rect.bottom())],
        flag_stroke,
    );

    // Labels
    painter.text(
        egui::pos2(x_left + 4.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "5 m",
        egui::FontId::proportional(11.0),
        label_color,
    );
    painter.text(
        egui::pos2(x_right + 4.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "5 m",
        egui::FontId::proportional(11.0),
        label_color,
    );
    painter.text(
        egui::pos2(rect.left() + 4.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "⚙ Calibration mode — confirm or cancel in top bar",
        egui::FontId::proportional(12.0),
        egui::Color32::from_rgba_unmultiplied(255, 220, 60, 230),
    );
}

// ── Export tab ────────────────────────────────────────────────────────────────

fn draw_export_tab(
    ui:      &mut egui::Ui,
    export:  &mut ExportUiParams,
    actions: &mut UiSessionActions,
) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        // ── Output directory ──────────────────────────────────────────────
        ui.strong("Output Directory");
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            let dir_str = export.cfg.output_dir.to_string_lossy().into_owned();
            let mut dir_edit = dir_str;
            let response = ui.add(
                egui::TextEdit::singleline(&mut dir_edit)
                    .desired_width(ui.available_width() - 70.0),
            );
            if response.changed() {
                export.cfg.output_dir = std::path::PathBuf::from(&dir_edit);
            }
            if ui.button("Browse…").clicked() {
                if let Some(path) = rfd::FileDialog::new().pick_folder() {
                    export.cfg.output_dir = path;
                }
            }
        });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // ── Export buttons ────────────────────────────────────────────────
        ui.add_enabled_ui(!export.state.in_progress, |ui| {
            if ui
                .add_sized(
                    [ui.available_width(), 28.0],
                    egui::Button::new("Export All Formats")
                        .fill(egui::Color32::from_rgb(40, 100, 180)),
                )
                .clicked()
            {
                actions.trigger_export = Some(ExportFormat::All);
            }

            ui.add_space(4.0);

            // Individual format buttons — two per row
            let btn_w = (ui.available_width() - 8.0) / 2.0;
            ui.horizontal(|ui| {
                if ui
                    .add_sized([btn_w, 24.0], egui::Button::new("LENEX 3.0"))
                    .clicked()
                {
                    actions.trigger_export = Some(ExportFormat::Lenex);
                }
                if ui
                    .add_sized([btn_w, 24.0], egui::Button::new("JSON Sidecar"))
                    .clicked()
                {
                    actions.trigger_export = Some(ExportFormat::Json);
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add_sized([btn_w, 24.0], egui::Button::new("Excel (.xlsx)"))
                    .clicked()
                {
                    actions.trigger_export = Some(ExportFormat::Excel);
                }
                if ui
                    .add_sized([btn_w, 24.0], egui::Button::new("CSV (DuckDB)"))
                    .clicked()
                {
                    actions.trigger_export = Some(ExportFormat::Csv);
                }
            });
        });

        ui.add_space(8.0);

        // ── Status display ────────────────────────────────────────────────
        if export.state.in_progress {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Exporting…");
            });
        }

        if let Some(result) = &export.state.last_result {
            ui.add_space(4.0);
            if result.success {
                egui::Frame::default()
                    .fill(egui::Color32::from_rgba_unmultiplied(30, 120, 30, 80))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(80, 220, 100),
                            format!(
                                "Export complete in {}ms",
                                result.duration_ms
                            ),
                        );
                        ui.add_space(4.0);
                        for path in &result.files_written {
                            let name = path
                                .file_name()
                                .map(|f| f.to_string_lossy().into_owned())
                                .unwrap_or_else(|| path.to_string_lossy().into_owned());
                            if ui.link(&name).on_hover_text(path.to_string_lossy()).clicked() {
                                let dir = path.parent().unwrap_or(path);
                                let _ = std::process::Command::new("xdg-open")
                                    .arg(dir)
                                    .spawn();
                            }
                        }
                    });
            } else {
                egui::Frame::default()
                    .fill(egui::Color32::from_rgba_unmultiplied(160, 30, 30, 80))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(240, 100, 100),
                            format!(
                                "Export failed: {}",
                                result.error.as_deref().unwrap_or("unknown error")
                            ),
                        );
                    });
            }
        }
    });
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Enumerate V4L2 video devices on Linux.
fn scan_video_devices() -> Vec<String> {
    let Ok(rd) = std::fs::read_dir("/dev/") else {
        return Vec::new();
    };
    let mut devices: Vec<String> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("video") {
                Some(format!("/dev/{name}"))
            } else {
                None
            }
        })
        .collect();
    devices.sort();
    devices
}

/// Converts the egui video_viewport rect (logical px) to a Bevy camera Viewport
/// (physical px) and applies it to the 2D camera.
pub fn apply_video_viewport_system(
    layout: Res<UiLayout>,
    mut cameras: Query<&mut Camera>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let Ok(window) = windows.single() else { return };
    let Ok(mut camera) = cameras.single_mut() else { return };

    let rect = layout.video_viewport;
    if !rect.is_finite() || rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }

    let scale = window.scale_factor();
    let x = (rect.min.x * scale) as u32;
    let y = (rect.min.y * scale) as u32;
    let w = (rect.width() * scale) as u32;
    let h = (rect.height() * scale) as u32;

    if w > 0 && h > 0 {
        camera.viewport = Some(Viewport {
            physical_position: UVec2::new(x, y),
            physical_size: UVec2::new(w, h),
            ..default()
        });
    }
}

/// Draws all layer-painter overlays (bounding boxes, zone bands, speed trails)
/// on top of the video viewport.
///
/// Scheduled in `EguiPrimaryContextPass` after `draw_ui_system` so the
/// `layout.video_viewport` rect is already computed.
pub fn draw_overlay_system(
    mut contexts: EguiContexts,
    layout: Res<UiLayout>,
    vfr: Res<VideoFrameResource>,
    overlay_cfg: Res<OverlayConfig>,
    cal: Res<CalibrationResource>,
    config: Res<SessionConfigRes>,
    session_state: Res<SessionState>,
    swimmers: Query<(&TrackedSwimmer, &PoolPosition, &SwimmerLengthState, Option<&PositionHistory>)>,
) -> Result {
    if *session_state != SessionState::Live {
        return Ok(());
    }

    let ctx = contexts.ctx_mut()?;
    let (fw, fh) = vfr.resolution;
    let vt = ViewportTransform::new(layout.video_viewport, fw as f32, fh as f32);

    if overlay_cfg.show_zone_overlays {
        let pool_len = match config.0.pool_length {
            PoolLength::TwentyFive => 25.0,
            PoolLength::Fifty      => 50.0,
        };
        draw_zone_overlays(ctx, &vt, &cal.0, pool_len, overlay_cfg.show_calib_lines);
    }

    if overlay_cfg.show_speed_trails {
        let trail_data: Vec<_> = swimmers.iter()
            .filter_map(|(s, _, _, hist)| hist.map(|h| (s, h)))
            .collect();
        draw_speed_trails(ctx, &vt, &trail_data);
    }

    if overlay_cfg.show_bounding_boxes {
        let bbox_data: Vec<_> = swimmers.iter()
            .map(|(s, p, ls, _)| (s, p, ls))
            .collect();
        draw_bounding_boxes(ctx, &vt, &bbox_data);
    }

    Ok(())
}
