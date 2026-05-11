mod args;
mod calibration;
mod config;
mod detection;
mod export;
mod overlay;
mod replay;
mod ring_buffer;
mod session;
mod session_log;
mod start_signal;
mod state_machine;
mod sync;
mod ui;
mod video;

use bevy::ecs::message::MessageReader;
use bevy::prelude::*;
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};
use meridian_data::lenex::parse_lenex;
use meridian_ingest::{PoolEnd, VideoDecoder};

use args::LaunchArgs;
use calibration::{apply_detected_calibration, calibration_detection_system, CalibrationDetectionResult};
use config::{save_config, source_label_string};
use session::{ActiveHeat, CalibrationResource, HeatSheetResource, SessionState};
use overlay::{
    init_position_history_system, update_live_metrics_system, update_position_history_system,
    LiveMetrics, OverlayConfig, PinnedLane,
};
use ui::{
    apply_video_viewport_system, draw_overlay_system, draw_ui_system, ApplySessionEvent,
    SessionConfigRes, SourceLabel, UiLayout, UiSessionActions,
};
use detection::{
    lane_assignment_system, detection_system, resolve_athlete_system, swimmer_entity_system,
    camera_b_detection_system, camera_b_lane_assignment_system, camera_b_swimmer_entity_system,
    DetectionEvent, DetectionEventB, DetectorModelResource,
    SwimmerEntityMap, SwimmerEntityMapB,
    SwimmerPositionEvent, SwimmerPositionEventB,
    TrackerResource, TrackerResourceB,
};
use start_signal::{
    audio_start_detection_system, camera_b_strobe_detection_system,
    manual_start_system, strobe_detection_system,
    AudioBuffer, StrobeRoi,
};
use sync::{camera_sync_system, handoff_system, CameraSyncState, HandoffState};
use export::{
    poll_export_result_system, trigger_export_system,
    ExportConfig, ExportState,
};
use replay::{
    accumulate_metric_event_buffer_system, advance_replay_system,
    record_heat_start_pts_system, replay_frame_display_system,
    replay_metric_emission_system, sync_replay_buffer_bounds_system,
    MetricEventBuffer, ReplayState,
};
use ring_buffer::VideoRingBufferResource;
use session_log::{
    accumulate_session_log_system, autosave_session_log_system,
    AutosaveTimer, SessionLogResource,
};
use state_machine::{
    advance_state_machine_system, update_video_time_system,
    StartSignalEvent, SplitEvent, TurnEvent, UnderwaterMetrics, VideoTimeResource,
};
use video::{
    setup_video_display, update_video_sprite_system, upload_video_frame_system, IngestTelemetry,
    VideoDecoderResource, VideoFrameResource, VideoFrameResourceB,
};

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("meridian=debug".parse().unwrap()),
        )
        .init();

    let args = LaunchArgs::parse();

    let mut session_config = config::load_config().unwrap_or_default();
    if let Some(source) = args.source {
        use meridian_ingest::VideoSource;
        match &source {
            VideoSource::Camera { device_path } => {
                session_config.source_kind = config::SourceKind::Camera;
                session_config.device_path = device_path.clone();
            }
            VideoSource::File { path } => {
                session_config.source_kind = config::SourceKind::File;
                session_config.file_path = path.clone();
            }
            VideoSource::Stream { url } => {
                session_config.source_kind = config::SourceKind::Stream;
                session_config.stream_url = url.clone();
            }
        }
    }

    let initial_source = session_config.active_source();
    let source_label = source_label_string(&initial_source);

    let pool_end_a = match session_config.camera_position {
        config::CameraPosition::EndA => PoolEnd::A,
        config::CameraPosition::EndB => PoolEnd::B,
    };

    let camera_a = match VideoDecoder::open(initial_source, 0, pool_end_a) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Failed to open video source: {e}");
            std::process::exit(1);
        }
    };

    let camera_b = session_config.active_source_b().and_then(|src| {
        let end_b = session_config.pool_end_b();
        match VideoDecoder::open(src, 1, end_b) {
            Ok(d) => {
                tracing::info!("Camera B decoder opened ({:?})", end_b);
                Some(d)
            }
            Err(e) => {
                tracing::warn!("Failed to open camera B: {e} — continuing single-camera");
                None
            }
        }
    });

    let decoder = video::VideoDecoderResource { camera_a, camera_b };

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Meridian".into(),
                mode: bevy::window::WindowMode::BorderlessFullscreen(
                    bevy::window::MonitorSelection::Primary,
                ),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin::default())
        // Resources
        .insert_resource(decoder)
        .insert_resource(SourceLabel(source_label))
        .insert_resource(SessionConfigRes(session_config))
        .init_resource::<VideoFrameResource>()
        .init_resource::<VideoFrameResourceB>()
        .init_resource::<IngestTelemetry>()
        .init_resource::<CameraSyncState>()
        .init_resource::<UiLayout>()
        .init_resource::<UiSessionActions>()
        .init_resource::<SessionState>()
        .init_resource::<HeatSheetResource>()
        .init_resource::<ActiveHeat>()
        .init_resource::<CalibrationResource>()
        .init_resource::<DetectorModelResource>()
        .init_resource::<TrackerResource>()
        .init_resource::<SwimmerEntityMap>()
        .init_resource::<TrackerResourceB>()
        .init_resource::<SwimmerEntityMapB>()
        .init_resource::<HandoffState>()
        .init_resource::<CalibrationDetectionResult>()
        .init_resource::<VideoTimeResource>()
        .init_resource::<StrobeRoi>()
        .init_resource::<AudioBuffer>()
        .init_resource::<OverlayConfig>()
        .init_resource::<LiveMetrics>()
        .init_resource::<PinnedLane>()
        .init_resource::<SessionLogResource>()
        .init_resource::<AutosaveTimer>()
        .init_resource::<ExportConfig>()
        .init_resource::<ExportState>()
        .init_resource::<MetricEventBuffer>()
        .init_resource::<ReplayState>()
        .insert_non_send_resource(VideoRingBufferResource::default())
        // Messages
        .add_message::<ApplySessionEvent>()
        .add_message::<DetectionEvent>()
        .add_message::<DetectionEventB>()
        .add_message::<SwimmerPositionEvent>()
        .add_message::<SwimmerPositionEventB>()
        .add_message::<StartSignalEvent>()
        .add_message::<SplitEvent>()
        .add_message::<TurnEvent>()
        .add_message::<UnderwaterMetrics>()
        // Systems
        .add_systems(Startup, setup_video_display)
        .add_systems(PreUpdate, (
            upload_video_frame_system,
            calibration_detection_system.after(upload_video_frame_system),
            update_video_time_system.after(upload_video_frame_system),
            sync_replay_buffer_bounds_system.after(upload_video_frame_system),
            replay_frame_display_system.after(sync_replay_buffer_bounds_system),
        ))
        .add_systems(EguiPrimaryContextPass, (
            draw_ui_system,
            draw_overlay_system.after(draw_ui_system),
        ))
        .add_systems(
            Update,
            (
                apply_session_system,
                process_ui_actions_system,
                apply_video_viewport_system,
                update_video_sprite_system,
                detection_system,
                lane_assignment_system.after(detection_system),
                swimmer_entity_system.after(lane_assignment_system),
                resolve_athlete_system.after(swimmer_entity_system),
                strobe_detection_system,
                audio_start_detection_system,
                manual_start_system.before(process_ui_actions_system),
                advance_state_machine_system
                    .after(swimmer_entity_system)
                    .after(strobe_detection_system)
                    .after(audio_start_detection_system)
                    .after(manual_start_system),
                accumulate_session_log_system
                    .after(advance_state_machine_system),
                accumulate_metric_event_buffer_system
                    .after(advance_state_machine_system),
                record_heat_start_pts_system
                    .after(advance_state_machine_system),
                autosave_session_log_system,
                trigger_export_system
                    .after(process_ui_actions_system),
                poll_export_result_system
                    .after(trigger_export_system),
                advance_replay_system,
                replay_metric_emission_system
                    .after(advance_replay_system),
            ),
        )
        .add_systems(
            Update,
            (
                init_position_history_system.after(swimmer_entity_system),
                update_position_history_system
                    .after(swimmer_entity_system)
                    .after(advance_state_machine_system),
                update_live_metrics_system.after(advance_state_machine_system),
                // Camera B detection, sync, and midpoint handoff.
                camera_b_strobe_detection_system,
                camera_sync_system
                    .after(strobe_detection_system)
                    .after(camera_b_strobe_detection_system)
                    .after(audio_start_detection_system)
                    .after(manual_start_system),
                camera_b_detection_system,
                camera_b_lane_assignment_system.after(camera_b_detection_system),
                camera_b_swimmer_entity_system.after(camera_b_lane_assignment_system),
                handoff_system
                    .after(swimmer_entity_system)
                    .after(camera_b_swimmer_entity_system)
                    .after(camera_sync_system),
            ),
        )
        .run();
}

/// Handles `ApplySessionEvent`: swaps the video decoder(s), updates the source
/// label, saves config to disk, and transitions `SessionState` to `Configured`.
fn apply_session_system(
    mut events: MessageReader<ApplySessionEvent>,
    mut decoder_res: ResMut<VideoDecoderResource>,
    mut source_label: ResMut<SourceLabel>,
    mut session_state: ResMut<SessionState>,
    mut layout: ResMut<UiLayout>,
    mut config_res: ResMut<SessionConfigRes>,
) {
    for ApplySessionEvent(new_config) in events.read() {
        let source_a = new_config.active_source();
        let pool_end_a = match new_config.camera_position {
            config::CameraPosition::EndA => PoolEnd::A,
            config::CameraPosition::EndB => PoolEnd::B,
        };

        match VideoDecoder::open(source_a.clone(), 0, pool_end_a) {
            Ok(new_a) => {
                // Open camera B if configured; non-fatal on failure.
                let new_b = new_config.active_source_b().and_then(|src| {
                    let end_b = new_config.pool_end_b();
                    match VideoDecoder::open(src, 1, end_b) {
                        Ok(d) => {
                            tracing::info!("Camera B decoder opened ({:?})", end_b);
                            Some(d)
                        }
                        Err(e) => {
                            tracing::warn!("Failed to open camera B: {e} — single-camera mode");
                            None
                        }
                    }
                });

                decoder_res.camera_a = new_a;
                decoder_res.camera_b = new_b;
                source_label.0 = source_label_string(&source_a);
                *session_state = SessionState::Configured;
                layout.connect_error = None;
                save_config(&new_config);
                config_res.0 = new_config.clone();
                tracing::info!("Session applied: {}", source_label.0);
            }
            Err(e) => {
                let msg = format!("Failed to open source: {e}");
                tracing::warn!("{msg}");
                layout.connect_error = Some(msg);
            }
        }
    }
}

/// Drains `UiSessionActions` and applies session-control, calibration, and
/// LENEX-load requests written by `draw_ui_system` during the preceding
/// `PreUpdate` pass.
fn process_ui_actions_system(
    mut actions: ResMut<UiSessionActions>,
    mut session_state: ResMut<SessionState>,
    mut cal: ResMut<CalibrationResource>,
    mut heat_sheet: ResMut<HeatSheetResource>,
    mut active_heat: ResMut<ActiveHeat>,
    config: Res<SessionConfigRes>,
    detection_result: Res<CalibrationDetectionResult>,
    mut export_state: ResMut<ExportState>,
    mut replay_state: ResMut<ReplayState>,
    ring_res: NonSend<VideoRingBufferResource>,
    decoder: Res<VideoDecoderResource>,
    mut cam_sync: ResMut<CameraSyncState>,
    mut handoff_state: ResMut<HandoffState>,
) {
    // ── Session start / stop ──────────────────────────────────────────────
    if actions.start_session && *session_state == SessionState::Configured {
        *session_state = SessionState::Live;
        // Reset sync state and handoff tracking for the new heat.
        cam_sync.reset(decoder.camera_b.is_some());
        handoff_state.reset();
        tracing::info!("Session started");
    }
    if actions.stop_session && *session_state == SessionState::Live {
        *session_state = SessionState::Configured;
        tracing::info!("Session stopped — triggering auto-export");
        // 7.6.5: auto-export all formats on session stop.
        actions.trigger_export = Some(export::ExportFormat::All);
        export_state.show_session_end_modal = true;
    }

    // ── Calibration ───────────────────────────────────────────────────────
    if actions.start_calibration && *session_state == SessionState::Configured {
        *session_state = SessionState::Calibrating;
        tracing::info!("Entering calibration mode");
    }
    if actions.cancel_calibration && *session_state == SessionState::Calibrating {
        *session_state = SessionState::Configured;
        tracing::info!("Calibration cancelled");
    }
    if actions.confirm_calibration && *session_state == SessionState::Calibrating {
        let pool_m = match config.0.pool_length {
            config::PoolLength::TwentyFive => 25.0,
            config::PoolLength::Fifty => 50.0,
        };
        let used_detection =
            apply_detected_calibration(&detection_result, &mut cal, pool_m, config.0.lane_count);
        if !used_detection {
            // Fall back to placeholder if detection hasn't run or fit failed.
            cal.confirm_placeholder(pool_m, config.0.lane_count);
            tracing::info!(
                "Calibration confirmed (placeholder): {}m {} lanes",
                pool_m,
                config.0.lane_count
            );
        } else {
            tracing::info!(
                "Calibration confirmed (auto-detected): {}m {} lanes, RMSE ±{:.3}m",
                pool_m,
                config.0.lane_count,
                detection_result.fit_rmse,
            );
        }
        *session_state = SessionState::Configured;
    }

    // ── LENEX load ────────────────────────────────────────────────────────
    if let Some(path) = actions.load_lenex.take() {
        match std::fs::read_to_string(&path) {
            Err(e) => {
                let msg = format!("Cannot read {path}: {e}");
                tracing::warn!("{msg}");
                heat_sheet.data = None;
                heat_sheet.load_error = Some(msg);
            }
            Ok(xml) => match parse_lenex(&xml) {
                Ok(sheet) => {
                    tracing::info!(
                        "Loaded heat sheet: {} ({} events, {} athletes)",
                        sheet.meet_name,
                        sheet.events.len(),
                        sheet.athletes.len()
                    );
                    heat_sheet.data = Some(sheet);
                    heat_sheet.load_error = None;
                    active_heat.event_index = None;
                    active_heat.heat_index = None;
                }
                Err(e) => {
                    let msg = format!("LENEX parse error: {e}");
                    tracing::warn!("{msg}");
                    heat_sheet.data = None;
                    heat_sheet.load_error = Some(msg);
                }
            },
        }
    }

    // ── Active heat selection ─────────────────────────────────────────────
    if let Some((ev_idx, heat_idx)) = actions.select_heat.take() {
        active_heat.event_index = Some(ev_idx);
        active_heat.heat_index = Some(heat_idx);
        tracing::debug!("Active heat set: event {ev_idx} heat {heat_idx}");
    }

    // ── Enter replay mode ─────────────────────────────────────────────────
    if actions.enter_replay && !replay_state.active {
        let (buf_start, buf_end) = ring_res.0.as_ref()
            .map(|r| (r.oldest_pts(), r.newest_pts()))
            .unwrap_or((None, None));
        let heat_start = replay_state.heat_start_pts;
        replay_state.enter(buf_start, buf_end, heat_start);
        tracing::info!("Entering replay mode");
    }

    // Clear boolean flags.
    actions.start_session = false;
    actions.stop_session = false;
    actions.start_calibration = false;
    actions.confirm_calibration = false;
    actions.cancel_calibration = false;
    actions.enter_replay = false;
}
