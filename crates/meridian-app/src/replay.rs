//! Phase 8.2 & 8.3 — Metric event buffer and replay controls.
//!
//! ## Overview
//!
//! Two separate concerns are implemented here:
//!
//! **8.2 — Metric Event Buffer**
//! [`MetricEventBuffer`] accumulates every metric event with its PTS timestamp.
//! During replay, [`replay_metric_emission_system`] walks the buffer over the
//! current scrub window and re-populates [`LiveMetrics`] from historical events.
//!
//! **8.3 — Replay State & Systems**
//! [`ReplayState`] tracks the current playback position and speed.
//! [`advance_replay_system`] advances it each frame at the chosen speed.
//! [`replay_frame_display_system`] reads the ring buffer to show historical
//! frames.  The transport bar is rendered by [`draw_replay_bar`], called from
//! `draw_ui_system`.

use std::collections::VecDeque;

use bevy::asset::RenderAssetUsages;
use bevy::ecs::message::MessageReader;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy_egui::egui;

use crate::overlay::{LiveMetrics, LaneMetricsSnapshot};
use crate::ring_buffer::VideoRingBufferResource;
use crate::state_machine::{
    SplitEvent, StartSignalEvent, TurnEvent, UnderwaterMetrics, VideoTimeResource,
};
use crate::video::VideoFrameResource;

// ── Metric event buffer ───────────────────────────────────────────────────────

/// Maximum number of events held in the buffer.
const METRIC_BUFFER_CAPACITY: usize = 50_000;

/// All metric event kinds that can be replayed.
#[derive(Debug, Clone)]
pub enum MetricEventKind {
    Split(SplitEvent),
    Turn(TurnEvent),
    Underwater(UnderwaterMetrics),
    StartSignal(StartSignalEvent),
}

/// One timestamped event entry.
#[derive(Debug, Clone)]
pub struct TimestampedMetricEvent {
    pub pts_us: i64,
    pub event: MetricEventKind,
}

/// Circular buffer of all metric events for the current session.
#[derive(Resource)]
pub struct MetricEventBuffer {
    pub events: VecDeque<TimestampedMetricEvent>,
    pub capacity: usize,
}

impl Default for MetricEventBuffer {
    fn default() -> Self {
        Self {
            events: VecDeque::new(),
            capacity: METRIC_BUFFER_CAPACITY,
        }
    }
}

impl MetricEventBuffer {
    pub fn push(&mut self, pts_us: i64, event: MetricEventKind) {
        if self.events.len() >= self.capacity {
            self.events.pop_front();
        }
        self.events.push_back(TimestampedMetricEvent { pts_us, event });
    }

    /// All events with `pts_us` in the inclusive range `[start, end]`.
    pub fn events_in_range(
        &self,
        start_pts: i64,
        end_pts: i64,
    ) -> impl Iterator<Item = &TimestampedMetricEvent> {
        self.events
            .iter()
            .filter(move |e| e.pts_us >= start_pts && e.pts_us <= end_pts)
    }
}

// ── Replay state ──────────────────────────────────────────────────────────────

/// All playback state for the replay mode.
#[derive(Resource, Default)]
pub struct ReplayState {
    /// Whether the operator is currently in replay mode.
    pub active: bool,
    /// Current scrub/playback position (PTS µs).
    pub current_pts: i64,
    /// 0.25, 0.5, or 1.0.
    pub playback_speed: f32,
    pub paused: bool,
    /// Start of the last metric-emission window (updated each frame).
    pub last_emitted_pts: i64,
    /// PTS of the most recent `StartSignalEvent` — for "Jump to Start".
    pub heat_start_pts: Option<i64>,
    /// PTS of the oldest available frame in the ring buffer.
    pub buffer_start_pts: Option<i64>,
    /// PTS of the most recently recorded frame in the ring buffer.
    pub buffer_end_pts: Option<i64>,
}

impl ReplayState {
    /// Enter replay mode, seeking to `heat_start_pts` if available.
    pub fn enter(&mut self, buffer_start: Option<i64>, buffer_end: Option<i64>, heat_start: Option<i64>) {
        self.active = true;
        self.paused = true;
        self.buffer_start_pts = buffer_start;
        self.buffer_end_pts = buffer_end;
        self.heat_start_pts = heat_start;
        self.playback_speed = 1.0;

        self.current_pts = match heat_start {
            Some(s) => s,
            None => buffer_end
                .map(|e| e.saturating_sub(30_000_000))
                .unwrap_or(0)
                .max(buffer_start.unwrap_or(0)),
        };
        self.last_emitted_pts = self.current_pts;
    }

    /// Exit replay mode.
    pub fn exit(&mut self) {
        self.active = false;
    }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// 8.2.2 — Accumulate all metric events into `MetricEventBuffer` with PTS.
pub fn accumulate_metric_event_buffer_system(
    mut buf: ResMut<MetricEventBuffer>,
    mut splits: MessageReader<SplitEvent>,
    mut turns: MessageReader<TurnEvent>,
    mut underwater: MessageReader<UnderwaterMetrics>,
    mut starts: MessageReader<StartSignalEvent>,
    time: Res<VideoTimeResource>,
) {
    let pts = time.current_pts_us;

    for e in splits.read() {
        buf.push(pts, MetricEventKind::Split(e.clone()));
    }
    for e in turns.read() {
        buf.push(pts, MetricEventKind::Turn(e.clone()));
    }
    for e in underwater.read() {
        buf.push(pts, MetricEventKind::Underwater(e.clone()));
    }
    for e in starts.read() {
        buf.push(pts, MetricEventKind::StartSignal(e.clone()));
    }
}

/// 8.2.3 — Re-emit metric events from the buffer over the current scrub window.
pub fn replay_metric_emission_system(
    buf: Res<MetricEventBuffer>,
    mut replay: ResMut<ReplayState>,
    mut live: ResMut<LiveMetrics>,
) {
    if !replay.active {
        return;
    }

    let window_start = replay.last_emitted_pts;
    let window_end = replay.current_pts;

    for ev in buf.events_in_range(window_start, window_end) {
        match &ev.event {
            MetricEventKind::Split(e) => {
                let snap = live.by_lane.entry(e.lane).or_insert_with(LaneMetricsSnapshot::default);
                snap.last_split_elapsed_s = Some(e.elapsed_s);
                snap.current_speed_ms = e.pool_speed_ms;
                snap.splits_this_heat.push(e.clone());
            }
            MetricEventKind::Turn(e) => {
                let snap = live.by_lane.entry(e.lane).or_insert_with(LaneMetricsSnapshot::default);
                snap.last_turn_time_s = e.wall_time_s;
                snap.last_underwater_m = e.underwater_distance_m;
                snap.last_carry_5m_ms = e.carry_speed_5m_ms;
                snap.last_carry_10m_ms = e.carry_speed_10m_ms;
            }
            MetricEventKind::Underwater(e) => {
                let snap = live.by_lane.entry(e.lane).or_insert_with(LaneMetricsSnapshot::default);
                if e.underwater_distance_m.is_some() {
                    snap.last_underwater_m = e.underwater_distance_m;
                }
            }
            MetricEventKind::StartSignal(_) => {}
        }
    }
}

/// 8.3.3 — Show the ring-buffer frame for the current replay position.
pub fn replay_frame_display_system(
    replay: Res<ReplayState>,
    ring_res: NonSend<VideoRingBufferResource>,
    mut vfr: ResMut<VideoFrameResource>,
    mut images: ResMut<Assets<Image>>,
) {
    if !replay.active {
        return;
    }

    let Some(ref ring) = ring_res.0 else {
        return;
    };

    let Some(slot) = ring.find_slot_for_pts(replay.current_pts) else {
        return;
    };

    let rgba_bytes = ring.read_frame_rgba(slot).to_vec();
    let w = ring.frame_width;
    let h = ring.frame_height;

    let Some(handle) = &vfr.image_handle else {
        return;
    };
    let Some(image) = images.get_mut(handle) else {
        return;
    };

    *image = Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba_bytes,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );

    // Keep vfr.last_pts_us in sync so overlay systems see the replay position.
    vfr.last_pts_us = replay.current_pts;
}

/// 8.3.4 — Advance the replay position each frame.
pub fn advance_replay_system(mut replay: ResMut<ReplayState>, time: Res<Time>) {
    if !replay.active || replay.paused {
        return;
    }

    let delta_video_us = (time.delta_secs() * replay.playback_speed * 1_000_000.0) as i64;

    replay.last_emitted_pts = replay.current_pts;
    let buffer_end = replay.buffer_end_pts.unwrap_or(i64::MAX);
    replay.current_pts = (replay.current_pts + delta_video_us).min(buffer_end);

    if replay.current_pts >= buffer_end {
        replay.paused = true;
    }
}

/// Keep `buffer_start_pts` / `buffer_end_pts` up to date from the ring buffer
/// so the scrubber range always reflects what's actually available.
pub fn sync_replay_buffer_bounds_system(
    ring_res: NonSend<VideoRingBufferResource>,
    mut replay: ResMut<ReplayState>,
) {
    let Some(ref ring) = ring_res.0 else { return };
    replay.buffer_start_pts = ring.oldest_pts();
    replay.buffer_end_pts = ring.newest_pts();
}

/// Record the PTS of the most recent camera-A `StartSignalEvent` for "Jump to Start".
pub fn record_heat_start_pts_system(
    mut starts: MessageReader<StartSignalEvent>,
    mut replay: ResMut<ReplayState>,
) {
    for e in starts.read() {
        if e.camera_id == 0 {
            replay.heat_start_pts = Some(e.pts_us);
        }
    }
}

// ── Replay controls UI ────────────────────────────────────────────────────────

/// Draw the replay transport bar at the bottom of the video viewport.
///
/// Called from `draw_ui_system` when `replay.active == true`.
pub fn draw_replay_bar(
    ctx: &egui::Context,
    replay: &mut ReplayState,
    metric_buf: &MetricEventBuffer,
) {
    egui::TopBottomPanel::bottom("replay_bar")
        .resizable(false)
        .show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                // Jump to start
                if ui
                    .button("⏮")
                    .on_hover_text("Jump to heat start")
                    .clicked()
                {
                    if let Some(s) = replay.heat_start_pts.or(replay.buffer_start_pts) {
                        replay.last_emitted_pts = replay.current_pts;
                        replay.current_pts = s;
                        replay.paused = true;
                    }
                }

                ui.separator();

                // Speed buttons
                for (label, speed) in [("0.25×", 0.25f32), ("0.5×", 0.5), ("1×", 1.0)] {
                    let active = (replay.playback_speed - speed).abs() < 0.01;
                    let btn = egui::Button::new(label).selected(active);
                    if ui.add(btn).clicked() {
                        replay.playback_speed = speed;
                        replay.paused = false;
                    }
                }

                ui.separator();

                // Play / pause
                let play_label = if replay.paused { "▶" } else { "⏸" };
                if ui.button(play_label).clicked() {
                    replay.paused = !replay.paused;
                }

                ui.separator();

                // Back to Live
                if ui
                    .button("⬤ Live")
                    .on_hover_text("Exit replay and return to live view")
                    .clicked()
                {
                    replay.exit();
                }

                // Time display — right-aligned
                let heat_start = replay
                    .heat_start_pts
                    .or(replay.buffer_start_pts)
                    .unwrap_or(0);
                let buffer_end = replay.buffer_end_pts.unwrap_or(heat_start);
                let elapsed_s = (replay.current_pts - heat_start) as f32 / 1_000_000.0;
                let total_s = (buffer_end - heat_start).max(0) as f32 / 1_000_000.0;

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!(
                        "{}  /  {}",
                        format_time(elapsed_s.max(0.0)),
                        format_time(total_s)
                    ));
                });
            });

            ui.add_space(2.0);

            // ── Timeline scrubber ─────────────────────────────────────────
            let heat_start = replay
                .heat_start_pts
                .or(replay.buffer_start_pts)
                .unwrap_or(0);
            let buffer_end = replay.buffer_end_pts.unwrap_or(heat_start);
            let total_s = (buffer_end - heat_start).max(0) as f32 / 1_000_000.0;
            let mut elapsed_s =
                ((replay.current_pts - heat_start) as f32 / 1_000_000.0).clamp(0.0, total_s);

            let scrub = ui.add(
                egui::Slider::new(&mut elapsed_s, 0.0..=total_s.max(0.001))
                    .show_value(false)
                    .trailing_fill(true),
            );

            if scrub.changed() {
                replay.last_emitted_pts = replay.current_pts;
                replay.current_pts = heat_start + (elapsed_s * 1_000_000.0) as i64;
                replay.paused = true;
            }

            // ── Split event tick marks on the scrubber ────────────────────
            if heat_start < buffer_end {
                let scrub_rect = scrub.rect;
                let painter = ui.painter_at(scrub_rect);

                for ev in metric_buf.events_in_range(heat_start, buffer_end) {
                    if let MetricEventKind::Split(_) = &ev.event {
                        let frac = (ev.pts_us - heat_start) as f32
                            / (buffer_end - heat_start) as f32;
                        let tick_x = scrub_rect.left() + frac * scrub_rect.width();
                        painter.line_segment(
                            [
                                egui::pos2(tick_x, scrub_rect.top()),
                                egui::pos2(tick_x, scrub_rect.bottom()),
                            ],
                            egui::Stroke::new(
                                1.5,
                                egui::Color32::from_rgba_unmultiplied(255, 220, 50, 180),
                            ),
                        );
                    }
                }
            }

            ui.add_space(4.0);
        });
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn format_time(s: f32) -> String {
    let s = s.max(0.0);
    let mins = (s / 60.0) as u32;
    let secs = s - (mins as f32 * 60.0);
    format!("{mins}:{secs:04.1}")
}
