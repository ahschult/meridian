//! Phase 6 overlay rendering: bounding boxes, zone bands, speed trails,
//! live metrics accumulation, and pinned-lane detail.
//!
//! ## Architecture
//!
//! Data-update systems run in `Update` and maintain:
//! - [`PositionHistory`] — per-swimmer trail ring buffer (updated each frame).
//! - [`LiveMetrics`]     — per-lane snapshot built from event streams.
//!
//! Drawing is done by pure functions called from `draw_ui_system`
//! (`EguiPrimaryContextPass`), which hands them an `&egui::Context` and the
//! already-computed [`ViewportTransform`].

use std::collections::{HashMap, VecDeque};

use bevy::ecs::message::MessageReader;
use bevy::prelude::*;
use bevy_egui::egui;
use meridian_cv::DistanceMapping;
use meridian_ui::overlay::{lane_colour, ViewportTransform};

use crate::detection::{PoolPosition, TrackedSwimmer};
use crate::session::SessionState;
use crate::state_machine::{
    SplitEvent, SwimmerLengthState, SwimmerState, TurnEvent, UnderwaterMetrics,
    VideoTimeResource,
};

// ── OverlayConfig ─────────────────────────────────────────────────────────────

/// Operator-facing toggles for each overlay layer.
#[derive(Resource)]
pub struct OverlayConfig {
    pub show_bounding_boxes:  bool,
    pub show_zone_overlays:   bool,
    pub show_speed_trails:    bool,
    /// Draw dashed calibration reference lines (5 m / 10 m marks).
    pub show_calib_lines:     bool,
    pub show_lane_labels:     bool,
    /// Number of frames to keep in each swimmer's position trail.
    pub trail_length_frames:  usize,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            show_bounding_boxes: true,
            show_zone_overlays:  true,
            show_speed_trails:   true,
            show_calib_lines:    false,
            show_lane_labels:    true,
            trail_length_frames: 10,
        }
    }
}

// ── PositionHistory ───────────────────────────────────────────────────────────

/// One frame's position sample stored in a swimmer's trail buffer.
pub struct TrailPoint {
    pub cx_px:    f32,
    pub cy_px:    f32,
    pub speed_ms: f32,
    pub pts_us:   i64,
}

/// Ring buffer of recent frame positions attached to each `TrackedSwimmer`.
///
/// Points are **not** added while the swimmer is in `Underwater` state,
/// producing a natural gap in the trail at each turn.
#[derive(Component)]
pub struct PositionHistory {
    pub frames:  VecDeque<TrailPoint>,
    pub max_len: usize,
}

impl PositionHistory {
    pub fn new(max_len: usize) -> Self {
        Self { frames: VecDeque::new(), max_len }
    }
}

// ── PinnedLane ────────────────────────────────────────────────────────────────

/// The lane currently pinned in the Metrics sidebar detail card.
#[derive(Resource, Default)]
pub struct PinnedLane {
    pub lane_index: Option<u8>,
}

// ── LiveMetrics ───────────────────────────────────────────────────────────────

/// Accumulated live data for one lane within the current heat.
#[derive(Default)]
pub struct LaneMetricsSnapshot {
    pub athlete_name:        String,
    pub current_state:       SwimmerState,
    pub current_speed_ms:    f32,
    pub last_split_elapsed_s: Option<f32>,
    pub last_turn_time_s:    Option<f32>,
    pub last_underwater_m:   Option<f32>,
    pub last_carry_5m_ms:    Option<f32>,
    pub last_carry_10m_ms:   Option<f32>,
    pub current_length:      u32,
    /// All split events fired for this lane in the current heat.
    pub splits_this_heat:    Vec<SplitEvent>,
}

/// Per-lane metric snapshots, updated from event streams each frame.
#[derive(Resource, Default)]
pub struct LiveMetrics {
    pub by_lane: HashMap<u8, LaneMetricsSnapshot>,
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Inserts `PositionHistory` on swimmer entities that don't have it yet.
///
/// Runs after `swimmer_entity_system` so new entities are always covered.
pub fn init_position_history_system(
    mut commands: Commands,
    overlay_cfg:  Res<OverlayConfig>,
    swimmers:     Query<Entity, (With<TrackedSwimmer>, Without<PositionHistory>)>,
) {
    for entity in swimmers.iter() {
        commands
            .entity(entity)
            .insert(PositionHistory::new(overlay_cfg.trail_length_frames));
    }
}

/// Appends the current bounding-box centre to each swimmer's trail buffer.
///
/// Skips frames where the swimmer is `Underwater` — this creates a natural
/// gap in the rendered trail at each turn, which is visually correct.
pub fn update_position_history_system(
    overlay_cfg: Res<OverlayConfig>,
    vtr:         Res<VideoTimeResource>,
    mut swimmers: Query<(
        &TrackedSwimmer,
        &PoolPosition,
        &mut PositionHistory,
        &SwimmerLengthState,
    )>,
) {
    for (swimmer, pool_pos, mut hist, ls) in swimmers.iter_mut() {
        if ls.state == SwimmerState::Underwater {
            continue;
        }
        hist.max_len = overlay_cfg.trail_length_frames;
        hist.frames.push_back(TrailPoint {
            cx_px:    swimmer.bbox.cx,
            cy_px:    swimmer.bbox.cy,
            speed_ms: pool_pos.speed_ms,
            pts_us:   vtr.current_pts_us,
        });
        while hist.frames.len() > hist.max_len {
            hist.frames.pop_front();
        }
    }
}

/// Consumes split, turn, and underwater-metrics events and updates
/// `LiveMetrics` snapshots.  Also syncs current state and speed from ECS
/// so the sidebar always reflects the latest frame.
pub fn update_live_metrics_system(
    mut live_metrics:     ResMut<LiveMetrics>,
    mut split_reader:     MessageReader<SplitEvent>,
    mut turn_reader:      MessageReader<TurnEvent>,
    mut underwater_reader: MessageReader<UnderwaterMetrics>,
    swimmers:             Query<(&TrackedSwimmer, &PoolPosition, &SwimmerLengthState)>,
    session_state:        Res<SessionState>,
) {
    // Clear stale data when the session stops.
    if *session_state != SessionState::Live {
        if *session_state == SessionState::Configured {
            live_metrics.by_lane.clear();
        }
        return;
    }

    // Sync ECS state → snapshots every frame.
    for (swimmer, pool_pos, ls) in swimmers.iter() {
        let snap = live_metrics.by_lane
            .entry(swimmer.lane)
            .or_insert_with(LaneMetricsSnapshot::default);
        snap.athlete_name = swimmer.athlete_name.clone()
            .unwrap_or_else(|| format!("Lane {}", swimmer.lane));
        snap.current_state   = ls.state.clone();
        snap.current_speed_ms = pool_pos.speed_ms;
        snap.current_length  = ls.current_length;
    }

    for ev in split_reader.read() {
        let snap = live_metrics.by_lane
            .entry(ev.lane)
            .or_insert_with(LaneMetricsSnapshot::default);
        snap.last_split_elapsed_s = Some(ev.elapsed_s);
        snap.splits_this_heat.push(ev.clone());
    }

    for ev in turn_reader.read() {
        let snap = live_metrics.by_lane
            .entry(ev.lane)
            .or_insert_with(LaneMetricsSnapshot::default);
        snap.last_turn_time_s  = ev.wall_time_s;
        snap.last_carry_5m_ms  = ev.carry_speed_5m_ms;
        snap.last_carry_10m_ms = ev.carry_speed_10m_ms;
    }

    for ev in underwater_reader.read() {
        let snap = live_metrics.by_lane
            .entry(ev.lane)
            .or_insert_with(LaneMetricsSnapshot::default);
        snap.last_underwater_m = ev.underwater_distance_m;
    }
}

// ── Drawing functions ─────────────────────────────────────────────────────────

/// Draw coloured bounding boxes, athlete labels, and state dots over each
/// confirmed swimmer.
///
/// Each box is colour-coded by lane; a small dot at the bottom-right corner
/// shows the swimmer's current state machine state.
pub fn draw_bounding_boxes(
    ctx:      &egui::Context,
    vt:       &ViewportTransform,
    swimmers: &[(&TrackedSwimmer, &PoolPosition, &SwimmerLengthState)],
) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("bbox_overlay"),
    ));

    for (swimmer, pool_pos, ls) in swimmers {
        let lane_idx = swimmer.lane.saturating_sub(1);
        let colour   = lane_colour(lane_idx);
        let rect     = vt.frame_rect_to_screen(
            swimmer.bbox.cx, swimmer.bbox.cy,
            swimmer.bbox.w,  swimmer.bbox.h,
        );

        // Bounding box — stroke only, no fill.
        painter.rect(
            rect,
            0.0,
            egui::Color32::TRANSPARENT,
            egui::Stroke::new(2.0, colour),
            egui::StrokeKind::Outside,
        );

        // Name + speed label above box.
        let name  = swimmer.athlete_name.as_deref().unwrap_or("?");
        let label = format!("{name}  {:.1} m/s", pool_pos.speed_ms);
        painter.text(
            egui::pos2(rect.left(), rect.top() - 2.0),
            egui::Align2::LEFT_BOTTOM,
            label,
            egui::FontId::proportional(12.0),
            colour,
        );

        // State dot — small filled circle at bottom-right of box.
        painter.circle_filled(rect.right_bottom(), 5.0, state_dot_colour(&ls.state));
    }
}

fn state_dot_colour(state: &SwimmerState) -> egui::Color32 {
    match state {
        SwimmerState::Idle        => egui::Color32::GRAY,
        SwimmerState::Starting    => egui::Color32::WHITE,
        SwimmerState::Underwater  => egui::Color32::from_rgb( 80,  80, 255),
        SwimmerState::Swimming    => egui::Color32::from_rgb( 60, 200,  60),
        SwimmerState::TurnApproach => egui::Color32::YELLOW,
        SwimmerState::WallContact => egui::Color32::from_rgb(255, 100,   0),
        SwimmerState::Finished    => egui::Color32::WHITE,
    }
}

/// Draw semi-transparent pool zone bands.
///
/// Requires a confirmed polynomial calibration; silently skips when only a
/// placeholder (linear) mapping is present.
pub fn draw_zone_overlays(
    ctx:             &egui::Context,
    vt:              &ViewportTransform,
    calib:           &meridian_core::CalibrationStatus,
    pool_length_m:   f32,
    show_calib_lines: bool,
) {
    let meridian_core::CalibrationStatus::Confirmed(cal) = calib else { return };
    let (Some(coeffs), Some(x_range)) = (cal.poly_coefficients, cal.poly_x_range) else {
        return;
    };

    let mapping = DistanceMapping {
        coefficients:  coeffs,
        valid_x_range: x_range,
        residual_rmse: cal.fit_rmse,
    };

    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("zone_overlay"),
    ));

    let vr = vt.video_rect();

    // Zone boundary pixel X positions.
    let px_near5  = pool_dist_to_px(5.0,                  &mapping);
    let px_near10 = pool_dist_to_px(10.0,                 &mapping);
    let px_far10  = pool_dist_to_px(pool_length_m - 10.0, &mapping);
    let px_far5   = pool_dist_to_px(pool_length_m - 5.0,  &mapping);

    let blue  = egui::Color32::from_rgba_unmultiplied( 60, 120, 220, 40);
    let amber = egui::Color32::from_rgba_unmultiplied(240, 160,  30, 35);

    let px_start = Some(x_range.0);
    let px_end   = Some(x_range.1);

    draw_zone_band(&painter, vt, &vr, px_start,  px_near5,  blue);
    draw_zone_band(&painter, vt, &vr, px_near5,  px_near10, amber);
    draw_zone_band(&painter, vt, &vr, px_far10,  px_far5,   amber);
    draw_zone_band(&painter, vt, &vr, px_far5,   px_end,    blue);

    if show_calib_lines {
        let marks: &[(f32, &str)] = &[
            (5.0,                  "5m"),
            (10.0,                 "10m"),
            (pool_length_m - 10.0, "10m"),
            (pool_length_m - 5.0,  "5m"),
        ];
        for &(dist, label) in marks {
            if let Some(x_px) = pool_dist_to_px(dist, &mapping) {
                let sx = vt.frame_to_screen(x_px, 0.0).x;
                draw_dashed_vline(&painter, sx, vr.top(), vr.bottom(), label);
            }
        }
    }
}

fn draw_zone_band(
    painter:     &egui::Painter,
    vt:          &ViewportTransform,
    vr:          &egui::Rect,
    x_from_px:   Option<f32>,
    x_to_px:     Option<f32>,
    fill:        egui::Color32,
) {
    let (Some(a), Some(b)) = (x_from_px, x_to_px) else { return };
    let sx0 = vt.frame_to_screen(a, 0.0).x;
    let sx1 = vt.frame_to_screen(b, 0.0).x;
    let band = egui::Rect::from_x_y_ranges(
        sx0.min(sx1)..=sx0.max(sx1),
        vr.top()..=vr.bottom(),
    );
    painter.rect_filled(band, 0.0, fill);
}

fn draw_dashed_vline(
    painter: &egui::Painter,
    x:       f32,
    y_top:   f32,
    y_bot:   f32,
    label:   &str,
) {
    let colour = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 120);
    let stroke  = egui::Stroke::new(1.0, colour);
    let mut y   = y_top;
    let mut on  = true;
    while y < y_bot {
        let end = (y + 8.0).min(y_bot);
        if on {
            painter.line_segment([egui::pos2(x, y), egui::pos2(x, end)], stroke);
        }
        y  += 8.0;
        on  = !on;
    }
    painter.text(
        egui::pos2(x + 2.0, y_top + 4.0),
        egui::Align2::LEFT_TOP,
        label,
        egui::FontId::proportional(10.0),
        colour,
    );
}

/// Draw speed trails behind each swimmer.
///
/// Trail segments are colour-coded by acceleration (green = faster, red =
/// slower, yellow = steady) and fade from dim at the oldest point to bright
/// at the newest.
pub fn draw_speed_trails(
    ctx:      &egui::Context,
    vt:       &ViewportTransform,
    swimmers: &[(&TrackedSwimmer, &PositionHistory)],
) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("trail_overlay"),
    ));

    for (_, hist) in swimmers {
        if hist.frames.len() < 2 {
            continue;
        }
        let n = hist.frames.len();
        let points: Vec<egui::Pos2> = hist.frames.iter()
            .map(|p| vt.frame_to_screen(p.cx_px, p.cy_px))
            .collect();

        for seg_idx in 0..points.len() - 1 {
            let pa      = &hist.frames[seg_idx];
            let pb      = &hist.frames[seg_idx + 1];
            let colour  = trail_segment_colour(pa.speed_ms, pb.speed_ms);
            let age_ratio = seg_idx as f32 / (n - 1).max(1) as f32;
            let alpha   = (80.0 + 175.0 * age_ratio) as u8;
            let faded   = egui::Color32::from_rgba_unmultiplied(
                colour.r(), colour.g(), colour.b(), alpha,
            );
            painter.line_segment(
                [points[seg_idx], points[seg_idx + 1]],
                egui::Stroke::new(3.0, faded),
            );
        }
    }
}

fn trail_segment_colour(speed_a: f32, speed_b: f32) -> egui::Color32 {
    let delta = speed_b - speed_a;
    if delta > 0.05 {
        egui::Color32::from_rgb( 60, 220,  60) // accelerating — green
    } else if delta < -0.05 {
        egui::Color32::from_rgb(220,  60,  60) // decelerating — red
    } else {
        egui::Color32::from_rgb(220, 200,  40) // steady — yellow
    }
}

// ── Calibration inverse mapping ───────────────────────────────────────────────

/// Invert the degree-2 polynomial distance mapping using binary search.
///
/// Returns the pixel X coordinate that corresponds to `dist_m` metres from the
/// near wall, or `None` if `dist_m` is outside the calibrated range.
pub fn pool_dist_to_px(dist_m: f32, mapping: &DistanceMapping) -> Option<f32> {
    let (lo, hi) = mapping.valid_x_range;
    let val_lo   = mapping.pool_dist_m(lo)?;
    let val_hi   = mapping.pool_dist_m(hi)?;
    if dist_m < val_lo.min(val_hi) || dist_m > val_lo.max(val_hi) {
        return None;
    }
    // Polynomial is monotonically increasing over the calibrated range.
    let mut a = lo;
    let mut b = hi;
    for _ in 0..64 {
        let mid = (a + b) / 2.0;
        let v   = mapping.pool_dist_m(mid).unwrap_or(0.0);
        if (v - dist_m).abs() < 0.001 {
            return Some(mid);
        }
        if v < dist_m { a = mid; } else { b = mid; }
    }
    Some((a + b) / 2.0)
}

// ── Metrics sidebar drawing ───────────────────────────────────────────────────

/// Draw the full metrics sidebar tab: pinned-lane detail card (if any) + grid.
pub fn draw_metrics_tab(
    ui:           &mut egui::Ui,
    live_metrics: &LiveMetrics,
    pinned_lane:  &mut PinnedLane,
    source_path:  &str,
) {
    let filename = std::path::Path::new(source_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(source_path);
    ui.strong(filename);
    ui.add_space(4.0);

    if live_metrics.by_lane.is_empty() {
        ui.small("No swimmers tracked — start a live session.");
        return;
    }

    // ── Pinned lane detail card ───────────────────────────────────────────
    if let Some(lane) = pinned_lane.lane_index {
        if let Some(snap) = live_metrics.by_lane.get(&lane) {
            draw_pinned_card(ui, lane, snap, pinned_lane);
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
        }
    }

    // ── Per-lane grid ─────────────────────────────────────────────────────
    let mut sorted_lanes: Vec<u8> = live_metrics.by_lane.keys().cloned().collect();
    sorted_lanes.sort();

    egui::Grid::new("live_metrics_grid")
        .num_columns(6)
        .striped(true)
        .spacing([6.0, 4.0])
        .show(ui, |ui| {
            // Header.
            ui.small("Lane");
            ui.small("Athlete");
            ui.small("St");
            ui.small("Speed");
            ui.small("Split");
            ui.small("Turn");
            ui.end_row();

            for lane in &sorted_lanes {
                let snap = &live_metrics.by_lane[lane];
                let lane_idx = lane.saturating_sub(1);
                let colour   = meridian_ui::overlay::lane_colour(lane_idx);
                let is_pinned = pinned_lane.lane_index == Some(*lane);

                // Clickable row — pin / unpin.
                let row_id = egui::Id::new(("metrics_row", lane));
                let row_h  = 20.0;
                let (row_rect, row_resp) = ui.allocate_exact_size(
                    egui::vec2(0.0, row_h),
                    egui::Sense::click(),
                );
                if row_resp.clicked() {
                    pinned_lane.lane_index = if is_pinned { None } else { Some(*lane) };
                }
                if is_pinned {
                    ui.painter().rect_filled(
                        row_rect,
                        0.0,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 15),
                    );
                }
                let _ = row_id; // suppress warning

                ui.colored_label(colour, format!("{lane}"));
                ui.label(&snap.athlete_name);

                // State dot.
                let dot_colour = state_dot_colour(&snap.current_state);
                let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 5.0, dot_colour);

                if snap.current_speed_ms > 0.0 {
                    ui.label(format!("{:.2}", snap.current_speed_ms));
                } else {
                    ui.label("—");
                }

                match snap.last_split_elapsed_s {
                    Some(t) => ui.label(format!("{:.2}s", t)),
                    None    => ui.label("—"),
                };

                match snap.last_turn_time_s {
                    Some(t) => ui.label(format!("{:.2}s", t)),
                    None    => ui.label("—"),
                };

                ui.end_row();
            }
        });
}

fn draw_pinned_card(
    ui:          &mut egui::Ui,
    lane:        u8,
    snap:        &LaneMetricsSnapshot,
    pinned_lane: &mut PinnedLane,
) {
    let lane_idx = lane.saturating_sub(1);
    let colour   = meridian_ui::overlay::lane_colour(lane_idx);

    egui::Frame::default()
        .inner_margin(egui::Margin::same(8))
        .stroke(egui::Stroke::new(2.0, colour))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong(format!("LANE {} — {}", lane, snap.athlete_name.to_uppercase()));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("✕").on_hover_text("Unpin").clicked() {
                        pinned_lane.lane_index = None;
                    }
                });
            });

            ui.add_space(4.0);

            let state_label = format!("{:?}", snap.current_state);
            let dot_colour  = state_dot_colour(&snap.current_state);
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(r.center(), 4.0, dot_colour);
                ui.label(format!("{}    Speed: {:.2} m/s", state_label, snap.current_speed_ms));
            });

            ui.add_space(2.0);
            ui.label(format!("Length: {}", snap.current_length + 1));

            if let Some(s) = snap.last_split_elapsed_s {
                ui.label(format!("Split: {:.2}s", s));
            }
            if let Some(m) = snap.last_underwater_m {
                ui.label(format!("Underwater: {:.1}m", m));
            }
            if let Some(t) = snap.last_turn_time_s {
                ui.label(format!("Turn time: {:.2}s", t));
            }
            if let Some(v) = snap.last_carry_5m_ms {
                ui.label(format!("Carry @5m: {:.2} m/s", v));
            }
            if let Some(v) = snap.last_carry_10m_ms {
                ui.label(format!("Carry @10m: {:.2} m/s", v));
            }

            // Split timeline.
            if !snap.splits_this_heat.is_empty() {
                ui.add_space(6.0);
                draw_split_timeline(ui, &snap.splits_this_heat, colour);
            }
        });
}

/// Render a compact horizontal split-event timeline.
fn draw_split_timeline(
    ui:     &mut egui::Ui,
    splits: &[SplitEvent],
    colour: egui::Color32,
) {
    let desired_size = egui::vec2(ui.available_width(), 40.0);
    let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter    = ui.painter_at(rect);

    painter.rect_filled(rect, 2.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 60));

    let max_t = splits.iter().map(|s| s.elapsed_s).fold(0.0_f32, f32::max).max(1.0);

    for split in splits {
        let x = rect.left() + (split.elapsed_s / max_t) * rect.width();
        let y = rect.center().y;
        painter.circle_filled(egui::pos2(x, y), 4.0, colour);
        painter.text(
            egui::pos2(x, rect.top() + 2.0),
            egui::Align2::CENTER_TOP,
            format!("L{}", split.length + 1),
            egui::FontId::proportional(9.0),
            egui::Color32::from_rgba_unmultiplied(220, 220, 220, 180),
        );
    }
}

// ── Overlay toggles sidebar section ──────────────────────────────────────────

/// Draw the "Overlay" collapsing section inside the Session tab sidebar.
pub fn draw_overlay_toggles(ui: &mut egui::Ui, cfg: &mut OverlayConfig) {
    egui::CollapsingHeader::new("Overlay")
        .id_salt("overlay_toggles")
        .show(ui, |ui| {
            ui.checkbox(&mut cfg.show_bounding_boxes, "Bounding boxes");
            ui.checkbox(&mut cfg.show_zone_overlays,  "Zone overlays");
            ui.checkbox(&mut cfg.show_speed_trails,   "Speed trails");
            ui.checkbox(&mut cfg.show_calib_lines,    "Calibration lines");
            ui.checkbox(&mut cfg.show_lane_labels,    "Lane labels");
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label("Trail frames:");
                let mut len = cfg.trail_length_frames as u32;
                if ui.add(egui::DragValue::new(&mut len).range(3u32..=60u32)).changed() {
                    cfg.trail_length_frames = len as usize;
                }
            });
        });
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use meridian_cv::DistanceMapping;

    fn linear_mapping(pool_m: f32, frame_w: f32) -> DistanceMapping {
        // pool_dist_m = (1/frame_w * pool_m) * x  (linear, so a=0, b = pool_m/frame_w, c=0)
        let b = pool_m / frame_w;
        DistanceMapping {
            coefficients:  [0.0, b, 0.0],
            valid_x_range: (0.0, frame_w),
            residual_rmse: 0.0,
        }
    }

    #[test]
    fn pool_dist_to_px_midpoint_linear() {
        let m = linear_mapping(25.0, 1920.0);
        // 12.5 m should map to 960 px.
        let px = pool_dist_to_px(12.5, &m).unwrap();
        assert!((px - 960.0).abs() < 0.5, "expected ~960 px, got {px:.2}");
    }

    #[test]
    fn pool_dist_to_px_zero() {
        let m = linear_mapping(25.0, 1920.0);
        let px = pool_dist_to_px(0.0, &m).unwrap();
        assert!(px.abs() < 0.5, "expected ~0 px, got {px:.2}");
    }

    #[test]
    fn pool_dist_to_px_out_of_range_returns_none() {
        let m = linear_mapping(25.0, 1920.0);
        assert!(pool_dist_to_px(-1.0, &m).is_none());
        assert!(pool_dist_to_px(26.0, &m).is_none());
    }

    #[test]
    fn viewport_transform_frame_to_screen_no_letterbox() {
        use meridian_ui::overlay::ViewportTransform;
        let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1920.0, 1080.0));
        let vt = ViewportTransform::new(vp, 1920.0, 1080.0);
        let p  = vt.frame_to_screen(960.0, 540.0);
        assert!((p.x - 960.0).abs() < 0.5);
        assert!((p.y - 540.0).abs() < 0.5);
    }

    #[test]
    fn viewport_transform_letterbox_centred() {
        use meridian_ui::overlay::ViewportTransform;
        // 1280×720 video in a 1920×1080 panel → scale = 1920/1280 = 1.5
        // displayed: 1920×1080 → exactly fills — no bars
        let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1920.0, 1080.0));
        let vt = ViewportTransform::new(vp, 1280.0, 720.0);
        assert!((vt.scale - 1.5).abs() < 1e-4);
        // top-left frame pixel → (0,0) on screen
        let tl = vt.frame_to_screen(0.0, 0.0);
        assert!((tl.x).abs() < 0.5);
        assert!((tl.y).abs() < 0.5);
    }
}
