//! Bevy systems for detection, lane assignment, and pool-coordinate mapping.
//!
//! ## System graph (Phase 3)
//!
//! ```text
//! upload_video_frame_system (PreUpdate)
//!         │
//!         ▼
//! detection_system (Update)
//!   SessionState::Live → DetectorModel::detect → DetectionEvent
//!         │
//!         ▼
//! lane_assignment_system (Update, after detection_system)
//!   DetectionEvent → MultiTracker → lane + pool_x_m → SwimmerPositionEvent
//!         │
//!         ▼
//! swimmer_entity_system (Update, after lane_assignment_system)
//!   SwimmerPositionEvent → spawn/update/despawn TrackedSwimmer + PoolPosition entities
//!         │
//!         ▼
//! resolve_athlete_system (Update, after swimmer_entity_system)
//!   TrackedSwimmer.lane → HeatSheet → TrackedSwimmer.athlete_name
//! ```
//!
//! ## Frame data note
//! The stub model derives boxes from calibration geometry (lane_height_px,
//! frame dimensions) and does not touch pixel data.  When a real model is
//! wired (Phase 5), `VideoFrameResource` should be extended to cache raw RGBA
//! bytes so the preprocessor can produce a full `ProcessedFrame`.

use std::collections::HashMap;

use bevy::ecs::message::{Message, MessageReader, MessageWriter};
use bevy::prelude::*;
use meridian_cv::{
    BoundingBox, DetectorModel, MultiTracker, PreprocessConfig, ProcessedFrame, Preprocessor,
};

use crate::session::{ActiveHeat, CalibrationResource, HeatSheetResource, SessionState};
use crate::state_machine::SwimmerLengthState;
use crate::video::VideoFrameResource;

// ── Resources ─────────────────────────────────────────────────────────────────

/// Wraps the detection model so it can be stored as a Bevy `Resource`.
///
/// Initialised as a stub; call `try_load` to replace it with a real model.
#[derive(Resource)]
pub struct DetectorModelResource {
    pub model: DetectorModel,
}

impl Default for DetectorModelResource {
    fn default() -> Self {
        Self { model: DetectorModel::stub() }
    }
}

/// Wraps the `MultiTracker` as a Bevy `Resource`.
#[derive(Resource)]
pub struct TrackerResource {
    pub tracker: MultiTracker,
    /// Stateful preprocessor (holds rope EMA).
    /// Phase 5: feed real RGBA from VideoFrameResource into this each frame.
    pub preprocessor: Preprocessor,
}

impl Default for TrackerResource {
    fn default() -> Self {
        Self {
            tracker: MultiTracker::new(
                6,  // max_age: tolerate 6 missed frames (~100 ms at 60 Hz)
                2,  // min_hits: confirm after 2 consecutive matches
            ),
            preprocessor: Preprocessor::new(PreprocessConfig::default()),
        }
    }
}

// ── Components ────────────────────────────────────────────────────────────────

/// ECS component on a confirmed, active swimmer entity.
///
/// Spawned by `swimmer_entity_system` once a `MultiTracker` track is confirmed.
/// Despawned after the track has been absent from detection for
/// `STALE_FRAMES_BEFORE_DESPAWN` consecutive frames.
#[derive(Component)]
pub struct TrackedSwimmer {
    /// Stable ID from `MultiTracker` — unique within a session.
    pub track_id: u32,
    /// 1-based lane number derived from bounding-box vertical centre.
    pub lane: u8,
    /// Most recent bounding box in source-frame pixel coordinates.
    pub bbox: BoundingBox,
    /// Resolved athlete name from the active LENEX heat, if available.
    pub athlete_name: Option<String>,
    /// Consecutive frames this track has been absent from detection output.
    ///
    /// 0 = visible this frame; > 0 = tracker has not updated this swimmer
    /// for that many frames.  Used by the state machine (Step 5.4) to detect
    /// tracker reappearance after an underwater glide.
    pub frames_missed: u32,
    /// 0 = camera A, 1 = camera B.  Used by the handoff system (Phase 9.3) to
    /// distinguish which decoder's tracking this entity belongs to.
    pub camera_id: u8,
}

/// Marker component on camera-B swimmer entities (Step 9.3).
///
/// Before handoff these entities have `TrackedSwimmer + PoolPosition` but **no**
/// `SwimmerLengthState`, so the state machine skips them.  After handoff the
/// `handoff_system` inserts a cloned `SwimmerLengthState` and the state machine
/// picks up the entity naturally via its query filter.
#[derive(Component)]
pub struct CameraB;

/// Pool-space position, updated each frame alongside `TrackedSwimmer`.
///
/// Distance and speed are 0.0 until Phase 4 supplies a real `px_per_meter`.
/// `vx_ms` and `speed_ms` are populated by the velocity estimator (Step 5.6).
#[derive(Component, Default)]
pub struct PoolPosition {
    /// Metres from the camera-side wall along the pool axis.
    pub distance_m: f32,
    /// Signed velocity in m/s: positive = moving toward far wall, negative =
    /// moving toward near wall.  Updated each frame from `VelocityEstimator`.
    pub vx_ms: f32,
    /// Speed in m/s — absolute magnitude of `vx_ms`.
    pub speed_ms: f32,
}

/// Maps stable tracker IDs to Bevy entities so `swimmer_entity_system` can
/// update or despawn without a linear scan.
///
/// Value: `(Entity, frames_without_update)`.
#[derive(Resource, Default)]
pub struct SwimmerEntityMap(HashMap<u32, (Entity, u32)>);

/// Independent multi-tracker for camera B.
///
/// Uses its own `MultiTracker` instance so that camera-B track IDs do not
/// interfere with camera-A track IDs.
#[derive(Resource)]
pub struct TrackerResourceB {
    pub tracker: MultiTracker,
}

impl Default for TrackerResourceB {
    fn default() -> Self {
        Self {
            tracker: MultiTracker::new(6, 2),
        }
    }
}

/// Maps camera-B stable tracker IDs to Bevy entities.
///
/// Analogous to `SwimmerEntityMap` but for camera-B entities only.
#[derive(Resource, Default)]
pub struct SwimmerEntityMapB(pub HashMap<u32, (Entity, u32)>);

/// Number of consecutive frames without a position update before a
/// `TrackedSwimmer` entity is despawned.  At 60 fps this is ~0.5 s.
const STALE_FRAMES_BEFORE_DESPAWN: u32 = 30;

// ── Messages ──────────────────────────────────────────────────────────────────

/// Carries raw detector output for one frame.
///
/// Written by `detection_system`, read by `lane_assignment_system`.
#[derive(Debug, Clone)]
pub struct DetectionEvent(pub Vec<BoundingBox>);
impl Message for DetectionEvent {}

/// One swimmer's position in pool space after lane assignment and tracking.
#[derive(Debug, Clone)]
pub struct SwimmerPositionEvent {
    /// 1-based lane number (lane 1 = topmost lane in the camera frame).
    pub lane: u8,
    /// Distance from the near wall along the pool axis in metres.
    /// 0.0 while `CalibrationData.px_per_meter == 0.0` (Phase 4 fills this).
    pub pool_x_m: f32,
    /// Bounding box in *source-frame* pixel space.
    pub bbox: BoundingBox,
    /// Stable tracker ID for this swimmer (from `MultiTracker`).
    pub track_id: u32,
}
impl Message for SwimmerPositionEvent {}

/// Raw detector output for camera B's current frame (Step 9.3).
#[derive(Debug, Clone)]
pub struct DetectionEventB(pub Vec<BoundingBox>);
impl Message for DetectionEventB {}

/// One camera-B swimmer's position, already converted to pool coordinates
/// (Step 9.3).
///
/// Coordinate transform: camera B is at End B, so a raw `cx` of 0 is the End B
/// wall.  Pool coordinate (from End A) = `pool_length_m − raw_dist`.
#[derive(Debug, Clone)]
pub struct SwimmerPositionEventB {
    pub lane: u8,
    /// Distance from End A wall in metres (pool coordinates, same reference as camera A).
    pub pool_x_m: f32,
    pub bbox: BoundingBox,
    pub track_id: u32,
}
impl Message for SwimmerPositionEventB {}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Runs detection each frame when the session is `Live`.
///
/// Calls `DetectorModel::detect` with the current frame geometry and the
/// calibration lane parameters, then emits a `DetectionEvent`.
///
/// **Phase 5 upgrade**: extend `VideoFrameResource` to store the last RGBA
/// buffer, run `TrackerResource::preprocessor.process(...)`, and forward the
/// resulting `ProcessedFrame` to the model instead of the placeholder below.
pub fn detection_system(
    session_state: Res<SessionState>,
    vfr: Res<VideoFrameResource>,
    detector: Res<DetectorModelResource>,
    calibration: Res<CalibrationResource>,
    mut writer: MessageWriter<DetectionEvent>,
) {
    if *session_state != SessionState::Live {
        return;
    }
    let (fw, fh) = vfr.resolution;
    if fw == 0 || fh == 0 {
        return;
    }

    // Geometry from calibration (0.0 until Phase 4 fills real values).
    let (lane_count, lane_height_px) = match &calibration.0 {
        meridian_core::CalibrationStatus::Confirmed(cal) => {
            (cal.lane_count, cal.lane_height_px)
        }
        meridian_core::CalibrationStatus::Uncalibrated => return,
    };

    // Placeholder ProcessedFrame: the stub model ignores pixel data entirely.
    // Phase 5: replace with `tracker_res.preprocessor.process(rgba, fw, fh)`.
    let placeholder_frame = ProcessedFrame {
        chw: Vec::new(),
        width: fw,
        height: fh,
        rope_y_pixels: Vec::new(),
        tilt_degrees: 0.0,
    };

    let boxes = detector.model.detect(
        &placeholder_frame,
        lane_count,
        fw as f32,
        lane_height_px,
        fh as f32,
    );

    tracing::debug!(
        target: "meridian::detection",
        boxes = boxes.len(),
        "detection_system: emitting DetectionEvent"
    );

    writer.write(DetectionEvent(boxes));
}

/// Consumes `DetectionEvent`, feeds boxes through `MultiTracker`, assigns each
/// confirmed track to a swim lane, and emits `SwimmerPositionEvent`.
///
/// ### Lane assignment
/// Lane boundaries are computed from `lane_height_px` (or evenly spaced if
/// that is 0.0) and the frame height.  A box is assigned to the lane whose
/// band contains its vertical centre (`cy`).
///
/// ### Pool-coordinate transform
/// `pool_x_m = bbox.cx / px_per_meter`
/// This is 0.0 while `CalibrationData.px_per_meter == 0.0`; Phase 4 replaces
/// it with a perspective-corrected mapping.
pub fn lane_assignment_system(
    session_state: Res<SessionState>,
    vfr: Res<VideoFrameResource>,
    calibration: Res<CalibrationResource>,
    mut tracker_res: ResMut<TrackerResource>,
    mut reader: MessageReader<DetectionEvent>,
    mut writer: MessageWriter<SwimmerPositionEvent>,
) {
    if *session_state != SessionState::Live {
        return;
    }

    let (lane_count, lane_height_px, px_per_meter) = match &calibration.0 {
        meridian_core::CalibrationStatus::Confirmed(cal) => {
            (cal.lane_count, cal.lane_height_px, cal.px_per_meter)
        }
        meridian_core::CalibrationStatus::Uncalibrated => return,
    };

    let fh = vfr.resolution.1 as f32;

    // Compute lane band boundaries.
    let lh = if lane_height_px > 0.0 {
        lane_height_px
    } else if lane_count > 0 {
        fh / lane_count as f32
    } else {
        return;
    };

    // Build a DistanceMapping from the polynomial coefficients if available.
    let dist_mapping: Option<meridian_cv::DistanceMapping> =
        match &calibration.0 {
            meridian_core::CalibrationStatus::Confirmed(cal) => {
                cal.poly_coefficients.map(|c| meridian_cv::DistanceMapping {
                    coefficients: c,
                    valid_x_range: cal.poly_x_range.unwrap_or((0.0, f32::MAX)),
                    residual_rmse: cal.fit_rmse,
                })
            }
            _ => None,
        };

    for DetectionEvent(boxes) in reader.read() {
        let tracked = tracker_res.tracker.update(boxes);

        for tracked_obj in &tracked {
            let lane = lane_from_cy(tracked_obj.bbox.cy, lh, lane_count);
            let pool_x_m = if let Some(ref mapping) = dist_mapping {
                mapping.pool_dist_m(tracked_obj.bbox.cx).unwrap_or(0.0)
            } else if px_per_meter > 0.0 {
                tracked_obj.bbox.cx / px_per_meter
            } else {
                0.0
            };

            tracing::trace!(
                target: "meridian::lane",
                id = tracked_obj.id,
                lane,
                pool_x_m,
                cx = tracked_obj.bbox.cx,
                cy = tracked_obj.bbox.cy,
                "swimmer position"
            );

            writer.write(SwimmerPositionEvent {
                lane,
                pool_x_m,
                bbox: tracked_obj.bbox,
                track_id: tracked_obj.id,
            });
        }
    }
}

/// Consumes `SwimmerPositionEvent`s from `lane_assignment_system` and
/// maintains a set of `TrackedSwimmer` + `PoolPosition` ECS entities.
///
/// - New track IDs → spawn entity.
/// - Existing track IDs seen this frame → update components, reset stale counter.
/// - Existing track IDs not seen this frame → increment stale counter; despawn
///   after `STALE_FRAMES_BEFORE_DESPAWN` consecutive misses.
pub fn swimmer_entity_system(
    mut commands: Commands,
    mut entity_map: ResMut<SwimmerEntityMap>,
    mut reader: MessageReader<SwimmerPositionEvent>,
    mut swimmers: Query<(&mut TrackedSwimmer, &mut PoolPosition)>,
) {
    // Collect this frame's events keyed by track_id.
    let mut frame_events: HashMap<u32, SwimmerPositionEvent> = HashMap::new();
    for ev in reader.read() {
        frame_events.insert(ev.track_id, ev.clone());
    }

    // Age existing entries; update those seen this frame.
    let mut to_despawn: Vec<u32> = Vec::new();
    for (&track_id, (entity, age)) in entity_map.0.iter_mut() {
        if let Some(ev) = frame_events.remove(&track_id) {
            if let Ok((mut swimmer, mut pool_pos)) = swimmers.get_mut(*entity) {
                swimmer.lane = ev.lane;
                swimmer.bbox = ev.bbox;
                pool_pos.distance_m = ev.pool_x_m;
                swimmer.frames_missed = 0;
            }
            *age = 0;
        } else {
            *age += 1;
            if let Ok((mut swimmer, _)) = swimmers.get_mut(*entity) {
                swimmer.frames_missed = *age;
            }
            if *age > STALE_FRAMES_BEFORE_DESPAWN {
                to_despawn.push(track_id);
            }
        }
    }

    for track_id in to_despawn {
        if let Some((entity, _)) = entity_map.0.remove(&track_id) {
            commands.entity(entity).despawn();
        }
    }

    // Spawn entities for track IDs not yet in the map.
    for (track_id, ev) in frame_events {
        let entity = commands
            .spawn((
                TrackedSwimmer {
                    track_id,
                    lane: ev.lane,
                    bbox: ev.bbox,
                    athlete_name: None,
                    frames_missed: 0,
                    camera_id: 0,
                },
                PoolPosition { distance_m: ev.pool_x_m, vx_ms: 0.0, speed_ms: 0.0 },
                SwimmerLengthState::default(),
            ))
            .id();
        entity_map.0.insert(track_id, (entity, 0));
    }
}

/// Resolves athlete names from the active LENEX heat into `TrackedSwimmer` components.
///
/// Runs after `swimmer_entity_system`.  Builds a `lane → name` map from the
/// active heat's entries and writes it to each swimmer entity.  If no active
/// heat is set, athlete names are cleared.
pub fn resolve_athlete_system(
    mut swimmers: Query<&mut TrackedSwimmer>,
    heat_sheet: Res<HeatSheetResource>,
    active_heat: Res<ActiveHeat>,
) {
    let Some(ref sheet) = heat_sheet.data else {
        for mut s in swimmers.iter_mut() {
            s.athlete_name = None;
        }
        return;
    };

    let lane_to_name: HashMap<u8, String> =
        match (active_heat.event_index, active_heat.heat_index) {
            (Some(ev_idx), Some(heat_idx)) => sheet
                .events
                .get(ev_idx)
                .and_then(|ev| ev.heats.get(heat_idx))
                .map(|heat| {
                    heat.entries
                        .iter()
                        .filter_map(|entry| {
                            Some((entry.lane, sheet.athlete_for_entry(entry)?.full_name()))
                        })
                        .collect()
                })
                .unwrap_or_default(),
            _ => HashMap::new(),
        };

    for mut swimmer in swimmers.iter_mut() {
        let name = lane_to_name.get(&swimmer.lane).cloned();
        if swimmer.athlete_name != name {
            swimmer.athlete_name = name;
        }
    }
}

/// Map a bounding-box vertical centre to a 1-based lane number.
///
/// Lane 1 is the topmost band (smallest y values).  Clamps to `[1, lane_count]`.
pub(crate) fn lane_from_cy(cy: f32, lane_height_px: f32, lane_count: u8) -> u8 {
    let lane_zero = (cy / lane_height_px).floor() as i32;
    (lane_zero.clamp(0, lane_count as i32 - 1) as u8) + 1
}

// ── Camera B systems (Step 9.3) ───────────────────────────────────────────────

/// Runs detection on camera B frames.
///
/// Mirrors `detection_system` but reads from `VideoFrameResourceB` and emits
/// `DetectionEventB`.  Only active in dual-camera mode.
pub fn camera_b_detection_system(
    session_state: Res<SessionState>,
    vfr_b: Res<crate::video::VideoFrameResourceB>,
    detector: Res<DetectorModelResource>,
    calibration: Res<CalibrationResource>,
    decoder: Res<crate::video::VideoDecoderResource>,
    mut writer: bevy::ecs::message::MessageWriter<DetectionEventB>,
) {
    if decoder.camera_b.is_none() {
        return;
    }
    if *session_state != SessionState::Live {
        return;
    }

    let (fw, fh) = vfr_b.resolution;
    if fw == 0 || fh == 0 {
        return;
    }

    let (lane_count, lane_height_px) = match &calibration.0 {
        meridian_core::CalibrationStatus::Confirmed(cal) => (cal.lane_count, cal.lane_height_px),
        meridian_core::CalibrationStatus::Uncalibrated => return,
    };

    let placeholder_frame = ProcessedFrame {
        chw: Vec::new(),
        width: fw,
        height: fh,
        rope_y_pixels: Vec::new(),
        tilt_degrees: 0.0,
    };

    let boxes = detector.model.detect(
        &placeholder_frame,
        lane_count,
        fw as f32,
        lane_height_px,
        fh as f32,
    );
    writer.write(DetectionEventB(boxes));
}

/// Tracks camera-B detections and emits pool-coordinate positions.
///
/// Pool coordinate transform: camera B is mounted at End B, so its raw `cx`
/// increases toward End A.  The pool-coordinate distance from End A is therefore
/// `pool_length_m − (cx / px_per_meter)`.
pub fn camera_b_lane_assignment_system(
    session_state: Res<SessionState>,
    vfr_b: Res<crate::video::VideoFrameResourceB>,
    calibration: Res<CalibrationResource>,
    decoder: Res<crate::video::VideoDecoderResource>,
    mut tracker_b: ResMut<TrackerResourceB>,
    mut reader: bevy::ecs::message::MessageReader<DetectionEventB>,
    mut writer: bevy::ecs::message::MessageWriter<SwimmerPositionEventB>,
) {
    if decoder.camera_b.is_none() {
        return;
    }
    if *session_state != SessionState::Live {
        return;
    }

    let (lane_count, lane_height_px, px_per_meter, pool_length_m) = match &calibration.0 {
        meridian_core::CalibrationStatus::Confirmed(cal) => {
            (cal.lane_count, cal.lane_height_px, cal.px_per_meter, cal.pool_length_m)
        }
        meridian_core::CalibrationStatus::Uncalibrated => return,
    };

    let fh = vfr_b.resolution.1 as f32;
    let lh = if lane_height_px > 0.0 {
        lane_height_px
    } else if lane_count > 0 {
        fh / lane_count as f32
    } else {
        return;
    };

    for DetectionEventB(boxes) in reader.read() {
        let tracked = tracker_b.tracker.update(boxes);
        for tracked_obj in &tracked {
            let lane = lane_from_cy(tracked_obj.bbox.cy, lh, lane_count);
            // Camera B: End B wall ≡ cx ≈ 0 in camera B frame.
            // Pool distance from End A = pool_length_m - (cx / px_per_meter).
            let pool_x_m = if px_per_meter > 0.0 {
                (pool_length_m - tracked_obj.bbox.cx / px_per_meter).max(0.0)
            } else {
                0.0
            };

            tracing::trace!(
                target: "meridian::lane",
                id = tracked_obj.id,
                lane,
                pool_x_m,
                camera = "B",
                "camera B swimmer position"
            );

            writer.write(SwimmerPositionEventB {
                lane,
                pool_x_m,
                bbox: tracked_obj.bbox,
                track_id: tracked_obj.id,
            });
        }
    }
}

/// Maintains camera-B swimmer entities.
///
/// Entities are spawned with `TrackedSwimmer + PoolPosition + CameraB` but
/// **without** `SwimmerLengthState`.  The `handoff_system` (Step 9.3) inserts
/// `SwimmerLengthState` when the swimmer crosses the pool midpoint, at which
/// point `advance_state_machine_system` picks up the entity naturally.
pub fn camera_b_swimmer_entity_system(
    mut commands: Commands,
    mut entity_map_b: ResMut<SwimmerEntityMapB>,
    mut reader: bevy::ecs::message::MessageReader<SwimmerPositionEventB>,
    mut swimmers: Query<(&mut TrackedSwimmer, &mut PoolPosition), With<CameraB>>,
) {
    let mut frame_events: HashMap<u32, SwimmerPositionEventB> = HashMap::new();
    for ev in reader.read() {
        frame_events.insert(ev.track_id, ev.clone());
    }

    let mut to_despawn: Vec<u32> = Vec::new();
    for (&track_id, (entity, age)) in entity_map_b.0.iter_mut() {
        if let Some(ev) = frame_events.remove(&track_id) {
            if let Ok((mut swimmer, mut pool_pos)) = swimmers.get_mut(*entity) {
                swimmer.lane = ev.lane;
                swimmer.bbox = ev.bbox;
                pool_pos.distance_m = ev.pool_x_m;
                swimmer.frames_missed = 0;
            }
            *age = 0;
        } else {
            *age += 1;
            if let Ok((mut swimmer, _)) = swimmers.get_mut(*entity) {
                swimmer.frames_missed = *age;
            }
            if *age > STALE_FRAMES_BEFORE_DESPAWN {
                to_despawn.push(track_id);
            }
        }
    }

    for track_id in to_despawn {
        if let Some((entity, _)) = entity_map_b.0.remove(&track_id) {
            commands.entity(entity).despawn();
        }
    }

    for (track_id, ev) in frame_events {
        let entity = commands
            .spawn((
                TrackedSwimmer {
                    track_id,
                    lane: ev.lane,
                    bbox: ev.bbox,
                    athlete_name: None,
                    frames_missed: 0,
                    camera_id: 1,
                },
                PoolPosition { distance_m: ev.pool_x_m, vx_ms: 0.0, speed_ms: 0.0 },
                CameraB,
            ))
            .id();
        entity_map_b.0.insert(track_id, (entity, 0));
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_from_cy_first_lane() {
        // cy = 50, lh = 100 → lane_zero = 0 → lane 1.
        assert_eq!(lane_from_cy(50.0, 100.0, 8), 1);
    }

    #[test]
    fn lane_from_cy_second_lane() {
        assert_eq!(lane_from_cy(150.0, 100.0, 8), 2);
    }

    #[test]
    fn lane_from_cy_last_lane() {
        // cy = 750 in an 8-lane setup with lh=100 → lane_zero=7 → lane 8.
        assert_eq!(lane_from_cy(750.0, 100.0, 8), 8);
    }

    #[test]
    fn lane_from_cy_clamps_above_max() {
        // cy = 2000 well past the bottom → clamps to lane_count.
        assert_eq!(lane_from_cy(2000.0, 100.0, 8), 8);
    }

    #[test]
    fn lane_from_cy_clamps_below_zero() {
        assert_eq!(lane_from_cy(-10.0, 100.0, 8), 1);
    }

    #[test]
    fn lane_boundaries_four_lanes() {
        // 4 lanes at 200px each.
        assert_eq!(lane_from_cy(0.0, 200.0, 4), 1);
        assert_eq!(lane_from_cy(199.0, 200.0, 4), 1);
        assert_eq!(lane_from_cy(200.0, 200.0, 4), 2);
        assert_eq!(lane_from_cy(399.0, 200.0, 4), 2);
        assert_eq!(lane_from_cy(600.0, 200.0, 4), 4);
    }

    // ── Camera B coordinate transform (Step 9.3) ─────────────────────────────

    /// The pool-coordinate conversion that `camera_b_lane_assignment_system` applies:
    ///   pool_x_m = pool_length_m - (cx / px_per_meter)
    ///
    /// A swimmer at cx=0 in camera B's frame is at the End B wall, which is
    /// `pool_length_m` metres from End A in pool coordinates.
    fn camera_b_pool_x(cx: f32, px_per_meter: f32, pool_length_m: f32) -> f32 {
        (pool_length_m - cx / px_per_meter).max(0.0)
    }

    #[test]
    fn camera_b_cx_zero_is_far_wall_in_pool_coords() {
        // cx=0 → swimmer at End B wall → pool coord = pool_length_m
        let x = camera_b_pool_x(0.0, 40.0, 50.0);
        assert!((x - 50.0).abs() < 1e-4, "expected 50.0, got {x}");
    }

    #[test]
    fn camera_b_cx_midpoint_in_pool_coords() {
        // cx = 1000 px, px_per_meter = 40 → raw_dist = 25 m from End B
        // pool coord from End A = 50 - 25 = 25 m
        let x = camera_b_pool_x(1000.0, 40.0, 50.0);
        assert!((x - 25.0).abs() < 1e-4, "expected 25.0, got {x}");
    }

    #[test]
    fn camera_b_cx_far_end_clamps_to_zero() {
        // cx very large → raw dist > pool_length → clamp to 0.
        let x = camera_b_pool_x(10_000.0, 40.0, 50.0);
        assert_eq!(x, 0.0);
    }
}
