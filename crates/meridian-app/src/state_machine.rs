//! Per-object state machine and heat-relative timing.
//!
//! Each confirmed tracked object entity carries a [`ObjectLengthState`] component
//! that tracks where in a run it currently is.  [`advance_state_machine_system`]
//! evaluates transition conditions each frame and drives the machine forward.
//!
//! ## State diagram
//!
//! ```text
//!                     StartSignalEvent
//!   Idle ─────────────────────────────► Starting
//!                                           │
//!                          threshold A      │
//!                                           ▼
//!                                      Phase1 ◄──────────────────┐
//!                                           │                     │
//!                          emergence        │     velocity        │
//!                          detected         ▼     reversal        │
//!                                      Active ──► Approach ──► Contact
//!                                           │
//!                          final run        │
//!                          + contact        ▼
//!                                      Finished
//! ```
//!
//! Implementation details (transition thresholds, sub-phase bookkeeping) are
//! not included in this public release.

use bevy::ecs::message::{Message, MessageReader, MessageWriter};
use bevy::prelude::*;
use meridian_cv::VelocityEstimator;

use crate::detection::{PoolPosition, TrackedSwimmer};
use crate::session::{CalibrationResource, SessionState};
use crate::video::VideoFrameResource;

// ── Enums ─────────────────────────────────────────────────────────────────────

/// Logical state of one tracked object within a single run.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SwimmerState {
    #[default]
    Idle,
    /// Start signal received; object at origin position.
    Starting,
    /// Non-visible phase (occlusion / submersion / out-of-frame).
    Underwater,
    /// Visible, actively tracked.
    Swimming,
    /// Within the approach zone, closing on a boundary.
    TurnApproach,
    /// Speed near-zero at a boundary position.
    WallContact,
    /// Final touch detected — terminal state.
    Finished,
}

/// Direction of travel along the primary axis.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum PoolDirection {
    /// Moving away from origin.
    #[default]
    ToFarWall,
    /// Moving back toward origin.
    ToNearWall,
}

/// Which boundary was contacted.
#[derive(Debug, Clone, PartialEq)]
pub enum WallSide {
    /// Origin-side boundary.
    NearWall,
    /// Far boundary.
    FarWall,
}

// ── Events ────────────────────────────────────────────────────────────────────

/// How the start signal was triggered.
#[derive(Debug, Clone, PartialEq)]
pub enum StartSignalSource {
    /// Luminance spike detected in the operator-defined strobe ROI.
    Strobe,
    /// Audio transient peak detected.
    Audio,
    /// Operator manual trigger.
    Manual,
}

/// Signals that a timed run has started.
#[derive(Debug, Clone)]
pub struct StartSignalEvent {
    /// PTS of the frame on which the start was detected (µs).
    pub pts_us: i64,
    /// What triggered this signal.
    pub source: StartSignalSource,
    /// Which camera detected the signal (0 = camera A, 1 = camera B).
    pub camera_id: u8,
}
impl Message for StartSignalEvent {}

/// A tracked object has crossed one of the intermediate distance marks.
#[derive(Debug, Clone)]
pub struct SplitEvent {
    pub track_id:      u32,
    pub lane:          u8,
    pub length:        u32,
    /// The mark crossed (m from push-off boundary).
    pub distance_m:    f32,
    /// Seconds since `StartSignalEvent`.
    pub elapsed_s:     f32,
    pub pts_us:        i64,
    pub pool_speed_ms: f32,
}
impl Message for SplitEvent {}

/// Full boundary-contact metrics emitted when the outbound final split fires.
///
/// All timed fields are `Option<f32>` — if tracking is lost during any sub-phase,
/// that field is `None` rather than a fabricated value.
#[derive(Debug, Clone)]
pub struct TurnEvent {
    pub track_id:              u32,
    pub lane:                  u8,
    pub length:                u32,
    pub wall:                  WallSide,
    pub approach_5m_split_s:   Option<f32>,
    pub approach_10m_split_s:  Option<f32>,
    pub wall_time_s:           Option<f32>,
    pub underwater_distance_m: Option<f32>,
    pub breakout_position_m:   Option<f32>,
    pub outbound_5m_split_s:   Option<f32>,
    pub outbound_10m_split_s:  Option<f32>,
    pub outbound_15m_split_s:  Option<f32>,
    pub carry_speed_5m_ms:     Option<f32>,
    pub carry_speed_10m_ms:    Option<f32>,
    pub pts_us:                i64,
}
impl Message for TurnEvent {}

/// Whether the occlusion phase follows the run start or a boundary contact.
#[derive(Debug, Clone, PartialEq)]
pub enum UnderwaterPhaseType {
    Start,
    Turn,
}

/// Entry data for one occlusion phase.
#[derive(Debug, Clone)]
pub struct UnderwaterPhase {
    pub entry_pts_us:     i64,
    pub entry_position_m: f32,
    pub phase_type:       UnderwaterPhaseType,
}

/// Metrics for one completed (or timed-out) occlusion phase.
///
/// Emitted on emergence detection.  When tracking is lost for an extended
/// period, `breakout_position_m` and `underwater_distance_m` are `None`.
#[derive(Debug, Clone)]
pub struct UnderwaterMetrics {
    pub track_id:              u32,
    pub lane:                  u8,
    pub length:                u32,
    pub phase:                 UnderwaterPhaseType,
    pub underwater_time_s:     f32,
    pub breakout_position_m:   Option<f32>,
    pub underwater_distance_m: Option<f32>,
    pub pts_us:                i64,
}
impl Message for UnderwaterMetrics {}

// ── Turn accumulator ──────────────────────────────────────────────────────────

/// Accumulates per-contact timestamps and metrics across the full cycle
/// (inbound → contact → push-off → outbound) for one boundary interaction.
///
/// Initialised on approach entry; emitted as [`TurnEvent`] when the outbound
/// final split fires; cleared from [`ObjectLengthState`] thereafter.
#[derive(Debug, Clone)]
pub struct TurnAccumulator {
    pub wall:                  WallSide,
    pub approach_5m_pts:       Option<i64>,
    pub approach_10m_pts:      Option<i64>,
    pub wall_contact_pts:      Option<i64>,
    pub push_pts:              Option<i64>,
    pub breakout_position_m:   Option<f32>,
    pub underwater_distance_m: Option<f32>,
    pub outbound_5m_pts:       Option<i64>,
    pub outbound_10m_pts:      Option<i64>,
    pub outbound_15m_pts:      Option<i64>,
    pub carry_speed_5m_ms:     Option<f32>,
    pub carry_speed_10m_ms:    Option<f32>,
}

// ── Component ─────────────────────────────────────────────────────────────────

/// Per-object state machine and progress tracking.
///
/// Spawned alongside every `TrackedSwimmer` entity by `swimmer_entity_system`.
/// Updated each frame by `advance_state_machine_system`.
///
/// `Clone` is derived so the handoff system can transfer state from a camera-A
/// entity to a camera-B entity when an object crosses the pool midpoint.
#[derive(Component, Clone, Default)]
pub struct SwimmerLengthState {
    pub state:               SwimmerState,
    pub current_length:      u32,
    pub direction:           PoolDirection,
    pub state_entered_pts:   i64,
    pub start_signal_pts:    Option<i64>,
    pub block_departure_pts: Option<i64>,
    pub current_underwater:  Option<UnderwaterPhase>,
    pub velocity_estimator:  VelocityEstimator,
    pub turn_accumulator:    Option<TurnAccumulator>,
    // Internal tracking fields not shown in this public release.
}

// ── Resource ──────────────────────────────────────────────────────────────────

/// Tracks run-relative elapsed time derived from the video stream PTS.
#[derive(Resource, Default)]
pub struct VideoTimeResource {
    pub current_pts_us:  i64,
    pub current_pts_b:   i64,
    pub heat_start_pts:  Option<i64>,
}

impl VideoTimeResource {
    /// Seconds elapsed since the start signal, or `None` before the run starts.
    pub fn elapsed_s(&self) -> Option<f32> {
        self.heat_start_pts
            .map(|start| (self.current_pts_us - start) as f32 / 1_000_000.0)
    }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Copies the latest frame PTS from `VideoFrameResource` into `VideoTimeResource`.
pub fn update_video_time_system(
    vfr: Res<VideoFrameResource>,
    mut vtr: ResMut<VideoTimeResource>,
) {
    vtr.current_pts_us = vfr.last_pts_us;
}

/// Drives the per-object state machine each frame.
///
/// Processing order (per tracked entity each frame):
/// 1. Consume any `StartSignalEvent` — transition all Idle objects to Starting.
/// 2. Update `VelocityEstimator` → write `PoolPosition.vx_ms` / `speed_ms`.
/// 3. Update direction from distance delta.
/// 4. Detect approach-zone inbound distance marks; record in `TurnAccumulator`.
/// 5. Detect outbound split mark crossings; emit `SplitEvent`; emit `TurnEvent`
///    when the outbound final mark fires.
/// 6. Evaluate state transition; apply post-transition bookkeeping.
///
/// Implementation not included in this public release.
pub fn advance_state_machine_system(
    _swimmers:          Query<(&TrackedSwimmer, &mut PoolPosition, &mut SwimmerLengthState)>,
    _split_events:      MessageWriter<SplitEvent>,
    _turn_events:       MessageWriter<TurnEvent>,
    _underwater_events: MessageWriter<UnderwaterMetrics>,
    _start_events:      MessageReader<StartSignalEvent>,
    _vtr:               ResMut<VideoTimeResource>,
    _calibration:       Res<CalibrationResource>,
    _session_state:     Res<SessionState>,
    _vfr:               Res<VideoFrameResource>,
) {
    // Implementation not included in this public release.
}

// ── Pure helpers ──────────────────────────────────────────────────────────────

/// Convert raw `distance_m` (from origin boundary) to the outbound distance
/// travelled from the push-off boundary this length.
pub(crate) fn outbound_distance(
    distance_m: f32,
    direction: &PoolDirection,
    pool_length_m: f32,
) -> f32 {
    match direction {
        PoolDirection::ToFarWall  => distance_m,
        PoolDirection::ToNearWall => pool_length_m - distance_m,
    }
}

/// Split marks fired (m from push-off boundary) — implementation not included.
pub const SPLIT_MARKS_M: &[f32] = &[5.0, 10.0, 15.0];

/// Return which split marks were crossed this frame, respecting the per-length
/// fired guard.
pub(crate) fn compute_split_crossings(
    prev: f32,
    curr: f32,
    marks_fired: &[bool; 3],
) -> [bool; 3] {
    let mut crossed = [false; 3];
    for (i, &mark) in SPLIT_MARKS_M.iter().enumerate() {
        if !marks_fired[i] && prev < mark && curr >= mark {
            crossed[i] = true;
        }
    }
    crossed
}

/// Evaluate whether a state transition should fire this frame.
/// Implementation not included in this public release.
pub(crate) fn evaluate_transition(
    _ls:                 &SwimmerLengthState,
    _pool:               &PoolPosition,
    _pool_length_m:      f32,
    _surfacing_detected: bool,
) -> Option<SwimmerState> {
    // Implementation not included in this public release.
    None
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn ls_in(state: SwimmerState, direction: PoolDirection) -> SwimmerLengthState {
        SwimmerLengthState { state, direction, ..Default::default() }
    }

    const POOL: f32 = 25.0;

    // ── outbound_distance ─────────────────────────────────────────────────────

    #[test]
    fn outbound_dist_to_far_wall_equals_raw_distance() {
        assert_eq!(outbound_distance(7.0, &PoolDirection::ToFarWall, POOL), 7.0);
    }

    #[test]
    fn outbound_dist_to_near_wall_is_complement() {
        assert_eq!(outbound_distance(20.0, &PoolDirection::ToNearWall, POOL), 5.0);
    }

    // ── compute_split_crossings ───────────────────────────────────────────────

    #[test]
    fn split_crossing_none_before_first_mark() {
        let crossed = compute_split_crossings(0.0, 4.9, &[false; 3]);
        assert_eq!(crossed, [false, false, false]);
    }

    #[test]
    fn split_crossing_fires_5m_mark() {
        let crossed = compute_split_crossings(4.8, 5.1, &[false; 3]);
        assert_eq!(crossed, [true, false, false]);
    }

    #[test]
    fn split_crossing_fires_10m_mark() {
        let crossed = compute_split_crossings(9.5, 10.2, &[false; 3]);
        assert_eq!(crossed, [false, true, false]);
    }

    #[test]
    fn split_crossing_fires_15m_mark() {
        let crossed = compute_split_crossings(14.9, 15.1, &[false; 3]);
        assert_eq!(crossed, [false, false, true]);
    }

    #[test]
    fn split_crossing_does_not_fire_already_fired_mark() {
        let marks_fired = [true, false, false];
        let crossed = compute_split_crossings(4.8, 5.2, &marks_fired);
        assert_eq!(crossed, [false, false, false]);
    }

    #[test]
    fn split_crossing_all_three_marks_in_one_frame_big_jump() {
        let crossed = compute_split_crossings(0.0, 20.0, &[false; 3]);
        assert_eq!(crossed, [true, true, true]);
    }

    #[test]
    fn split_crossing_exact_boundary_fires() {
        let crossed = compute_split_crossings(4.9, 5.0, &[false; 3]);
        assert_eq!(crossed, [true, false, false]);
    }

    #[test]
    fn split_return_leg_5m_mark_from_far_wall() {
        let prev_out = outbound_distance(20.5, &PoolDirection::ToNearWall, POOL);
        let curr_out = outbound_distance(19.8, &PoolDirection::ToNearWall, POOL);
        let crossed = compute_split_crossings(prev_out, curr_out, &[false; 3]);
        assert_eq!(crossed, [true, false, false], "5 m from far wall should fire");
    }

    // ── VideoTimeResource ────────────────────────────────────────────────────

    #[test]
    fn elapsed_s_none_before_heat_start() {
        let vtr = VideoTimeResource { current_pts_us: 5_000_000, current_pts_b: 0, heat_start_pts: None };
        assert_eq!(vtr.elapsed_s(), None);
    }

    #[test]
    fn elapsed_s_correct_after_start() {
        let vtr = VideoTimeResource {
            current_pts_us: 7_500_000,
            current_pts_b: 0,
            heat_start_pts: Some(5_000_000),
        };
        let elapsed = vtr.elapsed_s().unwrap();
        assert!((elapsed - 2.5).abs() < 1e-5, "expected 2.5 s, got {elapsed}");
    }
}
