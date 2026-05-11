//! Dual-camera synchronisation and midpoint handoff (Phase 9).
//!
//! ## Camera sync (Step 9.2)
//!
//! Both cameras observe the same physical start signal (starter's strobe).
//! [`camera_sync_system`] watches for `StartSignalEvent`s from each camera and
//! computes `sync_offset_us = pts_a − pts_b` once both have fired.
//!
//! To convert a camera-B PTS to the camera-A timeline:
//! ```text
//! camera_a_equivalent = camera_b_pts + sync_offset_us
//! ```
//!
//! ## Unified object timeline (Step 9.3)
//!
//! Objects crossing the midpoint hand off from camera-A tracking to camera-B
//! tracking.  [`handoff_system`] runs each frame and matches by lane index
//! (not visual re-identification); the [`SwimmerLengthState`] component is
//! cloned from the camera-A entity to the camera-B entity so the state machine
//! continues processing seamlessly.
//!
//! Handoff implementation details are not included in this public release.

use std::collections::{HashMap, HashSet};

use bevy::ecs::message::MessageReader;
use bevy::prelude::*;

use crate::detection::{CameraB, PoolPosition, TrackedSwimmer};
use crate::session::{CalibrationResource, SessionState};
use crate::state_machine::{StartSignalEvent, SwimmerLengthState};
use crate::ui::UiLayout;
use crate::video::VideoDecoderResource;

// ── Types ─────────────────────────────────────────────────────────────────────

/// Current state of dual-camera synchronisation.
#[derive(Debug, Clone, PartialEq)]
pub enum SyncStatus {
    /// Single-camera mode — camera B is not connected.
    SingleCamera,
    /// Camera B is connected; neither camera has detected a start signal yet.
    Unsynced,
    /// Camera A detected the signal first; waiting for camera B.
    WaitingForB { pts_a: i64 },
    /// Camera B detected the signal first; waiting for camera A.
    WaitingForA { pts_b: i64 },
    /// Both cameras detected the signal; offset is known.
    Synced { offset_ms: f32 },
}

impl SyncStatus {
    pub fn label(&self) -> String {
        match self {
            SyncStatus::SingleCamera => String::new(),
            SyncStatus::Unsynced => "Unsynced".into(),
            SyncStatus::WaitingForB { .. } => "Sync: waiting B".into(),
            SyncStatus::WaitingForA { .. } => "Sync: waiting A".into(),
            SyncStatus::Synced { offset_ms } => format!("Sync: {:+.1}ms", offset_ms),
        }
    }
}

/// Persistent sync state for the current session.
#[derive(Resource)]
pub struct CameraSyncState {
    pub status: SyncStatus,
    /// `pts_a − pts_b` in microseconds.
    ///
    /// Add this to any camera-B PTS to map it onto camera A's timeline.
    /// `None` until both cameras have fired a start signal.
    pub sync_offset_us: Option<i64>,
}

impl Default for CameraSyncState {
    fn default() -> Self {
        Self {
            status: SyncStatus::SingleCamera,
            sync_offset_us: None,
        }
    }
}

impl CameraSyncState {
    /// Map a camera-B PTS to the camera-A timeline.
    /// Returns the input unchanged when no offset is available.
    pub fn camera_b_to_a(&self, pts_b: i64) -> i64 {
        self.sync_offset_us
            .map(|off| pts_b + off)
            .unwrap_or(pts_b)
    }

    /// Reset for a new run, keeping camera-B connection state intact.
    pub fn reset(&mut self, has_camera_b: bool) {
        self.status = if has_camera_b {
            SyncStatus::Unsynced
        } else {
            SyncStatus::SingleCamera
        };
        self.sync_offset_us = None;
    }
}

// ── System ────────────────────────────────────────────────────────────────────

/// Watches `StartSignalEvent`s from both cameras and computes the sync offset
/// when both have fired for the same physical event.
///
/// Also writes the sync status label to `UiLayout` for display.
/// Runs in `Update` after all signal detection systems.
pub fn camera_sync_system(
    mut sync: ResMut<CameraSyncState>,
    mut events: MessageReader<StartSignalEvent>,
    decoder: Res<VideoDecoderResource>,
    mut layout: ResMut<UiLayout>,
) {
    if decoder.camera_b.is_none() {
        if sync.status != SyncStatus::SingleCamera {
            sync.status = SyncStatus::SingleCamera;
            sync.sync_offset_us = None;
        }
        return;
    }

    if sync.status == SyncStatus::SingleCamera {
        sync.status = SyncStatus::Unsynced;
    }

    for ev in events.read() {
        match (ev.camera_id, &sync.status) {
            (0, SyncStatus::Unsynced) => {
                sync.status = SyncStatus::WaitingForB { pts_a: ev.pts_us };
            }
            (1, SyncStatus::Unsynced) => {
                sync.status = SyncStatus::WaitingForA { pts_b: ev.pts_us };
            }
            (1, SyncStatus::WaitingForB { pts_a }) => {
                let offset_us = pts_a - ev.pts_us;
                let offset_ms = offset_us as f32 / 1_000.0;
                tracing::info!(
                    target: "meridian::sync",
                    "Cameras synced: offset = {:+.1} ms  (A PTS={:.3}s  B PTS={:.3}s)",
                    offset_ms, *pts_a as f32 / 1e6, ev.pts_us as f32 / 1e6,
                );
                sync.sync_offset_us = Some(offset_us);
                sync.status = SyncStatus::Synced { offset_ms };
            }
            (0, SyncStatus::WaitingForA { pts_b }) => {
                let offset_us = ev.pts_us - pts_b;
                let offset_ms = offset_us as f32 / 1_000.0;
                tracing::info!(
                    target: "meridian::sync",
                    "Cameras synced: offset = {:+.1} ms  (A PTS={:.3}s  B PTS={:.3}s)",
                    offset_ms, ev.pts_us as f32 / 1e6, *pts_b as f32 / 1e6,
                );
                sync.sync_offset_us = Some(offset_us);
                sync.status = SyncStatus::Synced { offset_ms };
            }
            _ => {}
        }
    }

    layout.sync_status_label = sync.status.label();
    layout.sync_is_synced = matches!(sync.status, SyncStatus::Synced { .. });
}

// ── Handoff (Step 9.3) ────────────────────────────────────────────────────────

/// Marker component added to camera-A entities after their state machine is
/// transferred to camera B.
#[derive(Component)]
pub struct HandedOff;

/// Per-run handoff tracking state for all lanes.
#[derive(Resource, Default)]
pub struct HandoffState {
    pending:   HashMap<u8, SwimmerLengthState>,
    completed: HashSet<u8>,
}

impl HandoffState {
    pub fn reset(&mut self) {
        self.pending.clear();
        self.completed.clear();
    }
}

/// Transfers object state from camera-A to camera-B entities at the pool midpoint.
///
/// Uses lane-index matching (not visual re-identification). Handles the edge case
/// where the object is not yet visible on camera B at handoff time (occluded /
/// out of frame) by deferring state transfer until camera B detects the object.
///
/// Implementation details not included in this public release.
pub fn handoff_system(
    _commands: Commands,
    _camera_a_entities: Query<
        (Entity, &TrackedSwimmer, &PoolPosition, &SwimmerLengthState),
        (Without<HandedOff>, Without<CameraB>),
    >,
    _camera_b_entities: Query<
        (Entity, &TrackedSwimmer),
        (With<CameraB>, Without<SwimmerLengthState>, Without<HandedOff>),
    >,
    _calibration: Res<CalibrationResource>,
    _sync: Res<CameraSyncState>,
    _handoff_state: ResMut<HandoffState>,
    _session_state: Res<SessionState>,
) {
    // Implementation not included in this public release.
}

/// Returns `true` when a camera-A object's pool distance warrants a handoff check.
pub(crate) fn should_trigger_handoff(distance_m: f32, pool_length_m: f32) -> bool {
    // Threshold factor not included in this public release.
    let _ = (distance_m, pool_length_m);
    false
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_b_to_a_with_offset() {
        let mut sync = CameraSyncState::default();
        sync.sync_offset_us = Some(16_000); // +16 ms
        assert_eq!(sync.camera_b_to_a(1_000_000), 1_016_000);
    }

    #[test]
    fn camera_b_to_a_without_offset_is_identity() {
        let sync = CameraSyncState::default();
        assert_eq!(sync.camera_b_to_a(999_999), 999_999);
    }

    #[test]
    fn reset_single_camera_stays_single() {
        let mut sync = CameraSyncState::default();
        sync.reset(false);
        assert_eq!(sync.status, SyncStatus::SingleCamera);
        assert_eq!(sync.sync_offset_us, None);
    }

    #[test]
    fn reset_dual_camera_sets_unsynced() {
        let mut sync = CameraSyncState::default();
        sync.sync_offset_us = Some(5000);
        sync.reset(true);
        assert_eq!(sync.status, SyncStatus::Unsynced);
        assert_eq!(sync.sync_offset_us, None);
    }

    #[test]
    fn status_labels() {
        assert_eq!(SyncStatus::SingleCamera.label(), "");
        assert_eq!(SyncStatus::Unsynced.label(), "Unsynced");
        assert!(SyncStatus::Synced { offset_ms: 12.5 }.label().contains("12.5"));
        assert!(SyncStatus::Synced { offset_ms: -3.0 }.label().contains("-3.0"));
    }

    #[test]
    fn handoff_state_reset_clears_pending_and_completed() {
        let mut hs = HandoffState::default();
        hs.completed.insert(3);
        hs.reset();
        assert!(hs.completed.is_empty());
        assert!(hs.pending.is_empty());
    }
}
