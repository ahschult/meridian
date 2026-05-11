use bevy::prelude::*;

use meridian_core::{CalibrationData, CalibrationStatus};
use meridian_data::lenex::HeatSheet;

// ── Session state ─────────────────────────────────────────────────────────────

/// Tracks the high-level state of the current operator session.
/// Drives which UI panels and controls are active.
#[derive(Resource, Default, PartialEq, Clone, Copy)]
pub enum SessionState {
    #[default]
    Idle,
    /// Source connected, video running.
    Configured,
    /// In calibration mode.
    Calibrating,
    /// Calibrated, LENEX loaded, actively capturing.
    Live,
    /// Reviewing the ring buffer.
    Replay,
}

impl SessionState {
    pub fn label(self) -> &'static str {
        match self {
            SessionState::Idle => "Idle",
            SessionState::Configured => "Configured",
            SessionState::Calibrating => "Calibrating",
            SessionState::Live => "● Live",
            SessionState::Replay => "Replay",
        }
    }
}

// ── Heat sheet ────────────────────────────────────────────────────────────────

/// The loaded LENEX heat sheet, if any.
#[derive(Resource, Default)]
pub struct HeatSheetResource {
    pub data: Option<HeatSheet>,
    /// Human-readable description of the last load error.
    pub load_error: Option<String>,
}

/// Which event + heat is currently selected as the active race.
///
/// Indices into `HeatSheetResource.data.events[event_index].heats[heat_index]`.
#[derive(Resource, Default)]
pub struct ActiveHeat {
    pub event_index: Option<usize>,
    pub heat_index: Option<usize>,
}

// ── Calibration ───────────────────────────────────────────────────────────────

/// Wraps the current calibration status as a Bevy resource.
#[derive(Resource, Default)]
pub struct CalibrationResource(pub CalibrationStatus);

impl CalibrationResource {
    pub fn status_label(&self) -> &str {
        self.0.label()
    }

    /// Confirm calibration with placeholder data derived from pool config.
    /// Phase 4 auto-detect replaces this with real rope/flag detections.
    pub fn confirm_placeholder(&mut self, pool_length_m: f32, lane_count: u8) {
        self.0 = CalibrationStatus::Confirmed(CalibrationData {
            anchors: Vec::new(),
            px_per_meter: 0.0,
            lane_height_px: 0.0,
            pool_length_m,
            lane_count,
            poly_coefficients: None,
            poly_x_range: None,
            fit_rmse: 0.0,
        });
    }

    /// Confirm calibration with a fitted polynomial mapping from Phase 4 detection.
    pub fn confirm_detected(
        &mut self,
        pool_length_m: f32,
        lane_count: u8,
        lane_height_px: f32,
        poly_coefficients: [f32; 3],
        poly_x_range: (f32, f32),
        fit_rmse: f32,
    ) {
        self.0 = CalibrationStatus::Confirmed(CalibrationData {
            anchors: Vec::new(),
            px_per_meter: 0.0,
            lane_height_px,
            pool_length_m,
            lane_count,
            poly_coefficients: Some(poly_coefficients),
            poly_x_range: Some(poly_x_range),
            fit_rmse,
        });
    }
}
