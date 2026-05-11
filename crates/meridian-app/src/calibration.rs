//! Phase 4 calibration detection system.
//!
//! Runs rope + flag detection on the raw RGBA frame when the session enters
//! `Calibrating` state.  Fits a polynomial distance mapping and stores it in
//! `CalibrationResource`.  The operator then confirms or cancels in the UI.

use bevy::prelude::*;
use image::RgbaImage;
use meridian_cv::{
    build_anchors, detect_backstroke_flags, detect_lane_ropes, fit_polynomial_mapping,
    CalibrationAnchor, MIN_ANCHORS,
};

use crate::config::PoolLength;
use crate::session::{CalibrationResource, SessionState};
use crate::video::VideoFrameResource;
use crate::SessionConfigRes;

// ── Resource ──────────────────────────────────────────────────────────────────

/// Holds the result of the most recent auto-detection run.
///
/// Populated by `calibration_detection_system`; read by the UI to show
/// detected rope overlays and RMSE before the operator confirms.
#[derive(Resource, Default)]
pub struct CalibrationDetectionResult {
    pub rope_count: usize,
    pub flag_found: bool,
    pub anchor_count: usize,
    pub fit_rmse: f32,
    pub fit_ok: bool,
    pub fit_error: Option<String>,
    /// Detected rope X positions (pixel), for overlay rendering.
    pub rope_x_pixels: Vec<f32>,
    /// Flag Y position (pixel), if found.
    pub flag_y_px: Option<f32>,
    /// Computed polynomial coefficients, if fit succeeded.
    pub poly_coefficients: Option<[f32; 3]>,
    pub poly_x_range: Option<(f32, f32)>,
    /// Average lane height in pixels from rope spacing, if ≥ 2 ropes detected.
    pub lane_height_px: f32,
    /// Set to true when detection has run for the current calibration session.
    pub detection_ran: bool,
}

// ── System ────────────────────────────────────────────────────────────────────

/// Run rope + flag detection once per calibration session (on the first frame
/// after entering `Calibrating` state).
///
/// Stores results in `CalibrationDetectionResult` for the UI to display.
/// Does NOT confirm calibration — that requires operator action.
pub fn calibration_detection_system(
    session_state: Res<SessionState>,
    vfr: Res<VideoFrameResource>,
    config: Res<SessionConfigRes>,
    mut result: ResMut<CalibrationDetectionResult>,
) {
    if *session_state != SessionState::Calibrating {
        // Reset when leaving calibration mode so next entry triggers fresh run.
        if result.detection_ran {
            *result = CalibrationDetectionResult::default();
        }
        return;
    }

    // Only run once per calibration session entry.
    if result.detection_ran {
        return;
    }

    let (w, h) = vfr.resolution;
    if w == 0 || h == 0 || vfr.last_rgba.is_empty() {
        return; // no frame yet — try again next tick
    }

    result.detection_ran = true;
    tracing::info!("Calibration detection running on {}×{} frame", w, h);

    // Reconstruct RgbaImage from the cached buffer.
    let frame = match RgbaImage::from_raw(w, h, vfr.last_rgba.clone()) {
        Some(f) => f,
        None => {
            tracing::warn!("Failed to reconstruct RgbaImage for calibration");
            result.fit_error = Some("Frame buffer size mismatch".into());
            return;
        }
    };

    // ── Rope detection ────────────────────────────────────────────────────
    let ropes = detect_lane_ropes(&frame);
    tracing::info!(
        "Detected {} rope lines (confidences: {:?})",
        ropes.len(),
        ropes.iter().map(|r| r.confidence).collect::<Vec<_>>()
    );

    result.rope_count = ropes.len();
    result.rope_x_pixels = ropes.iter().map(|r| r.x_px).collect();

    // Estimate lane height from rope Y-spacing if ≥ 2 ropes detected.
    // Each rope's depth_samples gives (scan_y, width_px); use mean scan_y.
    let rope_mean_ys: Vec<f32> = ropes
        .iter()
        .map(|r| {
            let ys: Vec<f32> = r.depth_samples.iter().map(|(y, _)| *y).collect();
            ys.iter().sum::<f32>() / ys.len().max(1) as f32
        })
        .collect();
    if rope_mean_ys.len() >= 2 {
        let spacings: Vec<f32> = rope_mean_ys.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        result.lane_height_px = spacings.iter().sum::<f32>() / spacings.len() as f32;
    }

    // ── Flag detection ────────────────────────────────────────────────────
    let flag = detect_backstroke_flags(&frame);
    result.flag_found = flag.is_some();
    result.flag_y_px = flag.as_ref().map(|f| f.y_px);
    if flag.is_none() {
        tracing::info!(
            "No backstroke flags detected — calibration will use rope segments only"
        );
    }

    // ── Build anchors + fit ───────────────────────────────────────────────
    let pool_length_m = match config.0.pool_length {
        PoolLength::TwentyFive => 25.0f32,
        PoolLength::Fifty => 50.0f32,
    };

    let anchors: Vec<CalibrationAnchor> =
        build_anchors(&ropes, flag.as_ref(), pool_length_m, &[]);
    result.anchor_count = anchors.len();

    if anchors.len() < MIN_ANCHORS {
        let msg = format!(
            "Only {} anchors detected — need at least {}. \
             Try adjusting camera angle or adding manual points.",
            anchors.len(),
            MIN_ANCHORS
        );
        tracing::warn!("{msg}");
        result.fit_error = Some(msg);
        result.fit_ok = false;
        return;
    }

    match fit_polynomial_mapping(&anchors) {
        Ok(mapping) => {
            tracing::info!(
                "Calibration fit: RMSE = {:.3}m, {} anchors, x_range = [{:.0}, {:.0}]",
                mapping.residual_rmse,
                anchors.len(),
                mapping.valid_x_range.0,
                mapping.valid_x_range.1,
            );
            result.fit_rmse = mapping.residual_rmse;
            result.poly_coefficients = Some(mapping.coefficients);
            result.poly_x_range = Some(mapping.valid_x_range);
            result.fit_ok = mapping.residual_rmse < 1.0;
            if !result.fit_ok {
                result.fit_error = Some(format!(
                    "Fit RMSE {:.2}m too high — add more anchor points",
                    mapping.residual_rmse
                ));
            }
        }
        Err(e) => {
            tracing::warn!("Calibration fit failed: {e}");
            result.fit_error = Some(e);
            result.fit_ok = false;
        }
    }
}

/// Call this from `process_ui_actions_system` when the operator clicks
/// "Confirm" after a successful auto-detect.
///
/// Returns `true` if calibration was applied, `false` if results aren't ready.
pub fn apply_detected_calibration(
    result: &CalibrationDetectionResult,
    cal: &mut CalibrationResource,
    pool_length_m: f32,
    lane_count: u8,
) -> bool {
    if !result.fit_ok {
        return false;
    }
    let Some(coeffs) = result.poly_coefficients else {
        return false;
    };
    let Some(x_range) = result.poly_x_range else {
        return false;
    };
    cal.confirm_detected(
        pool_length_m,
        lane_count,
        result.lane_height_px,
        coeffs,
        x_range,
        result.fit_rmse,
    );
    true
}
