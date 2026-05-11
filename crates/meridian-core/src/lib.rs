//! Core domain types shared across all Meridian crates.

// ── Calibration ───────────────────────────────────────────────────────────────

/// A single calibration reference point: a known pool distance tied to a
/// pixel coordinate in the camera frame.
#[derive(Debug, Clone)]
pub struct AnchorPoint {
    /// Pixel X in the camera frame (left = 0).
    pub pixel_x: f32,
    /// Pixel Y in the camera frame (top = 0).
    pub pixel_y: f32,
    /// Known distance from the near wall in metres.
    pub pool_distance_m: f32,
}

/// Calibration data stored after the operator confirms a calibration.
#[derive(Debug, Clone)]
pub struct CalibrationData {
    /// Reference anchors used to compute the mapping.
    pub anchors: Vec<AnchorPoint>,
    /// Simplified px/m at the image centre (legacy — 0.0 when polynomial is set).
    pub px_per_meter: f32,
    /// Pixel height of a single lane at the image centre.
    /// Set from detected rope line Y-spacing in Phase 4.
    pub lane_height_px: f32,
    pub pool_length_m: f32,
    pub lane_count: u8,
    /// Degree-2 polynomial coefficients `[a, b, c]` for the distance mapping
    /// `pool_dist_m = a·x² + b·x + c`.  `None` until Phase 4 auto-detect runs.
    pub poly_coefficients: Option<[f32; 3]>,
    /// Pixel X range `[x_min, x_max]` within which the polynomial is valid.
    pub poly_x_range: Option<(f32, f32)>,
    /// Root-mean-square fit error in metres (0.0 if no polynomial fit yet).
    pub fit_rmse: f32,
}

/// Whether the current session has valid calibration data.
#[derive(Debug, Clone, Default)]
pub enum CalibrationStatus {
    #[default]
    Uncalibrated,
    Confirmed(CalibrationData),
}

impl CalibrationStatus {
    pub fn is_confirmed(&self) -> bool {
        matches!(self, CalibrationStatus::Confirmed(_))
    }

    pub fn label(&self) -> &str {
        match self {
            CalibrationStatus::Uncalibrated => "Uncalibrated",
            CalibrationStatus::Confirmed(_) => "Calibrated ✓",
        }
    }
}
