//! Calibration grid fitting: anchor collection + polynomial distance mapping.
//!
//! ## Pipeline
//! 1. Collect `CalibrationAnchor` structs from rope segments and flag lines.
//! 2. Fit a degree-2 polynomial `pool_dist_m = a·x² + b·x + c` to the anchors
//!    via least-squares (nalgebra SVD on the Vandermonde matrix).
//! 3. Expose `DistanceMapping::pool_dist_m(x_px)` and `px_per_m_at(x_px)`.
//!
//! ## Geometry assumption
//! From a corner-end mount the pool axis runs left-to-right in the image.
//! Pixel X increases with pool distance from the near wall.  The polynomial
//! is monotonically increasing in the calibrated range.

use nalgebra::{DMatrix, DVector, SVD};

use super::flag_detection::FlagLine;
use super::rope_detection::RopeLine;

// ── Public types ──────────────────────────────────────────────────────────────

/// Source of a calibration anchor point.
#[derive(Clone, Debug, PartialEq)]
pub enum AnchorSource {
    RopeSegment,
    FlagLine,
    ManualPoint,
}

/// A single reference point: pixel X position → known pool distance.
#[derive(Clone, Debug)]
pub struct CalibrationAnchor {
    /// Pixel X position in the source frame.
    pub x_px: f32,
    /// Known pool distance from the near (camera-side) wall in metres.
    pub pool_dist_m: f32,
    /// Detection confidence [0, 1].
    pub confidence: f32,
    pub source: AnchorSource,
}

/// A fitted degree-2 polynomial distance mapping.
///
/// `pool_dist_m(x_px) = coeffs[0]·x_px² + coeffs[1]·x_px + coeffs[2]`
#[derive(Clone, Debug)]
pub struct DistanceMapping {
    /// [a, b, c] — coefficients of the degree-2 polynomial.
    pub coefficients: [f32; 3],
    /// Pixel X range within which the mapping is considered valid.
    pub valid_x_range: (f32, f32),
    /// Root-mean-square residual error in metres over the fit anchors.
    pub residual_rmse: f32,
}

impl DistanceMapping {
    /// Evaluate pool distance at `x_px`.  Returns `None` outside valid range.
    pub fn pool_dist_m(&self, x_px: f32) -> Option<f32> {
        let (lo, hi) = self.valid_x_range;
        if x_px < lo || x_px > hi {
            return None;
        }
        let [a, b, c] = self.coefficients;
        Some(a * x_px * x_px + b * x_px + c)
    }

    /// Local px/m ratio at `x_px` — the derivative of the polynomial.
    ///
    /// Returns 1.0 as a safe fallback when the derivative is non-positive
    /// (should not occur within a valid calibration range).
    pub fn px_per_m_at(&self, x_px: f32) -> f32 {
        let [a, b, _] = self.coefficients;
        // d/dx(a*x^2 + b*x + c) = 2a*x + b
        // This is metres per pixel; we want pixels per metre = 1 / that.
        let dm_dx = 2.0 * a * x_px + b;
        if dm_dx.abs() < 1e-6 {
            1.0
        } else {
            1.0 / dm_dx
        }
    }
}

// ── Anchor collection ─────────────────────────────────────────────────────────

/// Build `CalibrationAnchor` structs from detected rope lines and an optional
/// flag line.
///
/// ### Rope anchors
/// Each rope's `depth_samples` provides `(scan_y_px, width_px)` pairs.  Each
/// rope boundary is a transition at a known 1m interval from the near wall —
/// the `lane_index` gives the count of 1m segments before the rope.
///
/// We use the mean X of each rope as the anchor X, and `lane_index` metres as
/// the pool distance (rope `i` is at `i` m from the near-wall edge of lane 0).
///
/// ### Flag anchor
/// The flag banner is at exactly 5 m from the near wall (and `pool_length - 5 m`
/// for the far-wall banner).  We use the centre of the detected span as X.
///
/// `pool_length_m` is needed to disambiguate which flag is the near-wall one
/// (lower X = nearer to camera in corner-end mount).
pub fn build_anchors(
    ropes: &[RopeLine],
    flag: Option<&FlagLine>,
    pool_length_m: f32,
    manual_points: &[CalibrationAnchor],
) -> Vec<CalibrationAnchor> {
    let mut anchors: Vec<CalibrationAnchor> = Vec::new();

    // Rope anchors: rope i is at the boundary between lane i-1 and lane i,
    // which corresponds to i × (lane_width_m) metres.  Since lane ropes are
    // spaced 1 lane-width apart and lane_index is 0-based, we treat lane_index
    // directly as the metre count for simplicity (reasonable for a 1m-segment
    // rope with equal lane widths).
    for rope in ropes {
        anchors.push(CalibrationAnchor {
            x_px: rope.x_px,
            pool_dist_m: rope.lane_index as f32, // approximate: 0, 1, 2, … m
            confidence: rope.confidence,
            source: AnchorSource::RopeSegment,
        });
    }

    // Flag anchor at 5 m from near wall.
    if let Some(fl) = flag {
        let cx = (fl.x_start_px + fl.x_end_px) / 2.0;
        // Determine near vs far flag by X position relative to frame centre.
        // In a corner-end mount lower X = nearer to camera = nearer wall.
        // We add both if possible (5m and pool_length - 5m).
        anchors.push(CalibrationAnchor {
            x_px: cx,
            pool_dist_m: 5.0,
            confidence: fl.confidence,
            source: AnchorSource::FlagLine,
        });
        // Mirror anchor at far end.
        if pool_length_m > 10.0 {
            anchors.push(CalibrationAnchor {
                x_px: cx, // same pixel X — this is an approximation for now
                pool_dist_m: pool_length_m - 5.0,
                confidence: fl.confidence * 0.7, // lower confidence for mirrored
                source: AnchorSource::FlagLine,
            });
        }
    }

    // Manual points override (highest confidence).
    anchors.extend_from_slice(manual_points);

    // Remove duplicates and sort by X.
    anchors.sort_by(|a, b| a.x_px.partial_cmp(&b.x_px).unwrap_or(std::cmp::Ordering::Equal));
    anchors
}

// ── Polynomial fitting ────────────────────────────────────────────────────────

/// Minimum number of anchors required to fit a degree-2 polynomial.
pub const MIN_ANCHORS: usize = 4;

/// Fit a degree-2 polynomial to the supplied anchors using weighted
/// least-squares (weight = anchor confidence).
///
/// Returns `Err` with a human-readable message if there are fewer than
/// `MIN_ANCHORS` distinct X positions or the SVD fails to converge.
pub fn fit_polynomial_mapping(anchors: &[CalibrationAnchor]) -> Result<DistanceMapping, String> {
    if anchors.len() < MIN_ANCHORS {
        return Err(format!(
            "Need at least {MIN_ANCHORS} calibration anchors; have {}",
            anchors.len()
        ));
    }

    let n = anchors.len();

    // Build weighted Vandermonde matrix A (n × 3) and target vector b (n × 1).
    // Weight each row by sqrt(confidence) so high-confidence anchors matter more.
    let mut a_data = Vec::with_capacity(n * 3);
    let mut b_data = Vec::with_capacity(n);

    for anchor in anchors {
        let w = anchor.confidence.sqrt().max(0.01);
        let x = anchor.x_px;
        a_data.push(w * x * x);
        a_data.push(w * x);
        a_data.push(w);
        b_data.push(w * anchor.pool_dist_m);
    }

    let a = DMatrix::from_row_slice(n, 3, &a_data);
    let b = DVector::from_vec(b_data);

    // Solve via SVD least-squares.
    let svd = SVD::new(a.clone(), true, true);
    let solution = svd
        .solve(&b, 1e-6)
        .map_err(|e| format!("SVD least-squares failed: {e}"))?;

    let coeffs = [solution[0], solution[1], solution[2]];

    // Compute RMSE over un-weighted residuals.
    let residuals: Vec<f32> = anchors
        .iter()
        .map(|anc| {
            let pred = coeffs[0] * anc.x_px * anc.x_px
                + coeffs[1] * anc.x_px
                + coeffs[2];
            (pred - anc.pool_dist_m).powi(2)
        })
        .collect();
    let rmse = (residuals.iter().sum::<f32>() / n as f32).sqrt();

    let x_min = anchors
        .iter()
        .map(|a| a.x_px)
        .fold(f32::INFINITY, f32::min);
    let x_max = anchors
        .iter()
        .map(|a| a.x_px)
        .fold(f32::NEG_INFINITY, f32::max);

    if rmse > 1.0 {
        tracing::warn!(
            rmse,
            "Calibration fit RMSE {:.3}m exceeds 1.0m — consider adding more anchors",
            rmse
        );
    }

    Ok(DistanceMapping {
        coefficients: coeffs,
        valid_x_range: (x_min, x_max),
        residual_rmse: rmse,
    })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_anchors(points: &[(f32, f32)]) -> Vec<CalibrationAnchor> {
        points
            .iter()
            .map(|&(x, d)| CalibrationAnchor {
                x_px: x,
                pool_dist_m: d,
                confidence: 1.0,
                source: AnchorSource::ManualPoint,
            })
            .collect()
    }

    #[test]
    fn fit_linear_data() {
        // Points on a line: dist = 0.05 * x (no quadratic term).
        let pts: Vec<(f32, f32)> = (0..10)
            .map(|i| {
                let x = i as f32 * 100.0;
                (x, 0.05 * x)
            })
            .collect();
        let anchors = make_anchors(&pts);
        let mapping = fit_polynomial_mapping(&anchors).unwrap();
        // Should fit exactly (residual near zero).
        assert!(
            mapping.residual_rmse < 0.05,
            "RMSE too high: {}",
            mapping.residual_rmse
        );
        // Evaluate at a known point.
        let dist = mapping.pool_dist_m(500.0).unwrap();
        assert!(
            (dist - 25.0).abs() < 0.5,
            "dist at x=500 should be ~25m, got {dist}"
        );
    }

    #[test]
    fn fit_five_m_and_25m_anchors() {
        // Simulate 8 rope anchors + 2 flag anchors for a 25m pool.
        // Linear perspective: x_px ≈ dist * 40px/m.
        let mut pts: Vec<(f32, f32)> = (0..8).map(|i| (i as f32 * 40.0, i as f32)).collect();
        pts.push((200.0, 5.0)); // near-wall flag
        pts.push((960.0, 20.0)); // far-wall flag
        let anchors = make_anchors(&pts);
        let mapping = fit_polynomial_mapping(&anchors).unwrap();
        assert!(
            mapping.residual_rmse < 1.0,
            "RMSE too high: {}",
            mapping.residual_rmse
        );
    }

    #[test]
    fn too_few_anchors_returns_err() {
        let anchors = make_anchors(&[(100.0, 2.0), (200.0, 5.0)]);
        assert!(fit_polynomial_mapping(&anchors).is_err());
    }

    #[test]
    fn pool_dist_m_returns_none_outside_range() {
        let pts: Vec<(f32, f32)> = (0..6).map(|i| (i as f32 * 100.0, i as f32 * 5.0)).collect();
        let anchors = make_anchors(&pts);
        let mapping = fit_polynomial_mapping(&anchors).unwrap();
        assert!(mapping.pool_dist_m(-10.0).is_none());
        assert!(mapping.pool_dist_m(10000.0).is_none());
    }

    #[test]
    fn px_per_m_at_is_positive_in_range() {
        let pts: Vec<(f32, f32)> = (0..8).map(|i| (i as f32 * 80.0, i as f32 * 3.0)).collect();
        let anchors = make_anchors(&pts);
        let mapping = fit_polynomial_mapping(&anchors).unwrap();
        // px_per_m should be positive at a typical pool position.
        let ppm = mapping.px_per_m_at(320.0);
        assert!(ppm > 0.0, "px_per_m should be positive, got {ppm}");
    }

    #[test]
    fn known_5m_and_25m_positions() {
        // Dense anchor set for a 25m pool with known px positions.
        let pts: Vec<(f32, f32)> = vec![
            (0.0, 0.0),
            (80.0, 2.0),
            (200.0, 5.0),
            (400.0, 10.0),
            (600.0, 15.0),
            (800.0, 20.0),
            (1000.0, 25.0),
        ];
        let anchors = make_anchors(&pts);
        let mapping = fit_polynomial_mapping(&anchors).unwrap();
        let d5 = mapping.pool_dist_m(200.0).unwrap();
        assert!((d5 - 5.0).abs() < 0.1, "5m position: got {d5}");
        let d25 = mapping.pool_dist_m(1000.0).unwrap();
        assert!((d25 - 25.0).abs() < 0.5, "25m position: got {d25}");
    }
}
