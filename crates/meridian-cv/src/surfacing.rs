//! Swimmer surfacing detection for Phase 5.4.
//!
//! Surfacing is confirmed when two concurrent conditions hold on the same frame:
//!
//! 1. **Tracker reappearance**: the swimmer's track was absent for ≥ 3
//!    consecutive frames (underwater glide) and has just become visible again.
//! 2. **Turbulence reduction**: pixel variance in a 40×40 px patch around the
//!    swimmer's centroid is below [`TURBULENCE_THRESHOLD`], indicating calm
//!    surface water (breakout complete).

// ── Constants ─────────────────────────────────────────────────────────────────

/// BT.601-luma variance below which the water surface is considered calm.
///
/// Tuned for a typical 8-bit video feed; adjust during integration testing.
pub const TURBULENCE_THRESHOLD: f32 = 200.0;

/// Half-side of the square pixel patch sampled around the swimmer centroid.
const PATCH_HALF: u32 = 20;

// ── Public API ────────────────────────────────────────────────────────────────

/// Compute the BT.601-luma variance in a 40×40 pixel patch centred on
/// `(cx, cy)` within a raw RGBA frame.
///
/// * `rgba` — raw RGBA bytes, length = `frame_width × frame_height × 4`.
/// * `frame_width` / `frame_height` — frame dimensions in pixels.
/// * Returns [`f32::MAX`] when the frame is empty, dimensions are zero, or
///   the patch clips entirely outside the frame bounds.
pub fn pixel_variance_in_patch(
    rgba: &[u8],
    frame_width: u32,
    frame_height: u32,
    cx: f32,
    cy: f32,
) -> f32 {
    if rgba.is_empty() || frame_width == 0 || frame_height == 0 {
        return f32::MAX;
    }

    let cx_u = cx as u32;
    let cy_u = cy as u32;
    let x0 = cx_u.saturating_sub(PATCH_HALF);
    let x1 = (cx_u + PATCH_HALF).min(frame_width.saturating_sub(1));
    let y0 = cy_u.saturating_sub(PATCH_HALF);
    let y1 = (cy_u + PATCH_HALF).min(frame_height.saturating_sub(1));

    if x1 <= x0 || y1 <= y0 {
        return f32::MAX;
    }

    // First pass: mean luma.
    let mut sum = 0.0f32;
    let mut count = 0u32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let idx = ((y * frame_width + x) * 4) as usize;
            if idx + 2 < rgba.len() {
                let r = rgba[idx] as f32;
                let g = rgba[idx + 1] as f32;
                let b = rgba[idx + 2] as f32;
                sum += 0.299 * r + 0.587 * g + 0.114 * b;
                count += 1;
            }
        }
    }
    if count == 0 {
        return f32::MAX;
    }
    let mean = sum / count as f32;

    // Second pass: variance.
    let mut var_sum = 0.0f32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let idx = ((y * frame_width + x) * 4) as usize;
            if idx + 2 < rgba.len() {
                let r = rgba[idx] as f32;
                let g = rgba[idx + 1] as f32;
                let b = rgba[idx + 2] as f32;
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let d = luma - mean;
                var_sum += d * d;
            }
        }
    }
    var_sum / count as f32
}

/// Return `true` when both surfacing conditions are satisfied simultaneously:
///
/// 1. `max_missed_during_dive >= 3` AND `frames_missed_now == 0` — the tracker
///    saw the swimmer absent for at least three frames and has just reacquired
///    the centroid this frame.
/// 2. Pixel variance in the 40×40 px patch centred on `(cx, cy)` is below
///    [`TURBULENCE_THRESHOLD`] — the water surface has calmed.
///
/// # Arguments
/// * `cx`, `cy` — swimmer centroid in frame pixel coordinates (from tracker).
/// * `max_missed_during_dive` — maximum consecutive missed frames recorded
///   since entering the underwater phase.
/// * `frames_missed_now` — missed-frame counter for this swimmer this frame
///   (0 = currently visible; > 0 = not yet reacquired).
/// * `rgba` — raw RGBA frame bytes.
/// * `frame_width` / `frame_height` — frame dimensions in pixels.
pub fn detect_surfacing(
    cx: f32,
    cy: f32,
    max_missed_during_dive: u32,
    frames_missed_now: u32,
    rgba: &[u8],
    frame_width: u32,
    frame_height: u32,
) -> bool {
    // Condition 1: reappeared after ≥ 3-frame absence.
    if max_missed_during_dive < 3 || frames_missed_now > 0 {
        return false;
    }
    // Condition 2: turbulence below threshold.
    pixel_variance_in_patch(rgba, frame_width, frame_height, cx, cy) < TURBULENCE_THRESHOLD
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a solid-colour RGBA frame of size `w × h`.
    fn solid_rgba(r: u8, g: u8, b: u8, w: u32, h: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            buf[i * 4]     = r;
            buf[i * 4 + 1] = g;
            buf[i * 4 + 2] = b;
            buf[i * 4 + 3] = 255;
        }
        buf
    }

    /// Build a checkerboard RGBA frame alternating black/white every pixel.
    fn checkerboard_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            let v: u8 = if i % 2 == 0 { 255 } else { 0 };
            buf[i * 4]     = v;
            buf[i * 4 + 1] = v;
            buf[i * 4 + 2] = v;
            buf[i * 4 + 3] = 255;
        }
        buf
    }

    // ── pixel_variance_in_patch ───────────────────────────────────────────────

    #[test]
    fn solid_frame_has_zero_variance() {
        let rgba = solid_rgba(100, 150, 80, 64, 64);
        let v = pixel_variance_in_patch(&rgba, 64, 64, 32.0, 32.0);
        assert!(v < 0.01, "expected ~0, got {v}");
    }

    #[test]
    fn empty_frame_returns_max() {
        let v = pixel_variance_in_patch(&[], 64, 64, 32.0, 32.0);
        assert_eq!(v, f32::MAX);
    }

    #[test]
    fn zero_width_returns_max() {
        let v = pixel_variance_in_patch(&[255u8; 64], 0, 64, 32.0, 32.0);
        assert_eq!(v, f32::MAX);
    }

    #[test]
    fn zero_height_returns_max() {
        let v = pixel_variance_in_patch(&[255u8; 64], 64, 0, 32.0, 32.0);
        assert_eq!(v, f32::MAX);
    }

    #[test]
    fn checkerboard_has_high_variance() {
        let rgba = checkerboard_rgba(64, 64);
        let v = pixel_variance_in_patch(&rgba, 64, 64, 32.0, 32.0);
        assert!(v > TURBULENCE_THRESHOLD, "expected high variance, got {v}");
    }

    #[test]
    fn patch_at_frame_edge_does_not_panic() {
        let rgba = solid_rgba(200, 200, 200, 64, 64);
        // Centroid at the very top-left corner.
        let v = pixel_variance_in_patch(&rgba, 64, 64, 0.0, 0.0);
        assert!(v < 0.01);
        // Centroid at the very bottom-right corner.
        let v2 = pixel_variance_in_patch(&rgba, 64, 64, 63.0, 63.0);
        assert!(v2 < 0.01);
    }

    // ── detect_surfacing ──────────────────────────────────────────────────────

    #[test]
    fn surfacing_fires_on_reappearance_with_calm_water() {
        let rgba = solid_rgba(100, 150, 80, 64, 64); // zero variance → calm
        assert!(
            detect_surfacing(32.0, 32.0, 3, 0, &rgba, 64, 64),
            "should surface: ≥3 missed frames, just reappeared, calm water"
        );
    }

    #[test]
    fn surfacing_requires_at_least_three_missed_frames() {
        let rgba = solid_rgba(100, 150, 80, 64, 64);
        assert!(
            !detect_surfacing(32.0, 32.0, 2, 0, &rgba, 64, 64),
            "only 2 missed frames — should not surface"
        );
    }

    #[test]
    fn surfacing_requires_tracker_visible_this_frame() {
        let rgba = solid_rgba(100, 150, 80, 64, 64);
        assert!(
            !detect_surfacing(32.0, 32.0, 5, 1, &rgba, 64, 64),
            "tracker still missing this frame — should not surface"
        );
    }

    #[test]
    fn surfacing_blocked_by_high_turbulence() {
        let rgba = checkerboard_rgba(64, 64);
        assert!(
            !detect_surfacing(32.0, 32.0, 3, 0, &rgba, 64, 64),
            "high turbulence — should not surface even with reappearance"
        );
    }

    #[test]
    fn surfacing_fires_with_exactly_three_missed_frames() {
        let rgba = solid_rgba(128, 128, 128, 64, 64);
        assert!(detect_surfacing(32.0, 32.0, 3, 0, &rgba, 64, 64));
    }

    #[test]
    fn surfacing_does_not_fire_with_zero_missed_frames() {
        // Swimmer never disappeared — should not surface even with calm water.
        let rgba = solid_rgba(100, 150, 80, 64, 64);
        assert!(!detect_surfacing(32.0, 32.0, 0, 0, &rgba, 64, 64));
    }
}
