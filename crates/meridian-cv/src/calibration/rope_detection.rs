//! Lane rope detection via horizontal colour-band segmentation.
//!
//! ## Approach
//! Lane ropes consist of repeating 1m colour segments (typically red/white,
//! blue/white, or yellow/white).  From a corner-end mount the ropes run away
//! from the camera and appear as alternating colour bands in horizontal scan
//! lines.
//!
//! Algorithm:
//! 1. Sample 20 horizontal scan lines between y = 30 % and y = 85 % of frame
//!    height (ropes occupy the middle-lower vertical band).
//! 2. For each scan line, convert pixels to HSV and detect hue transitions ≥ 30°.
//! 3. Cluster transitions across scan lines by X position into rope segment
//!    boundaries.
//! 4. Pairs of adjacent boundaries define 1m rope segments; their width gives
//!    a local px/m estimate at that depth.
//! 5. Group segments by X-cluster into `RopeLine` structs (one per lane rope).

use image::RgbaImage;

// ── Public types ──────────────────────────────────────────────────────────────

/// A colour transition detected on a single horizontal scan line.
#[derive(Clone, Debug)]
pub struct ColourTransition {
    pub x_px: f32,
    pub scan_y_px: f32,
}

/// One 1m rope segment detected at a particular depth (scan-line Y).
#[derive(Clone, Debug)]
pub struct RopeSegment {
    pub start_x_px: f32,
    pub end_x_px: f32,
    /// Width in pixels — equals px/m estimate at this depth.
    pub width_px: f32,
    pub scan_y_px: f32,
}

/// A detected lane rope: the aggregate of all segments found across scan lines
/// at roughly the same X position in the frame.
#[derive(Clone, Debug)]
pub struct RopeLine {
    /// 0-based index counting from the left edge of the frame.
    pub lane_index: u8,
    /// Mean X pixel position of the rope across all scan lines.
    pub x_px: f32,
    /// Number of 1m segments detected for this rope.
    pub segment_count: u32,
    /// Confidence 0.0–1.0: based on segment count and regularity.
    pub confidence: f32,
    /// px/m estimates from individual segments: `(scan_y_px, width_px)`.
    pub depth_samples: Vec<(f32, f32)>,
}

// ── Constants ─────────────────────────────────────────────────────────────────

/// Number of horizontal scan lines to sample.
const SCAN_LINE_COUNT: usize = 20;
/// Fraction of frame height where scan lines start.
const SCAN_Y_START: f32 = 0.30;
/// Fraction of frame height where scan lines end.
const SCAN_Y_END: f32 = 0.85;
/// Minimum hue shift (degrees) to count as a colour transition.
const HUE_THRESHOLD_DEG: f32 = 30.0;
/// Pixel radius for clustering nearby transitions into one.
const TRANSITION_CLUSTER_PX: f32 = 5.0;
/// Fraction of frame width used to cluster rope centres across scan lines.
const ROPE_CLUSTER_FRAC: f32 = 0.03;
/// Minimum segments for a rope to be included in output.
const MIN_SEGMENTS: u32 = 2;

// ── Main entry point ──────────────────────────────────────────────────────────

/// Detect lane ropes in an RGBA frame.
///
/// Returns one `RopeLine` per detected rope, sorted left-to-right.
/// Returns an empty `Vec` if the frame is too small or no ropes are found.
pub fn detect_lane_ropes(frame: &RgbaImage) -> Vec<RopeLine> {
    let w = frame.width();
    let h = frame.height();
    if w < 64 || h < 64 {
        return Vec::new();
    }

    // Collect all transitions from all scan lines.
    let transitions = collect_transitions(frame);

    // Extract rope segments from consecutive transition pairs.
    let segments = transitions_to_segments(&transitions);

    // Cluster segments into rope lines by X position.
    let rope_cluster_px = w as f32 * ROPE_CLUSTER_FRAC;
    let mut rope_lines = cluster_segments_into_ropes(&segments, rope_cluster_px);

    // Filter low-count ropes, assign lane indices, compute confidence.
    rope_lines.retain(|r| r.segment_count >= MIN_SEGMENTS);
    rope_lines.sort_by(|a, b| a.x_px.partial_cmp(&b.x_px).unwrap_or(std::cmp::Ordering::Equal));
    for (i, rope) in rope_lines.iter_mut().enumerate() {
        rope.lane_index = i as u8;
        rope.confidence = compute_confidence(rope);
    }

    rope_lines
}

// ── Scan-line transition detection ───────────────────────────────────────────

fn collect_transitions(frame: &RgbaImage) -> Vec<ColourTransition> {
    let w = frame.width();
    let h = frame.height();
    let mut all = Vec::new();

    for i in 0..SCAN_LINE_COUNT {
        let t = i as f32 / (SCAN_LINE_COUNT - 1) as f32;
        let y = (SCAN_Y_START + t * (SCAN_Y_END - SCAN_Y_START)) * h as f32;
        let y_px = y.round() as u32;
        if y_px >= h {
            continue;
        }

        let raw = scan_line_transitions(frame, y_px, w);
        let clustered = cluster_transitions_1d(&raw, TRANSITION_CLUSTER_PX);
        all.extend(clustered.into_iter().map(|x| ColourTransition {
            x_px: x,
            scan_y_px: y_px as f32,
        }));
    }

    all
}

/// Detect hue-transition X positions along a single horizontal scan line.
///
/// Catches both chromatic-to-chromatic transitions (hue shift ≥ 30°) and
/// chromatic-to-achromatic transitions (saturation change ≥ 0.35) so that
/// red/white or blue/white rope patterns are detected even though white has
/// an undefined/zero hue.
fn scan_line_transitions(frame: &RgbaImage, y: u32, w: u32) -> Vec<f32> {
    if w < 2 {
        return Vec::new();
    }
    // Extract (hue, saturation) per pixel.
    let hs: Vec<(f32, f32)> = (0..w)
        .map(|x| {
            let p = frame.get_pixel(x, y);
            rgb_to_hs(p[0], p[1], p[2])
        })
        .collect();

    let mut transitions = Vec::new();
    for x in 1..(w as usize - 1) {
        let (h_prev, s_prev) = hs[x - 1];
        let (h_curr, s_curr) = hs[x];
        let hue_jump = hue_diff(h_prev, h_curr) >= HUE_THRESHOLD_DEG;
        let sat_jump = (s_prev - s_curr).abs() >= 0.35;
        if hue_jump || sat_jump {
            transitions.push(x as f32);
        }
    }
    transitions
}

/// Cluster nearby X values on a single scan line into representative positions.
fn cluster_transitions_1d(xs: &[f32], radius: f32) -> Vec<f32> {
    if xs.is_empty() {
        return Vec::new();
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut out = Vec::new();
    let mut cluster_start = sorted[0];
    let mut cluster_sum = sorted[0];
    let mut cluster_count = 1usize;

    for &x in &sorted[1..] {
        if x - cluster_start <= radius {
            cluster_sum += x;
            cluster_count += 1;
        } else {
            out.push(cluster_sum / cluster_count as f32);
            cluster_start = x;
            cluster_sum = x;
            cluster_count = 1;
        }
    }
    out.push(cluster_sum / cluster_count as f32);
    out
}

// ── Segment extraction ────────────────────────────────────────────────────────

/// Convert transition points into rope segments by pairing consecutive
/// transitions on the same scan line.
fn transitions_to_segments(transitions: &[ColourTransition]) -> Vec<RopeSegment> {
    // Group by scan_y_px.
    let mut by_y: std::collections::BTreeMap<u32, Vec<f32>> = std::collections::BTreeMap::new();
    for t in transitions {
        by_y.entry(t.scan_y_px as u32).or_default().push(t.x_px);
    }

    let mut segments = Vec::new();
    for (y, mut xs) in by_y {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.windows(2) {
            let start = pair[0];
            let end = pair[1];
            let width = end - start;
            // Ignore very narrow (noise) or very wide (full-frame) spans.
            if width < 4.0 || width > 200.0 {
                continue;
            }
            segments.push(RopeSegment {
                start_x_px: start,
                end_x_px: end,
                width_px: width,
                scan_y_px: y as f32,
            });
        }
    }
    segments
}

// ── Rope-line clustering ──────────────────────────────────────────────────────

/// Cluster rope segments by their centre X position into `RopeLine` structs.
fn cluster_segments_into_ropes(segments: &[RopeSegment], cluster_radius_px: f32) -> Vec<RopeLine> {
    // Use the midpoint of each segment as its representative X.
    let mut labelled: Vec<(f32, f32, f32)> = segments
        .iter()
        .map(|s| ((s.start_x_px + s.end_x_px) / 2.0, s.scan_y_px, s.width_px))
        .collect();
    labelled.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut ropes: Vec<RopeLine> = Vec::new();
    for (cx, sy, wpx) in labelled {
        // Find an existing rope cluster within radius.
        if let Some(rope) = ropes.iter_mut().find(|r| (r.x_px - cx).abs() <= cluster_radius_px) {
            // Update running mean X.
            let n = rope.segment_count as f32;
            rope.x_px = (rope.x_px * n + cx) / (n + 1.0);
            rope.segment_count += 1;
            rope.depth_samples.push((sy, wpx));
        } else {
            ropes.push(RopeLine {
                lane_index: 0, // assigned later
                x_px: cx,
                segment_count: 1,
                confidence: 0.0, // computed later
                depth_samples: vec![(sy, wpx)],
            });
        }
    }
    ropes
}

// ── Confidence ────────────────────────────────────────────────────────────────

/// Compute detection confidence from segment count and width regularity.
///
/// - Segment count ≥ 10 → full score on count component.
/// - Width coefficient of variation ≤ 0.15 → full score on regularity.
fn compute_confidence(rope: &RopeLine) -> f32 {
    let count_score = (rope.segment_count as f32 / 10.0).min(1.0);

    let regularity_score = if rope.depth_samples.len() < 2 {
        0.5
    } else {
        let widths: Vec<f32> = rope.depth_samples.iter().map(|(_, w)| *w).collect();
        let mean = widths.iter().sum::<f32>() / widths.len() as f32;
        if mean < 1.0 {
            return 0.0;
        }
        let variance =
            widths.iter().map(|w| (w - mean).powi(2)).sum::<f32>() / widths.len() as f32;
        let cv = variance.sqrt() / mean; // coefficient of variation
        (1.0 - (cv / 0.3).min(1.0)).max(0.0)
    };

    (count_score * 0.6 + regularity_score * 0.4).clamp(0.0, 1.0)
}

// ── HSV helpers ───────────────────────────────────────────────────────────────

/// Convert RGB u8 to (hue_degrees, saturation).
///
/// Hue is in [0, 360); saturation is in [0, 1].
/// Achromatic pixels (delta < 0.01) return hue = 0.0, saturation = 0.0.
fn rgb_to_hs(r: u8, g: u8, b: u8) -> (f32, f32) {
    let r = r as f32 / 255.0;
    let g = g as f32 / 255.0;
    let b = b as f32 / 255.0;

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;

    let saturation = if max < 0.01 { 0.0 } else { delta / max };

    if delta < 0.01 {
        return (0.0, saturation);
    }

    let hue = if max == r {
        60.0 * (((g - b) / delta) % 6.0)
    } else if max == g {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };

    let hue = if hue < 0.0 { hue + 360.0 } else { hue };
    (hue, saturation)
}

/// Convenience wrapper returning only hue (used in tests).
#[cfg(test)]
fn rgb_to_hue(r: u8, g: u8, b: u8) -> f32 {
    rgb_to_hs(r, g, b).0
}

/// Minimum angular difference between two hues (wraps at 360°).
fn hue_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    if d > 180.0 { 360.0 - d } else { d }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn make_striped_frame(width: u32, height: u32, stripe_width: u32) -> RgbaImage {
        // Alternate red (hue ~0°) and white (achromatic) vertical stripes.
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let stripe = x / stripe_width;
                let pixel = if stripe % 2 == 0 {
                    Rgba([220u8, 30, 30, 255]) // red
                } else {
                    Rgba([230u8, 230, 230, 255]) // white
                };
                img.put_pixel(x, y, pixel);
            }
        }
        img
    }

    fn make_solid_frame(width: u32, height: u32, colour: Rgba<u8>) -> RgbaImage {
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                img.put_pixel(x, y, colour);
            }
        }
        img
    }

    #[test]
    fn hue_conversion_red() {
        let h = rgb_to_hue(220, 30, 30);
        assert!(h < 15.0 || h > 345.0, "red hue should be near 0°, got {h}");
    }

    #[test]
    fn hue_conversion_white_is_zero() {
        assert_eq!(rgb_to_hue(230, 230, 230), 0.0);
    }

    #[test]
    fn hue_diff_wraps() {
        assert!((hue_diff(5.0, 355.0) - 10.0).abs() < 0.01);
        assert!((hue_diff(355.0, 5.0) - 10.0).abs() < 0.01);
    }

    #[test]
    fn no_ropes_in_solid_frame() {
        let frame = make_solid_frame(640, 480, Rgba([20u8, 80, 180, 255]));
        let ropes = detect_lane_ropes(&frame);
        assert!(ropes.is_empty(), "expected no ropes in solid blue frame");
    }

    #[test]
    fn detects_ropes_in_striped_frame() {
        // 10 stripes of 20px each = 10 rope boundaries in a 200px-wide frame.
        let frame = make_striped_frame(200, 300, 20);
        let ropes = detect_lane_ropes(&frame);
        assert!(!ropes.is_empty(), "should detect ropes in striped frame");
    }

    #[test]
    fn small_frame_returns_empty() {
        let frame = RgbaImage::new(32, 32);
        let ropes = detect_lane_ropes(&frame);
        assert!(ropes.is_empty());
    }

    #[test]
    fn rope_confidences_in_range() {
        let frame = make_striped_frame(400, 400, 30);
        for rope in detect_lane_ropes(&frame) {
            assert!(
                (0.0..=1.0).contains(&rope.confidence),
                "confidence out of range: {}",
                rope.confidence
            );
        }
    }

    #[test]
    fn partial_occlusion_still_detects() {
        // Block out the right 30% of the frame with solid grey — detection
        // should still find ropes in the remaining 70%.
        let mut frame = make_striped_frame(400, 400, 25);
        let block_from = (400.0 * 0.70) as u32;
        for y in 0..400 {
            for x in block_from..400 {
                frame.put_pixel(x, y, Rgba([128u8, 128, 128, 255]));
            }
        }
        let ropes = detect_lane_ropes(&frame);
        assert!(!ropes.is_empty(), "should detect ropes despite partial occlusion");
        let any_above_threshold = ropes.iter().any(|r| r.confidence > 0.4);
        assert!(any_above_threshold, "at least one rope should have confidence > 0.4");
    }
}
