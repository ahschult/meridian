//! Backstroke flag detection via horizontal Sobel edge detection.
//!
//! Backstroke flags are a horizontal banner strung at exactly 5 m from each
//! wall across the full pool width.  From a corner-end mount they appear as a
//! nearly-horizontal line spanning all lanes in the upper portion of the frame.
//!
//! Algorithm:
//! 1. Convert the RGBA frame to greyscale.
//! 2. Apply a horizontal Sobel kernel (detects horizontal edges / vertical
//!    gradients) to every row.
//! 3. Sum the absolute Sobel response along each row → 1D edge-strength profile.
//! 4. Find the Y with peak edge strength in the upper half of the frame.
//! 5. Confirm the edge spans ≥ 60 % of frame width.
//! 6. Return a `FlagLine` with position and confidence, or `None`.

use image::RgbaImage;

// ── Public types ──────────────────────────────────────────────────────────────

/// A detected backstroke flag banner.
#[derive(Clone, Debug)]
pub struct FlagLine {
    /// Mean Y pixel position of the flag banner.
    pub y_px: f32,
    /// Left extent of the detected edge (pixels).
    pub x_start_px: f32,
    /// Right extent of the detected edge (pixels).
    pub x_end_px: f32,
    /// Confidence 0.0–1.0.
    pub confidence: f32,
}

// ── Constants ─────────────────────────────────────────────────────────────────

/// Flags are in the upper half of the frame from a corner-end mount.
const SEARCH_Y_END_FRAC: f32 = 0.50;
/// Fraction of frame width the edge must span to be a banner.
const MIN_SPAN_FRAC: f32 = 0.60;
/// Fraction of the peak row response required to mark a column as "active".
const SPAN_THRESHOLD_FRAC: f32 = 0.50;

// ── Main entry point ──────────────────────────────────────────────────────────

/// Detect the backstroke flag banner in an RGBA frame.
///
/// Returns `None` if no sufficiently wide horizontal edge is found in the
/// upper half of the frame.
pub fn detect_backstroke_flags(frame: &RgbaImage) -> Option<FlagLine> {
    let w = frame.width();
    let h = frame.height();
    if w < 64 || h < 64 {
        return None;
    }

    let grey = to_greyscale(frame);
    let (edge_rows, col_response) = horizontal_sobel(&grey, w, h);

    // Search for peak edge row in the upper half only.
    let search_rows = ((h as f32 * SEARCH_Y_END_FRAC) as usize).min(h as usize - 1);
    let (peak_y, peak_strength) = edge_rows[..search_rows]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))?;

    if *peak_strength < 1.0 {
        return None;
    }

    // Measure horizontal span at the peak row.
    let row_start = peak_y * w as usize;
    let row_end = row_start + w as usize;
    let row_cols = &col_response[row_start..row_end];
    // Threshold relative to per-column peak at the peak row (not the row sum).
    let col_peak = row_cols.iter().cloned().fold(0.0f32, f32::max);
    let threshold = col_peak * SPAN_THRESHOLD_FRAC;

    let active: Vec<usize> = row_cols
        .iter()
        .enumerate()
        .filter(|(_, v)| **v >= threshold && **v > 0.0)
        .map(|(x, _)| x)
        .collect();

    if active.is_empty() {
        return None;
    }

    let x_start = *active.first().unwrap() as f32;
    let x_end = *active.last().unwrap() as f32;
    let span = x_end - x_start;
    let span_frac = span / w as f32;

    if span_frac < MIN_SPAN_FRAC {
        return None;
    }

    // Confidence: how far above the span threshold and how clean the peak is.
    let span_score = ((span_frac - MIN_SPAN_FRAC) / (1.0 - MIN_SPAN_FRAC)).clamp(0.0, 1.0);
    let confidence = span_score.clamp(0.0, 1.0);

    Some(FlagLine {
        y_px: peak_y as f32,
        x_start_px: x_start,
        x_end_px: x_end,
        confidence,
    })
}

// ── Sobel implementation ──────────────────────────────────────────────────────

/// Convert RGBA to greyscale (luminance formula).
fn to_greyscale(frame: &RgbaImage) -> Vec<f32> {
    frame
        .pixels()
        .map(|p| {
            let r = p[0] as f32 / 255.0;
            let g = p[1] as f32 / 255.0;
            let b = p[2] as f32 / 255.0;
            0.299 * r + 0.587 * g + 0.114 * b
        })
        .collect()
}

/// Apply a horizontal Sobel kernel to detect vertical gradients.
///
/// Returns:
/// - `edge_rows`: per-row sum of absolute Sobel response (length = h).
/// - `col_response`: per-pixel absolute Sobel response, row-major (length = w*h).
///
/// The horizontal Sobel kernel is:
/// ```text
/// [-1, -2, -1]
/// [ 0,  0,  0]
/// [+1, +2, +1]
/// ```
/// This produces strong response at horizontal edges (flag banners).
fn horizontal_sobel(grey: &[f32], w: u32, h: u32) -> (Vec<f32>, Vec<f32>) {
    let w = w as usize;
    let h = h as usize;
    let mut col_response = vec![0.0f32; w * h];
    let mut edge_rows = vec![0.0f32; h];

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let above = |dx: isize| grey[(y - 1) * w + (x as isize + dx) as usize];
            let below = |dx: isize| grey[(y + 1) * w + (x as isize + dx) as usize];

            let gy =
                -above(-1) - 2.0 * above(0) - above(1) + below(-1) + 2.0 * below(0) + below(1);

            let abs_gy = gy.abs();
            col_response[y * w + x] = abs_gy;
            edge_rows[y] += abs_gy;
        }
    }

    (edge_rows, col_response)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    /// Create a frame with a horizontal white stripe at `banner_y` on a dark
    /// background — simulates a backstroke flag banner.
    fn make_banner_frame(width: u32, height: u32, banner_y: u32, banner_h: u32) -> RgbaImage {
        let mut img = RgbaImage::new(width, height);
        // Dark background.
        for y in 0..height {
            for x in 0..width {
                let px = if y >= banner_y && y < banner_y + banner_h {
                    Rgba([240u8, 230, 50, 255]) // yellow banner
                } else {
                    Rgba([20u8, 60, 100, 255]) // dark pool
                };
                img.put_pixel(x, y, px);
            }
        }
        img
    }

    fn make_solid_frame(width: u32, height: u32) -> RgbaImage {
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                img.put_pixel(x, y, Rgba([20u8, 60, 100, 255]));
            }
        }
        img
    }

    #[test]
    fn detects_banner_in_upper_half() {
        let frame = make_banner_frame(640, 480, 100, 6);
        let result = detect_backstroke_flags(&frame);
        assert!(result.is_some(), "should detect banner");
        let flag = result.unwrap();
        // Banner spans y=100–105; the Sobel peak can land on either edge.
        assert!(
            flag.y_px >= 99.0 && flag.y_px <= 107.0,
            "flag y_px {} should be within the banner rows [99, 107]",
            flag.y_px
        );
    }

    #[test]
    fn no_detection_in_solid_frame() {
        let frame = make_solid_frame(640, 480);
        assert!(detect_backstroke_flags(&frame).is_none());
    }

    #[test]
    fn no_detection_when_banner_in_lower_half() {
        // Banner at y=300 in a 480-height frame → lower half, should be ignored.
        let frame = make_banner_frame(640, 480, 300, 6);
        assert!(
            detect_backstroke_flags(&frame).is_none(),
            "banner in lower half should not be detected"
        );
    }

    #[test]
    fn small_frame_returns_none() {
        let frame = RgbaImage::new(32, 32);
        assert!(detect_backstroke_flags(&frame).is_none());
    }

    #[test]
    fn confidence_is_in_range() {
        let frame = make_banner_frame(640, 480, 80, 4);
        if let Some(flag) = detect_backstroke_flags(&frame) {
            assert!(
                (0.0..=1.0).contains(&flag.confidence),
                "confidence out of range: {}",
                flag.confidence
            );
        }
    }

    #[test]
    fn span_covers_most_of_frame() {
        let frame = make_banner_frame(640, 480, 90, 5);
        if let Some(flag) = detect_backstroke_flags(&frame) {
            let span = flag.x_end_px - flag.x_start_px;
            assert!(
                span / 640.0 >= MIN_SPAN_FRAC,
                "span fraction {:.2} should be ≥ {MIN_SPAN_FRAC}",
                span / 640.0
            );
        }
    }
}
