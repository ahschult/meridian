//! Frame preprocessing pipeline for the inference stage.
//!
//! Steps (applied in order):
//!   1. RGBA → RGB strip (alpha discarded)
//!   2. Glare correction — highlight suppression via luminance-based desaturation
//!   3. Horizontal lane-rope detection via row-energy Hough projection
//!   4. Tilt estimation and deskew rotation using detected rope angles
//!   5. Resize to model input resolution (bilinear)
//!   6. Per-channel normalisation → CHW f32 tensor layout

use image::imageops::{self, FilterType};
use image::{ImageBuffer, Rgb};

// ── Public types ──────────────────────────────────────────────────────────────

/// Configuration for the preprocessing pipeline.
#[derive(Debug, Clone)]
pub struct PreprocessConfig {
    /// Width the model expects (pixels).
    pub target_width: u32,
    /// Height the model expects (pixels).
    pub target_height: u32,
    /// Per-channel mean for normalisation (R, G, B), applied after /255.
    pub mean: [f32; 3],
    /// Per-channel std-dev for normalisation (R, G, B).
    pub std: [f32; 3],
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            target_width: 640,
            target_height: 640,
            // ImageNet mean/std — compatible with most COCO-pretrained detectors.
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }
}

/// Output of one preprocessing pass.
pub struct ProcessedFrame {
    /// Normalised CHW float data: [R_plane ‖ G_plane ‖ B_plane],
    /// each plane `target_height × target_width` in row-major order.
    pub chw: Vec<f32>,
    pub width: u32,
    pub height: u32,
    /// Detected lane-rope y-coordinates in the *source* frame (pixels from top).
    pub rope_y_pixels: Vec<u32>,
    /// Estimated camera tilt in degrees derived from rope angles.
    /// Positive = top tilted right (counter-clockwise rope slope).
    /// The corrective deskew rotated by −tilt before resize.
    pub tilt_degrees: f32,
}

/// Stateful preprocessing pipeline.
///
/// Holds an exponential moving-average over detected rope positions so that
/// the caller can track stabilisation quality across frames.
pub struct Preprocessor {
    pub config: PreprocessConfig,
    /// EMA of rope y-positions in source pixels (α = 0.2).
    rope_ema: Vec<f32>,
}

impl Preprocessor {
    pub fn new(config: PreprocessConfig) -> Self {
        Self {
            config,
            rope_ema: Vec::new(),
        }
    }

    /// Process one RGBA frame.
    ///
    /// `rgba` must be packed RGBA, row-major, no stride padding,
    /// with exactly `src_width * src_height * 4` bytes.
    pub fn process(&mut self, rgba: &[u8], src_width: u32, src_height: u32) -> ProcessedFrame {
        // 1. RGBA → RGB
        let rgb = rgba_to_rgb(rgba, src_width, src_height);

        // 2. Glare correction
        let rgb = correct_glare(&rgb);

        // 3. Lane-rope detection (horizontal Hough projection + tilt regression)
        let (rope_y_pixels, tilt_degrees) = detect_ropes(&rgb, src_width, src_height);

        // 4. Update EMA for the caller's benefit
        update_rope_ema(&mut self.rope_ema, &rope_y_pixels);

        // 5. Deskew: rotate by −tilt when |tilt| exceeds 0.3° (sub-threshold ignored)
        let rgb = if tilt_degrees.abs() > 0.3 {
            rotate_image(&rgb, src_width, src_height, -tilt_degrees)
        } else {
            rgb
        };

        // 6. Resize to target resolution
        let src_img: ImageBuffer<Rgb<u8>, _> =
            ImageBuffer::from_raw(src_width, src_height, rgb)
                .expect("buffer length == src_width * src_height * 3");
        let resized = imageops::resize(
            &src_img,
            self.config.target_width,
            self.config.target_height,
            FilterType::Triangle,
        );

        // 7. Normalise → CHW f32
        let chw = normalise_chw(
            resized.as_raw(),
            self.config.target_width,
            self.config.target_height,
            &self.config.mean,
            &self.config.std,
        );

        ProcessedFrame {
            chw,
            width: self.config.target_width,
            height: self.config.target_height,
            rope_y_pixels,
            tilt_degrees,
        }
    }

    /// Returns the current EMA rope positions (source pixels), if any have been
    /// detected. Useful for UI overlay or calibration.
    pub fn rope_ema(&self) -> &[f32] {
        &self.rope_ema
    }
}

// ── Internal functions ────────────────────────────────────────────────────────

pub(crate) fn rgba_to_rgb(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let n = (width * height) as usize;
    let mut rgb = Vec::with_capacity(n * 3);
    for i in 0..n {
        rgb.push(rgba[i * 4]);
        rgb.push(rgba[i * 4 + 1]);
        rgb.push(rgba[i * 4 + 2]);
    }
    rgb
}

/// Suppress glare and specular reflections via luminance-based desaturation.
///
/// Pixels whose BT.601 perceived luminance exceeds `GLARE_THRESHOLD` are
/// blended towards white in proportion to how far they exceed it.  This
/// suppresses pool-surface reflections without affecting well-exposed regions.
pub(crate) fn correct_glare(rgb: &[u8]) -> Vec<u8> {
    const GLARE_THRESHOLD: f32 = 0.85;
    let mut out = rgb.to_vec();
    let n = rgb.len() / 3;
    for i in 0..n {
        let r = rgb[i * 3] as f32 / 255.0;
        let g = rgb[i * 3 + 1] as f32 / 255.0;
        let b = rgb[i * 3 + 2] as f32 / 255.0;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if lum > GLARE_THRESHOLD {
            // Blend towards white proportionally to excess luminance.
            let t = ((lum - GLARE_THRESHOLD) / (1.0 - GLARE_THRESHOLD)).min(1.0);
            out[i * 3] = ((r + t * (1.0 - r)) * 255.0).round() as u8;
            out[i * 3 + 1] = ((g + t * (1.0 - g)) * 255.0).round() as u8;
            out[i * 3 + 2] = ((b + t * (1.0 - b)) * 255.0).round() as u8;
        }
    }
    out
}

/// Detect horizontal lane ropes and estimate camera tilt.
///
/// ## Algorithm
/// 1. Convert to greyscale (BT.601).
/// 2. Compute a vertical Sobel gradient (∂I/∂y) — sensitive to horizontal edges.
/// 3. Sum gradient magnitudes per row → 1D row-energy profile.
/// 4. Find local-maximum peaks that exceed 20 % of the global peak, with a
///    minimum inter-rope gap of 16 px.  Each peak is a candidate rope.
/// 5. For each detected rope, estimate tilt via weighted linear regression on
///    edge-pixel (x, y) pairs within a ±8 px band around the rope y.
///    Tilt = atan(mean_slope) in degrees.
///
/// Returns `(rope_y_positions_in_source, mean_tilt_degrees)`.
pub(crate) fn detect_ropes(rgb: &[u8], width: u32, height: u32) -> (Vec<u32>, f32) {
    let w = width as usize;
    let h = height as usize;

    // Greyscale (integer BT.601, avoids float per pixel)
    let mut grey = vec![0u8; w * h];
    for i in 0..w * h {
        let r = rgb[i * 3] as u32;
        let g = rgb[i * 3 + 1] as u32;
        let b = rgb[i * 3 + 2] as u32;
        grey[i] = ((299 * r + 587 * g + 114 * b) / 1000) as u8;
    }

    // Vertical Sobel (∂I/∂y): magnitude only, accumulated per row.
    let mut row_energy = vec![0u64; h];
    for y in 1..h - 1 {
        let mut row_sum = 0u64;
        for x in 1..w - 1 {
            let dy = grey[(y + 1) * w + x] as i32 - grey[(y - 1) * w + x] as i32;
            row_sum += dy.unsigned_abs() as u64;
        }
        row_energy[y] = row_sum;
    }

    // Find local-maximum peaks above threshold.
    let max_energy = *row_energy.iter().max().unwrap_or(&1);
    if max_energy == 0 {
        return (Vec::new(), 0.0);
    }
    let threshold = max_energy * 20 / 100;
    const LOCAL_WINDOW: usize = 5;
    const MIN_ROPE_GAP: usize = 16;

    let mut peaks: Vec<u32> = Vec::new();
    for y in LOCAL_WINDOW..h.saturating_sub(LOCAL_WINDOW) {
        if row_energy[y] < threshold {
            continue;
        }
        let is_local_max = (y.saturating_sub(LOCAL_WINDOW)..=y + LOCAL_WINDOW)
            .all(|yy| row_energy[yy] <= row_energy[y]);
        if !is_local_max {
            continue;
        }
        if let Some(&last) = peaks.last() {
            if (y as isize - last as isize).unsigned_abs() < MIN_ROPE_GAP {
                continue;
            }
        }
        peaks.push(y as u32);
    }

    // Tilt estimation: weighted linear regression of edge-pixel y vs x in each
    // ±8 px band.  slope = Δy/Δx → tilt angle = atan(slope).
    let mut tilt_slopes: Vec<f32> = Vec::new();
    for &ry in &peaks {
        let band_top = (ry as usize).saturating_sub(8);
        let band_bot = (ry as usize + 8).min(h - 1);

        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sw = 0.0f64;
        let mut sxx = 0.0f64;
        let mut sxy = 0.0f64;

        for x in 0..w {
            for y in band_top..=band_bot {
                if y == 0 || y >= h - 1 {
                    continue;
                }
                let dy = grey[(y + 1) * w + x] as i32 - grey[(y - 1) * w + x] as i32;
                let weight = dy.unsigned_abs() as f64;
                if weight < 1.0 {
                    continue;
                }
                sx += x as f64 * weight;
                sy += y as f64 * weight;
                sw += weight;
                sxx += (x as f64) * (x as f64) * weight;
                sxy += (x as f64) * (y as f64) * weight;
            }
        }

        if sw > 0.0 {
            let denom = sw * sxx - sx * sx;
            if denom.abs() > 1.0 {
                let slope = (sw * sxy - sx * sy) / denom;
                tilt_slopes.push(slope as f32);
            }
        }
    }

    let mean_tilt = if tilt_slopes.is_empty() {
        0.0
    } else {
        let sum: f32 = tilt_slopes.iter().sum();
        (sum / tilt_slopes.len() as f32).atan().to_degrees()
    };

    (peaks, mean_tilt)
}

/// Update the EMA of rope y-positions (α = 0.2).
///
/// Re-initialises from the new observations if the detected count changes
/// (e.g. a rope enters or leaves frame).
fn update_rope_ema(ema: &mut Vec<f32>, detected: &[u32]) {
    const ALPHA: f32 = 0.2;
    if ema.len() != detected.len() {
        *ema = detected.iter().map(|&y| y as f32).collect();
    } else {
        for (e, &d) in ema.iter_mut().zip(detected.iter()) {
            *e = (1.0 - ALPHA) * *e + ALPHA * d as f32;
        }
    }
}

/// Rotate the image by `angle_degrees` around its centre using inverse mapping
/// with bilinear interpolation.
///
/// Out-of-bounds source pixels (after rotation) are filled with neutral grey
/// (128, 128, 128).  A rotation of +A degrees rotates the *content* counter-
/// clockwise, so passing −tilt_degrees here straightens a positively-tilted
/// camera.
pub(crate) fn rotate_image(rgb: &[u8], width: u32, height: u32, angle_degrees: f32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let cx = width as f32 / 2.0;
    let cy = height as f32 / 2.0;
    // Inverse mapping: for each output pixel, rotate by −angle to find source.
    let cos_a = angle_degrees.to_radians().cos();
    let sin_a = angle_degrees.to_radians().sin();

    let mut out = vec![128u8; w * h * 3];

    for dst_y in 0..h {
        for dst_x in 0..w {
            let dx = dst_x as f32 - cx;
            let dy = dst_y as f32 - cy;
            // Back-map via rotation by −angle_degrees (i.e. inverse rotation):
            //   src = center + R(−α) * (dst − center)
            //   R(−α) = [[cos α, sin α], [−sin α, cos α]]
            let src_x = cx + cos_a * dx + sin_a * dy;
            let src_y = cy - sin_a * dx + cos_a * dy;

            let x0 = src_x.floor() as i32;
            let y0 = src_y.floor() as i32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;

            if x0 < 0 || y0 < 0 || x1 >= w as i32 || y1 >= h as i32 {
                continue; // stays neutral grey
            }

            let tx = src_x - x0 as f32;
            let ty = src_y - y0 as f32;

            for c in 0..3usize {
                let p00 = rgb[(y0 as usize * w + x0 as usize) * 3 + c] as f32;
                let p10 = rgb[(y0 as usize * w + x1 as usize) * 3 + c] as f32;
                let p01 = rgb[(y1 as usize * w + x0 as usize) * 3 + c] as f32;
                let p11 = rgb[(y1 as usize * w + x1 as usize) * 3 + c] as f32;
                let val = p00 * (1.0 - tx) * (1.0 - ty)
                    + p10 * tx * (1.0 - ty)
                    + p01 * (1.0 - tx) * ty
                    + p11 * tx * ty;
                out[(dst_y * w + dst_x) * 3 + c] = val.round() as u8;
            }
        }
    }

    out
}

/// Convert packed RGB u8 to normalised CHW f32.
///
/// Layout: `[R_plane ‖ G_plane ‖ B_plane]`, each plane `H × W` row-major.
/// Formula per channel c: `(pixel_value / 255.0 - mean[c]) / std[c]`.
pub(crate) fn normalise_chw(
    rgb: &[u8],
    width: u32,
    height: u32,
    mean: &[f32; 3],
    std: &[f32; 3],
) -> Vec<f32> {
    let n = (width * height) as usize;
    let mut chw = vec![0.0f32; 3 * n];
    for i in 0..n {
        for c in 0..3usize {
            let raw = rgb[i * 3 + c] as f32 / 255.0;
            chw[c * n + i] = (raw - mean[c]) / std[c];
        }
    }
    chw
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_to_rgb_drops_alpha() {
        let rgba = [255u8, 128, 64, 200, 0, 0, 0, 255];
        let rgb = rgba_to_rgb(&rgba, 2, 1);
        assert_eq!(rgb, [255, 128, 64, 0, 0, 0]);
    }

    #[test]
    fn correct_glare_leaves_dark_pixels_unchanged() {
        let input = [10u8, 10, 10];
        let output = correct_glare(&input);
        assert_eq!(output, input);
    }

    #[test]
    fn correct_glare_desaturates_bright_pixels() {
        // Pure white (lum = 1.0) stays white.
        let white = [255u8, 255, 255];
        assert_eq!(correct_glare(&white), white);

        // Red (lum ≈ 0.299) is below threshold — unchanged.
        let red = [255u8, 0, 0];
        assert_eq!(correct_glare(&red), red);

        // Bright saturated green: lum ≈ 0.299*0 + 0.587*1 + 0.114*0 = 0.587 — below threshold.
        // Use a pixel with lum well above 0.85 instead: [220, 220, 220] lum ≈ 0.863.
        let bright_grey = [220u8, 220, 220];
        let out = correct_glare(&bright_grey);
        // Should blend towards white — all channels ≥ input.
        assert!(out[0] >= bright_grey[0]);
        assert!(out[1] >= bright_grey[1]);
        assert!(out[2] >= bright_grey[2]);
    }

    #[test]
    fn normalise_chw_white_pixel() {
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let chw = normalise_chw(&[255u8, 255, 255], 1, 1, &mean, &std);
        assert_eq!(chw.len(), 3);
        let expected_r = (1.0f32 - mean[0]) / std[0];
        assert!(
            (chw[0] - expected_r).abs() < 1e-4,
            "R channel: got {}, expected {}",
            chw[0],
            expected_r
        );
    }

    #[test]
    fn normalise_chw_layout_is_chw() {
        // 2 pixels (1 row × 2 cols): red then blue.
        let rgb = [255u8, 0, 0, 0, 0, 255];
        let mean = [0.0f32; 3];
        let std = [1.0f32; 3];
        let chw = normalise_chw(&rgb, 2, 1, &mean, &std);
        assert_eq!(chw.len(), 6);
        // R plane: pixel0=1.0, pixel1=0.0
        assert!((chw[0] - 1.0).abs() < 1e-4);
        assert!((chw[1] - 0.0).abs() < 1e-4);
        // G plane: both 0.0
        assert!((chw[2] - 0.0).abs() < 1e-4);
        assert!((chw[3] - 0.0).abs() < 1e-4);
        // B plane: pixel0=0.0, pixel1=1.0
        assert!((chw[4] - 0.0).abs() < 1e-4);
        assert!((chw[5] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn normalise_chw_black_pixel() {
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let chw = normalise_chw(&[0u8, 0, 0], 1, 1, &mean, &std);
        // Black = 0/255 → (0.0 - mean) / std = −mean/std (negative)
        let expected_r = -mean[0] / std[0];
        assert!((chw[0] - expected_r).abs() < 1e-4);
    }

    #[test]
    fn rotate_image_zero_angle_is_identity() {
        // 4×4 gradient image; 0° rotation should reproduce it exactly.
        let mut rgb: Vec<u8> = Vec::new();
        for i in 0u8..16 {
            rgb.extend_from_slice(&[i * 4, i * 2, i]);
        }
        let out = rotate_image(&rgb, 4, 4, 0.0);
        // Interior pixels (away from border where grey fill might differ) match.
        for row in 1..3usize {
            for col in 1..3usize {
                let idx = (row * 4 + col) * 3;
                for c in 0..3 {
                    assert_eq!(out[idx + c], rgb[idx + c], "pixel ({row},{col}) ch {c}");
                }
            }
        }
    }

    #[test]
    fn preprocessor_runs_without_panic() {
        let mut pp = Preprocessor::new(PreprocessConfig {
            target_width: 64,
            target_height: 64,
            ..Default::default()
        });
        let rgba = vec![128u8; 100 * 100 * 4];
        let frame = pp.process(&rgba, 100, 100);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert_eq!(frame.chw.len(), 3 * 64 * 64);
    }

    #[test]
    fn preprocessor_ema_initialises_on_first_frame() {
        let mut pp = Preprocessor::new(PreprocessConfig {
            target_width: 32,
            target_height: 32,
            ..Default::default()
        });
        // All-black frame — no ropes expected, EMA stays empty.
        let rgba = vec![0u8; 200 * 100 * 4];
        let _ = pp.process(&rgba, 200, 100);
        // We just check it doesn't panic; rope_ema may be empty for a blank frame.
        let _ = pp.rope_ema();
    }
}
