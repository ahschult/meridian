//! Swimmer detection model interface.
//!
//! ## Current status (Phase 3)
//! `burn-onnx` compiles at `0.21.0-pre.3` (the onnx-ir errors from Phase 0 are
//! resolved).  However, burn-onnx generates Rust code from an ONNX file at
//! *build time* via a `build.rs`; it does not load ONNX graphs at runtime.
//!
//! Until a real detection model is available:
//! - `DetectorModel::load` returns `Err` with a clear diagnostic.
//! - `DetectorModel::detect` falls back to the hard-coded lane stub so that
//!   the downstream event pipeline exercises real data flow immediately.
//!
//! ## Wiring a real model (Phase 5+)
//! 1. Add `burn-onnx` to `meridian-cv` **build-dependencies** in `Cargo.toml`.
//! 2. Write a `build.rs` that calls:
//!    ```ignore
//!    burn_onnx::to_burn(
//!        Path::new("models/detector.onnx"),
//!        &Path::new(&env::var("OUT_DIR").unwrap()),
//!    );
//!    ```
//! 3. In this file, `include!` the generated module and replace the stub below
//!    with `Model::<Wgpu>::new(&device)` + weight loading via
//!    `burn::record::BinFileRecorder`.
//! 4. Replace `detect_stub` with a real forward-pass.

use std::path::Path;

use crate::preprocess::ProcessedFrame;
use crate::tracker::BoundingBox;

// ── Public interface ──────────────────────────────────────────────────────────

/// Opaque detection model resource.
///
/// Designed to be registered as a Bevy `Resource`.  Call `detect` each frame;
/// until a real model is loaded, returns hard-coded boxes derived from the
/// supplied `lane_hint` geometry (one box per swimmer lane).
pub struct DetectorModel {
    inner: ModelInner,
}

enum ModelInner {
    /// A real burn model would live here.
    /// TODO(Phase 5): replace with generated `Model<Wgpu>` + loaded weights.
    #[allow(dead_code)]
    Loaded,
    /// Fallback: no model available.
    Stub,
}

impl DetectorModel {
    /// Attempt to load a detection model from an ONNX weight file.
    ///
    /// Currently always returns `Err` because the burn-onnx code-generation
    /// step (build.rs) has not been wired up yet — no model file exists.
    ///
    /// # Errors
    /// Returns a human-readable error string explaining what is missing.
    pub fn load(_path: &Path) -> Result<Self, String> {
        // TODO(Phase 5): wire build.rs burn-onnx generation, then:
        //   let device = burn::backend::Wgpu::default();
        //   let model = Model::new(&device);
        //   let model = model.load_file(path, &burn::record::BinFileRecorder::new(), &device)?;
        //   return Ok(DetectorModel { inner: ModelInner::Loaded });
        Err(
            "No detection model available: burn-onnx build-time generation not yet configured. \
             Add a detector.onnx to models/ and wire build.rs (see detector.rs TODO)."
                .into(),
        )
    }

    /// Create a stub model (no neural network — hard-coded lane boxes).
    ///
    /// Used when no ONNX model is available.  The detection system falls back
    /// to `detect`'s lane-stub path automatically.
    pub fn stub() -> Self {
        DetectorModel { inner: ModelInner::Stub }
    }

    /// Run detection on a preprocessed frame.
    ///
    /// `lane_hint` supplies calibration geometry when no real model is loaded:
    /// - `lane_count`: number of swim lanes.
    /// - `frame_width`: source frame width in pixels (for box width).
    /// - `lane_height_px`: pixel height of one lane (0.0 → uses frame_height / lane_count).
    /// - `frame_height`: source frame height in pixels.
    ///
    /// Returns one `BoundingBox` per lane, centred horizontally, with the
    /// box height equal to 60 % of the lane pixel height.
    pub fn detect(
        &self,
        _frame: &ProcessedFrame,
        lane_count: u8,
        frame_width: f32,
        lane_height_px: f32,
        frame_height: f32,
    ) -> Vec<BoundingBox> {
        match self.inner {
            ModelInner::Loaded => {
                // TODO(Phase 5): forward pass through the burn model.
                // For now, fall through to the stub.
                detect_stub(lane_count, frame_width, lane_height_px, frame_height)
            }
            ModelInner::Stub => {
                detect_stub(lane_count, frame_width, lane_height_px, frame_height)
            }
        }
    }
}

/// Hard-coded lane stub: one bounding box per lane, centred in each lane band.
///
/// Uses `lane_height_px` from `CalibrationData` when non-zero; otherwise
/// divides `frame_height` evenly among lanes.
fn detect_stub(
    lane_count: u8,
    frame_width: f32,
    lane_height_px: f32,
    frame_height: f32,
) -> Vec<BoundingBox> {
    if lane_count == 0 {
        return Vec::new();
    }
    let lh = if lane_height_px > 0.0 {
        lane_height_px
    } else {
        frame_height / lane_count as f32
    };
    let box_h = lh * 0.6;
    let box_w = frame_width * 0.08; // ~8 % of frame width — swimmer silhouette
    let cx = frame_width / 2.0;

    (0..lane_count)
        .map(|lane| {
            let lane_top = lane as f32 * lh;
            let cy = lane_top + lh / 2.0;
            BoundingBox { cx, cy, w: box_w, h: box_h }
        })
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_frame() -> ProcessedFrame {
        ProcessedFrame {
            chw: vec![0.0; 3 * 64 * 64],
            width: 64,
            height: 64,
            rope_y_pixels: Vec::new(),
            tilt_degrees: 0.0,
        }
    }

    #[test]
    fn load_always_errors() {
        let result = DetectorModel::load(Path::new("nonexistent.onnx"));
        assert!(result.is_err(), "load should return Err until model is wired");
    }

    #[test]
    fn stub_produces_one_box_per_lane() {
        let model = DetectorModel::stub();
        let frame = dummy_frame();
        let boxes = model.detect(&frame, 8, 1920.0, 0.0, 1080.0);
        assert_eq!(boxes.len(), 8);
    }

    #[test]
    fn stub_zero_lanes_returns_empty() {
        let model = DetectorModel::stub();
        let frame = dummy_frame();
        let boxes = model.detect(&frame, 0, 1920.0, 0.0, 1080.0);
        assert!(boxes.is_empty());
    }

    #[test]
    fn stub_uses_lane_height_px_when_set() {
        let model = DetectorModel::stub();
        let frame = dummy_frame();
        let boxes = model.detect(&frame, 4, 640.0, 80.0, 320.0);
        // With lane_height_px = 80, each lane cy = lane * 80 + 40.
        assert!((boxes[0].cy - 40.0).abs() < 1e-3, "lane 0 cy: {}", boxes[0].cy);
        assert!((boxes[1].cy - 120.0).abs() < 1e-3, "lane 1 cy: {}", boxes[1].cy);
        // Box height should be 80 * 0.6 = 48.
        assert!((boxes[0].h - 48.0).abs() < 1e-3);
    }

    #[test]
    fn stub_divides_frame_evenly_when_no_lane_height() {
        let model = DetectorModel::stub();
        let frame = dummy_frame();
        // 2 lanes in a 400px-high frame → each lane 200px.
        let boxes = model.detect(&frame, 2, 640.0, 0.0, 400.0);
        assert!((boxes[0].cy - 100.0).abs() < 1e-3);
        assert!((boxes[1].cy - 300.0).abs() < 1e-3);
    }
}
