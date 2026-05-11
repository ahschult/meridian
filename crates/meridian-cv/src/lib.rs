pub mod calibration;
pub mod detector;
pub mod preprocess;
pub mod surfacing;
pub mod tracker;
pub mod velocity;

pub use calibration::{
    build_anchors, detect_backstroke_flags, detect_lane_ropes, fit_polynomial_mapping,
    AnchorSource, CalibrationAnchor, DistanceMapping, FlagLine, RopeLine, MIN_ANCHORS,
};
pub use detector::DetectorModel;
pub use preprocess::{PreprocessConfig, ProcessedFrame, Preprocessor};
pub use surfacing::{detect_surfacing, pixel_variance_in_patch, TURBULENCE_THRESHOLD};
pub use tracker::{BoundingBox, MultiTracker, TrackedObject};
pub use velocity::VelocityEstimator;

#[cfg(test)]
mod tests {
    #[test]
    fn it_compiles() {}

    #[test]
    fn burn_wgpu_init() {
        use burn::backend::Wgpu;
        use burn::tensor::Tensor;
        type B = Wgpu;
        let device = Default::default();
        let t: Tensor<B, 1> = Tensor::zeros([4], &device);
        assert_eq!(t.dims(), [4]);
    }
}
