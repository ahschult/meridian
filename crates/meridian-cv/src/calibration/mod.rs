pub mod flag_detection;
pub mod grid_fitting;
pub mod rope_detection;

pub use flag_detection::{detect_backstroke_flags, FlagLine};
pub use grid_fitting::{
    build_anchors, fit_polynomial_mapping, AnchorSource, CalibrationAnchor, DistanceMapping,
    MIN_ANCHORS,
};
pub use rope_detection::{detect_lane_ropes, RopeLine};
