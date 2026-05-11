//! Rolling-window velocity estimator for pool-coordinate distance.
//!
//! Computes smoothed velocity as Δdistance / Δtime between the oldest and
//! newest sample in a fixed-size window.  Attached to each swimmer via
//! [`VelocityEstimator`] on [`SwimmerLengthState`] (Step 5.6).

use std::collections::VecDeque;

/// Estimates velocity from a short history of (PTS, pool-distance) samples.
///
/// The default window size is 3 frames, giving a 3-frame rolling average that
/// smooths sub-centimetre tracker jitter without introducing noticeable lag.
///
/// Sign convention: positive = `distance_m` increasing (moving toward far
/// wall); negative = `distance_m` decreasing (moving toward near wall).
#[derive(Debug, Clone)]
pub struct VelocityEstimator {
    history: VecDeque<(i64, f32)>, // (pts_us, pool_dist_m)
    window: usize,
}

impl Default for VelocityEstimator {
    fn default() -> Self {
        Self::new(3)
    }
}

impl VelocityEstimator {
    /// Create a new estimator with the given window size.
    pub fn new(window: usize) -> Self {
        Self {
            history: VecDeque::with_capacity(window),
            window,
        }
    }

    /// Push a new `(pts_us, dist_m)` sample.  The oldest sample is dropped
    /// once the window is full.
    pub fn push(&mut self, pts_us: i64, dist_m: f32) {
        if self.history.len() == self.window {
            self.history.pop_front();
        }
        self.history.push_back((pts_us, dist_m));
    }

    /// Signed velocity in m/s: `Δdistance_m / Δtime_s` between the oldest and
    /// newest sample in the window.
    ///
    /// Returns `None` when fewer than 2 samples are available.
    pub fn velocity_ms(&self) -> Option<f32> {
        if self.history.len() < 2 {
            return None;
        }
        let &(t0, d0) = self.history.front()?;
        let &(t1, d1) = self.history.back()?;
        let dt_s = (t1 - t0) as f32 / 1_000_000.0;
        if dt_s == 0.0 {
            return Some(0.0);
        }
        Some((d1 - d0) / dt_s)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_samples_positive_velocity() {
        // 3 samples 0.1 s apart at 1.0 m, 1.5 m, 2.0 m → Δd=1.0 m, Δt=0.2 s → 5.0 m/s
        let mut est = VelocityEstimator::new(3);
        est.push(0, 1.0);
        est.push(100_000, 1.5);
        est.push(200_000, 2.0);
        let v = est.velocity_ms().unwrap();
        assert!((v - 5.0).abs() < 1e-4, "expected ~5.0 m/s, got {v}");
    }

    #[test]
    fn two_samples_same_position_zero_velocity() {
        let mut est = VelocityEstimator::new(3);
        est.push(0, 3.0);
        est.push(100_000, 3.0);
        let v = est.velocity_ms().unwrap();
        assert!((v - 0.0).abs() < 1e-6, "expected 0.0 m/s, got {v}");
    }

    #[test]
    fn direction_reversal_negative_velocity() {
        // 10.0 m → 9.5 m → 9.0 m → Δd = -1.0 m, Δt = 0.2 s → -5.0 m/s
        let mut est = VelocityEstimator::new(3);
        est.push(0, 10.0);
        est.push(100_000, 9.5);
        est.push(200_000, 9.0);
        let v = est.velocity_ms().unwrap();
        assert!((v - (-5.0)).abs() < 1e-4, "expected ~-5.0 m/s, got {v}");
    }

    #[test]
    fn single_sample_returns_none() {
        let mut est = VelocityEstimator::new(3);
        est.push(0, 5.0);
        assert_eq!(est.velocity_ms(), None);
    }

    #[test]
    fn window_evicts_oldest_sample() {
        // After pushing 4 samples into a window-3 estimator the first is evicted.
        // History: (100_000, 1.0), (200_000, 1.5), (300_000, 2.0)
        // Δd = 1.0 m, Δt = 0.2 s → 5.0 m/s  (not 3.0/0.3 = 10 m/s)
        let mut est = VelocityEstimator::new(3);
        est.push(0, 0.5);
        est.push(100_000, 1.0);
        est.push(200_000, 1.5);
        est.push(300_000, 2.0);
        let v = est.velocity_ms().unwrap();
        assert!((v - 5.0).abs() < 1e-4, "expected ~5.0 m/s, got {v}");
    }
}
