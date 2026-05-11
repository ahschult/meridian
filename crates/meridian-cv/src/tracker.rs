//! Multi-object Kalman tracker for swimmer detection.
//!
//! ## Design
//! - State vector: `[cx, cy, vx, vy, w, h]` (constant-velocity model)
//! - Observation: `[cx, cy, w, h]` (bounding-box centre + size)
//! - Prediction and update follow the standard discrete Kalman equations.
//! - Track-to-detection assignment uses the Hungarian algorithm (minimum-cost
//!   perfect matching on an IoU-derived cost matrix).
//! - Tracks are confirmed after `min_hits` consecutive matches and deleted
//!   after `max_age` consecutive missed frames.
//!
//! No external linear-algebra dependency — all matrix operations are
//! implemented inline on fixed-size arrays.

// ── Public types ──────────────────────────────────────────────────────────────

/// Axis-aligned bounding box in pixel coordinates (centre + size).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundingBox {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

impl BoundingBox {
    /// Intersection-over-Union with another box.
    pub fn iou(&self, other: &BoundingBox) -> f32 {
        let x1 = (self.cx - self.w / 2.0).max(other.cx - other.w / 2.0);
        let y1 = (self.cy - self.h / 2.0).max(other.cy - other.h / 2.0);
        let x2 = (self.cx + self.w / 2.0).min(other.cx + other.w / 2.0);
        let y2 = (self.cy + self.h / 2.0).min(other.cy + other.h / 2.0);

        let inter_w = (x2 - x1).max(0.0);
        let inter_h = (y2 - y1).max(0.0);
        let inter = inter_w * inter_h;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.w * self.h + other.w * other.h - inter;
        if union <= 0.0 {
            return 0.0;
        }
        inter / union
    }
}

/// A confirmed, active track returned by [`MultiTracker::update`].
#[derive(Clone, Debug)]
pub struct TrackedObject {
    /// Stable ID assigned at track creation; never reused within a session.
    pub id: u32,
    /// Current predicted/updated bounding-box estimate.
    pub bbox: BoundingBox,
    /// Number of frames since this track was first created.
    pub age: u32,
    /// Number of consecutive frames the track has been matched to a detection.
    pub hit_streak: u32,
}

// ── Kalman track ──────────────────────────────────────────────────────────────

/// Process noise variances for state `[cx, cy, vx, vy, w, h]`.
const Q_DIAG: [f32; 6] = [4.0, 4.0, 25.0, 25.0, 4.0, 4.0];

/// Measurement noise variance (applied to all four observation dimensions).
const R_VAR: f32 = 25.0;

/// Initial state covariance diagonal for `[cx, cy, vx, vy, w, h]`.
const P0_DIAG: [f32; 6] = [100.0, 100.0, 10_000.0, 10_000.0, 100.0, 100.0];

/// Indices into the 6D state vector that are directly observed.
/// Observation z = [cx, cy, w, h] → state indices [0, 1, 4, 5].
const OBS: [usize; 4] = [0, 1, 4, 5];

/// Single-track Kalman filter.
///
/// Matrices stored row-major as flat arrays:
/// - `state`: 6-element state vector
/// - `cov`: 6×6 covariance matrix (36 elements)
pub struct KalmanTrack {
    pub id: u32,
    pub state: [f32; 6],
    cov: [f32; 36],
    pub age: u32,
    /// Consecutive missed frames since last successful update.
    pub frames_since_update: u32,
    /// Consecutive frames with a successful update (hit streak).
    pub hit_streak: u32,
}

impl KalmanTrack {
    /// Initialise a new track from the first detection.
    pub fn new(id: u32, bbox: BoundingBox) -> Self {
        let state = [bbox.cx, bbox.cy, 0.0, 0.0, bbox.w, bbox.h];
        let mut cov = [0.0f32; 36];
        for (i, &p) in P0_DIAG.iter().enumerate() {
            cov[i * 6 + i] = p;
        }
        Self {
            id,
            state,
            cov,
            age: 0,
            frames_since_update: 0,
            // Founding detection counts as the first hit; the track is
            // immediately eligible for confirmation if min_hits == 1.
            hit_streak: 1,
        }
    }

    /// Kalman predict step (constant-velocity motion model, dt = 1 frame).
    ///
    /// State transition F adds velocity to position:
    /// ```text
    /// cx_new = cx + vx
    /// cy_new = cy + vy
    /// (vx, vy, w, h unchanged)
    /// ```
    /// Covariance: `P = F·P·Fᵀ + Q`.
    pub fn predict(&mut self) {
        // x = F·x (in-place; F is identity with [0,2] and [1,3] = 1)
        self.state[0] += self.state[2]; // cx += vx
        self.state[1] += self.state[3]; // cy += vy

        // P = F·P·Fᵀ + Q
        // F = I + D where D has D[0,2]=1 and D[1,3]=1.
        // F·P: rows 0 and 1 accumulate rows 2 and 3.
        let p = &self.cov;
        let mut fp = *p;
        for j in 0..6 {
            fp[0 * 6 + j] += p[2 * 6 + j];
            fp[1 * 6 + j] += p[3 * 6 + j];
        }
        // F·P·Fᵀ: cols 0 and 1 accumulate cols 2 and 3 of F·P.
        let mut fpft = fp;
        for i in 0..6 {
            fpft[i * 6 + 0] += fp[i * 6 + 2];
            fpft[i * 6 + 1] += fp[i * 6 + 3];
        }
        // Add process noise Q (diagonal).
        for (i, &q) in Q_DIAG.iter().enumerate() {
            fpft[i * 6 + i] += q;
        }
        self.cov = fpft;

        self.age += 1;
        self.frames_since_update += 1;
        // hit_streak is NOT reset here; it resets only when a frame ends
        // without a successful update (handled in MultiTracker::update).
    }

    /// Kalman update step given a matched detection.
    ///
    /// Observation model H selects `[cx, cy, w, h]` from state:
    /// ```text
    /// z = H·x    where H picks state indices [0, 1, 4, 5].
    /// ```
    /// Standard equations:
    /// ```text
    /// y = z − H·x                        (innovation)
    /// S = H·P·Hᵀ + R                     (innovation covariance, 4×4)
    /// K = P·Hᵀ·S⁻¹                       (Kalman gain, 6×4)
    /// x = x + K·y
    /// P = (I − K·H)·P
    /// ```
    pub fn update(&mut self, bbox: BoundingBox) {
        let z = [bbox.cx, bbox.cy, bbox.w, bbox.h];

        // Innovation y = z − H·x  (H selects OBS indices)
        let mut innov = [0.0f32; 4];
        for (k, &i) in OBS.iter().enumerate() {
            innov[k] = z[k] - self.state[i];
        }

        // S = H·P·Hᵀ + R·I  (4×4 submatrix of P at OBS rows/cols + noise)
        let mut s = [0.0f32; 16];
        for (ki, &i) in OBS.iter().enumerate() {
            for (kj, &j) in OBS.iter().enumerate() {
                s[ki * 4 + kj] = self.cov[i * 6 + j];
            }
            s[ki * 4 + ki] += R_VAR;
        }

        let s_inv = mat4_inv(&s);

        // P·Hᵀ (6×4): select columns OBS[0..4] from P.
        let mut pht = [0.0f32; 24];
        for i in 0..6 {
            for (k, &j) in OBS.iter().enumerate() {
                pht[i * 4 + k] = self.cov[i * 6 + j];
            }
        }

        // K = P·Hᵀ · S⁻¹  (6×4 × 4×4 = 6×4)
        let mut gain = [0.0f32; 24];
        for i in 0..6 {
            for j in 0..4 {
                let mut sum = 0.0f32;
                for l in 0..4 {
                    sum += pht[i * 4 + l] * s_inv[l * 4 + j];
                }
                gain[i * 4 + j] = sum;
            }
        }

        // x = x + K·y
        for i in 0..6 {
            for j in 0..4 {
                self.state[i] += gain[i * 4 + j] * innov[j];
            }
        }

        // P = (I − K·H)·P
        // K·H (6×6): (K·H)[i, OBS[k]] = gain[i, k]; other cols are 0.
        let mut kh = [0.0f32; 36];
        for i in 0..6 {
            for (k, &j) in OBS.iter().enumerate() {
                kh[i * 6 + j] = gain[i * 4 + k];
            }
        }
        // (I − K·H)·P
        let mut new_cov = [0.0f32; 36];
        for i in 0..6 {
            for j in 0..6 {
                let mut sum = self.cov[i * 6 + j]; // I·P contribution
                for l in 0..6 {
                    sum -= kh[i * 6 + l] * self.cov[l * 6 + j];
                }
                new_cov[i * 6 + j] = sum;
            }
        }
        self.cov = new_cov;

        self.frames_since_update = 0;
        self.hit_streak += 1;
    }

    /// Current state as a bounding box.
    pub fn as_bbox(&self) -> BoundingBox {
        BoundingBox {
            cx: self.state[0],
            cy: self.state[1],
            w: self.state[4].max(1.0),
            h: self.state[5].max(1.0),
        }
    }
}

// ── Multi-object tracker ──────────────────────────────────────────────────────

/// Minimum IoU for a track-detection pair to be considered a valid match.
const IOU_THRESHOLD: f32 = 0.3;

/// Manages a set of [`KalmanTrack`]s and assigns new detections each frame.
pub struct MultiTracker {
    tracks: Vec<KalmanTrack>,
    next_id: u32,
    /// A track is deleted after this many consecutive missed frames.
    pub max_age: u32,
    /// A track must be matched at least this many times before being returned
    /// as a confirmed [`TrackedObject`].
    pub min_hits: u32,
}

impl MultiTracker {
    pub fn new(max_age: u32, min_hits: u32) -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            max_age,
            min_hits,
        }
    }

    /// Run one tracking cycle:
    /// 1. Predict all existing tracks forward one frame.
    /// 2. Assign detections to tracks using IoU-based Hungarian matching.
    /// 3. Update matched tracks; mark unmatched tracks as missed.
    /// 4. Initialise new tracks for unmatched detections.
    /// 5. Delete stale tracks (missed > max_age).
    /// 6. Return confirmed tracks (hit_streak ≥ min_hits).
    pub fn update(&mut self, detections: &[BoundingBox]) -> Vec<TrackedObject> {
        // 1. Predict
        for track in &mut self.tracks {
            track.predict();
        }

        // 2. Build IoU cost matrix (tracks × detections), cost = 1 − IoU.
        let n_tracks = self.tracks.len();
        let n_dets = detections.len();

        let (track_to_det, unmatched_dets) = if n_tracks == 0 || n_dets == 0 {
            (vec![None; n_tracks], (0..n_dets).collect::<Vec<_>>())
        } else {
            let mut cost = vec![0.0f32; n_tracks * n_dets];
            for (ti, track) in self.tracks.iter().enumerate() {
                let pred = track.as_bbox();
                for (di, det) in detections.iter().enumerate() {
                    cost[ti * n_dets + di] = 1.0 - pred.iou(det);
                }
            }
            let (raw_assign, unmatched) = hungarian_assign(&cost, n_tracks, n_dets);

            // Filter assignments below IoU threshold.
            let filtered: Vec<Option<usize>> = raw_assign
                .iter()
                .enumerate()
                .map(|(ti, &opt_di)| {
                    opt_di.filter(|&di| cost[ti * n_dets + di] <= 1.0 - IOU_THRESHOLD)
                })
                .collect();

            // Detections not matched by a valid assignment are "unmatched".
            let matched_dets: std::collections::HashSet<usize> =
                filtered.iter().filter_map(|&x| x).collect();
            let all_unmatched: Vec<usize> = unmatched
                .into_iter()
                .chain((0..n_dets).filter(|di| !matched_dets.contains(di)))
                .collect();

            (filtered, all_unmatched)
        };

        // 3. Update matched; reset hit_streak on missed tracks.
        for (ti, opt_di) in track_to_det.iter().enumerate() {
            if let Some(di) = opt_di {
                self.tracks[ti].update(detections[*di]);
            } else {
                self.tracks[ti].hit_streak = 0;
            }
        }

        // 4. Initialise new tracks for unmatched detections.
        for di in unmatched_dets {
            let id = self.next_id;
            self.next_id += 1;
            self.tracks.push(KalmanTrack::new(id, detections[di]));
        }

        // 5. Delete stale tracks.
        self.tracks
            .retain(|t| t.frames_since_update <= self.max_age);

        // 6. Return confirmed tracks.
        self.tracks
            .iter()
            .filter(|t| t.hit_streak >= self.min_hits && t.frames_since_update == 0)
            .map(|t| TrackedObject {
                id: t.id,
                bbox: t.as_bbox(),
                age: t.age,
                hit_streak: t.hit_streak,
            })
            .collect()
    }

    /// Number of active tracks (confirmed + tentative + occluded).
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }
}

// ── Hungarian assignment (linear sum assignment) ──────────────────────────────

/// Solve the minimum-cost assignment on a `n_rows × n_cols` cost matrix.
///
/// Uses the shortest-augmenting-path variant of the Hungarian algorithm
/// (O(n·m²)).  Supports rectangular matrices.
///
/// Returns:
/// - `track_assignments[i]` — `Some(j)` if row i was assigned to col j.
/// - `unmatched_cols` — column indices not assigned to any row.
///
/// When `n_rows > n_cols`, excess rows receive `None`.
/// When `n_rows < n_cols`, excess cols appear in `unmatched_cols`.
pub fn hungarian_assign(
    cost: &[f32],
    n_rows: usize,
    n_cols: usize,
) -> (Vec<Option<usize>>, Vec<usize>) {
    if n_rows == 0 {
        return (vec![], (0..n_cols).collect());
    }
    if n_cols == 0 {
        return (vec![None; n_rows], vec![]);
    }

    // When n_rows > n_cols, pad with dummy columns (cost = 2.0) so that every
    // row can be assigned.  Dummy assignments indicate unmatched tracks.
    let n_dummy = n_rows.saturating_sub(n_cols);
    let m = n_cols + n_dummy; // extended column count

    let padded = |r: usize, c: usize| -> f32 {
        if c < n_cols {
            cost[r * n_cols + c]
        } else {
            2.0 // dummy column — above any real cost (real costs ∈ [0,1])
        }
    };

    const INF: f32 = 1.0e30;

    let mut u = vec![0.0f32; n_rows + 1]; // row potentials (1-indexed)
    let mut v = vec![0.0f32; m + 1]; // col potentials (1-indexed)
    let mut p = vec![0usize; m + 1]; // p[j] = row assigned to col j (1-indexed; 0 = unassigned)
    let mut way = vec![0usize; m + 1];

    for i in 1..=n_rows {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![INF; m + 1];
        let mut used = vec![false; m + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = INF;
            let mut j1 = 0usize;

            for j in 1..=m {
                if !used[j] {
                    let cur = padded(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        // Augment along the shortest path.
        while j0 != 0 {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        }
    }

    // Build result from the column assignment array p.
    let mut row_to_col = vec![None; n_rows];
    let mut assigned_cols = vec![false; n_cols];

    for j in 1..=m {
        let row = p[j];
        if row > 0 && row <= n_rows {
            if j <= n_cols {
                // Real column assignment.
                row_to_col[row - 1] = Some(j - 1);
                assigned_cols[j - 1] = true;
            }
            // j > n_cols → dummy column → track remains None (unmatched).
        }
    }

    let unmatched_cols: Vec<usize> = (0..n_cols).filter(|&j| !assigned_cols[j]).collect();

    (row_to_col, unmatched_cols)
}

// ── 4×4 matrix inverse (Gauss-Jordan with partial pivoting) ──────────────────

/// Invert a 4×4 row-major matrix.  Returns the identity on a singular input
/// (shouldn't occur with a well-conditioned innovation covariance).
fn mat4_inv(m: &[f32; 16]) -> [f32; 16] {
    // Augmented matrix [M | I] stored as [[f32; 8]; 4].
    let mut aug = [[0.0f32; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            aug[i][j] = m[i * 4 + j];
        }
        aug[i][4 + i] = 1.0;
    }

    for col in 0..4 {
        // Partial pivot: find row with largest absolute value in this column.
        let mut max_row = col;
        for row in col + 1..4 {
            if aug[row][col].abs() > aug[max_row][col].abs() {
                max_row = row;
            }
        }
        aug.swap(col, max_row);

        let pivot = aug[col][col];
        if pivot.abs() < 1e-10 {
            // Singular — return identity as a safe fallback.
            let mut ident = [0.0f32; 16];
            for i in 0..4 {
                ident[i * 4 + i] = 1.0;
            }
            return ident;
        }

        // Normalise pivot row.
        let inv_pivot = 1.0 / pivot;
        for j in 0..8 {
            aug[col][j] *= inv_pivot;
        }

        // Eliminate column in all other rows.
        for row in 0..4 {
            if row != col {
                let factor = aug[row][col];
                for j in 0..8 {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }
    }

    let mut inv = [0.0f32; 16];
    for i in 0..4 {
        for j in 0..4 {
            inv[i * 4 + j] = aug[i][4 + j];
        }
    }
    inv
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── IoU ──────────────────────────────────────────────────────────────────

    #[test]
    fn iou_same_box_is_one() {
        let b = BoundingBox { cx: 50.0, cy: 50.0, w: 20.0, h: 20.0 };
        assert!((b.iou(&b) - 1.0).abs() < 1e-5, "iou = {}", b.iou(&b));
    }

    #[test]
    fn iou_no_overlap_is_zero() {
        let a = BoundingBox { cx: 10.0, cy: 10.0, w: 10.0, h: 10.0 };
        let b = BoundingBox { cx: 100.0, cy: 100.0, w: 10.0, h: 10.0 };
        assert!(a.iou(&b) < 1e-5);
    }

    #[test]
    fn iou_half_horizontal_overlap() {
        // a: x ∈ [0,20], y ∈ [0,20]  (cx=10, cy=10, w=20, h=20)
        // b: x ∈ [10,30], y ∈ [0,20] (cx=20, cy=10, w=20, h=20)
        // Intersection: [10,20] × [0,20] = 200; Union: 400+400−200 = 600.
        let a = BoundingBox { cx: 10.0, cy: 10.0, w: 20.0, h: 20.0 };
        let b = BoundingBox { cx: 20.0, cy: 10.0, w: 20.0, h: 20.0 };
        let expected = 200.0 / 600.0;
        assert!(
            (a.iou(&b) - expected).abs() < 1e-4,
            "iou = {} expected {}",
            a.iou(&b),
            expected
        );
    }

    #[test]
    fn iou_is_symmetric() {
        let a = BoundingBox { cx: 30.0, cy: 40.0, w: 30.0, h: 20.0 };
        let b = BoundingBox { cx: 45.0, cy: 40.0, w: 20.0, h: 30.0 };
        assert!((a.iou(&b) - b.iou(&a)).abs() < 1e-5);
    }

    // ── Hungarian ────────────────────────────────────────────────────────────

    #[test]
    fn hungarian_2x2_optimal() {
        // cost = [[5, 1], [2, 4]] → row0→col1 (1), row1→col0 (2). Total = 3.
        let cost = [5.0f32, 1.0, 2.0, 4.0];
        let (assignments, unmatched) = hungarian_assign(&cost, 2, 2);
        assert!(unmatched.is_empty());
        assert_eq!(assignments[0], Some(1));
        assert_eq!(assignments[1], Some(0));
    }

    #[test]
    fn hungarian_3x3_optimal() {
        // Classic 3×3 example.
        // cost = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
        // Optimal: row0→col1 (1), row1→col0 (2), row2→col2 (2). Total = 5.
        let cost = [4.0f32, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0];
        let (assignments, unmatched) = hungarian_assign(&cost, 3, 3);
        assert!(unmatched.is_empty());
        assert_eq!(assignments[0], Some(1));
        assert_eq!(assignments[1], Some(0));
        assert_eq!(assignments[2], Some(2));
    }

    #[test]
    fn hungarian_more_cols_than_rows() {
        // 1 track, 3 detections. Should match the cheapest.
        let cost = [0.8f32, 0.2, 0.6];
        let (assignments, unmatched) = hungarian_assign(&cost, 1, 3);
        assert_eq!(assignments[0], Some(1)); // col 1 is cheapest (0.2)
        assert_eq!(unmatched.len(), 2);
        assert!(unmatched.contains(&0));
        assert!(unmatched.contains(&2));
    }

    #[test]
    fn hungarian_more_rows_than_cols() {
        // 3 tracks, 1 detection. The best (cheapest) track should match.
        let cost = [0.8f32, 0.2, 0.6];
        let (assignments, unmatched) = hungarian_assign(&cost, 3, 1);
        // Track 1 (cost 0.2) should win the detection.
        assert_eq!(assignments[1], Some(0));
        // The other two tracks are unmatched.
        assert!(assignments[0].is_none());
        assert!(assignments[2].is_none());
        assert!(unmatched.is_empty());
    }

    #[test]
    fn hungarian_empty_tracks() {
        let (assignments, unmatched) = hungarian_assign(&[], 0, 3);
        assert!(assignments.is_empty());
        assert_eq!(unmatched, vec![0, 1, 2]);
    }

    #[test]
    fn hungarian_empty_detections() {
        let cost = [0.5f32, 0.5];
        let (assignments, unmatched) = hungarian_assign(&cost, 2, 0);
        assert_eq!(assignments, vec![None, None]);
        assert!(unmatched.is_empty());
    }

    // ── Kalman filter ─────────────────────────────────────────────────────────

    #[test]
    fn kalman_predict_moves_position_by_velocity() {
        let bbox = BoundingBox { cx: 100.0, cy: 200.0, w: 30.0, h: 50.0 };
        let mut track = KalmanTrack::new(1, bbox);
        track.state[2] = 5.0; // vx
        track.state[3] = -3.0; // vy
        track.predict();
        assert!(
            (track.state[0] - 105.0).abs() < 1e-3,
            "cx after predict: {}",
            track.state[0]
        );
        assert!(
            (track.state[1] - 197.0).abs() < 1e-3,
            "cy after predict: {}",
            track.state[1]
        );
    }

    #[test]
    fn kalman_predict_increases_covariance() {
        // After a predict with zero initial velocity, position variance should grow.
        let bbox = BoundingBox { cx: 50.0, cy: 50.0, w: 20.0, h: 20.0 };
        let mut track = KalmanTrack::new(1, bbox);
        let p00_before = track.cov[0]; // position variance cx
        track.predict();
        let p00_after = track.cov[0];
        assert!(
            p00_after > p00_before,
            "covariance should grow: before={p00_before} after={p00_after}"
        );
    }

    #[test]
    fn kalman_update_converges_to_measurement() {
        // Repeatedly predict + update with the same measurement.
        // The state should converge close to the measurement after many steps.
        let init = BoundingBox { cx: 100.0, cy: 200.0, w: 30.0, h: 50.0 };
        let obs = BoundingBox { cx: 110.0, cy: 210.0, w: 32.0, h: 52.0 };
        let mut track = KalmanTrack::new(1, init);
        for _ in 0..80 {
            track.predict();
            track.update(obs);
        }
        assert!(
            (track.state[0] - 110.0).abs() < 1.0,
            "cx should converge: {}",
            track.state[0]
        );
        assert!(
            (track.state[1] - 210.0).abs() < 1.0,
            "cy should converge: {}",
            track.state[1]
        );
    }

    #[test]
    fn kalman_update_reduces_covariance() {
        let bbox = BoundingBox { cx: 50.0, cy: 50.0, w: 20.0, h: 20.0 };
        let mut track = KalmanTrack::new(1, bbox);
        track.predict();
        let p00_after_predict = track.cov[0];
        track.update(bbox);
        let p00_after_update = track.cov[0];
        assert!(
            p00_after_update < p00_after_predict,
            "update should reduce variance: {p00_after_predict} → {p00_after_update}"
        );
    }

    // ── MultiTracker ──────────────────────────────────────────────────────────

    #[test]
    fn tracker_creates_track_from_detection() {
        let mut tracker = MultiTracker::new(3, 1);
        let det = vec![BoundingBox { cx: 100.0, cy: 100.0, w: 40.0, h: 60.0 }];
        // First update: tentative (min_hits = 1, so it's immediately confirmed).
        let result = tracker.update(&det);
        assert!(!result.is_empty(), "track should be confirmed after first hit");
        assert_eq!(result[0].id, 1);
    }

    #[test]
    fn tracker_min_hits_gates_confirmation() {
        // With min_hits = 2, a single-frame detection should not be returned.
        let mut tracker = MultiTracker::new(3, 2);
        let det = vec![BoundingBox { cx: 100.0, cy: 100.0, w: 40.0, h: 60.0 }];
        let result_1 = tracker.update(&det);
        assert!(
            result_1.is_empty(),
            "track should be tentative on first hit with min_hits=2"
        );
        let result_2 = tracker.update(&det);
        assert!(!result_2.is_empty(), "track should be confirmed after second hit");
    }

    #[test]
    fn tracker_occlusion_survives_max_age_then_expires() {
        let mut tracker = MultiTracker::new(2, 1);
        let det = vec![BoundingBox { cx: 200.0, cy: 150.0, w: 40.0, h: 60.0 }];
        // Seed track.
        let _ = tracker.update(&det);
        // Pass empty detections; track should survive max_age frames.
        for _ in 0..2 {
            let _ = tracker.update(&[]);
        }
        // One more frame — track should now be deleted.
        let _ = tracker.update(&[]);
        assert_eq!(tracker.track_count(), 0, "track should have expired");
    }

    #[test]
    fn tracker_assigns_stable_ids_across_frames() {
        let mut tracker = MultiTracker::new(3, 1);
        let det = vec![BoundingBox { cx: 100.0, cy: 100.0, w: 40.0, h: 60.0 }];
        let r1 = tracker.update(&det);
        let r2 = tracker.update(&det);
        assert_eq!(r1[0].id, r2[0].id, "track ID should be stable across frames");
    }

    #[test]
    fn tracker_two_swimmers_do_not_swap_ids() {
        let mut tracker = MultiTracker::new(3, 1);
        let d1 = BoundingBox { cx: 100.0, cy: 100.0, w: 30.0, h: 50.0 };
        let d2 = BoundingBox { cx: 500.0, cy: 100.0, w: 30.0, h: 50.0 };
        let r1 = tracker.update(&[d1, d2]);
        assert_eq!(r1.len(), 2);
        let id_a = r1.iter().find(|t| t.bbox.cx < 300.0).unwrap().id;
        let id_b = r1.iter().find(|t| t.bbox.cx > 300.0).unwrap().id;
        // Move slightly — should still track same IDs.
        let d1b = BoundingBox { cx: 102.0, cy: 100.0, w: 30.0, h: 50.0 };
        let d2b = BoundingBox { cx: 498.0, cy: 100.0, w: 30.0, h: 50.0 };
        let r2 = tracker.update(&[d1b, d2b]);
        assert_eq!(r2.len(), 2);
        let id_a2 = r2.iter().find(|t| t.bbox.cx < 300.0).unwrap().id;
        let id_b2 = r2.iter().find(|t| t.bbox.cx > 300.0).unwrap().id;
        assert_eq!(id_a, id_a2);
        assert_eq!(id_b, id_b2);
    }

    // ── mat4_inv ─────────────────────────────────────────────────────────────

    #[test]
    fn mat4_inv_identity_roundtrip() {
        let ident: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let inv = mat4_inv(&ident);
        for i in 0..16 {
            assert!((inv[i] - ident[i]).abs() < 1e-4, "element {i}: {}", inv[i]);
        }
    }

    #[test]
    fn mat4_inv_diagonal() {
        // inv(diag(2,4,5,10)) = diag(0.5, 0.25, 0.2, 0.1)
        let m: [f32; 16] = [
            2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 10.0,
        ];
        let inv = mat4_inv(&m);
        assert!((inv[0] - 0.5).abs() < 1e-5);
        assert!((inv[5] - 0.25).abs() < 1e-5);
        assert!((inv[10] - 0.2).abs() < 1e-5);
        assert!((inv[15] - 0.1).abs() < 1e-5);
        // Off-diagonal should be zero.
        assert!(inv[1].abs() < 1e-5);
        assert!(inv[4].abs() < 1e-5);
    }
}
