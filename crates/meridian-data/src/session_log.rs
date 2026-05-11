//! Session log data model — the hierarchical record of all metrics captured
//! during a live heat session.
//!
//! All `Option` fields remain `None` when the corresponding metric was not
//! observed; zeros are never fabricated for missing data.

use serde::{Deserialize, Serialize};

// ── Top level ─────────────────────────────────────────────────────────────────

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct SessionLog {
    pub schema_version: String,
    pub session_meta:   SessionMeta,
    pub heats:          Vec<HeatLog>,
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct SessionMeta {
    pub venue:            String,
    pub date:             String,   // ISO 8601
    pub pool_length_m:    u32,
    /// `"single_25m"` | `"dual_25m"` | `"dual_50m"`
    pub camera_config:    String,
    pub meridian_version: String,
}

// ── Heat → Lane → Length hierarchy ───────────────────────────────────────────

#[derive(Clone, Serialize, Deserialize)]
pub struct HeatLog {
    pub event_number:        u32,
    pub heat_number:         u32,
    pub stroke:              String,
    pub distance_m:          u32,
    pub start_pts_us:        Option<i64>,
    pub start_signal_source: Option<String>,
    pub lanes:               Vec<LaneLog>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LaneLog {
    pub lane:         u8,
    pub athlete_id:   String,
    pub athlete_name: String,
    pub club:         String,
    pub lengths:      Vec<LengthLog>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LengthLog {
    pub length_number: u32,
    /// `"to_far_wall"` | `"to_near_wall"`
    pub direction:     String,
    /// Present on length 0 only (the start length).
    pub start:         Option<StartMetricsLog>,
    /// Present on lengths 1+ (after a turn).
    pub turn:          Option<TurnMetricsLog>,
    pub splits:        Vec<SplitLog>,
}

// ── Metric leaf types ─────────────────────────────────────────────────────────

#[derive(Clone, Serialize, Deserialize)]
pub struct SplitLog {
    pub distance_m: f32,
    pub elapsed_s:  f32,
    pub speed_ms:   f32,
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct StartMetricsLog {
    pub elapsed_15m_s:     Option<f32>,
    pub underwater_time_s: Option<f32>,
    pub underwater_dist_m: Option<f32>,
    pub breakout_pos_m:    Option<f32>,
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct TurnMetricsLog {
    pub approach_5m_s:      Option<f32>,
    pub approach_10m_s:     Option<f32>,
    pub wall_time_s:        Option<f32>,
    pub underwater_time_s:  Option<f32>,
    pub underwater_dist_m:  Option<f32>,
    pub breakout_pos_m:     Option<f32>,
    pub outbound_5m_s:      Option<f32>,
    pub outbound_10m_s:     Option<f32>,
    pub outbound_15m_s:     Option<f32>,
    pub carry_speed_5m_ms:  Option<f32>,
    pub carry_speed_10m_ms: Option<f32>,
}

// ── Mutation helpers ──────────────────────────────────────────────────────────

/// Return the `HeatLog` matching `(event_number, heat_number)`, inserting a
/// new one at the end if none exists.
pub fn find_or_insert_heat<'a>(
    log:          &'a mut SessionLog,
    event_number: u32,
    heat_number:  u32,
    stroke:       &str,
    distance_m:   u32,
) -> &'a mut HeatLog {
    // Use index-based lookup to satisfy the borrow checker.
    let pos = log.heats.iter().position(|h| {
        h.event_number == event_number && h.heat_number == heat_number
    });
    let idx = match pos {
        Some(i) => i,
        None => {
            log.heats.push(HeatLog {
                event_number,
                heat_number,
                stroke: stroke.to_owned(),
                distance_m,
                start_pts_us:        None,
                start_signal_source: None,
                lanes:               Vec::new(),
            });
            log.heats.len() - 1
        }
    };
    &mut log.heats[idx]
}

/// Return the `LaneLog` for `lane` within `heat`, inserting a new one if needed.
pub fn find_or_insert_lane<'a>(
    heat:         &'a mut HeatLog,
    lane:         u8,
    athlete_id:   &str,
    athlete_name: &str,
    club:         &str,
) -> &'a mut LaneLog {
    let pos = heat.lanes.iter().position(|l| l.lane == lane);
    let idx = match pos {
        Some(i) => i,
        None => {
            heat.lanes.push(LaneLog {
                lane,
                athlete_id:   athlete_id.to_owned(),
                athlete_name: athlete_name.to_owned(),
                club:         club.to_owned(),
                lengths:      Vec::new(),
            });
            heat.lanes.len() - 1
        }
    };
    &mut heat.lanes[idx]
}

/// Return the `LengthLog` for `length_number` within `lane`, inserting a new
/// one if needed. Direction is derived from parity: even = `"to_far_wall"`,
/// odd = `"to_near_wall"`.
pub fn find_or_insert_length(lane: &mut LaneLog, length_number: u32) -> &mut LengthLog {
    let pos = lane.lengths.iter().position(|l| l.length_number == length_number);
    let idx = match pos {
        Some(i) => i,
        None => {
            let direction = if length_number % 2 == 0 {
                "to_far_wall"
            } else {
                "to_near_wall"
            };
            lane.lengths.push(LengthLog {
                length_number,
                direction: direction.to_owned(),
                start:   None,
                turn:    None,
                splits:  Vec::new(),
            });
            lane.lengths.len() - 1
        }
    };
    &mut lane.lengths[idx]
}
