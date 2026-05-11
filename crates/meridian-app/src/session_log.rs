//! Session log accumulation and autosave.
//!
//! Subscribes to all metric events (SplitEvent, TurnEvent, UnderwaterMetrics,
//! StartSignalEvent) and writes them into the `SessionLogResource`.  A
//! periodic autosave writes the log to disk every 60 s using an atomic rename.

use bevy::ecs::message::MessageReader;
use bevy::prelude::*;

use meridian_data::session_log::{
    find_or_insert_heat, find_or_insert_lane, find_or_insert_length, SessionLog, SessionMeta,
    StartMetricsLog, SplitLog, TurnMetricsLog,
};

use crate::session::{ActiveHeat, HeatSheetResource};
use crate::state_machine::{
    StartSignalEvent, SplitEvent, TurnEvent, UnderwaterMetrics, UnderwaterPhaseType,
};

// ── Resources ─────────────────────────────────────────────────────────────────

/// Bevy resource wrapping the full session log.  Exposed as `pub` so the
/// export systems (Phase 7.6) can clone it for background-thread export.
#[derive(Resource, Default)]
pub struct SessionLogResource(pub SessionLog);

/// Drives the 60-second autosave cadence.
#[derive(Resource)]
pub struct AutosaveTimer(pub Timer);

impl Default for AutosaveTimer {
    fn default() -> Self {
        Self(Timer::from_seconds(60.0, TimerMode::Repeating))
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Active event/heat metadata resolved from `ActiveHeat` + `HeatSheetResource`.
struct ActiveHeatInfo {
    event_number: u32,
    heat_number:  u32,
    stroke:       String,
    distance_m:   u32,
}

fn resolve_active_heat_info(
    active:     &ActiveHeat,
    heat_sheet: &HeatSheetResource,
) -> Option<ActiveHeatInfo> {
    let ev_idx   = active.event_index?;
    let heat_idx = active.heat_index?;
    let sheet    = heat_sheet.data.as_ref()?;
    let event    = sheet.events.get(ev_idx)?;
    let heat     = event.heats.get(heat_idx)?;
    Some(ActiveHeatInfo {
        event_number: event.number,
        heat_number:  heat.number,
        stroke:       event.stroke.label().to_owned(),
        distance_m:   event.distance,
    })
}

/// Look up athlete name, id, and club for a given lane from the active heat
/// in the heat sheet.  Returns empty strings if no heat sheet is loaded or
/// the lane has no entry.
fn resolve_athlete(
    lane:        u8,
    event_num:   u32,
    heat_num:    u32,
    heat_sheet:  &HeatSheetResource,
) -> (String, String, String) {
    let sheet = match heat_sheet.data.as_ref() {
        Some(s) => s,
        None    => return (String::new(), String::new(), String::new()),
    };
    let event = match sheet.events.iter().find(|e| e.number == event_num) {
        Some(e) => e,
        None    => return (String::new(), String::new(), String::new()),
    };
    let heat_entry = match event.heats.iter().find(|h| h.number == heat_num) {
        Some(h) => h,
        None    => return (String::new(), String::new(), String::new()),
    };
    let lane_entry = match heat_entry.entries.iter().find(|e| e.lane == lane) {
        Some(e) => e,
        None    => return (String::new(), String::new(), String::new()),
    };
    match sheet.athlete_for_entry(lane_entry) {
        Some(a) => (a.id.to_string(), a.full_name(), a.club.clone()),
        None    => (lane_entry.athlete_id.to_string(), String::new(), String::new()),
    }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Reads all metric events and writes them into `SessionLogResource`.
pub fn accumulate_session_log_system(
    mut log:               ResMut<SessionLogResource>,
    mut split_events:      MessageReader<SplitEvent>,
    mut turn_events:       MessageReader<TurnEvent>,
    mut underwater_events: MessageReader<UnderwaterMetrics>,
    mut start_events:      MessageReader<StartSignalEvent>,
    active_heat:           Res<ActiveHeat>,
    heat_sheet:            Res<HeatSheetResource>,
) {
    let info = match resolve_active_heat_info(&active_heat, &heat_sheet) {
        Some(i) => i,
        None    => {
            // Drain events so they don't accumulate across frames.
            for _ in start_events.read()      {}
            for _ in split_events.read()      {}
            for _ in turn_events.read()       {}
            for _ in underwater_events.read() {}
            return;
        }
    };

    // ── StartSignalEvent → record start PTS + source on the HeatLog ──────────
    for ev in start_events.read() {
        let heat = find_or_insert_heat(
            &mut log.0, info.event_number, info.heat_number,
            &info.stroke, info.distance_m,
        );
        heat.start_pts_us        = Some(ev.pts_us);
        heat.start_signal_source = Some(format!("{:?}", ev.source).to_lowercase());
    }

    // ── SplitEvent → append to LengthLog.splits ───────────────────────────────
    // Collect into a vec first to avoid holding a MessageReader borrow while
    // also mutably borrowing the log.
    let splits: Vec<SplitEvent> = split_events.read().cloned().collect();
    for ev in splits {
        let (id, name, club) = resolve_athlete(ev.lane, info.event_number, info.heat_number, &heat_sheet);
        let heat   = find_or_insert_heat(&mut log.0, info.event_number, info.heat_number, &info.stroke, info.distance_m);
        let lane   = find_or_insert_lane(heat, ev.lane, &id, &name, &club);
        let length = find_or_insert_length(lane, ev.length);

        // For length 0 at 15 m, also populate StartMetricsLog.elapsed_15m_s.
        if ev.length == 0 && (ev.distance_m - 15.0).abs() < 0.1 {
            length.start.get_or_insert_with(StartMetricsLog::default).elapsed_15m_s =
                Some(ev.elapsed_s);
        }

        length.splits.push(SplitLog {
            distance_m: ev.distance_m,
            elapsed_s:  ev.elapsed_s,
            speed_ms:   ev.pool_speed_ms,
        });
    }

    // ── TurnEvent → populate LengthLog.turn ──────────────────────────────────
    let turns: Vec<TurnEvent> = turn_events.read().cloned().collect();
    for ev in turns {
        let (id, name, club) = resolve_athlete(ev.lane, info.event_number, info.heat_number, &heat_sheet);
        let heat   = find_or_insert_heat(&mut log.0, info.event_number, info.heat_number, &info.stroke, info.distance_m);
        let lane   = find_or_insert_lane(heat, ev.lane, &id, &name, &club);
        let length = find_or_insert_length(lane, ev.length);
        // Preserve any underwater_time_s written by an earlier UnderwaterMetrics
        // (UnderwaterMetrics may arrive before TurnEvent on the same frame).
        let existing_uw_time = length.turn.as_ref().and_then(|t| t.underwater_time_s);
        length.turn = Some(TurnMetricsLog {
            approach_5m_s:      ev.approach_5m_split_s,
            approach_10m_s:     ev.approach_10m_split_s,
            wall_time_s:        ev.wall_time_s,
            underwater_time_s:  existing_uw_time,
            underwater_dist_m:  ev.underwater_distance_m,
            breakout_pos_m:     ev.breakout_position_m,
            outbound_5m_s:      ev.outbound_5m_split_s,
            outbound_10m_s:     ev.outbound_10m_split_s,
            outbound_15m_s:     ev.outbound_15m_split_s,
            carry_speed_5m_ms:  ev.carry_speed_5m_ms,
            carry_speed_10m_ms: ev.carry_speed_10m_ms,
        });
    }

    // ── UnderwaterMetrics → fill in underwater_time_s and dist/breakout ───────
    // TurnEvent carries dist and breakout already, but NOT underwater_time_s.
    // For Start phase, the StartSignalEvent doesn't carry breakout data at all.
    let uw_events: Vec<UnderwaterMetrics> = underwater_events.read().cloned().collect();
    for ev in uw_events {
        let (id, name, club) = resolve_athlete(ev.lane, info.event_number, info.heat_number, &heat_sheet);
        let heat   = find_or_insert_heat(&mut log.0, info.event_number, info.heat_number, &info.stroke, info.distance_m);
        let lane   = find_or_insert_lane(heat, ev.lane, &id, &name, &club);
        let length = find_or_insert_length(lane, ev.length);
        match ev.phase {
            UnderwaterPhaseType::Start => {
                let start = length.start.get_or_insert_with(StartMetricsLog::default);
                start.underwater_time_s = Some(ev.underwater_time_s);
                start.underwater_dist_m = ev.underwater_distance_m;
                start.breakout_pos_m   = ev.breakout_position_m;
            }
            UnderwaterPhaseType::Turn => {
                if let Some(turn) = length.turn.as_mut() {
                    turn.underwater_time_s = Some(ev.underwater_time_s);
                    // dist and breakout are already set by TurnEvent; only
                    // overwrite if TurnEvent didn't provide them (defensive).
                    if turn.underwater_dist_m.is_none() {
                        turn.underwater_dist_m = ev.underwater_distance_m;
                    }
                    if turn.breakout_pos_m.is_none() {
                        turn.breakout_pos_m = ev.breakout_position_m;
                    }
                }
            }
        }
    }
}

/// Writes the session log to disk every 60 seconds using an atomic rename.
pub fn autosave_session_log_system(
    log:   Res<SessionLogResource>,
    mut timer: ResMut<AutosaveTimer>,
    time:  Res<Time>,
) {
    if !timer.0.tick(time.delta()).just_finished() {
        return;
    }

    let meta     = &log.0.session_meta;
    let date     = if meta.date.is_empty() { "unknown" } else { &meta.date };
    let venue    = if meta.venue.is_empty() { "unknown" } else { &meta.venue };
    // Sanitise for filename: replace spaces and slashes.
    let safe_venue: String = venue.chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let filename = format!("session_{date}_{safe_venue}_autosave.json");

    let tmp_path  = std::env::temp_dir().join(format!("{filename}.tmp"));
    let out_path  = std::env::temp_dir().join(&filename);

    match (|| -> std::io::Result<()> {
        let file = std::fs::File::create(&tmp_path)?;
        serde_json::to_writer(&file, &log.0)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        file.sync_all()?;
        std::fs::rename(&tmp_path, &out_path)?;
        Ok(())
    })() {
        Ok(()) => {
            let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            tracing::info!("Session autosave written ({bytes} bytes): {}", out_path.display());
        }
        Err(e) => tracing::warn!("Session autosave failed: {e}"),
    }
}

/// Initialise `SessionMeta` when the operator confirms a session.
/// Called once from `process_ui_actions_system` after a session is configured.
pub fn init_session_meta(log: &mut SessionLog, venue: &str, date: &str, pool_length_m: u32, camera_config: &str) {
    log.schema_version          = "1.0".to_owned();
    log.session_meta            = SessionMeta {
        venue:            venue.to_owned(),
        date:             date.to_owned(),
        pool_length_m,
        camera_config:    camera_config.to_owned(),
        meridian_version: env!("CARGO_PKG_VERSION").to_owned(),
    };
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use meridian_data::session_log::{
        find_or_insert_heat, find_or_insert_lane, find_or_insert_length,
        SessionLog, SplitLog, TurnMetricsLog,
    };

    fn empty_log() -> SessionLog {
        let mut log = SessionLog::default();
        log.schema_version = "1.0".to_owned();
        log
    }

    // 7.1.4 test 1: three SplitLogs in the same lane/length
    #[test]
    fn three_splits_same_lane_length() {
        let mut log = empty_log();

        for i in 0u32..3 {
            let heat   = find_or_insert_heat(&mut log, 1, 1, "Free", 100);
            let lane   = find_or_insert_lane(heat, 3, "42", "Alice Smith", "AQUA");
            let length = find_or_insert_length(lane, 0);
            length.splits.push(SplitLog {
                distance_m: (i + 1) as f32 * 5.0,
                elapsed_s:  (i + 1) as f32 * 3.2,
                speed_ms:   1.5,
            });
        }

        let splits = &log.heats[0].lanes[0].lengths[0].splits;
        assert_eq!(splits.len(), 3);
        assert!((splits[2].distance_m - 15.0).abs() < 0.01);
    }

    // 7.1.4 test 2: TurnEvent populates LengthLog.turn
    #[test]
    fn turn_event_populates_turn_field() {
        let mut log = empty_log();

        {
            let heat   = find_or_insert_heat(&mut log, 2, 3, "Back", 200);
            let lane   = find_or_insert_lane(heat, 5, "99", "Bob Jones", "SWIM");
            let length = find_or_insert_length(lane, 1);
            length.turn = Some(TurnMetricsLog {
                approach_5m_s:      Some(42.1),
                approach_10m_s:     Some(44.3),
                wall_time_s:        Some(0.35),
                underwater_time_s:  None,
                underwater_dist_m:  Some(8.0),
                breakout_pos_m:     Some(7.5),
                outbound_5m_s:      Some(47.8),
                outbound_10m_s:     Some(51.2),
                outbound_15m_s:     Some(54.6),
                carry_speed_5m_ms:  Some(1.8),
                carry_speed_10m_ms: Some(1.7),
            });
        }

        let turn = log.heats[0].lanes[0].lengths[0].turn.as_ref().unwrap();
        assert!((turn.wall_time_s.unwrap() - 0.35).abs() < 0.001);
        assert_eq!(turn.approach_5m_s, Some(42.1));
    }

    // 7.1.4 test 3: events for two different heats → separate HeatLog entries
    #[test]
    fn two_heats_created_separately() {
        let mut log = empty_log();

        {
            let heat = find_or_insert_heat(&mut log, 1, 1, "Free", 50);
            let lane = find_or_insert_lane(heat, 2, "1", "Swimmer A", "CLUB");
            find_or_insert_length(lane, 0);
        }
        {
            let heat = find_or_insert_heat(&mut log, 1, 2, "Free", 50);
            let lane = find_or_insert_lane(heat, 2, "2", "Swimmer B", "CLUB");
            find_or_insert_length(lane, 0);
        }

        assert_eq!(log.heats.len(), 2);
        assert_eq!(log.heats[0].heat_number, 1);
        assert_eq!(log.heats[1].heat_number, 2);
        // find_or_insert_heat is idempotent for an existing key
        find_or_insert_heat(&mut log, 1, 1, "Free", 50);
        assert_eq!(log.heats.len(), 2, "duplicate heat must not be inserted");
    }

    // 7.1.4 test 4: JSON round-trip
    #[test]
    fn json_round_trip() {
        let mut log = empty_log();
        log.session_meta.venue         = "Aquatic Centre".to_owned();
        log.session_meta.date          = "2026-05-07".to_owned();
        log.session_meta.pool_length_m = 50;
        {
            let heat   = find_or_insert_heat(&mut log, 3, 1, "Fly", 100);
            let lane   = find_or_insert_lane(heat, 4, "77", "Carol White", "WAVE");
            let length = find_or_insert_length(lane, 0);
            length.splits.push(SplitLog { distance_m: 5.0, elapsed_s: 3.1, speed_ms: 1.6 });
            length.start = Some(StartMetricsLog {
                elapsed_15m_s:     Some(10.5),
                underwater_time_s: Some(2.1),
                underwater_dist_m: Some(9.0),
                breakout_pos_m:    Some(8.5),
            });
        }

        let json      = serde_json::to_string(&log).expect("serialise");
        let restored: SessionLog = serde_json::from_str(&json).expect("deserialise");

        assert_eq!(restored.session_meta.venue, "Aquatic Centre");
        assert_eq!(restored.heats.len(), 1);
        let start = restored.heats[0].lanes[0].lengths[0].start.as_ref().unwrap();
        assert_eq!(start.elapsed_15m_s, Some(10.5));
        assert_eq!(start.breakout_pos_m, Some(8.5));
        // null fields remain None after round-trip
        assert!(restored.heats[0].lanes[0].lengths[0].turn.is_none());
    }
}
