//! JSON sidecar export — serialises the full `SessionLog` to a pretty-printed
//! JSON file.  All `Option` fields are included (as `null` when absent).
//!
//! Output filename convention: `session_{date}_{venue}.meridian.json`

use std::path::Path;

use crate::session_log::SessionLog;

use super::ExportError;

/// Write `log` as pretty-printed JSON to `output_path`.
///
/// The file is written atomically: content is written to a `.tmp` sibling
/// first, then renamed into place so a crash mid-write never produces a
/// truncated output file.
pub fn write_json_sidecar(log: &SessionLog, output_path: &Path) -> Result<(), ExportError> {
    let tmp_path = output_path.with_extension("json.tmp");

    let file = std::fs::File::create(&tmp_path)
        .map_err(|e| ExportError::Io(format!("create {}: {e}", tmp_path.display())))?;

    serde_json::to_writer_pretty(&file, log)
        .map_err(|e| ExportError::Serialise(e.to_string()))?;

    file.sync_all()
        .map_err(|e| ExportError::Io(format!("sync {}: {e}", tmp_path.display())))?;

    std::fs::rename(&tmp_path, output_path)
        .map_err(|e| ExportError::Io(format!("rename to {}: {e}", output_path.display())))?;

    tracing::info!(
        "JSON sidecar written: {}",
        output_path.display()
    );

    Ok(())
}

/// Derive the output path from session metadata.
///
/// Returns `session_{date}_{venue}.meridian.json` inside `output_dir`, with
/// non-alphanumeric characters in venue sanitised to underscores.
pub fn json_output_path(output_dir: &Path, date: &str, venue: &str) -> std::path::PathBuf {
    let safe_date: String = date.chars()
        .map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    let safe_venue: String = venue.chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    output_dir.join(format!("session_{safe_date}_{safe_venue}.meridian.json"))
}

// ── Integration tests ─────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_log::{
        find_or_insert_heat, find_or_insert_lane, find_or_insert_length,
        SessionLog, SessionMeta, SplitLog, StartMetricsLog, TurnMetricsLog,
    };

    fn make_test_log() -> SessionLog {
        let mut log = SessionLog {
            schema_version: "1.0".to_owned(),
            session_meta: SessionMeta {
                venue:            "Aquatic Centre".to_owned(),
                date:             "2026-05-07".to_owned(),
                pool_length_m:    50,
                camera_config:    "single_25m".to_owned(),
                meridian_version: "0.1.0".to_owned(),
            },
            heats: Vec::new(),
        };

        // Heat 1, Lane 4 — three lengths with all metric types populated
        {
            let heat   = find_or_insert_heat(&mut log, 3, 1, "Fly", 100);
            let lane   = find_or_insert_lane(heat, 4, "77", "Carol White", "WAVE");

            // Length 0 — start length with StartMetricsLog
            let len0 = find_or_insert_length(lane, 0);
            len0.start = Some(StartMetricsLog {
                elapsed_15m_s:     Some(10.5),
                underwater_time_s: Some(2.1),
                underwater_dist_m: Some(9.0),
                breakout_pos_m:    Some(8.5),
            });
            len0.splits.push(SplitLog { distance_m: 5.0,  elapsed_s: 3.1, speed_ms: 1.6 });
            len0.splits.push(SplitLog { distance_m: 10.0, elapsed_s: 6.4, speed_ms: 1.6 });
            len0.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 10.5, speed_ms: 1.5 });

            // Length 1 — return length with TurnMetricsLog; some fields None
            let lane   = find_or_insert_lane(heat, 4, "77", "Carol White", "WAVE");
            let len1 = find_or_insert_length(lane, 1);
            len1.turn = Some(TurnMetricsLog {
                approach_5m_s:      Some(42.1),
                approach_10m_s:     Some(44.3),
                wall_time_s:        Some(0.35),
                underwater_time_s:  Some(1.9),
                underwater_dist_m:  Some(8.2),
                breakout_pos_m:     Some(7.8),
                outbound_5m_s:      Some(47.8),
                outbound_10m_s:     Some(51.2),
                outbound_15m_s:     Some(54.6),
                carry_speed_5m_ms:  Some(1.8),
                carry_speed_10m_ms: Some(1.7),
            });
            len1.splits.push(SplitLog { distance_m: 5.0, elapsed_s: 47.8, speed_ms: 1.8 });

            // Length 2 — turn metrics with some None fields
            let lane   = find_or_insert_lane(heat, 4, "77", "Carol White", "WAVE");
            let len2 = find_or_insert_length(lane, 2);
            len2.turn = Some(TurnMetricsLog {
                approach_5m_s:      None,   // tracking lost on approach
                approach_10m_s:     None,
                wall_time_s:        Some(0.41),
                underwater_time_s:  None,
                underwater_dist_m:  None,
                breakout_pos_m:     None,
                outbound_5m_s:      Some(98.3),
                outbound_10m_s:     None,
                outbound_15m_s:     None,
                carry_speed_5m_ms:  None,
                carry_speed_10m_ms: None,
            });
        }

        log
    }

    // 7.3.2: write to a temp file, deserialise back, assert field equality
    #[test]
    fn round_trip_field_equality() {
        let log      = make_test_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_round_trip.meridian.json");

        write_json_sidecar(&log, &out_path).expect("write should succeed");

        let bytes: Vec<u8>  = std::fs::read(&out_path).expect("read back");
        let restored: SessionLog = serde_json::from_slice(&bytes).expect("deserialise");

        // Schema + meta
        assert_eq!(restored.schema_version, "1.0");
        assert_eq!(restored.session_meta.venue, "Aquatic Centre");
        assert_eq!(restored.session_meta.pool_length_m, 50);

        // Heat structure
        assert_eq!(restored.heats.len(), 1);
        let heat = &restored.heats[0];
        assert_eq!(heat.event_number, 3);
        assert_eq!(heat.heat_number, 1);
        assert_eq!(heat.distance_m, 100);

        let lane = &heat.lanes[0];
        assert_eq!(lane.athlete_name, "Carol White");
        assert_eq!(lane.lengths.len(), 3);

        // Length 0 — start metrics
        let start = lane.lengths[0].start.as_ref().expect("start present");
        assert_eq!(start.elapsed_15m_s, Some(10.5));
        assert_eq!(start.underwater_dist_m, Some(9.0));
        assert_eq!(start.breakout_pos_m, Some(8.5));
        assert_eq!(lane.lengths[0].splits.len(), 3);
        assert!(lane.lengths[0].turn.is_none());

        // Length 1 — turn metrics all populated
        let turn1 = lane.lengths[1].turn.as_ref().expect("turn present");
        assert_eq!(turn1.wall_time_s, Some(0.35));
        assert_eq!(turn1.carry_speed_5m_ms, Some(1.8));
        assert!(lane.lengths[1].start.is_none());

        // Length 2 — None fields remain None
        let turn2 = lane.lengths[2].turn.as_ref().expect("turn present");
        assert_eq!(turn2.wall_time_s, Some(0.41));
        assert_eq!(turn2.approach_5m_s, None);
        assert_eq!(turn2.underwater_dist_m, None);
        assert_eq!(turn2.carry_speed_10m_ms, None);
    }

    // Output file must be valid UTF-8 JSON with the schema_version key at root
    #[test]
    fn schema_version_present_in_output() {
        let log      = make_test_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_schema_version.meridian.json");

        write_json_sidecar(&log, &out_path).expect("write");

        let content = std::fs::read_to_string(&out_path).expect("read");
        assert!(
            content.contains(r#""schema_version": "1.0""#),
            "schema_version must be present in JSON output"
        );
    }

    // Atomic write: tmp file must not exist after a successful write
    #[test]
    fn tmp_file_cleaned_up_on_success() {
        let log      = make_test_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_atomic.meridian.json");
        let tmp_path = out_path.with_extension("json.tmp");

        write_json_sidecar(&log, &out_path).expect("write");

        assert!(!tmp_path.exists(), ".tmp file must be gone after rename");
    }

    // json_output_path: venue with spaces becomes underscores
    #[test]
    fn output_path_sanitises_venue() {
        let dir  = Path::new("/tmp");
        let path = json_output_path(dir, "2026-05-07", "Olympic Aquatics Centre");
        let name = path.file_name().unwrap().to_str().unwrap();
        assert_eq!(name, "session_2026-05-07_Olympic_Aquatics_Centre.meridian.json");
    }
}
