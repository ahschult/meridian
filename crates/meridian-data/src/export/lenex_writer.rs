//! LENEX 3.0 XML writer.
//!
//! Converts a `SessionLog` into a LENEX 3.0 XML file accepted by HyTek /
//! Splash importers.  All splits are expressed as **cumulative from start**
//! at the exact distances Meridian observed; results are marked `status="EXH"`
//! (exhibition) since Meridian timing is not the official meet-management result.
//!
//! # Cumulative distance mapping
//!
//! `SplitLog.distance_m` is the from-wall distance on the current length
//! (5 m, 10 m, or 15 m).  Cumulative distance from start:
//!
//! ```text
//! cumulative_m = length_number * pool_length_m + split.distance_m
//! ```
//!
//! `SplitLog.elapsed_s` is already cumulative from the heat start signal and
//! requires no transformation.

use std::io::{BufWriter, Write};
use std::path::Path;

use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, Event};
use quick_xml::Writer;

use crate::session_log::{LaneLog, LengthLog, SessionLog};

use super::ExportError;

// ── Public domain types ───────────────────────────────────────────────────────

/// One LENEX SPLITTIME entry: cumulative distance from start and elapsed time.
#[derive(Debug, Clone, PartialEq)]
pub struct LenexSplit {
    /// Cumulative distance from the start wall (m), rounded to nearest integer.
    pub cumulative_distance_m: u32,
    /// Elapsed time from heat start signal (s).
    pub elapsed_s: f32,
}

// ── Split computation ─────────────────────────────────────────────────────────

/// Build the list of LENEX `SPLITTIME` entries for one lane from Meridian's
/// per-length, from-wall splits.
///
/// Splits are sorted ascending by cumulative distance.  Duplicate distances
/// (should not occur in valid data) are kept — the importer can deduplicate.
pub fn compute_lenex_splits(lane: &LaneLog, pool_length_m: u32) -> Vec<LenexSplit> {
    let mut out = Vec::new();

    for length in &lane.lengths {
        let base = length.length_number * pool_length_m;
        for split in &length.splits {
            let cum = base + split.distance_m.round() as u32;
            out.push(LenexSplit {
                cumulative_distance_m: cum,
                elapsed_s: split.elapsed_s,
            });
        }
    }

    out.sort_by_key(|s| s.cumulative_distance_m);
    out
}

// ── Final time computation ────────────────────────────────────────────────────

/// Outcome of `compute_final_time_s`.
#[derive(Debug, Clone)]
pub struct FinalTime {
    /// Estimated final time in seconds.
    pub elapsed_s: f32,
    /// `true` when the finish-wall contact was not directly observed and the
    /// time was extrapolated from the last known split.
    pub approximate: bool,
}

/// Compute the swimmer's final time for `lane_log`.
///
/// Returns `None` if the lane has no length data or no splits at all.
///
/// Strategy:
/// 1. If the last length has any splits, extrapolate from the last split's
///    elapsed time and speed to the finish wall.
/// 2. If the last length has no splits (tracking lost entirely on final
///    length), fall back to the last known elapsed time from any prior length.
pub fn compute_final_time_s(lane: &LaneLog, pool_length_m: u32) -> Option<FinalTime> {
    if lane.lengths.is_empty() {
        return None;
    }

    // Walk lengths in order; keep track of the last split we saw.
    let mut last_split_elapsed:  f32 = 0.0;
    let mut last_split_speed:    f32 = 1.5; // fallback average speed
    let mut last_split_dist_from_wall: f32 = 0.0;
    let mut found_any_split = false;

    for length in &lane.lengths {
        for split in &length.splits {
            last_split_elapsed       = split.elapsed_s;
            last_split_speed         = split.speed_ms.max(0.1); // guard /0
            last_split_dist_from_wall = split.distance_m;
            found_any_split          = true;
        }
    }

    if !found_any_split {
        return None;
    }

    // Distance remaining from last split to the finish wall.
    let remaining_m   = pool_length_m as f32 - last_split_dist_from_wall;
    let extra_time_s  = if remaining_m > 0.0 { remaining_m / last_split_speed } else { 0.0 };
    let final_time_s  = last_split_elapsed + extra_time_s;

    Some(FinalTime {
        elapsed_s:   final_time_s,
        // Only exact if the last split was right at the wall (distance ≈ pool_length_m).
        approximate: (pool_length_m as f32 - last_split_dist_from_wall).abs() > 0.5,
    })
}

// ── Swim time formatting ──────────────────────────────────────────────────────

/// Format `seconds` as a LENEX swim time string.
///
/// - `< 60 s`:  `"SS.ss"`  (e.g. `"52.50"`)
/// - `≥ 60 s`:  `"M:SS.ss"` (e.g. `"1:32.50"`)
///
/// Hundredths are rounded (not truncated).
pub fn format_swim_time(seconds: f32) -> String {
    let total_hundredths = (seconds * 100.0).round() as u32;
    let hundredths = total_hundredths % 100;
    let total_secs = total_hundredths / 100;
    let secs       = total_secs % 60;
    let mins       = total_secs / 60;

    if mins > 0 {
        format!("{mins}:{secs:02}.{hundredths:02}")
    } else {
        format!("{secs}.{hundredths:02}")
    }
}

// ── XML writer ────────────────────────────────────────────────────────────────

/// Write `log` as a LENEX 3.0 XML file to `output_path`.
///
/// Uses an atomic rename: writes to `<path>.tmp` first, then renames.
pub fn write_lenex(log: &SessionLog, output_path: &Path) -> Result<(), ExportError> {
    let tmp_path = output_path.with_extension("xml.tmp");

    {
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| ExportError::Io(format!("create {}: {e}", tmp_path.display())))?;
        let buf  = BufWriter::new(file);
        let mut w = Writer::new_with_indent(buf, b' ', 2);

        write_document(&mut w, log)
            .map_err(|e| ExportError::Format(e.to_string()))?;

        // Flush the BufWriter.
        w.into_inner()
            .flush()
            .map_err(|e| ExportError::Io(format!("flush: {e}")))?;
    }

    std::fs::rename(&tmp_path, output_path)
        .map_err(|e| ExportError::Io(format!("rename to {}: {e}", output_path.display())))?;

    tracing::info!("LENEX 3.0 written: {}", output_path.display());
    Ok(())
}

// ── Internal XML helpers ──────────────────────────────────────────────────────

fn write_document<W: std::io::Write>(
    w:   &mut Writer<W>,
    log: &SessionLog,
) -> Result<(), quick_xml::Error> {
    w.write_event(Event::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))?;

    // <LENEX version="3.0">
    let mut root = BytesStart::new("LENEX");
    root.push_attribute(("version", "3.0"));
    w.write_event(Event::Start(root))?;

    // <MEETS><MEET ...>
    w.write_event(Event::Start(BytesStart::new("MEETS")))?;

    let mut meet = BytesStart::new("MEET");
    meet.push_attribute(("name", log.session_meta.venue.as_str()));
    meet.push_attribute(("city", ""));
    meet.push_attribute(("nation", ""));
    let course = if log.session_meta.pool_length_m == 25 { "SCM" } else { "LCM" };
    meet.push_attribute(("course", course));
    w.write_event(Event::Start(meet))?;

    write_sessions(w, log)?;

    w.write_event(Event::End(BytesEnd::new("MEET")))?;
    w.write_event(Event::End(BytesEnd::new("MEETS")))?;
    w.write_event(Event::End(BytesEnd::new("LENEX")))?;

    Ok(())
}

fn write_sessions<W: std::io::Write>(
    w:   &mut Writer<W>,
    log: &SessionLog,
) -> Result<(), quick_xml::Error> {
    w.write_event(Event::Start(BytesStart::new("SESSIONS")))?;

    let mut session = BytesStart::new("SESSION");
    session.push_attribute(("number", "1"));
    session.push_attribute(("date", log.session_meta.date.as_str()));
    w.write_event(Event::Start(session))?;

    write_events(w, log)?;

    w.write_event(Event::End(BytesEnd::new("SESSION")))?;
    w.write_event(Event::End(BytesEnd::new("SESSIONS")))?;

    Ok(())
}

/// Group `HeatLog`s by event number and write one `<EVENT>` per group.
fn write_events<W: std::io::Write>(
    w:   &mut Writer<W>,
    log: &SessionLog,
) -> Result<(), quick_xml::Error> {
    if log.heats.is_empty() {
        return Ok(());
    }

    w.write_event(Event::Start(BytesStart::new("EVENTS")))?;

    // Collect unique event numbers in order of first appearance.
    let mut seen_events: Vec<u32> = Vec::new();
    for heat in &log.heats {
        if !seen_events.contains(&heat.event_number) {
            seen_events.push(heat.event_number);
        }
    }

    for ev_num in seen_events {
        let heats: Vec<_> = log.heats.iter().filter(|h| h.event_number == ev_num).collect();
        let first = &heats[0];

        let mut event = BytesStart::new("EVENT");
        event.push_attribute(("number", ev_num.to_string().as_str()));
        event.push_attribute(("prename", ""));
        event.push_attribute(("gender", "X")); // gender not stored in HeatLog
        w.write_event(Event::Start(event))?;

        // <SWIMSTYLE distance="..." stroke="..."/>
        let mut style = BytesStart::new("SWIMSTYLE");
        style.push_attribute(("distance", first.distance_m.to_string().as_str()));
        style.push_attribute(("stroke", stroke_code(&first.stroke)));
        style.push_attribute(("relaycount", "1"));
        w.write_event(Event::Empty(style))?;

        w.write_event(Event::Start(BytesStart::new("HEATS")))?;

        for heat_log in &heats {
            let mut heat = BytesStart::new("HEAT");
            heat.push_attribute(("number", heat_log.heat_number.to_string().as_str()));
            w.write_event(Event::Start(heat))?;

            w.write_event(Event::Start(BytesStart::new("ENTRIES")))?;

            for lane_log in &heat_log.lanes {
                write_entry(w, lane_log, log.session_meta.pool_length_m)?;
            }

            w.write_event(Event::End(BytesEnd::new("ENTRIES")))?;
            w.write_event(Event::End(BytesEnd::new("HEAT")))?;
        }

        w.write_event(Event::End(BytesEnd::new("HEATS")))?;
        w.write_event(Event::End(BytesEnd::new("EVENT")))?;
    }

    w.write_event(Event::End(BytesEnd::new("EVENTS")))?;

    Ok(())
}

fn write_entry<W: std::io::Write>(
    w:            &mut Writer<W>,
    lane:         &LaneLog,
    pool_length_m: u32,
) -> Result<(), quick_xml::Error> {
    let mut entry = BytesStart::new("ENTRY");
    entry.push_attribute(("lane", lane.lane.to_string().as_str()));
    entry.push_attribute(("athleteid", lane.athlete_id.as_str()));
    entry.push_attribute(("entrytime", ""));
    w.write_event(Event::Start(entry))?;

    // <SPLITS>
    let splits = compute_lenex_splits(lane, pool_length_m);
    if !splits.is_empty() {
        w.write_event(Event::Start(BytesStart::new("SPLITS")))?;
        for split in &splits {
            let mut st = BytesStart::new("SPLITTIME");
            st.push_attribute(("distance", split.cumulative_distance_m.to_string().as_str()));
            st.push_attribute(("swimtime", format_swim_time(split.elapsed_s).as_str()));
            w.write_event(Event::Empty(st))?;
        }
        w.write_event(Event::End(BytesEnd::new("SPLITS")))?;
    }

    // <RESULT swimtime="..." status="EXH"/>
    let final_time = compute_final_time_s(lane, pool_length_m);
    let swimtime = final_time
        .as_ref()
        .map(|ft| format_swim_time(ft.elapsed_s))
        .unwrap_or_default();
    let mut result = BytesStart::new("RESULT");
    result.push_attribute(("swimtime", swimtime.as_str()));
    result.push_attribute(("status", "EXH"));
    if final_time.as_ref().is_some_and(|ft| ft.approximate) {
        result.push_attribute(("approx", "true"));
    }
    w.write_event(Event::Empty(result))?;

    w.write_event(Event::End(BytesEnd::new("ENTRY")))?;

    Ok(())
}

// ── Mapping helpers ───────────────────────────────────────────────────────────

/// Map Meridian's stroke label to a LENEX 3.0 stroke code.
fn stroke_code(label: &str) -> &'static str {
    match label.to_uppercase().as_str() {
        "FREE" | "FREESTYLE" => "FREE",
        "BACK" | "BACKSTROKE" => "BACK",
        "BREAST" | "BREASTSTROKE" => "BREAST",
        "FLY" | "BUTTERFLY" => "FLY",
        "IM" | "MEDLEY" => "MEDLEY",
        _ => "FREE",
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_log::{
        find_or_insert_heat, find_or_insert_lane, find_or_insert_length,
        SessionLog, SessionMeta, SplitLog,
    };

    // ── Helper to build a realistic 100m / 25m pool log ──────────────────────

    fn make_100m_log() -> (SessionLog, LaneLog) {
        let mut log = SessionLog {
            schema_version: "1.0".to_owned(),
            session_meta: SessionMeta {
                venue:            "Test Pool".to_owned(),
                date:             "2026-05-07".to_owned(),
                pool_length_m:    25,
                camera_config:    "single_25m".to_owned(),
                meridian_version: "0.1.0".to_owned(),
            },
            heats: Vec::new(),
        };

        // 100m freestyle in 25m pool = 4 lengths (0, 1, 2, 3)
        let heat = find_or_insert_heat(&mut log, 1, 1, "Free", 100);
        let lane = find_or_insert_lane(heat, 4, "1", "Alice", "CLUB");

        // Length 0: splits at 5, 10, 15 m from near wall
        let l0 = find_or_insert_length(lane, 0);
        l0.splits.push(SplitLog { distance_m:  5.0, elapsed_s:  3.1, speed_ms: 1.6 });
        l0.splits.push(SplitLog { distance_m: 10.0, elapsed_s:  6.4, speed_ms: 1.6 });
        l0.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 10.5, speed_ms: 1.5 });

        // Length 1: splits at 5, 10, 15 m from far wall → cumulative 30, 35, 40
        let lane = find_or_insert_lane(heat, 4, "1", "Alice", "CLUB");
        let l1 = find_or_insert_length(lane, 1);
        l1.splits.push(SplitLog { distance_m:  5.0, elapsed_s: 30.2, speed_ms: 1.55 });
        l1.splits.push(SplitLog { distance_m: 10.0, elapsed_s: 33.5, speed_ms: 1.55 });
        l1.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 37.1, speed_ms: 1.50 });

        // Length 2: cumulative 55, 60, 65
        let lane = find_or_insert_lane(heat, 4, "1", "Alice", "CLUB");
        let l2 = find_or_insert_length(lane, 2);
        l2.splits.push(SplitLog { distance_m:  5.0, elapsed_s: 55.3, speed_ms: 1.52 });
        l2.splits.push(SplitLog { distance_m: 10.0, elapsed_s: 58.7, speed_ms: 1.52 });
        l2.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 62.4, speed_ms: 1.48 });

        // Length 3: cumulative 80, 85, 90
        let lane = find_or_insert_lane(heat, 4, "1", "Alice", "CLUB");
        let l3 = find_or_insert_length(lane, 3);
        l3.splits.push(SplitLog { distance_m:  5.0, elapsed_s: 80.1, speed_ms: 1.50 });
        l3.splits.push(SplitLog { distance_m: 10.0, elapsed_s: 83.8, speed_ms: 1.50 });
        l3.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 87.6, speed_ms: 1.48 });

        let lane_log = log.heats[0].lanes[0].clone();
        (log, lane_log)
    }

    // ── compute_lenex_splits ─────────────────────────────────────────────────

    #[test]
    fn splits_cumulative_distances_correct() {
        let (_, lane) = make_100m_log();
        let splits = compute_lenex_splits(&lane, 25);

        // 4 lengths × 3 splits = 12 entries
        assert_eq!(splits.len(), 12);

        // Length 0: 5, 10, 15
        assert_eq!(splits[0].cumulative_distance_m,  5);
        assert_eq!(splits[1].cumulative_distance_m, 10);
        assert_eq!(splits[2].cumulative_distance_m, 15);

        // Length 1: 25+5=30, 25+10=35, 25+15=40
        assert_eq!(splits[3].cumulative_distance_m, 30);
        assert_eq!(splits[4].cumulative_distance_m, 35);
        assert_eq!(splits[5].cumulative_distance_m, 40);

        // Length 2: 50+5=55, 50+10=60, 50+15=65
        assert_eq!(splits[6].cumulative_distance_m,  55);
        assert_eq!(splits[7].cumulative_distance_m,  60);
        assert_eq!(splits[8].cumulative_distance_m,  65);

        // Length 3: 75+5=80, 75+10=85, 75+15=90
        assert_eq!(splits[9].cumulative_distance_m,  80);
        assert_eq!(splits[10].cumulative_distance_m, 85);
        assert_eq!(splits[11].cumulative_distance_m, 90);
    }

    #[test]
    fn splits_elapsed_times_preserved() {
        let (_, lane) = make_100m_log();
        let splits = compute_lenex_splits(&lane, 25);
        assert!((splits[0].elapsed_s  -  3.1).abs() < 0.001);
        assert!((splits[3].elapsed_s  - 30.2).abs() < 0.001);
        assert!((splits[11].elapsed_s - 87.6).abs() < 0.001);
    }

    #[test]
    fn splits_empty_lane_returns_empty() {
        let lane = crate::session_log::LaneLog {
            lane:         1,
            athlete_id:   "0".to_owned(),
            athlete_name: String::new(),
            club:         String::new(),
            lengths:      Vec::new(),
        };
        assert!(compute_lenex_splits(&lane, 25).is_empty());
    }

    // ── compute_final_time_s ─────────────────────────────────────────────────

    #[test]
    fn final_time_extrapolated_from_last_split() {
        let (_, lane) = make_100m_log();
        let ft = compute_final_time_s(&lane, 25).expect("should produce a time");
        // Last split at 15 m from near wall on length 3 (elapsed 87.6, speed 1.48).
        // Remaining = 25 - 15 = 10 m; extra = 10/1.48 ≈ 6.76 s → ~94.36 s
        assert!(ft.approximate, "15m split is not at the wall, must be approximate");
        let expected = 87.6 + 10.0 / 1.48;
        assert!((ft.elapsed_s - expected).abs() < 0.05, "got {}", ft.elapsed_s);
    }

    #[test]
    fn final_time_none_for_empty_lane() {
        let lane = crate::session_log::LaneLog {
            lane:         1,
            athlete_id:   "0".to_owned(),
            athlete_name: String::new(),
            club:         String::new(),
            lengths:      Vec::new(),
        };
        assert!(compute_final_time_s(&lane, 25).is_none());
    }

    // ── format_swim_time ─────────────────────────────────────────────────────

    #[test]
    fn format_sub_60s() {
        assert_eq!(format_swim_time(52.50), "52.50");
        assert_eq!(format_swim_time(9.01),  "9.01");
    }

    #[test]
    fn format_over_60s() {
        assert_eq!(format_swim_time(112.50), "1:52.50");
        assert_eq!(format_swim_time(140.50), "2:20.50");
    }

    #[test]
    fn format_exact_minute() {
        assert_eq!(format_swim_time(60.0), "1:00.00");
    }

    #[test]
    fn format_rounding_hundredths() {
        // 52.505 rounds up to 52.51
        assert_eq!(format_swim_time(52.505), "52.51");
    }

    // ── write_lenex XML structure ────────────────────────────────────────────

    #[test]
    fn xml_contains_required_elements() {
        let (log, _) = make_100m_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_lenex.xml");

        write_lenex(&log, &out_path).expect("write");

        let xml = std::fs::read_to_string(&out_path).expect("read");

        assert!(xml.contains(r#"version="3.0""#),       "LENEX version attribute");
        assert!(xml.contains("<MEETS>"),                  "MEETS element");
        assert!(xml.contains("<MEET"),                    "MEET element");
        assert!(xml.contains("Test Pool"),                "venue in MEET");
        assert!(xml.contains("<SESSIONS>"),               "SESSIONS element");
        assert!(xml.contains("<EVENTS>"),                 "EVENTS element");
        assert!(xml.contains(r#"number="1""#),            "event number");
        assert!(xml.contains("<HEATS>"),                  "HEATS element");
        assert!(xml.contains("<HEAT"),                    "HEAT element");
        assert!(xml.contains("<ENTRIES>"),                "ENTRIES element");
        assert!(xml.contains("<ENTRY"),                   "ENTRY element");
        assert!(xml.contains("<SPLITS>"),                 "SPLITS element");
        assert!(xml.contains("<SPLITTIME"),               "SPLITTIME element");
        assert!(xml.contains("<RESULT"),                  "RESULT element");
        assert!(xml.contains(r#"status="EXH""#),         "EXH status");
    }

    #[test]
    fn xml_splits_have_correct_cumulative_distances() {
        let (log, _) = make_100m_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_lenex_splits.xml");

        write_lenex(&log, &out_path).expect("write");
        let xml = std::fs::read_to_string(&out_path).expect("read");

        // Check a selection of cumulative distances appear in the XML.
        for dist in [5u32, 10, 15, 30, 35, 40, 55, 60, 80, 85, 90] {
            assert!(
                xml.contains(&format!(r#"distance="{dist}""#)),
                "cumulative distance {dist} not found in XML"
            );
        }
    }

    #[test]
    fn xml_is_well_formed() {
        // Parse the output with the LENEX reader we already have to confirm it
        // is at least structurally valid XML.
        let (log, _) = make_100m_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_lenex_wf.xml");

        write_lenex(&log, &out_path).expect("write");
        let xml = std::fs::read_to_string(&out_path).expect("read");

        // quick-xml reader: scan all events; any error ⇒ malformed XML
        let mut reader = quick_xml::Reader::from_str(&xml);
        reader.config_mut().trim_text(true);
        loop {
            match reader.read_event().expect("XML parse error") {
                quick_xml::events::Event::Eof => break,
                _ => {}
            }
        }
    }

    #[test]
    fn tmp_file_cleaned_up() {
        let (log, _) = make_100m_log();
        let dir      = std::env::temp_dir();
        let out_path = dir.join("meridian_test_lenex_atomic.xml");
        let tmp_path = out_path.with_extension("xml.tmp");

        write_lenex(&log, &out_path).expect("write");
        assert!(!tmp_path.exists(), ".tmp file must be gone after rename");
    }
}
