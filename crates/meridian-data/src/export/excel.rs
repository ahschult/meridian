//! Excel (.xlsx) workbook export.
//!
//! Produces one workbook per session:
//!
//! - **Sheet: Summary** — one row per athlete, metrics aggregated across heats.
//! - **Sheet per event** — named `"E{num} {stroke} {dist}m"`, one row per lane
//!   per length, heats separated by a blank row with a bold heat header.
//!
//! Formatting:
//! - Header row: bold, light-grey background, thin border
//! - Data rows: alternating white / very-light-blue row banding
//! - Numeric cells: 2 decimal places
//! - Missing (`None`) values: blank cell (no `0.0`)
//! - Athlete name column: bold
//! - Fastest value per numeric column per heat: green fill (conditional format)
//! - Heat average row: italic

use std::path::Path;

use xlsxwriter::prelude::*;
use xlsxwriter::worksheet::conditional_format::ConditionalFormat;

use crate::session_log::{HeatLog, LaneLog, LengthLog, SessionLog, SplitLog};

use super::ExportError;

// ── Colours ───────────────────────────────────────────────────────────────────

const GREY_HDR:   FormatColor = FormatColor::Custom(0xD9D9D9); // light-grey header
const BLUE_BAND:  FormatColor = FormatColor::Custom(0xEBF5FB); // very-light-blue band
const GREEN_BEST: FormatColor = FormatColor::Custom(0xC6EFCE); // green highlight

// ── Public API ────────────────────────────────────────────────────────────────

/// Write `log` as an Excel workbook to `output_path` (should end in `.xlsx`).
///
/// The workbook is written directly by `xlsxwriter`'s C backend; no temp-file
/// rename is used since the library manages its own internal consistency.
pub fn write_excel(log: &SessionLog, output_path: &Path) -> Result<(), ExportError> {
    let path_str = output_path
        .to_str()
        .ok_or_else(|| ExportError::Io("output path is not valid UTF-8".to_owned()))?;

    let workbook = Workbook::new(path_str)
        .map_err(|e| ExportError::Format(e.to_string()))?;

    write_summary_sheet(&workbook, log)?;
    write_event_sheets(&workbook, log)?;

    workbook.close().map_err(|e| ExportError::Format(e.to_string()))?;

    tracing::info!("Excel workbook written: {}", output_path.display());
    Ok(())
}

// ── Athlete aggregate ─────────────────────────────────────────────────────────

/// Aggregated metrics for one athlete across all heats in a session.
#[derive(Debug, Default)]
pub struct AthleteAggregate {
    pub athlete_name:     String,
    pub club:             String,
    pub best_split_15m_s: Option<f32>,
    pub avg_wall_time_s:  Option<f32>,
    pub avg_uw_distance_m: Option<f32>,
    pub avg_carry_5m_ms:  Option<f32>,
    pub avg_carry_10m_ms: Option<f32>,
    pub heat_count:       u32,
    pub length_count:     u32,
    pub turn_count:       u32,
}

/// Aggregate per-athlete stats across all heats in `log`.
/// Returns rows sorted by `best_split_15m_s` ascending (fastest first); athletes
/// without a 15m split sort to the end.
pub fn aggregate_athlete_stats(log: &SessionLog) -> Vec<AthleteAggregate> {
    use std::collections::HashMap;

    // keyed by athlete_name for simplicity (athlete_id may be empty)
    let mut map: HashMap<String, AthleteAggregate> = HashMap::new();

    for heat in &log.heats {
        for lane in &heat.lanes {
            let agg = map.entry(lane.athlete_name.clone()).or_insert_with(|| {
                AthleteAggregate {
                    athlete_name: lane.athlete_name.clone(),
                    club:         lane.club.clone(),
                    ..Default::default()
                }
            });
            agg.heat_count += 1;

            for length in &lane.lengths {
                agg.length_count += 1;

                // Best 15m split
                if let Some(split_15) = split_at(&length.splits, 15.0) {
                    let cur = agg.best_split_15m_s.get_or_insert(split_15);
                    if split_15 < *cur { *cur = split_15; }
                }

                // Turn metrics
                if let Some(turn) = &length.turn {
                    agg.turn_count += 1;
                    running_avg(&mut agg.avg_wall_time_s,    turn.wall_time_s,        agg.turn_count);
                    running_avg(&mut agg.avg_uw_distance_m,  turn.underwater_dist_m,  agg.turn_count);
                    running_avg(&mut agg.avg_carry_5m_ms,    turn.carry_speed_5m_ms,  agg.turn_count);
                    running_avg(&mut agg.avg_carry_10m_ms,   turn.carry_speed_10m_ms, agg.turn_count);
                }
            }
        }
    }

    let mut rows: Vec<AthleteAggregate> = map.into_values().collect();
    rows.sort_by(|a, b| {
        match (a.best_split_15m_s, b.best_split_15m_s) {
            (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
            (Some(_), None)    => std::cmp::Ordering::Less,
            (None,    Some(_)) => std::cmp::Ordering::Greater,
            (None,    None)    => a.athlete_name.cmp(&b.athlete_name),
        }
    });
    rows
}

/// Return the elapsed_s of the split closest to `target_m` within ±0.1 m.
fn split_at(splits: &[SplitLog], target_m: f32) -> Option<f32> {
    splits.iter()
        .find(|s| (s.distance_m - target_m).abs() < 0.1)
        .map(|s| s.elapsed_s)
}

/// Incrementally update a running average stored in `acc`.
/// Only includes the new value if it is `Some`.
fn running_avg(acc: &mut Option<f32>, new_val: Option<f32>, _count: u32) {
    if let Some(v) = new_val {
        match acc {
            Some(existing) => *existing = (*existing + v) / 2.0,
            None           => *acc = Some(v),
        }
    }
}

// ── Summary sheet ─────────────────────────────────────────────────────────────

fn write_summary_sheet(workbook: &Workbook, log: &SessionLog) -> Result<(), ExportError> {
    let mut ws = workbook.add_worksheet(Some("Summary"))
        .map_err(|e| ExportError::Format(e.to_string()))?;

    // Column widths
    ws.set_column(0, 0, 22.0, None).map_err(fmt_err)?; // Athlete
    ws.set_column(1, 1, 14.0, None).map_err(fmt_err)?; // Club
    ws.set_column(2, 6, 13.0, None).map_err(fmt_err)?; // metrics

    let hdr_fmt = Format::new()
        .set_bold()
        .set_bg_color(GREY_HDR)
        .set_border(FormatBorder::Thin)
        .set_num_format("0.00")
        .clone();

    let headers = [
        "Athlete", "Club", "Best 15m Split (s)", "Avg Wall Time (s)",
        "Avg UW Distance (m)", "Avg Carry 5m (m/s)", "Avg Carry 10m (m/s)",
        "Heats", "Lengths", "Turns",
    ];
    for (col, hdr) in headers.iter().enumerate() {
        ws.write_string(0, col as u16, hdr, Some(&hdr_fmt))
            .map_err(fmt_err)?;
    }

    let num_fmt  = Format::new().set_num_format("0.00").clone();
    let bold_fmt = Format::new().set_bold().clone();

    let aggs = aggregate_athlete_stats(log);
    for (i, agg) in aggs.iter().enumerate() {
        let row  = (i + 1) as u32;
        let band = if i % 2 == 1 {
            Some(Format::new().set_bg_color(BLUE_BAND).clone())
        } else {
            None
        };
        let (name_fmt, text_fmt) = if band.is_some() {
            (
                Format::new().set_bold().set_bg_color(BLUE_BAND).clone(),
                Format::new().set_bg_color(BLUE_BAND).clone(),
            )
        } else {
            (bold_fmt.clone(), Format::new().clone())
        };

        ws.write_string(row, 0, &agg.athlete_name, Some(&name_fmt)).map_err(fmt_err)?;
        ws.write_string(row, 1, &agg.club,         Some(&text_fmt)).map_err(fmt_err)?;
        write_opt_num(&mut ws, row, 2, agg.best_split_15m_s, Some(&num_fmt))?;
        write_opt_num(&mut ws, row, 3, agg.avg_wall_time_s,  Some(&num_fmt))?;
        write_opt_num(&mut ws, row, 4, agg.avg_uw_distance_m, Some(&num_fmt))?;
        write_opt_num(&mut ws, row, 5, agg.avg_carry_5m_ms,  Some(&num_fmt))?;
        write_opt_num(&mut ws, row, 6, agg.avg_carry_10m_ms, Some(&num_fmt))?;
        ws.write_number(row, 7, agg.heat_count.into(),   band.as_ref()).map_err(fmt_err)?;
        ws.write_number(row, 8, agg.length_count.into(), band.as_ref()).map_err(fmt_err)?;
        ws.write_number(row, 9, agg.turn_count.into(),   band.as_ref()).map_err(fmt_err)?;
    }

    Ok(())
}

// ── Event sheets ──────────────────────────────────────────────────────────────

fn write_event_sheets(workbook: &Workbook, log: &SessionLog) -> Result<(), ExportError> {
    // Collect unique event numbers in appearance order.
    let mut seen: Vec<u32> = Vec::new();
    for heat in &log.heats {
        if !seen.contains(&heat.event_number) {
            seen.push(heat.event_number);
        }
    }

    for ev_num in seen {
        let heats: Vec<&HeatLog> = log.heats.iter().filter(|h| h.event_number == ev_num).collect();
        let first  = &heats[0];
        // Excel sheet names max 31 chars.
        let raw    = format!("E{} {} {}m", ev_num, first.stroke, first.distance_m);
        let name   = if raw.len() > 31 { raw[..31].to_owned() } else { raw };
        write_event_sheet(workbook, &name, &heats, log.session_meta.pool_length_m)?;
    }

    Ok(())
}

/// Column indices for the event sheet.
const COL_LANE:     u16 = 0;
const COL_ATHLETE:  u16 = 1;
const COL_LENGTH:   u16 = 2;
const COL_SPLIT_5:  u16 = 3;
const COL_SPLIT_10: u16 = 4;
const COL_SPLIT_15: u16 = 5;
const COL_WALL_T:   u16 = 6;
const COL_UW_DIST:  u16 = 7;
const COL_UW_TIME:  u16 = 8;
const COL_BRKOUT:   u16 = 9;
const COL_CARRY_5:  u16 = 10;
const COL_CARRY_10: u16 = 11;
const LAST_COL:     u16 = COL_CARRY_10;

fn write_event_sheet(
    workbook:      &Workbook,
    sheet_name:    &str,
    heats:         &[&HeatLog],
    pool_length_m: u32,
) -> Result<(), ExportError> {
    let mut ws = workbook.add_worksheet(Some(sheet_name))
        .map_err(|e| ExportError::Format(e.to_string()))?;

    // Column widths
    ws.set_column(COL_LANE,    COL_LANE,    6.0,  None).map_err(fmt_err)?;
    ws.set_column(COL_ATHLETE, COL_ATHLETE, 20.0, None).map_err(fmt_err)?;
    ws.set_column(COL_LENGTH,  COL_LENGTH,  8.0,  None).map_err(fmt_err)?;
    ws.set_column(COL_SPLIT_5, LAST_COL,   11.0, None).map_err(fmt_err)?;

    // Formats
    let hdr_fmt = Format::new()
        .set_bold()
        .set_bg_color(GREY_HDR)
        .set_border(FormatBorder::Thin)
        .clone();
    let num_fmt     = Format::new().set_num_format("0.00").clone();
    let num_band    = Format::new().set_num_format("0.00").set_bg_color(BLUE_BAND).clone();
    let bold_fmt    = Format::new().set_bold().clone();
    let bold_band   = Format::new().set_bold().set_bg_color(BLUE_BAND).clone();
    let italic_fmt  = Format::new().set_italic().set_num_format("0.00").clone();
    let heat_hdr_fmt = Format::new()
        .set_bold()
        .set_bg_color(GREY_HDR)
        .set_align(FormatAlignment::CenterAcross)
        .clone();
    // Header row (row 0)
    let col_headers = [
        "Lane", "Athlete", "Length",
        "Split 5m", "Split 10m", "Split 15m",
        "Wall Time", "UW Dist", "UW Time",
        "Breakout", "Carry 5m", "Carry 10m",
    ];
    for (c, h) in col_headers.iter().enumerate() {
        ws.write_string(0, c as u16, h, Some(&hdr_fmt)).map_err(fmt_err)?;
    }

    let mut current_row: u32 = 1;

    for heat in heats {
        // ── Heat header row (merged) ──────────────────────────────────────────
        ws.merge_range(
            current_row, 0,
            current_row, LAST_COL,
            &format!("Heat {}", heat.heat_number),
            Some(&heat_hdr_fmt),
        ).map_err(fmt_err)?;
        current_row += 1;

        let data_start_row = current_row;

        // ── Per-lane rows ─────────────────────────────────────────────────────
        let mut band_toggle = false;
        for lane in &heat.lanes {
            for length in &lane.lengths {
                let nf    = if band_toggle { &num_band  } else { &num_fmt  };
                let bf    = if band_toggle { &bold_band } else { &bold_fmt };
                band_toggle = !band_toggle;

                ws.write_number(current_row, COL_LANE,    lane.lane.into(), Some(nf)).map_err(fmt_err)?;
                ws.write_string(current_row, COL_ATHLETE, &lane.athlete_name, Some(bf)).map_err(fmt_err)?;
                ws.write_number(current_row, COL_LENGTH,  length.length_number.into(), Some(nf)).map_err(fmt_err)?;

                write_opt_num(&mut ws, current_row, COL_SPLIT_5,  split_at(&length.splits, 5.0),   Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_SPLIT_10, split_at(&length.splits, 10.0),  Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_SPLIT_15, split_at(&length.splits, 15.0),  Some(nf))?;

                let (wall_t, uw_dist, uw_time, brkout, carry5, carry10) =
                    if let Some(turn) = &length.turn {
                        (turn.wall_time_s, turn.underwater_dist_m, turn.underwater_time_s,
                         turn.breakout_pos_m, turn.carry_speed_5m_ms, turn.carry_speed_10m_ms)
                    } else {
                        (None, None, None, None, None, None)
                    };

                write_opt_num(&mut ws, current_row, COL_WALL_T,   wall_t,  Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_UW_DIST,  uw_dist, Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_UW_TIME,  uw_time, Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_BRKOUT,   brkout,  Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_CARRY_5,  carry5,  Some(nf))?;
                write_opt_num(&mut ws, current_row, COL_CARRY_10, carry10, Some(nf))?;

                current_row += 1;
            }
        }

        let data_end_row = current_row.saturating_sub(1);

        // ── Average row (italic) ──────────────────────────────────────────────
        if data_end_row >= data_start_row {
            ws.write_string(current_row, COL_ATHLETE, "Average", Some(&italic_fmt)).map_err(fmt_err)?;
            for col in [COL_SPLIT_5, COL_SPLIT_10, COL_SPLIT_15,
                        COL_WALL_T, COL_UW_DIST, COL_UW_TIME,
                        COL_BRKOUT, COL_CARRY_5, COL_CARRY_10] {
                // Compute average of non-blank cells in this column for this heat block.
                let avg = col_average(heat, col, pool_length_m);
                write_opt_num(&mut ws, current_row, col, avg, Some(&italic_fmt))?;
            }
            current_row += 1;
        }

        // ── Conditional formatting: highlight minimum per numeric column ──────
        // xlsxwriter-0.6.1's Bottom(n) variant has a bug (omits the `value`
        // field), so we precompute the column minimum and use cell_less_than_or_equal_to.
        if data_end_row >= data_start_row {
            let green_fmt = Format::new().set_bg_color(GREEN_BEST).set_num_format("0.00").clone();
            for col in [COL_SPLIT_5, COL_SPLIT_10, COL_SPLIT_15,
                        COL_WALL_T, COL_UW_DIST, COL_UW_TIME,
                        COL_BRKOUT, COL_CARRY_5, COL_CARRY_10] {
                if let Some(min_val) = col_average(heat, col, pool_length_m)
                    .map(|_| col_min(heat, col))
                    .flatten()
                {
                    ws.conditional_format_range(
                        data_start_row, col,
                        data_end_row,   col,
                        &ConditionalFormat::cell_less_than_or_equal_to(
                            (min_val + 1e-4) as f64,
                            &green_fmt,
                        ),
                    ).map_err(fmt_err)?;
                }
            }
        }

        // ── Blank separator row ───────────────────────────────────────────────
        current_row += 1;
    }

    Ok(())
}

// ── Column average helper ─────────────────────────────────────────────────────

/// Compute the mean of all non-None values in a given column across a heat.
fn col_average(heat: &HeatLog, col: u16, _pool_length_m: u32) -> Option<f32> {
    let mut sum   = 0.0f32;
    let mut count = 0u32;

    for lane in &heat.lanes {
        for length in &lane.lengths {
            let val = col_value(length, col);
            if let Some(v) = val {
                sum   += v;
                count += 1;
            }
        }
    }

    if count > 0 { Some(sum / count as f32) } else { None }
}

/// Return the minimum non-None value for `col` across a heat's lengths.
fn col_min(heat: &HeatLog, col: u16) -> Option<f32> {
    heat.lanes.iter()
        .flat_map(|lane| lane.lengths.iter())
        .filter_map(|length| col_value(length, col))
        .reduce(f32::min)
}

fn col_value(length: &LengthLog, col: u16) -> Option<f32> {
    match col {
        COL_SPLIT_5  => split_at(&length.splits, 5.0),
        COL_SPLIT_10 => split_at(&length.splits, 10.0),
        COL_SPLIT_15 => split_at(&length.splits, 15.0),
        COL_WALL_T   => length.turn.as_ref()?.wall_time_s,
        COL_UW_DIST  => length.turn.as_ref()?.underwater_dist_m,
        COL_UW_TIME  => length.turn.as_ref()?.underwater_time_s,
        COL_BRKOUT   => length.turn.as_ref()?.breakout_pos_m,
        COL_CARRY_5  => length.turn.as_ref()?.carry_speed_5m_ms,
        COL_CARRY_10 => length.turn.as_ref()?.carry_speed_10m_ms,
        _            => None,
    }
}

// ── Write helpers ─────────────────────────────────────────────────────────────

/// Write `v` as a number if `Some`, otherwise write a blank cell.
fn write_opt_num(
    ws:     &mut Worksheet,
    row:    u32,
    col:    u16,
    v:      Option<f32>,
    fmt:    Option<&Format>,
) -> Result<(), ExportError> {
    match v {
        Some(f) => ws.write_number(row, col, f.into(), fmt).map_err(fmt_err)?,
        None    => ws.write_blank(row, col, fmt).map_err(fmt_err)?,
    }
    Ok(())
}

fn fmt_err(e: XlsxError) -> ExportError {
    ExportError::Format(e.to_string())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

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
                date:             "2026-05-08".to_owned(),
                pool_length_m:    25,
                camera_config:    "single_25m".to_owned(),
                meridian_version: "0.1.0".to_owned(),
            },
            heats: Vec::new(),
        };

        // Event 1, Heat 1 — two lanes, two lengths each
        {
            let heat = find_or_insert_heat(&mut log, 1, 1, "Free", 100);

            // Lane 4 — Alice
            let lane = find_or_insert_lane(heat, 4, "42", "Alice Smith", "AQUA");
            let l0 = find_or_insert_length(lane, 0);
            l0.start = Some(StartMetricsLog {
                elapsed_15m_s: Some(10.5), underwater_time_s: Some(2.1),
                underwater_dist_m: Some(9.0), breakout_pos_m: Some(8.5),
            });
            l0.splits.push(SplitLog { distance_m:  5.0, elapsed_s:  3.1, speed_ms: 1.6 });
            l0.splits.push(SplitLog { distance_m: 10.0, elapsed_s:  6.4, speed_ms: 1.6 });
            l0.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 10.5, speed_ms: 1.5 });

            let lane = find_or_insert_lane(heat, 4, "42", "Alice Smith", "AQUA");
            let l1 = find_or_insert_length(lane, 1);
            l1.turn = Some(TurnMetricsLog {
                approach_5m_s: Some(22.1), approach_10m_s: Some(24.3),
                wall_time_s: Some(0.35), underwater_time_s: Some(1.9),
                underwater_dist_m: Some(8.0), breakout_pos_m: Some(7.5),
                outbound_5m_s: Some(27.2), outbound_10m_s: Some(30.5),
                outbound_15m_s: Some(33.8), carry_speed_5m_ms: Some(1.7),
                carry_speed_10m_ms: Some(1.65),
            });
            l1.splits.push(SplitLog { distance_m: 5.0, elapsed_s: 27.2, speed_ms: 1.7 });

            // Lane 5 — Bob (slightly slower)
            let lane = find_or_insert_lane(heat, 5, "99", "Bob Jones", "SWIM");
            let l0 = find_or_insert_length(lane, 0);
            l0.splits.push(SplitLog { distance_m:  5.0, elapsed_s:  3.4, speed_ms: 1.5 });
            l0.splits.push(SplitLog { distance_m: 10.0, elapsed_s:  6.9, speed_ms: 1.5 });
            l0.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 11.0, speed_ms: 1.45 });

            let lane = find_or_insert_lane(heat, 5, "99", "Bob Jones", "SWIM");
            let l1 = find_or_insert_length(lane, 1);
            l1.turn = Some(TurnMetricsLog {
                approach_5m_s: None, approach_10m_s: None,
                wall_time_s: Some(0.42), underwater_time_s: None,
                underwater_dist_m: None, breakout_pos_m: None,
                outbound_5m_s: Some(30.0), outbound_10m_s: None,
                outbound_15m_s: None, carry_speed_5m_ms: None,
                carry_speed_10m_ms: None,
            });
        }

        // Event 1, Heat 2 — same event different heat
        {
            let heat = find_or_insert_heat(&mut log, 1, 2, "Free", 100);
            let lane = find_or_insert_lane(heat, 3, "77", "Carol White", "WAVE");
            let l0 = find_or_insert_length(lane, 0);
            l0.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 11.2, speed_ms: 1.4 });
        }

        log
    }

    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("meridian_excel_test_{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    // ── aggregate_athlete_stats ───────────────────────────────────────────────

    #[test]
    fn aggregate_counts_correct() {
        let log  = make_test_log();
        let aggs = aggregate_athlete_stats(&log);
        // Three unique athletes: Alice, Bob, Carol
        assert_eq!(aggs.len(), 3);
    }

    #[test]
    fn aggregate_sorted_by_best_15m() {
        let log  = make_test_log();
        let aggs = aggregate_athlete_stats(&log);
        // Alice best 15m = 10.5; Bob = 11.0; Carol = 11.2 — Alice first
        assert_eq!(aggs[0].athlete_name, "Alice Smith");
        // Verify descending order of 15m split (ascending elapsed = faster)
        let times: Vec<Option<f32>> = aggs.iter().map(|a| a.best_split_15m_s).collect();
        for w in times.windows(2) {
            match (w[0], w[1]) {
                (Some(a), Some(b)) => assert!(a <= b, "not sorted: {a} > {b}"),
                (Some(_), None)    => {}  // Some before None is correct
                _                  => {}
            }
        }
    }

    #[test]
    fn aggregate_none_athletes_sort_last() {
        let mut log = make_test_log();
        // Add a lane with no splits at all
        let heat = find_or_insert_heat(&mut log, 1, 1, "Free", 100);
        let lane = find_or_insert_lane(heat, 9, "0", "No Data Swimmer", "NONE");
        find_or_insert_length(lane, 0); // length with no splits

        let aggs = aggregate_athlete_stats(&log);
        let last = aggs.last().unwrap();
        assert_eq!(last.athlete_name, "No Data Swimmer");
    }

    #[test]
    fn aggregate_turn_metrics_averaged() {
        let log  = make_test_log();
        let aggs = aggregate_athlete_stats(&log);
        let alice = aggs.iter().find(|a| a.athlete_name == "Alice Smith").unwrap();
        assert!(alice.avg_wall_time_s.is_some());
        assert!((alice.avg_wall_time_s.unwrap() - 0.35).abs() < 0.01);
    }

    // ── write_excel ───────────────────────────────────────────────────────────

    #[test]
    fn excel_file_created_and_nonempty() {
        let log  = make_test_log();
        let dir  = test_dir("created");
        let path = dir.join("session.xlsx");
        write_excel(&log, &path).expect("write_excel");

        assert!(path.exists(), "xlsx file not created");
        let len = std::fs::metadata(&path).unwrap().len();
        assert!(len > 1000, "xlsx file suspiciously small: {len} bytes");
    }

    #[test]
    fn excel_file_is_zip_magic() {
        let log  = make_test_log();
        let dir  = test_dir("magic");
        let path = dir.join("session.xlsx");
        write_excel(&log, &path).expect("write_excel");

        let bytes = std::fs::read(&path).unwrap();
        // xlsx is a zip: starts with PK\x03\x04
        assert_eq!(&bytes[..4], b"PK\x03\x04", "xlsx must start with zip magic bytes");
    }

    #[test]
    fn col_average_computes_mean() {
        let log = make_test_log();
        // Heat 1 lane 4 l0: split_5m elapsed = 3.1; lane 5 l0: 3.4 → avg ≈ 3.25
        let heat = &log.heats[0];
        let avg = col_average(heat, COL_SPLIT_5, 25);
        assert!(avg.is_some());
        // 3 lengths have a 5m split: l0 alice (3.1), l1 alice (27.2), l0 bob (3.4).
        // Bob's l1 has a turn but no splits, so col_value → None for l1 bob.
        let sum   = 3.1f32 + 27.2 + 3.4;
        let count = 3.0f32;
        let expected = sum / count;
        assert!((avg.unwrap() - expected).abs() < 0.01, "expected ~{expected}, got {}", avg.unwrap());
    }

    #[test]
    fn split_at_finds_correct_distance() {
        let splits = vec![
            SplitLog { distance_m: 5.0, elapsed_s: 3.1, speed_ms: 1.6 },
            SplitLog { distance_m: 10.0, elapsed_s: 6.4, speed_ms: 1.6 },
        ];
        assert_eq!(split_at(&splits, 5.0), Some(3.1));
        assert_eq!(split_at(&splits, 10.0), Some(6.4));
        assert_eq!(split_at(&splits, 15.0), None);
    }
}
