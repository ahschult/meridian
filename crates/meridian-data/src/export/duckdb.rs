//! DuckDB-compatible CSV export.
//!
//! Produces four flat CSV files that can be loaded directly with DuckDB's
//! `read_csv_auto` / `FROM 'file.csv'` syntax:
//!
//! - `session_meta.csv`  — one row per export
//! - `splits.csv`        — one row per split observation
//! - `turns.csv`         — one row per completed turn
//! - `starts.csv`        — one row per start-phase observation
//!
//! `NULL` values are written as empty fields; `read_csv_auto` infers these
//! as `NULL` correctly.  All elapsed/speed/distance fields are `f32` (written
//! as decimal strings); integer keys are `u32`/`u8`.
//!
//! The `session_id` key is derived as `"{date}_{venue}"` with non-alphanumeric
//! characters sanitised to underscores, matching `json_output_path` convention.

use std::path::Path;

use crate::session_log::SessionLog;

use super::ExportError;

// ── Public API ────────────────────────────────────────────────────────────────

/// Write all four CSV tables to `output_dir`.
///
/// Files created:
/// - `<output_dir>/session_meta.csv`
/// - `<output_dir>/splits.csv`
/// - `<output_dir>/turns.csv`
/// - `<output_dir>/starts.csv`
pub fn write_duckdb_csvs(log: &SessionLog, output_dir: &Path) -> Result<(), ExportError> {
    let session_id = make_session_id(&log.session_meta.date, &log.session_meta.venue);

    write_session_meta(log, output_dir, &session_id)?;
    write_splits(log, output_dir, &session_id)?;
    write_turns(log, output_dir, &session_id)?;
    write_starts(log, output_dir, &session_id)?;

    tracing::info!(
        "DuckDB CSVs written to: {} (session_id={session_id})",
        output_dir.display()
    );
    Ok(())
}

// ── session_id helper ─────────────────────────────────────────────────────────

fn make_session_id(date: &str, venue: &str) -> String {
    let safe: String = format!("{date}_{venue}")
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    safe
}

// ── CSV writers ───────────────────────────────────────────────────────────────

/// `session_meta.csv`
///
/// ```text
/// session_id, venue, date, pool_length_m, camera_config, meridian_version
/// ```
fn write_session_meta(
    log:        &SessionLog,
    output_dir: &Path,
    session_id: &str,
) -> Result<(), ExportError> {
    let path = output_dir.join("session_meta.csv");
    let mut w = csv_writer(&path)?;

    w.write_record(&[
        "session_id", "venue", "date", "pool_length_m", "camera_config", "meridian_version",
    ]).map_err(csv_err)?;

    let m = &log.session_meta;
    w.write_record(&[
        session_id,
        &m.venue,
        &m.date,
        &m.pool_length_m.to_string(),
        &m.camera_config,
        &m.meridian_version,
    ]).map_err(csv_err)?;

    w.flush().map_err(io_err)?;
    Ok(())
}

/// `splits.csv`
///
/// ```text
/// session_id, event_num, heat_num, lane, athlete_id, athlete_name,
/// length, distance_m, elapsed_s, speed_ms, pts_us
/// ```
///
/// `pts_us` is not stored in `SplitLog`; written as empty (NULL).
fn write_splits(
    log:        &SessionLog,
    output_dir: &Path,
    session_id: &str,
) -> Result<(), ExportError> {
    let path = output_dir.join("splits.csv");
    let mut w = csv_writer(&path)?;

    w.write_record(&[
        "session_id", "event_num", "heat_num", "lane", "athlete_id", "athlete_name",
        "length", "distance_m", "elapsed_s", "speed_ms", "pts_us",
    ]).map_err(csv_err)?;

    for heat in &log.heats {
        for lane in &heat.lanes {
            for length in &lane.lengths {
                for split in &length.splits {
                    w.write_record(&[
                        session_id,
                        &heat.event_number.to_string(),
                        &heat.heat_number.to_string(),
                        &lane.lane.to_string(),
                        &lane.athlete_id,
                        &lane.athlete_name,
                        &length.length_number.to_string(),
                        &split.distance_m.to_string(),
                        &split.elapsed_s.to_string(),
                        &split.speed_ms.to_string(),
                        "", // pts_us: not stored in SplitLog
                    ]).map_err(csv_err)?;
                }
            }
        }
    }

    w.flush().map_err(io_err)?;
    Ok(())
}

/// `turns.csv`
///
/// ```text
/// session_id, event_num, heat_num, lane, athlete_id,
/// length, wall, approach_5m_s, approach_10m_s, wall_time_s,
/// uw_distance_m, uw_time_s, breakout_pos_m,
/// outbound_5m_s, outbound_10m_s, outbound_15m_s,
/// carry_5m_ms, carry_10m_ms, pts_us
/// ```
fn write_turns(
    log:        &SessionLog,
    output_dir: &Path,
    session_id: &str,
) -> Result<(), ExportError> {
    let path = output_dir.join("turns.csv");
    let mut w = csv_writer(&path)?;

    w.write_record(&[
        "session_id", "event_num", "heat_num", "lane", "athlete_id",
        "length", "wall",
        "approach_5m_s", "approach_10m_s", "wall_time_s",
        "uw_distance_m", "uw_time_s", "breakout_pos_m",
        "outbound_5m_s", "outbound_10m_s", "outbound_15m_s",
        "carry_5m_ms", "carry_10m_ms", "pts_us",
    ]).map_err(csv_err)?;

    for heat in &log.heats {
        for lane in &heat.lanes {
            for length in &lane.lengths {
                let Some(turn) = &length.turn else { continue };
                w.write_record(&[
                    session_id,
                    &heat.event_number.to_string(),
                    &heat.heat_number.to_string(),
                    &lane.lane.to_string(),
                    &lane.athlete_id,
                    &length.length_number.to_string(),
                    &length.direction, // "to_far_wall" / "to_near_wall" identifies wall
                    &opt_f32(turn.approach_5m_s),
                    &opt_f32(turn.approach_10m_s),
                    &opt_f32(turn.wall_time_s),
                    &opt_f32(turn.underwater_dist_m),
                    &opt_f32(turn.underwater_time_s),
                    &opt_f32(turn.breakout_pos_m),
                    &opt_f32(turn.outbound_5m_s),
                    &opt_f32(turn.outbound_10m_s),
                    &opt_f32(turn.outbound_15m_s),
                    &opt_f32(turn.carry_speed_5m_ms),
                    &opt_f32(turn.carry_speed_10m_ms),
                    "", // pts_us: not stored in TurnMetricsLog
                ]).map_err(csv_err)?;
            }
        }
    }

    w.flush().map_err(io_err)?;
    Ok(())
}

/// `starts.csv`
///
/// ```text
/// session_id, event_num, heat_num, lane, athlete_id,
/// elapsed_15m_s, uw_distance_m, uw_time_s, breakout_pos_m, pts_us
/// ```
fn write_starts(
    log:        &SessionLog,
    output_dir: &Path,
    session_id: &str,
) -> Result<(), ExportError> {
    let path = output_dir.join("starts.csv");
    let mut w = csv_writer(&path)?;

    w.write_record(&[
        "session_id", "event_num", "heat_num", "lane", "athlete_id",
        "elapsed_15m_s", "uw_distance_m", "uw_time_s", "breakout_pos_m", "pts_us",
    ]).map_err(csv_err)?;

    for heat in &log.heats {
        for lane in &heat.lanes {
            for length in &lane.lengths {
                let Some(start) = &length.start else { continue };
                w.write_record(&[
                    session_id,
                    &heat.event_number.to_string(),
                    &heat.heat_number.to_string(),
                    &lane.lane.to_string(),
                    &lane.athlete_id,
                    &opt_f32(start.elapsed_15m_s),
                    &opt_f32(start.underwater_dist_m),
                    &opt_f32(start.underwater_time_s),
                    &opt_f32(start.breakout_pos_m),
                    "", // pts_us
                ]).map_err(csv_err)?;
            }
        }
    }

    w.flush().map_err(io_err)?;
    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn csv_writer(path: &Path) -> Result<csv::Writer<std::fs::File>, ExportError> {
    let file = std::fs::File::create(path)
        .map_err(|e| ExportError::Io(format!("create {}: {e}", path.display())))?;
    Ok(csv::WriterBuilder::new()
        .has_headers(false) // we write the header row manually
        .from_writer(file))
}

/// Serialise an `Option<f32>` as an empty string (DuckDB NULL) or decimal.
fn opt_f32(v: Option<f32>) -> String {
    match v {
        Some(f) => f.to_string(),
        None    => String::new(),
    }
}

fn csv_err(e: csv::Error) -> ExportError {
    ExportError::Io(e.to_string())
}

fn io_err(e: std::io::Error) -> ExportError {
    ExportError::Io(e.to_string())
}

// ── Parquet export (feature = "parquet") ──────────────────────────────────────

/// Write all four tables as Parquet files to `output_dir`.
///
/// Files created:
/// - `<output_dir>/session_meta.parquet`
/// - `<output_dir>/splits.parquet`
/// - `<output_dir>/turns.parquet`
/// - `<output_dir>/starts.parquet`
///
/// Requires the `parquet` feature: `cargo build --features parquet`.
/// Falls back to CSV (`write_duckdb_csvs`) if this feature is not enabled.
#[cfg(feature = "parquet")]
pub fn write_duckdb_parquet(log: &SessionLog, output_dir: &Path) -> Result<(), ExportError> {
    use arrow2::array::{Array, Float32Array, PrimitiveArray, Utf8Array};
    use arrow2::chunk::Chunk;
    use arrow2::datatypes::{DataType, Field, Schema};
    use arrow2::io::parquet::write::{
        row_group_iter, transverse, CompressionOptions, Encoding, FileWriter, Version, WriteOptions,
    };

    let session_id = make_session_id(&log.session_meta.date, &log.session_meta.venue);

    let opts = WriteOptions {
        write_statistics: true,
        version:          Version::V2,
        compression:      CompressionOptions::Snappy,
        data_pagesize_limit: None,
    };

    // ── session_meta ──────────────────────────────────────────────────────────
    {
        let schema = Schema::from(vec![
            Field::new("session_id",       DataType::Utf8, false),
            Field::new("venue",            DataType::Utf8, false),
            Field::new("date",             DataType::Utf8, false),
            Field::new("pool_length_m",    DataType::UInt32, false),
            Field::new("camera_config",    DataType::Utf8, false),
            Field::new("meridian_version", DataType::Utf8, false),
        ]);
        let m = &log.session_meta;
        let arrays: Vec<Box<dyn Array>> = vec![
            Box::new(Utf8Array::<i32>::from([Some(session_id.as_str())])),
            Box::new(Utf8Array::<i32>::from([Some(m.venue.as_str())])),
            Box::new(Utf8Array::<i32>::from([Some(m.date.as_str())])),
            Box::new(PrimitiveArray::<u32>::from([Some(m.pool_length_m)])),
            Box::new(Utf8Array::<i32>::from([Some(m.camera_config.as_str())])),
            Box::new(Utf8Array::<i32>::from([Some(m.meridian_version.as_str())])),
        ];
        let chunk = Chunk::new(arrays);
        write_parquet_chunk(output_dir.join("session_meta.parquet"), schema, chunk, opts)?;
    }

    // ── splits ────────────────────────────────────────────────────────────────
    {
        let schema = Schema::from(vec![
            Field::new("session_id",   DataType::Utf8,   false),
            Field::new("event_num",    DataType::UInt32, false),
            Field::new("heat_num",     DataType::UInt32, false),
            Field::new("lane",         DataType::UInt8,  false),
            Field::new("athlete_id",   DataType::Utf8,   false),
            Field::new("athlete_name", DataType::Utf8,   false),
            Field::new("length",       DataType::UInt32, false),
            Field::new("distance_m",   DataType::Float32, false),
            Field::new("elapsed_s",    DataType::Float32, false),
            Field::new("speed_ms",     DataType::Float32, false),
        ]);

        let mut col_session_id   = Vec::<Option<&str>>::new();
        let mut col_event_num    = Vec::<Option<u32>>::new();
        let mut col_heat_num     = Vec::<Option<u32>>::new();
        let mut col_lane         = Vec::<Option<u8>>::new();
        let mut col_athlete_id   = Vec::<Option<String>>::new();
        let mut col_athlete_name = Vec::<Option<String>>::new();
        let mut col_length       = Vec::<Option<u32>>::new();
        let mut col_distance_m   = Vec::<Option<f32>>::new();
        let mut col_elapsed_s    = Vec::<Option<f32>>::new();
        let mut col_speed_ms     = Vec::<Option<f32>>::new();

        for heat in &log.heats {
            for lane in &heat.lanes {
                for length in &lane.lengths {
                    for split in &length.splits {
                        col_session_id.push(Some(session_id.as_str()));
                        col_event_num.push(Some(heat.event_number));
                        col_heat_num.push(Some(heat.heat_number));
                        col_lane.push(Some(lane.lane));
                        col_athlete_id.push(Some(lane.athlete_id.clone()));
                        col_athlete_name.push(Some(lane.athlete_name.clone()));
                        col_length.push(Some(length.length_number));
                        col_distance_m.push(Some(split.distance_m));
                        col_elapsed_s.push(Some(split.elapsed_s));
                        col_speed_ms.push(Some(split.speed_ms));
                    }
                }
            }
        }

        let arrays: Vec<Box<dyn Array>> = vec![
            Box::new(Utf8Array::<i32>::from(col_session_id)),
            Box::new(PrimitiveArray::<u32>::from(col_event_num)),
            Box::new(PrimitiveArray::<u32>::from(col_heat_num)),
            Box::new(PrimitiveArray::<u8>::from(col_lane)),
            Box::new(Utf8Array::<i32>::from(col_athlete_id.iter().map(|o| o.as_deref()).collect::<Vec<_>>())),
            Box::new(Utf8Array::<i32>::from(col_athlete_name.iter().map(|o| o.as_deref()).collect::<Vec<_>>())),
            Box::new(PrimitiveArray::<u32>::from(col_length)),
            Box::new(Float32Array::from(col_distance_m)),
            Box::new(Float32Array::from(col_elapsed_s)),
            Box::new(Float32Array::from(col_speed_ms)),
        ];
        let chunk = Chunk::new(arrays);
        write_parquet_chunk(output_dir.join("splits.parquet"), schema, chunk, opts)?;
    }

    // ── turns ─────────────────────────────────────────────────────────────────
    {
        let schema = Schema::from(vec![
            Field::new("session_id",      DataType::Utf8,    false),
            Field::new("event_num",       DataType::UInt32,  false),
            Field::new("heat_num",        DataType::UInt32,  false),
            Field::new("lane",            DataType::UInt8,   false),
            Field::new("athlete_id",      DataType::Utf8,    false),
            Field::new("length",          DataType::UInt32,  false),
            Field::new("wall",            DataType::Utf8,    false),
            Field::new("approach_5m_s",   DataType::Float32, true),
            Field::new("approach_10m_s",  DataType::Float32, true),
            Field::new("wall_time_s",     DataType::Float32, true),
            Field::new("uw_distance_m",   DataType::Float32, true),
            Field::new("uw_time_s",       DataType::Float32, true),
            Field::new("breakout_pos_m",  DataType::Float32, true),
            Field::new("outbound_5m_s",   DataType::Float32, true),
            Field::new("outbound_10m_s",  DataType::Float32, true),
            Field::new("outbound_15m_s",  DataType::Float32, true),
            Field::new("carry_5m_ms",     DataType::Float32, true),
            Field::new("carry_10m_ms",    DataType::Float32, true),
        ]);

        macro_rules! turn_vecs {
            ($($name:ident),+) => {
                $(let mut $name = Vec::new();)+
            }
        }
        turn_vecs!(
            c_session_id, c_event_num, c_heat_num, c_lane, c_athlete_id, c_length, c_wall,
            c_approach_5m, c_approach_10m, c_wall_time, c_uw_dist, c_uw_time, c_breakout,
            c_out_5m, c_out_10m, c_out_15m, c_carry_5m, c_carry_10m
        );

        for heat in &log.heats {
            for lane in &heat.lanes {
                for length in &lane.lengths {
                    let Some(turn) = &length.turn else { continue };
                    c_session_id.push(Some(session_id.as_str()));
                    c_event_num.push(Some(heat.event_number));
                    c_heat_num.push(Some(heat.heat_number));
                    c_lane.push(Some(lane.lane));
                    c_athlete_id.push(Some(lane.athlete_id.as_str()));
                    c_length.push(Some(length.length_number));
                    c_wall.push(Some(length.direction.as_str()));
                    c_approach_5m.push(turn.approach_5m_s);
                    c_approach_10m.push(turn.approach_10m_s);
                    c_wall_time.push(turn.wall_time_s);
                    c_uw_dist.push(turn.underwater_dist_m);
                    c_uw_time.push(turn.underwater_time_s);
                    c_breakout.push(turn.breakout_pos_m);
                    c_out_5m.push(turn.outbound_5m_s);
                    c_out_10m.push(turn.outbound_10m_s);
                    c_out_15m.push(turn.outbound_15m_s);
                    c_carry_5m.push(turn.carry_speed_5m_ms);
                    c_carry_10m.push(turn.carry_speed_10m_ms);
                }
            }
        }

        let arrays: Vec<Box<dyn Array>> = vec![
            Box::new(Utf8Array::<i32>::from(c_session_id)),
            Box::new(PrimitiveArray::<u32>::from(c_event_num)),
            Box::new(PrimitiveArray::<u32>::from(c_heat_num)),
            Box::new(PrimitiveArray::<u8>::from(c_lane)),
            Box::new(Utf8Array::<i32>::from(c_athlete_id)),
            Box::new(PrimitiveArray::<u32>::from(c_length)),
            Box::new(Utf8Array::<i32>::from(c_wall)),
            Box::new(Float32Array::from(c_approach_5m)),
            Box::new(Float32Array::from(c_approach_10m)),
            Box::new(Float32Array::from(c_wall_time)),
            Box::new(Float32Array::from(c_uw_dist)),
            Box::new(Float32Array::from(c_uw_time)),
            Box::new(Float32Array::from(c_breakout)),
            Box::new(Float32Array::from(c_out_5m)),
            Box::new(Float32Array::from(c_out_10m)),
            Box::new(Float32Array::from(c_out_15m)),
            Box::new(Float32Array::from(c_carry_5m)),
            Box::new(Float32Array::from(c_carry_10m)),
        ];
        let chunk = Chunk::new(arrays);
        write_parquet_chunk(output_dir.join("turns.parquet"), schema, chunk, opts)?;
    }

    // ── starts ────────────────────────────────────────────────────────────────
    {
        let schema = Schema::from(vec![
            Field::new("session_id",    DataType::Utf8,    false),
            Field::new("event_num",     DataType::UInt32,  false),
            Field::new("heat_num",      DataType::UInt32,  false),
            Field::new("lane",          DataType::UInt8,   false),
            Field::new("athlete_id",    DataType::Utf8,    false),
            Field::new("elapsed_15m_s", DataType::Float32, true),
            Field::new("uw_distance_m", DataType::Float32, true),
            Field::new("uw_time_s",     DataType::Float32, true),
            Field::new("breakout_pos_m",DataType::Float32, true),
        ]);

        let mut c_session_id   = Vec::<Option<&str>>::new();
        let mut c_event_num    = Vec::<Option<u32>>::new();
        let mut c_heat_num     = Vec::<Option<u32>>::new();
        let mut c_lane         = Vec::<Option<u8>>::new();
        let mut c_athlete_id   = Vec::<Option<&str>>::new();
        let mut c_elapsed_15m  = Vec::<Option<f32>>::new();
        let mut c_uw_dist      = Vec::<Option<f32>>::new();
        let mut c_uw_time      = Vec::<Option<f32>>::new();
        let mut c_breakout     = Vec::<Option<f32>>::new();

        for heat in &log.heats {
            for lane in &heat.lanes {
                for length in &lane.lengths {
                    let Some(start) = &length.start else { continue };
                    c_session_id.push(Some(session_id.as_str()));
                    c_event_num.push(Some(heat.event_number));
                    c_heat_num.push(Some(heat.heat_number));
                    c_lane.push(Some(lane.lane));
                    c_athlete_id.push(Some(lane.athlete_id.as_str()));
                    c_elapsed_15m.push(start.elapsed_15m_s);
                    c_uw_dist.push(start.underwater_dist_m);
                    c_uw_time.push(start.underwater_time_s);
                    c_breakout.push(start.breakout_pos_m);
                }
            }
        }

        let arrays: Vec<Box<dyn Array>> = vec![
            Box::new(Utf8Array::<i32>::from(c_session_id)),
            Box::new(PrimitiveArray::<u32>::from(c_event_num)),
            Box::new(PrimitiveArray::<u32>::from(c_heat_num)),
            Box::new(PrimitiveArray::<u8>::from(c_lane)),
            Box::new(Utf8Array::<i32>::from(c_athlete_id)),
            Box::new(Float32Array::from(c_elapsed_15m)),
            Box::new(Float32Array::from(c_uw_dist)),
            Box::new(Float32Array::from(c_uw_time)),
            Box::new(Float32Array::from(c_breakout)),
        ];
        let chunk = Chunk::new(arrays);
        write_parquet_chunk(output_dir.join("starts.parquet"), schema, chunk, opts)?;
    }

    tracing::info!(
        "DuckDB Parquet files written to: {} (session_id={session_id})",
        output_dir.display()
    );
    Ok(())
}

/// Write a single Arrow `Chunk` to a Parquet file at `path`.
#[cfg(feature = "parquet")]
fn write_parquet_chunk(
    path:   std::path::PathBuf,
    schema: arrow2::datatypes::Schema,
    chunk:  arrow2::chunk::Chunk<Box<dyn arrow2::array::Array>>,
    opts:   arrow2::io::parquet::write::WriteOptions,
) -> Result<(), ExportError> {
    use arrow2::io::parquet::write::{
        row_group_iter, to_parquet_schema, transverse, Encoding, FileWriter,
    };

    let file = std::fs::File::create(&path)
        .map_err(|e| ExportError::Io(format!("create {}: {e}", path.display())))?;

    let parquet_schema = to_parquet_schema(&schema)
        .map_err(|e| ExportError::Format(e.to_string()))?;

    let encodings: Vec<Vec<Encoding>> = schema
        .fields
        .iter()
        .map(|f| transverse(&f.data_type, |_| Encoding::Plain))
        .collect();

    let row_groups = row_group_iter(
        chunk,
        encodings,
        parquet_schema.fields().to_vec(),
        opts,
    );

    let mut writer = FileWriter::try_new(file, schema, opts)
        .map_err(|e| ExportError::Format(e.to_string()))?;

    writer.write(row_groups)
        .map_err(|e| ExportError::Format(e.to_string()))?;

    writer.end(None)
        .map_err(|e| ExportError::Format(e.to_string()))?;

    Ok(())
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
                date:             "2026-05-07".to_owned(),
                pool_length_m:    25,
                camera_config:    "single_25m".to_owned(),
                meridian_version: "0.1.0".to_owned(),
            },
            heats: Vec::new(),
        };

        // Heat 1 — lane 4 with start, two lengths, one turn
        {
            let heat = find_or_insert_heat(&mut log, 1, 1, "Free", 100);
            let lane = find_or_insert_lane(heat, 4, "42", "Alice Smith", "AQUA");

            let l0 = find_or_insert_length(lane, 0);
            l0.start = Some(StartMetricsLog {
                elapsed_15m_s:     Some(10.5),
                underwater_time_s: Some(2.1),
                underwater_dist_m: Some(9.0),
                breakout_pos_m:    Some(8.5),
            });
            l0.splits.push(SplitLog { distance_m:  5.0, elapsed_s:  3.1, speed_ms: 1.6 });
            l0.splits.push(SplitLog { distance_m: 10.0, elapsed_s:  6.4, speed_ms: 1.6 });
            l0.splits.push(SplitLog { distance_m: 15.0, elapsed_s: 10.5, speed_ms: 1.5 });

            let lane = find_or_insert_lane(heat, 4, "42", "Alice Smith", "AQUA");
            let l1 = find_or_insert_length(lane, 1);
            l1.turn = Some(TurnMetricsLog {
                approach_5m_s:      Some(22.1),
                approach_10m_s:     Some(24.3),
                wall_time_s:        Some(0.35),
                underwater_time_s:  Some(1.9),
                underwater_dist_m:  Some(8.0),
                breakout_pos_m:     Some(7.5),
                outbound_5m_s:      Some(27.2),
                outbound_10m_s:     Some(30.5),
                outbound_15m_s:     Some(33.8),
                carry_speed_5m_ms:  Some(1.7),
                carry_speed_10m_ms: Some(1.65),
            });
            l1.splits.push(SplitLog { distance_m: 5.0, elapsed_s: 27.2, speed_ms: 1.7 });
        }

        // Heat 2 — lane 3 with a None-heavy turn
        {
            let heat = find_or_insert_heat(&mut log, 1, 2, "Free", 100);
            let lane = find_or_insert_lane(heat, 3, "99", "Bob Jones", "SWIM");
            let l0 = find_or_insert_length(lane, 0);
            l0.splits.push(SplitLog { distance_m: 5.0, elapsed_s: 3.4, speed_ms: 1.5 });

            let lane = find_or_insert_lane(heat, 3, "99", "Bob Jones", "SWIM");
            let l1 = find_or_insert_length(lane, 1);
            l1.turn = Some(TurnMetricsLog {
                approach_5m_s:      None,
                approach_10m_s:     None,
                wall_time_s:        Some(0.42),
                underwater_time_s:  None,
                underwater_dist_m:  None,
                breakout_pos_m:     None,
                outbound_5m_s:      Some(31.0),
                outbound_10m_s:     None,
                outbound_15m_s:     None,
                carry_speed_5m_ms:  None,
                carry_speed_10m_ms: None,
            });
        }

        log
    }

    /// Create an isolated temp subdir for a single test, avoiding cross-test
    /// file collisions when tests run in parallel.
    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("meridian_duckdb_test_{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    fn read_csv(path: &std::path::PathBuf) -> Vec<csv::StringRecord> {
        let mut rdr = csv::Reader::from_path(path).expect("open csv");
        rdr.records().map(|r| r.expect("record")).collect()
    }

    fn header(path: &std::path::PathBuf) -> csv::StringRecord {
        let mut rdr = csv::Reader::from_path(path).expect("open csv");
        rdr.headers().expect("headers").clone()
    }

    // ── session_meta ─────────────────────────────────────────────────────────

    #[test]
    fn session_meta_columns_and_values() {
        let log = make_test_log();
        let dir = test_dir("session_meta");
        write_duckdb_csvs(&log, &dir).expect("write");

        let path = dir.join("session_meta.csv");
        let hdr  = header(&path);
        assert_eq!(hdr.get(0), Some("session_id"));
        assert_eq!(hdr.get(1), Some("venue"));
        assert_eq!(hdr.get(3), Some("pool_length_m"));

        let rows = read_csv(&path);
        assert_eq!(rows.len(), 1);
        assert!(rows[0].get(0).unwrap().contains("2026-05-07"));
        assert_eq!(rows[0].get(1), Some("Aquatic Centre"));
        assert_eq!(rows[0].get(3), Some("25"));
    }

    // ── splits ───────────────────────────────────────────────────────────────

    #[test]
    fn splits_correct_row_count() {
        let log = make_test_log();
        let dir = test_dir("splits_count");
        write_duckdb_csvs(&log, &dir).expect("write");

        // Heat 1 lane 4: 3 + 1 = 4 splits; Heat 2 lane 3: 1 split → 5 total
        let rows = read_csv(&dir.join("splits.csv"));
        assert_eq!(rows.len(), 5);
    }

    #[test]
    fn splits_columns() {
        let log = make_test_log();
        let dir = test_dir("splits_cols");
        write_duckdb_csvs(&log, &dir).expect("write");

        let hdr = header(&dir.join("splits.csv"));
        assert_eq!(hdr.get(0),  Some("session_id"));
        assert_eq!(hdr.get(5),  Some("athlete_name"));
        assert_eq!(hdr.get(7),  Some("distance_m"));
        assert_eq!(hdr.get(8),  Some("elapsed_s"));
        assert_eq!(hdr.get(9),  Some("speed_ms"));
        assert_eq!(hdr.get(10), Some("pts_us"));
    }

    #[test]
    fn splits_values_correct() {
        let log = make_test_log();
        let dir = test_dir("splits_vals");
        write_duckdb_csvs(&log, &dir).expect("write");

        let rows = read_csv(&dir.join("splits.csv"));
        // First row: heat 1, lane 4, length 0, 5m split
        assert_eq!(rows[0].get(2), Some("1"));   // heat_num
        assert_eq!(rows[0].get(3), Some("4"));   // lane
        assert_eq!(rows[0].get(5), Some("Alice Smith")); // athlete_name
        assert_eq!(rows[0].get(6), Some("0"));   // length
        assert_eq!(rows[0].get(7), Some("5"));   // distance_m
        assert_eq!(rows[0].get(10), Some(""));   // pts_us is NULL (empty)
    }

    // ── turns ─────────────────────────────────────────────────────────────────

    #[test]
    fn turns_correct_row_count() {
        let log = make_test_log();
        let dir = test_dir("turns_count");
        write_duckdb_csvs(&log, &dir).expect("write");

        // One turn per heat (2 heats)
        let rows = read_csv(&dir.join("turns.csv"));
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn turns_null_fields_are_empty() {
        let log = make_test_log();
        let dir = test_dir("turns_null");
        write_duckdb_csvs(&log, &dir).expect("write");

        let rows = read_csv(&dir.join("turns.csv"));
        // Second row (Heat 2, Bob Jones) has approach_5m_s = None
        let hdr  = header(&dir.join("turns.csv"));
        let approach_5m_idx = hdr.iter().position(|h| h == "approach_5m_s").unwrap();
        assert_eq!(rows[1].get(approach_5m_idx), Some(""), "None must be empty string");
    }

    #[test]
    fn turns_populated_fields_correct() {
        let log = make_test_log();
        let dir = test_dir("turns_vals");
        write_duckdb_csvs(&log, &dir).expect("write");

        let rows = read_csv(&dir.join("turns.csv"));
        let hdr  = header(&dir.join("turns.csv"));
        let wt_idx = hdr.iter().position(|h| h == "wall_time_s").unwrap();
        // Heat 1 turn: wall_time_s = 0.35
        assert_eq!(rows[0].get(wt_idx), Some("0.35"));
        // Heat 2 turn: wall_time_s = 0.42
        assert_eq!(rows[1].get(wt_idx), Some("0.42"));
    }

    // ── starts ────────────────────────────────────────────────────────────────

    #[test]
    fn starts_correct_row_count() {
        let log = make_test_log();
        let dir = test_dir("starts_count");
        write_duckdb_csvs(&log, &dir).expect("write");

        // Only Heat 1 Lane 4 Length 0 has a StartMetricsLog
        let rows = read_csv(&dir.join("starts.csv"));
        assert_eq!(rows.len(), 1);
    }

    #[test]
    fn starts_values_correct() {
        let log = make_test_log();
        let dir = test_dir("starts_vals");
        write_duckdb_csvs(&log, &dir).expect("write");

        let rows = read_csv(&dir.join("starts.csv"));
        let hdr  = header(&dir.join("starts.csv"));
        let e15_idx  = hdr.iter().position(|h| h == "elapsed_15m_s").unwrap();
        let bp_idx   = hdr.iter().position(|h| h == "breakout_pos_m").unwrap();
        let pts_idx  = hdr.iter().position(|h| h == "pts_us").unwrap();

        assert_eq!(rows[0].get(e15_idx), Some("10.5"));
        assert_eq!(rows[0].get(bp_idx),  Some("8.5"));
        assert_eq!(rows[0].get(pts_idx), Some(""), "pts_us must be NULL");
    }

    // ── make_session_id ───────────────────────────────────────────────────────

    #[test]
    fn session_id_sanitises_spaces() {
        let id = make_session_id("2026-05-07", "Olympic Aquatics Centre");
        assert_eq!(id, "2026-05-07_Olympic_Aquatics_Centre");
    }

    #[test]
    fn session_id_preserves_hyphens() {
        let id = make_session_id("2026-05-07", "City-Pool");
        assert_eq!(id, "2026-05-07_City-Pool");
    }

    // ── parquet ───────────────────────────────────────────────────────────────

    #[cfg(feature = "parquet")]
    mod parquet_tests {
        use super::*;
        use crate::export::duckdb::write_duckdb_parquet;

        #[test]
        fn parquet_files_created() {
            let log = make_test_log();
            let dir = test_dir("parquet_created");
            write_duckdb_parquet(&log, &dir).expect("write parquet");

            for name in &["session_meta.parquet", "splits.parquet", "turns.parquet", "starts.parquet"] {
                assert!(dir.join(name).exists(), "{name} not found");
                assert!(dir.join(name).metadata().unwrap().len() > 0, "{name} is empty");
            }
        }

        #[test]
        fn parquet_files_are_valid() {
            // Read back with arrow2's parquet reader and assert row counts.
            use arrow2::io::parquet::read::{FileReader, read_metadata};

            let log = make_test_log();
            let dir = test_dir("parquet_valid");
            write_duckdb_parquet(&log, &dir).expect("write parquet");

            // splits: 5 rows (4 from heat1 lane4 + 1 from heat2 lane3)
            let splits_path = dir.join("splits.parquet");
            let mut f = std::fs::File::open(&splits_path).unwrap();
            let meta  = read_metadata(&mut f).unwrap();
            let total_rows: usize = meta.row_groups.iter().map(|rg| rg.num_rows() as usize).sum();
            assert_eq!(total_rows, 5, "splits should have 5 rows");

            // turns: 2 rows (one per heat)
            let turns_path = dir.join("turns.parquet");
            let mut f = std::fs::File::open(&turns_path).unwrap();
            let meta  = read_metadata(&mut f).unwrap();
            let total_rows: usize = meta.row_groups.iter().map(|rg| rg.num_rows() as usize).sum();
            assert_eq!(total_rows, 2, "turns should have 2 rows");

            // starts: 1 row
            let starts_path = dir.join("starts.parquet");
            let mut f = std::fs::File::open(&starts_path).unwrap();
            let meta  = read_metadata(&mut f).unwrap();
            let total_rows: usize = meta.row_groups.iter().map(|rg| rg.num_rows() as usize).sum();
            assert_eq!(total_rows, 1, "starts should have 1 row");
        }

        #[test]
        fn parquet_schema_has_correct_columns() {
            use arrow2::io::parquet::read::read_metadata;

            let log = make_test_log();
            let dir = test_dir("parquet_schema");
            write_duckdb_parquet(&log, &dir).expect("write parquet");

            let mut f = std::fs::File::open(dir.join("splits.parquet")).unwrap();
            let meta  = read_metadata(&mut f).unwrap();
            let col_names: Vec<&str> = meta.schema_descr.columns()
                .iter()
                .map(|c| c.descriptor.primitive_type.field_info.name.as_str())
                .collect();

            for expected in &["session_id", "event_num", "heat_num", "lane",
                               "athlete_id", "athlete_name", "length",
                               "distance_m", "elapsed_s", "speed_ms"] {
                assert!(col_names.contains(expected), "column {expected} missing from splits.parquet");
            }
        }
    }
}
