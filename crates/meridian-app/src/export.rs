//! Phase 7.6 — Export UI backing logic.
//!
//! Contains the `ExportConfig` and `ExportState` resources, the background-
//! thread export runner, and the two Bevy systems that drive it:
//!
//! - `trigger_export_system`  — spawns a thread when `UiSessionActions.trigger_export` is set.
//! - `poll_export_result_system` — checks the channel each frame and updates `ExportState`.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

use bevy::prelude::*;

use crate::session_log::SessionLogResource;
use crate::ui::UiSessionActions;

use meridian_data::export::{duckdb, excel, json, lenex_writer};
use meridian_data::session_log::SessionLog;

// ── Export format selector ────────────────────────────────────────────────────

/// Which formats to produce when the operator triggers an export.
#[derive(Clone, Copy, PartialEq)]
pub enum ExportFormat {
    All,
    Json,
    Lenex,
    Excel,
    Csv,
}

// ── Resources ─────────────────────────────────────────────────────────────────

/// Where exported files should be written.
#[derive(Resource)]
pub struct ExportConfig {
    pub output_dir: PathBuf,
}

impl Default for ExportConfig {
    fn default() -> Self {
        let base = dirs::document_dir().unwrap_or_else(|| PathBuf::from("."));
        Self { output_dir: base.join("Meridian") }
    }
}

/// Result returned by a background export job.
pub struct ExportResult {
    pub success:       bool,
    pub error:         Option<String>,
    pub files_written: Vec<PathBuf>,
    pub duration_ms:   u64,
}

/// Tracks the state of an in-flight or completed background export.
#[derive(Resource, Default)]
pub struct ExportState {
    pub in_progress:          bool,
    pub last_result:          Option<ExportResult>,
    /// Show the session-end export modal (set on auto-export at session stop).
    pub show_session_end_modal: bool,
    /// Receives the `ExportResult` from the spawned thread.
    pub rx: Mutex<Option<mpsc::Receiver<ExportResult>>>,
}

// ── File-name helpers ─────────────────────────────────────────────────────────

fn sanitise(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

// ── Export runners ────────────────────────────────────────────────────────────

/// Runs all four export writers synchronously.  Intended to be called from a
/// background thread so the Bevy main thread is never blocked.
pub fn run_all_exports(log: &SessionLog, output_dir: &Path) -> ExportResult {
    let t0    = Instant::now();
    let meta  = &log.session_meta;
    let date  = if meta.date.is_empty()  { "unknown" } else { &meta.date };
    let venue = if meta.venue.is_empty() { "unknown" } else { &meta.venue };

    if let Err(e) = std::fs::create_dir_all(output_dir) {
        return ExportResult {
            success:       false,
            error:         Some(format!("Cannot create output directory: {e}")),
            files_written: Vec::new(),
            duration_ms:   t0.elapsed().as_millis() as u64,
        };
    }

    let safe_date  = sanitise(date);
    let safe_venue = sanitise(venue);
    let mut files  = Vec::<PathBuf>::new();
    let mut errors = Vec::<String>::new();

    // ── JSON sidecar ──────────────────────────────────────────────────────
    let json_path = json::json_output_path(output_dir, date, venue);
    match json::write_json_sidecar(log, &json_path) {
        Ok(())  => files.push(json_path),
        Err(e)  => errors.push(format!("JSON: {e}")),
    }

    // ── LENEX 3.0 ─────────────────────────────────────────────────────────
    let lenex_path = output_dir.join(format!("session_{safe_date}_{safe_venue}.lef"));
    match lenex_writer::write_lenex(log, &lenex_path) {
        Ok(())  => files.push(lenex_path),
        Err(e)  => errors.push(format!("LENEX: {e}")),
    }

    // ── Excel ─────────────────────────────────────────────────────────────
    let excel_path = output_dir.join(format!("session_{safe_date}_{safe_venue}.xlsx"));
    match excel::write_excel(log, &excel_path) {
        Ok(())  => files.push(excel_path),
        Err(e)  => errors.push(format!("Excel: {e}")),
    }

    // ── DuckDB CSV ────────────────────────────────────────────────────────
    match duckdb::write_duckdb_csvs(log, output_dir) {
        Ok(()) => {
            for name in ["splits.csv", "turns.csv", "starts.csv", "session_meta.csv"] {
                files.push(output_dir.join(name));
            }
        }
        Err(e) => errors.push(format!("CSV: {e}")),
    }

    let duration_ms = t0.elapsed().as_millis() as u64;
    ExportResult {
        success:       errors.is_empty(),
        error:         if errors.is_empty() { None } else { Some(errors.join("; ")) },
        files_written: files,
        duration_ms,
    }
}

/// Runs a single format export synchronously.
fn run_single_export(log: &SessionLog, output_dir: &Path, format: ExportFormat) -> ExportResult {
    let t0    = Instant::now();
    let meta  = &log.session_meta;
    let date  = if meta.date.is_empty()  { "unknown" } else { &meta.date };
    let venue = if meta.venue.is_empty() { "unknown" } else { &meta.venue };

    if let Err(e) = std::fs::create_dir_all(output_dir) {
        return ExportResult {
            success:       false,
            error:         Some(format!("Cannot create output directory: {e}")),
            files_written: Vec::new(),
            duration_ms:   t0.elapsed().as_millis() as u64,
        };
    }

    let safe_date  = sanitise(date);
    let safe_venue = sanitise(venue);
    let mut files  = Vec::<PathBuf>::new();
    let mut errors = Vec::<String>::new();

    match format {
        ExportFormat::All => unreachable!("All handled by run_all_exports"),
        ExportFormat::Json => {
            let path = json::json_output_path(output_dir, date, venue);
            match json::write_json_sidecar(log, &path) {
                Ok(())  => files.push(path),
                Err(e)  => errors.push(format!("JSON: {e}")),
            }
        }
        ExportFormat::Lenex => {
            let path = output_dir.join(format!("session_{safe_date}_{safe_venue}.lef"));
            match lenex_writer::write_lenex(log, &path) {
                Ok(())  => files.push(path),
                Err(e)  => errors.push(format!("LENEX: {e}")),
            }
        }
        ExportFormat::Excel => {
            let path = output_dir.join(format!("session_{safe_date}_{safe_venue}.xlsx"));
            match excel::write_excel(log, &path) {
                Ok(())  => files.push(path),
                Err(e)  => errors.push(format!("Excel: {e}")),
            }
        }
        ExportFormat::Csv => {
            match duckdb::write_duckdb_csvs(log, output_dir) {
                Ok(()) => {
                    for name in ["splits.csv", "turns.csv", "starts.csv", "session_meta.csv"] {
                        files.push(output_dir.join(name));
                    }
                }
                Err(e) => errors.push(format!("CSV: {e}")),
            }
        }
    }

    let duration_ms = t0.elapsed().as_millis() as u64;
    ExportResult {
        success:       errors.is_empty(),
        error:         if errors.is_empty() { None } else { Some(errors.join("; ")) },
        files_written: files,
        duration_ms,
    }
}

// ── Bevy systems ──────────────────────────────────────────────────────────────

/// Spawns a background thread to run the requested export when
/// `UiSessionActions.trigger_export` is set.  No-ops if an export is already
/// in progress.
pub fn trigger_export_system(
    log:         Res<SessionLogResource>,
    cfg:         Res<ExportConfig>,
    mut state:   ResMut<ExportState>,
    mut actions: ResMut<UiSessionActions>,
) {
    let Some(format) = actions.trigger_export.take() else { return };
    if state.in_progress {
        tracing::warn!("Export already in progress — ignoring duplicate trigger");
        return;
    }

    let log_clone  = log.0.clone();
    let output_dir = cfg.output_dir.clone();
    let (tx, rx)   = mpsc::channel();

    state.in_progress = true;
    *state.rx.lock().unwrap() = Some(rx);
    tracing::info!("Export triggered → {}", output_dir.display());

    std::thread::spawn(move || {
        let result = if format == ExportFormat::All {
            run_all_exports(&log_clone, &output_dir)
        } else {
            run_single_export(&log_clone, &output_dir, format)
        };
        let _ = tx.send(result);
    });
}

/// Polls the export channel each frame.  When the result arrives, updates
/// `ExportState` and clears `in_progress`.
pub fn poll_export_result_system(
    mut state: ResMut<ExportState>,
) {
    if !state.in_progress { return; }

    let result = {
        let guard = state.rx.lock().unwrap();
        guard.as_ref().and_then(|rx| rx.try_recv().ok())
    };

    if let Some(r) = result {
        if r.success {
            tracing::info!(
                "Export complete in {}ms — {} file(s) written",
                r.duration_ms,
                r.files_written.len()
            );
        } else {
            tracing::warn!("Export failed: {:?}", r.error);
        }
        state.in_progress = false;
        // Dismiss the session-end modal automatically on success.
        if state.show_session_end_modal && r.success {
            state.show_session_end_modal = false;
        }
        *state.rx.lock().unwrap() = None;
        state.last_result = Some(r);
    }
}
