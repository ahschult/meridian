use std::path::PathBuf;

use meridian_ingest::VideoSource;
use tracing::{info, warn};

// ── Domain types ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SourceKind {
    Camera,
    #[default]
    File,
    Stream,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PoolLength {
    #[default]
    TwentyFive,
    Fifty,
}

impl PoolLength {
    pub fn label(self) -> &'static str {
        match self {
            PoolLength::TwentyFive => "25 m",
            PoolLength::Fifty => "50 m",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CameraPosition {
    #[default]
    EndA,
    EndB,
}

// ── SessionConfig ─────────────────────────────────────────────────────────────

/// All operator-configurable session parameters.
///
/// Inputs for all three source kinds are stored independently so switching
/// between Camera / File / Stream and back does not lose previously entered paths.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionConfig {
    // ── Primary camera (camera A) ──────────────────────────────────────────
    pub source_kind: SourceKind,
    pub device_path: String,
    pub file_path: String,
    pub stream_url: String,
    pub pool_length: PoolLength,
    pub lane_count: u8,
    /// Which pool end camera A covers.
    pub camera_position: CameraPosition,
    // ── Secondary camera (camera B) ───────────────────────────────────────
    /// When true, a second decoder is opened for camera B (the opposite pool end).
    #[serde(default)]
    pub dual_camera_enabled: bool,
    #[serde(default)]
    pub source_kind_b: SourceKind,
    #[serde(default = "default_device_path_b")]
    pub device_path_b: String,
    #[serde(default)]
    pub file_path_b: String,
    #[serde(default)]
    pub stream_url_b: String,
    // ── Session metadata ──────────────────────────────────────────────────
    pub venue_name: String,
    pub session_date: String,
}

fn default_device_path_b() -> String {
    "/dev/video1".into()
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            source_kind: SourceKind::default(),
            device_path: "/dev/video0".into(),
            file_path: String::new(),
            stream_url: String::new(),
            pool_length: PoolLength::default(),
            lane_count: 8,
            camera_position: CameraPosition::default(),
            dual_camera_enabled: false,
            source_kind_b: SourceKind::default(),
            device_path_b: "/dev/video1".into(),
            file_path_b: String::new(),
            stream_url_b: String::new(),
            venue_name: String::new(),
            session_date: today_iso(),
        }
    }
}

impl SessionConfig {
    /// Construct the `VideoSource` for the primary camera (A).
    pub fn active_source(&self) -> VideoSource {
        match self.source_kind {
            SourceKind::Camera => VideoSource::Camera {
                device_path: self.device_path.clone(),
            },
            SourceKind::File => VideoSource::File {
                path: self.file_path.clone(),
            },
            SourceKind::Stream => VideoSource::Stream {
                url: self.stream_url.clone(),
            },
        }
    }

    /// Construct the `VideoSource` for the secondary camera (B), if enabled.
    /// Returns `None` when `dual_camera_enabled` is false.
    pub fn active_source_b(&self) -> Option<VideoSource> {
        if !self.dual_camera_enabled {
            return None;
        }
        Some(match self.source_kind_b {
            SourceKind::Camera => VideoSource::Camera {
                device_path: self.device_path_b.clone(),
            },
            SourceKind::File => VideoSource::File {
                path: self.file_path_b.clone(),
            },
            SourceKind::Stream => VideoSource::Stream {
                url: self.stream_url_b.clone(),
            },
        })
    }

    /// Pool end for camera B (always the opposite of camera A).
    pub fn pool_end_b(&self) -> meridian_ingest::PoolEnd {
        match self.camera_position {
            CameraPosition::EndA => meridian_ingest::PoolEnd::B,
            CameraPosition::EndB => meridian_ingest::PoolEnd::A,
        }
    }
}

// ── Persistence ───────────────────────────────────────────────────────────────

fn config_path() -> Option<PathBuf> {
    let mut p = dirs::config_dir()?;
    p.push("meridian");
    p.push("last_session.json");
    Some(p)
}

/// Serialise `config` to `~/.config/meridian/last_session.json`.
pub fn save_config(config: &SessionConfig) {
    let Some(path) = config_path() else {
        warn!("Cannot resolve config directory; session config not saved");
        return;
    };
    if let Some(dir) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(dir) {
            warn!("Failed to create config dir {}: {e}", dir.display());
            return;
        }
    }
    match serde_json::to_string_pretty(config) {
        Ok(json) => match std::fs::write(&path, json) {
            Ok(()) => info!("Session config saved to {}", path.display()),
            Err(e) => warn!("Failed to write session config: {e}"),
        },
        Err(e) => warn!("Failed to serialise session config: {e}"),
    }
}

/// Load `~/.config/meridian/last_session.json`, returning `None` if absent or invalid.
pub fn load_config() -> Option<SessionConfig> {
    let path = config_path()?;
    let json = std::fs::read_to_string(&path).ok()?;
    match serde_json::from_str(&json) {
        Ok(cfg) => {
            info!("Session config loaded from {}", path.display());
            Some(cfg)
        }
        Err(e) => {
            warn!("Failed to parse session config at {}: {e}", path.display());
            None
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Short display label for a `VideoSource`, used in the top bar and status bar.
pub fn source_label_string(source: &VideoSource) -> String {
    match source {
        VideoSource::Camera { device_path } => format!("camera:{device_path}"),
        VideoSource::File { path } => format!("file:{path}"),
        VideoSource::Stream { url } => format!("stream:{url}"),
    }
}

fn today_iso() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d) = days_to_ymd((secs / 86400) as u32);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Days-since-Unix-epoch → (year, month, day).
/// Algorithm: http://howardhinnant.github.io/date_algorithms.html §civil_from_days
fn days_to_ymd(z: u32) -> (u32, u32, u32) {
    let z = z + 719468;
    let era = z / 146097;
    let doe = z % 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}
