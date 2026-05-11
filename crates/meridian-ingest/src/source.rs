/// Which end of the pool a camera is mounted at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolEnd {
    A,
    B,
}

/// Describes where video frames come from.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum VideoSource {
    /// A V4L2 capture device (Linux) or similar OS video device.
    Camera { device_path: String },
    /// A local file or any path FFmpeg can open directly.
    File { path: String },
    /// An RTSP or HTTP stream URL.
    Stream { url: String },
}
