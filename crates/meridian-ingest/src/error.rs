use std::fmt;

#[derive(Debug)]
pub enum IngestError {
    Ffmpeg(ffmpeg_next::Error),
    NoVideoStream,
    Io(std::io::Error),
    /// Stream source failed to open after all retries.
    StreamFailed(ffmpeg_next::Error),
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IngestError::Ffmpeg(e) => write!(f, "FFmpeg error: {e}"),
            IngestError::NoVideoStream => write!(f, "no video stream found in input"),
            IngestError::Io(e) => write!(f, "I/O error: {e}"),
            IngestError::StreamFailed(e) => {
                write!(f, "stream failed to open after retries: {e}")
            }
        }
    }
}

impl std::error::Error for IngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            IngestError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ffmpeg_next::Error> for IngestError {
    fn from(e: ffmpeg_next::Error) -> Self {
        IngestError::Ffmpeg(e)
    }
}

impl From<std::io::Error> for IngestError {
    fn from(e: std::io::Error) -> Self {
        IngestError::Io(e)
    }
}
