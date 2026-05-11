use meridian_ingest::VideoSource;

/// Command-line launch configuration parsed from `std::env::args()`.
pub struct LaunchArgs {
    /// Explicit source override from `--source`.  `None` means "use persisted
    /// config (or default if none)".
    pub source: Option<VideoSource>,
}

impl LaunchArgs {
    /// Parse from process arguments.
    ///
    /// Usage:
    /// ```text
    /// meridian-app --source file <path>
    /// meridian-app --source camera <device_path>
    /// meridian-app --source stream <url>
    /// ```
    ///
    /// If `--source` is omitted, the persisted session config is used at startup.
    pub fn parse() -> Self {
        let args: Vec<String> = std::env::args().collect();
        LaunchArgs { source: parse_source(&args) }
    }
}

fn parse_source(args: &[String]) -> Option<VideoSource> {
    let mut iter = args.iter().peekable();
    while let Some(arg) = iter.next() {
        if arg == "--source" {
            let kind = iter.next()?;
            let value = iter.next()?;
            return Some(match kind.as_str() {
                "file" => VideoSource::File {
                    path: value.clone(),
                },
                "camera" => VideoSource::Camera {
                    device_path: value.clone(),
                },
                "stream" => VideoSource::Stream {
                    url: value.clone(),
                },
                other => {
                    eprintln!("Unknown source kind '{other}'; expected file|camera|stream");
                    return None;
                }
            });
        }
    }
    None
}
