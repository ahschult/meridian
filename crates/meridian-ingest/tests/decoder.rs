use std::time::{Duration, Instant};

use meridian_ingest::{VideoDecoder, VideoSource};

const FIXTURE: &str = "tests/fixtures/test.mp4";

/// Guard that skips the test if the fixture file is absent.
/// Returns the path string if present, otherwise prints a message and returns None.
fn require_fixture() -> Option<String> {
    if std::path::Path::new(FIXTURE).exists() {
        Some(FIXTURE.to_string())
    } else {
        eprintln!(
            "SKIP: fixture not found at {FIXTURE}. \
             Generate with: ffmpeg -f lavfi -i testsrc2=size=640x360:rate=30 \
             -t 5 -c:v libx264 -pix_fmt yuv420p {FIXTURE}"
        );
        None
    }
}

/// Opening a short file should deliver ≥100 frames within 10 seconds,
/// with monotonically non-decreasing PTS and correct data lengths.
#[test]
fn test_file_decoder_delivers_frames() {
    let Some(path) = require_fixture() else { return };

    let decoder =
        VideoDecoder::open(VideoSource::File { path }).expect("failed to open test fixture");

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut frames = Vec::new();

    while Instant::now() < deadline {
        if let Some(frame) = decoder.try_recv_frame() {
            frames.push(frame);
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    assert!(
        frames.len() >= 100,
        "expected ≥100 frames, got {}",
        frames.len()
    );

    // PTS values must be monotonically non-decreasing.
    for window in frames.windows(2) {
        assert!(
            window[1].pts_us >= window[0].pts_us,
            "PTS went backwards: {} → {}",
            window[0].pts_us,
            window[1].pts_us
        );
    }

    // Data length must match width × height × 4.
    for frame in &frames {
        let expected = (frame.width * frame.height * 4) as usize;
        assert_eq!(
            frame.data.len(),
            expected,
            "frame data length mismatch: {} (expected {})",
            frame.data.len(),
            expected
        );
    }
}

/// Sequence numbers on delivered frames must be strictly increasing.
#[test]
fn test_file_decoder_seq_monotonic() {
    let Some(path) = require_fixture() else { return };

    let decoder =
        VideoDecoder::open(VideoSource::File { path }).expect("failed to open test fixture");

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut last_seq: Option<u64> = None;

    while Instant::now() < deadline {
        if let Some(frame) = decoder.try_recv_frame() {
            if let Some(prev) = last_seq {
                assert!(
                    frame.seq > prev,
                    "seq must be strictly increasing: {prev} → {}",
                    frame.seq
                );
            }
            last_seq = Some(frame.seq);
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    assert!(last_seq.is_some(), "no frames received");
}

/// Dropping the decoder while the thread is running must not deadlock.
/// The drop must complete within 1 second.
#[test]
fn test_decoder_drop_no_deadlock() {
    let Some(path) = require_fixture() else { return };

    let decoder =
        VideoDecoder::open(VideoSource::File { path }).expect("failed to open test fixture");

    // Let the decode thread get started and produce a few frames.
    std::thread::sleep(Duration::from_millis(100));

    let drop_start = Instant::now();
    drop(decoder);
    let elapsed = drop_start.elapsed();

    assert!(
        elapsed < Duration::from_secs(1),
        "drop took too long: {elapsed:?}"
    );
}
