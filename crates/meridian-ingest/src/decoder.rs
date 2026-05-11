use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use ffmpeg_next as ffmpeg;
use ffmpeg::media::Type;
use ffmpeg::software::scaling::Flags;
use tracing::{debug, warn};

use crate::{IngestError, PoolEnd, VideoSource};

// ── Public types ────────────────────────────────────────────────────────────

/// A single decoded video frame in packed RGBA format.
pub struct DecodedFrame {
    /// Raw RGBA bytes, row-major, no stride padding.
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Presentation timestamp in microseconds (from stream time_base).
    pub pts_us: i64,
    /// Monotonically increasing frame sequence number (per-decoder).
    pub seq: u64,
    /// Which decoder produced this frame (0 = camera A, 1 = camera B).
    pub camera_id: u8,
    /// Which pool end this camera covers.
    pub pool_end: PoolEnd,
}

// DecodedFrame contains only owned data — safe to send across threads.
// SAFETY: Vec<u8> and primitive integers are Send.
unsafe impl Send for DecodedFrame {}

// ── VideoDecoder ─────────────────────────────────────────────────────────────

/// Spawns a background FFmpeg decode thread and delivers decoded RGBA frames
/// via a bounded channel.  All public methods are non-blocking and safe to
/// call from any thread, including the Bevy main thread.
pub struct VideoDecoder {
    thread_handle: Mutex<Option<thread::JoinHandle<()>>>,
    shutdown_tx: Sender<()>,
    frame_rx: Receiver<DecodedFrame>,
    /// FPS measured by the decode thread, stored as f32 bits.
    decode_fps_bits: Arc<AtomicU32>,
    pub camera_id: u8,
    pub pool_end: PoolEnd,
}

// Mutex<Option<JoinHandle>> is Send+Sync when JoinHandle: Send.
// Sender/Receiver<T> where T: Send are Send+Sync.
// Arc<AtomicU32> is Send+Sync.
// Therefore VideoDecoder is Send+Sync.
unsafe impl Send for VideoDecoder {}
unsafe impl Sync for VideoDecoder {}

impl VideoDecoder {
    /// Open a video source and start the background decode thread.
    ///
    /// `camera_id` and `pool_end` are embedded in every `DecodedFrame` emitted
    /// by this decoder so consumers can identify which camera produced a frame.
    /// Use `camera_id = 0` / `PoolEnd::A` for the primary camera and
    /// `camera_id = 1` / `PoolEnd::B` for the secondary camera.
    ///
    /// Returns `Err` immediately if the source cannot be opened.
    /// For `VideoSource::Stream`, retries up to 5 times with 2-second backoff.
    pub fn open(
        source: VideoSource,
        camera_id: u8,
        pool_end: PoolEnd,
    ) -> Result<Self, IngestError> {
        ffmpeg::init().map_err(IngestError::Ffmpeg)?;

        let ictx = open_with_retry(&source)?;

        let (frame_tx, frame_rx) = bounded::<DecodedFrame>(2);
        let (shutdown_tx, shutdown_rx) = bounded::<()>(1);
        let decode_fps_bits = Arc::new(AtomicU32::new(0u32));
        let fps_clone = Arc::clone(&decode_fps_bits);

        let thread_name = format!("meridian-decode-{}", camera_id);
        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                decode_thread(ictx, frame_tx, shutdown_rx, fps_clone, camera_id, pool_end);
            })
            .map_err(IngestError::Io)?;

        Ok(VideoDecoder {
            thread_handle: Mutex::new(Some(handle)),
            shutdown_tx,
            frame_rx,
            decode_fps_bits,
            camera_id,
            pool_end,
        })
    }

    /// Poll for the next frame.  Non-blocking; returns `None` if no new frame
    /// is available yet.  The only method that should be called on the Bevy
    /// main thread each tick.
    pub fn try_recv_frame(&self) -> Option<DecodedFrame> {
        self.frame_rx.try_recv().ok()
    }

    /// Decode FPS as measured by the background thread over the last second.
    pub fn decode_fps(&self) -> f32 {
        f32::from_bits(self.decode_fps_bits.load(Ordering::Relaxed))
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        // Signal the decode thread to stop.
        let _ = self.shutdown_tx.send(());
        if let Some(handle) = self.thread_handle.lock().unwrap().take() {
            let _ = handle.join();
        }
    }
}

// ── Internal helpers ─────────────────────────────────────────────────────────

/// Open the FFmpeg input context for any `VideoSource` variant.
/// For `Stream`, retries up to 5 times with 2-second backoff before failing.
fn open_with_retry(
    source: &VideoSource,
) -> Result<ffmpeg::format::context::Input, IngestError> {
    match source {
        VideoSource::File { path } => {
            ffmpeg::format::input(path).map_err(IngestError::Ffmpeg)
        }

        VideoSource::Camera { device_path } => {
            let mut dict = ffmpeg::Dictionary::new();
            // V4L2 options — apply on Linux where V4L2 is the capture API.
            // FFmpeg auto-detects the v4l2 demuxer from the /dev/video* path.
            #[cfg(target_os = "linux")]
            {
                dict.set("video_size", "3840x2160");
                dict.set("framerate", "60");
            }
            ffmpeg::format::input_with_dictionary(device_path, dict)
                .map_err(IngestError::Ffmpeg)
        }

        VideoSource::Stream { url } => {
            let mut last_err = ffmpeg::Error::Bug;
            for attempt in 0..=5u32 {
                if attempt > 0 {
                    warn!(
                        "Stream open attempt {}/5 failed; retrying in 2s: {}",
                        attempt, url
                    );
                    thread::sleep(Duration::from_secs(2));
                }
                match ffmpeg::format::input(url) {
                    Ok(ictx) => return Ok(ictx),
                    Err(e) => last_err = e,
                }
            }
            Err(IngestError::StreamFailed(last_err))
        }
    }
}

/// The decode thread body.  Runs until the shutdown channel fires or the input
/// stream reaches EOF.
fn decode_thread(
    mut ictx: ffmpeg::format::context::Input,
    frame_tx: Sender<DecodedFrame>,
    shutdown_rx: Receiver<()>,
    fps_bits: Arc<AtomicU32>,
    camera_id: u8,
    pool_end: PoolEnd,
) {
    // ── Find the best video stream ──────────────────────────────────────────
    let (video_stream_index, time_base, decoder_ctx) = {
        let stream = match ictx.streams().best(Type::Video) {
            Some(s) => s,
            None => {
                tracing::error!("Decode thread: no video stream in input");
                return;
            }
        };
        let idx = stream.index();
        let tb = stream.time_base();
        let ctx =
            match ffmpeg::codec::Context::from_parameters(stream.parameters()) {
                Ok(c) => c,
                Err(e) => {
                    tracing::error!("Decode thread: codec context error: {e}");
                    return;
                }
            };
        (idx, tb, ctx)
    };

    let mut decoder = match decoder_ctx.decoder().video() {
        Ok(d) => d,
        Err(e) => {
            tracing::error!("Decode thread: failed to open video decoder: {e}");
            return;
        }
    };

    // ── Scaling context (lazy-init on first frame) ──────────────────────────
    let mut scaler: Option<ffmpeg::software::scaling::Context> = None;

    let mut seq: u64 = 0;
    let mut fps_window: VecDeque<Instant> = VecDeque::with_capacity(64);

    // ── Packet loop ─────────────────────────────────────────────────────────
    'outer: for (stream, packet) in ictx.packets() {
        // Check shutdown signal before processing each packet.
        if shutdown_rx.try_recv().is_ok() {
            debug!("Decode thread: shutdown signal received");
            break 'outer;
        }

        if stream.index() != video_stream_index {
            continue;
        }

        if let Err(e) = decoder.send_packet(&packet) {
            warn!("Decode thread: send_packet error: {e}");
            continue;
        }

        let mut decoded = ffmpeg::frame::Video::empty();
        while decoder.receive_frame(&mut decoded).is_ok() {
            let src_fmt = decoded.format();
            let w = decoded.width();
            let h = decoded.height();

            // Initialise or re-initialise the scaler when format/size changes.
            let needs_reinit = scaler.as_ref().is_none_or(|s| {
                let inp = s.input();
                inp.format != src_fmt || inp.width != w || inp.height != h
            });
            if needs_reinit {
                match ffmpeg::software::scaling::Context::get(
                    src_fmt,
                    w,
                    h,
                    ffmpeg::format::Pixel::RGBA,
                    w,
                    h,
                    Flags::BILINEAR,
                ) {
                    Ok(s) => {
                        debug!("Decode thread: scaler initialised {w}×{h} {src_fmt:?} → RGBA");
                        scaler = Some(s);
                    }
                    Err(e) => {
                        warn!("Decode thread: scaler init error: {e}");
                        continue;
                    }
                }
            }

            let sws = scaler.as_mut().unwrap();
            let mut rgba_frame = ffmpeg::frame::Video::empty();
            if let Err(e) = sws.run(&decoded, &mut rgba_frame) {
                warn!("Decode thread: sws_scale error: {e}");
                continue;
            }

            // Copy RGBA data, handling stride padding.
            let stride = rgba_frame.stride(0);
            let row_bytes = w as usize * 4;
            let data = if stride == row_bytes {
                rgba_frame.data(0).to_vec()
            } else {
                let src = rgba_frame.data(0);
                let mut packed = Vec::with_capacity(row_bytes * h as usize);
                for y in 0..h as usize {
                    packed.extend_from_slice(
                        &src[y * stride..y * stride + row_bytes],
                    );
                }
                packed
            };

            // Convert PTS to microseconds using stream time_base.
            let pts_us = decoded
                .pts()
                .map(|pts| {
                    pts * 1_000_000i64 * time_base.numerator() as i64
                        / time_base.denominator() as i64
                })
                .unwrap_or(0);

            seq += 1;

            // Update decode FPS over a 1-second sliding window.
            let now = Instant::now();
            fps_window.push_back(now);
            while fps_window
                .front()
                .is_some_and(|t| now.duration_since(*t) > Duration::from_secs(1))
            {
                fps_window.pop_front();
            }
            fps_bits.store(
                f32::to_bits(fps_window.len() as f32),
                Ordering::Relaxed,
            );

            let frame = DecodedFrame {
                data,
                width: w,
                height: h,
                pts_us,
                seq,
                camera_id,
                pool_end,
            };

            match frame_tx.try_send(frame) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    // Channel full — drop frame to maintain real-time priority.
                }
                Err(TrySendError::Disconnected(_)) => {
                    debug!("Decode thread: frame channel disconnected; exiting");
                    break 'outer;
                }
            }
        }
    }

    debug!("Decode thread: exited");
}
