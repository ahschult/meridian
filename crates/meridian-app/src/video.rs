use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use meridian_ingest::VideoDecoder;
use tracing::{info, warn};

use crate::state_machine::VideoTimeResource;

use crate::replay::ReplayState;
use crate::ring_buffer::VideoRingBufferResource;
use crate::ui::UiLayout;

// ── Resources ────────────────────────────────────────────────────────────────

/// Holds one or two FFmpeg decoders (camera A always present; camera B optional).
#[derive(Resource)]
pub struct VideoDecoderResource {
    pub camera_a: VideoDecoder,
    /// Secondary decoder for the opposite pool end. `None` in single-camera mode.
    pub camera_b: Option<VideoDecoder>,
}

/// Tracks the current video frame state for the render world.
#[derive(Resource, Default)]
pub struct VideoFrameResource {
    pub image_handle: Option<Handle<Image>>,
    pub last_pts_us: i64,
    pub last_seq: u64,
    pub resolution: (u32, u32),
    /// Raw RGBA bytes of the most recently decoded frame.
    /// Updated in `upload_video_frame_system` before the data is moved into
    /// the GPU texture.  Read by calibration detection in Phase 4.
    pub last_rgba: Vec<u8>,
}

/// Frame data for camera B — lightweight counterpart to `VideoFrameResource`.
///
/// Populated by `upload_video_frame_system` when camera B frames arrive.
/// Read by `camera_b_strobe_detection_system` in `start_signal.rs`.
#[derive(Resource, Default)]
pub struct VideoFrameResourceB {
    /// Raw RGBA bytes of the most recently decoded camera B frame.
    pub last_rgba: Vec<u8>,
    pub last_pts_us: i64,
    pub resolution: (u32, u32),
}

/// Frame rate and drop telemetry updated each tick.
#[derive(Resource, Default)]
pub struct IngestTelemetry {
    pub decode_fps: f32,
    /// Decode FPS for camera B; 0.0 when single-camera mode.
    pub decode_fps_b: f32,
    pub render_fps: f32,
    pub frames_dropped: u64,
    pub last_seq: u64,
    pub seq_gap_count: u64,
    // Rolling average state (10-frame window for render FPS smoothing).
    render_fps_sum: f32,
    render_fps_buf: [f32; 10],
    render_fps_idx: usize,
}

// ── Marker component ─────────────────────────────────────────────────────────

/// Marks the sprite that displays the video feed so we can query it.
#[derive(Component)]
pub struct VideoSprite;

// ── Setup system ─────────────────────────────────────────────────────────────

/// Spawns the 2D camera and a placeholder sprite for the video feed.
pub fn setup_video_display(mut commands: Commands) {
    commands.spawn(Camera2d);
    commands.spawn((
        Sprite::default(),
        VideoSprite,
    ));
}

// ── Per-frame systems ─────────────────────────────────────────────────────────

/// Polls the decoder, uploads any new frame to the Bevy `Image` asset store,
/// writes the frame into the ring buffer, and updates `VideoFrameResource`.
/// Scheduled in `PreUpdate`.
///
/// During replay mode the Image upload is skipped — `replay_frame_display_system`
/// owns the Image while `replay.active == true`.  Ring buffer writes continue
/// regardless so the live stream keeps accumulating.
pub fn upload_video_frame_system(
    decoder: Res<VideoDecoderResource>,
    mut vfr: ResMut<VideoFrameResource>,
    mut vfr_b: ResMut<VideoFrameResourceB>,
    mut images: ResMut<Assets<Image>>,
    mut telemetry: ResMut<IngestTelemetry>,
    time: Res<Time>,
    replay: Res<ReplayState>,
    mut ring_res: NonSendMut<VideoRingBufferResource>,
    mut vtr: ResMut<VideoTimeResource>,
) {
    // ── Update render FPS (10-frame rolling average) ──────────────────────
    let raw_fps = if time.delta_secs() > 0.0 {
        1.0 / time.delta_secs()
    } else {
        0.0
    };
    let idx = telemetry.render_fps_idx;
    telemetry.render_fps_sum -= telemetry.render_fps_buf[idx];
    telemetry.render_fps_buf[idx] = raw_fps;
    telemetry.render_fps_sum += raw_fps;
    telemetry.render_fps_idx = (idx + 1) % 10;
    telemetry.render_fps = telemetry.render_fps_sum / 10.0;

    // ── Update decode FPS from the atomic in the decoder(s) ──────────────
    telemetry.decode_fps = decoder.camera_a.decode_fps();
    telemetry.decode_fps_b = decoder.camera_b.as_ref()
        .map(|d| d.decode_fps())
        .unwrap_or(0.0);

    // ── Drain camera B frames; update VideoFrameResourceB with the latest ────
    if let Some(ref dec_b) = decoder.camera_b {
        while let Some(frame_b) = dec_b.try_recv_frame() {
            vfr_b.last_pts_us = frame_b.pts_us;
            vfr_b.resolution = (frame_b.width, frame_b.height);
            vfr_b.last_rgba = frame_b.data;
            vtr.current_pts_b = frame_b.pts_us;
        }
    }

    // ── Poll for a new frame from camera A ────────────────────────────────
    let Some(frame) = decoder.camera_a.try_recv_frame() else {
        return;
    };

    // ── Initialise ring buffer on first frame (resolution now known) ──────
    if ring_res.0.is_none() && frame.width > 0 && frame.height > 0 {
        use crate::ring_buffer::VideoRingBuffer;
        let path = std::env::temp_dir().join("meridian_ring_buffer.bin");
        match VideoRingBuffer::new(&path, frame.width, frame.height) {
            Ok(rb) => ring_res.0 = Some(rb),
            Err(e) => warn!("Ring buffer init failed: {e} — replay disabled"),
        }
    }

    // ── Write frame into ring buffer (always, even during replay) ─────────
    if let Some(ref mut ring) = ring_res.0 {
        ring.write_frame(frame.pts_us, frame.seq, &frame.data);
    }

    // ── Detect dropped frames via sequence gaps ───────────────────────────
    if telemetry.last_seq > 0 {
        let gap = frame.seq.saturating_sub(telemetry.last_seq + 1);
        if gap > 0 {
            telemetry.frames_dropped += gap;
            telemetry.seq_gap_count += 1;
            if gap > 1 {
                warn!(
                    "Dropped {} frames (seq {} → {})",
                    gap, telemetry.last_seq, frame.seq
                );
            }
        }
    }
    telemetry.last_seq = frame.seq;
    vfr.last_seq = frame.seq;
    vfr.last_pts_us = frame.pts_us;

    // ── Upload frame data to Bevy Image asset ────────────────────────────
    let resolution_changed = vfr.resolution != (frame.width, frame.height);
    if resolution_changed {
        info!(
            "Video resolution changed: {}×{}",
            frame.width, frame.height
        );
    }

    // Cache raw RGBA before the data is consumed by Image::new.
    vfr.last_rgba = frame.data.clone();

    // During replay, replay_frame_display_system owns the Image.
    if replay.active {
        return;
    }

    let image = Image::new(
        Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        frame.data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );

    if resolution_changed || vfr.image_handle.is_none() {
        let handle = images.add(image);
        vfr.image_handle = Some(handle);
        vfr.resolution = (frame.width, frame.height);
    } else if let Some(handle) = &vfr.image_handle
        && let Some(existing) = images.get_mut(handle)
    {
        *existing = image;
    }
}

/// Updates the video sprite to show the latest frame, scaled to fill the video
/// viewport region (or the full window before the first egui layout pass).
pub fn update_video_sprite_system(
    vfr: Res<VideoFrameResource>,
    layout: Res<UiLayout>,
    windows: Query<&Window>,
    mut sprite_query: Query<&mut Sprite, With<VideoSprite>>,
) {
    let Ok(mut sprite) = sprite_query.single_mut() else {
        return;
    };
    let Some(handle) = &vfr.image_handle else {
        return;
    };

    sprite.image = handle.clone();

    if vfr.resolution == (0, 0) {
        return;
    }

    let vid_w = vfr.resolution.0 as f32;
    let vid_h = vfr.resolution.1 as f32;

    // Use the egui-derived viewport rect once available; fall back to full window.
    let vp = layout.video_viewport;
    let (container_w, container_h) = if vp.is_finite() && vp.width() > 0.0 && vp.height() > 0.0 {
        (vp.width(), vp.height())
    } else if let Ok(window) = windows.single() {
        (window.width(), window.height())
    } else {
        return;
    };

    let scale = (container_w / vid_w).min(container_h / vid_h);
    sprite.custom_size = Some(Vec2::new(vid_w * scale, vid_h * scale));
}

