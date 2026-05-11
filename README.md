# Meridian

Real-time computer vision analytics system built in Rust. Ingests live and recorded video, runs an ML inference pipeline, and produces structured per-object metrics — all within a single binary using a data-driven ECS architecture. Sanitized from private repo.

---

## What this demonstrates

- **Burn (ML framework)** — GPU-accelerated inference via the `wgpu` backend; ONNX model import at build time via `burn-onnx` code generation (no runtime interpreter)
- **Custom CV algorithms** — Kalman filter multi-object tracker, perspective-corrected spatial calibration, pixel-variance surfacing detection, and a rolling-window velocity estimator — implemented without OpenCV or nalgebra in the hot path
- **Real-time video pipeline** — FFmpeg decoding on a dedicated OS thread, feeding a bounded crossbeam channel into a Bevy ECS application at 60+ fps
- **Bevy ECS** — tracked objects modelled as entities with per-component state; 40+ scheduled systems across `PreUpdate`, `Update`, and `EguiPrimaryContextPass` phases
- **Multi-crate workspace** — six focused crates with clear dependency boundaries; no circular deps
- **Data export** — simultaneous LENEX XML, JSON, Excel (xlsxwriter), and Parquet (arrow2/parquet2) output from a shared in-memory session log

---

## Crate overview

```
meridian/
├── crates/
│   ├── meridian-core/      # Shared domain types (calibration, pool geometry)
│   ├── meridian-ingest/    # FFmpeg video decoder + source abstraction
│   ├── meridian-cv/        # Detector interface, Kalman tracker, preprocessing, calibration
│   ├── meridian-ui/        # Bevy_egui overlay components (viewports, palettes, HUD)
│   ├── meridian-data/      # Session log, structured event accumulation, export writers
│   └── meridian-app/       # Bevy application entry point; wires all crates together
```

---

## Architecture

```
Video source (Camera / File / Stream)
        │
        ▼  [dedicated OS thread, named "meridian-decode-{id}"]
  FFmpeg VideoDecoder
        │  bounded channel (cap=2, drops oldest on full — real-time priority)
        ▼
  upload_video_frame_system           ← PreUpdate
        ├─▶ Ring buffer write          (2-min @ 60 fps, memory-mapped)
        └─▶ Bevy Image asset upload
        │
        ▼
  detection_system                    ← Update
        │  DetectionEvent
        ▼
  lane_assignment_system
        │  SwimmerPositionEvent
        ▼
  swimmer_entity_system               (ECS: spawn / update / despawn)
        │
        ▼
  state_machine_system
        │  SplitEvent / TurnEvent / UnderwaterMetrics
        ▼
  session_log_system  ──▶  export_system (background thread)
        │
        ▼
  draw_ui_system + draw_overlay_system  ← EguiPrimaryContextPass
```

---

## ML / Inference pipeline (`meridian-cv`)

### Detection model interface

```rust
pub struct DetectorModel { /* burn Model<B> */ }

impl DetectorModel {
    pub fn detect(&self, frame: &ProcessedFrame) -> Vec<Detection> { ... }
}
```

The model is imported from ONNX at build time using `burn-onnx`. The generated Rust module is compiled directly into the binary — no runtime loading, no Python dependency at inference time.

Backend is `wgpu`, giving GPU acceleration on Vulkan, Metal, and DX12 with a single build target.

### Preprocessing pipeline

Each frame goes through:

1. RGBA → RGB colour space conversion
2. Glare correction (luminance-based highlight desaturation)
3. Horizontal structure detection (Hough projection) + EMA smoothing across frames
4. Tilt estimation and deskew rotation
5. Bilinear resize to model input resolution (default 640 × 640)
6. Per-channel normalisation (ImageNet µ/σ)

Output is a `ProcessedFrame` carrying a `[C, H, W]` f32 tensor ready for `burn` inference.

### Multi-object tracker

Kalman constant-velocity model: state `[cx, cy, vx, vy, w, h]`.

- Hungarian algorithm for detection-to-track assignment (IoU cost matrix)
- Track confirmed after `min_hits = 2` consecutive associations
- Track deleted after `max_age = 6` missed frames
- All matrix operations on fixed-size `[f32; N]` arrays — no heap allocation per frame

### Spatial calibration

Automatic calibration from a single cold frame:

1. Detect horizontal lane-rope structures via colour segmentation
2. Detect backstroke marker flags via horizontal line finding
3. Fit a degree-2 polynomial mapping pixel-X → real-world distance (requires ≥ 4 anchors)
4. Polynomial coefficients stored in `CalibrationData`, applied every frame for `PoolPosition` computation

---

## Video ingest (`meridian-ingest`)

```rust
let decoder = VideoDecoder::new(VideoSource::Stream { url }, PoolEnd::A)?;
let rx: Receiver<DecodedFrame> = decoder.frame_receiver();

// DecodedFrame carries: raw RGBA bytes, width/height, PTS (µs), seq (monotonic), camera_id
```

- Source types: `Camera { device_path }`, `File { path }`, `Stream { url }`
- Retry logic for stream sources (5 retries, 2 s backoff)
- `DecodedFrame` is `Send + Sync`; safe to hand directly to Bevy systems

---

## Bevy ECS integration

Tracked objects are Bevy entities. Each carries:

| Component | Content |
|---|---|
| `TrackedSwimmer` | track_id, lane, bounding box, frames_missed |
| `PoolPosition` | distance_m, velocity_x m/s, speed m/s |
| `SwimmerLengthState` | per-object state machine state |
| `PositionHistory` | 10-frame ring buffer of (pts, distance_m) for trail rendering |

Systems communicate via Bevy events (`DetectionEvent`, `SwimmerPositionEvent`, `SplitEvent`, `TurnEvent`, `StartSignalEvent`). No shared mutable state; each system reads what it needs and writes to its own components or event queue.

---

## Replay system

A `VideoRingBuffer` (memory-mapped circular buffer, default 2 min at 60 fps) captures every decoded frame. On entering replay mode:

- `advance_replay_system` drives a virtual PTS cursor via transport controls (play/pause/seek)
- `replay_frame_display_system` fetches the frame at the current PTS and uploads it as a Bevy texture
- `replay_metric_emission_system` re-emits the stored metric events that fall within the current window, so overlays update in sync with the video

Live decode continues writing to the ring buffer during replay.

---

## Technology stack

| Layer | Crate / version |
|---|---|
| ML inference | `burn 0.21.0-pre.3` + `wgpu` backend |
| Application framework | `bevy 0.18` + `bevy_egui 0.39` |
| Video decoding | `ffmpeg-next 8` (FFmpeg 6+) |
| Frame channel | `crossbeam-channel 0.5` |
| Image processing | `image 0.25` |
| Linear algebra (calibration) | `nalgebra 0.33` |
| XML parsing | `quick-xml 0.39` |
| Parquet export | `arrow2 0.18` + `parquet2 0.17` |
| Excel export | `xlsxwriter 0.6` |
| Serialisation | `serde` + `serde_json` |
| Structured logging | `tracing 0.1` |
| File dialogs | `rfd 0.15` |

---

## Build requirements

FFmpeg 6+ development headers and `libclang` are required for the `ffmpeg-next` and `bindgen` build steps.

```bash
# Ubuntu / Debian
sudo apt install libavcodec-dev libavformat-dev libavfilter-dev \
                 libavdevice-dev libswscale-dev libclang-dev

export FFMPEG_DIR=/usr          # or path to custom sysroot
export LIBCLANG_PATH=$(llvm-config --libdir)

cargo build --release
```

CI runs on Ubuntu 24.04 with clang-18. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Status

The full inference and metrics pipeline is operational. The detection model currently runs a geometry-based stub (hard-coded anchor boxes derived from calibration) while the real ONNX weights are in training. All downstream systems — tracker, state machine, metrics engine, export, replay — exercise live data through the complete pipeline.

- Phase 0–8 complete (scaffolding → video ingest → UI → CV pipeline → calibration → metrics → export → replay)
- Phase 9: dual-camera synchronisation (implemented, integration testing in progress)
- Phase 10: real detection model (dataset collection + burn training pipeline, parallel track)
