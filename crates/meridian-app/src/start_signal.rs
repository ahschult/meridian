//! Start signal detection: strobe ROI, audio peak, and manual trigger.
//!
//! Three independent detection paths all emit the same `StartSignalEvent`:
//!
//! | Path | System | Condition |
//! |------|--------|-----------|
//! | Strobe | `strobe_detection_system` | Mean luma in operator-drawn ROI spikes >50% and >0.6 |
//! | Audio  | `audio_start_detection_system` | Peak/RMS ratio >8 and peak >0.7 |
//! | Manual | `manual_start_system` | Space key or UI button |
//!
//! All paths share a single `StrobeRoi.cooldown_frames_remaining` counter so a
//! strobe, audio, or manual signal suppresses the others for 300 frames (~5 s).

use bevy::ecs::message::MessageWriter;
use bevy::prelude::*;
use bevy_egui::egui;

use crate::session::SessionState;
use crate::state_machine::{StartSignalEvent, StartSignalSource, VideoTimeResource};
use crate::ui::UiSessionActions;
use crate::video::{VideoDecoderResource, VideoFrameResource, VideoFrameResourceB};

// ── Constants ─────────────────────────────────────────────────────────────────

/// Frames to suppress re-detection after a start signal (~5 s at 60 fps).
const COOLDOWN_FRAMES: u32 = 300;

// ── Resources ─────────────────────────────────────────────────────────────────

/// Operator-defined region of interest for strobe flash detection.
///
/// The `rect` is stored in **original frame pixel coordinates**.  The UI
/// `draw_strobe_roi_overlay` function converts from screen space when the
/// operator drags a rectangle over the video viewport.
#[derive(Resource, Default)]
pub struct StrobeRoi {
    /// Pixel rectangle in original frame coordinates.
    /// `None` disables strobe detection (falls back to manual).
    pub rect: Option<egui::Rect>,
    /// Mean luminance of the ROI in the previous frame (0.0–1.0) for camera A.
    pub last_mean_luma: f32,
    /// True when ready to detect a strobe flash (false during cooldown).
    pub armed: bool,
    /// Frames remaining in the post-detection cooldown window for camera A.
    pub cooldown_frames_remaining: u32,
    /// Mean luminance of the ROI in the previous frame (0.0–1.0) for camera B.
    pub last_mean_luma_b: f32,
    /// Frames remaining in the post-detection cooldown window for camera B.
    /// Independent of camera A so both can detect the same physical event.
    pub cooldown_frames_remaining_b: u32,
}

/// Audio samples available for transient detection.
///
/// Populated by the ingest thread if the source has an audio track.
/// If `has_audio` is false `audio_start_detection_system` is a no-op.
#[derive(Resource, Default)]
pub struct AudioBuffer {
    /// Most recent peak amplitude (0.0–1.0).
    peak: f32,
    /// Short-term root-mean-square amplitude (0.0–1.0).
    rms: f32,
    /// Set to true once the ingest thread writes the first audio frame.
    pub has_audio: bool,
}

impl AudioBuffer {
    /// Peak amplitude of the most recently processed audio window.
    pub fn recent_peak(&self) -> f32 { self.peak }
    /// Short-term RMS of the most recently processed audio window.
    pub fn recent_rms(&self) -> f32 { self.rms }
}

// ── Systems ───────────────────────────────────────────────────────────────────

/// Detects a start signal from a luminance spike in the strobe ROI each frame.
///
/// No-op when `StrobeRoi.rect` is `None` or during the cooldown window.
pub fn strobe_detection_system(
    vfr: Res<VideoFrameResource>,
    mut roi: ResMut<StrobeRoi>,
    mut signal_w: MessageWriter<StartSignalEvent>,
    time: Res<VideoTimeResource>,
    session_state: Res<SessionState>,
) {
    if *session_state != SessionState::Live {
        return;
    }

    if roi.cooldown_frames_remaining > 0 {
        roi.cooldown_frames_remaining -= 1;
        if roi.cooldown_frames_remaining == 0 {
            roi.armed = true;
        }
        return;
    }
    roi.armed = true;

    let Some(rect) = roi.rect else { return };

    let mean_luma = compute_roi_mean_luma(&vfr, rect);
    let prev = roi.last_mean_luma;
    roi.last_mean_luma = mean_luma;

    // Flash condition: >50% luminance increase AND absolute brightness >0.6.
    if mean_luma > prev * 1.5 && mean_luma > 0.6 {
        signal_w.write(StartSignalEvent {
            pts_us: time.current_pts_us,
            source: StartSignalSource::Strobe,
            camera_id: 0,
        });
        roi.cooldown_frames_remaining = COOLDOWN_FRAMES;
        roi.armed = false;
        tracing::info!(
            target: "meridian::start_signal",
            "Start signal detected (strobe) at PTS={:.3}s",
            time.current_pts_us as f32 / 1e6,
        );
    }
}

/// Detects a start signal from an audio transient peak.
///
/// No-op when `AudioBuffer.has_audio` is false (no audio track present).
/// Uses the shared `StrobeRoi` cooldown to avoid double-detection.
pub fn audio_start_detection_system(
    audio_buf: Res<AudioBuffer>,
    mut roi: ResMut<StrobeRoi>,
    mut signal_w: MessageWriter<StartSignalEvent>,
    time: Res<VideoTimeResource>,
    session_state: Res<SessionState>,
) {
    if *session_state != SessionState::Live {
        return;
    }
    if !audio_buf.has_audio {
        return;
    }
    if roi.cooldown_frames_remaining > 0 {
        return;
    }

    let rms = audio_buf.recent_rms();
    let peak = audio_buf.recent_peak();

    // Sharp transient: peak/RMS ratio >8 AND peak amplitude >0.7.
    if peak / rms.max(0.001) > 8.0 && peak > 0.7 {
        signal_w.write(StartSignalEvent {
            pts_us: time.current_pts_us,
            source: StartSignalSource::Audio,
            camera_id: 0,
        });
        roi.cooldown_frames_remaining = COOLDOWN_FRAMES;
        tracing::info!(
            target: "meridian::start_signal",
            "Start signal detected (audio peak) at PTS={:.3}s",
            time.current_pts_us as f32 / 1e6,
        );
    }
}

/// Emits a `StartSignalEvent` when the operator presses Space or clicks the
/// "Manual Start" UI button.  Always active regardless of strobe ROI config.
pub fn manual_start_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut actions: ResMut<UiSessionActions>,
    mut signal_w: MessageWriter<StartSignalEvent>,
    time: Res<VideoTimeResource>,
    session_state: Res<SessionState>,
) {
    if *session_state != SessionState::Live {
        return;
    }

    let via_key = keyboard.just_pressed(KeyCode::Space);
    let via_ui = actions.manual_start;

    if via_key || via_ui {
        actions.manual_start = false;
        signal_w.write(StartSignalEvent {
            pts_us: time.current_pts_us,
            source: StartSignalSource::Manual,
            camera_id: 0,
        });
        tracing::info!(
            target: "meridian::start_signal",
            "Manual start signal triggered at PTS={:.3}s",
            time.current_pts_us as f32 / 1e6,
        );
    }
}

/// Detects a start signal from camera B's feed by running the same strobe-ROI
/// test against `VideoFrameResourceB`.
///
/// Emits `StartSignalEvent` with `camera_id = 1` so `camera_sync_system` can
/// compute the PTS offset between the two cameras.  Uses a separate cooldown
/// (`StrobeRoi.cooldown_frames_remaining_b`) so camera A's detection does not
/// suppress camera B's and vice-versa.
///
/// No-op when camera B is not connected, when `StrobeRoi.rect` is `None`, or
/// while in the camera B cooldown window.
pub fn camera_b_strobe_detection_system(
    vfr_b: Res<VideoFrameResourceB>,
    decoder: Res<VideoDecoderResource>,
    mut roi: ResMut<StrobeRoi>,
    mut signal_w: MessageWriter<StartSignalEvent>,
    time: Res<VideoTimeResource>,
    session_state: Res<SessionState>,
) {
    if *session_state != SessionState::Live {
        return;
    }
    // Only run when camera B is active.
    if decoder.camera_b.is_none() {
        return;
    }
    // No frame received yet.
    if vfr_b.resolution == (0, 0) {
        return;
    }

    if roi.cooldown_frames_remaining_b > 0 {
        roi.cooldown_frames_remaining_b -= 1;
        return;
    }

    let Some(rect) = roi.rect else { return };

    // Reuse the same ROI geometry, applied to camera B's frame buffer.
    let b_vfr_proxy = VideoFrameResource {
        last_rgba: vfr_b.last_rgba.clone(),
        resolution: vfr_b.resolution,
        ..Default::default()
    };
    let mean_luma = compute_roi_mean_luma(&b_vfr_proxy, rect);
    let prev = roi.last_mean_luma_b;
    roi.last_mean_luma_b = mean_luma;

    if mean_luma > prev * 1.5 && mean_luma > 0.6 {
        signal_w.write(StartSignalEvent {
            pts_us: time.current_pts_b,
            source: StartSignalSource::Strobe,
            camera_id: 1,
        });
        roi.cooldown_frames_remaining_b = COOLDOWN_FRAMES;
        tracing::info!(
            target: "meridian::start_signal",
            "Start signal detected (camera B strobe) at PTS={:.3}s",
            time.current_pts_b as f32 / 1e6,
        );
    }
}

// ── Pure helpers ──────────────────────────────────────────────────────────────

/// Compute the mean luminance (BT.601) of a rectangular region in the frame.
///
/// `rect` is in original frame pixel coordinates (clipped to frame bounds).
/// Returns 0.0 if the ROI is empty, out of bounds, or the frame is not ready.
pub(crate) fn compute_roi_mean_luma(vfr: &VideoFrameResource, rect: egui::Rect) -> f32 {
    let (w, h) = vfr.resolution;
    if w == 0 || h == 0 || vfr.last_rgba.is_empty() {
        return 0.0;
    }

    // Clamp rect to frame bounds (rect coords may originate from screen space).
    let x0 = (rect.min.x as u32).min(w);
    let y0 = (rect.min.y as u32).min(h);
    let x1 = (rect.max.x as u32).min(w);
    let y1 = (rect.max.y as u32).min(h);

    if x0 >= x1 || y0 >= y1 {
        return 0.0;
    }

    let mut sum = 0.0f64;
    let mut count = 0u64;

    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            if idx + 2 < vfr.last_rgba.len() {
                let r = vfr.last_rgba[idx] as f64 / 255.0;
                let g = vfr.last_rgba[idx + 1] as f64 / 255.0;
                let b = vfr.last_rgba[idx + 2] as f64 / 255.0;
                // BT.601 luma coefficients.
                sum += 0.299 * r + 0.587 * g + 0.114 * b;
                count += 1;
            }
        }
    }

    if count == 0 { 0.0 } else { (sum / count as f64) as f32 }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_vfr(w: u32, h: u32, rgba: Vec<u8>) -> VideoFrameResource {
        VideoFrameResource {
            resolution: (w, h),
            last_rgba: rgba,
            ..Default::default()
        }
    }

    #[test]
    fn luma_empty_frame_returns_zero() {
        let vfr = make_vfr(0, 0, vec![]);
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(10.0, 10.0));
        assert_eq!(compute_roi_mean_luma(&vfr, rect), 0.0);
    }

    #[test]
    fn luma_white_roi_returns_one() {
        // 4×4 white frame (R=G=B=255).
        let rgba = vec![255u8; 4 * 4 * 4];
        let vfr = make_vfr(4, 4, rgba);
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(4.0, 4.0));
        let luma = compute_roi_mean_luma(&vfr, rect);
        assert!((luma - 1.0).abs() < 1e-4, "expected 1.0, got {luma}");
    }

    #[test]
    fn luma_black_roi_returns_zero() {
        let rgba = vec![0u8; 4 * 4 * 4];
        let vfr = make_vfr(4, 4, rgba);
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(4.0, 4.0));
        assert_eq!(compute_roi_mean_luma(&vfr, rect), 0.0);
    }

    #[test]
    fn luma_pure_green_is_bt601() {
        // Pure green (R=0, G=255, B=0) → BT.601 luma = 0.587.
        let rgba: Vec<u8> = (0..2 * 2).flat_map(|_| [0u8, 255, 0, 255]).collect();
        let vfr = make_vfr(2, 2, rgba);
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(2.0, 2.0));
        let luma = compute_roi_mean_luma(&vfr, rect);
        assert!(
            (luma - 0.587).abs() < 1e-3,
            "expected BT.601 green luma 0.587, got {luma}"
        );
    }

    #[test]
    fn luma_partial_roi_only_samples_specified_region() {
        // 4×4 frame: top-left 2×2 white, rest black.
        let mut rgba = vec![0u8; 4 * 4 * 4];
        for y in 0..2u32 {
            for x in 0..2u32 {
                let idx = ((y * 4 + x) * 4) as usize;
                rgba[idx] = 255;
                rgba[idx + 1] = 255;
                rgba[idx + 2] = 255;
                rgba[idx + 3] = 255;
            }
        }
        let vfr = make_vfr(4, 4, rgba.clone());

        // Sample only the white 2×2 region.
        let roi_white = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(2.0, 2.0));
        let luma_white = compute_roi_mean_luma(&vfr, roi_white);
        assert!((luma_white - 1.0).abs() < 1e-4, "expected 1.0, got {luma_white}");

        // Sample only the black region.
        let roi_black = egui::Rect::from_min_max(egui::pos2(2.0, 2.0), egui::pos2(4.0, 4.0));
        let luma_black = compute_roi_mean_luma(&vfr, roi_black);
        assert_eq!(luma_black, 0.0);
    }

    #[test]
    fn luma_out_of_bounds_rect_clamped_gracefully() {
        // 2×2 white frame; rect extends far beyond bounds.
        let rgba = vec![255u8; 2 * 2 * 4];
        let vfr = make_vfr(2, 2, rgba);
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(999.0, 999.0));
        let luma = compute_roi_mean_luma(&vfr, rect);
        assert!((luma - 1.0).abs() < 1e-4, "expected 1.0 after clamping, got {luma}");
    }

    #[test]
    fn luma_zero_size_roi_returns_zero() {
        let rgba = vec![255u8; 4 * 4 * 4];
        let vfr = make_vfr(4, 4, rgba);
        // min == max → empty rect.
        let rect = egui::Rect::from_min_max(egui::pos2(2.0, 2.0), egui::pos2(2.0, 2.0));
        assert_eq!(compute_roi_mean_luma(&vfr, rect), 0.0);
    }
}
