use bevy_egui::egui;

/// Maps between source-frame pixel coordinates and egui screen coordinates,
/// accounting for letterbox scaling when the video aspect ratio differs from
/// the viewport panel's aspect ratio.
///
/// The rendered video is scaled uniformly (maintaining aspect ratio) and
/// centred inside `viewport_rect`.  Any black bars are not part of the
/// frame and are not included in the transform.
pub struct ViewportTransform {
    /// Top-left corner of the rendered video in egui screen space.
    pub origin: egui::Pos2,
    /// Uniform scale: `frame_px * scale = screen_px`.
    pub scale: f32,
    /// Original frame width in pixels.
    pub frame_w: f32,
    /// Original frame height in pixels.
    pub frame_h: f32,
}

impl ViewportTransform {
    /// Construct from the egui central-panel rect and the frame resolution.
    ///
    /// Returns a no-op transform (scale = 1, origin = viewport top-left) when
    /// either frame dimension is zero.
    pub fn new(viewport_rect: egui::Rect, frame_w: f32, frame_h: f32) -> Self {
        if frame_w <= 0.0 || frame_h <= 0.0 {
            return Self {
                origin: viewport_rect.min,
                scale: 1.0,
                frame_w,
                frame_h,
            };
        }
        let scale = (viewport_rect.width() / frame_w).min(viewport_rect.height() / frame_h);
        let displayed_w = frame_w * scale;
        let displayed_h = frame_h * scale;
        let origin = egui::pos2(
            viewport_rect.min.x + (viewport_rect.width() - displayed_w) / 2.0,
            viewport_rect.min.y + (viewport_rect.height() - displayed_h) / 2.0,
        );
        Self { origin, scale, frame_w, frame_h }
    }

    /// Convert a frame-space point `(fx, fy)` to egui screen coordinates.
    pub fn frame_to_screen(&self, fx: f32, fy: f32) -> egui::Pos2 {
        egui::pos2(
            self.origin.x + fx * self.scale,
            self.origin.y + fy * self.scale,
        )
    }

    /// Convert a centre + size bounding box (frame pixels) to an egui `Rect`.
    pub fn frame_rect_to_screen(&self, cx: f32, cy: f32, w: f32, h: f32) -> egui::Rect {
        let tl = self.frame_to_screen(cx - w / 2.0, cy - h / 2.0);
        let br = self.frame_to_screen(cx + w / 2.0, cy + h / 2.0);
        egui::Rect::from_two_pos(tl, br)
    }

    /// Egui rect that tightly bounds the rendered video (excluding letter-bars).
    pub fn video_rect(&self) -> egui::Rect {
        egui::Rect::from_min_size(
            self.origin,
            egui::vec2(self.frame_w * self.scale, self.frame_h * self.scale),
        )
    }
}
