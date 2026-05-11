use bevy_egui::egui;

/// Per-lane colour palette — 10 entries, one per lane.
///
/// Lane index is 0-based (lane 1 → index 0).  Wraps for pools with more than
/// 10 lanes via `% LANE_COLOURS.len()`.
pub const LANE_COLOURS: &[egui::Color32] = &[
    egui::Color32::from_rgb(220,  50,  50),  // Lane 1 — red
    egui::Color32::from_rgb(240, 140,  30),  // Lane 2 — orange
    egui::Color32::from_rgb(220, 200,  30),  // Lane 3 — yellow
    egui::Color32::from_rgb( 60, 180,  60),  // Lane 4 — green
    egui::Color32::from_rgb( 50, 160, 230),  // Lane 5 — blue
    egui::Color32::from_rgb(140,  70, 210),  // Lane 6 — purple
    egui::Color32::from_rgb(230,  80, 180),  // Lane 7 — pink
    egui::Color32::from_rgb( 80, 210, 200),  // Lane 8 — teal
    egui::Color32::from_rgb(200, 200, 200),  // Lane 9 — grey
    egui::Color32::from_rgb(255, 255, 255),  // Lane 10 — white
];

/// Return the solid colour for a 0-based lane index.
pub fn lane_colour(lane_index: u8) -> egui::Color32 {
    LANE_COLOURS[lane_index as usize % LANE_COLOURS.len()]
}

/// Return the lane colour with a custom alpha (0–255).
pub fn lane_colour_dim(lane_index: u8, alpha: u8) -> egui::Color32 {
    let c = lane_colour(lane_index);
    egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}
