//! Phase 8.1 — Video ring buffer backed by a memory-mapped file on NVMe.
//!
//! Stores up to 2 minutes of decoded RGBA frames in a pre-allocated file so
//! that replay can seek to any point in the last heat without consuming RAM
//! proportional to the buffer size.

use std::path::Path;

use tracing::{info, warn};

// ── Constants ─────────────────────────────────────────────────────────────────

/// Default buffer capacity: 2 minutes × 60 fps.
pub const DEFAULT_CAPACITY_FRAMES: usize = 7_200;

/// Fallback capacity when the full allocation fails (30 s at 60 fps).
pub const FALLBACK_CAPACITY_FRAMES: usize = 1_800;

// ── Types ─────────────────────────────────────────────────────────────────────

/// Per-slot index entry stored in RAM (not in the mmap file).
#[derive(Clone, Default)]
pub struct FrameIndexEntry {
    pub pts_us: i64,
    pub seq: u64,
    pub valid: bool,
}

/// Ring-buffer error type.
#[derive(Debug)]
pub enum RingBufferError {
    Io(std::io::Error),
    Mmap(std::io::Error),
    ResolutionMismatch { expected: (u32, u32), got: (u32, u32) },
}

impl std::fmt::Display for RingBufferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "ring buffer I/O error: {e}"),
            Self::Mmap(e) => write!(f, "ring buffer mmap error: {e}"),
            Self::ResolutionMismatch { expected, got } => write!(
                f,
                "ring buffer resolution mismatch: expected {}×{}, got {}×{}",
                expected.0, expected.1, got.0, got.1
            ),
        }
    }
}

impl From<std::io::Error> for RingBufferError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

// ── VideoRingBuffer ───────────────────────────────────────────────────────────

/// NVMe-backed RGBA frame ring buffer.
pub struct VideoRingBuffer {
    mmap: memmap2::MmapMut,
    pub frame_width: u32,
    pub frame_height: u32,
    pub bytes_per_frame: usize,
    pub capacity: usize,
    pub write_idx: usize,
    pub count: usize,
    pub frame_index: Vec<FrameIndexEntry>,
}

// Safety: MmapMut is backed by a private file mapping.  We never share the
// buffer across threads without external locking, so Send is safe.
unsafe impl Send for VideoRingBuffer {}

impl VideoRingBuffer {
    /// Create (or overwrite) a ring buffer backed by `backing_file`.
    ///
    /// Tries `DEFAULT_CAPACITY_FRAMES` first; falls back to
    /// `FALLBACK_CAPACITY_FRAMES` if the file cannot be allocated at full size.
    pub fn new(
        backing_file: &Path,
        frame_width: u32,
        frame_height: u32,
    ) -> Result<Self, RingBufferError> {
        let bytes_per_frame = (frame_width * frame_height * 4) as usize;

        // Try full capacity first, then fallback.
        let capacity = [DEFAULT_CAPACITY_FRAMES, FALLBACK_CAPACITY_FRAMES]
            .into_iter()
            .find_map(|cap| {
                let total = bytes_per_frame * cap;
                let file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(backing_file)
                    .ok()?;
                file.set_len(total as u64).ok()?;
                Some((file, cap))
            });

        let (file, capacity) = capacity.ok_or_else(|| {
            std::io::Error::other("cannot create ring buffer backing file")
        })?;

        if capacity == FALLBACK_CAPACITY_FRAMES {
            warn!(
                "Ring buffer fell back to {} frames ({} s) — disk space may be limited",
                FALLBACK_CAPACITY_FRAMES,
                FALLBACK_CAPACITY_FRAMES / 60
            );
        } else {
            info!(
                "Ring buffer initialised: {} frames ({} s) at {}×{}, {:.1} GB backing file",
                capacity,
                capacity / 60,
                frame_width,
                frame_height,
                (bytes_per_frame * capacity) as f64 / 1e9,
            );
        }

        let mmap = unsafe { memmap2::MmapMut::map_mut(&file).map_err(RingBufferError::Mmap)? };

        Ok(Self {
            mmap,
            frame_width,
            frame_height,
            bytes_per_frame,
            capacity,
            write_idx: 0,
            count: 0,
            frame_index: vec![FrameIndexEntry::default(); capacity],
        })
    }

    // ── Write ─────────────────────────────────────────────────────────────────

    /// Write one RGBA frame into the next ring slot.
    ///
    /// The frame's `data` slice must match `bytes_per_frame`.  A resolution
    /// mismatch is logged and the write is skipped to avoid silent corruption.
    pub fn write_frame(&mut self, pts_us: i64, seq: u64, data: &[u8]) {
        if data.len() != self.bytes_per_frame {
            warn!(
                "Ring buffer resolution mismatch: expected {} bytes, got {} — skipping frame",
                self.bytes_per_frame,
                data.len()
            );
            return;
        }

        let slot = self.write_idx % self.capacity;
        let start = slot * self.bytes_per_frame;
        let end = start + self.bytes_per_frame;

        self.mmap[start..end].copy_from_slice(data);
        self.frame_index[slot] = FrameIndexEntry { pts_us, seq, valid: true };

        self.write_idx = (self.write_idx + 1) % self.capacity;
        if self.count < self.capacity {
            self.count += 1;
        }
    }

    // ── Read ──────────────────────────────────────────────────────────────────

    /// Return the slot index whose `pts_us` is the largest value ≤ `target_pts_us`.
    pub fn find_slot_for_pts(&self, target_pts_us: i64) -> Option<usize> {
        let oldest_slot = if self.count == self.capacity {
            self.write_idx // oldest frame is the one about to be overwritten
        } else {
            0
        };

        let mut best_slot: Option<usize> = None;
        let mut best_pts: i64 = i64::MIN;

        for i in 0..self.count {
            let slot = (oldest_slot + i) % self.capacity;
            let entry = &self.frame_index[slot];
            if entry.valid && entry.pts_us <= target_pts_us && entry.pts_us > best_pts {
                best_pts = entry.pts_us;
                best_slot = Some(slot);
            }
        }

        best_slot
    }

    /// Borrow the raw RGBA bytes stored in `slot`.
    pub fn read_frame_rgba(&self, slot: usize) -> &[u8] {
        let start = slot * self.bytes_per_frame;
        &self.mmap[start..start + self.bytes_per_frame]
    }

    /// PTS of the oldest valid frame in the buffer, if any.
    pub fn oldest_pts(&self) -> Option<i64> {
        if self.count == 0 {
            return None;
        }
        let oldest_slot = if self.count == self.capacity {
            self.write_idx
        } else {
            0
        };
        Some(self.frame_index[oldest_slot].pts_us)
    }

    /// PTS of the most recently written frame, if any.
    pub fn newest_pts(&self) -> Option<i64> {
        if self.count == 0 {
            return None;
        }
        // write_idx points to the *next* slot to write, so the newest is one
        // slot before.
        let newest_slot = (self.write_idx + self.capacity - 1) % self.capacity;
        Some(self.frame_index[newest_slot].pts_us)
    }
}

// ── Bevy resource wrapper ─────────────────────────────────────────────────────

/// Optional ring buffer resource.  `None` before a session starts (no
/// resolution known) or if initialisation failed.
#[derive(Default)]
pub struct VideoRingBufferResource(pub Option<VideoRingBuffer>);
