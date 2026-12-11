//! Auto-build: turn a transcript into a timed scene track.
//!
//! Pure logic (scene blocks, prompt batches, provider payloads) lives here so
//! it is testable without a network; the `net` feature adds the HTTPS clients
//! for the three providers. The engine owns orchestration and timeline edits.

#[cfg(feature = "net")]
pub mod net;
#[cfg(feature = "net")]
pub mod providers;
pub mod scenes;

pub use scenes::{
    AI_IMAGE_STYLES, ImageStyle, Keys, Line, NATURE_IMAGE_QUERIES, NATURE_VIDEO_QUERIES, SceneBlock, Word, build_scene_blocks, spread_blocks_for_count,
    words_to_lines,
};
