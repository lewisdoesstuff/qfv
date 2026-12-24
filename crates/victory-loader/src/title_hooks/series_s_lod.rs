//! Series S's detail distances on Series X.
//!
//! The title keeps scales for how far its models stay detailed: one set for
//! the player's view, which is the same on both consoles, and two for other
//! views (shadows and ray tracing by their use; which is which is not
//! proven). A Series S gets smaller ones for the last two, and for one more
//! scale of single objects (0.5 for 0.8). One flag chooses, at start. This
//! makes it Series S's.
//!
//! It does not touch pool sizes or resolution, which other checks decide.

use super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "series-s-lod",
    switch: "VICTORY_PATCH_SERIES_S_LOD",
    class: Class::Tier,
    what: "Series S detail distances for views other than the player's",
    plan,
    live: None,
    report: None,
};

/// `mov ecx, eax`, the console flag for the call that follows (it reads
/// `cl`).
const AT: usize = 0x1DF_508C;
const CODE: [u8; 2] = [0x89, 0xC1];
/// `mov cl, 1`.
const NEW: [u8; 2] = [0xB1, 0x01];

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.code("detail distances' console", AT, &CODE, &NEW)?;
    Ok("as on Series S".into())
}
