//! `VICTORY_DRAW_QUICK` (`toggled!`, on by default since run 1003: pool
//! thread-ms -2.8 +-0.9, process -8.2, wall not worse; `=0` off): small cuts on the replay's draw
//! path that change nothing recorded
//! (`victory-notes/cpath/per-draw-floor-2026-12-01.md` 4.1, run 961's
//! profile of the pool outside the table walk):
//!
//! - `indirect_split::note`: a program's slot kept per thread, in place of
//!   a global lock and a search of up to 1,024 names on every indirect
//!   dispatch;
//! - the device-removed query in the pass over textures picked by index:
//!   every 64th slot, not every slot.

/// Whether the cuts are on.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_DRAW_QUICK", on)
}
