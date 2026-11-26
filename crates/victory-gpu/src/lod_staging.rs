//! Cheaper staging for textures streamed level by level
//! (`VICTORY_LOD_STAGING`; on by default since base30, run 274: the opening
//! cinematic 4.45 -> 5.18 fps against run 271; `=0` turns it off).
//!
//! With levels on demand (`crate::tiles`) the title's streaming bursts cost
//! twice what they cost without (run 258 against 260, the opening
//! cinematic: long frames of 694 ms against 418, 155 staging buffers made
//! per long frame against 33, texture refreshes 62 ms against 31). Two of
//! the costs are ours, not the title's:
//!
//! - A staging buffer is laid out as the whole texture, its large levels
//!   too (zeros while the title does not hold them), and only buffers of
//!   up to 8 MiB went back to the pool of spare ones
//!   (`crate::texture::staging_buffer`): a large streamed texture got a
//!   buffer made for it every time. With the switch, buffers of up to
//!   32 MiB are pooled, and up to 512 MiB kept spare (unless
//!   `VICTORY_STAGING_POOL_MB` says otherwise).
//! - Every detiling wrote zeros over every level the title does not hold
//!   (`Staging::detile`), the large ones included, on the submitting
//!   thread, though a staging buffer starts all zeros (made, or taken
//!   spare and zeroed) and such a level was zeros already unless the
//!   title held it once. With the switch a staging buffer remembers which
//!   levels a detiling wrote ([`Written`]) and writes zeros over those
//!   alone, when the title no longer holds them.
//!
//! The frame line ([`line`]) says what the pool and the fills did either
//! way, so a run without the switch measures the same things.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // On by default since base30 (run 274), but not in tests; `=0` off.
        let on = match std::env::var("VICTORY_LOD_STAGING").as_deref() {
            Ok("0") => false,
            Ok(_) => true,
            Err(_) => !cfg!(test),
        };
        if on {
            tracing::info!(
                "staging buffers of up to 32 MiB are pooled, and a staging buffer's levels are zeroed only where a detiling \
                 wrote them (VICTORY_LOD_STAGING=1)"
            );
        }
        on
    })
}

/// The largest staging buffer the pool takes back.
pub(crate) fn pooled_most(usual: u64) -> u64 {
    if on() { usual.max(32 << 20) } else { usual }
}

/// The most bytes kept spare when `VICTORY_STAGING_POOL_MB` says nothing.
pub(crate) fn spare_most(usual: u64) -> u64 {
    if on() { usual.max(512 << 20) } else { usual }
}

/// The levels of a staging buffer a detiling wrote, a bit a level (its
/// other levels are zeros); levels past 32 are never left out.
#[derive(Default)]
pub(crate) struct Written(AtomicU32);

impl Written {
    /// Level `mip` is not the title's: whether its bytes in the staging
    /// buffer must be written with zeros now. Without the switch: always.
    pub(crate) fn zero(&self, mip: u32, bytes: usize) -> bool {
        self.zero_as(on(), mip, bytes)
    }

    fn zero_as(&self, on: bool, mip: u32, bytes: usize) -> bool {
        if mip >= 32 || !on {
            add(Count::Zeroed, bytes as u64);
            return true;
        }
        let was = self.0.fetch_and(!(1 << mip), Relaxed) & (1 << mip) != 0;
        add(
            if was { Count::Zeroed } else { Count::NotZeroed },
            bytes as u64,
        );
        was
    }

    /// Level `mip` was detiled into the staging buffer.
    pub(crate) fn wrote(&self, mip: u32) {
        if mip < 32 {
            self.0.fetch_or(1 << mip, Relaxed);
        }
    }
}

/// What the frame line counts.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Staging buffers taken from the spare ones.
    Reused,
    /// Made because none of their size was spare.
    MadeNoneSpare,
    /// Made because they are larger than the pool takes.
    MadeTooLarge,
    /// Their bytes, the last two.
    MadeBytes,
    /// Bytes of levels written with zeros by detilings, and left alone.
    Zeroed,
    NotZeroed,
    /// Released staging buffers let go for good as the pool had no room
    /// for them, and their bytes.
    ThrownAway,
    ThrownBytes,
    /// Spare buffers let go to make room for a released one of a size
    /// asked for more lately (`VICTORY_STAGING_EVICT`), and their bytes.
    Evicted,
    EvictedBytes,
    /// Slab heaps made, staging buffers placed in them, and slab heaps let
    /// go (`VICTORY_STAGING_SLABS`).
    SlabHeaps,
    SlabPlaced,
    SlabHeapsGone,
}

static COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

pub(crate) fn add(what: Count, n: u64) {
    COUNTS[what as usize].fetch_add(n, Relaxed);
}

/// The line per frame, with the late-wait lines.
pub(crate) fn line(frames: f64) {
    let c = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "texture staging per frame (VICTORY_LOD_STAGING={}): {:.1} taken spare, {:.1} made as none of the size was spare, \
         {:.1} made as larger than the pool takes ({:.1} MB made in all); {:.1} thrown away as the pool was full ({:.1} MB), \
         {:.1} spare ones of sizes asked for less lately let go for a released one ({:.1} MB; VICTORY_STAGING_EVICT={}); \
         {:.1} placed in slab heaps, {:.2} slab heaps made, {:.2} let go, slab heaps now {:.0} MB (VICTORY_STAGING_SLABS={}); \
         levels not the title's written with zeros {:.1} MB, left as zeros {:.1} MB",
        u8::from(on()),
        c[0],
        c[1],
        c[2],
        c[3] / 1e6,
        c[6],
        c[7] / 1e6,
        c[8],
        c[9] / 1e6,
        u8::from(crate::texture::evict_on()),
        c[11],
        c[10],
        c[12],
        crate::texture::slab_heap_bytes() as f64 / 1e6,
        u8::from(crate::texture::slabs_on()),
        c[4] / 1e6,
        c[5] / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::Written;
    use std::sync::atomic::Ordering::Relaxed;

    /// With the switch a level is zeroed only if a detiling wrote it since
    /// it was last zeroed; without it, always.
    #[test]
    fn written_levels_are_the_ones_to_zero() {
        let w = Written::default();
        // A fresh staging buffer is zeros: nothing to write.
        assert!(!w.zero_as(true, 0, 16));
        w.wrote(0);
        w.wrote(3);
        assert_eq!(w.0.load(Relaxed), 0b1001);
        assert!(w.zero_as(true, 3, 16));
        assert!(!w.zero_as(true, 3, 16), "zeroed already");
        assert_eq!(w.0.load(Relaxed), 0b0001);
        // Off: always, the bits left alone; past 32 levels: always.
        assert!(w.zero_as(false, 5, 16));
        assert!(w.zero_as(true, 40, 16));
        assert_eq!(w.0.load(Relaxed), 0b0001);
        w.wrote(40);
        assert_eq!(w.0.load(Relaxed), 0b0001);
    }
}
