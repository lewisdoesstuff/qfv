//! Black mirrors, guard 2 (vodka PR #3271 / #3543): the mirror's TAA
//! (`77f4be0b85760239`) reads a constant buffer through graphics root
//! table 1, entry 6. Should the title ever leave a zero-address CBV there,
//! the pass reads zeros and the mirror goes black. This only says so: the
//! first time with the record's words, then at every power of two of the
//! count (`VICTORY_VK_MIRROR_CBV_CHECK`, default on; `=0` off).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_decode::root::Root;

use crate::object::This;

/// The mirror TAA program's hash prefix.
const MIRROR_TAA: &str = "77f4be0b85760239";
/// The graphics root parameter holding the table, and the entry in it.
const ROOT: usize = 1;
const ENTRY: u64 = 6;
/// Bytes per view record (`descriptor::increment` of view heaps).
const RECORD: u64 = 32;

/// `[draws of the program checked, zero-address CBVs found]`.
pub(crate) static MIRROR_CBV: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// The last pipeline asked about on this thread and whether it runs
    /// the mirror TAA (consecutive draws mostly share a pipeline).
    static LAST: Cell<(usize, bool)> = const { Cell::new((0, false)) };
}

fn on() -> bool {
    crate::toggled!("VICTORY_VK_MIRROR_CBV_CHECK", on)
}

/// Whether pipeline `this` has a stage of the mirror TAA.
fn is_mirror_taa(this: This) -> bool {
    let key = this as usize;
    LAST.with(|l| {
        let (p, yes) = l.get();
        if p == key {
            return yes;
        }
        let yes = crate::pipeline::shaders_of(this)
            .iter()
            .any(|s| s.hash.starts_with(MIRROR_TAA));
        l.set((key, yes));
        yes
    })
}

/// At a draw of pipeline `this` with graphics roots `roots` under the
/// bound heaps `heaps`: checks entry 6 of root table 1.
pub(crate) fn check(this: This, roots: &[Root], heaps: &[usize; 2]) {
    if this.is_null() || !is_mirror_taa(this) || !on() {
        return;
    }
    MIRROR_CBV[0].fetch_add(1, Ordering::Relaxed);
    let Some(&Root::Table(table)) = roots.get(ROOT) else {
        return;
    };
    let at = table.wrapping_add(ENTRY * RECORD);
    // Only a record inside a bound view heap is read
    // (`descriptor::record_words` reads the address as given).
    let inside = heaps
        .iter()
        .filter(|&&h| h != 0)
        .map(|&h| crate::descriptor::heap(h as This))
        .filter(|h| !h.samplers())
        .any(|h| h.index(table).is_some() && h.index(at).is_some());
    if !inside {
        return;
    }
    let words = crate::descriptor::record_words(at);
    let Some((address, size)) = crate::descriptor::constant_addr_size(words) else {
        return;
    };
    if address != 0 {
        return;
    }
    let n = MIRROR_CBV[1].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            zero_cbvs = n,
            draws = MIRROR_CBV[0].load(Ordering::Relaxed),
            size,
            words = format_args!("{:08x} {:08x} {:08x}", words[0], words[1], words[2]),
            frame = crate::frame::current(),
            "vk: the mirror TAA (77f4be0b85760239) binds a zero-address CBV at graphics root table {ROOT} entry {ENTRY} (black mirror; VICTORY_VK_MIRROR_CBV_CHECK)"
        );
    }
}
