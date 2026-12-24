//! Writes into a claimed heap's title memory: the memory engine's CPU watches
//! (for heaps the kernel cannot watch) and the maps that keep the runtime's own
//! stores out of them.
//!
//! Invariant: a store noted in an own-store map is one whose record the caller
//! mirrors itself; everything else in the heap is found by the watch.

use super::*;

/// The memory engine's CPU watches of the claimed heaps' title memory (H08;
/// vk-mem WP-M19): (heap, watch), views then samplers.
static CPU_WATCHES: Mutex<[Option<(usize, victory_mem::engine::CpuWatch)>; 2]> =
    Mutex::new([None, None]);

pub(super) fn cpu_watches()
-> MutexGuard<'static, [Option<(usize, victory_mem::engine::CpuWatch)>; 2]> {
    CPU_WATCHES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Appends to `out` the title ranges of the heap at `at` the CPU wrote since
/// the last call (the engine's CPU watch, H08). `false`: the heap has no
/// watch (not claimed, tracked by the kernel, or not placed).
pub(crate) fn take_cpu_writes(at: usize, out: &mut Vec<Range>) -> bool {
    let Some(b) = active() else { return false };
    let w = cpu_watches();
    let Some((_, watch)) = w.iter().flatten().find(|(h, _)| *h == at) else {
        return false;
    };
    // Read the heap's bytes after this returns (vk-mem's contract): a store
    // before the re-arm is in that read, one after faults into the next take.
    b.engine.take_cpu_writes(*watch, out);
    #[cfg(test)]
    out.append(
        &mut tests::INJECTED_CPU_WRITES
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    true
}

/// vk-eliminate-11mb-cpu-watch: the CPU watches' own-store maps (views, then
/// samplers; null: none), leaked `Arc`s ([`heap_made`]).
pub(super) static OWN_WRITES: [std::sync::atomic::AtomicPtr<victory_mem::guard::OwnWrites>; 2] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 2];

/// Own copies whose destination record was not the one its slot last saw
/// (a source the title wrote that no sync had read yet), mirrored by
/// [`own_copied`].
pub(crate) static OWN_COPY_CHANGED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_DESC_CPU_WATCH_OPT` (on unless `=0`; flips with
/// `VICTORY_BENCH_AB`): the runtime's own stores into a CPU-watched title
/// heap (`CopyDescriptorsSimple`, `Create*View`) go through the section's own
/// view, so they neither fault nor send the page to the next take's walk.
/// Off: they store at the title address, as before.
pub(crate) fn own_writes_on() -> bool {
    crate::toggled!("VICTORY_VK_DESC_CPU_WATCH_OPT", on)
}

/// Our own store of `bytes` at title address `at`, which the caller mirrors
/// into victory-vk's heaps itself (a record it made, a copy it mirrors or
/// checks with [`own_copied`]). True: written, past the CPU watch (no fault,
/// nothing for the take or the walk). False: the caller stores all of
/// `bytes` at `at` itself (no watched heap there, a page the card or a
/// texture guard has, or the switch off; pages before such a page may hold
/// their part already, the same bytes).
pub(crate) fn own_write(at: u64, bytes: &[u8]) -> bool {
    if !own_writes_on() {
        return false;
    }
    own_map(at, bytes.len()).is_some_and(|o| write_through(&o, at, bytes))
}

/// An own-store map: one of the `Arc`s [`heap_made`] leaked, borrowed for
/// good (never dropped, so its count never moves).
type OwnMap = std::mem::ManuallyDrop<std::sync::Arc<victory_mem::guard::OwnWrites>>;

/// The own-store map of the heap that `[at, at + len)` lies in whole.
fn own_map(at: u64, len: usize) -> Option<OwnMap> {
    let end = at.saturating_add(len as u64);
    OWN_WRITES.iter().find_map(|p| {
        let o = p.load(std::sync::atomic::Ordering::Acquire);
        if o.is_null() {
            return None;
        }
        // SAFETY: a leaked `Arc` ([`heap_made`]): never freed.
        let o = std::mem::ManuallyDrop::new(unsafe { std::sync::Arc::from_raw(o.cast_const()) });
        let r = o.range();
        (at >= r.start && end <= r.end).then_some(o)
    })
}

/// [`own_write`] through the map already found.
fn write_through(o: &OwnMap, at: u64, bytes: &[u8]) -> bool {
    active().is_some_and(|b| b.engine.write_own(o, at, bytes))
}

/// Our own `CopyDescriptorsSimple` of `len` bytes from `src` to `dst`
/// as [`own_write`] stores: the source is read first (into a buffer of this
/// thread's), then stored. `Some(true)`: copied past the watch; `Some(false)`:
/// copied at the title address from that buffer (a page [`own_write`] leaves
/// to its caller; the source may overlap what it stored); `None`: nothing
/// done, the caller copies.
pub(crate) fn own_copy(dst: u64, src: u64, len: usize) -> Option<bool> {
    if len == 0 || !own_writes_on() {
        return None;
    }
    let map = own_map(dst, len)?;
    std::thread_local! {
        static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    BUF.try_with(|b| {
        let mut b = b.try_borrow_mut().ok()?;
        b.clear();
        b.reserve(len);
        // SAFETY: the title's source slots, `len` bytes (as the plain copy
        // reads them); the buffer has room for them.
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const u8, b.as_mut_ptr(), len);
            b.set_len(len);
        }
        if write_through(&map, dst, &b) {
            return Some(true);
        }
        // SAFETY: the title's destination slots, `len` bytes (as the plain
        // copy writes them); the buffer is ours.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, len) };
        Some(false)
    })
    .ok()
    .flatten()
}

/// After an own copy ([`own_copy`]) that [`copy_views`] took: what the page
/// walk would have done for its `count` destination slots at `dst` (`ends`'
/// `to`; `step` bytes each), which no fault sends it to now. A slot whose record is the
/// one it last saw re-stamps its texture's use (residency); one whose record
/// is not (the copy carried a source's last-seen record, but the title wrote
/// that source since and no sync has read it yet) is mirrored from its bytes
/// now ([`sync_record_with_snap`]).
pub(crate) fn own_copied(ends: &CopyEnds<'_>, dst: u64, count_: u32, step: u64) {
    let Some((heap, to)) = ends.to else {
        return;
    };
    // Wave H2b: hoist heap claim/table/residency lookups out of the per-slot
    // loop and fast-check `meta.seen == fp` inline (99.996% of copied slots
    // match `seen` and never need `sync_record_with_snap`).
    let samplers = heap.samplers();
    let t = table(samplers);
    let resid = !samplers && crate::vk_tex::residency_on();
    let frame = if resid {
        crate::frame::current() as u32
    } else {
        0
    };
    let tag = crate::descriptor::VIEW_TAG;
    let mut last_use = 0u32;
    let mut changed = 0u64;
    let arch = active().filter(|b| !samplers && arch_a::on(b).is_some());
    for i in 0..count_ {
        let slot = to + i;
        // True Architecture A: a slot the card owns was staged by the copy.
        if let Some(b) = arch
            && arch_a::gpu_owned(b, slot)
        {
            continue;
        }
        let words = crate::descriptor::record_words(dst + u64::from(i) * step);
        if let Some(meta) = t.slots.get(slot as usize)
            && meta.seen.load(Relaxed) == fingerprint(words)
        {
            if resid && words[0] == tag {
                let id = meta.tex.load(Relaxed);
                if id != 0 && id != last_use {
                    crate::vk_tex::note_use(victory_mem::TextureId(id), frame);
                    last_use = id;
                }
            }
            continue;
        }
        let mut record = [0u8; 12];
        for (k, w) in words.iter().enumerate() {
            record[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        if sync_record_with_snap(heap, slot, &record, None) {
            changed += 1;
        }
    }
    if changed != 0 {
        OWN_COPY_CHANGED.fetch_add(changed, Relaxed);
    }
}
