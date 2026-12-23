//! Title memory by address under vk (vk-lead 12-03; design note
//! `vk/mem-path-design-2026-12-03.md`; the pure part is
//! `victory_vk::mempath`): the card buffers and heap slots that the translated
//! shaders of the memory-directory path read (`victory_shader::emit::SLOT_MEMORY`,
//! `SLOT_FAULTS`, `USER_MEMORY_BASE`). The D3D12 host's `memory.rs` does this
//! with host copies; under vk the title memory is already on the card, in the
//! arenas of the address table, so:
//!
//! - the **directory** (16 MiB, host-visible) is filled from the range table
//!   whenever the backend's `AddrTable` snapshot changes (`Arc::ptr_eq`);
//! - copy `n`'s view is a storage-buffer descriptor of arena window `n` at
//!   heap slot `NULL_VIEW_SLOT + n` (the run past the title's slots; slot
//!   `NULL_VIEW_SLOT` is the null every page without a copy reads);
//! - the **faults** buffer (16 KiB) takes the pages shaders found empty; read
//!   once a frame for the log only (every homed page already has its copy).
//!
//! Writes (phase 1, agreed with vk-mem 12-03): a stage that can store through
//! the path names as GPU writes the 4 MiB windows around each title address
//! its root arguments give (root views; root-constant pairs and 256-byte-unit
//! constants, as the D3D12 host), clipped to the address's home. Phase 2 (the
//! shader's own list of written pages, claimed after the list ran with
//! vk-mem's `Engine::claim_written`) replaces it.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use ash::vk;
use victory_decode::root::Root;
use victory_mem::Range;
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::desc::{BufferDesc, NULL_VIEW_SLOT};
use victory_vk::device::Buf;
use victory_vk::mempath::{FillStats, MEMORY_FAULTS, MEMORY_PAGES, PAGE, RUN, Windows, fill};

/// The window around a named address (as the D3D12 host's `CELL`).
const CELL: u64 = 4 << 20;

/// What a call binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ready {
    /// Device address of the directory (`t<SLOT_MEMORY>`).
    pub directory: u64,
    /// Device address of the faults buffer (`u<SLOT_FAULTS>`).
    pub faults: u64,
    /// The user-data word `USER_MEMORY_BASE`: the run's null slot.
    pub base: u32,
}

/// Bytes of the directory and of the faults buffer.
pub(crate) const DIRECTORY_BYTES: u64 = MEMORY_PAGES as u64 * 8;
pub(crate) const FAULTS_BYTES: u64 = MEMORY_FAULTS as u64 * 4;

struct State {
    directory: Buf,
    faults: Buf,
    windows: Windows,
    /// Windows whose views are in the heap.
    viewed: u32,
    /// The AddrTable the directory was filled from.
    seen: Option<Arc<AddrTable>>,
    /// The generation of the named ranges it was filled with.
    named_gen: u64,
    /// The frame the faults were last read in.
    frame: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// `[calls bound, directory fills, pages filled, windows, fault pages seen,
/// windows named as written, bytes named as written]` (the per-600 line).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const BOUND: usize = 0;
const FILLS: usize = 1;
const PAGES: usize = 2;
const WINDOWS: usize = 3;
const FAULTS: usize = 4;
const NAMED: usize = 5;
const NAMED_BYTES: usize = 6;

pub(crate) fn counts() -> [u64; 7] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

/// Arenas [`bind_homes`] bound.
static BOUND_ARENAS_N: AtomicU64 = AtomicU64::new(0);

/// The frame of the first directory fill (`u64::MAX`: none yet).
static FIRST_FILL: AtomicU64 = AtomicU64::new(u64::MAX);

/// mp3b (run 1160: the scene load still read empty bounds with the path
/// bound): the path's counters next to the engine's copy-back counts, every
/// 60 frames for 600 frames after the first directory fill (at an Execute).
pub(crate) fn log_after_fill() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let first = FIRST_FILL.load(Relaxed);
    if first == u64::MAX {
        return;
    }
    let since = crate::frame::current().saturating_sub(first);
    if since > 600 {
        return;
    }
    let bucket = since / 60 + 1;
    if LAST.fetch_max(bucket, Relaxed) >= bucket {
        return;
    }
    log_line("after the first fill");
}

/// The line: the path's counters, then the engine's copy-backs (pages the
/// card owns or is handing back, pages fetched, fetch faults) and
/// `claim_written`'s skips.
pub(crate) fn log_line(reason: &str) {
    let c = counts();
    let first = FIRST_FILL.load(Relaxed);
    let Some(b) = crate::backend::vk() else {
        return;
    };
    let own = b.engine.owners.counters();
    let guard = b.engine.guards.counters();
    let claim = b.engine.claim_written_counters();
    // DirectStorage's writes through views of ours (`VICTORY_VK_DS_ACQUIRE`).
    let ds = victory_mem::engine::ds_acquire_counters();
    tracing::info!(
        reason,
        frame = crate::frame::current(),
        first_fill_frame = (first != u64::MAX).then_some(first),
        bound = c[BOUND],
        fills = c[FILLS],
        pages = c[PAGES],
        windows = c[WINDOWS],
        arenas_bound = BOUND_ARENAS_N.load(Relaxed),
        faults = c[FAULTS],
        named = c[NAMED],
        named_mb = c[NAMED_BYTES] >> 20,
        gpu_owned = own.gpu_owned,
        fetching = own.fetching,
        fetched = own.fetched,
        own_refused = own.refused,
        writes_while_fetching = own.writes_while_fetching,
        ds_acquire_on = victory_mem::engine::ds_acquire_on(),
        ds_acquire_fast = ds[victory_mem::engine::DS_FAST],
        ds_acquire_card = ds[victory_mem::engine::DS_CARD],
        ds_acquire_cleared = ds[victory_mem::engine::DS_CLEARED],
        ds_acquire_fetched = ds[victory_mem::engine::DS_FETCHED],
        ds_acquire_wait = ds[victory_mem::engine::DS_WAITED],
        ds_acquire_failed = ds[victory_mem::engine::DS_FAILED],
        fetch_faults = guard.fetch_faults,
        write_faults = guard.write_faults,
        guarded_pages = guard.guarded_pages,
        claim_remapped = claim.remapped,
        claim_unbacked = claim.unbacked,
        cb_blocks_copied = victory_vk::mem::copyback::BLOCKS_COPIED.load(Relaxed),
        cb_blocks_left = victory_vk::mem::copyback::BLOCKS_LEFT.load(Relaxed),
        cb_whole_pages = victory_vk::mem::copyback::WHOLE_PAGES.load(Relaxed),
        cb_kept_runs = victory_vk::mem::copyback::KEPT_RUNS.load(Relaxed),
        card_base_pages = victory_vk::mem::cardbase::COUNTS[0].load(Relaxed),
        card_base_at_retire = victory_vk::mem::cardbase::COUNTS[1].load(Relaxed),
        card_base_at_copyback = victory_vk::mem::cardbase::COUNTS[2].load(Relaxed),
        card_base_failed = victory_vk::mem::cardbase::COUNTS[3].load(Relaxed),
        card_base_stock = %format_args!(
            "taken={} kept={} made={} left_unretired={}",
            victory_vk::mem::cardbase::STOCK_COUNTS[0].load(Relaxed),
            victory_vk::mem::cardbase::STOCK_COUNTS[1].load(Relaxed),
            victory_vk::mem::cardbase::STOCK_COUNTS[2].load(Relaxed),
            victory_vk::mem::cardbase::STOCK_COUNTS[3].load(Relaxed)
        ),
        cb_verify_changed = victory_vk::mem::copyback::VERIFY_WORDS[0].load(Relaxed),
        cb_verify_ptr_lost = victory_vk::mem::copyback::VERIFY_WORDS[1].load(Relaxed),
        claim_audit_pages = victory_vk::mem::release::CLAIM_AUDIT[0].load(Relaxed),
        claim_audit_stale = victory_vk::mem::release::CLAIM_AUDIT[1].load(Relaxed),
        claim_audit_blocks = victory_vk::mem::release::CLAIM_AUDIT[2].load(Relaxed),
        "vk memory path: counters and the engine's copy-backs"
    );
}

/// The title crashed: the line once, from a thread of its own, waited for
/// at most 2 s (a counter lock the crashing thread holds costs no more).
pub(crate) fn log_at_crash() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if DONE.swap(true, Relaxed) || crate::backend::vk().is_none() {
        return;
    }
    crate::vk_hostmem::run_lines(true, std::time::Duration::from_secs(2), || {
        log_line("title crash")
    });
}

/// The first 64 distinct phase-1 windows, with the shader that named them
/// (a crash's address can be looked up against them).
pub(crate) fn say_named(windows: &[Range], shader: &str) {
    static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if FULL.load(Relaxed) {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    for r in windows {
        if seen.len() >= 64 {
            FULL.store(true, Relaxed);
            return;
        }
        if seen.contains(&r.start) {
            continue;
        }
        seen.push(r.start);
        tracing::info!(
            shader,
            start = format_args!("{:#x}", r.start),
            end = format_args!("{:#x}", r.end),
            "vk memory path: phase 1 names a window as written (first 64)"
        );
    }
}

/// `VICTORY_VK_MEMORY_PATH=0`: calls of the path stay skipped, as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MEMORY_PATH").map_or(true, |v| v != "0"))
}

impl State {
    fn new(b: &Backend) -> Option<State> {
        let make = |len: u64| {
            b.dev
                .buffer(
                    len,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
                .map_err(|e| tracing::error!(error = %e, len, "vk memory path: no buffer"))
                .ok()
        };
        let directory = make(DIRECTORY_BYTES)?;
        let faults = make(FAULTS_BYTES)?;
        directory.words().fill(0);
        faults.words().fill(0);
        // Main 12-03 (runs 1226-1230: reads at low card addresses no binding
        // ever held): the run's slots held the heap's default, the *sampled
        // image* null, which a storage read takes as a buffer at a garbage
        // address (r1u's rule: a slot holds the kind the shader reads). A page
        // with no copy reads slot 0 of the run, so every one of them could
        // fault; they hold the storage null now (reads 0, stores dropped).
        for n in 0..RUN {
            if let Err(e) = b
                .heap
                .write_null(NULL_VIEW_SLOT + n, victory_vk::desc::NullKind::Storage)
            {
                tracing::error!(error = %e, n, "vk memory path: a run slot's storage null was refused");
            }
        }
        let range = u64::from(b.dev.props.limits.max_storage_buffer_range);
        // Main 12-03 (runs 1226-1231: device faults at 0x4e54000..0x5ffb000,
        // a 16 MiB-wide spread, "no binding ever held it"): where the
        // directory (16 MiB) and the faults buffer are.
        tracing::info!(
            max_storage_buffer_range = range,
            directory = format_args!(
                "{:#x}..{:#x}",
                directory.address,
                directory.address + DIRECTORY_BYTES
            ),
            faults = format_args!("{:#x}", faults.address),
            "vk memory path: a shader reads or writes title memory by address"
        );
        Some(State {
            directory,
            faults,
            windows: Windows::new(range),
            viewed: 0,
            seen: None,
            named_gen: 0,
            frame: u64::MAX,
        })
    }

    /// Refills the directory from `table` (every entry anew: homes that went
    /// leave none behind), then writes the views of newly numbered windows.
    fn refill(&mut self, b: &Backend, table: &Arc<AddrTable>) {
        let dir = self.directory.words();
        dir.fill(0);
        // Diagnostic (main 12-03): D3D12's directory holds only the UAV
        // buffers root arguments name (`memory.rs map`, run 1115 never
        // numbered 64 copies); vk's holds every home. `=1` leaves it empty:
        // the path's reads give 0 and its stores drop, as D3D12 mostly does.
        static EMPTY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let empty =
            *EMPTY.get_or_init(|| std::env::var("VICTORY_VK_MEMORY_EMPTY").is_ok_and(|v| v == "1"));
        let homes = if empty {
            Vec::new()
        } else if dir_named() {
            named_homes(table)
        } else {
            table.homes()
        };
        self.named_gen = DIR_NAMED.lock().unwrap_or_else(|e| e.into_inner()).1;
        let st: FillStats = fill(dir, &homes, |a| table.arena_size(a), &mut self.windows);
        COUNTS[FILLS].fetch_add(1, Relaxed);
        let _ = FIRST_FILL.compare_exchange(u64::MAX, crate::frame::current(), Relaxed, Relaxed);
        COUNTS[PAGES].store(st.pages, Relaxed);
        for n in self.viewed + 1..=self.windows.len() {
            let Some(w) = self.windows.get(n) else {
                continue;
            };
            let Some(a) = table.arena_vk(w.arena) else {
                continue;
            };
            let d = BufferDesc::Storage {
                address: a.address + w.start,
                len: w.len,
                writable: true,
            };
            if let Err(e) = b.heap.write_buffer(&b.dev, NULL_VIEW_SLOT + n, &d, None) {
                tracing::error!(error = %e, n, "vk memory path: a window's view was refused");
            }
        }
        self.viewed = self.windows.len();
        COUNTS[WINDOWS].store(u64::from(self.viewed), Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::info!(
                homes = homes.len(),
                ?st,
                windows = self.viewed,
                "vk memory path: the directory filled from the range table (first 16 said)"
            );
        }
        self.seen = Some(table.clone());
    }

    /// The pages shaders found empty since the last frame: counted, said.
    fn take_faults(&mut self) {
        let words = self.faults.words();
        let mut pages = Vec::new();
        for w in words.iter_mut().skip(1) {
            // SAFETY: `w` is a dword of our host-coherent mapping; the card
            // may be writing it (a number missed now comes again next frame).
            let page = unsafe { std::ptr::read_volatile(w) };
            if page != 0 {
                pages.push(page);
                // SAFETY: as above.
                unsafe { std::ptr::write_volatile(w, 0) };
            }
        }
        if pages.is_empty() {
            return;
        }
        COUNTS[FAULTS].fetch_add(pages.len() as u64, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 32 {
            tracing::warn!(
                pages = pages.len(),
                first = format_args!("{:#x}", u64::from(pages[0]) * PAGE),
                "vk memory path: shaders touched title pages with no copy (no home in the range table): those reads gave 0, the stores were dropped"
            );
        }
    }
}

/// Before a call whose shader reads title memory by address: the directory
/// up to date with `table`, the copies' views in the heap. `None` if the
/// buffers cannot be made (the call is then skipped).
pub(crate) fn ready(b: &Backend, table: &mut Arc<AddrTable>) -> Option<Ready> {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let filled = |s: &State| s.seen.as_ref().is_some_and(|t| Arc::ptr_eq(t, table));
    if !guard.as_ref().is_some_and(filled) {
        // Outside the lock: the arena glue's hook imports memory.
        drop(guard);
        bind_homes(b, table);
        guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    }
    if guard.is_none() {
        *guard = State::new(b);
    }
    let s = guard.as_mut()?;
    let frame = crate::frame::current();
    if s.frame != frame {
        s.frame = frame;
        s.take_faults();
    }
    let generation = DIR_NAMED.lock().unwrap_or_else(|e| e.into_inner()).1;
    if !s.seen.as_ref().is_some_and(|t| Arc::ptr_eq(t, table)) || s.named_gen != generation {
        s.refill(b, table);
    }
    COUNTS[BOUND].fetch_add(1, Relaxed);
    Some(Ready {
        directory: s.directory.address,
        faults: s.faults.address,
        base: NULL_VIEW_SLOT,
    })
}

/// mp3b (run 1160, and the card test's red: `arena sizes [None]`): an
/// arena gets its Vulkan object only when a view resolves into it, so a
/// home the path reaches by address alone had no copy, its loads read 0 and
/// its stores were dropped. Before a fill, each arena with a home and no
/// object is bound through the resolver (the hook, once per arena), into
/// `table`. Counted in [`BOUND_ARENAS_N`].
fn bind_homes(b: &Backend, table: &mut Arc<AddrTable>) {
    let mut arenas: Vec<(victory_mem::ArenaId, u64)> = Vec::new();
    for (r, arena, _) in table.homes() {
        if table.arena_size(arena).is_none() && !arenas.iter().any(|&(a, _)| a == arena) {
            arenas.push((arena, r.start));
        }
    }
    for (arena, at) in arenas {
        if b.resolve(table, at, None).is_ok() {
            BOUND_ARENAS_N.fetch_add(1, Relaxed);
        } else {
            tracing::debug!(
                arena = arena.0,
                "vk memory path: a home's arena could not be bound"
            );
        }
    }
}

/// The title addresses a call's root arguments give (the D3D12 host's rule):
/// root views; a root constant followed by one of 1..=0xFF (bits 32-39) with
/// the first at least 64 KiB; a root constant at least 2^24 taken in 256-byte
/// units.
pub(crate) fn named_addresses(roots: &[Root]) -> Vec<u64> {
    let mut out = Vec::new();
    for root in roots {
        match root {
            Root::View(a) => out.push(*a),
            Root::Constants(values) => {
                for (i, &c) in values.iter().enumerate() {
                    if let Some(&high) = values.get(i + 1)
                        && (1..=0xFF).contains(&high)
                        && c >= 0x1_0000
                    {
                        out.push(u64::from(c) | u64::from(high) << 32);
                    }
                    if c >= 0x0100_0000 {
                        out.push(u64::from(c) << 8);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Phase 1's write naming: for each address, the 4 MiB window around it and
/// the one after, clipped to the address's home (`None` for an address with
/// no home). Merged where they touch.
pub(crate) fn written_windows(table: &AddrTable, addresses: &[u64]) -> Vec<Range> {
    // Diagnostic (main 12-03, runs 1160-1164): D3D12's rule, every home
    // named, so writes through pointers the shader reads from memory are
    // claimed too. Slow; it tells whether phase 2 is what the scene load
    // lacks.
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ALL.get_or_init(|| std::env::var("VICTORY_VK_MEMORY_NAME_ALL").is_ok_and(|v| v == "1")) {
        let mut homes: Vec<Range> = table.homes().into_iter().map(|(r, _, _)| r).collect();
        homes.sort_by_key(|r| r.start);
        return homes;
    }
    let mut out: Vec<Range> = Vec::new();
    for &a in addresses {
        let Some((home, _)) = table.ranges().lookup(a) else {
            continue;
        };
        let start = (a & !(CELL - 1)).max(home.start);
        let end = ((a & !(CELL - 1)) + 2 * CELL).min(home.end);
        if start < end {
            out.push(Range { start, end });
        }
    }
    out.sort_by_key(|r| r.start);
    let mut merged: Vec<Range> = Vec::with_capacity(out.len());
    for r in out {
        match merged.last_mut() {
            Some(m) if r.start <= m.end => m.end = m.end.max(r.end),
            _ => merged.push(r),
        }
    }
    merged
}

/// `VICTORY_VK_MEMORY_DIR`: `named` (default since main 12-03) or `all`.
/// D3D12's directory holds only the copies root arguments named (`memory.rs`:
/// a title buffer's copy, or the 4 MiB window outside buffers, and the next
/// window); pages nothing named read 0. vk's held every home, so the title's
/// ray walks (shader b48d48f8304e5bd3) followed stale pointers in structures
/// the builder (off) never rebuilt: device lost on a read of unbacked memory
/// (runs 1218, 1220, 1223); run 1221, an empty directory, ran clean.
fn dir_named() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MEMORY_DIR").as_deref() != Ok("all"))
}

/// The named ranges (merged, sorted) and their generation (bumped on growth).
static DIR_NAMED: Mutex<(Vec<Range>, u64)> = Mutex::new((Vec::new(), 0));

/// Before a call of the path: what its root arguments name joins the
/// directory (`ready` then refills it), as D3D12 makes it ready before the
/// dispatch. Ranges only ever join.
pub(crate) fn name_for_directory(table: &AddrTable, addresses: &[u64]) {
    if !dir_named() || addresses.is_empty() {
        return;
    }
    let mut add = written_windows(table, addresses);
    for &a in addresses {
        if let Some((s, len)) = crate::title_buffers::extent(a) {
            add.push(Range {
                start: s,
                end: s + len,
            });
        }
    }
    if add.is_empty() {
        return;
    }
    let mut g = DIR_NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let covered = |r: &Range, have: &[Range]| {
        let i = have.partition_point(|h| h.end <= r.start);
        have.get(i)
            .is_some_and(|h| h.start <= r.start && h.end >= r.end)
    };
    if add.iter().all(|r| covered(r, &g.0)) {
        return;
    }
    let mut all = std::mem::take(&mut g.0);
    all.extend(add);
    all.sort_by_key(|r| r.start);
    let mut merged: Vec<Range> = Vec::with_capacity(all.len());
    for r in all {
        match merged.last_mut() {
            Some(m) if r.start <= m.end => m.end = m.end.max(r.end),
            _ => merged.push(r),
        }
    }
    g.0 = merged;
    g.1 += 1;
}

/// The homes cut to the named ranges, as `fill` takes them.
fn named_homes(table: &AddrTable) -> Vec<(Range, victory_mem::ArenaId, u64)> {
    let named = DIR_NAMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .clone();
    let mut out = Vec::new();
    for r in named {
        for (hr, h) in table.ranges().overlapping(r) {
            let start = hr.start.max(r.start);
            let end = hr.end.min(r.end);
            if start < end {
                out.push((Range { start, end }, h.arena, h.offset + (start - hr.start)));
            }
        }
    }
    out
}

/// Counts phase 1's named windows.
pub(crate) fn count_named(windows: &[Range]) {
    COUNTS[NAMED].fetch_add(windows.len() as u64, Relaxed);
    let bytes: u64 = windows.iter().map(|r| r.end - r.start).sum();
    COUNTS[NAMED_BYTES].fetch_add(bytes, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    // The root arguments that give title addresses: views, constant pairs (low dword, then
    // bits 32-39) and constants in 256-byte units; small constants give none.
    #[test]
    fn vk_cpu_root_arguments_name_title_addresses_as_the_d3d12_host_reads_them() {
        let roots = [
            Root::View(0x5_1234_5000),
            Root::Constants(vec![0x2000_0000, 0x05, 7, 0x10]),
            Root::Constants(vec![3, 4]),
        ];
        let got = named_addresses(&roots);
        assert!(got.contains(&0x5_1234_5000));
        assert!(got.contains(&0x5_2000_0000), "a pair: {got:x?}");
        assert!(got.contains(&(0x2000_0000u64 << 8)), "256-byte units");
        assert_eq!(got.len(), 3, "{got:x?}");
    }
}
