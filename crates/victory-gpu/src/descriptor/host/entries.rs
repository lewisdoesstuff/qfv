//! `VICTORY_SLOT_VIEW=1` (structural review 11-27 item 2b-1;
//! design-2b-slot-lookup-2026-11-27.md): the host slots below `count` of a
//! view heap are **entries**, one per distinct 32-byte title record, not one
//! per title slot. Shaders that pick a view from the heap read the entry of
//! its title slot from the host's table (`SLOT_VIEW_AT` in the strides
//! buffer, `victory_shader::emit::shader::SLOT_VIEW_AT`) and index the heap
//! with it. A record the title copies into a slot is then a table dword
//! when its entry exists already (some 190k records looked at a frame, 11k
//! of them new to their slot, mostly records other slots hold too); only a
//! record new to every slot is made, by the host heap's usual per-slot
//! bookkeeping keyed by the entry, from the entry's own copy of the record.
//!
//! An entry no title slot names any more is made null and reused only once
//! every submission begun while it was named has run.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use super::super::VIEW_TAG;
use super::HostHeap;

/// Whether host slots are entries (the translator reads the same switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::slot_view_on()
}

/// `VICTORY_SLOT_VIEW_IDENTITY=1` (diagnostic, with `VICTORY_SLOT_VIEW=1`):
/// shaders read the host's table as with entries, but the host mirrors
/// title slots one to one as without them and the table names each slot
/// itself. Tells a fault of the entries (the host side) from one of the
/// table's reads (the translator's side).
pub(crate) fn identity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SLOT_VIEW_IDENTITY").is_some_and(|v| v == "1");
        if on && self::on() {
            tracing::warn!(
                "VICTORY_SLOT_VIEW_IDENTITY=1: host slots are title slots and the slot table names each itself (diagnostic)"
            );
        }
        on
    })
}

/// Bytes of a record.
const RECORD: usize = 32;

/// `VICTORY_RECORD_INDEX=1` with entries (C2/R2, cpath/C2-RECORD-INDEX.md
/// §10): each record of ours in a shader-visible view heap carries, in
/// dword 3, its entry and the entry's generation
/// (`victory_shader::emit::RECORD_INDEX_BITS`), which shaders read from the
/// heap's title memory on the card (`crate::c4push`) and check against the
/// generation table (`RECORD_GEN_AT` in the strides buffer). Entries are
/// then keyed by dwords 0-2 alone (the view), and dword 3 is set here,
/// where every record that lands in such a heap is seen.
pub(crate) fn records_on() -> bool {
    on() && victory_shader::emit::record_index_on()
}

/// The host index bits of a record's dword 3.
const INDEX_MASK: u32 = (1 << victory_shader::emit::RECORD_INDEX_BITS) - 1;
/// The last generation; the next is 1 again (0 is never given).
const GEN_LAST: u16 = (1 << victory_shader::emit::RECORD_GEN_BITS) - 1;

/// What entries are keyed by: the whole record, or with [`records_on`]
/// its dwords 0-2 (the rest zero: dword 3 is ours, 4-7 unused).
fn keyed(record: &[u8; RECORD]) -> [u8; RECORD] {
    // `VICTORY_RECORD_VIEWS`: the card reads dwords 0-2 alone, so records
    // equal in them share an entry (and a bucket of the map).
    if !records_on() && !super::record_views::on() {
        return *record;
    }
    let mut r = [0u8; RECORD];
    r[..12].copy_from_slice(&record[..12]);
    r
}

/// Whether `record` is all a record of ours that names a live view, so
/// that dword 3 may be written: our tag, words 1-2 a view that is there,
/// and dwords 4-7 zero, as `descriptor::record` writes them and the title
/// copies them. Run 677: the title reused memory in a live view heap for a
/// list node whose first bytes kept a stale tag; the tag alone let a stamp
/// into the node's pointer, which the title then followed.
fn stamp_guard(record: &[u8; RECORD]) -> bool {
    let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
    let ok = word(0) == VIEW_TAG
        && record[16..].iter().all(|&b| b == 0)
        && super::super::view_alive(word(4), word(8));
    if !ok {
        RECORDS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    ok
}

/// Sets dword 3 of the record at `handle` to `word` if its dwords 0-3 are
/// still `seen`'s: one 16-byte compare-and-swap, so a record the title
/// copies over it meanwhile (whole, as bytes) is never given another's
/// index. False if it was changed, or the record is not on 16 bytes.
fn stamp(handle: u64, seen: &[u8; RECORD], word: u32) -> bool {
    if !handle.is_multiple_of(16) {
        RECORDS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    let half = |at: usize| u64::from_le_bytes(seen[at..at + 8].try_into().unwrap_or_default());
    let (lo, hi) = (half(0), half(8));
    let new_hi = (hi & 0xffff_ffff) | u64::from(word) << 32;
    let ok: u8;
    // SAFETY: a descriptor slot in title memory, 32 bytes, on 16 (checked);
    // rbx is restored before the block ends.
    unsafe {
        std::arch::asm!(
            "xchg {tmp}, rbx",
            "lock cmpxchg16b xmmword ptr [{dst}]",
            "sete {ok}",
            "mov rbx, {tmp}",
            dst = in(reg) handle,
            tmp = inout(reg) lo => _,
            ok = out(reg_byte) ok,
            in("rcx") new_hi,
            inout("rax") lo => _,
            inout("rdx") hi => _,
            options(nostack),
        );
    }
    let ok = ok != 0;
    RECORDS[if ok { 0 } else { 1 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Marked again: a push between the caller's mark and this write would
    // have sent the page without it.
    if ok && records_on() {
        crate::c4push::mark(handle, RECORD as u64);
    }
    ok
}

/// Since the last line ([`records_on`]): records given their entry in
/// dword 3, records the title changed before that could be done, records
/// found by the entry their dword 3 named, records not on 16 bytes, binds
/// of the stand-in of zeros, and records left unstamped by [`stamp_guard`].
pub(crate) static RECORDS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// R2.4 (`VICTORY_RECORD_TABLES`, `crate::draw`'s `record_table`): per
/// host heap (by id), per entry, the GPU address the constant buffer view
/// a table's draw made there views (0: none, or the entry written since by
/// anything else: [`made_over`]). An entry names one record, so one view.
static MADE: std::sync::RwLock<Vec<(u64, &'static [std::sync::atomic::AtomicU64])>> =
    std::sync::RwLock::new(Vec::new());

/// [`MADE`] of host heap `id` with `count` entries, made on first use
/// (kept for the run: a heap or two, 8 bytes an entry).
fn made_of(id: u64, count: u32) -> &'static [std::sync::atomic::AtomicU64] {
    thread_local! {
        /// The last heap's: no shared lock a lookup (`walk_bench`).
        static LAST: std::cell::Cell<Option<(u64, &'static [std::sync::atomic::AtomicU64])>> =
            const { std::cell::Cell::new(None) };
    }
    if let Some((last, m)) = LAST.with(std::cell::Cell::get)
        && last == id
    {
        return m;
    }
    let m = made_of_shared(id, count);
    LAST.with(|c| c.set(Some((id, m))));
    m
}

fn made_of_shared(id: u64, count: u32) -> &'static [std::sync::atomic::AtomicU64] {
    if let Some(&(_, m)) = MADE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(i, _)| *i == id)
    {
        return m;
    }
    let mut all = MADE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, m)) = all.iter().find(|(i, _)| *i == id) {
        return m;
    }
    let m: &'static [std::sync::atomic::AtomicU64] = Box::leak(
        (0..count)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect(),
    );
    all.push((id, m));
    MADE_ANY.store(true, std::sync::atomic::Ordering::Release);
    m
}

/// Whether [`MADE`] holds any heap's words (R2.4 made a constant): until
/// then [`made_over`] has nothing to clear.
static MADE_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Entry `e` of host heap `id` is written (`HostHeap::keep`): what R2.4
/// made there is gone.
pub(crate) fn made_over(id: u64, e: u32) {
    // `VICTORY_KEEP_QUIET` (re-audit 11-29, `fill_bench`): every slot write
    // took `MADE`'s shared lock (~150-210 ns on 4-6 recorders), dynamic
    // slots included, which lie past every entry. Now: nothing while no
    // heap has words, the thread's last heap without the lock, and a word
    // swapped only when set (the swap dirtied its line every time).
    if super::keep_quiet() {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if !MADE_ANY.load(Acquire) {
            return;
        }
        thread_local! {
            static LAST: std::cell::Cell<Option<(u64, &'static [std::sync::atomic::AtomicU64])>> =
                const { std::cell::Cell::new(None) };
        }
        let m = match LAST.with(std::cell::Cell::get) {
            Some((last, m)) if last == id => Some(m),
            _ => {
                let found = MADE
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .find(|(i, _)| *i == id)
                    .map(|&(_, m)| m);
                if let Some(m) = found {
                    LAST.with(|c| c.set(Some((id, m))));
                }
                found
            }
        };
        if let Some(at) = m.and_then(|m| m.get(e as usize))
            && at.load(Relaxed) != 0
            && at.swap(0, Relaxed) != 0
        {
            TABLE_COUNTS[7].fetch_add(1, Relaxed);
        }
        return;
    }
    if let Some(&(_, m)) = MADE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(i, _)| *i == id)
        && let Some(at) = m.get(e as usize)
        // A constant R2.4 made, made over by another writer while lists
        // may read it ([`HostHeap::make_constant`] makes only unmade
        // entries, so its own writes find 0 here).
        && at.swap(0, std::sync::atomic::Ordering::Relaxed) != 0
    {
        TABLE_COUNTS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Entry `e` of host heap `id` is freed (its submissions have run, its
/// slots let it go): what R2.4 made there is gone, counted apart from
/// [`made_over`] (run 683: ~630 a frame, all of them frees).
fn made_freed(id: u64, e: u32) {
    if let Some(&(_, m)) = MADE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(i, _)| *i == id)
        && let Some(at) = m.get(e as usize)
        && at.swap(0, std::sync::atomic::Ordering::Relaxed) != 0
    {
        TABLE_COUNTS[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// R2.4, since the last line: tables bound at their title slots, their
/// constant entries found made, constant entries made by a draw (unmade
/// till then), tables left to the dynamic slots (a constant not read in
/// place), constant records in such a table
/// that the draw's shaders do not name, constant entries made when the
/// entry was, and tables left to the dynamic slots because a constant's
/// entry views another place (its copy moved: never made over, as lists
/// already recorded may read it), and constant entries R2.4 made that
/// another writer made over ([`made_over`]: each a rewrite lists in flight
/// may see, frame to frame), and constant entries R2.4 made that were freed
/// ([`made_freed`]: no list can read them any more), and tables found in
/// the list's cache of tables bound at their title slots (`crate::draw`:
/// the same records bound earlier in the list).
pub(crate) static TABLE_COUNTS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// R2.4: whether tables with constants are read at their title slots
/// (`VICTORY_RECORD_TABLES`, toggled!, off; with entries).
pub(crate) fn record_tables() -> bool {
    // R2.4 and `VICTORY_RECORD_VIEWS` both bind tables at their title slots;
    // the map's way wins.
    if super::record_views::sync_makes() {
        return false;
    }
    crate::toggled!("VICTORY_RECORD_TABLES")
}

/// R2 read-only draws (`VICTORY_SLOT_READONLY`, toggled!, off; with
/// entries): a draw finds a title slot's entry in the slot's word, which
/// the heap sync publishes under the entries' lock whenever a slot names
/// another entry, with one atomic read and no lock, and takes the locked
/// way (`mirror_title`) only when the word is not for the record the slot
/// holds now, or its entry is not made for draws yet. Run 685: the locked
/// walk took ~3 us a record with six recorders and the sync thread on the
/// heap-wide locks (`walk_bench`: ~100 ns alone, ~2.2 us on six threads).
pub(crate) fn readonly() -> bool {
    crate::toggled!("VICTORY_SLOT_READONLY")
}

/// A title slot's word ([`readonly`]): `word` is the entry (bits 0-20) and
/// a count of the publishes (bits 21-30, so a word is never published twice
/// alike); 0 while it is being published. Whether the entry is made for
/// draws is the entry's (`HostHeap::ready`), not the slot's: run 689 lost
/// it with every publish, and the title's per-draw tables are published
/// anew each frame (~16.9k records a frame the locked way). `key` is the record it is for (`record_key`). The sync
/// writes both under the entries' lock, a draw reads `word`, `key`,
/// `word` again (a sequence lock).
pub(crate) struct SlotWord {
    key: std::sync::atomic::AtomicU64,
    word: std::sync::atomic::AtomicU32,
}

const WORD_ENTRY: u32 = (1 << 21) - 1;

/// Words for `n` title slots, none published.
pub(super) fn slot_words(n: u32) -> Box<[SlotWord]> {
    (0..n)
        .map(|_| SlotWord {
            key: std::sync::atomic::AtomicU64::new(u64::MAX),
            word: std::sync::atomic::AtomicU32::new(0),
        })
        .collect()
}

/// Bit `e` of `bits`.
fn bit(bits: &[std::sync::atomic::AtomicU64], e: u32) -> bool {
    bits.get(e as usize / 64)
        .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & (1 << (e % 64)) != 0)
}

/// The key of `record` for [`SlotWord`]: generation and index of a view of
/// ours whose dwords 3-7 are zero (so that two records with one key are the
/// same record, as entries are by whole record); `u64::MAX` for any other.
fn record_key(record: &[u8; RECORD]) -> u64 {
    let w = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
    if w(0) != VIEW_TAG || record[12..].iter().any(|&b| b != 0) {
        return u64::MAX;
    }
    u64::from(w(8)) << 32 | u64::from(w(4))
}

/// Since the last line ([`readonly`]): records a draw found made without a
/// lock, and records it sent the locked way because the slot's word was
/// not for the record the slot holds (stale: the title wrote it after the
/// sync's last look), because the entry was not made for draws yet (not
/// ready), or because it was made null since (unmade).
pub(crate) static READONLY_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Why a draw takes the locked way ([`READONLY_COUNTS`] 1-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    Stale = 1,
    NotReady = 2,
    Unmade = 3,
}

thread_local! {
    /// This thread's [`READONLY_COUNTS`] and constant entries found made
    /// ([`TABLE_COUNTS`] 1) not yet added: one shared counter bumped by six
    /// recorders a record cost ~70 ns a record (`walk_bench`).
    static LOCAL_COUNTS: std::cell::Cell<[u32; 5]> = const { std::cell::Cell::new([0; 5]) };
}

/// Counts one of [`LOCAL_COUNTS`] (0-3: [`READONLY_COUNTS`]; 4: constants
/// found made), added to the shared counters every 64.
fn count_local(i: usize) {
    LOCAL_COUNTS.with(|c| {
        let mut v = c.get();
        v[i] += 1;
        if v[i] >= 64 {
            flush_counts_of(&mut v);
        }
        c.set(v);
    });
}

fn flush_counts_of(v: &mut [u32; 5]) {
    use std::sync::atomic::Ordering::Relaxed;
    for (i, n) in v.iter_mut().enumerate() {
        if *n != 0 {
            match i {
                0..=3 => READONLY_COUNTS[i].fetch_add(u64::from(*n), Relaxed),
                _ => TABLE_COUNTS[1].fetch_add(u64::from(*n), Relaxed),
            };
            *n = 0;
        }
    }
}

/// Adds this thread's [`LOCAL_COUNTS`] to the shared counters (tests).
#[cfg(test)]
fn flush_counts() {
    LOCAL_COUNTS.with(|c| {
        let mut v = c.get();
        flush_counts_of(&mut v);
        c.set(v);
    });
}

/// R2.4b: whether a heap with entries mirrors title slots past the host's
/// cap too (`VICTORY_SLOT_VIEW_PAST_CAP`, toggled!, off; read when a heap
/// is made, so not for an in-run A/B). Off: run 685 with it drew blocky
/// squares on a character's shirt in both phases (not root-caused) and its
/// heap sync took ~15 ms a frame more (the title writes its per-draw
/// tables past the cap). R2 is parked (cpath/C2-RECORD-INDEX.md §10).
pub(crate) fn past_cap() -> bool {
    crate::toggled!("VICTORY_SLOT_VIEW_PAST_CAP")
}

/// `VICTORY_RECORD_INDEX=1`: records of zeros to bind when the card has
/// no view heap's records (the push off or not holding them): every view
/// a shader picks from the heap reads null. Counted ([`RECORDS`]).
pub(crate) fn records_standin() -> Option<u64> {
    type Standin = Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)>;
    static STANDIN: std::sync::OnceLock<Standin> = std::sync::OnceLock::new();
    RECORDS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STANDIN
        .get_or_init(|| {
            tracing::warn!(
                "VICTORY_RECORD_INDEX=1 without the view heap's records on the card (VICTORY_R1_PUSH=1 with \
                 VICTORY_C4_TABLE=1 VICTORY_C4_READ=1): heap-picked views read null"
            );
            // As long as every record a shader reads at (the record index's
            // 2^20, `VICTORY_RECORD_BUFFERS`' 2^21 clamp).
            let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * RECORD as u64;
            let (buffer, data) = crate::host::host()?.upload_buffer(bytes)?;
            // SAFETY: the buffer's whole mapping; kept for the run.
            let gpu = unsafe {
                std::ptr::write_bytes(data, 0, bytes as usize);
                buffer.GetGPUVirtualAddress()
            };
            Some((buffer, gpu))
        })
        .as_ref()
        .map(|s| s.1)
}

/// A record's fold (FNV-1a over its dwords; never 0): the key entries are
/// found by, the record itself compared after.
fn fold(record: &[u8; RECORD]) -> u64 {
    record
        .chunks_exact(4)
        .fold(0xcbf2_9ce4_8422_2325u64, |h, w| {
            (h ^ u64::from(u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                .wrapping_mul(0x0000_0100_0000_01b3)
        })
        | 1
}

/// Hashes a fold as it is (it is mixed already).
#[derive(Default)]
struct Folded(u64);

impl std::hash::Hasher for Folded {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}

type ByFold = HashMap<u64, u32, std::hash::BuildHasherDefault<Folded>>;

/// Since the last line: records written to a slot whose entry existed,
/// entries made, slots given the null for want of an entry, entries made
/// null and freed, table stores held for `keep_views`, entries made again
/// after `unmake` made them null.
pub(crate) static COUNTS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The entries of one view heap.
pub(super) struct Entries {
    /// Each entry's record: the record's address is the handle the host
    /// heap's bookkeeping reads it at (stable: allocated once).
    records: Box<[[u8; RECORD]]>,
    /// Entries by their record's [`fold`].
    by_record: ByFold,
    /// Title slots naming each entry.
    refs: Vec<u32>,
    /// Per title slot, its entry (0: the null slot).
    slot_entry: Vec<u32>,
    free: Vec<u32>,
    /// Entries let go of, with the submissions begun when they were.
    grave: VecDeque<(u64, u32)>,
    /// The next entry never used (entry 0 is the null slot).
    next: u32,
    /// Title slots whose new entry waits to be made while they go on
    /// showing the old one (`keep_views`): slot -> (new, old).
    pending: HashMap<u32, (u32, u32)>,
    /// Per null kind (`null_kind`), an entry that is a null of that kind:
    /// a slot whose view goes names the one of its last view's kind, as
    /// the title slot itself was made such a null before entries.
    nulls: HashMap<u16, u32>,
    /// [`records_on`]: each entry's generation, the next given when it is
    /// freed, and where the card's table of them is mapped (0: none).
    gens: Vec<u16>,
    gen_table: usize,
    /// `VICTORY_RECORD_VIEWS=1`: the record map, and its keys by host
    /// index (the map's buffer from `RECORD_MAP_KEYS_AT`; 0: none).
    map: Option<super::record_map::RecordMap>,
    map_keys: usize,
}

impl Entries {
    /// Entries for a heap of `count` host slots and title slots up to
    /// `slots`.
    pub(super) fn new(count: u32, slots: u32, gen_table: usize) -> Entries {
        if gen_table != 0 {
            // SAFETY: the strides buffer's mapping holds a dword per host
            // index from `gen_table` (`RECORD_GEN_AT`, 2^21 of them).
            unsafe {
                let t = gen_table as *mut u32;
                t.write(u32::MAX);
                for e in 1..count.min(INDEX_MASK + 1) {
                    t.add(e as usize).write(1);
                }
            }
        }
        Entries {
            records: vec![[0u8; RECORD]; count as usize].into_boxed_slice(),
            by_record: ByFold::default(),
            refs: vec![0; count as usize],
            slot_entry: vec![0; slots as usize],
            free: Vec::new(),
            grave: VecDeque::new(),
            next: 1,
            pending: HashMap::new(),
            nulls: HashMap::new(),
            gens: vec![1; if gen_table != 0 { count as usize } else { 0 }],
            gen_table,
            map: None,
            map_keys: 0,
        }
    }

    /// `VICTORY_RECORD_VIEWS=1`: the record map is in `words` (cleared).
    ///
    /// # Safety
    /// `words` is the record map's buffer
    /// (`RECORD_MAP_BUFFER_BYTES`, 64-byte aligned), living as long as
    /// these entries.
    pub(super) unsafe fn set_map(&mut self, words: *mut u32) {
        // SAFETY: as the caller says; the map is its first part.
        self.map = Some(unsafe {
            super::record_map::RecordMap::new(
                words,
                victory_shader::emit::RECORD_MAP_GROUPS_LOG2,
                self.records.len() as u32,
            )
        });
        self.map_keys = words as usize + victory_shader::emit::RECORD_MAP_KEYS_AT as usize;
    }

    /// The record map (tests).
    #[cfg(test)]
    pub(crate) fn map_for_tests(&self) -> Option<&super::record_map::RecordMap> {
        self.map.as_ref()
    }

    /// Entry `e` (made for draws from `record`) into the record map: its
    /// key written (verify's table), then the map's bucket. Nothing for a
    /// record not of ours.
    fn put_in_map(&mut self, e: u32, record: &[u8; RECORD]) {
        let Some(map) = self.map.as_mut() else {
            return;
        };
        let Some((i, g)) = super::record_views::key_of(record) else {
            return;
        };
        if map.has(e) && map.find(i, g) == Some(e) {
            return;
        }
        if e < 1 << 21 {
            // SAFETY: inside the keys (two dwords per host index below
            // 2^21); only the entries' owner writes them.
            unsafe {
                let at = (self.map_keys as *mut u32).add(2 * e as usize);
                at.write_volatile(i);
                at.add(1).write_volatile(g);
            }
        }
        map.insert(i, g, e, crate::host::finished());
    }

    /// The dword 3 that names entry `e` ([`records_on`]); 0 for none.
    fn word(&self, e: u32) -> u32 {
        match self.gens.get(e as usize) {
            Some(&g) if e != 0 && e <= INDEX_MASK => {
                e | u32::from(g) << victory_shader::emit::RECORD_INDEX_BITS
            }
            _ => 0,
        }
    }

    /// Entry `e` is freed: records still naming it go stale on the card.
    fn next_gen(&mut self, e: u32) {
        let Some(g) = self.gens.get_mut(e as usize) else {
            return;
        };
        *g = if *g >= GEN_LAST { 1 } else { *g + 1 };
        if self.gen_table != 0 && e <= INDEX_MASK {
            // SAFETY: as in `new`.
            unsafe {
                (self.gen_table as *mut u32)
                    .add(e as usize)
                    .write_volatile(u32::from(*g))
            };
        }
    }

    /// The entry dword 3 of `record` names, if it is that record's (its
    /// view's) and of the generation it has now.
    fn named_by(&self, record: &[u8; RECORD]) -> Option<u32> {
        let word = u32::from_le_bytes(record[12..16].try_into().ok()?);
        let e = word & INDEX_MASK;
        (e != 0 && self.word(e) == word && self.records.get(e as usize)?[..12] == record[..12])
            .then_some(e)
    }

    /// The handle of entry `e`'s record.
    pub(super) fn handle(&self, e: u32) -> Option<u64> {
        self.records
            .get(e as usize)
            .filter(|_| e != 0)
            .map(|r| r.as_ptr() as u64)
    }

    /// The entry for `record`, made if there is none: (entry, made now).
    /// 0 if the record is not a view of ours, or no entry is free.
    fn entry_for(&mut self, record: &[u8; RECORD]) -> (u32, bool) {
        if record[..4] != VIEW_TAG.to_le_bytes() {
            return (0, false);
        }
        let key = fold(record);
        let found = self.by_record.get(&key).copied();
        if let Some(e) = found
            && self.records[e as usize] == *record
        {
            return (e, false);
        }
        let e = match self.free.pop() {
            Some(e) => e,
            None if (self.next as usize) < self.records.len() => {
                self.next += 1;
                self.next - 1
            }
            None => {
                COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return (0, false);
            }
        };
        self.records[e as usize] = *record;
        // (Another record with the same fold keeps the key: this one is not
        // shared, which costs only its making.)
        if found.is_none() {
            self.by_record.insert(key, e);
        }
        (e, true)
    }

    /// The entry that is a null of `kind`, and whether it is new (to be
    /// made null by the caller). 0 if no entry is free.
    fn null_entry(&mut self, kind: u16) -> (u32, bool) {
        if let Some(&e) = self.nulls.get(&kind) {
            return (e, false);
        }
        let e = match self.free.pop() {
            Some(e) => e,
            None if (self.next as usize) < self.records.len() => {
                self.next += 1;
                self.next - 1
            }
            None => return (0, false),
        };
        // Never let go of.
        self.refs[e as usize] = u32::MAX / 2;
        self.nulls.insert(kind, e);
        (e, true)
    }

    /// One title slot fewer names entry `e`; let go of at no slot.
    fn unref(&mut self, e: u32) {
        let Some(refs) = self.refs.get_mut(e as usize).filter(|_| e != 0) else {
            return;
        };
        *refs = refs.saturating_sub(1);
        if *refs == 0 {
            let key = fold(&self.records[e as usize]);
            if self.by_record.get(&key) == Some(&e) {
                self.by_record.remove(&key);
            }
            // Freed once a submission begun after this has run, not only
            // those begun before: a list recorded already and not yet
            // submitted may read the entry (main 11-28, R2 read-only).
            self.grave.push_back((crate::host::started() + 1, e));
        }
    }

    fn add_ref(&mut self, e: u32) {
        if let Some(refs) = self.refs.get_mut(e as usize).filter(|_| e != 0) {
            *refs += 1;
        }
    }
}

impl HostHeap {
    /// Whether host slots are entries in this heap (not in a sampler heap,
    /// nor with `identity`, nor in one with no room in the table).
    pub(crate) fn has_entries(&self) -> bool {
        self.entries.is_some()
    }

    /// The entries, if host slots are entries in this heap.
    fn entries(&self) -> Option<&Mutex<Entries>> {
        self.entries.as_ref()
    }

    /// The handle of the record host slot `index` was made from: an
    /// entry's own copy with entries; none without (the title slot's).
    pub(crate) fn record_handle(&self, index: u32) -> Option<u64> {
        let entries = self.entries()?.lock().unwrap_or_else(|e| e.into_inner());
        entries.handle(index)
    }

    /// The title slot `title` now holds the record at `handle` (with
    /// entries): its entry found or made, the table's dword stored, the
    /// entry made as [`HostHeap::mirror`] makes a slot when it is new or
    /// `for_draw`. Returns the view, as `mirror` does (`None` also when no
    /// entry is free).
    pub(super) fn entry_write(
        &self,
        title: u32,
        handle: u64,
        for_draw: bool,
    ) -> Option<super::View> {
        use std::sync::atomic::Ordering::Relaxed;
        let entries = self.entries()?;
        // SAFETY: the handle is a descriptor slot in title memory, read in
        // place as `mirror` reads it.
        let record = unsafe { (handle as *const [u8; RECORD]).read_unaligned() };
        let records = records_on();
        // `VICTORY_RECORD_VIEWS`: entries are made for draws by the sync,
        // when first named (draws make none).
        let all = super::record_views::sync_makes();
        // The card reads the record where it is: its page goes up with the
        // next push (`crate::c4push`; a stamp below lands before it too).
        if records || super::record_views::on() {
            crate::c4push::mark(handle, RECORD as u64);
        }
        let mut null_new = None;
        // [`records_on`]: the dword 3 the record is to carry, if not that.
        let mut restamp = None;
        let (e, fresh, e_handle) = {
            let mut en = entries.lock().unwrap_or_else(|e| e.into_inner());
            if title as usize >= en.slot_entry.len() {
                return None;
            }
            let named = if records { en.named_by(&record) } else { None };
            RECORDS[2].fetch_add(u64::from(named.is_some()), Relaxed);
            let (mut e, fresh) = match named {
                Some(e) => (e, false),
                None => en.entry_for(&keyed(&record)),
            };
            if records && e != 0 && named.is_none() && stamp_guard(&record) {
                restamp = Some(en.word(e));
            }
            // Not a view of ours (or no entry free): a null of the kind the
            // slot's last view had.
            if e == 0 {
                let old = en.slot_entry[title as usize];
                let kind = self
                    .kinds
                    .get(old as usize)
                    .filter(|_| old != 0)
                    .map(|k| k.load(Relaxed));
                if let Some(kind) = kind {
                    let (n, new) = en.null_entry(kind);
                    if new {
                        null_new = Some((n, kind));
                    }
                    e = n;
                }
            }
            // Named by the slot from here on (so not let go of meanwhile).
            en.add_ref(e);
            // An existing entry and nothing to make: done under this lock.
            // One made null since (`unmake`) is made again, as the title
            // slot was when the title wrote the record again.
            let remake = !fresh && self.take_unmade(e);
            COUNTS[5].fetch_add(u64::from(remake), Relaxed);
            let unready = all && e != 0 && !bit(&self.ready, e);
            if !fresh && !for_draw && null_new.is_none() && !remake && !unready {
                COUNTS[0].fetch_add(u64::from(e != 0), Relaxed);
                let store = self.entry_named(&mut en, title, e, None);
                drop(en);
                if store {
                    self.store_slot_view(title, e);
                }
                if let Some(word) = restamp {
                    stamp(handle, &record, word);
                }
                return None;
            }
            (e, fresh || remake, en.handle(e))
        };
        if let Some((n, kind)) = null_new {
            if let Some(k) = self.kinds.get(n as usize) {
                k.store(kind, Relaxed);
            }
            self.null_gone(n, super::null_kind::Path::Mirror);
        }
        COUNTS[if fresh { 1 } else { 0 }].fetch_add(u64::from(e != 0), Relaxed);
        if fresh {
            // Another record in the entry (or one remade): made for draws
            // only once a draw has made it.
            self.set_ready(e, false);
        }
        // A new entry is made; an existing one again only for a draw (one
        // left to draws is made by the first draw that reads it).
        let for_draw = for_draw || all;
        let view = match e_handle {
            Some(h) if fresh || for_draw => self.mirror(e, h, for_draw),
            _ => None,
        };
        if all && view.is_some() && e != 0 {
            self.set_ready(e, true);
            super::record_views::note_made();
        }
        // R2.4: a new constant entry is made viewing its copy now, before
        // any list can read it, so no draw has to make it over later.
        if fresh
            && record_tables()
            && let (Some(super::View::Constant(address, size)), Some(h)) = (&view, e_handle)
            && let Some((gpu, buffer, _)) = crate::cbv_in_place::placed_at(*address, *size)
        {
            self.make_constant(e, h, gpu, *size, buffer);
            TABLE_COUNTS[5].fetch_add(1, Relaxed);
        }
        let mut en = entries.lock().unwrap_or_else(|e| e.into_inner());
        if all && view.is_some() && e != 0 {
            en.put_in_map(e, &record);
        }
        let store = self.entry_named(&mut en, title, e, e_handle);
        drop(en);
        if store {
            self.store_slot_view(title, e);
        }
        // After the entry is made: a shader reading the record from here on
        // finds it made (or about to be, before the submission that reads).
        if let Some(word) = restamp {
            stamp(handle, &record, word);
        }
        view
    }

    /// R2.4 (`VICTORY_RECORD_TABLES`): the entry title slot `title` names
    /// views the constants at `gpu` (`size` bytes) in `buffer`, the host
    /// copy `crate::cbv_in_place::place` put them in for this draw: made
    /// unless it does already (aligned down with its rows, `aligned`). The
    /// entry is then made as its record (at `handle`) says, so the passes
    /// over buffer views leave it as it is.
    ///
    /// An entry made viewing another place is never made over: lists
    /// recorded already may read it, and a descriptor written while the card
    /// reads it can be read torn (smoke run 679: 2,000 such rewrites a
    /// frame, then a fault on the card and a TDR). False then, or with no
    /// entry: the caller makes the table in dynamic slots.
    pub(crate) fn table_constant(
        &self,
        title: u32,
        handle: u64,
        gpu: u64,
        size: u32,
        buffer: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let e = self.entry_of(title);
        let Some(at) = made_of(self.id, self.count)
            .get(e as usize)
            .filter(|_| e != 0)
        else {
            return false;
        };
        match at.load(Relaxed) {
            made if made == gpu => {
                TABLE_COUNTS[1].fetch_add(1, Relaxed);
                true
            }
            0 => {
                self.make_constant(e, handle, gpu, size, buffer);
                TABLE_COUNTS[2].fetch_add(1, Relaxed);
                true
            }
            _ => {
                TABLE_COUNTS[6].fetch_add(1, Relaxed);
                false
            }
        }
    }

    /// Makes entry `e` the constant buffer view of `size` bytes at `gpu` in
    /// `buffer` (aligned down with its rows under `VICTORY_PORT_CBV=aligned`),
    /// made as its record at `handle` says, so that the passes over buffer
    /// views leave it as it is; noted in [`MADE`].
    fn make_constant(
        &self,
        e: u32,
        handle: u64,
        gpu: u64,
        size: u32,
        buffer: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    ) {
        let Some(at) = made_of(self.id, self.count).get(e as usize) else {
            return;
        };
        // SAFETY: a descriptor record (title memory or an entry's own copy).
        let [_, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        {
            if crate::port_cbv::aligned() {
                self.constant_aligned(e, gpu, size, buffer);
            } else {
                self.constant_in(e, gpu, size, buffer);
            }
            // Its key once it is made (the keys are atomic words since the
            // lock audit; `keys` takes the heap lock only without slot words).
            self.keys()
                .set(e as usize, u64::from(generation) << 32 | u64::from(i));
        }
        at.store(gpu, std::sync::atomic::Ordering::Relaxed);
    }

    /// Entry `index` was made null by [`HostHeap::unmake`] (with entries).
    pub(super) fn note_unmade(&self, index: u32) {
        if let Some(word) = self.unmade.get(index as usize / 64) {
            word.fetch_or(1 << (index % 64), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether entry `e` was made null since it was last made; cleared.
    fn take_unmade(&self, e: u32) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(word) = self.unmade.get(e as usize / 64) else {
            return false;
        };
        let bit = 1u64 << (e % 64);
        word.load(Relaxed) & bit != 0 && word.fetch_and(!bit, Relaxed) & bit != 0
    }

    /// Title slot `title` names entry `e` (its ref taken): the slot's old
    /// entry let go of, or held while `e` waits to be made (`keep_views`).
    /// True if the table's dword is to be stored.
    fn entry_named(&self, en: &mut Entries, title: u32, e: u32, e_handle: Option<u64>) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        // The slot was written again while its last entry waited.
        if !en.pending.is_empty()
            && let Some((waiting, kept)) = en.pending.remove(&title)
        {
            en.unref(waiting);
            self.set_slot(en, title, kept);
        }
        let old = en.slot_entry[title as usize];
        if old == e {
            en.unref(e);
            return false;
        }
        // keep_views: a new entry left unmade (its texture waits) while the
        // old one shows the same placed texture: the slot goes on showing
        // the old one until the new one is made ([`HostHeap::entries_ready`]).
        if e != 0
            && old != 0
            && super::keep_views()
            && self.key_at(e) == 0
            && self.key_at(old) != 0
            && let (Some(a), Some(b)) = (
                en.handle(old).and_then(super::super::view),
                e_handle.and_then(super::super::view),
            )
            && super::same_placed_texture(&a, &b)
        {
            en.pending.insert(title, (e, old));
            COUNTS[4].fetch_add(1, Relaxed);
            return false;
        }
        self.set_slot(en, title, e);
        en.unref(old);
        true
    }

    /// Title slot `title` names entry `e` from here on: its word published
    /// for draws ([`readonly`]), not yet made for them. Under the entries'
    /// lock, so one writer at a time.
    fn set_slot(&self, en: &mut Entries, title: u32, e: u32) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        en.slot_entry[title as usize] = e;
        let Some(w) = self.slot_words.get(title as usize) else {
            return;
        };
        let key = en
            .records
            .get(e as usize)
            .filter(|_| e != 0)
            .map_or(u64::MAX, record_key);
        let count = ((w.word.load(Relaxed) >> 21) + 1) & 0x3ff;
        w.word.store(0, Relaxed);
        std::sync::atomic::fence(Release);
        w.key.store(key, Relaxed);
        w.word.store((e & WORD_ENTRY) | count << 21, Release);
    }

    /// The entry title slot `title` names and its word, read without a
    /// lock ([`readonly`]), if the word is for the record at `handle` now
    /// and the entry was not made null since (`unmake`); `None`: the
    /// locked way.
    fn slot_lookup(&self, title: u32, handle: u64) -> Result<u32, Miss> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let w = self.slot_words.get(title as usize).ok_or(Miss::Stale)?;
        let first = w.word.load(Acquire);
        if first == 0 {
            return Err(Miss::Stale);
        }
        let key = w.key.load(Relaxed);
        std::sync::atomic::fence(Acquire);
        if w.word.load(Relaxed) != first || key == u64::MAX {
            return Err(Miss::Stale);
        }
        // SAFETY: a descriptor slot in title memory, read as `mirror` reads it.
        let record = unsafe { (handle as *const [u8; RECORD]).read_unaligned() };
        let e = first & WORD_ENTRY;
        if record_key(&record) != key || e == 0 {
            return Err(Miss::Stale);
        }
        if bit(&self.unmade, e) {
            return Err(Miss::Unmade);
        }
        Ok(e)
    }

    /// [`HostHeap::slot_lookup`], and the entry made for draws.
    fn slot_ready(&self, title: u32, handle: u64) -> Result<u32, Miss> {
        let e = self.slot_lookup(title, handle)?;
        if bit(&self.ready, e) {
            Ok(e)
        } else {
            Err(Miss::NotReady)
        }
    }

    /// Diagnostics (cpath 11-29, an entry-copy fill's go/no-go): what a
    /// table fill would find at title slot `title` (record at `handle`),
    /// with no side effect: 0 its entry made for draws from the record, 1
    /// stale, 2 not made for draws yet, 3 unmade.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn entry_readiness(&self, title: u32, handle: u64) -> usize {
        match self.slot_ready(title, handle) {
            Ok(_) => 0,
            Err(miss) => miss as usize,
        }
    }

    /// Entry `e` is made for draws from its record (or not any more).
    fn set_ready(&self, e: u32, ready: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(bits) = self.ready.get(e as usize / 64) {
            let b = 1u64 << (e % 64);
            if ready {
                if bits.load(Relaxed) & b == 0 {
                    bits.fetch_or(b, Relaxed);
                }
            } else if bits.load(Relaxed) & b != 0 {
                bits.fetch_and(!b, Relaxed);
            }
        }
    }

    /// For a draw ([`readonly`]): title slot `title`, whose record is at
    /// `handle`, made for the draw, and its view; as
    /// `mirror_title(title, handle, true)`, but without a lock when the
    /// slot's word says its entry is the record's and made for draws.
    pub(crate) fn draw_slot(&self, title: u32, handle: u64) -> Option<super::View> {
        match self.slot_ready(title, handle) {
            Ok(_) => {
                if let Some(view) = super::super::view(handle) {
                    count_local(0);
                    return Some(view);
                }
                count_local(Miss::Stale as usize);
            }
            Err(miss) => count_local(miss as usize),
        }
        self.draw_slot_locked(title, handle)
    }

    /// [`HostHeap::draw_slot`] for a caller that has the record's view
    /// already (alive): true if the slot is made for the draw.
    pub(crate) fn draw_slot_seen(&self, title: u32, handle: u64) -> bool {
        match self.slot_ready(title, handle) {
            Ok(_) => {
                count_local(0);
                return true;
            }
            Err(miss) => count_local(miss as usize),
        }
        self.draw_slot_locked(title, handle).is_some()
    }

    /// The locked way of [`HostHeap::draw_slot`]: the entry made for the
    /// draw, and marked so for later draws of any slot that names it.
    fn draw_slot_locked(&self, title: u32, handle: u64) -> Option<super::View> {
        let view = self.entry_write(title, handle, true);
        if view.is_some()
            && let Ok(e) = self.slot_lookup(title, handle)
        {
            self.set_ready(e, true);
        }
        view
    }

    /// [`HostHeap::table_constant`] for a draw without a lock
    /// ([`readonly`]): true if title slot `title` (record at `handle`)
    /// names an entry made viewing `gpu` already.
    pub(crate) fn constant_found(&self, title: u32, handle: u64, gpu: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let found = self.slot_lookup(title, handle).and_then(|e| {
            made_of(self.id, self.count)
                .get(e as usize)
                .is_some_and(|at| at.load(Relaxed) == gpu)
                .then_some(e)
                .ok_or(Miss::NotReady)
        });
        match found {
            Ok(_) => {
                count_local(0);
                count_local(4);
                true
            }
            Err(miss) => {
                count_local(miss as usize);
                false
            }
        }
    }

    /// The key host slot `e` was last made from (0: unmade).
    fn key_at(&self, e: u32) -> u64 {
        self.keys().get(e as usize).unwrap_or(0)
    }

    /// Stores entry `e` in the table's dword of title slot `title`.
    fn store_slot_view(&self, title: u32, e: u32) {
        let Some((_, _, data)) = &self.strides else {
            return;
        };
        if title >= victory_shader::emit::SLOT_STRIDES_COUNT {
            return;
        }
        let at = victory_shader::emit::SLOT_VIEW_AT as usize / 4 + title as usize;
        // SAFETY: inside the mapping (4 x SLOT_STRIDES_COUNT dwords with
        // entries); shaders read it while we write (a dword, either value
        // names an entry the slot had, kept until its submissions ran).
        unsafe { (*data as *mut u32).add(at).write_volatile(e) };
    }

    /// The host table's dword for title slot `title`: the entry shaders
    /// read there (tests; `VICTORY_D1_LITE_VERIFY`).
    pub(crate) fn slot_view_dword(&self, title: u32) -> u32 {
        let Some((_, _, data)) = &self.strides else {
            return 0;
        };
        let at = victory_shader::emit::SLOT_VIEW_AT as usize / 4 + title as usize;
        // SAFETY: inside the mapping (`store_slot_view`).
        unsafe { (*data as *const u32).add(at).read_volatile() }
    }

    /// `VICTORY_D1_LITE_VERIFY`: for title slot `title`, whose record (of
    /// ours) is at `handle`: whether the entry SLOT_VIEW's table names for
    /// it now was made from that record, and whether it is made for draws.
    /// None for a record not of ours or a slot past the table.
    pub(crate) fn entry_shows(&self, title: u32, handle: u64) -> Option<(bool, bool)> {
        let entries = self.entries()?;
        if title >= victory_shader::emit::SLOT_STRIDES_COUNT {
            return None;
        }
        // SAFETY: a title slot of a live heap (a list that reads it is
        // being submitted).
        let record = unsafe { (handle as *const [u8; RECORD]).read_unaligned() };
        super::record_views::key_of(&record)?;
        let e = self.slot_view_dword(title);
        let en = entries.lock().unwrap_or_else(|e| e.into_inner());
        let made = en.records.get(e as usize)?;
        Some((*made == keyed(&record), bit(&self.ready, e)))
    }

    /// The entry title slot `title` names now (0: none).
    pub(crate) fn entry_of(&self, title: u32) -> u32 {
        self.entries().map_or(0, |entries| {
            let en = entries.lock().unwrap_or_else(|e| e.into_inner());
            en.slot_entry.get(title as usize).copied().unwrap_or(0)
        })
    }

    /// Once a frame (with entries): slots waiting for their new entry show
    /// it once it is made; entries let go of whose submissions have run are
    /// made null and freed.
    pub(crate) fn entries_ready(&self) {
        let Some(entries) = self.entries() else {
            return;
        };
        let (ready, done): (Vec<(u32, u32, u32)>, Vec<u32>) = {
            let mut en = entries.lock().unwrap_or_else(|e| e.into_inner());
            let ready: Vec<(u32, u32, u32)> = en
                .pending
                .iter()
                .map(|(&title, &(new, old))| (title, new, old))
                .filter(|&(_, new, _)| self.key_at(new) != 0)
                .collect();
            for &(title, new, old) in &ready {
                en.pending.remove(&title);
                self.set_slot(&mut en, title, new);
                en.unref(old);
            }
            let finished = crate::host::finished();
            let mut done = Vec::new();
            while let Some(&(at, e)) = en.grave.front() {
                if at > finished {
                    break;
                }
                en.grave.pop_front();
                // Named again meanwhile (the same record came back).
                if en.refs[e as usize] == 0 {
                    en.records[e as usize] = [0; RECORD];
                    // Out of the record map before its slot is made null:
                    // a submission begun from here on reads the tomb.
                    if let Some(map) = en.map.as_mut() {
                        map.remove(e, crate::host::started());
                    }
                    done.push(e);
                }
            }
            (ready, done)
        };
        for &(title, new, _) in &ready {
            self.store_slot_view(title, new);
        }
        for &e in &done {
            self.set_ready(e, false);
            made_freed(self.id, e);
            // A record of nothing: the slot made null as the title's slot
            // would be, its resource let go of and its bookkeeping cleared.
            if let Some(h) = self.record_handle_raw(e) {
                self.mirror(e, h, false);
            }
        }
        if !done.is_empty() {
            COUNTS[3].fetch_add(done.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut en = entries.lock().unwrap_or_else(|e| e.into_inner());
            for e in done {
                if en.refs[e as usize] == 0 {
                    en.next_gen(e);
                    en.free.push(e);
                }
            }
        }
    }

    /// The entry whose record copy is at `handle`, if one of this heap's
    /// and named by a title slot (a waiting texture's view was noted at
    /// the entry's copy: `make_waiting`).
    pub(crate) fn entry_at(&self, handle: u64) -> Option<u32> {
        let en = self.entries()?.lock().unwrap_or_else(|e| e.into_inner());
        let base = en.records.as_ptr() as u64;
        let at = handle.checked_sub(base)?;
        let e = u32::try_from(at / RECORD as u64).ok()?;
        (at % RECORD as u64 == 0
            && e != 0
            && (e as usize) < en.records.len()
            && en.refs[e as usize] > 0)
            .then_some(e)
    }

    /// The handle of entry `e`'s record, also while it is let go of.
    fn record_handle_raw(&self, e: u32) -> Option<u64> {
        let entries = self.entries()?.lock().unwrap_or_else(|e| e.into_inner());
        entries.handle(e)
    }
}

/// With the frame line: what the entries did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    super::record_views::line(frames);
    #[cfg(feature = "diagnostics")]
    super::keep_line(frames);
    crate::record_roots::line(frames);
    crate::record_windows::line(frames);
    crate::record_windows::verify::line(frames);
    let [hit, made, none, freed, held, remade] =
        [0, 1, 2, 3, 4, 5].map(|i| COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    // Loud when the entries run out for long (run 680: none was freed, and
    // from 1.5 min into play 10-15k slots a frame showed the null): five
    // lines in a row with slots given the null, then every 30.
    static OUT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let out = if none > 0 {
        OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        OUT.store(0, std::sync::atomic::Ordering::Relaxed);
        0
    };
    if out >= 5 && (out - 5) % 30 == 0 {
        tracing::error!(
            lines = out,
            "VICTORY_SLOT_VIEW: the entries ran out: {:.0} slots a frame shown as the null for want of a free entry, \
             {:.0} entries freed a frame; the picture is wrong from here on",
            none as f64 / frames,
            freed as f64 / frames
        );
    }
    tracing::info!(
        "view entries per frame (VICTORY_SLOT_VIEW=1): {:.0} records whose entry existed, {:.0} entries made, {:.1} slots \
         given the null for want of a free entry, {:.0} entries made null and freed, {:.1} slots held on their old entry,          {:.1} entries made again after being made null",
        hit as f64 / frames,
        made as f64 / frames,
        none as f64 / frames,
        freed as f64 / frames,
        held as f64 / frames,
        remade as f64 / frames
    );
    let [
        tables,
        found,
        made,
        left,
        unnamed,
        created,
        moved,
        over,
        freed,
        again,
    ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        .map(|i| TABLE_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let [quick, stale, not_ready, unmade] =
        [0, 1, 2, 3].map(|i| READONLY_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if quick + stale + not_ready + unmade > 0 {
        tracing::info!(
            "slot words per frame (VICTORY_SLOT_READONLY): {:.0} records a draw found made without a lock, {:.0} the locked way \
             ({:.0} stale: the title wrote the slot after the sync's look; {:.0} not made for draws yet; {:.0} made null since)",
            quick as f64 / frames,
            (stale + not_ready + unmade) as f64 / frames,
            stale as f64 / frames,
            not_ready as f64 / frames,
            unmade as f64 / frames
        );
    }
    if tables + left + again > 0 {
        tracing::info!(
            "tables at their title slots per frame (VICTORY_RECORD_TABLES): {:.0} tables, {:.0} found in the list's cache, \
             {:.0} constant entries found made, \
             {:.1} made by a draw, {:.1} made with their entry, {:.0} tables left to dynamic slots (a constant not read in \
             place), {:.1} left because a constant's entry views another place (not made over), {:.1} constants no shader \
             names (made all the same), {:.1} constant entries made over by another writer (lists may read them), \
             {:.1} freed",
            tables as f64 / frames,
            again as f64 / frames,
            found as f64 / frames,
            made as f64 / frames,
            created as f64 / frames,
            left as f64 / frames,
            moved as f64 / frames,
            unnamed as f64 / frames,
            over as f64 / frames,
            freed as f64 / frames
        );
    }
    if records_on() {
        let [stamped, raced, named, unaligned, standin, guarded] =
            [0, 1, 2, 3, 4, 5].map(|i| RECORDS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
        tracing::info!(
            "view records per frame (VICTORY_RECORD_INDEX=1): {:.0} given their entry in dword 3, {:.1} changed by the title \
             first, {:.0} found by the entry they named, {:.1} not on 16 bytes, {:.1} binds of the stand-in of zeros, \
             {:.1} left unstamped (not all a live record of ours)",
            stamped as f64 / frames,
            raced as f64 / frames,
            named as f64 / frames,
            unaligned as f64 / frames,
            standin as f64 / frames,
            guarded as f64 / frames
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record of ours naming view entry `i` (none need exist: the host
    /// heap makes its slot null, which these tests leave alone).
    fn record(i: u32) -> [u8; RECORD] {
        let mut r = [0u8; RECORD];
        r[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
        r[4..8].copy_from_slice(&i.to_le_bytes());
        r[8..12].copy_from_slice(&1u32.to_le_bytes());
        r
    }

    #[test]
    fn equal_records_share_an_entry_and_others_get_their_own() {
        let mut en = Entries::new(8, 16, 0);
        let (a, fresh) = en.entry_for(&record(7));
        assert!(fresh && a != 0);
        assert_eq!(en.entry_for(&record(7)), (a, false));
        let (b, fresh) = en.entry_for(&record(8));
        assert!(fresh && b != a && b != 0);
        // Not a view of ours: the null slot.
        assert_eq!(en.entry_for(&[0; RECORD]), (0, false));
    }

    #[test]
    fn an_entry_named_by_no_slot_waits_for_its_submissions_and_is_not_found_again() {
        let mut en = Entries::new(8, 16, 0);
        let (a, _) = en.entry_for(&record(7));
        en.add_ref(a);
        en.add_ref(a);
        en.unref(a);
        assert!(en.grave.is_empty(), "still named by one slot");
        en.unref(a);
        assert_eq!(en.grave.len(), 1);
        // The same record again is a new entry: the old one may still be
        // read by a running submission.
        let (b, fresh) = en.entry_for(&record(7));
        assert!(fresh && b != a);
    }

    #[test]
    fn no_free_entry_gives_the_null_slot() {
        let mut en = Entries::new(3, 16, 0);
        assert_ne!(en.entry_for(&record(1)).0, 0);
        assert_ne!(en.entry_for(&record(2)).0, 0);
        assert_eq!(en.entry_for(&record(3)), (0, false));
    }

    /// With `VICTORY_SLOT_VIEW=1` set for the test process and a host GPU:
    /// two title slots with the same record name one entry, and the host's
    /// table says so; the entry is freed once neither does and the
    /// submissions begun meanwhile have run.
    #[test]
    fn title_slots_name_entries_through_the_table() {
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let table = |title: u32| -> u32 {
            let (_, _, data) = heap.strides.as_ref().unwrap();
            let at = victory_shader::emit::SLOT_VIEW_AT as usize / 4 + title as usize;
            // SAFETY: inside the mapping.
            unsafe { (*data as *const u32).add(at).read_volatile() }
        };
        let saved = crate::host::set_submissions(10, 10);
        let r = record(12345);
        heap.entry_write(5, r.as_ptr() as u64, false);
        heap.entry_write(9, r.as_ptr() as u64, false);
        let e = heap.entry_of(5);
        assert!(e != 0 && heap.entry_of(9) == e);
        assert_eq!((table(5), table(9)), (e, e));
        let zero = [0u8; RECORD];
        heap.entry_write(5, zero.as_ptr() as u64, false);
        // Slot 5 names the null entry of its last view's kind now.
        let null = heap.entry_of(5);
        assert!(null != 0 && null != e);
        assert_eq!((table(5), table(9)), (null, e));
        // Let go of while submission 11 runs: kept until it has.
        crate::host::set_submissions(11, 10);
        heap.entry_write(9, zero.as_ptr() as u64, false);
        heap.entries_ready();
        assert!(
            heap.entries
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .free
                .is_empty()
        );
        // Freed once a submission begun after the let-go (12) has run.
        crate::host::set_submissions(11, 11);
        heap.entries_ready();
        assert!(
            heap.entries
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .free
                .is_empty()
        );
        crate::host::set_submissions(12, 12);
        heap.entries_ready();
        assert_eq!(heap.entries.as_ref().unwrap().lock().unwrap().free, [e]);
        crate::host::set_submissions(saved.0, saved.1);
    }

    /// An entry `unmake` made null (another view of its memory was made)
    /// is made again by the next write of its record to any slot, as the
    /// title slot was before entries; an entry not made null is not.
    #[test]
    fn an_entry_made_null_is_made_again_by_its_record() {
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let r = record(23456);
        heap.entry_write(5, r.as_ptr() as u64, false);
        let e = heap.entry_of(5);
        assert_ne!(e, 0);
        heap.entry_write(9, r.as_ptr() as u64, false);
        assert!(!heap.take_unmade(e), "not made null: nothing to make");
        heap.note_unmade(e);
        heap.entry_write(11, r.as_ptr() as u64, false);
        assert_eq!(heap.entry_of(11), e);
        assert!(!heap.take_unmade(e), "the write took it and made it");
    }

    /// With entries, a table made in dynamic slots is given an offset into
    /// the table's region that names those slots as they are.
    #[test]
    fn dynamic_tables_are_named_as_they_are() {
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let (_, _, data) = heap.strides.as_ref().unwrap();
        let first = heap.count + 5;
        let offset = heap.table_offset(first);
        let at = victory_shader::emit::SLOT_VIEW_AT as usize / 4 + offset as usize / 32;
        // SAFETY: inside the mapping.
        let named = unsafe { (*data as *const u32).add(at).read_volatile() };
        assert_eq!(named, first);
        assert!(offset / 32 >= 64, "past every title slot");
    }

    /// Records on 16 bytes, as a heap holds them.
    #[repr(C, align(32))]
    struct Slots([[u8; RECORD]; 4]);

    /// `VICTORY_RECORD_INDEX` (R2): dword 3 is set only if dwords 0-3 are
    /// still the ones seen: a record the title copied over meanwhile keeps
    /// its own bytes.
    #[test]
    fn a_record_is_stamped_only_if_the_title_left_it_alone() {
        let mut slots = Slots([record(7), record(8), [0; RECORD], [0; RECORD]]);
        let seen = slots.0[0];
        let handle = slots.0[0].as_ptr() as u64;
        assert!(stamp(handle, &seen, 0x0010_0005));
        assert_eq!(slots.0[0][12..16], 0x0010_0005u32.to_le_bytes());
        assert_eq!(
            slots.0[0][..12],
            seen[..12],
            "the view's words as they were"
        );
        // The title copies another record over it after it was read.
        slots.0[0] = slots.0[1];
        assert!(!stamp(handle, &seen, 0x0010_0006));
        assert_eq!(slots.0[0], record(8), "the title's copy as it wrote it");
        // Off 16 bytes: not done (a heap's records are on 32).
        let odd = handle + 8;
        assert!(!stamp(odd, &slots.0[0], 1));
    }

    /// `VICTORY_RECORD_INDEX` (R2): a record's dword 3 names its entry while
    /// the entry holds that view at that generation; once the entry is freed
    /// (its generation moved on, the card's table with it) it names nothing.
    #[test]
    fn dword_3_names_its_entry_until_the_entry_is_freed() {
        let mut table = vec![0u32; 16];
        let mut en = Entries::new(8, 16, table.as_mut_ptr() as usize);
        assert_eq!(table[0], u32::MAX, "no record names the null slot");
        assert!(table[1..8].iter().all(|&g| g == 1));
        let mut r = record(7);
        let (e, fresh) = en.entry_for(&keyed(&r));
        assert!(fresh && e != 0);
        let word = en.word(e);
        assert_eq!(word & INDEX_MASK, e);
        assert_eq!(word >> victory_shader::emit::RECORD_INDEX_BITS, 1);
        assert_eq!(en.named_by(&r), None, "dword 3 not set yet");
        r[12..16].copy_from_slice(&word.to_le_bytes());
        assert_eq!(en.named_by(&r), Some(e));
        // Another view with this record's dword 3 (copied over it in part,
        // or a stale stamp): not named by it.
        let mut other = record(9);
        other[12..16].copy_from_slice(&word.to_le_bytes());
        assert_eq!(en.named_by(&other), None);
        // Freed: the next generation, in the card's table too.
        en.next_gen(e);
        assert_eq!(table[e as usize], 2);
        assert_eq!(en.named_by(&r), None, "a stale record names nothing");
        // Generations go round past the last, never to 0.
        for _ in 0..GEN_LAST {
            en.next_gen(e);
        }
        assert_eq!(table[e as usize], 2);
        assert!(en.gens.iter().all(|&g| g != 0));
    }

    /// `VICTORY_RECORD_INDEX=1` with entries (R2): the heap sync gives a
    /// record its entry in dword 3; a copy of those bytes elsewhere (as the
    /// title copies records) is found by it, and shares the entry; a record
    /// whose dword 3 is stale or another's (a scrambled heap) is keyed by
    /// its view and given the right one.
    #[test]
    fn the_heap_sync_gives_records_their_entry_and_copies_keep_it() {
        if !records_on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let word3 = |r: &[u8; RECORD]| u32::from_le_bytes(r[12..16].try_into().unwrap());
        // Constant buffer views: named whole in their records, so live
        // without a table entry ([`stamp_guard`]).
        let constant = |address: u64| {
            let [i, generation] = super::super::super::constant_words(address, 256).unwrap();
            let mut r = [0u8; RECORD];
            r[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
            r[4..8].copy_from_slice(&i.to_le_bytes());
            r[8..12].copy_from_slice(&generation.to_le_bytes());
            r
        };
        let mut slots = Slots([
            constant(0x1_0000),
            [0; RECORD],
            constant(0x2_0000),
            [0; RECORD],
        ]);
        heap.entry_write(5, slots.0[0].as_ptr() as u64, false);
        let e = heap.entry_of(5);
        assert_ne!(e, 0);
        let word = word3(&slots.0[0]);
        assert_eq!(word & INDEX_MASK, e, "dword 3 names the entry");
        assert_ne!(word >> victory_shader::emit::RECORD_INDEX_BITS, 0);
        // The title copies the record as bytes.
        slots.0[1] = slots.0[0];
        let named = RECORDS[2].load(std::sync::atomic::Ordering::Relaxed);
        heap.entry_write(9, slots.0[1].as_ptr() as u64, false);
        assert_eq!(heap.entry_of(9), e);
        assert!(RECORDS[2].load(std::sync::atomic::Ordering::Relaxed) > named);
        assert_eq!(word3(&slots.0[1]), word, "left as it was");
        // Another view carrying this record's dword 3 (scrambled): its own.
        slots.0[2][12..16].copy_from_slice(&word.to_le_bytes());
        heap.entry_write(11, slots.0[2].as_ptr() as u64, false);
        let other = heap.entry_of(11);
        assert!(other != 0 && other != e);
        assert_eq!(word3(&slots.0[2]) & INDEX_MASK, other, "given its own");
    }

    /// R2 offline, on real records (`VICTORY_HEAP_DUMP_FILE`, a dump of
    /// `VICTORY_HEAP_DUMP`; ignored: run it by hand with
    /// `VICTORY_SLOT_VIEW=1 VICTORY_RECORD_INDEX=1`). Every slot of the
    /// captured heap goes through the heap sync's write, then again as if
    /// the title copied every record (all found by their dword 3), then once
    /// more with the dwords 3 scrambled across slots (each record keyed by
    /// its view again). Checks that each record of ours names its slot's
    /// entry, and prints the counts and the time per record.
    #[test]
    #[ignore]
    fn a_captured_heap_goes_through_the_heap_sync() {
        let Ok(path) = std::env::var("VICTORY_HEAP_DUMP_FILE") else {
            return;
        };
        assert!(
            records_on(),
            "run with VICTORY_SLOT_VIEW=1 VICTORY_RECORD_INDEX=1"
        );
        let bytes = std::fs::read(&path).unwrap();
        let slots = (bytes.len() / RECORD) as u32;
        // On 32 bytes, as a heap holds them.
        let mut heap_bytes: Vec<Slots> = (0..slots.div_ceil(4))
            .map(|_| Slots([[0; RECORD]; 4]))
            .collect();
        let records: &mut [[u8; RECORD]] = unsafe {
            std::slice::from_raw_parts_mut(heap_bytes.as_mut_ptr().cast(), heap_bytes.len() * 4)
        };
        for (r, b) in records.iter_mut().zip(bytes.chunks_exact(RECORD)) {
            r.copy_from_slice(b);
        }
        let Some(heap) = HostHeap::new(false, slots) else {
            return; // no host GPU
        };
        let ours = |r: &[u8; RECORD]| r[..4] == VIEW_TAG.to_le_bytes();
        let n_ours = records[..slots as usize].iter().filter(|r| ours(r)).count();
        // Dwords 4-7 as `descriptor::record` writes them now (a dump from a
        // build before had leftovers there).
        for r in records.iter_mut().filter(|r| ours(r)) {
            r[16..].fill(0);
        }
        let word3 = |r: &[u8; RECORD]| u32::from_le_bytes(r[12..16].try_into().unwrap());
        // Records naming a view that lives in this process (a table entry's
        // view is gone here: those are left unstamped, as in a run).
        let live = |r: &[u8; RECORD]| {
            let w = |at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
            ours(r) && super::super::super::view_alive(w(4), w(8))
        };
        let check = |records: &[[u8; RECORD]], what: &str| {
            let mut bad = 0;
            for (title, r) in records[..slots as usize].iter().enumerate() {
                if live(r) && word3(r) & INDEX_MASK != heap.entry_of(title as u32) {
                    bad += 1;
                }
            }
            assert_eq!(
                bad, 0,
                "{what}: records whose dword 3 is not their slot's entry"
            );
        };
        let counts = || {
            RECORDS
                .each_ref()
                .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed))
        };
        counts();
        let pass = |records: &[[u8; RECORD]]| {
            let began = std::time::Instant::now();
            for (title, r) in records[..slots as usize].iter().enumerate() {
                heap.entry_write(title as u32, r.as_ptr() as u64, false);
            }
            began.elapsed().as_nanos() as f64 / f64::from(slots)
        };
        let first = pass(records);
        let c1 = counts();
        check(records, "first pass");
        let again = pass(records);
        let c2 = counts();
        check(records, "copied");
        let n_live = records[..slots as usize].iter().filter(|r| live(r)).count();
        // Scramble: each record of ours takes the next one's dword 3.
        let words: Vec<u32> = records.iter().map(word3).collect();
        for (k, r) in records.iter_mut().enumerate() {
            if ours(r) {
                let w = words[(k + 1) % words.len()];
                r[12..16].copy_from_slice(&w.to_le_bytes());
            }
        }
        let scrambled = pass(records);
        let c3 = counts();
        check(records, "scrambled");
        let distinct = {
            let mut e: Vec<u32> = (0..slots)
                .map(|t| heap.entry_of(t))
                .filter(|&e| e != 0)
                .collect();
            e.sort_unstable();
            e.dedup();
            e.len()
        };
        eprintln!(
            "{path}: {slots} slots, {n_ours} records of ours ({n_live} live here), {distinct} entries; ns/record: first {first:.0}, \
             copied {again:.0}, scrambled {scrambled:.0}; [stamped, raced, named, unaligned, stand-in, guarded]: \
             {c1:?} {c2:?} {c3:?}"
        );
        assert_eq!(c2[0], 0, "a copied record needs no stamp");
    }

    /// Run 677: the title reused memory in a live view heap for a list node
    /// (its `next` pointer over dwords 2-3), a stale tag of ours left in
    /// front. Such bytes are no record to stamp; a whole record of ours is.
    #[test]
    fn a_stale_tag_in_front_of_title_data_is_not_stamped() {
        let [i, generation] = super::super::super::constant_words(0x1_0000, 256).unwrap();
        let mut r = [0u8; RECORD];
        r[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
        r[4..8].copy_from_slice(&i.to_le_bytes());
        r[8..12].copy_from_slice(&generation.to_le_bytes());
        assert!(stamp_guard(&r), "a whole live record of ours");
        let mut node = r;
        node[8..16].copy_from_slice(&0x0000_0000_1362_ffe8u64.to_le_bytes());
        assert!(!stamp_guard(&node), "a pointer where the view's words were");
        let mut tail = r;
        tail[16..24].copy_from_slice(&0xd04_1886a8u64.to_le_bytes());
        assert!(!stamp_guard(&tail), "title bytes after the record's words");
        // A table entry's record whose view is gone.
        assert!(!stamp_guard(&record(7)));
    }

    /// R2.4 frame to frame (run 680's flicker): a constant entry a table's
    /// draw made stays as it was made through the heap's buffer-view pass
    /// (which makes buffer views for draws: `mirror` with `for_draw`) and
    /// the next frame's draw of the same table, which finds it made.
    #[test]
    fn a_constant_entry_stays_made_from_frame_to_frame() {
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let Some((buffer, _)) = crate::host::host().and_then(|h| h.upload_buffer(65536)) else {
            return;
        };
        // SAFETY: a live buffer.
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        let [i, generation] = super::super::super::constant_words(0x7_0000_1010, 256).unwrap();
        let mut slots = Slots([[0; RECORD]; 4]);
        slots.0[0][..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
        slots.0[0][4..8].copy_from_slice(&i.to_le_bytes());
        slots.0[0][8..12].copy_from_slice(&generation.to_le_bytes());
        let handle = slots.0[0].as_ptr() as u64;
        let use_count = |k: usize| TABLE_COUNTS[k].load(std::sync::atomic::Ordering::Relaxed);
        // Frame 1: the sync makes the entry; the table's draw makes the
        // constant view (16 bytes past 256: rows 1).
        heap.entry_write(5, handle, false);
        let e = heap.entry_of(5);
        assert_ne!(e, 0);
        // Made with its entry if the constant has a host copy here (the
        // sync's own make); else by this draw, at a place of our buffer: 16
        // bytes in under `VICTORY_PORT_CBV=aligned` (made on the 256 below),
        // else on 256 as the copies are (a constant buffer view off 256 is
        // invalid: this test removed the device that way, failing the
        // SLOT_VIEW=1 suite's later GPU tests).
        let created =
            made_of(heap.id, heap.count)[e as usize].load(std::sync::atomic::Ordering::Relaxed);
        let gpu = if created != 0 {
            created
        } else if crate::port_cbv::aligned() {
            base + 256 + 16
        } else {
            base + 256
        };
        let over = use_count(7);
        assert!(heap.table_constant(5, handle, gpu, 256, Some(buffer.clone())));
        let made =
            made_of(heap.id, heap.count)[e as usize].load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(made, gpu);
        // The buffer-view pass makes the entry for draws: left as it is.
        let own = heap.record_handle(e).unwrap();
        heap.mirror(e, own, true);
        assert_eq!(
            made_of(heap.id, heap.count)[e as usize].load(std::sync::atomic::Ordering::Relaxed),
            gpu,
            "the pass made the constant entry over"
        );
        assert_eq!(use_count(7), over, "made over by another writer");
        // Frame 2: the same table's draw finds it made.
        let found = use_count(1);
        heap.entry_write(5, handle, false);
        assert!(heap.table_constant(5, handle, gpu, 256, Some(buffer.clone())));
        assert_eq!(use_count(1), found + 1, "found made");
        // The copy elsewhere: never made over; the table goes to dynamic slots.
        assert!(!heap.table_constant(5, handle, gpu + 256, 256, Some(buffer.clone())));
        assert_eq!(
            made_of(heap.id, heap.count)[e as usize].load(std::sync::atomic::Ordering::Relaxed),
            gpu
        );
        // Let go of, and freed once its submissions have run: counted as
        // freed, not as made over (run 683 counted every free as that).
        let saved = crate::host::set_submissions(30, 30);
        let (over, freed) = (use_count(7), use_count(8));
        let zero = [0u8; RECORD];
        heap.entry_write(5, zero.as_ptr() as u64, false);
        crate::host::set_submissions(31, 31);
        heap.entries_ready();
        assert_eq!(use_count(8), freed + 1, "freed");
        assert_eq!(use_count(7), over, "a free is not a rewrite");
        assert_eq!(
            made_of(heap.id, heap.count)[e as usize].load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        crate::host::set_submissions(saved.0, saved.1);
    }

    /// R2's walk, per record (main 11-28, after run 685: the R2.4 walk took
    /// ~94 ms a frame summed, as much as the slots it saved). Ignored: run by
    /// hand, `VICTORY_SLOT_VIEW=1 VICTORY_RECORD_TABLES=1
    /// VICTORY_PORT_CBV=aligned ... walk_bench --ignored --nocapture`.
    /// Tables of 8 records as mission1 has them (a constant, two textures,
    /// five buffer views), views live in this process; each step of the
    /// walk timed per record once the entries exist, on one thread and on
    /// six at once (the recorders share the heap's locks), against one
    /// atomic load per record (a read-only draw path).
    #[test]
    #[ignore]
    fn walk_bench() {
        use std::sync::atomic::Ordering::Relaxed;
        if !on() {
            return;
        }
        const TABLES: usize = 1024;
        const N: usize = 8;
        const SLOTS: usize = TABLES * N;
        let Some(heap) = HostHeap::new(false, SLOTS as u32 + 64) else {
            return; // no host GPU
        };
        let Some((upload, _)) = crate::host::host().and_then(|h| h.upload_buffer(1 << 22)) else {
            return;
        };
        // SAFETY: a live buffer.
        let upload_gpu = unsafe { upload.GetGPUVirtualAddress() };
        let mut memory: Vec<Slots> = (0..SLOTS / 4).map(|_| Slots([[0; RECORD]; 4])).collect();
        let base = memory.as_mut_ptr() as u64;
        let at = |s: usize| base + s as u64 * 32;
        let textures: Vec<crate::descriptor::This> = (0..64)
            .map(|i| crate::resource::test_texture(4 + (i % 4) as u64, 4))
            .collect();
        let buffers: Vec<crate::descriptor::This> = (0..256)
            .map(|_| crate::resource::test_buffer(65536))
            .collect();
        let null = std::ptr::null();
        for s in 0..SLOTS {
            match s % N {
                0 => {
                    let address = 0x7_0000_0000u64 + s as u64 * 256;
                    let desc = [address as u32, (address >> 32) as u32, 256, 0];
                    crate::descriptor::create_cbv(null, &desc, at(s));
                }
                1 | 2 => {
                    crate::descriptor::create_srv(null, textures[s % 64], std::ptr::null(), at(s))
                }
                _ => crate::descriptor::create_srv(null, buffers[s % 256], std::ptr::null(), at(s)),
            }
        }
        let gpu_of = |s: usize| upload_gpu + (s as u64 % 16384) * 256;
        // The entries made, the constants made (as the first draws would).
        for s in 0..SLOTS {
            heap.mirror_title(s as u32, at(s), s % N != 0);
            if s % N == 0 {
                heap.table_constant(s as u32, at(s), gpu_of(s), 256, Some(upload.clone()));
            }
        }
        // Where each constant's entry was made (where the draws find it).
        let made_at: Vec<u64> = (0..SLOTS)
            .map(|s| {
                let e = heap.entry_of(s as u32);
                made_of(heap.id, heap.count)
                    .get(e as usize)
                    .map_or(0, |m| m.load(Relaxed))
            })
            .collect();
        let gpu_of = |s: usize| {
            if made_at[s] != 0 {
                made_at[s]
            } else {
                gpu_of(s)
            }
        };
        // Made for draws once, as the first draws of each slot do.
        for s in 0..SLOTS {
            if s % N != 0 {
                heap.draw_slot(s as u32, at(s));
            }
        }
        let read_only: Vec<std::sync::atomic::AtomicU32> = (0..SLOTS)
            .map(|s| std::sync::atomic::AtomicU32::new(heap.entry_of(s as u32)))
            .collect();
        type Step<'a> = (&'a str, Box<dyn Fn(usize) -> u64 + Sync + 'a>);
        let steps: Vec<Step> = vec![
            (
                "one atomic load (read-only path)",
                Box::new(|s: usize| u64::from(read_only[s].load(Relaxed))),
            ),
            (
                "descriptor::view",
                Box::new(|s: usize| u64::from(crate::descriptor::view(at(s)).is_some())),
            ),
            (
                "entry_of (Entries lock)",
                Box::new(|s: usize| u64::from(heap.entry_of(s as u32))),
            ),
            (
                "mirror_title, not for a draw",
                Box::new(|s: usize| u64::from(heap.mirror_title(s as u32, at(s), false).is_some())),
            ),
            (
                "mirror_title for a draw (non-constants)",
                Box::new(|s: usize| {
                    if s % N != 0 {
                        return u64::from(heap.mirror_title(s as u32, at(s), true).is_some());
                    }
                    0
                }),
            ),
            (
                "table_constant, found (constants)",
                Box::new(|s: usize| {
                    if s % N == 0 {
                        return u64::from(heap.table_constant(
                            s as u32,
                            at(s),
                            gpu_of(s),
                            256,
                            Some(upload.clone()),
                        ));
                    }
                    0
                }),
            ),
            (
                "tabled marks",
                Box::new(|s: usize| {
                    if s % N == 1 || s % N == 2 {
                        heap.texture_slot_tabled(s as u32, true);
                    } else {
                        heap.buffer_slot_tabled(s as u32);
                    }
                    0
                }),
            ),
            (
                "slot_lookup",
                Box::new(|s: usize| u64::from(heap.slot_lookup(s as u32, at(s)).is_ok())),
            ),
            (
                "draw_slot (non-constants)",
                Box::new(|s: usize| {
                    if s % N == 0 {
                        return 0;
                    }
                    u64::from(heap.draw_slot(s as u32, at(s)).is_some())
                }),
            ),
            (
                "constant_found (constants)",
                Box::new(|s: usize| {
                    if s % N != 0 {
                        return 0;
                    }
                    u64::from(heap.constant_found(s as u32, at(s), gpu_of(s)))
                }),
            ),
            (
                "the walk read-only (VICTORY_SLOT_READONLY)",
                Box::new(|s: usize| {
                    if s % N != 0 {
                        return 0;
                    }
                    let mut made = 0u64;
                    for r in s..s + N {
                        match crate::descriptor::view(at(r)) {
                            Some(crate::descriptor::View::Constant(..)) => {
                                if !heap.constant_found(r as u32, at(r), gpu_of(r)) {
                                    heap.mirror_title(r as u32, at(r), false);
                                    heap.table_constant(
                                        r as u32,
                                        at(r),
                                        gpu_of(r),
                                        256,
                                        Some(upload.clone()),
                                    );
                                }
                                heap.buffer_slot_tabled(r as u32);
                            }
                            Some(view) => {
                                if heap.draw_slot_seen(r as u32, at(r)) {
                                    made += 1;
                                    if super::super::is_texture_view(&view) {
                                        heap.texture_slot_tabled(r as u32, true);
                                    } else {
                                        heap.buffer_slot_tabled(r as u32);
                                    }
                                }
                            }
                            None => {
                                heap.mirror_title(r as u32, at(r), false);
                            }
                        }
                    }
                    made
                }),
            ),
            (
                "the walk as record_table does it (no place, no readable)",
                Box::new(|s: usize| {
                    // Per table: three passes over its records, as record_table.
                    if s % N != 0 {
                        return 0;
                    }
                    let views: Vec<_> =
                        (s..s + N).map(|r| crate::descriptor::view(at(r))).collect();
                    for r in s..s + N {
                        if matches!(views[r - s], Some(crate::descriptor::View::Constant(..))) {
                            heap.mirror_title(r as u32, at(r), false);
                            heap.table_constant(
                                r as u32,
                                at(r),
                                gpu_of(r),
                                256,
                                Some(upload.clone()),
                            );
                            heap.buffer_slot_tabled(r as u32);
                        }
                    }
                    for r in s..s + N {
                        match &views[r - s] {
                            Some(crate::descriptor::View::Constant(..)) => {}
                            Some(view) => {
                                if heap.mirror_title(r as u32, at(r), true).is_some() {
                                    if super::super::is_texture_view(view) {
                                        heap.texture_slot_tabled(r as u32, true);
                                    } else {
                                        heap.buffer_slot_tabled(r as u32);
                                    }
                                }
                            }
                            None => {
                                heap.mirror_title(r as u32, at(r), false);
                            }
                        }
                    }
                    u64::from(views.len() as u32)
                }),
            ),
        ];
        let rounds = 20;
        let time = |step: &(dyn Fn(usize) -> u64 + Sync), threads: usize| -> f64 {
            let total = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        scope.spawn(move || {
                            let mut sum = 0u64;
                            let began = std::time::Instant::now();
                            for round in 0..rounds {
                                // Each thread from its own place in the heap.
                                let first = (t * SLOTS / threads.max(1) + round * N) % SLOTS;
                                for i in 0..SLOTS {
                                    sum = sum.wrapping_add(step((first + i) % SLOTS));
                                }
                            }
                            let ns = began.elapsed().as_nanos() as f64;
                            std::hint::black_box(sum);
                            ns
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).sum::<f64>()
            });
            total / (threads * rounds * SLOTS) as f64
        };
        println!("walk_bench: ns per record ({SLOTS} records in tables of {N}; per thread)");
        for (name, step) in &steps {
            flush_counts();
            let before = READONLY_COUNTS.each_ref().map(|c| c.load(Relaxed));
            let one = time(step.as_ref(), 1);
            let six = time(step.as_ref(), 6);
            flush_counts();
            let [quick, locked] = [
                READONLY_COUNTS[0].load(Relaxed) - before[0],
                (1..4)
                    .map(|i| READONLY_COUNTS[i].load(Relaxed) - before[i])
                    .sum(),
            ];
            if quick + locked > 0 {
                println!(
                    "  ({name}: {quick} records without a lock, {locked} the locked way, this thread's)"
                );
            }
            println!("  {name:58} 1 thread {one:8.1}   6 threads {six:8.1}");
        }
        drop(memory);
    }

    /// Title slot 5's record at `a` (our own memory standing for the
    /// title's), with a live texture view of `texture` written there.
    fn texture_record(texture: crate::descriptor::This) -> (Box<Slots>, u64) {
        let slots = Box::new(Slots([[0; RECORD]; 4]));
        let a = slots.0[0].as_ptr() as u64;
        crate::descriptor::create_srv(std::ptr::null(), texture, std::ptr::null(), a);
        (slots, a)
    }

    /// `VICTORY_SLOT_READONLY` (main 11-28): a slot the title writes after
    /// the sync named its entry and before a draw reads it is made by the
    /// locked way, from the record it holds now: the draw never gets the
    /// entry of the record the slot held (whose word it finds).
    #[test]
    fn a_slot_written_after_the_sync_takes_the_locked_way() {
        use std::sync::atomic::Ordering::Relaxed;
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let (ta, tb) = (
            crate::resource::test_texture(4, 4),
            crate::resource::test_texture(8, 4),
        );
        let (_slots, a) = texture_record(ta);
        // The sync names A's entry; the first draw makes it for draws.
        heap.entry_write(5, a, false);
        let ea = heap.entry_of(5);
        assert_ne!(ea, 0);
        assert!(heap.draw_slot(5, a).is_some());
        let quick = {
            flush_counts();
            READONLY_COUNTS[0].load(Relaxed)
        };
        assert_eq!(
            heap.draw_slot(5, a),
            Some(crate::descriptor::View::Shader(ta as usize, None))
        );
        assert_eq!(
            {
                flush_counts();
                READONLY_COUNTS[0].load(Relaxed)
            },
            quick + 1,
            "read without a lock"
        );
        // The title writes B into the slot; no sync before the draw.
        crate::descriptor::create_srv(std::ptr::null(), tb, std::ptr::null(), a);
        let (quick, locked) = (
            {
                flush_counts();
                READONLY_COUNTS[0].load(Relaxed)
            },
            {
                flush_counts();
                READONLY_COUNTS[1].load(Relaxed)
            },
        );
        assert_eq!(
            heap.draw_slot(5, a),
            Some(crate::descriptor::View::Shader(tb as usize, None)),
            "B's view, never A's"
        );
        assert_eq!(
            {
                flush_counts();
                READONLY_COUNTS[0].load(Relaxed)
            },
            quick,
            "not read without a lock"
        );
        assert_eq!(
            {
                flush_counts();
                READONLY_COUNTS[1].load(Relaxed)
            },
            locked + 1,
            "the locked way"
        );
        let eb = heap.entry_of(5);
        assert!(eb != 0 && eb != ea, "the slot names B's entry");
        // And B's word from here on.
        assert_eq!(
            heap.draw_slot(5, a),
            Some(crate::descriptor::View::Shader(tb as usize, None))
        );
        assert_eq!(
            {
                flush_counts();
                READONLY_COUNTS[0].load(Relaxed)
            },
            quick + 1
        );
    }

    /// `VICTORY_SLOT_READONLY`: an entry made null since a draw made it
    /// (`unmake`: another view of its memory was made) is not read without
    /// a lock; the locked way makes it again.
    #[test]
    fn an_entry_made_null_since_is_not_read_without_a_lock() {
        use std::sync::atomic::Ordering::Relaxed;
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let t = crate::resource::test_texture(4, 4);
        let (_slots, a) = texture_record(t);
        heap.entry_write(5, a, false);
        assert!(heap.draw_slot(5, a).is_some());
        let e = heap.entry_of(5);
        heap.note_unmade(e);
        let locked = {
            flush_counts();
            READONLY_COUNTS[Miss::Unmade as usize].load(Relaxed)
        };
        assert!(heap.draw_slot(5, a).is_some());
        assert_eq!(
            {
                flush_counts();
                READONLY_COUNTS[Miss::Unmade as usize].load(Relaxed)
            },
            locked + 1,
            "the locked way"
        );
        let quick = {
            flush_counts();
            READONLY_COUNTS[0].load(Relaxed)
        };
        assert!(heap.draw_slot(5, a).is_some());
        assert_eq!(
            {
                flush_counts();
                READONLY_COUNTS[0].load(Relaxed)
            },
            quick + 1,
            "made again: read without a lock"
        );
    }

    /// The grave (main 11-28): an entry a list recorded already reads, let
    /// go of before the list is submitted, is freed only once a submission
    /// begun after the let-go has run, not when those begun before have.
    #[test]
    fn a_let_go_entry_waits_for_a_submission_begun_after() {
        if !on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let (ta, tb) = (
            crate::resource::test_texture(4, 4),
            crate::resource::test_texture(8, 4),
        );
        let saved = crate::host::set_submissions(40, 40);
        let (_slots, a) = texture_record(ta);
        heap.entry_write(5, a, false);
        let e = heap.entry_of(5);
        // A list records a draw that reads slot 5; not submitted yet.
        assert!(heap.draw_slot(5, a).is_some());
        // The title writes another record there and the sync sees it.
        crate::descriptor::create_srv(std::ptr::null(), tb, std::ptr::null(), a);
        heap.entry_write(5, a, false);
        assert_ne!(heap.entry_of(5), e);
        let freed = |heap: &HostHeap| {
            heap.entries
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .free
                .contains(&e)
        };
        // Every submission begun before the let-go has run: kept.
        heap.entries_ready();
        assert!(!freed(&heap), "kept for the list not yet submitted");
        // The list goes as submission 41, running: kept.
        crate::host::set_submissions(41, 40);
        heap.entries_ready();
        assert!(!freed(&heap), "kept while it runs");
        // It has run: freed.
        crate::host::set_submissions(41, 41);
        heap.entries_ready();
        assert!(freed(&heap), "freed after the submission begun after");
        crate::host::set_submissions(saved.0, saved.1);
    }

    /// `VICTORY_SLOT_READONLY`, the entry's own "made for draws" (run 689:
    /// the slot's was lost at every publish): a slot that newly names an
    /// entry a draw made is read without a lock at once; the entry freed
    /// and given another record is not ready until a draw makes it again.
    #[test]
    fn an_entry_made_for_draws_stays_ready_until_freed_and_reused() {
        use std::sync::atomic::Ordering::Relaxed;
        // Draws make entries here: under D1 or D1-lite the sync does
        // (`record_views_tests`).
        if !on() || super::super::record_views::sync_makes() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let counts = |i: usize| {
            flush_counts();
            READONLY_COUNTS[i].load(Relaxed)
        };
        let (ta, tb, tc) = (
            crate::resource::test_texture(4, 4),
            crate::resource::test_texture(8, 4),
            crate::resource::test_texture(12, 4),
        );
        let saved = crate::host::set_submissions(50, 50);
        let (_a, a) = texture_record(ta);
        // Slot 5: the sync names A's entry; the first draw makes it.
        heap.entry_write(5, a, false);
        let e = heap.entry_of(5);
        let not_ready = counts(Miss::NotReady as usize);
        assert!(heap.draw_slot(5, a).is_some());
        assert_eq!(
            counts(Miss::NotReady as usize),
            not_ready + 1,
            "the first draw makes it"
        );
        // Slot 9 gets the same record: the same entry, ready at once.
        let (_a9, a9) = texture_record(ta);
        heap.entry_write(9, a9, false);
        assert_eq!(heap.entry_of(9), e);
        let quick = counts(0);
        assert!(heap.draw_slot(9, a9).is_some());
        assert_eq!(counts(0), quick + 1, "made for draws already: no lock");
        // Both slots let go of it; freed once a later submission has run.
        crate::descriptor::create_srv(std::ptr::null(), tb, std::ptr::null(), a);
        crate::descriptor::create_srv(std::ptr::null(), tb, std::ptr::null(), a9);
        heap.entry_write(5, a, false);
        heap.entry_write(9, a9, false);
        crate::host::set_submissions(51, 51);
        heap.entries_ready();
        assert!(
            heap.entries
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .free
                .contains(&e)
        );
        assert!(!bit(&heap.ready, e), "a freed entry is not ready");
        // Re-used for record C (slot 7): not ready until a draw makes it.
        let (_c, c) = texture_record(tc);
        heap.entry_write(7, c, false);
        assert_eq!(heap.entry_of(7), e, "the freed entry is re-used");
        let not_ready = counts(Miss::NotReady as usize);
        assert_eq!(
            heap.draw_slot(7, c),
            Some(crate::descriptor::View::Shader(tc as usize, None))
        );
        assert_eq!(
            counts(Miss::NotReady as usize),
            not_ready + 1,
            "re-used: made again first"
        );
        let quick = counts(0);
        assert!(heap.draw_slot(7, c).is_some());
        assert_eq!(counts(0), quick + 1);
        crate::host::set_submissions(saved.0, saved.1);
    }
}
