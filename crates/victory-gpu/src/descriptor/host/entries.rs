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
}

impl Entries {
    /// Entries for a heap of `count` host slots and title slots up to
    /// `slots`.
    pub(super) fn new(count: u32, slots: u32) -> Entries {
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
        }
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
            self.grave.push_back((crate::host::started(), e));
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
        let mut null_new = None;
        let (e, fresh, e_handle) = {
            let mut en = entries.lock().unwrap_or_else(|e| e.into_inner());
            if title as usize >= en.slot_entry.len() {
                return None;
            }
            let (mut e, fresh) = en.entry_for(&record);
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
            if !fresh && !for_draw && null_new.is_none() && !remake {
                COUNTS[0].fetch_add(u64::from(e != 0), Relaxed);
                let store = self.entry_named(&mut en, title, e, None);
                drop(en);
                if store {
                    self.store_slot_view(title, e);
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
        // A new entry is made; an existing one again only for a draw (one
        // left to draws is made by the first draw that reads it).
        let view = match e_handle {
            Some(h) if fresh || for_draw => self.mirror(e, h, for_draw),
            _ => None,
        };
        let mut en = entries.lock().unwrap_or_else(|e| e.into_inner());
        let store = self.entry_named(&mut en, title, e, e_handle);
        drop(en);
        if store {
            self.store_slot_view(title, e);
        }
        view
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
            en.slot_entry[title as usize] = kept;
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
        en.slot_entry[title as usize] = e;
        en.unref(old);
        true
    }

    /// The key host slot `e` was last made from (0: unmade).
    fn key_at(&self, e: u32) -> u64 {
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        made.get(e as usize).copied().unwrap_or(0)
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
                en.slot_entry[title as usize] = new;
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
                    done.push(e);
                }
            }
            (ready, done)
        };
        for &(title, new, _) in &ready {
            self.store_slot_view(title, new);
        }
        for &e in &done {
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
    let [hit, made, none, freed, held, remade] =
        [0, 1, 2, 3, 4, 5].map(|i| COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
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
        let mut en = Entries::new(8, 16);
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
        let mut en = Entries::new(8, 16);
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
        let mut en = Entries::new(3, 16);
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
        crate::host::set_submissions(11, 11);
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
}
