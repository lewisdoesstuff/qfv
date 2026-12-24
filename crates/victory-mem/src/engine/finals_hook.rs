//! The engine's side of the title-stated final ranges (`crate::finals`):
//! what a title event (told by victory-hle's `xmem/finals.rs`) does to the
//! guard table, the registry and the verifier.

use super::{Engine, ProtectAs, Vp, locked};
use crate::finals::{Buffer, Class, Ended, Final, Lock, NotFinal, Windows, note_unlock, notify};
use crate::guard::unit_mask;
use crate::{PhysPage, PhysRange, Range};

/// The whole units of `runs`, merged by page.
fn whole(runs: &[PhysRange]) -> Vec<(PhysPage, u16)> {
    crate::final_class::whole_units(runs)
}

/// Every unit `runs` touch (any overlap), merged by page.
fn touched(runs: &[PhysRange]) -> Vec<(PhysPage, u16)> {
    let mut v: Vec<(PhysPage, u16)> = runs
        .iter()
        .map(|r| (r.page, unit_mask(r.offset, r.len)))
        .filter(|(_, m)| *m != 0)
        .collect();
    v.sort_unstable_by_key(|(p, _)| *p);
    let mut out: Vec<(PhysPage, u16)> = Vec::with_capacity(v.len());
    for (p, m) in v {
        match out.last_mut() {
            Some(last) if last.0 == p => last.1 |= m,
            _ => out.push((p, m)),
        }
    }
    out
}

/// `a` with the units of `b` taken out (both merged by page, sorted).
fn minus(a: &[(PhysPage, u16)], b: &[(PhysPage, u16)]) -> Vec<(PhysPage, u16)> {
    a.iter()
        .map(|&(p, m)| {
            let out = b
                .binary_search_by_key(&p, |x| x.0)
                .map_or(m, |i| m & !b[i].1);
            (p, out)
        })
        .filter(|(_, m)| *m != 0)
        .collect()
}

/// `a` and `b` together (merged by page, sorted).
fn union(a: &[(PhysPage, u16)], b: &[(PhysPage, u16)]) -> Vec<(PhysPage, u16)> {
    let mut v: Vec<(PhysPage, u16)> = a.iter().chain(b).copied().collect();
    v.sort_unstable_by_key(|(p, _)| *p);
    let mut out: Vec<(PhysPage, u16)> = Vec::with_capacity(v.len());
    for (p, m) in v {
        match out.last_mut() {
            Some(last) if last.0 == p => last.1 |= m,
            _ => out.push((p, m)),
        }
    }
    out
}

impl Engine {
    /// Whether title `[at, at + len)` meets the page table's window (class
    /// B can lie only there): a buffer wholly outside it (class A or C) has
    /// no guard and no hash to spare, and its events stop here (counted).
    fn finals_in_window(&self, class: Class, at: u64, len: u64) -> bool {
        let w = self.pages.window();
        let end = at.saturating_add(len.max(1));
        let meets = at < w.end && end > w.start;
        if !meets {
            self.finals.count_outside(class, len);
        }
        meets
    }

    /// The class B physical runs of title `[at, at + len)`, and their bytes.
    fn finals_runs(&self, at: u64, len: u64) -> (Vec<PhysRange>, u64) {
        let len = len.min(u64::MAX - at);
        if len == 0 {
            return (Vec::new(), 0);
        }
        let runs = self.class_b_runs(&[Range::new(at, len)]);
        let bytes = runs.iter().map(|r| u64::from(r.len)).sum();
        (runs, bytes)
    }

    /// Applies a title end event's OS changes now, before the title's call
    /// goes on (its next store must fault).
    fn finals_protect(&self, ops: &[crate::guard::GuardOp]) {
        if ops.is_empty() {
            return;
        }
        if let Some(protector) = self.protector.get() {
            let pages: Vec<PhysPage> = ops.iter().map(|o| o.page).collect();
            let _p = self.lock_protect_pages(&pages);
            protector.protect_as(Vp::Final, ops);
        }
    }

    /// Ends the final generation of `units` (all final or pending ones, any
    /// class), re-arming the open ones; counted for `class` under `why`.
    fn finals_end_units(&self, class: Class, why: Ended, units: &[(PhysPage, u16)]) -> u64 {
        if units.is_empty() {
            return 0;
        }
        let (ops, ended, rearmed) = self.guards.end_final_hooked(units, false);
        self.finals_protect(&ops);
        if ended != 0 && (cfg!(test) || crate::final_class::final_check_on()) {
            let mut fc = locked(&self.final_check);
            for &(page, mask) in units {
                fc.forget(page, mask);
            }
        }
        self.finals.count_ended(class, why, ended, rearmed);
        ended
    }

    /// Title `[start, start + len)` is final from now on, of `class`, with a
    /// new generation, in place of any final range it overlaps (whose units
    /// outside it end). `origin` is where the class's end events name it.
    /// Returns the generation (0: nothing in class B to make final).
    pub fn final_range_made(&self, class: Class, start: u64, len: u64, origin: u64) -> u64 {
        if !crate::finals::class_on(class) || len == 0 {
            return 0;
        }
        let Some(end) = start.checked_add(len) else {
            return 0;
        };
        let (runs, b_bytes) = self.finals_runs(start, len);
        self.finals.count_made(class, len, b_bytes);
        let units = whole(&runs);
        let generation = self.finals.next_generation();
        let gone = self.finals.insert_replacing(Final {
            start,
            end,
            generation,
            class,
            origin,
            units: units.clone(),
        });
        // What the ranges it replaces held outside it is not final any more.
        for g in &gone {
            let left = minus(&g.units, &units);
            self.finals_end_units(g.class, Ended::Replaced, &left);
        }
        if units.is_empty() {
            return generation;
        }
        let m = self.guards.mark_final_hooked(&units);
        self.finals.count_marks(class, &m);
        let source = class.source();
        let made = m.now + m.pending;
        self.final_by_source[source as usize].fetch_add(made, std::sync::atomic::Ordering::Relaxed);
        let left = m.watched + m.unguarded + m.pinned;
        self.final_skipped_source[source as usize]
            .fetch_add(left, std::sync::atomic::Ordering::Relaxed);
        if made != 0 && (cfg!(test) || crate::final_class::final_check_on()) {
            let origin = crate::final_class::Origin {
                source,
                va: start,
                len,
                round: 0,
            };
            let mut fc = locked(&self.final_check);
            for &(page, mask) in &units {
                fc.note(page, mask, origin);
            }
        }
        generation
    }

    /// The title's end event `why` over title `[start, start + len)`: the
    /// final ranges there end, every final or pending unit the range
    /// touches (any class: the title hands the range out again, or writes
    /// it now) leaves the final class and the open ones are armed again.
    /// The release listeners hear of it. Returns the units ended.
    pub fn final_range_ended(&self, class: Class, why: Ended, start: u64, len: u64) -> u64 {
        if !crate::finals::class_on(class) || len == 0 {
            return 0;
        }
        let end = start.saturating_add(len);
        let gone = self.finals.remove_overlapping(start, end);
        let (runs, _) = self.finals_runs(start, len);
        let mut units = touched(&runs);
        for g in &gone {
            units = union(&units, &g.units);
        }
        let n = self.finals_end_units(class, why, &units);
        if gone.is_empty() && n == 0 {
            self.finals.count_idle_end(class);
        }
        notify(class, why, start, end);
        n
    }

    /// The final ranges of `class` named by `origin` end (a buffer's memory
    /// given back), with every unit of `[origin, origin + len)`.
    pub fn final_origin_ended(&self, class: Class, why: Ended, origin: u64, len: u64) -> u64 {
        if !crate::finals::class_on(class) {
            return 0;
        }
        let gone = self.finals.remove_origin(class, origin);
        let mut units = Vec::new();
        let mut far = origin.saturating_add(len);
        for g in &gone {
            units = union(&units, &g.units);
            far = far.max(g.end);
        }
        let span = far.saturating_sub(origin);
        if span != 0 {
            let (runs, _) = self.finals_runs(origin, span);
            units = union(&units, &touched(&runs));
        }
        let n = self.finals_end_units(class, why, &units);
        if gone.is_empty() && n == 0 {
            self.finals.count_idle_end(class);
        }
        notify(class, why, origin, far);
        n
    }

    // ---- the streaming pager ([`Class::Streamed`]) -----------------------

    /// The pager placed a resource whose physical chunks are `chunks` (title
    /// address in window A as its map names it, bytes): each is final from
    /// now on with a new generation.
    pub fn streamed_placed(&self, windows: Windows, chunks: &[(u64, u64)]) {
        self.finals.note_windows(windows);
        for &(at, size) in chunks {
            if at == 0 || size == 0 {
                continue;
            }
            self.final_range_made(Class::Streamed, at, size, at);
        }
    }

    /// The pager takes the physical chunk at `at` (window A), `size` bytes,
    /// back (`in_map`: through `xmem_resource_map_release_q`): what is final
    /// there stops being so before the range can be handed out again.
    pub fn streamed_released(&self, windows: Windows, at: u64, size: u64, in_map: bool) {
        self.finals.note_windows(windows);
        let why = if in_map {
            Ended::ReleasedInMap
        } else {
            Ended::Released
        };
        self.final_range_ended(Class::Streamed, why, at, size.max(1));
    }

    // ---- the write-combined heap ([`Class::WcHeap`]) ----------------------

    /// `gbuf_create_resource` returned true for `buf`; `allocates`: it
    /// allocated the memory; `initial_data`: it copied initial data in. With
    /// both, the buffer is final with a new generation; a fresh allocation
    /// without data ends what is final there.
    pub fn wcheap_created(&self, buf: Buffer, allocates: bool, initial_data: bool) {
        if !allocates || buf.memory == 0 || buf.len == 0 || !buf.owned_here() || buf.texture() {
            return;
        }
        if buf.end().is_none() || !self.finals_in_window(Class::WcHeap, buf.memory, buf.len) {
            return;
        }
        if initial_data {
            self.final_range_made(Class::WcHeap, buf.memory, buf.len, buf.memory);
        } else {
            self.final_range_ended(Class::WcHeap, Ended::Allocated, buf.memory, buf.len);
        }
    }

    /// `tex_lock` handed `lock` out (its pointer not yet back with the
    /// title): a lock that may write (any mode but read) on a buffer ends
    /// what is final in it and is noted open.
    pub fn wcheap_locked(&self, lock: Lock) {
        if !crate::finals::wcheap_on() || lock.mode == 1 {
            return;
        }
        let Some(buf) = lock.resource else {
            return;
        };
        if buf.texture()
            || buf.memory == 0
            || !self.finals_in_window(Class::WcHeap, buf.memory, buf.len)
        {
            return;
        }
        self.finals.lock_opened(buf.memory);
        // The lock's range and the buffer's: whatever the title may write.
        let (lo, hi) = if lock.ptr != 0 && lock.size != 0 {
            (
                lock.ptr.min(buf.memory),
                lock.ptr
                    .saturating_add(lock.size)
                    .max(buf.memory.saturating_add(buf.len)),
            )
        } else {
            (buf.memory, buf.memory.saturating_add(buf.len))
        };
        if hi > lo {
            self.final_range_ended(Class::WcHeap, Ended::LockOpened, lo, hi - lo);
        }
    }

    /// `tex_unlock(lock)` is about to run: the end of a write window. The
    /// locked part of the buffer is final with a new generation if the lock
    /// was a seen write lock (mode 2), its last opener, on a buffer (not a
    /// texture) whose memory it owns from the heap. A texture's Unmap, which
    /// follows on this thread, is told whether the lock was to read only.
    pub fn wcheap_unlocking(&self, lock: Lock) {
        if lock.resource.is_some_and(|r| r.texture()) {
            note_unlock((lock.mode == 1).then_some(lock.ptr));
        }
        if !crate::finals::wcheap_on() || lock.mode == 1 {
            // A read lock never opened an entry: it must not close one.
            return;
        }
        let Some(buf) = lock.resource else {
            return;
        };
        if buf.texture() || buf.memory == 0 {
            self.finals.unlock_skipped(NotFinal::Texture);
            return;
        }
        // As at its lock: a buffer outside the window was never noted open.
        if !self.finals_in_window(Class::WcHeap, buf.memory, buf.len) {
            return;
        }
        let seen = self.finals.lock_closed(buf.memory);
        let start = lock.ptr.max(buf.memory);
        let end = lock
            .ptr
            .saturating_add(lock.size)
            .min(buf.memory.saturating_add(buf.len));
        let why = match seen {
            None => Some(NotFinal::NoLock),
            Some(false) => Some(NotFinal::StillOpen),
            _ if lock.mode != 2 => Some(NotFinal::NotWrite),
            _ if !buf.owned_here() || lock.ptr == 0 || start >= end => Some(NotFinal::NotOwned),
            _ => None,
        };
        match why {
            Some(w) => self.finals.unlock_skipped(w),
            None => {
                self.final_range_made(Class::WcHeap, start, end - start, buf.memory);
            }
        }
    }

    /// `gbuf_release_parts` is about to give the buffer memory at `memory`
    /// (cpu kind `cpu_kind`) back: its final ranges end.
    pub fn wcheap_released(&self, memory: u64, cpu_kind: u8) {
        if memory == 0 || cpu_kind > 1 || !crate::finals::wcheap_on() {
            return;
        }
        self.finals.lock_forget(memory);
        self.final_origin_ended(Class::WcHeap, Ended::BufferReleased, memory, 0);
    }

    /// A write of ours into title `[at, at + len)` told by address (either
    /// pager window): the final ranges there end. Our writes told as
    /// physical runs end the units' generations in the guard table already
    /// ([`Engine::record_phys`], [`Engine::will_write_phys`]); this keeps
    /// the registry in step and re-arms the open units at once.
    pub fn finals_written(&self, at: u64, len: u64) {
        if self.finals.live() == 0 || len == 0 {
            return;
        }
        let w = self.finals.windows();
        for a in std::iter::once(at).chain(w.alias(at)) {
            let gone = self.finals.remove_overlapping(a, a.saturating_add(len));
            for g in &gone {
                self.finals_end_units(g.class, Ended::Written, &g.units);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::{GuardOp, Protect, UNIT};
    use crate::{Home, SectionId};

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(3),
            page,
        }
    }

    fn unit_run(page: u32, first: u32, n: u32) -> PhysRange {
        PhysRange {
            page: pg(page),
            offset: first * UNIT,
            len: n * UNIT,
        }
    }

    /// A protector that records what it was asked.
    #[derive(Default)]
    struct Rec(std::sync::Mutex<Vec<GuardOp>>);
    impl crate::engine::Protector for std::sync::Arc<Rec> {
        fn protect(&self, ops: &[GuardOp]) {
            self.0.lock().unwrap().extend_from_slice(ops);
        }
    }

    const POOL: u64 = 1 << 34;
    const PG: u64 = crate::PAGE;

    /// An engine with a class B placeholder over the pool's first 16 pages,
    /// pages 0..16 of section 3 mapped at them, `backed` backed by the card.
    fn rig(backed: &[u32]) -> (Engine, std::sync::Arc<Rec>) {
        let e = Engine::new(Range::new(POOL, 1 << 30));
        e.edit_ranges(|t| {
            t.insert(
                Range::new(POOL, 16 * PG),
                Home {
                    class: crate::Class::Section,
                    kind: crate::Kind::CardOnly,
                    arena: crate::ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        for i in 0..16u32 {
            e.map(POOL + u64::from(i) * PG, pg(i));
        }
        let rec = std::sync::Arc::new(Rec::default());
        e.set_protector(Box::new(rec.clone()));
        let pages: Vec<PhysPage> = backed.iter().map(|&p| pg(p)).collect();
        e.guards.after_push(&pages, &[]);
        rec.0.lock().unwrap().clear();
        (e, rec)
    }

    fn va(page: u32, unit: u32) -> u64 {
        POOL + u64::from(page) * PG + u64::from(unit * UNIT)
    }

    #[test]
    fn a_placed_chunk_is_final_and_its_release_rearms_the_open_units() {
        let (e, rec) = rig(&[1]);
        // The title wrote units 2..4 of page 1 (faults opened them; pushed).
        for u in 2..4 {
            assert!(matches!(
                e.guards.on_touch(pg(1), u * UNIT, true),
                crate::guard::Hit::Opened(_)
            ));
        }
        // The placement over units 0..8: armed ones final now, open ones
        // pending.
        e.streamed_placed(
            Windows {
                cpu: POOL,
                size: 16 * PG,
                gpu: POOL,
            },
            &[(va(1, 0), u64::from(8 * UNIT))],
        );
        assert_eq!(e.finals.marked(Class::Streamed), (6, 2));
        let f = e.guards.final_state(pg(1));
        assert_eq!(f.fin, 0b1111_0011);
        assert_eq!(f.pending, 0b1100);
        // Their push: final, not re-armed (no VirtualProtect for them).
        let (ops, hot) = e.guards.after_push(&[], &[unit_run(1, 2, 2)]);
        assert!(ops.is_empty(), "{ops:?}");
        assert!(hot.is_empty());
        assert_eq!(e.guards.final_state(pg(1)).fin, 0xff);
        assert_eq!(e.guards.armed_mask(pg(1)) & 0xff, 0b1111_0011);
        // A store on an armed final unit is seen (counted).
        assert!(matches!(
            e.guards.on_touch(pg(1), 0, true),
            crate::guard::Hit::Opened(_)
        ));
        assert_eq!(e.guards.counters().final_hooked_faults, 1);
        // The release: every final unit leaves the class; the open ones (2,
        // 3; unit 0 is open but no longer final) are armed again at once.
        rec.0.lock().unwrap().clear();
        let n = e.final_range_ended(
            Class::Streamed,
            Ended::Released,
            va(1, 0),
            u64::from(8 * UNIT),
        );
        assert_eq!(n, 7);
        assert_eq!(e.guards.final_state(pg(1)), Default::default());
        let ops = rec.0.lock().unwrap().clone();
        assert_eq!(
            ops,
            vec![GuardOp {
                page: pg(1),
                units: 0b1100,
                to: Protect::WriteGuard
            }]
        );
        assert_eq!(e.finals.live(), 0);
        assert_eq!(e.finals.ended_count(Class::Streamed, Ended::Released), 1);
    }

    #[test]
    fn a_hot_unit_stops_being_pushed_once_its_chunk_is_placed() {
        let (e, _rec) = rig(&[2]);
        // Unit 5 is hot (written two submissions in a row).
        for _ in 0..2 {
            e.guards.on_touch(pg(2), 5 * UNIT, true);
            e.guards.after_push(&[], &[unit_run(2, 5, 1)]);
        }
        assert_eq!(e.guards.counters().hot_units, 1);
        let (_, hot) = e.guards.after_push(&[], &[]);
        assert_eq!(hot, vec![unit_run(2, 5, 1)], "hot: pushed every submission");
        e.streamed_placed(Windows::default(), &[(va(2, 0), PG)]);
        // Its next push makes it final: no longer hot, no longer pushed.
        let (ops, hot) = e.guards.after_push(&[], &[unit_run(2, 5, 1)]);
        assert!(ops.is_empty());
        assert!(hot.is_empty());
        assert_eq!(e.guards.counters().hot_units, 0);
        let (_, hot) = e.guards.after_push(&[], &[]);
        assert!(hot.is_empty(), "never pushed again while final");
    }

    #[test]
    fn our_writes_end_the_generation_before_their_bytes_land() {
        let (e, _rec) = rig(&[3]);
        e.streamed_placed(Windows::default(), &[(va(3, 0), PG)]);
        assert_eq!(e.guards.final_state(pg(3)).fin, u16::MAX);
        // A DirectStorage write through our view over unit 4.
        assert_eq!(e.will_write_phys(&[unit_run(3, 4, 1)]), 1);
        assert_eq!(e.guards.final_state(pg(3)).fin, !(1 << 4));
        // A recorded write of ours (texture copy-back, a title copy) by
        // address: the whole range it touches ends (as LARP's `written`).
        e.record(Range::new(va(3, 7), 16), crate::Producer::Hle);
        assert_eq!(e.guards.final_state(pg(3)).fin, 0);
        assert_eq!(e.finals.live(), 0);
        assert_eq!(e.finals.ended_count(Class::Streamed, Ended::Written), 1);
        // By address, through the other window.
        let w = Windows {
            cpu: POOL,
            size: 8 * PG,
            gpu: POOL + 8 * PG,
        };
        e.streamed_placed(w, &[(va(3, 0), PG)]);
        e.finals_written(va(11, 0), 16);
        assert_eq!(
            e.finals.live(),
            0,
            "window B's address found window A's range"
        );
        assert_eq!(e.finals.ended_count(Class::Streamed, Ended::Written), 2);
    }

    #[test]
    fn unbacked_and_watched_units_are_left_to_the_guards() {
        let (e, _rec) = rig(&[]);
        e.streamed_placed(Windows::default(), &[(va(4, 0), PG)]);
        let (now, pending) = e.finals.marked(Class::Streamed);
        assert_eq!((now, pending), (0, 0));
        assert_eq!(e.finals.live(), 1, "kept for its release");
        // Not class B: counted only.
        e.final_range_made(Class::Streamed, 0x1000, 0x2000, 0x1000);
        assert_eq!(e.finals.made_bytes(Class::Streamed), (PG, 0x2000));
    }

    #[test]
    fn a_placement_over_a_placed_range_ends_only_what_it_leaves() {
        let (e, rec) = rig(&[5]);
        e.streamed_placed(Windows::default(), &[(va(5, 0), u64::from(8 * UNIT))]);
        e.streamed_placed(Windows::default(), &[(va(5, 4), u64::from(8 * UNIT))]);
        assert_eq!(e.finals.live(), 1);
        assert_eq!(e.finals.ended_count(Class::Streamed, Ended::Replaced), 1);
        assert_eq!(e.guards.final_state(pg(5)).fin, 0x0ff0);
        // Armed while final: nothing to re-arm.
        assert!(rec.0.lock().unwrap().is_empty());
    }

    fn buf(memory: u64, len: u64) -> Buffer {
        Buffer {
            memory,
            len,
            mem_flags: 4,
            bind: 0x10,
        }
    }

    #[test]
    fn a_write_window_makes_a_buffer_final_until_the_next_lock() {
        let (e, rec) = rig(&[6]);
        let b = buf(va(6, 0), u64::from(4 * UNIT));
        let lock = Lock {
            ptr: b.memory,
            size: b.len,
            mode: 2,
            resource: Some(b),
        };
        // An unlock with no lock seen: nothing.
        e.wcheap_unlocking(lock);
        assert_eq!(e.finals.live(), 0);
        e.wcheap_locked(lock);
        // The title writes units 0 and 1 (faults open them).
        e.guards.on_touch(pg(6), 0, true);
        e.guards.on_touch(pg(6), UNIT, true);
        e.wcheap_unlocking(lock);
        assert_eq!(e.finals.live(), 1);
        assert_eq!(e.finals.marked(Class::WcHeap), (2, 2));
        e.guards.after_push(&[], &[unit_run(6, 0, 2)]);
        assert_eq!(e.guards.final_state(pg(6)).fin, 0b1111);
        // The next write lock: final no more, the open units armed first.
        rec.0.lock().unwrap().clear();
        e.wcheap_locked(lock);
        assert_eq!(e.guards.final_state(pg(6)).fin, 0);
        assert_eq!(rec.0.lock().unwrap()[0].units, 0b11);
        assert!(matches!(
            e.guards.on_touch(pg(6), 0, true),
            crate::guard::Hit::Opened(_)
        ));
        // A read lock changes nothing and closes nothing.
        e.wcheap_unlocking(Lock { mode: 1, ..lock });
        e.wcheap_unlocking(lock);
        assert_eq!(e.finals.live(), 1);
        // Its release ends it by its memory.
        e.wcheap_released(b.memory, 0);
        assert_eq!(e.finals.live(), 0);
        assert_eq!(e.guards.final_state(pg(6)).fin, 0);
        assert_eq!(
            e.finals.ended_count(Class::WcHeap, Ended::BufferReleased),
            1
        );
    }

    /// A texture's Unmap learns whether the lock it ends was to read only.
    #[test]
    fn a_texture_unlock_tells_the_unmap_of_a_read_lock() {
        use crate::finals::take_read_unlock;
        let (e, _) = rig(&[]);
        let texture = Buffer {
            mem_flags: 0x980,
            ..buf(va(6, 0), 0)
        };
        let lock = |mode, resource| Lock {
            ptr: va(6, 256),
            size: 64,
            mode,
            resource: Some(resource),
        };
        e.wcheap_unlocking(lock(1, texture));
        assert_eq!(take_read_unlock(), Some(va(6, 256)));
        assert_eq!(take_read_unlock(), None, "for one Unmap");
        e.wcheap_unlocking(lock(1, buf(va(6, 0), 64)));
        assert_eq!(take_read_unlock(), None, "a buffer has none");
        // A write lock's unlock leaves nothing of a read lock before it.
        e.wcheap_unlocking(lock(1, texture));
        e.wcheap_unlocking(lock(2, texture));
        assert_eq!(take_read_unlock(), None);
    }

    #[test]
    fn creation_with_initial_data_is_final_and_without_it_ends() {
        let (e, _rec) = rig(&[7]);
        let b = buf(va(7, 0), PG);
        e.wcheap_created(b, true, true);
        assert_eq!(e.guards.final_state(pg(7)).fin, u16::MAX);
        e.wcheap_created(b, true, false);
        assert_eq!(e.guards.final_state(pg(7)).fin, 0);
        // Borrowed memory and textures are not the heap's buffers.
        e.wcheap_created(b, false, true);
        e.wcheap_created(
            Buffer {
                mem_flags: 0x984,
                ..b
            },
            true,
            true,
        );
        assert_eq!(e.guards.final_state(pg(7)).fin, 0);
    }

    #[test]
    fn the_verifier_finds_a_store_into_an_open_final_unit() {
        let (e, _rec) = rig(&[8]);
        e.guards.on_touch(pg(8), 0, true);
        e.streamed_placed(Windows::default(), &[(va(8, 0), u64::from(UNIT))]);
        e.guards.after_push(&[], &[unit_run(8, 0, 1)]);
        assert_eq!(e.guards.final_state(pg(8)).fin, 1);
        // The verifier records the unit (no page bytes in a test: a unit
        // without bytes is not recorded), so only the origin is checked.
        let (v, _, _) = e.take_final_violations();
        assert!(v.is_empty());
        assert_eq!(e.final_sources(), "streamed=1/0");
    }

    /// Run 1992's violations: with the title hooks in, a unit that becomes
    /// final at a push is armed there once, so the title's next store into
    /// it faults and ends the generation before its bytes land; nothing is
    /// re-armed for it after, and its release has nothing to re-arm.
    #[test]
    fn with_armed_finals_a_store_into_a_final_unit_faults_first() {
        let (e, rec) = rig(&[9, 11]);
        e.guards.force_armed_finals(true);
        // A placed chunk (page 11 units 0..4) whose units 0 and 1 the title
        // wrote lately (open: pending), and a kernel write's whole units 4
        // and 5 of page 9 (pending).
        for u in 0..2 {
            e.guards.on_touch(pg(11), u * UNIT, true);
        }
        e.streamed_placed(Windows::default(), &[(va(11, 0), u64::from(4 * UNIT))]);
        assert_eq!(e.guards.final_state(pg(11)).pending, 0b11);
        let w = Range::new(va(9, 4), u64::from(2 * UNIT));
        let k = e.kernel_will_write(w);
        e.kernel_wrote(k);
        assert_eq!(e.mark_final(w), 2);
        assert_eq!(e.guards.final_state(pg(9)).pending, 0b11_0000);
        // Their push: final and armed.
        let (ops, _) = e
            .guards
            .after_push(&[], &[unit_run(11, 0, 2), unit_run(9, 4, 2)]);
        assert_eq!(ops.len(), 2, "{ops:?}");
        for (page, units) in [(11, 0b11), (9, 0b11_0000)] {
            assert!(
                ops.contains(&GuardOp {
                    page: pg(page),
                    units,
                    to: Protect::WriteGuard
                }),
                "{ops:?}"
            );
        }
        assert_eq!(e.guards.final_state(pg(11)).fin, 0b1111);
        assert_eq!(e.guards.armed_mask(pg(11)) & 0b1111, 0b1111);
        assert_eq!(e.guards.final_state(pg(9)).fin, 0b11_0000);
        assert_eq!(e.guards.armed_mask(pg(9)) & 0b11_0000, 0b11_0000);
        assert_eq!(e.guards.counters().final_armed, 4);
        // Pushed again: nothing more to arm, nothing hot.
        let (ops, hot) = e
            .guards
            .after_push(&[], &[unit_run(11, 0, 4), unit_run(9, 4, 2)]);
        assert!(ops.is_empty(), "{ops:?}");
        assert!(hot.is_empty());
        // The title stores into the kernel write's unit 5: it faults, and the
        // unit leaves the class at the fault (no store goes unseen).
        assert!(matches!(
            e.guards.on_touch(pg(9), 5 * UNIT, true),
            crate::guard::Hit::Opened(_)
        ));
        assert_eq!(e.guards.final_state(pg(9)).fin, 0b1_0000);
        assert_eq!(e.guards.counters().final_faults, 1);
        // The chunk's release: its units end, all armed already: no
        // VirtualProtect.
        rec.0.lock().unwrap().clear();
        let n = e.final_range_ended(
            Class::Streamed,
            Ended::Released,
            va(11, 0),
            u64::from(4 * UNIT),
        );
        assert_eq!(n, 4);
        assert_eq!(e.guards.final_state(pg(11)), Default::default());
        assert!(rec.0.lock().unwrap().is_empty());
    }

    /// Without the rule (`VICTORY_VK_FINAL_OPEN=1`, or no title hooks) a
    /// unit final at its push stays open, as `VICTORY_VK_FINAL_CHUNKS` had it.
    #[test]
    fn with_open_finals_a_final_unit_stays_open() {
        let (e, _rec) = rig(&[10]);
        e.guards.force_armed_finals(false);
        e.guards.on_touch(pg(10), 0, true);
        e.streamed_placed(Windows::default(), &[(va(10, 0), u64::from(UNIT))]);
        let (ops, _) = e.guards.after_push(&[], &[unit_run(10, 0, 1)]);
        assert!(ops.is_empty());
        assert_eq!(e.guards.final_state(pg(10)).fin, 1);
        assert_eq!(e.guards.armed_mask(pg(10)) & 1, 0);
        assert_eq!(e.guards.counters().final_armed, 0);
    }

    #[test]
    fn release_listeners_hear_the_title_ends() {
        static HEARD: std::sync::Mutex<Vec<(Class, u64, u64)>> = std::sync::Mutex::new(Vec::new());
        fn heard(c: Class, _: Ended, a: u64, b: u64) {
            HEARD.lock().unwrap().push((c, a, b));
        }
        crate::finals::on_release(heard);
        let (e, _rec) = rig(&[9]);
        e.streamed_released(Windows::default(), va(9, 0), 0x40, false);
        assert!(
            HEARD
                .lock()
                .unwrap()
                .contains(&(Class::Streamed, va(9, 0), va(9, 0) + 0x40))
        );
    }
}
