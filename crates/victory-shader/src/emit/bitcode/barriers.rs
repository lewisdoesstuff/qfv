//! Group barriers that order nothing (`VICTORY_WAVE_EXCHANGE_OPT`, on; `=0` off), for a
//! console wave64 program run as two host waves of 32 (`lower/exchange.rs`).
//!
//! The lowering makes the two host waves of a console wave meet with a group barrier around
//! every exchange of values through shared memory (one before the reads, so what the other half
//! wrote is there, and one after, so the next exchange does not overwrite what it still reads)
//! and before every LDS access of the title's. Many of them order nothing: the accesses on one
//! side and the other use different shared arrays, or only read.
//!
//! A barrier `B` (a group sync with the shared-memory fence and no other fence: mode
//! `1 | 8`) is dropped when no shared-memory access that can run after the barrier before it
//! (on any path, without another barrier between) conflicts with one that can run after it
//! before the next barrier: the same array (or an array not known), and at least one of the two
//! a write (a store or an atomic). Such a pair is the only thing `B` can order: any other pair
//! either has another barrier between them on that path, or is not a conflict. Barriers are
//! taken one at a time and each is judged against the barriers still left, so what is dropped
//! together stays exact (a pair whose only barrier was one dropped earlier is in the epochs of
//! the next one checked).
//!
//! **Wave barriers** ([`SYNC_WAVE`], always judged so, whatever the switch) stand before the LDS
//! accesses of a program whose group is one wave (`WaveLds` in `lower/regions.rs`). One in code
//! every lane runs orders all accesses, as a group barrier does. One in a lane branch
//! ([`SYNC_WAVE_PART`]) orders only those of the lanes that are there: it ends no other barrier's
//! epoch, but for the part of its own block next to it, which the same lanes run.
//!
//! Barriers with a UAV fence (the title's, in a program that writes UAVs) or without the wait
//! are never dropped; they still end an epoch when they wait and fence shared memory.
//! Pointers whose array is not known (a join or select of pointers) conflict with every
//! access. Per-thread order is not used: two accesses of one thread need no barrier, so this
//! keeps some that could go.

use std::collections::{HashMap, HashSet};

use super::{Const, Module, Op, V, successors};

/// The barrier mode the pass drops: wait for the group, shared-memory fence, nothing else.
pub(crate) const SYNC_SHARED: i64 = 1 | 8;
/// The mode of a wave barrier that every lane comes to: the subgroup waits, with the
/// shared-memory fence.
pub(crate) const SYNC_WAVE: i64 = 16 | 8;
/// The mode of one in code only some lanes run: those wait for each other.
pub(crate) const SYNC_WAVE_PART: i64 = 32 | SYNC_WAVE;

/// Whether phase-based LDS barrier coalescing is on (`VICTORY_SHADER_LDS_BARRIER_OPT`;
/// on unless `=0`/`off`). When both epochs adjacent to a barrier only perform plain stores
/// of the exact same constant bit pattern (no reads, no atomics, no non-constant stores on
/// that array — e.g. histogram zero-clears), the barrier orders nothing observable and may be
/// dropped.
pub(crate) fn lds_barrier_opt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LDS_BARRIER_OPT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_LDS_BARRIER_OPT").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off"))
        })
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: the last run's (barriers of that mode, dropped).
    pub(crate) static LAST: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Tests: override for [`lds_barrier_opt`] on this thread only.
    pub(crate) static TEST_LDS_BARRIER_OPT: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Kind of shared-memory access for phase-based barrier coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccessKind {
    Read,
    /// Plain `Op::Store` of a constant bit pattern (`Const::Int` / `Const::Float`).
    StoreConst(u64),
    /// Plain `Op::Store` of a non-constant value.
    StoreNonConst,
    /// `Op::AtomicRmw` or `Op::CmpXchg`.
    Atomic,
}

impl AccessKind {
    fn is_write(self) -> bool {
        !matches!(self, AccessKind::Read)
    }
}

/// Constant bit pattern written across plain stores in an epoch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum WriteConst {
    #[default]
    None,
    One(u64),
    Mixed,
}

impl WriteConst {
    fn note(&mut self, kind: AccessKind) {
        match (kind, *self) {
            (AccessKind::Read, _) => {}
            (AccessKind::StoreConst(bits), WriteConst::None) => *self = WriteConst::One(bits),
            (AccessKind::StoreConst(bits), WriteConst::One(prev)) if prev == bits => {}
            (AccessKind::StoreConst(_), _)
            | (AccessKind::StoreNonConst | AccessKind::Atomic, _) => *self = WriteConst::Mixed,
        }
    }

    fn same_const(self, other: WriteConst) -> bool {
        matches!((self, other), (WriteConst::One(a), WriteConst::One(b)) if a == b)
    }
}

/// Where an access goes: a shared array (by global), or not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Space {
    Array(u32),
    Unknown,
}

#[derive(Debug, Clone, Copy)]
enum Event {
    /// An access: its array, its element where that is a constant, and its access kind.
    Access(Space, Option<i64>, AccessKind),
    /// A barrier that orders shared memory (by instruction), droppable or not, for the whole
    /// group.
    Stop(u32),
    /// One for the lanes that are there ([`SYNC_WAVE_PART`]).
    Part(u32),
}

/// The accesses of one array in an epoch: (read, written) at elements not known, at each
/// constant element, and anywhere at all; plus write constant-value summary for phase-based
/// store-only barrier coalescing.
#[derive(Default)]
struct Sum {
    any: (bool, bool),
    at: HashMap<i64, (bool, bool)>,
    has: (bool, bool),
    has_atomic: bool,
    write_val_all: WriteConst,
    at_write_val: HashMap<i64, WriteConst>,
}

fn mark(x: &mut (bool, bool), write: bool) {
    if write {
        x.1 = true;
    } else {
        x.0 = true;
    }
}

impl Sum {
    /// Whether an access of `self` and one of `b` may touch one dword, one of them a write.
    fn clash(&self, b: &Sum, phase_opt: bool) -> bool {
        let same_const_writes = phase_opt
            && !self.has.0
            && !b.has.0
            && !self.has_atomic
            && !b.has_atomic
            && self.write_val_all.same_const(b.write_val_all);
        if same_const_writes {
            return false;
        }
        let one = |a: &Sum, b: &Sum| a.any.1 && (b.has.0 || b.has.1) || a.any.0 && b.has.1;
        if one(self, b) || one(b, self) {
            return true;
        }
        let (small, large) = if self.at.len() <= b.at.len() {
            (self, b)
        } else {
            (b, self)
        };
        small.at.iter().any(|(k, &(r, w))| {
            large.at.get(k).is_some_and(|&(r2, w2)| {
                if !(w && (r2 || w2) || r && w2) {
                    return false;
                }
                if phase_opt && !r && !r2 && !self.has_atomic && !b.has_atomic {
                    if let (Some(&v1), Some(&v2)) =
                        (self.at_write_val.get(k), b.at_write_val.get(k))
                    {
                        if v1.same_const(v2) {
                            return false;
                        }
                    }
                }
                true
            })
        })
    }
}

/// The accesses of an epoch, by array.
#[derive(Default)]
struct Epoch {
    arrays: HashMap<Space, Sum>,
}

impl Epoch {
    fn add(&mut self, s: Space, index: Option<i64>, kind: AccessKind) {
        let write = kind.is_write();
        let e = self.arrays.entry(s).or_default();
        mark(&mut e.has, write);
        if kind == AccessKind::Atomic {
            e.has_atomic = true;
        }
        if write {
            e.write_val_all.note(kind);
        }
        match index {
            Some(k) if s != Space::Unknown => {
                mark(e.at.entry(k).or_default(), write);
                if write {
                    e.at_write_val.entry(k).or_default().note(kind);
                }
            }
            _ => mark(&mut e.any, write),
        }
    }

    fn conflicts(&self, other: &Epoch, phase_opt: bool) -> bool {
        self.arrays.iter().any(|(&s, a)| {
            other.arrays.iter().any(|(&t, b)| {
                if s == Space::Unknown || t == Space::Unknown {
                    return a.clash(b, false);
                }
                s == t && a.clash(b, phase_opt)
            })
        })
    }
}

impl Module {
    /// The barrier mode of instruction `i`, a call of `dx.op.barrier` with a constant mode.
    fn barrier_mode(&self, i: u32) -> Option<i64> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != "dx.op.barrier" {
            return None;
        }
        match args.get(1) {
            Some(V::Const(c)) => match self.consts[*c as usize].1 {
                Const::Int(m) => Some(m),
                _ => Some(-1),
            },
            _ => Some(-1),
        }
    }

    /// A constant integer or float bit pattern, for identical-store phase coalescing.
    fn const_bits(&self, v: V) -> Option<u64> {
        match v {
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Int(k) => Some(k as u64),
                Const::Float(b) => Some(u64::from(b)),
                _ => None,
            },
            _ => None,
        }
    }

    /// A constant integer's value.
    fn const_int(&self, v: V) -> Option<i64> {
        match v {
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Int(k) => Some(k),
                _ => None,
            },
            _ => None,
        }
    }

    /// What branch conditions are on every path into `b`: walking up the dominator tree, an
    /// edge `d -> c` that is `c`'s only way in, where `d` branches on a condition, says which
    /// way it went (and both terms of an `and` that held). `parent` is the dominator tree's.
    fn facts_at(&self, parent: &[usize], preds: &[Vec<usize>], b: usize) -> HashMap<V, bool> {
        let mut facts = HashMap::new();
        let mut child = b;
        while child != 0 && parent[child] != usize::MAX {
            let d = parent[child];
            if let Some(super::Term::CondBr(c, t, f)) = self.blocks[d].term
                && t != f
                && preds[child].len() == 1
                && (child == t || child == f)
            {
                let mut todo = vec![(c, child == t)];
                while let Some((v, holds)) = todo.pop() {
                    if facts.insert(v, holds).is_some() || facts.len() > 256 {
                        continue;
                    }
                    if let V::Inst(i) = v
                        && let Op::Bin(super::Bin::And, x, y) = self.insts[i as usize].op
                        && holds
                    {
                        todo.push((x, true));
                        todo.push((y, true));
                    }
                }
            }
            child = d;
        }
        facts
    }

    /// The value of the integer `v` where `facts` hold, when it is one constant there: constants,
    /// integer arithmetic on them, and selects whose condition `facts` names (or whose two
    /// sides are the same constant).
    fn constant_at(&self, v: V, facts: &HashMap<V, bool>, depth: u32) -> Option<u32> {
        if let Some(k) = self.const_int(v) {
            return Some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        if depth == 0 {
            return None;
        }
        let k = |x: V| self.constant_at(x, facts, depth - 1);
        match self.insts[i as usize].op {
            Op::Select(c, a, b) => match facts.get(&c) {
                Some(&holds) => k(if holds { a } else { b }),
                None => k(a).filter(|&x| k(b) == Some(x)),
            },
            Op::Bin(op, a, b) => {
                let (x, y) = (k(a)?, k(b)?);
                use super::Bin as B;
                Some(match op {
                    B::Add => x.wrapping_add(y),
                    B::Sub => x.wrapping_sub(y),
                    B::Mul => x.wrapping_mul(y),
                    B::Shl if y < 32 => x << y,
                    B::LShr if y < 32 => x >> y,
                    B::AShr if y < 32 => ((x as i32) >> y) as u32,
                    B::And => x & y,
                    B::Or => x | y,
                    B::Xor => x ^ y,
                    _ => return None,
                })
            }
            _ => None,
        }
    }

    /// The shared array a pointer points into, and its element index where the pointer is one
    /// element of the array (`gep array, 0, index`); `None` for memory that is not shared.
    fn place_of(&self, mut p: V) -> Option<(Space, Option<V>)> {
        let mut index = None;
        let mut first = true;
        for _ in 0..64 {
            match p {
                V::Global(g) => {
                    return (self.globals[g as usize].space == 3)
                        .then_some((Space::Array(g), index));
                }
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, ix) => {
                        index = match ix[..] {
                            [z, k] if first && self.const_int(z) == Some(0) => Some(k),
                            _ => None,
                        };
                        first = false;
                        p = *base;
                    }
                    Op::Cast(super::Cast::Bitcast, x) => {
                        index = None;
                        first = false;
                        p = *x;
                    }
                    _ => return Some((Space::Unknown, None)),
                },
                _ => return Some((Space::Unknown, None)),
            }
        }
        Some((Space::Unknown, None))
    }

    /// Drops the wave barriers, and with `group` the group barriers, that order no
    /// shared-memory access (see the module doc), and gives how many it dropped.
    pub(crate) fn prune_barriers(&mut self, group: bool) -> usize {
        let n = self.blocks.len();
        if n == 0 {
            return 0;
        }
        let reached = self.reached();
        let tree = self.dominator_tree();
        let mut parent = vec![usize::MAX; n];
        for (b, kids) in tree.children.iter().enumerate() {
            for &c in kids {
                parent[c] = b;
            }
        }
        // per block: its shared-memory accesses and barriers, in order
        let mut events: Vec<Vec<Event>> = vec![Vec::new(); n];
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            let mut facts: Option<HashMap<V, bool>> = None;
            for &i in &self.blocks[b].body {
                let access = match &self.insts[i as usize].op {
                    Op::Load(p) => Some((*p, AccessKind::Read)),
                    Op::Store(p, val) => {
                        let kind = match self.const_bits(*val) {
                            Some(bits) => AccessKind::StoreConst(bits),
                            None => AccessKind::StoreNonConst,
                        };
                        Some((*p, kind))
                    }
                    Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => Some((*p, AccessKind::Atomic)),
                    _ => None,
                };
                if let Some((p, kind)) = access {
                    if let Some((s, index)) = self.place_of(p) {
                        let k = index.and_then(|v| {
                            let f =
                                facts.get_or_insert_with(|| self.facts_at(&parent, &tree.preds, b));
                            self.constant_at(v, f, 24).map(i64::from)
                        });
                        events[b].push(Event::Access(s, k, kind));
                    }
                    continue;
                }
                let mode = self.barrier_mode(i);
                if mode == Some(SYNC_SHARED) && group
                    || matches!(mode, Some(SYNC_WAVE | SYNC_WAVE_PART))
                {
                    candidates.push((b, events[b].len()));
                }
                match mode {
                    Some(SYNC_WAVE_PART) => events[b].push(Event::Part(i)),
                    // a wait with the shared-memory fence orders too; a fence alone does not
                    Some(m) if m == SYNC_WAVE || m >= 0 && m & 9 == 9 => {
                        events[b].push(Event::Stop(i))
                    }
                    _ => {}
                }
            }
        }
        if candidates.is_empty() {
            return 0;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        let phase_opt = lds_barrier_opt();
        let mut dropped: HashSet<u32> = HashSet::new();
        // (`beside`: in the candidate's own block, with nothing but that block between)
        let live = |e: &Event, beside: bool, dropped: &HashSet<u32>| match e {
            Event::Stop(i) => !dropped.contains(i),
            Event::Part(i) => beside && !dropped.contains(i),
            Event::Access(..) => false,
        };
        for &(b, k) in &candidates {
            let (Event::Stop(me) | Event::Part(me)) = events[b][k] else {
                continue;
            };
            // after: from the barrier on, until a barrier
            let mut after = Epoch::default();
            let mut todo: Vec<(usize, usize)> = vec![(b, k + 1)];
            let mut seen = vec![false; n];
            while let Some((x, from)) = todo.pop() {
                let mut stopped = false;
                let beside = (x, from) == (b, k + 1);
                for e in &events[x][from..] {
                    if live(e, beside, &dropped) {
                        stopped = true;
                        break;
                    }
                    if let Event::Access(s, k, kind) = *e {
                        after.add(s, k, kind);
                    }
                }
                if !stopped {
                    for &s in successors(self.blocks[x].term).iter() {
                        if !seen[s] {
                            seen[s] = true;
                            todo.push((s, 0));
                        }
                    }
                }
            }
            if after.arrays.is_empty() {
                dropped.insert(me);
                continue;
            }
            // before: back from the barrier, until a barrier
            let mut before = Epoch::default();
            let mut todo: Vec<(usize, usize)> = vec![(b, k)];
            let mut seen = vec![false; n];
            let mut beside = true;
            while let Some((x, to)) = todo.pop() {
                let mut stopped = false;
                let beside = std::mem::take(&mut beside);
                for e in events[x][..to].iter().rev() {
                    if live(e, beside, &dropped) {
                        stopped = true;
                        break;
                    }
                    if let Event::Access(s, k, kind) = *e {
                        before.add(s, k, kind);
                    }
                }
                if !stopped {
                    for &p in &preds[x] {
                        if !seen[p] {
                            seen[p] = true;
                            todo.push((p, events[p].len()));
                        }
                    }
                }
            }
            if !before.conflicts(&after, phase_opt) {
                dropped.insert(me);
            }
        }
        #[cfg(test)]
        LAST.set((candidates.len(), dropped.len()));
        if dropped.is_empty() {
            return 0;
        }
        for block in &mut self.blocks {
            block.body.retain(|i| !dropped.contains(i));
        }
        dropped.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Term};
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        barrier: V,
        x0: V,
        x1: V,
        /// A per-thread value: the exchanges' elements are made from it, as the lowering's are.
        wave: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(fty);
        let barrier = m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let arr = m.array(8, i32t);
        let x0 = m.global("xchg0", arr, 3);
        let x1 = m.global("xchg1", arr, 3);
        let b = m.new_block();
        let op = m.i32(96);
        let wave = m.call(b, tid, vec![op]);
        Kit {
            m,
            b,
            barrier,
            x0,
            x1,
            wave,
        }
    }

    impl Kit {
        fn sync(&mut self, b: usize, mode: u32) {
            let (op, k) = (self.m.i32(80), self.m.i32(mode));
            self.m.call(b, self.barrier, vec![op, k]);
        }
        fn index(&mut self, b: usize, at: u32) -> V {
            let k = self.m.i32(at);
            self.m.bin(b, super::super::Bin::Add, self.wave, k)
        }
        fn put(&mut self, b: usize, g: V, at: u32, v: V) {
            let k = self.index(b, at);
            let p = self.m.element(b, g, k);
            self.m.store(b, p, v);
        }
        fn get(&mut self, b: usize, g: V, at: u32) -> V {
            let k = self.index(b, at);
            let p = self.m.element(b, g, k);
            self.m.load(b, p)
        }
        /// A store at constant element `at`.
        fn put_k(&mut self, b: usize, g: V, at: u32, v: V) {
            let k = self.m.i32(at);
            let p = self.m.element(b, g, k);
            self.m.store(b, p, v);
        }
        /// An exchange as the lowering makes it: write, meet, read both, meet.
        fn exchange(&mut self, b: usize, g: V, v: V) -> V {
            self.put(b, g, 0, v);
            self.sync(b, 9);
            let lo = self.get(b, g, 0);
            let hi = self.get(b, g, 1);
            self.sync(b, 9);
            self.m.bin(b, super::super::Bin::Add, lo, hi)
        }
        fn barriers(&self) -> usize {
            self.m
                .blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter(|&&i| self.m.barrier_mode(i).is_some())
                .count()
        }
    }

    #[test]
    fn exchanges_in_alternate_arrays_keep_one_barrier_each() {
        let mut k = kit();
        let b = k.b;
        let one = k.m.i32(1);
        let (x0, x1) = (k.x0, k.x1);
        let a = k.exchange(b, x0, one);
        let c = k.exchange(b, x1, a);
        let d = k.exchange(b, x0, c);
        k.put(b, x1, 4, d);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.barriers(), 6);
        assert_eq!(k.m.prune_barriers(true), 3);
        // each exchange keeps the barrier between its write and its reads
        let kinds: Vec<&str> = k.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &k.m.insts[i as usize].op {
                Op::Store(..) => Some("w"),
                Op::Load(_) => Some("r"),
                Op::Call(..) if k.m.barrier_mode(i).is_some() => Some("|"),
                _ => None,
            })
            .collect();
        assert_eq!(kinds.concat(), "w|rrw|rrw|rrw");
        k.m.write();
    }

    #[test]
    fn exchanges_in_one_array_keep_both_barriers() {
        let mut k = kit();
        let b = k.b;
        let one = k.m.i32(1);
        let x0 = k.x0;
        let a = k.exchange(b, x0, one);
        let c = k.exchange(b, x0, a);
        k.put(b, x0, 4, c);
        k.m.terminate(b, Term::Ret);
        // the last barrier orders the second exchange's reads before the store after it
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 4);
    }

    #[test]
    fn a_loop_with_one_exchange_keeps_the_barrier_after_it() {
        // entry -> head (exchange in x0) -> head | exit: the next round's write would overwrite
        // what the other half still reads
        let mut k = kit();
        let (entry, head, exit) = (k.b, k.m.new_block(), k.m.new_block());
        let i32t = k.m.int(32);
        let (zero, one) = (k.m.i32(0), k.m.i32(1));
        k.m.terminate(entry, Term::Br(head));
        let i = k.m.phi(head, i32t);
        let x0 = k.x0;
        let s = k.exchange(head, x0, i);
        let more = k.m.cmp(head, super::super::pred::IULT, s, one);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(i, vec![(zero, entry), (s, head)]);
        k.m.terminate(exit, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 2);
    }

    #[test]
    fn a_loop_with_two_exchanges_in_alternate_arrays_keeps_one_each() {
        let mut k = kit();
        let (entry, head, exit) = (k.b, k.m.new_block(), k.m.new_block());
        let i32t = k.m.int(32);
        let (zero, one) = (k.m.i32(0), k.m.i32(1));
        k.m.terminate(entry, Term::Br(head));
        let i = k.m.phi(head, i32t);
        let (x0, x1) = (k.x0, k.x1);
        let a = k.exchange(head, x0, i);
        let s = k.exchange(head, x1, a);
        let more = k.m.cmp(head, super::super::pred::IULT, s, one);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(i, vec![(zero, entry), (s, head)]);
        k.m.terminate(exit, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 2);
        assert_eq!(k.barriers(), 2);
    }

    #[test]
    fn a_branch_that_skips_an_exchange_keeps_what_its_paths_need() {
        // x0 exchange; if c { x1 exchange }; x0 exchange: on the path without the middle one,
        // the barrier after the first is the only one between its reads and the third's write
        let mut k = kit();
        let (entry, mid, join) = (k.b, k.m.new_block(), k.m.new_block());
        let one = k.m.i32(1);
        let (x0, x1) = (k.x0, k.x1);
        let a = k.exchange(entry, x0, one);
        let c = k.m.cmp(entry, super::super::pred::EQ, a, one);
        k.m.terminate(entry, Term::CondBr(c, mid, join));
        k.exchange(mid, x1, a);
        k.m.terminate(mid, Term::Br(join));
        let d = k.exchange(join, x0, a);
        k.put(join, x1, 4, d);
        k.m.terminate(join, Term::Ret);
        let before = k.barriers();
        let n = k.m.prune_barriers(true);
        // the middle exchange's last barrier goes (its reads of x1 meet the write to x1
        // only after the third exchange's first barrier); the first exchange's stays
        assert_eq!((before, n), (6, 2), "{n}");
        let first_block: Vec<bool> = k.m.blocks[entry]
            .body
            .iter()
            .filter_map(|&i| k.m.barrier_mode(i).map(|_| true))
            .collect();
        assert_eq!(first_block.len(), 2);
    }

    #[test]
    fn writes_of_other_constant_elements_need_no_barrier() {
        // one thread clears a table, a barrier before each store (the title's LDS split over two
        // host waves): only the barriers between two stores of one element, and the one before
        // a read of an element not known, stay
        let mut k = kit();
        let b = k.b;
        let (x0, x1) = (k.x0, k.x1);
        let zero = k.m.i32(0);
        for (step, at) in [0, 1, 2, 3, 2].into_iter().enumerate() {
            let v = k.m.i32(step as u32 + 1);
            k.sync(b, 9);
            k.put_k(b, x0, at, v);
        }
        k.sync(b, 9);
        k.get(b, x0, 0);
        k.sync(b, 9);
        k.put_k(b, x1, 0, zero);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.barriers(), 7);
        // kept: before the second store of element 2, before the read
        assert_eq!(k.m.prune_barriers(true), 5);
        let kinds: String = k.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &k.m.insts[i as usize].op {
                Op::Store(..) => Some('w'),
                Op::Load(_) => Some('r'),
                Op::Call(..) if k.m.barrier_mode(i).is_some() => Some('|'),
                _ => None,
            })
            .collect();
        assert_eq!(kinds, "wwww|w|rw");
        k.m.write();
    }

    #[test]
    fn a_guarded_stores_element_is_the_one_its_guard_selects() {
        // as the lowering guards a register write and the store behind it: the element is
        // `select(g, k, old)`, the store sits in the block the branch on `g` enters; there it is
        // element k. Stores of 10, 11, 10, a barrier before each.
        let mut k = kit();
        let x0 = k.x0;
        let zero = k.m.i32(0);
        let g = k.m.cmp(k.b, super::super::pred::EQ, k.wave, zero);
        let mut at = k.b;
        for (step, e) in [10, 11, 10].into_iter().enumerate() {
            let (then, join) = (k.m.new_block(), k.m.new_block());
            let ke = k.m.i32(e);
            let index = k.m.select(at, g, ke, k.wave);
            let v = k.m.i32(step as u32 + 1);
            k.sync(at, 9);
            k.m.terminate(at, Term::CondBr(g, then, join));
            let p = k.m.element(then, x0, index);
            k.m.store(then, p, v);
            k.m.terminate(then, Term::Br(join));
            at = join;
        }
        k.m.terminate(at, Term::Ret);
        // the first has nothing before it, the second orders two other elements; the third
        // orders two stores of element 10
        assert_eq!(k.m.prune_barriers(true), 2);
        assert_eq!(k.barriers(), 1);
    }

    #[test]
    fn reads_alone_need_no_barrier_and_unknown_pointers_conflict() {
        let mut k = kit();
        let b = k.b;
        let x0 = k.x0;
        k.get(b, x0, 0);
        k.sync(b, 9);
        k.get(b, x0, 1);
        // a barrier with a UAV fence stays whatever it orders
        k.sync(b, 11);
        k.get(b, x0, 2);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 1);
        assert_eq!(k.barriers(), 1);

        let mut k = kit();
        let b = k.b;
        let (x0, x1) = (k.x0, k.x1);
        let one = k.m.i32(1);
        let c = k.m.cmp(b, super::super::pred::EQ, one, one);
        let k0 = k.m.i32(0);
        let p0 = k.m.element(b, x0, k0);
        let p1 = k.m.element(b, x1, k0);
        let p = k.m.select(b, c, p0, p1);
        k.m.store(b, p, one);
        k.sync(b, 9);
        k.get(b, x1, 3);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 0);
    }

    #[test]
    fn identical_const_store_phase_coalesces_to_one_barrier() {
        // Mirrors CS_ComputeLuminanceBilateralGrid: 16 stores of constant 0 at non-constant
        // per-thread offsets separated by barriers, then a barrier before a read/atomic.
        let mut k = kit();
        let b = k.b;
        let x0 = k.x0;
        let zero = k.m.i32(0);
        for slot in 0..16u32 {
            k.put(b, x0, slot * 64, zero);
            k.sync(b, 9);
        }
        k.get(b, x0, 0);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.barriers(), 16);
        assert_eq!(k.m.prune_barriers(true), 15);
        assert_eq!(k.barriers(), 1);
    }

    #[test]
    fn const_store_phase_opt_off_keeps_all_barriers() {
        TEST_LDS_BARRIER_OPT.set(Some(false));
        let mut k = kit();
        let b = k.b;
        let x0 = k.x0;
        let zero = k.m.i32(0);
        for slot in 0..4u32 {
            k.put(b, x0, slot * 64, zero);
            k.sync(b, 9);
        }
        k.get(b, x0, 0);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.barriers(), 4);
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 4);
        TEST_LDS_BARRIER_OPT.set(None);
    }

    #[test]
    fn different_const_or_non_const_stores_keep_barrier() {
        // Different constants (0 then 1) at dynamic addresses -> keep barrier.
        let mut k = kit();
        let b = k.b;
        let x0 = k.x0;
        let (zero, one) = (k.m.i32(0), k.m.i32(1));
        k.put(b, x0, 0, zero);
        k.sync(b, 9);
        k.put(b, x0, 64, one);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 1);

        // Non-constant store then constant 0 -> keep barrier.
        let mut k = kit();
        let b = k.b;
        let x0 = k.x0;
        let zero = k.m.i32(0);
        let dyn_val = k.wave;
        k.put(b, x0, 0, dyn_val);
        k.sync(b, 9);
        k.put(b, x0, 64, zero);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 1);
    }

    #[test]
    fn const_store_phase_keeps_barrier_before_atomic_and_in_read_loop() {
        let mut k = kit();
        let b = k.b;
        let x0 = k.x0;
        let (zero, one) = (k.m.i32(0), k.m.i32(1));
        k.put(b, x0, 0, zero);
        k.sync(b, 9);
        let idx = k.index(b, 0);
        let ptr = k.m.element(b, x0, idx);
        k.m.atomic(b, super::super::Rmw::Add, ptr, one);
        k.m.terminate(b, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 1);

        // Loop with zero-store, barrier, then load -> barrier must stay!
        let mut k = kit();
        let (entry, head, exit) = (k.b, k.m.new_block(), k.m.new_block());
        let x0 = k.x0;
        let (zero, one) = (k.m.i32(0), k.m.i32(1));
        k.m.terminate(entry, Term::Br(head));
        k.put(head, x0, 0, zero);
        k.sync(head, 9);
        let v = k.get(head, x0, 0);
        let cond = k.m.cmp(head, super::super::pred::EQ, v, one);
        k.m.terminate(head, Term::CondBr(cond, head, exit));
        k.m.terminate(exit, Term::Ret);
        assert_eq!(k.m.prune_barriers(true), 0);
        assert_eq!(k.barriers(), 1);
    }
}
