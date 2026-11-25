//! UAV stores of 2-4 dwords a lane (`buffer_store_dwordx{2,3,4}`, `global_store_dwordx{2,3,4}`)
//! as one-dword stores, `VICTORY_SPLIT_WIDE_STORES` (`victory-notes/split/REPORT.md`).
//!
//! On the RTX 5070 Ti a store instruction that leaves holes in the lines it writes is slow in
//! PC memory (write-back custom heaps: the host copies of title memory): ~0.1 GB/s, against
//! 20-22 GB/s for a wave that writes whole runs of dwords. A lane storing 2-4 dwords of its own
//! element is such a store whether it is one wide store or one store per dword (each of those
//! writes every n-th dword). So the fast form regroups the wave's bytes across its lanes: store
//! `k` of lane `l` writes dword `W k + l` of the wave's `W n` dwords (`W` lanes), taken from the
//! lane that owns it with `waveReadLaneAt`. In the card's own memory the three forms cost about
//! the same (bench 3, `inplace/bench.rs`).
//!
//! The regrouped stores run only where they write exactly what the lanes' own stores would:
//! every lane of the wave stores, to the same view, and lane `l`'s element is at `a0 + 4 n l`.
//! Otherwise the wave takes the store as it was. Each dword lands at the byte its own lane
//! would have written it to, so bounds come out the same: a raw view drops the dwords past its
//! end one by one (`store_raw`: "any part that is in bounds is written correctly"), as a wide
//! store does on WARP and on the card (`split_tests`).
//!
//! The plain split (`dwords`) is kept for measuring; it changes nothing that was measured.

use super::{Attr, Bin, Lower, Term, V, flags, pred};
use crate::native::StageIo;

/// How wide UAV stores are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::emit) enum Split {
    /// One `rawBufferStore` of all the lane's dwords (as before).
    Wide,
    /// One `rawBufferStore` per dword, at the lane's own addresses.
    Dwords,
    /// Regrouped across the wave where that is exact, else wide.
    Wave,
}

/// What translations do when `VICTORY_SPLIT_WIDE_STORES` is unset.
const DEFAULT: Split = Split::Wide;

#[cfg(test)]
thread_local! {
    /// Tests: this form whatever the switch says.
    pub(in crate::emit) static TEST_SPLIT: std::cell::Cell<Option<Split>> =
        const { std::cell::Cell::new(None) };
}

/// `VICTORY_SPLIT_WIDE_STORES`: `0` wide stores, `dwords` one store per dword, `1` or `wave`
/// (any other value) regrouped across the wave; unset is [`DEFAULT`]. Part of the translation
/// (`TRANSLATION_SWITCHES`).
pub(super) fn split_wide_stores() -> Split {
    #[cfg(test)]
    if let Some(s) = TEST_SPLIT.get() {
        return s;
    }
    static ON: std::sync::OnceLock<Split> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_SPLIT_WIDE_STORES").ok().as_deref()))
}

/// The switch's value. Pure, for testing.
fn parse(value: Option<&str>) -> Split {
    match value.map(str::trim) {
        None | Some("") => DEFAULT,
        Some("0") => Split::Wide,
        Some("dwords") => Split::Dwords,
        Some(_) => Split::Wave,
    }
}

impl Lower<'_> {
    /// `rawBufferStore.i32` (DXIL 140) of `vals` (one to four dwords, mask `(1 << n) - 1`,
    /// alignment 4) into the UAV `h` at `at` in the current block: the byte (`at[0]`, `at[1]`
    /// undefined) of a raw view, or the element and the byte in it of a structured one
    /// (`structured`). Split as [`split_wide_stores`] says; for [`Split::Wave`] the handle must
    /// be the same in every lane where `same` (values that pick it: a title page) are, and
    /// `regroup` false keeps the store as it is (a handle per lane).
    pub(super) fn raw_store(
        &mut self,
        h: V,
        at: [V; 2],
        vals: &[V],
        structured: bool,
        same: &[V],
        regroup: bool,
    ) {
        let n = vals.len();
        assert!((1..=4).contains(&n), "a raw store of {n} dwords");
        let moved = usize::from(structured);
        let mode = if n == 1 {
            Split::Wide
        } else {
            split_wide_stores()
        };
        // Wave operations in compute only, where lanes are threads and none is a helper.
        let compute = matches!(self.x.native.io, StageIo::Cs(_)) && self.s.mesh.is_none();
        match mode {
            Split::Wide => self.store_dwords(h, at, vals),
            Split::Dwords => self.store_each(h, at, vals, moved),
            Split::Wave if !regroup || !compute => self.store_dwords(h, at, vals),
            Split::Wave => {
                let mut same = same.to_vec();
                if structured {
                    same.push(at[0]);
                }
                self.store_regrouped(h, at, vals, moved, &same);
            }
        }
    }

    /// One `rawBufferStore` of `vals` at `at`.
    fn store_dwords(&mut self, h: V, at: [V; 2], vals: &[V]) {
        let (void, iu) = (self.s.t.void, self.s.m.undef(self.s.t.i32));
        let mut args = vec![h, at[0], at[1]];
        args.extend(vals);
        args.resize(3 + 4, iu);
        args.push(self.s.m.i8((1u8 << vals.len()) - 1));
        args.push(self.s.m.i32(4));
        let c = self.cur;
        self.s
            .op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    }

    /// One store per dword, coordinate `moved` advanced 4 bytes for each.
    fn store_each(&mut self, h: V, at: [V; 2], vals: &[V], moved: usize) {
        for (k, &v) in vals.iter().enumerate() {
            let mut here = at;
            if k > 0 {
                let step = self.s.m.i32(4 * k as u32);
                here[moved] = self.s.m.bin(self.cur, Bin::Add, at[moved], step);
            }
            self.store_dwords(h, here, &[v]);
        }
    }

    /// [`Split::Wave`]: where every lane of the wave stores, each lane's coordinate `moved` is
    /// the first lane's plus `4 n` per lane, and `same` is the same in every lane, store `k` of
    /// lane `l` writes dword `W k + l` of the wave's (`W` lanes), read from its lane; elsewhere
    /// the wide store.
    fn store_regrouped(&mut self, h: V, at: [V; 2], vals: &[V], moved: usize, same: &[V]) {
        let n = vals.len() as u32;
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let lane = self
            .s
            .op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let lanes = self
            .s
            .op(c, "waveGetLaneCount", Attr::ReadOnly, i32t, 112, &[]);
        let first = |l: &mut Self, x: V| {
            l.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x])
        };
        // The wave's first byte, as each lane sees it.
        let stride = self.s.m.i32(4 * n);
        let past = self.s.m.bin(c, Bin::Mul, lane, stride);
        let start = self.s.m.bin(c, Bin::Sub, at[moved], past);
        let start0 = first(self, start);
        let mut fits = self.s.m.cmp(c, pred::EQ, start, start0);
        for &x in same {
            let x0 = first(self, x);
            let eq = self.s.m.cmp(c, pred::EQ, x, x0);
            fits = self.s.m.bin(c, Bin::And, fits, eq);
        }
        let all = self
            .s
            .op(c, "waveAllTrue", Attr::NoUnwind, i1t, 114, &[fits]);
        let yes = self.s.m.bool(true);
        let here = self.s.op(c, "waveAllOp", Attr::NoUnwind, i32t, 135, &[yes]);
        let whole = self.s.m.cmp(c, pred::EQ, here, lanes);
        let fast = self.s.m.bin(c, Bin::And, all, whole);
        let (regrouped, wide, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(fast, regrouped, wide));
        self.cur = regrouped;
        let kn = self.s.m.i32(n);
        let four = self.s.m.i32(4);
        for k in 0..n {
            let c = self.cur;
            // Dword j of the wave's run: lane j / n's dword j % n.
            let kk = self.s.m.i32(k);
            let base = self.s.m.bin(c, Bin::Mul, lanes, kk);
            let j = self.s.m.bin(c, Bin::Add, base, lane);
            let owner = self.s.m.bin(c, Bin::UDiv, j, kn);
            let which = self.s.m.bin(c, Bin::URem, j, kn);
            let read: Vec<V> = vals
                .iter()
                .map(|&v| {
                    self.s.op(
                        c,
                        "waveReadLaneAt.i32",
                        Attr::NoUnwind,
                        i32t,
                        117,
                        &[v, owner],
                    )
                })
                .collect();
            let mut v = read[n as usize - 1];
            for d in (0..n as usize - 1).rev() {
                let kd = self.s.m.i32(d as u32);
                let is = self.s.m.cmp(c, pred::EQ, which, kd);
                v = self.s.m.select(c, is, read[d], v);
            }
            let bytes = self.s.m.bin(c, Bin::Mul, j, four);
            let mut to = at;
            to[moved] = self.s.m.bin(c, Bin::Add, start0, bytes);
            self.store_dwords(h, to, &[v]);
        }
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = wide;
        self.store_dwords(h, at, vals);
        self.s.m.terminate(self.cur, Term::Br(join));
        self.cur = join;
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT, Split, parse};

    #[test]
    fn the_switch_reads_its_forms() {
        assert_eq!(parse(None), DEFAULT);
        assert_eq!(parse(Some("")), DEFAULT);
        assert_eq!(parse(Some("0")), Split::Wide);
        assert_eq!(parse(Some(" 0 ")), Split::Wide);
        assert_eq!(parse(Some("dwords")), Split::Dwords);
        assert_eq!(parse(Some("1")), Split::Wave);
        assert_eq!(parse(Some("wave")), Split::Wave);
    }
}
