//! Mesh programs' own output counts (`VICTORY_MESH_COUNTS`, `review.rs`; review item #1).
//!
//! The console's mesh program asks for its outputs with one lane's allocation request
//! (`s_sendmsg` GS_ALLOC_REQ, m0 = vertices | primitives << 12). The title's compiler ends every
//! mesh program the same way: the counts are scalars every wave has (the meshlet's, or 1 and 1
//! with a culled primitive when they are out of range), and thread 0 alone sends them, inside a
//! branch. DXIL's `SetMeshOutputCounts` must come before every output write and is called by
//! the whole group once, in uniform control flow. So the lowering first calls it at the entry
//! with the declared maxima and culls every primitive (`mesh_prologue`); when the program is
//! done, this moves the call to where the counts are known:
//!
//! - the place is the request's own block, or the nearest block above it that dominates it,
//!   that every thread runs exactly once, where m0's value can be computed (the scalar
//!   arithmetic between the counts and the request, cloned), and that dominates every output
//!   write of the program;
//! - the counts are m0's fields, at most the declared maxima, read from the wave's first lane;
//! - each primitive below the count is culled right after the call (as the entry did all of
//!   them), and the program's exports overwrite those it writes.
//!
//! Anything else (no request or several, no such place, a prologue that needed guards) keeps
//! the entry's call and culls.

use super::*;
use crate::emit::review;

impl Lower<'_> {
    /// `s_sendmsg` GS_ALLOC_REQ in a mesh program: m0's value where it is sent.
    pub(super) fn mesh_alloc(&mut self, inst: &Inst) -> Result<(), Why> {
        let v = inst
            .read(Reg::S(crate::ir::M0))
            .ok_or("an allocation request without m0")?;
        let m0 = self.i32_of(v)?;
        let at = self.s.m.body_len(self.cur);
        self.s.mesh_allocs.push((m0, self.cur, at));
        Ok(())
    }

    /// Moves the entry's `SetMeshOutputCounts` to the program's own counts
    /// where it can (see the module notes).
    pub(super) fn mesh_counts(&mut self) {
        let Some(mesh) = self.s.mesh else { return };
        if !review::on(review::Item::MeshCounts) {
            return;
        }
        let Some((call, culls)) = self.s.mesh_prologue.clone() else {
            return;
        };
        let [(m0, block, at)] = self.s.mesh_allocs[..] else {
            return;
        };
        let Some(flat) = self.flat else { return };
        let m = &self.s.m;
        let idom = m.idoms();
        if idom[block] == usize::MAX {
            return;
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                break true;
            }
            if b == 0 || idom[b] == usize::MAX {
                break false;
            }
            b = idom[b];
        };
        let places = m.places();
        let place = |v: V| match v {
            V::Inst(i) => places.get(i as usize).copied().flatten(),
            _ => None,
        };
        // The program's output writes (not the prologue's).
        let prologue: Vec<V> = std::iter::once(call).chain(culls.iter().copied()).collect();
        let writes: Vec<(usize, usize)> =
            ["emitIndices", "storeVertexOutput", "storePrimitiveOutput"]
                .iter()
                .flat_map(|name| m.calls_of(name))
                .filter(|v| !prologue.contains(v))
                .filter_map(place)
                .collect();
        // Whether instruction `i` is computed before the place `n` of block
        // `t` (a body position: the call goes before the instruction there).
        let ready = |i: u32, t: usize, n: usize| match places.get(i as usize).copied().flatten() {
            Some((b, k)) if b == t => k <= n,
            Some((b, _)) => dominates(b, t),
            None => false,
        };
        // The request's block and those above it, each with the place in its
        // body where the call would go.
        let mut found = None;
        let mut t = block;
        loop {
            let pos = if t == block { at } else { m.body_len(t) };
            let covers = writes
                .iter()
                .all(|&(b, k)| if b == t { k > pos } else { dominates(t, b) });
            if covers && m.runs_once(t) && m.can_clone(m0, &|i| ready(i, t, pos)) {
                found = Some((t, pos));
                break;
            }
            if t == 0 {
                break;
            }
            t = idom[t];
        }
        let Some((t, pos)) = found else { return };
        let ready_here: Vec<bool> = (0..places.len() as u32).map(|i| ready(i, t, pos)).collect();
        let tail = self.s.m.split_block(t, pos);
        // (by its path: `Module` is `Clone`, and `ToOwned` has a `clone_into` too)
        let m0 = crate::emit::bitcode::Module::clone_into(&mut self.s.m, m0, t, &|i| {
            ready_here.get(i as usize).copied().unwrap_or(false)
        })
        .expect("checked");
        self.s.m.remove_insts(&prologue);
        let c = t;
        let i32t = self.s.t.i32;
        let fields = self.s.m.i32(0xFFF);
        let twelve = self.s.m.i32(12);
        let verts = self.s.m.bin(c, Bin::And, m0, fields);
        let prims = self.s.m.bin(c, Bin::LShr, m0, twelve);
        let prims = self.s.m.bin(c, Bin::And, prims, fields);
        let umin = |l: &mut Self, x: V, most: u32| {
            let k = l.s.m.i32(most);
            l.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[x, k])
        };
        let verts = umin(self, verts, mesh.max_vertices);
        let prims = umin(self, prims, mesh.max_primitives);
        self.s.flags |= flags::WAVE_OPS;
        let first = |l: &mut Self, x: V| {
            l.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x])
        };
        let (verts, prims) = (first(self, verts), first(self, prims));
        let void = self.s.t.void;
        self.s.op(
            c,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[verts, prims],
        );
        // Each primitive below the count starts culled: lane n culls n,
        // n + lanes, ...
        let threads = self.s.threads.expect("mesh")[0].max(1);
        let z = self.s.m.i32(0);
        let mut cur = c;
        for pass in 0..mesh.max_primitives.div_ceil(threads) {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(cur, Bin::Add, flat, past)
            };
            let below = self.s.m.cmp(cur, pred::IULT, index, prims);
            let (cull, next) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(cur, Term::CondBr(below, cull, next));
            self.s.op(
                cull,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.s.m.terminate(cull, Term::Br(next));
            cur = next;
        }
        self.s.m.terminate(cur, Term::Br(tail));
        self.s.mesh_prologue = None;
    }
}
