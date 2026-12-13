//! Merged geometry stages (export and geometry programs), ported from
//! upstream PR #1924 (wbkepler's #1399, rebased by slatefield, with
//! molodayamama's batched GSVS write fix): a geometry program's ES->GS ring
//! reads are its input primitive's vertices, an export or geometry
//! program's ring writes its outputs, and the geometry program's stream
//! messages emit or cut. Kept apart from `lower.rs` (file size limit).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{Attr, Fields, Lower, Operand, Parts, Val, Why};
use crate::ShaderError;
use crate::io::{GsInput, GsOp, LdsOutput};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::HwStage;
use crate::resource::Site;

/// Emit site to the original LDS write sites and their channels, in write
/// order.
pub(super) type GsOutputs = HashMap<Site, Vec<(Site, Vec<LdsOutput>)>>;

/// What lowering needs of a merged geometry stage's I/O.
#[derive(Default)]
pub(super) struct Geo<'a> {
    /// A geometry program's reads of its input vertices (ES->GS ring).
    pub reads: HashMap<Site, &'a [(u8, GsInput)]>,
    /// An export or geometry program's writes of its outputs (ES->GS or
    /// GSVS ring).
    pub writes: HashMap<Site, &'a [LdsOutput]>,
    /// Batched GSVS writes, published at each emit ([`at_emit`]).
    pub plan: Option<&'a GsOutputs>,
    /// The stream messages.
    pub ops: HashMap<Site, GsOp>,
    /// The lane masks of the prologue that enables the wave's lanes with
    /// work ([`wave_masks`]). Every host invocation has work, so they are
    /// true.
    pub wave_mask: HashSet<Value>,
}

impl<'a> Geo<'a> {
    pub(super) fn new(x: &'a Parts<'a>, plan: Option<&'a GsOutputs>) -> Self {
        if !matches!(x.native.stage, HwStage::Es | HwStage::Gs) {
            return Geo::default();
        }
        Geo {
            reads: x
                .io
                .gs_reads
                .iter()
                .map(|(s, r)| (*s, r.as_slice()))
                .collect(),
            writes: x
                .io
                .lds_outputs
                .iter()
                .map(|(s, o)| (*s, o.as_slice()))
                .collect(),
            plan,
            ops: x.io.gs_ops.iter().copied().collect(),
            wave_mask: wave_masks(x.p),
        }
    }
}

/// In a straight-line GS, keep independent values for each GSVS ring slot
/// until its vertex is emitted. DXIL's output registers hold one vertex.
pub(super) fn at_emit(parts: &Parts) -> Result<Option<GsOutputs>, ShaderError> {
    let [block] = parts.p.blocks.as_slice() else {
        return Ok(None);
    };
    if !matches!(parts.native.stage, HwStage::Gs) || !matches!(block.exit, Exit::End) {
        return Ok(None);
    }
    let writes: HashMap<_, _> = parts
        .io
        .lds_outputs
        .iter()
        .map(|(site, out)| (*site, out))
        .collect();
    let ops: HashMap<_, _> = parts.io.gs_ops.iter().copied().collect();
    let mut pending = BTreeMap::new();
    let mut at_emit = HashMap::new();
    let mut next = 0;
    let mut batched = false;
    for i in 0..block.insts.len() {
        let site = (0, i);
        if let Some(outputs) = writes.get(&site) {
            for &out in *outputs {
                if out.vertex < next {
                    return Err(ShaderError::Unsupported {
                        offset: block.insts[i].machine.offset,
                        what: "a GS ring write after its vertex was emitted",
                    });
                }
                batched |= out.vertex > next;
                pending
                    .entry(out.vertex)
                    .or_insert_with(BTreeMap::new)
                    .entry(site)
                    .or_insert_with(Vec::new)
                    .push(out);
            }
        }
        if matches!(ops.get(&site), Some(GsOp::Emit(_) | GsOp::EmitCut(_))) {
            let writes = pending.remove(&next).unwrap_or_default();
            at_emit.insert(site, writes.into_iter().collect::<Vec<_>>());
            next += 1;
        }
    }
    if batched && let Some(first) = at_emit.values().next() {
        // A batched emit must define its own outputs; registers from a
        // previous emit cannot stand in for unwritten ring channels.
        let channels = |writes: &[(Site, Vec<LdsOutput>)]| {
            writes
                .iter()
                .flat_map(|(_, outputs)| outputs)
                .map(|out| (out.row, out.channel))
                .collect::<BTreeSet<_>>()
        };
        let first = channels(first);
        if first.is_empty() || at_emit.values().any(|writes| channels(writes) != first) {
            return Err(ShaderError::Unsupported {
                offset: block.offset,
                what: "different output channels in a batched GS ring",
            });
        }
    }
    Ok(batched.then_some(at_emit))
}

/// The lane masks (and the SCC beside them) a merged export or geometry
/// program's prologue makes from its lane count in s3: `s_bfe_{i32,u32}
/// count, s3, ...; s_bfm_b64 exec, count, 0; s_cmp_eq_u32 count, 64;
/// s_cselect_b64 exec, -1, exec`.
fn wave_masks(p: &Program) -> HashSet<Value> {
    let mut out = HashSet::new();
    let Some(s3) = p.inputs.iter().find(|i| i.0 == Reg::S(3)).map(|i| i.1) else {
        return out;
    };
    let Some(entry) = p.blocks.first() else {
        return out;
    };
    let mut counts = HashSet::new();
    let mut bfm = HashSet::new();
    let reads_count = |inst: &Inst, op: Option<&Operand>, counts: &HashSet<Value>| {
        matches!(op, Some(Operand::Scalar { code, .. })
            if inst.read(Reg::S(*code)).is_some_and(|v| counts.contains(&v)))
    };
    for inst in &entry.insts {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            continue;
        };
        match inst.name() {
            "s_bfe_i32" | "s_bfe_u32" => {
                if matches!(src.first(), Some(Operand::Scalar { code: 3, .. }))
                    && inst.read(Reg::S(3)) == Some(s3)
                    && let Some(&Operand::Scalar { code, .. }) = dst.as_ref()
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    counts.insert(w);
                }
            }
            "s_bfm_b64" => {
                if matches!(dst, Some(Operand::Scalar { code, .. }) if *code == EXEC)
                    && reads_count(inst, src.first(), &counts)
                    && matches!(src.get(1), Some(Operand::Const(128)))
                    && let Some(w) = inst.write(Reg::S(EXEC))
                {
                    bfm.insert(w);
                    out.insert(w);
                }
            }
            "s_cmp_eq_u32" => {
                if reads_count(inst, src.first(), &counts)
                    && matches!(
                        src.get(1),
                        Some(Operand::Const(192)) | Some(Operand::Literal(64))
                    )
                    && let Some(w) = inst.write(Reg::Scc)
                {
                    out.insert(w);
                }
            }
            "s_cselect_b64" => {
                if matches!(dst, Some(Operand::Scalar { code, .. }) if *code == EXEC)
                    && matches!(src.first(), Some(Operand::Const(193)))
                    && matches!(src.get(1), Some(Operand::Scalar { code, .. }) if *code == EXEC)
                    && inst.read(Reg::S(EXEC)).is_some_and(|v| bfm.contains(&v))
                    && let Some(w) = inst.write(Reg::S(EXEC))
                {
                    out.insert(w);
                }
            }
            _ => {}
        }
    }
    out
}

impl Lower<'_> {
    /// A geometry program's primitive id or instance id (`None` outside a
    /// geometry program).
    pub(super) fn gs_system_value(&mut self, primitive: bool) -> Option<Val> {
        self.s.geometry?;
        let (name, opcode) = if primitive {
            ("primitiveID.i32", 108)
        } else {
            ("gsInstanceID.i32", 100)
        };
        let (entry, i32t) = (self.s.entry, self.s.t.i32);
        Some(Val::I32(self.s.op(
            entry,
            name,
            Attr::ReadNone,
            i32t,
            opcode,
            &[],
        )))
    }

    /// Channel `col` of input element `id` at vertex `vertex` of a geometry
    /// program's input primitive, read where the program reads it.
    fn load_gs_input(&mut self, id: usize, col: u8, vertex: u8) -> Result<super::V, Why> {
        if self.s.inputs[id].half {
            // shortcut: 16-bit geometry inputs are not unpacked.
            return Err("a sixteen-bit geometry input");
        }
        let vertices = self.s.geometry.map_or(0, |g| g.input_vertices());
        if u32::from(vertex) >= vertices {
            return Err("a geometry input vertex its primitive lacks");
        }
        let vertex = self.s.m.i32(u32::from(vertex));
        match self.load_element(self.cur, id, col, vertex) {
            Val::I32(x) => Ok(x),
            _ => unreachable!("an input element loads as a dword"),
        }
    }

    /// The ES->GS ring reads and the ring writes of a merged geometry stage
    /// (`None`: not one of them, an ordinary LDS access).
    pub(super) fn gs_lds(
        &mut self,
        inst: &Inst,
        site: Site,
        dst_reg: Option<u8>,
        guard: Option<super::V>,
    ) -> Option<Result<(), Why>> {
        if let Some(&reads) = self.geo.reads.get(&site) {
            return Some((|| {
                let reg = dst_reg.ok_or("a geometry input read result")?;
                for &(n, from) in reads {
                    let (id, col) = self
                        .find_input(from.row, from.channel)
                        .ok_or("a geometry input the signature lacks")?;
                    let x = self.load_gs_input(id, col, from.vertex)?;
                    self.write(inst, Reg::V(reg + n), x, guard);
                }
                Ok(())
            })());
        }
        let &writes = self.geo.writes.get(&site)?;
        if self.geo.plan.is_some() {
            return Some(Ok(()));
        }
        Some(self.store_lds_outputs(writes, guard))
    }

    /// Ring writes as output stores: the vertex they make is the one the
    /// next stream message emits (a geometry program), or the program's
    /// own (an export program).
    fn store_lds_outputs(
        &mut self,
        writes: &[LdsOutput],
        guard: Option<super::V>,
    ) -> Result<(), Why> {
        // Dwords of rows the signature lacks are padding.
        let mut stores = Vec::new();
        for out in writes {
            let found = self.s.outputs.iter().position(|o| {
                o.row == Some(u32::from(out.row))
                    && out.channel >= o.col
                    && out.channel < o.col + o.cols
            });
            let Some(id) = found else { continue };
            if self.s.outputs[id].half {
                // shortcut: 16-bit outputs (as `export` packs them) are
                // not followed into LDS.
                return Err("a sixteen-bit output of a merged geometry stage");
            }
            let x = self.i32_of(out.value)?;
            stores.push((id, out.channel - self.s.outputs[id].col, out.value, x));
        }
        let at = self.begin_guarded(guard);
        for (id, col, value, x) in stores {
            let el = &mut self.s.outputs[id];
            el.usage |= 1 << col;
            let (suffix, x) = match el.comp {
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            let (id, zero) = (self.s.m.i32(id as u32), self.s.m.i32(0));
            let args = [id, zero, self.s.m.i8(col), x];
            let void = self.s.t.void;
            let name = format!("storeOutput{suffix}");
            self.s.op(self.cur, &name, Attr::NoUnwind, void, 5, &args);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// A geometry program's stream message: the vertex its output writes
    /// made is emitted, the strip cut.
    pub(super) fn gs_op(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let (name, opcode, stream) = match self.geo.ops[&(b, i)] {
            GsOp::Emit(s) => ("emitStream", 97, s),
            GsOp::Cut(s) => ("cutStream", 98, s),
            GsOp::EmitCut(s) => ("emitThenCutStream", 99, s),
            // The end of the program's output: nothing on the host.
            GsOp::Done => return Ok(()),
        };
        if stream != 0 {
            // The signature and state declare stream 0 alone.
            return Err("a geometry output stream other than 0");
        }
        let guard = self.guard(b, i)?;
        if let Some(outputs) = self.geo.plan.and_then(|plan| plan.get(&(b, i))) {
            if guard.is_some() {
                return Err("a lane-guarded emit from a batched GS ring");
            }
            for &((wb, wi), ref writes) in outputs {
                // The original lane mask is part of the ring write.
                let write_guard = self.guard(wb, wi)?;
                self.store_lds_outputs(writes, write_guard)?;
            }
        }
        let at = self.begin_guarded(guard);
        let (stream, void) = (self.s.m.i8(0), self.s.t.void);
        self.s
            .op(self.cur, name, Attr::NoUnwind, void, opcode, &[stream]);
        self.end_guarded(at, &[]);
        Ok(())
    }
}
