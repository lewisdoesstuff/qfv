//! Holds a program to the rules of the SSA form. Run after every pass in debug builds and tests
//! ([`super::passes`]), so a pass that breaks something is named at once.
//!
//! - **Placement**: each instruction stands in exactly the place it says, once; blocks list
//!   exactly the blocks that branch to them; the order starts with the entry and has every
//!   block after its dominator.
//! - **Single definition and dominance**: every operand is made before it is read, on every way
//!   there; a join's arguments at the end of the predecessor they come from.
//! - **Types**: each operation's operands and result fit it ([`types`]).
//! - **Structure**: SPIR-V's rules for structured control flow: a branch on a condition is a
//!   header or leaves a construct by a legal way, merge blocks belong to one header and are
//!   dominated by it, loops have one back edge, from their continue construct to their header,
//!   and nothing enters a construct from the side.
//! - **Locality**: a sampled image and a texel pointer are used in the block that makes them.

use super::cfg::Cfg;
use super::module::*;
use super::op::{Class, Op, class, glsl};

/// Checks the module; `Err` names the first rule broken.
pub fn verify(m: &Module) -> Result<(), String> {
    let cfg = Cfg::new(m);
    placement(m, &cfg)?;
    dominance(m, &cfg)?;
    for v in m.placed() {
        types(m, v).map_err(|e| format!("{}: {e}", super::print::inst(m, v)))?;
    }
    for &b in &m.order {
        if let Some(c) = m.block(b).term.cond()
            && !m.is_bool(m.type_of(c))
        {
            return Err(format!("b{} branches on a value that is not a bool", b.0));
        }
    }
    structure(m, &cfg)
}

fn placement(m: &Module, cfg: &Cfg) -> Result<(), String> {
    if m.order.is_empty() {
        return Err("no blocks".into());
    }
    let mut seen = vec![false; m.insts.len()];
    let mut place = |v: Value, want: Place| -> Result<(), String> {
        let i = m.insts.get(v.at()).ok_or("a value past the arena")?;
        if i.place != want {
            return Err(format!(
                "v{} stands in {want:?} and says {:?}",
                v.0, i.place
            ));
        }
        if std::mem::replace(&mut seen[v.at()], true) {
            return Err(format!("v{} stands in two places", v.0));
        }
        Ok(())
    };
    let mut in_order = vec![false; m.blocks.len()];
    for d in &m.decls {
        if let Decl::Value(v) = *d {
            place(v, Place::Module)?;
        }
    }
    for &v in &m.locals {
        place(v, Place::Local)?;
        if m.op(v) != Op::Variable {
            return Err(format!("v{} is a local and not a variable", v.0));
        }
    }
    for &b in &m.order {
        if std::mem::replace(&mut in_order[b.at()], true) {
            return Err(format!("b{} is in the order twice", b.0));
        }
        for &v in &m.block(b).phis {
            place(v, Place::Block(b))?;
            if m.op(v) != Op::Phi {
                return Err(format!("v{} is among b{}'s joins", v.0, b.0));
            }
            if m.inst(v).args.len() != m.block(b).preds.len() {
                return Err(format!(
                    "join v{} has {} arguments for {} predecessors",
                    v.0,
                    m.inst(v).args.len(),
                    m.block(b).preds.len()
                ));
            }
        }
        for &v in &m.block(b).insts {
            place(v, Place::Block(b))?;
            let op = m.op(v);
            if op == Op::Phi || op == Op::Variable {
                return Err(format!(
                    "v{} ({op:?}) is among b{}'s instructions",
                    v.0, b.0
                ));
            }
        }
    }
    // Predecessors.
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); m.blocks.len()];
    for &b in &m.order {
        for &s in m.block(b).term.successors().iter() {
            if !in_order.get(s.at()).copied().unwrap_or(false) {
                return Err(format!("b{} goes to b{}, not in the order", b.0, s.0));
            }
            preds[s.at()].push(b);
        }
    }
    for &b in &m.order {
        let (mut have, mut want) = (m.block(b).preds.clone(), preds[b.at()].clone());
        have.sort_unstable();
        want.sort_unstable();
        if have != want {
            return Err(format!(
                "b{} lists {have:?} as before it, not {want:?}",
                b.0
            ));
        }
    }
    let entry = m.entry();
    if !m.block(entry).preds.is_empty() || !m.block(entry).phis.is_empty() {
        return Err("the entry block has a way in".into());
    }
    for &b in &m.order {
        if let Some(d) = cfg.tree.idom[b.at()]
            && cfg.at[d.at()] >= cfg.at[b.at()]
        {
            return Err(format!(
                "b{} is written before b{}, its dominator",
                b.0, d.0
            ));
        }
    }
    Ok(())
}

fn dominance(m: &Module, cfg: &Cfg) -> Result<(), String> {
    // The place of each instruction in its block (joins before the rest).
    let mut index = vec![0u32; m.insts.len()];
    for &b in &m.order {
        for (i, v) in m.block(b).insts.iter().enumerate() {
            index[v.at()] = i as u32 + 1;
        }
    }
    let reads = |by: &str, v: Value, b: BlockId, before: u32| -> Result<(), String> {
        let i = m
            .insts
            .get(v.at())
            .ok_or_else(|| format!("{by} reads a value past the arena"))?;
        match i.place {
            Place::Module | Place::Local => {}
            Place::Nowhere => return Err(format!("{by} reads v{}, which was taken out", v.0)),
            Place::Block(d) => {
                let ok = if d == b {
                    index[v.at()] < before
                } else {
                    // (nothing runs in a block the entry does not lead to)
                    !cfg.reached(b) || cfg.dominates(d, b)
                };
                if !ok {
                    return Err(format!(
                        "{by} in b{} reads v{} of b{}, not made on every way there",
                        b.0, v.0, d.0
                    ));
                }
            }
        }
        if !i.op.has_result() {
            return Err(format!(
                "{by} reads v{} ({:?}), which has no value",
                v.0, i.op
            ));
        }
        Ok(())
    };
    for &b in &m.order {
        let block = m.block(b);
        for &v in &block.phis {
            for (&a, &p) in m.inst(v).args.iter().zip(&block.preds) {
                reads("a join", a, p, u32::MAX)?;
            }
        }
        for (n, &v) in block.insts.iter().enumerate() {
            for &a in m.inst(v).args.iter() {
                reads("an instruction", a, b, n as u32 + 1)?;
                if matches!(m.op(a), Op::SampledImage | Op::ImageTexelPointer)
                    && m.inst(a).place != Place::Block(b)
                {
                    return Err(format!(
                        "v{} uses {:?} v{} made in another block",
                        v.0,
                        m.op(a),
                        a.0
                    ));
                }
            }
        }
        if let Some(c) = block.term.cond() {
            reads("a branch", c, b, u32::MAX)?;
        }
    }
    Ok(())
}

/// A scalar or vector type taken apart: element type and count.
fn lanes(m: &Module, t: TypeId) -> (TypeId, u32) {
    match *m.ty(t) {
        Type::Vector(e, n) => (e, n),
        _ => (t, 1),
    }
}

/// The type rules of one instruction.
pub fn types(m: &Module, v: Value) -> Result<(), String> {
    let i = m.inst(v);
    let ty = i.ty;
    let a = |k: usize| m.type_of(i.args[k]);
    let need = |ok: bool, what: &str| if ok { Ok(()) } else { Err(what.to_string()) };
    let (elem, n) = lanes(m, ty);
    let is_int = |t: TypeId| m.int_bits(lanes(m, t).0).is_some();
    let is_float = |t: TypeId| m.float_bits(lanes(m, t).0).is_some();
    let is_bool = |t: TypeId| m.is_bool(lanes(m, t).0);
    let bits = |t: TypeId| m.scalar_bits(lanes(m, t).0);
    let count = |t: TypeId| lanes(m, t).1;
    // Operand counts first: the rest may then index.
    let shape = i.op.shape();
    let fixed = shape.bytes().filter(|&c| c == b'v').count();
    let open = shape.contains(['V', 'I']);
    need(
        i.op == Op::Phi || i.args.len() == fixed || open && i.args.len() >= fixed,
        "a wrong number of operands",
    )?;
    if i.op.has_result() == m.is_void(ty) {
        return Err("a result of the wrong kind".into());
    }
    use Op::*;
    match i.op {
        Phi => need(
            i.args.iter().all(|&x| m.type_of(x) == ty),
            "a join of other types",
        ),
        CopyObject => need(a(0) == ty, "a copy changes the type"),
        FAdd | FSub | FMul | FDiv | FRem => need(
            is_float(ty) && a(0) == ty && a(1) == ty,
            "float arithmetic of other types",
        ),
        FNegate | DPdx | DPdy | DPdxFine | DPdyFine | DPdxCoarse | DPdyCoarse => need(
            is_float(ty) && a(0) == ty,
            "a float operation of another type",
        ),
        IAdd | ISub | IMul | UDiv | SDiv | UMod | SRem | BitwiseAnd | BitwiseOr | BitwiseXor => {
            need(
                is_int(ty)
                    && [a(0), a(1)]
                        .iter()
                        .all(|&t| is_int(t) && bits(t) == bits(ty) && count(t) == n),
                "integer arithmetic of other types",
            )
        }
        ShiftLeftLogical | ShiftRightLogical | ShiftRightArithmetic => need(
            is_int(ty)
                && is_int(a(0))
                && bits(a(0)) == bits(ty)
                && is_int(a(1))
                && count(a(0)) == n
                && count(a(1)) == n,
            "a shift of other types",
        ),
        SNegate | Not | BitReverse => need(
            is_int(ty) && is_int(a(0)) && bits(a(0)) == bits(ty),
            "an integer operation of another type",
        ),
        BitCount => need(
            is_int(ty) && is_int(a(0)) && count(a(0)) == n,
            "a bit count of another type",
        ),
        BitFieldInsert => need(
            is_int(ty) && a(0) == ty && a(1) == ty && is_int(a(2)) && is_int(a(3)),
            "a bit field of other types",
        ),
        BitFieldSExtract | BitFieldUExtract => need(
            is_int(ty) && a(0) == ty && is_int(a(1)) && is_int(a(2)),
            "a bit field of other types",
        ),
        UMulExtended | SMulExtended => need(
            matches!(m.ty(ty), Type::Struct(f) if f.len() == 2) && a(0) == a(1),
            "a wide product of other types",
        ),
        Dot => need(
            is_float(ty) && n == 1 && a(0) == a(1) && lanes(m, a(0)).0 == ty,
            "a dot product of other types",
        ),
        LogicalAnd | LogicalOr | LogicalEqual | LogicalNotEqual => need(
            is_bool(ty) && a(0) == ty && a(1) == ty,
            "logic of other types",
        ),
        LogicalNot => need(is_bool(ty) && a(0) == ty, "logic of another type"),
        Any | All => need(m.is_bool(ty) && is_bool(a(0)), "a vote of another type"),
        IsNan | IsInf => need(
            is_bool(ty) && is_float(a(0)) && count(a(0)) == n,
            "a class test of another type",
        ),
        op if op.is_int_compare() => need(
            is_bool(ty)
                && is_int(a(0))
                && is_int(a(1))
                && bits(a(0)) == bits(a(1))
                && count(a(0)) == n
                && count(a(1)) == n,
            "an integer comparison of other types",
        ),
        op if op.is_float_compare() => need(
            is_bool(ty) && is_float(a(0)) && a(0) == a(1) && count(a(0)) == n,
            "a float comparison of other types",
        ),
        Select => need(
            is_bool(a(0)) && a(1) == ty && a(2) == ty && (m.is_bool(a(0)) || count(a(0)) == n),
            "a select of other types",
        ),
        ConvertFToU | ConvertFToS => need(
            is_int(ty) && is_float(a(0)) && count(a(0)) == n,
            "a conversion of other types",
        ),
        ConvertUToF | ConvertSToF => need(
            is_float(ty) && is_int(a(0)) && count(a(0)) == n,
            "a conversion of other types",
        ),
        UConvert | SConvert => need(
            is_int(ty) && is_int(a(0)) && count(a(0)) == n && bits(a(0)) != bits(ty),
            "an integer conversion to the same width",
        ),
        FConvert => need(
            is_float(ty) && is_float(a(0)) && count(a(0)) == n && bits(a(0)) != bits(ty),
            "a float conversion to the same width",
        ),
        Bitcast => {
            let size = |t: TypeId| match m.ty(t) {
                Type::Pointer(class::PHYSICAL, _) => Some(64),
                _ => bits(t).map(|b| b * count(t)),
            };
            need(
                size(ty).is_some() && size(ty) == size(a(0)),
                "a bit cast to another size",
            )
        }
        ConvertUToPtr => need(
            matches!(m.ty(ty), Type::Pointer(class::PHYSICAL, _)) && is_int(a(0)) && n == 1,
            "an address of another type",
        ),
        ConvertUToAccel => need(
            *m.ty(ty) == Type::Accel,
            "an acceleration structure of another type",
        ),
        CompositeConstruct => match m.ty(ty) {
            Type::Vector(e, n) => {
                let mut k = 0;
                for &x in i.args.iter() {
                    let (xe, xn) = lanes(m, m.type_of(x));
                    need(xe == *e, "a vector of other parts")?;
                    k += xn;
                }
                need(
                    k == *n && i.args.len() >= 2,
                    "a vector of too many or few parts",
                )
            }
            _ => need(
                m.parts(ty).map_or_else(
                    || matches!(m.ty(ty), Type::Array(..)),
                    |p| p as usize == i.args.len(),
                ) && (0..i.args.len()).all(|k| m.part_type(ty, k as u32) == Some(a(k))),
                "a composite of other parts",
            ),
        },
        CompositeExtract => {
            let mut t = a(0);
            for &l in i.lits.iter() {
                t = m
                    .part_type(t, l)
                    .ok_or("a part the composite does not have")?;
            }
            need(!i.lits.is_empty() && t == ty, "a part of another type")
        }
        CompositeInsert => {
            let mut t = a(1);
            for &l in i.lits.iter() {
                t = m
                    .part_type(t, l)
                    .ok_or("a part the composite does not have")?;
            }
            need(t == a(0) && a(1) == ty, "a part of another type")
        }
        VectorShuffle => {
            let all = count(a(0)) + count(a(1));
            need(
                lanes(m, a(0)).0 == elem
                    && lanes(m, a(1)).0 == elem
                    && i.lits.len() == n as usize
                    && i.lits.iter().all(|&l| l < all || l == u32::MAX),
                "a shuffle of other types",
            )
        }
        VectorExtractDynamic => need(
            lanes(m, a(0)).0 == ty && is_int(a(1)),
            "a part of another type",
        ),
        Load => {
            let (c, t) = m.pointer(i.args[0]).ok_or("a load not through a pointer")?;
            need(t == ty, "a load of another type")?;
            memory_operands(c, &i.lits)
        }
        Store => {
            let (c, t) = m
                .pointer(i.args[0])
                .ok_or("a store not through a pointer")?;
            need(t == a(1), "a store of another type")?;
            memory_operands(c, &i.lits)
        }
        AccessChain => {
            let (c, mut t) = m
                .pointer(i.args[0])
                .ok_or("an access chain not from a pointer")?;
            for &x in &i.args[1..] {
                need(is_int(m.type_of(x)), "an index that is not an integer")?;
                t = match m.ty(t) {
                    Type::Vector(e, _)
                    | Type::Matrix(e, _)
                    | Type::Array(e, _)
                    | Type::RuntimeArray(e) => *e,
                    Type::Struct(f) => {
                        let k = m.int_value(x).ok_or("a struct member picked at run time")?;
                        *f.get(k as usize)
                            .ok_or("a struct member that is not there")?
                    }
                    _ => return Err("an index into something without parts".into()),
                };
            }
            need(
                m.pointer(v) == Some((c, t)),
                "an access chain to another type",
            )
        }
        ArrayLength => {
            let (_, t) = m
                .pointer(i.args[0])
                .ok_or("a length not through a pointer")?;
            let last = match m.ty(t) {
                Type::Struct(f) => f.get(i.lits[0] as usize),
                _ => None,
            };
            need(
                last.is_some_and(|&t| matches!(m.ty(t), Type::RuntimeArray(_))) && is_int(ty),
                "a length of something without one",
            )
        }
        ImageTexelPointer => need(
            matches!(m.ty(ty), Type::Pointer(class::IMAGE, _)),
            "a texel pointer of another class",
        ),
        op if op.is_atomic() => {
            let (_, t) = m
                .pointer(i.args[0])
                .ok_or("an atomic not through a pointer")?;
            let value = if op == AtomicStore { a(3) } else { ty };
            need(t == value && is_int(value), "an atomic of another type")?;
            let first = if op == AtomicCompareExchange { 4 } else { 3 };
            need(
                op == AtomicLoad || i.args[first..].iter().all(|&x| m.type_of(x) == value),
                "an atomic with a value of another type",
            )
        }
        SampledImage => need(
            *m.ty(ty) == Type::SampledImage(a(0)) && *m.ty(a(1)) == Type::Sampler,
            "a sampled image of other parts",
        ),
        op if op.is_image_read() => need(
            matches!(m.ty(a(0)), Type::Image { .. } | Type::SampledImage(_)),
            "an image read of something else",
        ),
        ImageWrite => need(
            matches!(m.ty(a(0)), Type::Image { .. }),
            "an image write to something else",
        ),
        Ext => {
            need(
                glsl::arity(i.lits[0]) == Some(i.args.len()),
                "a wrong number of operands",
            )?;
            match i.lits[0] {
                glsl::PACK_HALF => need(
                    is_int(ty) && is_float(a(0)) && count(a(0)) == 2,
                    "a pack of other types",
                ),
                glsl::UNPACK_HALF => need(
                    is_float(ty) && n == 2 && is_int(a(0)),
                    "an unpack of other types",
                ),
                glsl::FIND_I_LSB..=glsl::FIND_U_MSB => {
                    need(is_int(ty) && is_int(a(0)), "a bit search of other types")
                }
                glsl::S_ABS
                | glsl::S_SIGN
                | glsl::U_MIN
                | glsl::S_MIN
                | glsl::U_MAX
                | glsl::S_MAX => need(
                    is_int(ty)
                        && i.args
                            .iter()
                            .all(|&x| bits(m.type_of(x)) == bits(ty) && is_int(m.type_of(x))),
                    "an integer function of other types",
                ),
                k if glsl::is_interpolate(k) => need(
                    is_float(ty) && m.pointer(i.args[0]).is_some(),
                    "an interpolation of something else",
                ),
                _ => need(
                    is_float(ty) && i.args.iter().all(|&x| m.type_of(x) == ty),
                    "a float function of other types",
                ),
            }
        }
        WaveElect => need(m.is_bool(ty), "an election of another type"),
        WaveAll | WaveAny => need(m.is_bool(ty) && a(1) == ty, "a vote of another type"),
        WaveAllEqual => need(m.is_bool(ty), "a vote of another type"),
        WaveBroadcast | WaveBroadcastFirst | WaveShuffle | WaveShuffleXor | WaveShuffleUp
        | WaveShuffleDown | WaveQuadBroadcast | WaveQuadSwap => {
            need(a(1) == ty, "a lane's value of another type")
        }
        WaveBallot => need(
            is_int(ty) && n == 4 && m.is_bool(a(1)),
            "a ballot of other types",
        ),
        WaveInverseBallot | WaveBallotBitExtract => {
            need(m.is_bool(ty) && count(a(1)) == 4, "a ballot of other types")
        }
        WaveBallotBitCount | WaveBallotFindLsb | WaveBallotFindMsb => {
            need(is_int(ty) && count(a(1)) == 4, "a ballot of other types")
        }
        op if op.is_wave() => need(a(1) == ty, "a wave operation of another type"),
        op if op.is_ray_getter() || op.is_ray_step() => {
            let q = m.pointer(i.args[0]).map(|p| m.ty(p.1));
            need(
                q == Some(&Type::RayQuery),
                "a ray operation without a query",
            )
        }
        op if op.class() == Class::Declaration => Err("a declaration inside a block".into()),
        _ => Ok(()),
    }
}

/// Physical addresses say how they are aligned; nothing claims more than a word unless the
/// emitter did (a claim of 16 is only ever carried over, never made up: see
/// [`super::passes::memory`]).
fn memory_operands(c: u32, lits: &[u32]) -> Result<(), String> {
    let aligned = lits.first().is_some_and(|m| m & 2 != 0);
    if c == class::PHYSICAL && !aligned {
        return Err("a physical address without its alignment".into());
    }
    if aligned && !lits.get(1).is_some_and(|a| a.is_power_of_two()) {
        return Err("an alignment that is not a power of two".into());
    }
    Ok(())
}

/// A header and what it opens.
struct Construct {
    header: BlockId,
    merge: BlockId,
    next: Option<BlockId>,
}

/// SPIR-V's rules for structured control flow, over the "structural" graph ([`Cfg::frame`]).
fn structure(m: &Module, cfg: &Cfg) -> Result<(), String> {
    let frame = &cfg.frame;
    let mut constructs: Vec<Construct> = Vec::new();
    let mut merges = vec![None::<BlockId>; m.blocks.len()];
    for &h in &m.order {
        let (merge, next) = match m.block(h).merge {
            Merge::None => continue,
            Merge::Selection { merge, .. } => {
                if !matches!(m.block(h).term, Term::CondBranch { .. }) {
                    return Err(format!(
                        "b{} is a selection header that does not choose",
                        h.0
                    ));
                }
                (merge, None)
            }
            Merge::Loop { merge, next, .. } => (merge, Some(next)),
        };
        for to in [Some(merge), next].into_iter().flatten() {
            if cfg.at[to.at()] == super::cfg::NO {
                return Err(format!("b{} names b{}, which is not there", h.0, to.0));
            }
        }
        if merge == h || Some(merge) == next {
            return Err(format!("b{} merges at itself or where it continues", h.0));
        }
        if let Some(other) = merges[merge.at()].replace(h) {
            return Err(format!(
                "b{} is where both b{} and b{} merge",
                merge.0, other.0, h.0
            ));
        }
        if !frame.reached[h.at()] {
            continue;
        }
        if !frame.dominates(h, merge) {
            return Err(format!(
                "b{} merges at b{}, which it does not dominate",
                h.0, merge.0
            ));
        }
        if cfg.at[merge.at()] < cfg.at[h.at()] {
            return Err(format!(
                "b{} merges at b{}, written before it",
                h.0, merge.0
            ));
        }
        if let Some(n) = next
            && !frame.dominates(h, n)
        {
            return Err(format!(
                "b{} continues at b{}, which it does not dominate",
                h.0, n.0
            ));
        }
        constructs.push(Construct {
            header: h,
            merge,
            next,
        });
    }
    back_edges(m, cfg)?;
    // Ways out of each construct: to its merge block; out of a selection also to the merge block
    // or continue target of the loop around it.
    for c in &constructs {
        // The loop around the construct (around the header, for a selection it is in; a loop's
        // own is not around it).
        let around = match c.next {
            None => cfg.loop_of[c.header.at()],
            Some(_) => None,
        };
        let around = around.map(|l| &cfg.loops[l as usize]);
        // (a selection's construct ends where its loop's continue construct begins)
        let inside = |b: BlockId| {
            frame.dominates(c.header, b)
                && !frame.dominates(c.merge, b)
                && !around.is_some_and(|l| {
                    frame.dominates(l.merge, b)
                        || frame.dominates(l.next, b) && !frame.dominates(l.next, c.header)
                })
        };
        for &b in &m.order {
            if !frame.reached[b.at()] || !inside(b) {
                continue;
            }
            for &s in m.block(b).term.successors().iter() {
                let legal = inside(s)
                    || s == c.merge
                    || c.next.is_none()
                        && around.is_some_and(|l| s == l.merge || s == l.next || s == l.header);
                if !legal {
                    return Err(format!(
                        "b{} leaves the construct of b{} for b{} (it merges at b{})",
                        b.0, c.header.0, s.0, c.merge.0
                    ));
                }
            }
        }
        // Nothing enters from the side.
        for &b in &m.order {
            if b == c.header || !frame.reached[b.at()] || !inside(b) {
                continue;
            }
            for &p in &m.block(b).preds {
                if frame.reached[p.at()] && !frame.dominates(c.header, p) {
                    return Err(format!(
                        "b{} enters the construct of b{} at b{}",
                        p.0, c.header.0, b.0
                    ));
                }
            }
        }
    }
    // Every other two-way branch leaves a construct with one of its ways.
    for &b in &m.order {
        let block = m.block(b);
        let Term::CondBranch { yes, no, .. } = block.term else {
            continue;
        };
        if block.merge != Merge::None || !frame.reached[b.at()] || yes == no {
            continue;
        }
        let leaves = |to: BlockId| {
            merges[to.at()].is_some_and(|h| frame.dominates(h, b))
                || cfg
                    .loops
                    .iter()
                    .any(|l| (l.next == to || l.header == to) && frame.dominates(l.header, b))
        };
        if !leaves(yes) && !leaves(no) {
            return Err(format!("b{} chooses without a merge", b.0));
        }
    }
    Ok(())
}

/// Each loop has one way back, from its continue construct to its header, and nothing else goes
/// back.
fn back_edges(m: &Module, cfg: &Cfg) -> Result<(), String> {
    let frame = &cfg.frame;
    for &b in &m.order {
        if !frame.reached[b.at()] {
            continue;
        }
        for &s in m.block(b).term.successors().iter() {
            if !frame.dominates(s, b) {
                if cfg.at[s.at()] <= cfg.at[b.at()] {
                    return Err(format!("b{} goes to b{}, written before it", b.0, s.0));
                }
                continue;
            }
            let Merge::Loop { next, .. } = m.block(s).merge else {
                return Err(format!("b{} goes back to b{}, not a loop header", b.0, s.0));
            };
            // (a loop of one block is its own continue block)
            if !frame.dominates(next, b) {
                return Err(format!(
                    "b{} goes back to b{} from outside its continue construct",
                    b.0, s.0
                ));
            }
        }
    }
    for l in &cfg.loops {
        let back = m
            .block(l.header)
            .preds
            .iter()
            .filter(|&&p| frame.dominates(l.header, p))
            .count();
        if back != 1 {
            return Err(format!("loop b{} has {back} back edges", l.header.0));
        }
    }
    Ok(())
}
