//! The SSA form as SPIR-V words.
//!
//! Ids are given out in the order things are written, and only what the program reads is
//! declared (types, constants and variables nothing leads to any more are left out; stage inputs
//! and outputs always stay, because the next stage may count on them).

use super::module::*;
use super::op::{Op, class, deco};
use super::read::{code, string};

struct Writer<'m> {
    m: &'m Module,
    out: Vec<u32>,
    next: u32,
    values: Vec<u32>,
    types: Vec<u32>,
    blocks: Vec<u32>,
    glsl: u32,
}

impl Writer<'_> {
    fn fresh(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }

    fn inst(&mut self, op: u16, operands: &[u32]) {
        self.out
            .push((operands.len() as u32 + 1) << 16 | u32::from(op));
        self.out.extend_from_slice(operands);
    }

    /// The words after an instruction's opcode. A join's labels go with its arguments.
    fn operands(&self, v: Value, into: &mut Vec<u32>) {
        let i = self.m.inst(v);
        if i.op.has_result() {
            into.extend([self.types[i.ty.at()], self.values[v.at()]]);
        }
        if i.op == Op::Phi {
            let Place::Block(b) = i.place else {
                unreachable!("a join outside a block")
            };
            for (&a, p) in i.args.iter().zip(&self.m.block(b).preds) {
                into.extend([self.values[a.at()], self.blocks[p.at()]]);
            }
            return;
        }
        if i.op == Op::Ext {
            into.push(self.glsl);
        }
        let (mut args, mut lits) = (i.args.iter(), i.lits.iter());
        let id = |a: &Value| self.values[a.at()];
        for c in i.op.shape().bytes() {
            match c {
                b'v' => into.extend(args.next().map(id)),
                b'l' => into.extend(lits.next()),
                b'V' => into.extend(args.by_ref().map(id)),
                b'L' | b'M' => into.extend(lits.by_ref()),
                _ => {
                    into.extend(lits.next());
                    into.extend(args.by_ref().map(id));
                }
            }
        }
    }

    fn type_words(&self, t: TypeId) -> (u16, Vec<u32>) {
        let ty = |t: &TypeId| self.types[t.at()];
        let mut w = vec![self.types[t.at()]];
        let op = match self.m.ty(t) {
            Type::Void => code::TYPE_VOID,
            Type::Bool => code::TYPE_BOOL,
            Type::Int { bits, signed } => {
                w.extend([*bits, u32::from(*signed)]);
                code::TYPE_INT
            }
            Type::Float(bits) => {
                w.push(*bits);
                code::TYPE_FLOAT
            }
            Type::Vector(e, n) => {
                w.extend([ty(e), *n]);
                code::TYPE_VECTOR
            }
            Type::Matrix(e, n) => {
                w.extend([ty(e), *n]);
                code::TYPE_MATRIX
            }
            Type::Image {
                sampled,
                dim,
                depth,
                arrayed,
                ms,
                usage,
                format,
            } => {
                w.extend([ty(sampled), *dim, *depth, *arrayed, *ms, *usage, *format]);
                code::TYPE_IMAGE
            }
            Type::Sampler => code::TYPE_SAMPLER,
            Type::SampledImage(i) => {
                w.push(ty(i));
                code::TYPE_SAMPLED_IMAGE
            }
            Type::Array(e, n) => {
                w.extend([ty(e), self.values[n.at()]]);
                code::TYPE_ARRAY
            }
            Type::RuntimeArray(e) => {
                w.push(ty(e));
                code::TYPE_RUNTIME_ARRAY
            }
            Type::Struct(m) => {
                w.extend(m.iter().map(ty));
                code::TYPE_STRUCT
            }
            Type::Pointer(c, t) => {
                w.extend([*c, ty(t)]);
                code::TYPE_POINTER
            }
            Type::Function(r, p) => {
                w.push(ty(r));
                w.extend(p.iter().map(ty));
                code::TYPE_FUNCTION
            }
            Type::Accel => code::TYPE_ACCEL,
            Type::RayQuery => code::TYPE_RAY_QUERY,
        };
        (op, w)
    }
}

/// The module-scope things the program leads to: (types, values).
fn reached(m: &Module) -> (Vec<bool>, Vec<bool>) {
    enum Item {
        Type(TypeId),
        Value(Value),
    }
    let mut types = vec![false; m.types.len()];
    let mut values = vec![false; m.insts.len()];
    let mut work: Vec<Item> = Vec::new();
    let body = |v: &Value, work: &mut Vec<Item>| {
        let i = m.inst(*v);
        work.push(Item::Type(i.ty));
        work.extend(i.args.iter().map(|&a| Item::Value(a)));
    };
    for v in m.placed().chain(m.locals.iter().copied()) {
        body(&v, &mut work);
        // (settled as we go: a program has far more uses than declarations)
        while let Some(item) = work.pop() {
            match item {
                Item::Type(t) if !types[t.at()] => {
                    types[t.at()] = true;
                    work.extend(parts_of(m, t).0.into_iter().map(Item::Type));
                    work.extend(parts_of(m, t).1.map(Item::Value));
                }
                Item::Value(v) if m.inst(v).place == Place::Module && !values[v.at()] => {
                    values[v.at()] = true;
                    body(&v, &mut work);
                }
                _ => {}
            }
        }
    }
    let mut roots: Vec<Item> = Vec::new();
    for b in &m.order {
        roots.extend(m.block(*b).term.cond().map(Item::Value));
    }
    for &v in &m.interface {
        let c = m.pointer(v).map(|p| p.0);
        if matches!(c, Some(class::INPUT | class::OUTPUT)) {
            roots.push(Item::Value(v));
        }
    }
    for (i, t) in m.types.iter().enumerate() {
        // (`main`'s own type)
        if matches!(t, Type::Function(..) | Type::Void) {
            roots.push(Item::Type(TypeId(i as u32)));
        }
    }
    while let Some(item) = roots.pop() {
        match item {
            Item::Type(t) if !types[t.at()] => {
                types[t.at()] = true;
                roots.extend(parts_of(m, t).0.into_iter().map(Item::Type));
                roots.extend(parts_of(m, t).1.map(Item::Value));
            }
            Item::Value(v) if m.inst(v).place == Place::Module && !values[v.at()] => {
                values[v.at()] = true;
                body(&v, &mut roots);
            }
            _ => {}
        }
    }
    (types, values)
}

fn parts_of(m: &Module, t: TypeId) -> (Vec<TypeId>, Option<Value>) {
    match m.ty(t) {
        Type::Vector(e, _)
        | Type::Matrix(e, _)
        | Type::RuntimeArray(e)
        | Type::SampledImage(e)
        | Type::Pointer(_, e) => (vec![*e], None),
        Type::Array(e, n) => (vec![*e], Some(*n)),
        Type::Image { sampled, .. } => (vec![*sampled], None),
        Type::Struct(f) => (f.clone(), None),
        Type::Function(r, p) => {
            let mut v = p.clone();
            v.push(*r);
            (v, None)
        }
        _ => (Vec::new(), None),
    }
}

/// Writes the module.
pub fn write(m: &Module) -> Vec<u32> {
    let (types, values) = reached(m);
    let mut w = Writer {
        m,
        out: Vec::with_capacity(m.size() * 5 + 512),
        next: 1,
        values: vec![0; m.insts.len()],
        types: vec![0; m.types.len()],
        blocks: vec![0; m.blocks.len()],
        glsl: 0,
    };
    let main = w.fresh();
    if m.header.glsl {
        w.glsl = w.fresh();
    }
    for d in &m.decls {
        match *d {
            Decl::Type(t) if types[t.at()] => w.types[t.at()] = w.fresh(),
            Decl::Value(v) if values[v.at()] => w.values[v.at()] = w.fresh(),
            _ => {}
        }
    }
    for v in &m.locals {
        w.values[v.at()] = w.fresh();
    }
    for b in &m.order {
        w.blocks[b.at()] = w.fresh();
        for v in m.block(*b).phis.iter().chain(&m.block(*b).insts) {
            if m.op(*v).has_result() {
                w.values[v.at()] = w.fresh();
            }
        }
    }
    let func_ty = m
        .types
        .iter()
        .position(|t| matches!(t, Type::Function(_, p) if p.is_empty()))
        .expect("the entry function's type");
    let Type::Function(void, _) = m.types[func_ty] else {
        unreachable!()
    };

    let h = &m.header;
    w.out
        .extend([0x0723_0203, h.version, h.generator, w.next, 0]);
    for &c in &h.capabilities {
        w.inst(code::CAPABILITY, &[c]);
    }
    for e in &h.extensions {
        w.inst(code::EXTENSION, e);
    }
    if h.glsl {
        let mut ops = vec![w.glsl];
        ops.extend(string("GLSL.std.450"));
        w.inst(code::EXT_INST_IMPORT, &ops);
    }
    w.inst(code::MEMORY_MODEL, &[h.memory_model.0, h.memory_model.1]);
    let mut ops = vec![h.model, main];
    ops.extend(string("main"));
    ops.extend(
        m.interface
            .iter()
            .filter(|v| values[v.at()])
            .map(|v| w.values[v.at()]),
    );
    w.inst(code::ENTRY_POINT, &ops);
    for mode in &h.modes {
        let mut ops = vec![main];
        ops.extend(mode);
        w.inst(code::EXECUTION_MODE, &ops);
    }
    for s in &h.source_exts {
        w.inst(code::SOURCE_EXTENSION, s);
    }
    for (v, name) in &m.names {
        if w.values[v.at()] != 0 {
            let mut ops = vec![w.values[v.at()]];
            ops.extend(name);
            w.inst(code::NAME, &ops);
        }
    }
    for d in &m.decorations {
        let id = match d.target {
            Decl::Type(t) => w.types[t.at()],
            Decl::Value(v) => w.values[v.at()],
        };
        if id == 0 {
            continue;
        }
        let mut ops = vec![id];
        ops.extend(d.member);
        ops.push(d.kind);
        ops.extend(&d.lits);
        let op = if d.member.is_some() {
            code::MEMBER_DECORATE
        } else {
            code::DECORATE
        };
        w.inst(op, &ops);
    }
    for v in m.placed() {
        let i = m.inst(v);
        if i.non_uniform {
            w.inst(code::DECORATE, &[w.values[v.at()], deco::NON_UNIFORM]);
        }
        if i.exact && i.op.may_fuse() {
            w.inst(code::DECORATE, &[w.values[v.at()], deco::NO_CONTRACTION]);
        }
    }
    let mut ops: Vec<u32> = Vec::with_capacity(16);
    for d in &m.decls {
        match *d {
            Decl::Type(t) if types[t.at()] => {
                let (op, words) = w.type_words(t);
                w.inst(op, &words);
            }
            Decl::Value(v) if values[v.at()] => {
                ops.clear();
                w.operands(v, &mut ops);
                w.inst(m.op(v).code(), &ops);
            }
            _ => {}
        }
    }
    w.inst(
        code::FUNCTION,
        &[w.types[void.at()], main, 0, w.types[func_ty]],
    );
    for (n, b) in m.order.iter().enumerate() {
        w.inst(code::LABEL, &[w.blocks[b.at()]]);
        let block = m.block(*b);
        let locals = if n == 0 { &m.locals[..] } else { &[] };
        for v in locals.iter().chain(&block.phis).chain(&block.insts) {
            ops.clear();
            w.operands(*v, &mut ops);
            w.inst(m.op(*v).code(), &ops);
        }
        let l = |b: BlockId| w.blocks[b.at()];
        match block.merge {
            Merge::None => {}
            Merge::Selection { merge, control } => {
                let ops = [l(merge), control];
                w.inst(code::SELECTION_MERGE, &ops);
            }
            Merge::Loop {
                merge,
                next,
                control,
            } => {
                let ops = [l(merge), l(next), control];
                w.inst(code::LOOP_MERGE, &ops);
            }
        }
        let l = |b: BlockId| w.blocks[b.at()];
        match block.term {
            Term::Branch(b) => {
                let ops = [l(b)];
                w.inst(code::BRANCH, &ops);
            }
            Term::CondBranch { cond, yes, no } => {
                let ops = [w.values[cond.at()], l(yes), l(no)];
                w.inst(code::BRANCH_CONDITIONAL, &ops);
            }
            Term::Return => w.inst(code::RETURN, &[]),
            Term::Unreachable => w.inst(code::UNREACHABLE, &[]),
        }
    }
    w.inst(code::FUNCTION_END, &[]);
    w.out
}
