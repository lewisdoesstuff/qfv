//! The SSA form itself: values, blocks and the module around them.
//!
//! One arena ([`Module::insts`]) holds every value: constants, variables and
//! instructions alike, so a [`Value`] leads to what it is in one step. An
//! instruction without a result is in the arena too (its type is `void` and
//! nothing may read it). Where an instruction stands is written twice, in its
//! [`Inst::place`] and in its block's list, and the verifier
//! ([`super::verify`]) holds the two together.
//!
//! A block's joins ([`Block::phis`]) take one argument per predecessor, in
//! the order of [`Block::preds`].

use std::collections::HashMap;

use super::op::{Op, class, glsl};
use super::small::Small;

/// A value (or an instruction without one): its place in [`Module::insts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Value(pub u32);

/// A block: its place in [`Module::blocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct BlockId(pub u32);

/// A type: its place in [`Module::types`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct TypeId(pub u32);

impl Value {
    pub fn at(self) -> usize {
        self.0 as usize
    }
}
impl BlockId {
    pub fn at(self) -> usize {
        self.0 as usize
    }
}
impl TypeId {
    pub fn at(self) -> usize {
        self.0 as usize
    }
}

/// Where an instruction came from: the byte offset of the console instruction it was made for,
/// plus one (0: not known, made by the translation itself).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Origin(pub u32);

impl Origin {
    pub const NONE: Origin = Origin(0);

    pub fn at_offset(offset: usize) -> Origin {
        Origin(offset as u32 + 1)
    }

    pub fn offset(self) -> Option<u32> {
        self.0.checked_sub(1)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    Void,
    Bool,
    Int {
        bits: u32,
        signed: bool,
    },
    Float(u32),
    Vector(TypeId, u32),
    /// Column type and count.
    Matrix(TypeId, u32),
    Image {
        sampled: TypeId,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        /// 1: sampled, 2: read and written.
        usage: u32,
        format: u32,
    },
    Sampler,
    SampledImage(TypeId),
    Array(TypeId, Value),
    RuntimeArray(TypeId),
    Struct(Vec<TypeId>),
    /// Storage class and pointee.
    Pointer(u32, TypeId),
    Function(TypeId, Vec<TypeId>),
    Accel,
    RayQuery,
}

/// Where an instruction stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Place {
    /// Module scope: a constant or variable, before everything.
    Module,
    /// A `Function` variable, at the top of the entry block.
    Local,
    Block(BlockId),
    /// Taken out.
    Nowhere,
}

/// Operands that are values.
pub type Args = Small<Value, 4>;
/// Operands that are numbers in the instruction itself.
pub type Lits = Small<u32, 2>;

#[derive(Debug, Clone)]
pub struct Inst {
    pub op: Op,
    pub ty: TypeId,
    pub args: Args,
    pub lits: Lits,
    pub place: Place,
    /// Decorated `NonUniform`.
    pub non_uniform: bool,
    /// Decorated `NoContraction`: never fused with another operation.
    pub exact: bool,
    pub origin: Origin,
}

/// How a block that branches is structured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Merge {
    #[default]
    None,
    Selection {
        merge: BlockId,
        control: u32,
    },
    Loop {
        merge: BlockId,
        next: BlockId,
        control: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Term {
    Branch(BlockId),
    CondBranch {
        cond: Value,
        yes: BlockId,
        no: BlockId,
    },
    Return,
    Unreachable,
}

impl Term {
    /// The distinct blocks it may go to.
    pub fn successors(&self) -> Small<BlockId, 2> {
        let mut out = Small::new();
        match *self {
            Term::Branch(b) => out.push(b),
            Term::CondBranch { yes, no, .. } => {
                out.push(yes);
                if no != yes {
                    out.push(no);
                }
            }
            Term::Return | Term::Unreachable => {}
        }
        out
    }

    pub fn cond(&self) -> Option<Value> {
        match *self {
            Term::CondBranch { cond, .. } => Some(cond),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Block {
    /// The distinct blocks that branch here.
    pub preds: Vec<BlockId>,
    pub phis: Vec<Value>,
    pub insts: Vec<Value>,
    pub merge: Merge,
    pub term: Term,
}

impl Default for Block {
    fn default() -> Block {
        Block {
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            merge: Merge::None,
            term: Term::Unreachable,
        }
    }
}

/// A type or module-scope value, in the order the module declares them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decl {
    Type(TypeId),
    Value(Value),
}

/// A decoration of a type, a type's member, or a module-scope value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoration {
    pub target: Decl,
    pub member: Option<u32>,
    pub kind: u32,
    pub lits: Vec<u32>,
}

/// The parts of a module the passes leave alone.
#[derive(Debug, Clone, Default)]
pub struct Header {
    pub version: u32,
    pub generator: u32,
    pub capabilities: Vec<u32>,
    /// Operand words of each `OpExtension`.
    pub extensions: Vec<Vec<u32>>,
    pub glsl: bool,
    pub memory_model: (u32, u32),
    pub model: u32,
    /// Operand words of each execution mode after the entry point's id.
    pub modes: Vec<Vec<u32>>,
    /// Operand words of each `OpSourceExtension`.
    pub source_exts: Vec<Vec<u32>>,
}

/// One shader: a SPIR-V module with one entry point, in SSA form.
#[derive(Debug, Clone, Default)]
pub struct Module {
    pub header: Header,
    /// The entry point's interface.
    pub interface: Vec<Value>,
    /// Debug names (the words of the string).
    pub names: Vec<(Value, Vec<u32>)>,
    pub decorations: Vec<Decoration>,
    pub types: Vec<Type>,
    pub decls: Vec<Decl>,
    pub insts: Vec<Inst>,
    pub blocks: Vec<Block>,
    /// The blocks in the order they are written: the entry first, each after the blocks that
    /// dominate it. A block not here is not part of the program.
    pub order: Vec<BlockId>,
    pub locals: Vec<Value>,
    /// The subgroup size the pipeline requires, if the program was made for one.
    pub wave_size: Option<u32>,
    type_ids: HashMap<Type, TypeId>,
    const_ids: HashMap<(Op, TypeId, Lits), Value>,
    composites: HashMap<(TypeId, Args), Value>,
}

impl Module {
    // ---- types ----

    pub fn ty(&self, t: TypeId) -> &Type {
        &self.types[t.at()]
    }

    /// The type `t`, declared if the module has none. For types that are the same whenever they
    /// are written the same; a struct or array may carry a layout and is never made here.
    pub fn intern(&mut self, t: Type) -> TypeId {
        debug_assert!(!matches!(
            t,
            Type::Struct(_) | Type::Array(..) | Type::RuntimeArray(_)
        ));
        if let Some(&id) = self.type_ids.get(&t) {
            return id;
        }
        self.declare_type(t)
    }

    /// Declares `t` anew.
    pub fn declare_type(&mut self, t: Type) -> TypeId {
        let id = TypeId(self.types.len() as u32);
        self.type_ids.entry(t.clone()).or_insert(id);
        self.types.push(t);
        self.decls.push(Decl::Type(id));
        id
    }

    pub fn void(&mut self) -> TypeId {
        self.intern(Type::Void)
    }
    pub fn bool(&mut self) -> TypeId {
        self.intern(Type::Bool)
    }
    pub fn u32(&mut self) -> TypeId {
        self.intern(Type::Int {
            bits: 32,
            signed: false,
        })
    }
    pub fn u64(&mut self) -> TypeId {
        self.intern(Type::Int {
            bits: 64,
            signed: false,
        })
    }
    pub fn f32(&mut self) -> TypeId {
        self.intern(Type::Float(32))
    }
    pub fn vector(&mut self, of: TypeId, n: u32) -> TypeId {
        self.intern(Type::Vector(of, n))
    }

    pub fn is_void(&self, t: TypeId) -> bool {
        *self.ty(t) == Type::Void
    }
    pub fn is_bool(&self, t: TypeId) -> bool {
        *self.ty(t) == Type::Bool
    }
    /// Width of a scalar integer type.
    pub fn int_bits(&self, t: TypeId) -> Option<u32> {
        match *self.ty(t) {
            Type::Int { bits, .. } => Some(bits),
            _ => None,
        }
    }
    /// Width of a scalar float type.
    pub fn float_bits(&self, t: TypeId) -> Option<u32> {
        match *self.ty(t) {
            Type::Float(bits) => Some(bits),
            _ => None,
        }
    }
    /// Width of a scalar number type.
    pub fn scalar_bits(&self, t: TypeId) -> Option<u32> {
        self.int_bits(t).or_else(|| self.float_bits(t))
    }
    /// What part `index` of the composite type `t` is.
    pub fn part_type(&self, t: TypeId, index: u32) -> Option<TypeId> {
        match self.ty(t) {
            Type::Vector(e, n) | Type::Matrix(e, n) => (index < *n).then_some(*e),
            Type::Struct(m) => m.get(index as usize).copied(),
            Type::Array(e, n) => (u64::from(index) < self.int_value(*n)?).then_some(*e),
            _ => None,
        }
    }
    /// How many parts a vector or struct has.
    pub fn parts(&self, t: TypeId) -> Option<u32> {
        match self.ty(t) {
            Type::Vector(_, n) | Type::Matrix(_, n) => Some(*n),
            Type::Struct(m) => Some(m.len() as u32),
            _ => None,
        }
    }

    // ---- values ----

    pub fn inst(&self, v: Value) -> &Inst {
        &self.insts[v.at()]
    }
    pub fn inst_mut(&mut self, v: Value) -> &mut Inst {
        &mut self.insts[v.at()]
    }
    pub fn op(&self, v: Value) -> Op {
        self.insts[v.at()].op
    }
    pub fn type_of(&self, v: Value) -> TypeId {
        self.insts[v.at()].ty
    }
    pub fn arg(&self, v: Value, i: usize) -> Value {
        self.insts[v.at()].args[i]
    }
    /// `v`'s operands, if it is an `op`.
    pub fn as_op(&self, v: Value, op: Op) -> Option<&[Value]> {
        let i = self.inst(v);
        (i.op == op).then_some(&i.args[..])
    }
    /// `v`'s operands, if it is the `GLSL.std.450` instruction `n`.
    pub fn as_ext(&self, v: Value, n: u32) -> Option<&[Value]> {
        let i = self.inst(v);
        (i.op == Op::Ext && i.lits[0] == n).then_some(&i.args[..])
    }

    /// A new instruction, not placed yet.
    pub fn make(&mut self, op: Op, ty: TypeId, args: &[Value], lits: &[u32]) -> Value {
        let v = Value(self.insts.len() as u32);
        self.insts.push(Inst {
            op,
            ty,
            args: Args::from(args),
            lits: Lits::from(lits),
            place: Place::Nowhere,
            non_uniform: false,
            exact: false,
            origin: Origin::NONE,
        });
        v
    }

    fn constant(&mut self, op: Op, ty: TypeId, lits: &[u32]) -> Value {
        let key = (op, ty, Lits::from(lits));
        if let Some(&v) = self.const_ids.get(&key) {
            return v;
        }
        let v = self.make(op, ty, &[], lits);
        self.declare(v);
        v
    }

    /// Puts `v` at module scope and lets later constants find it.
    pub fn declare(&mut self, v: Value) {
        self.insts[v.at()].place = Place::Module;
        self.decls.push(Decl::Value(v));
        let i = &self.insts[v.at()];
        if i.op == Op::ConstantComposite {
            self.composites.entry((i.ty, i.args.clone())).or_insert(v);
        }
        if matches!(
            i.op,
            Op::Constant | Op::ConstantTrue | Op::ConstantFalse | Op::ConstantNull | Op::Undef
        ) {
            self.const_ids
                .entry((i.op, i.ty, i.lits.clone()))
                .or_insert(v);
        }
    }

    /// The constant composite of type `ty` with these parts.
    pub fn composite(&mut self, ty: TypeId, parts: &[Value]) -> Value {
        if let Some(&v) = self.composites.get(&(ty, Args::from(parts))) {
            return v;
        }
        let v = self.make(Op::ConstantComposite, ty, parts, &[]);
        self.declare(v);
        v
    }

    pub fn bool_const(&mut self, b: bool) -> Value {
        let t = self.bool();
        self.constant(
            if b {
                Op::ConstantTrue
            } else {
                Op::ConstantFalse
            },
            t,
            &[],
        )
    }

    /// The scalar number of type `ty` with these bits.
    pub fn scalar(&mut self, ty: TypeId, bits: u64) -> Value {
        if self.is_bool(ty) {
            return self.bool_const(bits != 0);
        }
        match *self.ty(ty) {
            Type::Int { bits: 64, .. } | Type::Float(64) => {
                self.constant(Op::Constant, ty, &[bits as u32, (bits >> 32) as u32])
            }
            Type::Int { bits: w, signed } if w < 32 => {
                // (narrow numbers are written extended to a word, by their sign if they have one)
                let v = (bits as u32) & ((1 << w) - 1);
                let v = if signed && v >> (w - 1) & 1 != 0 {
                    v | !((1 << w) - 1)
                } else {
                    v
                };
                self.constant(Op::Constant, ty, &[v])
            }
            Type::Float(16) => self.constant(Op::Constant, ty, &[bits as u32 & 0xffff]),
            _ => self.constant(Op::Constant, ty, &[bits as u32]),
        }
    }
    pub fn u32_const(&mut self, v: u32) -> Value {
        let t = self.u32();
        self.scalar(t, u64::from(v))
    }
    pub fn f32_const(&mut self, bits: u32) -> Value {
        let t = self.f32();
        self.scalar(t, u64::from(bits))
    }
    pub fn undef(&mut self, ty: TypeId) -> Value {
        self.constant(Op::Undef, ty, &[])
    }

    /// The bits of a scalar constant (a number's, or 0 and 1 for `false` and `true`).
    pub fn const_bits(&self, v: Value) -> Option<u64> {
        let i = self.inst(v);
        match i.op {
            Op::Constant => {
                let lo = u64::from(i.lits[0]);
                Some(match self.scalar_bits(i.ty)? {
                    64 => lo | u64::from(i.lits[1]) << 32,
                    32 => lo,
                    w => lo & ((1 << w) - 1),
                })
            }
            Op::ConstantTrue => Some(1),
            Op::ConstantFalse => Some(0),
            Op::ConstantNull => {
                (self.scalar_bits(i.ty).is_some() || self.is_bool(i.ty)).then_some(0)
            }
            _ => None,
        }
    }
    /// The value of an integer constant (not of a float or bool one).
    pub fn int_value(&self, v: Value) -> Option<u64> {
        self.int_bits(self.type_of(v))?;
        self.const_bits(v)
    }
    pub fn bool_value(&self, v: Value) -> Option<bool> {
        match self.op(v) {
            Op::ConstantTrue => Some(true),
            Op::ConstantFalse => Some(false),
            Op::ConstantNull if self.is_bool(self.type_of(v)) => Some(false),
            _ => None,
        }
    }
    /// The value of an `f32` constant.
    pub fn f32_value(&self, v: Value) -> Option<f32> {
        (self.float_bits(self.type_of(v)) == Some(32))
            .then(|| self.const_bits(v))
            .flatten()
            .map(|b| f32::from_bits(b as u32))
    }
    /// A constant of any shape, or an undefined value.
    pub fn is_const(&self, v: Value) -> bool {
        matches!(
            self.op(v),
            Op::Undef
                | Op::Constant
                | Op::ConstantTrue
                | Op::ConstantFalse
                | Op::ConstantComposite
                | Op::ConstantNull
        )
    }
    pub fn is_undef(&self, v: Value) -> bool {
        self.op(v) == Op::Undef
    }

    /// Whether `target` carries decoration `kind`.
    pub fn decorated(&self, target: Decl, kind: u32) -> bool {
        self.decorations
            .iter()
            .any(|d| d.target == target && d.member.is_none() && d.kind == kind)
    }

    // ---- pointers ----

    /// Storage class and pointee of a pointer value.
    pub fn pointer(&self, v: Value) -> Option<(u32, TypeId)> {
        match *self.ty(self.type_of(v)) {
            Type::Pointer(c, t) => Some((c, t)),
            _ => None,
        }
    }

    /// The variable (or other value, for a pointer made from an address) that `ptr` leads into.
    pub fn base(&self, mut ptr: Value) -> Value {
        loop {
            let i = self.inst(ptr);
            match i.op {
                Op::AccessChain | Op::CopyObject | Op::ImageTexelPointer => ptr = i.args[0],
                _ => return ptr,
            }
        }
    }

    /// Whether memory of storage class `class` belongs to one invocation alone.
    pub fn is_private_class(c: u32) -> bool {
        matches!(c, class::FUNCTION | class::PRIVATE | class::OUTPUT)
    }

    // ---- blocks ----

    pub fn block(&self, b: BlockId) -> &Block {
        &self.blocks[b.at()]
    }
    pub fn block_mut(&mut self, b: BlockId) -> &mut Block {
        &mut self.blocks[b.at()]
    }
    pub fn entry(&self) -> BlockId {
        self.order[0]
    }

    /// Places `v` at the end of `b`.
    pub fn append(&mut self, b: BlockId, v: Value) {
        self.insts[v.at()].place = Place::Block(b);
        self.blocks[b.at()].insts.push(v);
    }

    /// The instructions of the program, block by block (joins first).
    pub fn placed(&self) -> impl Iterator<Item = Value> + '_ {
        self.order.iter().flat_map(|b| {
            let b = self.block(*b);
            b.phis.iter().chain(&b.insts).copied()
        })
    }

    /// How many instructions the program has (joins and block ends too).
    pub fn size(&self) -> usize {
        self.order
            .iter()
            .map(|b| {
                let b = self.block(*b);
                b.phis.len() + b.insts.len() + 2 + usize::from(b.merge != Merge::None)
            })
            .sum()
    }

    /// Makes [`Block::preds`] from the block ends, for a program built by hand. Joins must be
    /// filled in the resulting order (that of [`Module::order`]).
    pub fn link(&mut self) {
        for b in &mut self.blocks {
            b.preds.clear();
        }
        for i in 0..self.order.len() {
            let b = self.order[i];
            for &s in self.block(b).term.successors().iter() {
                self.block_mut(s).preds.push(b);
            }
        }
    }

    /// Takes the edge `from -> to` out of `to`'s predecessors and joins.
    pub fn remove_edge(&mut self, from: BlockId, to: BlockId) {
        let Some(k) = self.block(to).preds.iter().position(|&p| p == from) else {
            return;
        };
        self.blocks[to.at()].preds.remove(k);
        for n in 0..self.block(to).phis.len() {
            let phi = self.block(to).phis[n];
            self.insts[phi.at()].args.remove(k);
        }
    }

    /// `true` for an instruction that may go when nothing reads its value.
    pub fn droppable(&self, v: Value) -> bool {
        use super::op::Class;
        match self.op(v).class() {
            Class::Pure | Class::Convergent | Class::Declaration => true,
            Class::Control => self.op(v) == Op::Phi,
            // (loads and image reads; an atomic load is a write here)
            Class::Read => true,
            Class::Write | Class::Barrier | Class::Effect => false,
        }
    }

    /// Whether `v` is an integer division by something that may be zero: undefined then, so it
    /// stays behind what keeps it from that.
    pub fn may_divide_by_zero(&self, v: Value) -> bool {
        matches!(self.op(v), Op::UDiv | Op::SDiv | Op::UMod | Op::SRem)
            && self.int_value(self.arg(v, 1)).is_none_or(|k| k == 0)
    }

    /// `true` for an instruction whose value is its operands' alone and may be made anywhere
    /// they are at hand.
    pub fn movable(&self, v: Value) -> bool {
        use super::op::Class;
        let i = self.inst(v);
        i.op.class() == Class::Pure
            && match i.op {
                // Read where they stand: the two must be made in the block that uses them.
                Op::SampledImage | Op::ImageTexelPointer => false,
                Op::Ext => !glsl::is_interpolate(i.lits[0]),
                _ => true,
            }
    }
}
