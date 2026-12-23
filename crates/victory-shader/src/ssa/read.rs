//! SPIR-V words into the SSA form.
//!
//! The emitter ([`crate::emit_spirv`]) lowers the console program to one flat stream of typed
//! SPIR-V instructions; this gives the stream its structure back: values, blocks, joins and
//! constructs. It takes what the emitter writes (one entry point, one function, no debug lines)
//! and refuses everything it does not know by name, so nothing is ever carried through half
//! understood.

use super::module::*;
use super::op::{Op, deco, glsl};

/// Opcodes that are not [`Op`]s: the module's frame, its types and block structure.
pub(super) mod code {
    pub const SOURCE_EXTENSION: u16 = 4;
    pub const NAME: u16 = 5;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_MATRIX: u16 = 24;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const UNREACHABLE: u16 = 255;
    pub const TYPE_RAY_QUERY: u16 = 4472;
    pub const TYPE_ACCEL: u16 = 5341;
}

/// Memory operand bits the reader knows: `Volatile`, `Aligned`, `Nontemporal`.
const MEMORY_BITS: u32 = 1 | 2 | 4;

/// Each instruction of `words`: opcode and operands.
pub fn instructions(words: &[u32]) -> impl Iterator<Item = Result<(u16, &[u32]), String>> {
    let mut rest = words.get(5..).unwrap_or(&[]);
    std::iter::from_fn(move || {
        let &head = rest.first()?;
        let n = (head >> 16) as usize;
        if n == 0 || n > rest.len() {
            rest = &[];
            return Some(Err("an instruction runs past the module".into()));
        }
        let (inst, tail) = rest.split_at(n);
        rest = tail;
        Some(Ok((head as u16, &inst[1..])))
    })
}

/// What a result id names.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Id {
    Unknown,
    Value(Value),
    Type(TypeId),
    Block(BlockId),
    Glsl,
    Function,
}

struct Reader {
    m: Module,
    ids: Vec<Id>,
}

impl Reader {
    fn id(&self, id: u32) -> Result<Id, String> {
        match self.ids.get(id as usize) {
            Some(&k) if k != Id::Unknown => Ok(k),
            _ => Err(format!("%{id} is not defined")),
        }
    }
    fn value(&self, id: u32) -> Result<Value, String> {
        match self.id(id)? {
            Id::Value(v) => Ok(v),
            _ => Err(format!("%{id} is not a value")),
        }
    }
    fn ty(&self, id: u32) -> Result<TypeId, String> {
        match self.id(id)? {
            Id::Type(t) => Ok(t),
            _ => Err(format!("%{id} is not a type")),
        }
    }
    fn block(&self, id: u32) -> Result<BlockId, String> {
        match self.id(id)? {
            Id::Block(b) => Ok(b),
            _ => Err(format!("%{id} is not a block")),
        }
    }
    fn define(&mut self, id: u32, what: Id) -> Result<(), String> {
        match self.ids.get_mut(id as usize) {
            Some(slot @ Id::Unknown) => {
                *slot = what;
                Ok(())
            }
            Some(_) => Err(format!("%{id} is defined twice")),
            None => Err(format!("%{id} is past the bound")),
        }
    }

    fn type_def(&mut self, op: u16, a: &[u32]) -> Result<Option<Type>, String> {
        let w = |i: usize| a.get(i).copied().ok_or("a short type");
        Ok(Some(match op {
            code::TYPE_VOID => Type::Void,
            code::TYPE_BOOL => Type::Bool,
            code::TYPE_INT => Type::Int {
                bits: w(1)?,
                signed: w(2)? != 0,
            },
            code::TYPE_FLOAT if a.len() == 2 => Type::Float(w(1)?),
            code::TYPE_VECTOR => Type::Vector(self.ty(w(1)?)?, w(2)?),
            code::TYPE_MATRIX => Type::Matrix(self.ty(w(1)?)?, w(2)?),
            code::TYPE_IMAGE if a.len() == 8 => Type::Image {
                sampled: self.ty(w(1)?)?,
                dim: w(2)?,
                depth: w(3)?,
                arrayed: w(4)?,
                ms: w(5)?,
                usage: w(6)?,
                format: w(7)?,
            },
            code::TYPE_SAMPLER => Type::Sampler,
            code::TYPE_SAMPLED_IMAGE => Type::SampledImage(self.ty(w(1)?)?),
            code::TYPE_ARRAY => Type::Array(self.ty(w(1)?)?, self.value(w(2)?)?),
            code::TYPE_RUNTIME_ARRAY => Type::RuntimeArray(self.ty(w(1)?)?),
            code::TYPE_STRUCT => Type::Struct(
                a[1..]
                    .iter()
                    .map(|&t| self.ty(t))
                    .collect::<Result<_, _>>()?,
            ),
            code::TYPE_POINTER => Type::Pointer(w(1)?, self.ty(w(2)?)?),
            code::TYPE_FUNCTION => Type::Function(
                self.ty(w(1)?)?,
                a[2..]
                    .iter()
                    .map(|&t| self.ty(t))
                    .collect::<Result<_, _>>()?,
            ),
            code::TYPE_RAY_QUERY => Type::RayQuery,
            code::TYPE_ACCEL => Type::Accel,
            _ => return Ok(None),
        }))
    }

    /// Fills in the operands of the instruction `v` from `a` (after the result type and id).
    fn operands(&mut self, v: Value, op: Op, mut a: &[u32]) -> Result<(), String> {
        let short = || format!("{op:?} with too few operands");
        let (mut args, mut lits) = (Args::new(), Lits::new());
        if op == Op::Ext {
            // (the import's id)
            let (&set, rest) = a.split_first().ok_or_else(short)?;
            if self.id(set)? != Id::Glsl {
                return Err("an extended instruction not of GLSL.std.450".into());
            }
            let &n = rest.first().ok_or_else(short)?;
            match glsl::arity(n) {
                Some(k) if k == rest.len() - 1 => {}
                _ => return Err(format!("GLSL.std.450 instruction {n} is not known")),
            }
            a = rest;
        }
        for c in op.shape().bytes() {
            match c {
                b'v' => {
                    let (&x, rest) = a.split_first().ok_or_else(short)?;
                    args.push(self.value(x)?);
                    a = rest;
                }
                b'l' => {
                    let (&x, rest) = a.split_first().ok_or_else(short)?;
                    lits.push(x);
                    a = rest;
                }
                b'V' => {
                    for &x in std::mem::take(&mut a) {
                        args.push(self.value(x)?);
                    }
                }
                b'L' => {
                    for &x in std::mem::take(&mut a) {
                        lits.push(x);
                    }
                }
                b'I' => {
                    if let Some((&mask, rest)) = a.split_first() {
                        lits.push(mask);
                        for &x in rest {
                            args.push(self.value(x)?);
                        }
                        a = &[];
                    }
                }
                b'M' => {
                    if let Some(&mask) = a.first() {
                        let n = 1 + usize::from(mask & 2 != 0);
                        if mask & !MEMORY_BITS != 0 || a.len() != n {
                            return Err(format!("{op:?} with memory operands {mask:#x}"));
                        }
                        for &x in std::mem::take(&mut a) {
                            lits.push(x);
                        }
                    }
                }
                _ => unreachable!("operand shape"),
            }
        }
        if !a.is_empty() {
            return Err(format!("{op:?} with too many operands"));
        }
        let i = self.m.inst_mut(v);
        (i.args, i.lits) = (args, lits);
        Ok(())
    }
}

/// Reads a module. `Err` (what was not understood) leaves the caller with its words.
pub fn read(words: &[u32]) -> Result<Module, String> {
    read_marked(words, &[])
}

/// [`read`], where from word `marks[k].0` on the instructions were made for `marks[k].1`
/// ([`Origin`]).
pub fn read_marked(words: &[u32], marks: &[(usize, u32)]) -> Result<Module, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("not SPIR-V".into());
    }
    // (an id takes a word to define, so a bound past the module's length is nonsense)
    let bound = words[3] as usize;
    if bound > words.len() + 1024 {
        return Err("an id bound out of all proportion".into());
    }
    let mut r = Reader {
        m: Module::default(),
        ids: vec![Id::Unknown; bound],
    };
    r.m.header.version = words[1];
    r.m.header.generator = words[2];
    let void = r.m.declare_type(Type::Void);
    r.m.decls.clear();
    let mut void_seen = false;

    // First pass: every id gets its meaning, types and constants their content (they never
    // refer ahead); instructions keep their operands for the second.
    let mut body: Vec<(Value, Op, &[u32])> = Vec::new();
    let mut decorations: Vec<(u32, Option<u32>, u32, &[u32])> = Vec::new();
    let mut names: Vec<(u32, &[u32])> = Vec::new();
    let mut entry: Option<&[u32]> = None;
    let mut function: Option<u32> = None;
    let mut closed = false;
    let mut current: Option<BlockId> = None;
    // Block ends and merges, by block.
    let mut ends: Vec<(BlockId, u16, &[u32])> = Vec::new();
    let (mut at, mut marks, mut origin) = (5, marks.iter().peekable(), Origin::NONE);
    for inst in instructions(words) {
        let (op, a) = inst?;
        while let Some(m) = marks.next_if(|m| m.0 <= at) {
            origin = Origin(m.1);
        }
        at += 1 + a.len();
        let w = |i: usize| -> Result<u32, String> {
            a.get(i)
                .copied()
                .ok_or_else(|| format!("opcode {op} with too few operands"))
        };
        if closed {
            return Err("code after the entry function".into());
        }
        let inside = function.is_some();
        match op {
            code::CAPABILITY => r.m.header.capabilities.push(w(0)?),
            code::EXTENSION => r.m.header.extensions.push(a.to_vec()),
            code::EXT_INST_IMPORT => {
                if a[1..] != string("GLSL.std.450")[..] {
                    return Err("an instruction set other than GLSL.std.450".into());
                }
                r.m.header.glsl = true;
                r.define(w(0)?, Id::Glsl)?;
            }
            code::MEMORY_MODEL => r.m.header.memory_model = (w(0)?, w(1)?),
            code::ENTRY_POINT => {
                if entry.replace(a).is_some() {
                    return Err("two entry points".into());
                }
                r.m.header.model = w(0)?;
            }
            code::EXECUTION_MODE => r.m.header.modes.push(a[1..].to_vec()),
            code::SOURCE_EXTENSION => r.m.header.source_exts.push(a.to_vec()),
            code::NAME => names.push((w(0)?, &a[1..])),
            code::DECORATE => decorations.push((w(0)?, None, w(1)?, &a[2..])),
            code::MEMBER_DECORATE => {
                decorations.push((w(0)?, Some(w(1)?), w(2)?, a.get(3..).unwrap_or(&[])))
            }
            code::FUNCTION => {
                if inside || w(2)? != 0 {
                    return Err("more than one function".into());
                }
                function = Some(w(1)?);
                r.define(w(1)?, Id::Function)?;
            }
            code::FUNCTION_END => {
                if current.is_some() {
                    return Err("a block without an end".into());
                }
                closed = true;
            }
            code::LABEL => {
                if !inside || current.is_some() {
                    return Err("a block inside a block".into());
                }
                let b = BlockId(r.m.blocks.len() as u32);
                r.m.blocks.push(Block::default());
                r.m.order.push(b);
                r.define(w(0)?, Id::Block(b))?;
                current = Some(b);
            }
            code::SELECTION_MERGE | code::LOOP_MERGE => {
                let b = current.ok_or("a merge outside a block")?;
                ends.push((b, op, a));
            }
            code::BRANCH | code::BRANCH_CONDITIONAL | code::RETURN | code::UNREACHABLE => {
                let b = current.take().ok_or("a branch outside a block")?;
                ends.push((b, op, a));
            }
            _ if !inside => {
                if let Some(t) = r.type_def(op, a)? {
                    let id = if t == Type::Void && !void_seen {
                        void_seen = true;
                        r.m.decls.push(Decl::Type(void));
                        void
                    } else {
                        r.m.declare_type(t)
                    };
                    r.define(w(0)?, Id::Type(id))?;
                    continue;
                }
                let kind = Op::from_code(op)
                    .filter(|o| o.class() == super::op::Class::Declaration)
                    .ok_or_else(|| format!("opcode {op} at module scope is not known"))?;
                let ty = r.ty(w(0)?)?;
                let v = r.m.make(kind, ty, &[], &[]);
                r.operands(v, kind, &a[2..])?;
                r.m.declare(v);
                r.define(w(1)?, Id::Value(v))?;
            }
            _ => {
                let kind = Op::from_code(op).ok_or_else(|| format!("opcode {op} is not known"))?;
                let b = current.ok_or("an instruction outside a block")?;
                let (ty, rest) = if kind.has_result() {
                    (r.ty(w(0)?)?, &a[2..])
                } else {
                    (void, a)
                };
                let v = r.m.make(kind, ty, &[], &[]);
                r.m.insts[v.at()].origin = origin;
                if kind.has_result() {
                    r.define(w(1)?, Id::Value(v))?;
                }
                match kind {
                    Op::Variable => {
                        r.m.insts[v.at()].place = Place::Local;
                        r.m.locals.push(v);
                    }
                    Op::Phi => {
                        if !r.m.block(b).insts.is_empty() {
                            return Err("a join after an instruction".into());
                        }
                        r.m.insts[v.at()].place = Place::Block(b);
                        r.m.block_mut(b).phis.push(v);
                    }
                    _ => r.m.append(b, v),
                }
                body.push((v, kind, rest));
            }
        }
    }
    if !closed || r.m.order.is_empty() {
        return Err("no entry function".into());
    }
    let entry = entry.ok_or("no entry point")?;
    if Some(entry[1]) != function {
        return Err("the entry point is not the function".into());
    }

    // Second pass: block ends, then operands (joins need the predecessors).
    for (b, op, a) in ends {
        match op {
            code::SELECTION_MERGE => {
                r.m.block_mut(b).merge = Merge::Selection {
                    merge: r.block(a[0])?,
                    control: a[1],
                }
            }
            code::LOOP_MERGE => {
                if a.len() != 3 {
                    return Err("loop control with parameters".into());
                }
                r.m.block_mut(b).merge = Merge::Loop {
                    merge: r.block(a[0])?,
                    next: r.block(a[1])?,
                    control: a[2],
                }
            }
            code::BRANCH => r.m.block_mut(b).term = Term::Branch(r.block(a[0])?),
            code::BRANCH_CONDITIONAL => {
                if a.len() != 3 {
                    return Err("branch weights".into());
                }
                r.m.block_mut(b).term = Term::CondBranch {
                    cond: r.value(a[0])?,
                    yes: r.block(a[1])?,
                    no: r.block(a[2])?,
                }
            }
            code::RETURN => r.m.block_mut(b).term = Term::Return,
            _ => r.m.block_mut(b).term = Term::Unreachable,
        }
    }
    r.m.link();
    for (v, op, a) in body {
        if op != Op::Phi {
            r.operands(v, op, a)?;
            continue;
        }
        let Place::Block(b) = r.m.inst(v).place else {
            unreachable!()
        };
        let preds = r.m.block(b).preds.clone();
        if a.len() != preds.len() * 2 {
            return Err("a join does not name its predecessors".into());
        }
        let mut from = Vec::with_capacity(preds.len());
        for pair in a.chunks_exact(2) {
            from.push((r.block(pair[1])?, r.value(pair[0])?));
        }
        let mut args = Args::new();
        for p in preds {
            let (_, v) = from
                .iter()
                .find(|f| f.0 == p)
                .ok_or("a join misses a predecessor")?;
            args.push(*v);
        }
        r.m.inst_mut(v).args = args;
    }

    // The name in the entry point is a string: `main` is one word and a zero word.
    let at = 2 + string_words(&entry[2..]).ok_or("the entry point's name does not end")?;
    if entry[2..at] != string("main")[..] {
        return Err("an entry point not called main".into());
    }
    for &id in &entry[at..] {
        let v = r.value(id)?;
        r.m.interface.push(v);
    }
    for (id, member, kind, lits) in decorations {
        let target = match r.id(id)? {
            Id::Type(t) => Decl::Type(t),
            Id::Value(v) => Decl::Value(v),
            _ => return Err("a decoration of neither a type nor a value".into()),
        };
        if let Decl::Value(v) = target
            && r.m.inst(v).place != Place::Module
        {
            // On an instruction's result: only what the form has a place for.
            match (kind, member) {
                (deco::NON_UNIFORM, None) => r.m.inst_mut(v).non_uniform = true,
                (deco::NO_CONTRACTION, None) => r.m.inst_mut(v).exact = true,
                _ => return Err(format!("decoration {kind} on an instruction")),
            }
            continue;
        }
        r.m.decorations.push(Decoration {
            target,
            member,
            kind,
            lits: lits.to_vec(),
        });
    }
    for (id, name) in names {
        if let Id::Value(v) = r.id(id)? {
            r.m.names.push((v, name.to_vec()));
        }
    }
    Ok(r.m)
}

/// A string as SPIR-V words.
pub(super) fn string(s: &str) -> Vec<u32> {
    let mut out = vec![0u32; s.len() / 4 + 1];
    for (i, b) in s.bytes().enumerate() {
        out[i / 4] |= u32::from(b) << (i % 4 * 8);
    }
    out
}

/// How many words the string at the start of `w` takes.
fn string_words(w: &[u32]) -> Option<usize> {
    w.iter()
        .position(|x| x.to_le_bytes().contains(&0))
        .map(|k| k + 1)
}
