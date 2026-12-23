//! Programs put together by hand, for tests: a compute shader in the SSA form, one structured
//! construct at a time, that the writer turns into SPIR-V a card takes.
//!
//! The shader reads words of one buffer it never writes ([`Build::read`]), keeps words of its own
//! in another ([`Build::load`], [`Build::store`]), and puts what it found in a third
//! ([`Build::out`]), all through one array of buffers at set 0, binding 0, as translated shaders
//! do. Each invocation has [`OWN`] words of the second and third to itself.

use super::module::*;
use super::op::{Op, class, deco};

/// Words of the buffers each invocation has to itself.
pub const OWN: u32 = 64;
/// Words of the buffer that is only read.
pub const INPUT: u32 = 256;
/// Invocations of the workgroup: one full subgroup of the cards that run these.
pub const LANES: u32 = 32;

pub struct Build {
    pub m: Module,
    /// The block instructions go to.
    pub at: BlockId,
    pub u32: TypeId,
    pub f32: TypeId,
    pub bool: TypeId,
    /// `LocalInvocationIndex`, and the first word of this invocation's own.
    pub lane: Value,
    own: Value,
    zero: Value,
    read: Value,
    write: Value,
    word: TypeId,
}

impl Default for Build {
    fn default() -> Self {
        Build::new()
    }
}

impl Build {
    pub fn new() -> Build {
        let mut m = Module::default();
        m.header = Header {
            version: 0x1_0600,
            // Shader, Int64, the subgroup ones, SignedZeroInfNanPreserve.
            capabilities: vec![1, 11, 61, 62, 63, 64, 65, 66, 68, 4466],
            glsl: true,
            memory_model: (0, 1),
            model: 5,
            // LocalSize; SignedZeroInfNanPreserve 32.
            modes: vec![vec![17, LANES, 1, 1], vec![4461, 32]],
            ..Header::default()
        };
        let (u32, f32, bool) = (m.u32(), m.f32(), m.bool());
        let void = m.void();
        m.intern(Type::Function(void, Vec::new()));
        let zero = m.u32_const(0);
        let words = m.declare_type(Type::RuntimeArray(u32));
        let block = m.declare_type(Type::Struct(vec![words]));
        let n = m.u32_const(3);
        let blocks = m.declare_type(Type::Array(block, n));
        let to = m.intern(Type::Pointer(class::STORAGE_BUFFER, blocks));
        let word = m.intern(Type::Pointer(class::STORAGE_BUFFER, u32));
        let input = m.intern(Type::Pointer(class::INPUT, u32));
        let variable = |m: &mut Module, ty, c| {
            let v = m.make(Op::Variable, ty, &[], &[c]);
            m.declare(v);
            m.interface.push(v);
            v
        };
        let read = variable(&mut m, to, class::STORAGE_BUFFER);
        let write = variable(&mut m, to, class::STORAGE_BUFFER);
        let index = variable(&mut m, input, class::INPUT);
        let mut mark = |target, member, kind, lits: &[u32]| {
            m.decorations.push(Decoration {
                target,
                member,
                kind,
                lits: lits.to_vec(),
            });
        };
        // ArrayStride, Block, Offset, then the descriptor set and binding.
        mark(Decl::Type(words), None, 6, &[4]);
        mark(Decl::Type(block), None, 2, &[]);
        mark(Decl::Type(block), Some(0), 35, &[0]);
        for v in [read, write] {
            mark(Decl::Value(v), None, 34, &[0]);
            mark(Decl::Value(v), None, 33, &[0]);
        }
        // (as the emitter marks its views of the heap: Aliased, and NonWritable for constants)
        mark(Decl::Value(write), None, 20, &[]);
        mark(Decl::Value(read), None, deco::NON_WRITABLE, &[]);
        mark(Decl::Value(index), None, deco::BUILTIN, &[29]);
        m.blocks.push(Block::default());
        m.order.push(BlockId(0));
        let mut b = Build {
            m,
            at: BlockId(0),
            u32,
            f32,
            bool,
            lane: zero,
            own: zero,
            zero,
            read,
            write,
            word,
        };
        b.lane = b.op(Op::Load, u32, &[index], &[]);
        let n = b.k(OWN);
        b.own = b.op(Op::IMul, u32, &[b.lane, n], &[]);
        b
    }

    // ---- instructions ----

    pub fn op(&mut self, op: Op, ty: TypeId, args: &[Value], lits: &[u32]) -> Value {
        let v = self.m.make(op, ty, args, lits);
        self.m.append(self.at, v);
        v
    }
    /// An integer operation.
    pub fn int(&mut self, op: Op, args: &[Value]) -> Value {
        self.op(op, self.u32, args, &[])
    }
    /// A float operation.
    pub fn float(&mut self, op: Op, args: &[Value]) -> Value {
        self.op(op, self.f32, args, &[])
    }
    /// A comparison or an operation of bools.
    pub fn is(&mut self, op: Op, args: &[Value]) -> Value {
        self.op(op, self.bool, args, &[])
    }
    /// A `GLSL.std.450` function of `args`, of their type.
    pub fn ext(&mut self, n: u32, args: &[Value]) -> Value {
        let ty = self.m.type_of(args[0]);
        self.op(Op::Ext, ty, args, &[n])
    }
    pub fn select(&mut self, c: Value, a: Value, b: Value) -> Value {
        let ty = self.m.type_of(a);
        self.op(Op::Select, ty, &[c, a, b], &[])
    }
    pub fn as_float(&mut self, v: Value) -> Value {
        self.op(Op::Bitcast, self.f32, &[v], &[])
    }
    pub fn as_int(&mut self, v: Value) -> Value {
        self.op(Op::Bitcast, self.u32, &[v], &[])
    }
    pub fn k(&mut self, x: u32) -> Value {
        self.m.u32_const(x)
    }
    pub fn kf(&mut self, x: f32) -> Value {
        self.m.f32_const(x.to_bits())
    }

    fn pointer(&mut self, var: Value, buffer: u32, word: Value) -> Value {
        let b = self.k(buffer);
        self.op(Op::AccessChain, self.word, &[var, b, self.zero, word], &[])
    }
    fn mine(&mut self, word: Value) -> Value {
        let mask = self.k(OWN - 1);
        let w = self.int(Op::BitwiseAnd, &[word, mask]);
        self.int(Op::IAdd, &[self.own, w])
    }
    /// Word `at` of the buffer that is only read.
    pub fn read(&mut self, at: Value) -> Value {
        let mask = self.k(INPUT - 1);
        let w = self.int(Op::BitwiseAnd, &[at, mask]);
        let p = self.pointer(self.read, 0, w);
        self.op(Op::Load, self.u32, &[p], &[])
    }
    /// A pointer to word `at` of this invocation's own.
    pub fn own(&mut self, at: Value) -> Value {
        let w = self.mine(at);
        self.pointer(self.write, 1, w)
    }
    pub fn load(&mut self, at: Value) -> Value {
        let p = self.own(at);
        self.op(Op::Load, self.u32, &[p], &[])
    }
    pub fn store(&mut self, at: Value, v: Value) {
        let p = self.own(at);
        self.effect(Op::Store, &[p, v]);
    }
    /// Puts `v` in this invocation's word `at` of the result.
    pub fn out(&mut self, at: u32, v: Value) {
        let k = self.k(at);
        let w = self.int(Op::IAdd, &[self.own, k]);
        let p = self.pointer(self.write, 2, w);
        self.effect(Op::Store, &[p, v]);
    }
    pub fn effect(&mut self, op: Op, args: &[Value]) {
        let void = self.m.void();
        self.op(op, void, args, &[]);
    }
    /// A variable of the invocation's own.
    pub fn local(&mut self, ty: TypeId) -> Value {
        let p = self.m.intern(Type::Pointer(class::FUNCTION, ty));
        let v = self.m.make(Op::Variable, p, &[], &[class::FUNCTION]);
        self.m.inst_mut(v).place = Place::Local;
        self.m.locals.push(v);
        v
    }

    // ---- control flow ----

    /// A block, not in the order yet.
    pub fn block(&mut self) -> BlockId {
        self.m.blocks.push(Block::default());
        BlockId(self.m.blocks.len() as u32 - 1)
    }
    /// Goes on in `b`, which comes next in the order.
    pub fn enter(&mut self, b: BlockId) {
        self.m.order.push(b);
        self.at = b;
    }
    /// Ends the current block.
    pub fn end(&mut self, merge: Merge, term: Term) {
        let from = self.at;
        for &s in term.successors().iter() {
            self.m.block_mut(s).preds.push(from);
        }
        let b = self.m.block_mut(from);
        (b.merge, b.term) = (merge, term);
    }
    pub fn go(&mut self, to: BlockId) {
        self.end(Merge::None, Term::Branch(to));
    }
    /// A join in the current block; its operands in the order the ways here were made.
    pub fn join(&mut self, args: &[Value]) -> Value {
        let ty = self.m.type_of(args[0]);
        let v = self.m.make(Op::Phi, ty, args, &[]);
        self.m.inst_mut(v).place = Place::Block(self.at);
        let at = self.at;
        self.m.block_mut(at).phis.push(v);
        v
    }

    /// `if c { yes } else { no }`, and the values both give, joined.
    pub fn choose(
        &mut self,
        c: Value,
        yes: impl FnOnce(&mut Build) -> Vec<Value>,
        no: impl FnOnce(&mut Build) -> Vec<Value>,
    ) -> Vec<Value> {
        let (a, b, merge) = (self.block(), self.block(), self.block());
        self.end(
            Merge::Selection { merge, control: 0 },
            Term::CondBranch {
                cond: c,
                yes: a,
                no: b,
            },
        );
        self.enter(a);
        let x = yes(self);
        self.go(merge);
        self.enter(b);
        let y = no(self);
        self.go(merge);
        self.enter(merge);
        x.iter()
            .zip(&y)
            .map(|(&x, &y)| self.join(&[x, y]))
            .collect()
    }

    /// `loop { let (on, next) = body(values); if !on { break } }`, `values` starting as `first`;
    /// gives them as they were when the loop ended, before `next`.
    pub fn repeat(
        &mut self,
        first: &[Value],
        body: impl FnOnce(&mut Build, &[Value]) -> (Value, Vec<Value>),
    ) -> Vec<Value> {
        let (header, start, next, merge) = (self.block(), self.block(), self.block(), self.block());
        self.go(header);
        self.enter(header);
        let joins: Vec<Value> = first.iter().map(|&v| self.join(&[v])).collect();
        self.end(
            Merge::Loop {
                merge,
                next,
                control: 0,
            },
            Term::Branch(start),
        );
        self.enter(start);
        let (on, values) = body(self, &joins);
        // (one way of a two-way branch leaves the loop: it needs no merge)
        self.end(
            Merge::None,
            Term::CondBranch {
                cond: on,
                yes: next,
                no: merge,
            },
        );
        self.enter(next);
        self.go(header);
        for (&j, v) in joins.iter().zip(values) {
            self.m.inst_mut(j).args.push(v);
        }
        self.enter(merge);
        joins
    }

    /// The program, ended.
    pub fn finish(mut self) -> Module {
        self.end(Merge::None, Term::Return);
        super::verify::verify(&self.m)
            .unwrap_or_else(|e| panic!("{e}\n{}", super::print::program(&self.m)));
        self.m
    }
}

mod tests {
    use super::super::interp::{Setup, same};
    use super::super::{read, write};
    use super::*;

    /// What is built is written, reads back, and is the same program.
    #[test]
    fn what_is_built_goes_through_spirv() {
        let mut b = Build::new();
        let x = b.read(b.lane);
        let ten = b.k(10);
        let c = b.is(Op::ULessThan, &[x, ten]);
        let r = b.choose(
            c,
            |b| vec![b.int(Op::IAdd, &[x, ten])],
            |b| {
                let one = b.k(1);
                b.repeat(&[ten], |b, v| {
                    let n = b.int(Op::ISub, &[v[0], one]);
                    (b.is(Op::UGreaterThan, &[n, one]), vec![n])
                })
            },
        );
        b.out(0, r[0]);
        let m = b.finish();
        let words = write::write(&m);
        crate::emit_spirv::tests::validate_spirv_structure(&words).unwrap();
        let again = read::read(&words).unwrap();
        for seed in 0..8 {
            let r = same(&m, &again, &Setup::new(seed, Some(32))).unwrap();
            assert!(r.done);
            // (the store, and the end)
            assert!(r.events.iter().all(|e| e.len() == 2), "{:?}", r.events);
        }
    }
}
