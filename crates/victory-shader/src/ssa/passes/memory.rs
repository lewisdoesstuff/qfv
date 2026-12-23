//! Which state of memory a read sees.
//!
//! Every kind of memory has a number that changes when what it holds may: two reads through one
//! pointer under one number give the same value. A block takes the numbers of the blocks before
//! it where they agree, and new ones where they do not.
//!
//! - *Own*: `Function`, `Private` and `Output` variables and ray queries, one number each: they
//!   change by the program's own stores.
//! - *World*: writable buffers, images and physical addresses, together (they may be the same
//!   memory): any write, atomic or barrier. Every turn of a loop too: a loop that waits for
//!   another invocation's write must read again.
//! - *Shared*: `Workgroup` memory, the same way.
//! - *Views*: buffers and images the program only reads. Another view of the same memory may have
//!   written them, which a barrier makes visible, so barriers change it and nothing else does.
//! - Inputs, uniforms and push constants never change.

use std::collections::HashMap;

use crate::ssa::cfg::Cfg;
use crate::ssa::known::constant_class;
use crate::ssa::module::*;
use crate::ssa::op::{Class, Op, class, deco};

#[derive(Debug, Clone, Default, PartialEq)]
struct State {
    world: u32,
    shared: u32,
    views: u32,
    demotions: u32,
    /// The number of a variable not in `own`.
    rest: u32,
    own: HashMap<Value, u32>,
}

const WORLD: u32 = 1 << 30;
const SHARED: u32 = 2 << 30;
const VIEWS: u32 = 3 << 30;

pub struct Memory {
    now: State,
    after: Vec<Option<State>>,
    next: u32,
    /// Whether each loop has a barrier in it.
    barriers: Vec<bool>,
    read_only: Vec<Value>,
}

impl Memory {
    pub fn new(m: &Module, cfg: &Cfg) -> Memory {
        Memory {
            now: State::default(),
            after: vec![None; m.blocks.len()],
            next: 1,
            barriers: cfg
                .loops
                .iter()
                .map(|l| {
                    l.blocks.iter().any(|&b| {
                        m.block(b)
                            .insts
                            .iter()
                            .any(|&v| m.op(v).class() == Class::Barrier)
                    })
                })
                .collect(),
            read_only: m
                .decorations
                .iter()
                .filter_map(|d| match d.target {
                    Decl::Value(v) if d.kind == deco::NON_WRITABLE => Some(v),
                    _ => None,
                })
                .collect(),
        }
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    /// Takes up the state at the start of `b`.
    pub fn enter(&mut self, m: &Module, cfg: &Cfg, b: BlockId) {
        let preds = &m.block(b).preds;
        let before: Vec<Option<State>> = preds.iter().map(|p| self.after[p.at()].clone()).collect();
        let Some(first) = before.iter().flatten().next().cloned() else {
            // The entry.
            self.now = State::default();
            return;
        };
        let round = before.iter().any(Option::is_none);
        let mut now = first;
        let all = |f: &dyn Fn(&State) -> u32| {
            let mut it = before.iter().flatten().map(f);
            let x = it.next();
            it.all(|y| Some(y) == x)
        };
        let barrier = cfg
            .loops
            .iter()
            .position(|l| l.header == b)
            .is_none_or(|l| self.barriers[l]);
        if round || !all(&|s| s.world) {
            now.world = self.fresh();
        }
        if round || !all(&|s| s.shared) {
            now.shared = self.fresh();
        }
        if round && barrier || !all(&|s| s.views) {
            now.views = self.fresh();
        }
        if round || !all(&|s| s.demotions) {
            now.demotions = self.fresh();
        }
        if round || !all(&|s| s.rest) {
            now.rest = self.fresh();
            now.own.clear();
        } else {
            let differ: Vec<Value> = before
                .iter()
                .flatten()
                .flat_map(|s| s.own.keys().copied())
                .filter(|v| {
                    before
                        .iter()
                        .flatten()
                        .any(|s| s.own.get(v) != now.own.get(v))
                })
                .collect();
            for v in differ {
                let n = self.fresh();
                now.own.insert(v, n);
            }
        }
        self.now = now;
    }

    pub fn leave(&mut self, b: BlockId) {
        self.after[b.at()] = Some(self.now.clone());
    }

    /// How often the invocation may have been demoted: subgroup operations before and after are
    /// not the same.
    pub fn demotions(&self) -> u32 {
        self.now.demotions
    }

    /// The state a read through `ptr` sees.
    pub fn of(&self, m: &Module, ptr: Value) -> Option<(u32, u32)> {
        let (c, _) = m.pointer(ptr)?;
        Some(match c {
            c if constant_class(c) => (0, 0),
            class::FUNCTION | class::PRIVATE | class::OUTPUT => {
                let v = m.base(ptr);
                (
                    0,
                    self.now.own.get(&v).copied().unwrap_or(self.now.rest) + 1,
                )
            }
            class::STORAGE_BUFFER if self.read_only.contains(&m.base(ptr)) => {
                (VIEWS, self.now.views)
            }
            class::STORAGE_BUFFER | class::PHYSICAL | class::IMAGE => (WORLD, self.now.world),
            _ => (SHARED, self.now.shared),
        })
    }

    /// The state the read `v` sees; `None` for a read that must stay as it is.
    pub fn seen(&self, m: &Module, v: Value) -> Option<(u32, u32)> {
        let i = m.inst(v);
        match i.op {
            // (a volatile one is there to be done)
            Op::Load if i.lits.first().is_some_and(|m| m & 1 != 0) => None,
            Op::Load => self.of(m, i.args[0]),
            op if op.is_ray_getter() => self.of(m, i.args[0]),
            op if op.is_image_read() => {
                let image = match *m.ty(m.type_of(i.args[0])) {
                    Type::SampledImage(t) => t,
                    _ => m.type_of(i.args[0]),
                };
                match m.ty(image) {
                    Type::Image { usage: 1, .. } => Some((VIEWS, self.now.views)),
                    _ => Some((WORLD, self.now.world)),
                }
            }
            _ => None,
        }
    }

    /// What `v` does to memory.
    pub fn effect(&mut self, m: &Module, v: Value) {
        let op = m.op(v);
        match op.class() {
            Class::Declaration | Class::Pure | Class::Convergent | Class::Read | Class::Control => {
            }
            Class::Barrier => {
                self.now.world = self.fresh();
                self.now.shared = self.fresh();
                self.now.views = self.fresh();
            }
            Class::Write if op == Op::ImageWrite => self.now.world = self.fresh(),
            Class::Write => {
                let ptr = m.arg(v, 0);
                match m.pointer(ptr).map(|p| p.0) {
                    Some(class::FUNCTION | class::PRIVATE | class::OUTPUT) => {
                        let n = self.fresh();
                        self.now.own.insert(m.base(ptr), n);
                    }
                    Some(class::STORAGE_BUFFER | class::PHYSICAL | class::IMAGE) => {
                        self.now.world = self.fresh();
                    }
                    _ => self.now.shared = self.fresh(),
                }
            }
            Class::Effect => {
                if op.is_ray_step() {
                    let n = self.fresh();
                    self.now.own.insert(m.base(m.arg(v, 0)), n);
                } else {
                    // Demotion, vertices, mesh output counts.
                    self.now.demotions = self.fresh();
                }
            }
        }
    }
}
