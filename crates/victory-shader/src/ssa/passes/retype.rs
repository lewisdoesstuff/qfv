//! Registers that hold floats are made floats.
//!
//! A console register is 32 bits of anything, so the translation keeps it as an integer: every
//! float is cast to one when it is written and back when it is read, at every join and choice on
//! the way. Joins and choices that are given nothing but floats, by each other or from outside,
//! are made floats, each connected lot of them (a *web*) if that takes more casts away than it
//! makes.
//!
//! Nothing but floats: a cast of a float, or a constant that is a normal float or a zero. An
//! integer never goes through a float this way, whose small values are denormal floats the card
//! may take for zeros.

use crate::ssa::cfg;
use crate::ssa::module::*;
use crate::ssa::op::Op;

/// Runs the pass; whether it changed anything.
pub fn run(m: &mut Module) -> bool {
    let (int, float) = (m.u32(), m.f32());
    let n = m.insts.len();
    let from = |m: &Module, v: Value| usize::from(m.op(v) == Op::Select);
    let is_float = |m: &Module, a: Value| {
        m.is_undef(a)
            || m.as_op(a, Op::Bitcast)
                .is_some_and(|s| m.type_of(s[0]) == float)
            || m.int_value(a).is_some_and(|x| {
                let x = f32::from_bits(x as u32);
                x == 0.0 || x.is_normal()
            })
    };
    let placed: Vec<Value> = m.placed().collect();
    // Those given nothing but floats: all, less those that are given something else, until no
    // more go.
    let mut part = vec![false; n];
    let mut members: Vec<Value> = placed
        .iter()
        .copied()
        .filter(|&v| {
            let i = m.inst(v);
            i.ty == int
                && match i.op {
                    Op::Phi => true,
                    Op::Select => m.is_bool(m.type_of(i.args[0])),
                    _ => false,
                }
        })
        .collect();
    for v in &members {
        part[v.at()] = true;
    }
    loop {
        let before = members.len();
        members.retain(|&v| {
            let only = m.inst(v).args[from(m, v)..]
                .iter()
                .all(|&a| part[a.at()] || is_float(m, a));
            part[v.at()] = only;
            only
        });
        if members.len() == before {
            break;
        }
    }
    if members.is_empty() {
        return false;
    }
    // The webs, each by its first value.
    let mut web: Vec<u32> = (0..n as u32).collect();
    fn root(web: &mut [u32], mut v: u32) -> u32 {
        while web[v as usize] != v {
            web[v as usize] = web[web[v as usize] as usize];
            v = web[v as usize];
        }
        v
    }
    for &v in &members {
        for &a in &m.inst(v).args[from(m, v)..] {
            if part[a.at()] {
                let (x, y) = (root(&mut web, v.0), root(&mut web, a.0));
                web[x.max(y) as usize] = x.min(y);
            }
        }
    }
    // Casts a web saves less those it costs. (One on the way in is saved when only members read
    // it.)
    let mut gain = vec![0i32; n];
    let mut readers = cfg::uses(m);
    for &v in &members {
        let r = root(&mut web, v.0) as usize;
        for &a in &m.inst(v).args[from(m, v)..] {
            if !part[a.at()] && !m.is_const(a) {
                readers[a.at()] -= 1;
                gain[r] += i32::from(readers[a.at()] == 0);
            }
        }
    }
    // (one cast is enough for all who read a value as an integer)
    let mut read_as_int = vec![false; n];
    for &v in &placed {
        let i = m.inst(v);
        let back = i.op == Op::Bitcast && i.ty == float;
        let inside = part[v.at()];
        for (k, &a) in i.args.iter().enumerate() {
            if !part[a.at()] || inside && k >= from(m, v) {
                continue;
            }
            let r = root(&mut web, a.0) as usize;
            if back {
                gain[r] += 1;
            } else if !std::mem::replace(&mut read_as_int[a.at()], true) {
                gain[r] -= 1;
            }
        }
    }
    let flip: Vec<bool> = (0..n as u32)
        .map(|v| gain[root(&mut web, v) as usize] > 0)
        .collect();
    let mut changed = false;
    // What reads a value as an integer reads this cast of it.
    let mut cast: Vec<Option<Value>> = vec![None; n];
    let mut after: Vec<(Value, Value)> = Vec::new();
    for &v in &members {
        if !flip[v.at()] {
            continue;
        }
        changed = true;
        m.inst_mut(v).ty = float;
        for k in from(m, v)..m.inst(v).args.len() {
            let a = m.arg(v, k);
            let to = if m.is_undef(a) {
                m.undef(float)
            } else if let Some(x) = m.int_value(a) {
                m.scalar(float, x)
            } else if m.op(a) == Op::Bitcast {
                m.arg(a, 0)
            } else {
                continue;
            };
            m.inst_mut(v).args[k] = to;
        }
        if read_as_int[v.at()] {
            let c = m.make(Op::Bitcast, int, &[v], &[]);
            m.inst_mut(c).origin = m.inst(v).origin;
            m.inst_mut(c).place = m.inst(v).place;
            cast[v.at()] = Some(c);
            after.push((v, c));
        }
    }
    if !changed {
        return false;
    }
    for &v in &placed {
        let i = m.inst(v);
        // (a cast back is now one to its own type, which the numbering takes out)
        if flip[v.at()] && i.op == Op::Phi || i.op == Op::Bitcast && i.ty == float {
            continue;
        }
        let first = if flip[v.at()] && i.op == Op::Select {
            1
        } else {
            i.args.len()
        };
        for k in 0..first {
            if let Some(Some(c)) = cast.get(m.arg(v, k).at()) {
                m.inst_mut(v).args[k] = *c;
            }
        }
    }
    let casts: std::collections::HashMap<Value, Value> = after.into_iter().collect();
    for b in m.order.clone() {
        let block = m.block_mut(b);
        let mut out = Vec::with_capacity(block.insts.len() + 4);
        out.extend(block.phis.iter().filter_map(|v| casts.get(v)));
        for &v in &block.insts {
            out.push(v);
            out.extend(casts.get(&v));
        }
        block.insts = out;
    }
    true
}
