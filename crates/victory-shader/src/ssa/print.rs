//! The SSA form as text, for failures and for reading what a pass did.

use std::fmt::Write;

use super::module::*;
use super::op::Op;

fn type_name(m: &Module, t: TypeId) -> String {
    match m.ty(t) {
        Type::Void => "void".into(),
        Type::Bool => "bool".into(),
        Type::Int { bits, signed } => format!("{}{bits}", if *signed { 'i' } else { 'u' }),
        Type::Float(bits) => format!("f{bits}"),
        Type::Vector(e, n) => format!("{}x{n}", type_name(m, *e)),
        Type::Matrix(e, n) => format!("{}x{n}", type_name(m, *e)),
        Type::Pointer(c, e) => format!("ptr{c}<{}>", type_name(m, *e)),
        Type::Array(e, n) => format!("[{};{}]", type_name(m, *e), m.int_value(*n).unwrap_or(0)),
        Type::RuntimeArray(e) => format!("[{}]", type_name(m, *e)),
        Type::Struct(_) => format!("struct{}", t.0),
        Type::Image { .. } => format!("image{}", t.0),
        Type::Sampler => "sampler".into(),
        Type::SampledImage(_) => format!("sampled{}", t.0),
        Type::Function(..) => "fn".into(),
        Type::Accel => "accel".into(),
        Type::RayQuery => "query".into(),
    }
}

/// A value as an operand: constants by their value.
pub fn value(m: &Module, v: Value) -> String {
    if let Some(b) = m.bool_value(v) {
        return b.to_string();
    }
    if let Some(f) = m.f32_value(v) {
        return format!("{f:?}");
    }
    if let Some(bits) = m.const_bits(v) {
        return format!("{bits:#x}");
    }
    if m.is_undef(v) {
        return "undef".into();
    }
    format!("v{}", v.0)
}

/// One instruction.
pub fn inst(m: &Module, v: Value) -> String {
    let i = m.inst(v);
    let mut s = String::new();
    if i.op.has_result() {
        let _ = write!(s, "v{}: {} = ", v.0, type_name(m, i.ty));
    }
    let _ = match i.op {
        Op::Ext => write!(s, "glsl{}", i.lits[0]),
        op => write!(s, "{op:?}"),
    };
    if i.op == Op::Phi
        && let Place::Block(b) = i.place
    {
        for (&a, p) in i.args.iter().zip(&m.block(b).preds) {
            let _ = write!(s, " b{}:{}", p.0, value(m, a));
        }
        return s;
    }
    for &a in i.args.iter() {
        let _ = write!(s, " {}", value(m, a));
    }
    let lits = if i.op == Op::Ext {
        &i.lits[1..]
    } else {
        &i.lits[..]
    };
    if !lits.is_empty() {
        let _ = write!(s, " {lits:?}");
    }
    if i.non_uniform {
        s.push_str(" nonuniform");
    }
    if i.exact {
        s.push_str(" exact");
    }
    if let Some(at) = i.origin.offset() {
        let _ = write!(s, " @{at:#x}");
    }
    s
}

/// The whole program.
pub fn program(m: &Module) -> String {
    let mut s = String::new();
    for &v in &m.locals {
        let _ = writeln!(s, "{}", inst(m, v));
    }
    for &b in &m.order {
        let block = m.block(b);
        let preds: Vec<String> = block.preds.iter().map(|p| format!("b{}", p.0)).collect();
        let _ = writeln!(s, "b{}: from [{}]", b.0, preds.join(" "));
        for &v in block.phis.iter().chain(&block.insts) {
            let _ = writeln!(s, "  {}", inst(m, v));
        }
        match block.merge {
            Merge::None => {}
            Merge::Selection { merge, .. } => {
                let _ = writeln!(s, "  selection, merge b{}", merge.0);
            }
            Merge::Loop { merge, next, .. } => {
                let _ = writeln!(s, "  loop, merge b{}, continue b{}", merge.0, next.0);
            }
        }
        let _ = match block.term {
            Term::Branch(t) => writeln!(s, "  -> b{}", t.0),
            Term::CondBranch { cond, yes, no } => {
                writeln!(s, "  {} ? b{} : b{}", value(m, cond), yes.0, no.0)
            }
            Term::Return => writeln!(s, "  return"),
            Term::Unreachable => writeln!(s, "  unreachable"),
        };
    }
    s
}
