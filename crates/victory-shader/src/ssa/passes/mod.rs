//! The passes over the SSA form, and the order they run in ([`run`]).
//!
//! Each pass keeps what the program does and leaves a program the verifier accepts; in debug
//! builds and tests it is asked after every one, so the pass that broke something is named.

mod bools;
pub mod dead;
mod floats;
pub mod flow;
pub mod hoist;
mod ints;
mod memory;
pub mod need;
pub mod number;
pub mod parts;
pub mod retype;
mod simplify;
mod waves;

use std::time::{Duration, Instant};

use super::cfg::Cfg;
use super::module::Module;
use super::verify;

/// The passes, by the names `VICTORY_SHADER_SSA_IR` turns them off with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    /// [`flow`]: control flow.
    Flow,
    /// The part of [`flow`] that makes selects of small branches.
    Choose,
    /// [`number`]: simplification and value numbering.
    Number,
    /// [`need`]: what values are needed for.
    Need,
    /// [`retype`]: registers that hold floats.
    Retype,
    /// [`hoist`]: what is the same every turn of a loop.
    Hoist,
    /// [`dead`]: dead code.
    Dead,
}

impl Pass {
    pub const ALL: [Pass; 7] = [
        Pass::Flow,
        Pass::Choose,
        Pass::Number,
        Pass::Need,
        Pass::Retype,
        Pass::Hoist,
        Pass::Dead,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Pass::Flow => "flow",
            Pass::Choose => "choose",
            Pass::Number => "number",
            Pass::Need => "need",
            Pass::Retype => "retype",
            Pass::Hoist => "hoist",
            Pass::Dead => "dead",
        }
    }
}

/// Which passes run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Passes(u32);

impl Passes {
    pub const ALL: Passes = Passes(u32::MAX);
    pub const NONE: Passes = Passes(0);

    pub fn has(self, p: Pass) -> bool {
        self.0 >> p as u32 & 1 != 0
    }
    pub fn without(self, p: Pass) -> Passes {
        Passes(self.0 & !(1 << p as u32))
    }
    pub fn with(self, p: Pass) -> Passes {
        Passes(self.0 | 1 << p as u32)
    }
}

/// What one run of one pass did.
#[derive(Debug, Clone)]
pub struct Ran {
    pub pass: Pass,
    pub before: usize,
    pub after: usize,
    pub took: Duration,
}

/// Runs `passes` over the module. `Err`: a pass left a program the verifier refuses (asked only
/// where `check` says).
pub fn run(m: &mut Module, passes: Passes, check: bool) -> Result<Vec<Ran>, String> {
    let mut ran = Vec::new();
    let mut step = |m: &mut Module, pass: Pass, f: &mut dyn FnMut(&mut Module) -> bool| {
        if !passes.has(pass) {
            return Ok(false);
        }
        let before = m.size();
        let start = Instant::now();
        let changed = f(m);
        ran.push(Ran {
            pass,
            before,
            after: m.size(),
            took: start.elapsed(),
        });
        if check {
            verify::verify(m).map_err(|e| format!("after {}: {e}", pass.name()))?;
        }
        Ok::<bool, String>(changed)
    };
    let choose = passes.has(Pass::Choose);
    let mut flow = |m: &mut Module| flow::run(m, choose);
    let mut number = |m: &mut Module| {
        let cfg = Cfg::new(m);
        number::run(m, &cfg)
    };
    let mut need = |m: &mut Module| {
        let cfg = Cfg::new(m);
        need::run(m, &cfg)
    };
    let mut hoist = |m: &mut Module| {
        let cfg = Cfg::new(m);
        hoist::run(m, &cfg)
    };
    let mut dead = |m: &mut Module| {
        let cfg = Cfg::new(m);
        dead::run(m, &cfg)
    };
    step(m, Pass::Flow, &mut flow)?;
    for round in 0..4 {
        let mut again = step(m, Pass::Number, &mut number)?;
        // (the dearest pass, and what the others leave it after the second time is next to
        // nothing)
        if round < 2 && (again || round == 0) {
            again |= step(m, Pass::Need, &mut need)?;
        }
        again |= step(m, Pass::Retype, &mut retype::run)?;
        again |= step(m, Pass::Hoist, &mut hoist)?;
        again |= step(m, Pass::Dead, &mut dead)?;
        again |= step(m, Pass::Flow, &mut flow)?;
        if !again {
            break;
        }
    }
    Ok(ran)
}
