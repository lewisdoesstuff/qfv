//! Where a translation's time goes: this thread's time in each part of the
//! translator, kept exclusive (a part entered inside another stops the outer
//! one's clock). `victory warm` sums them for its time lines; a clock read
//! at each part's start and end is all it costs.

use std::cell::Cell;
use std::time::Instant;

/// The parts of a translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Anything not in a part below.
    Other,
    /// The container and what is in none of the parts below.
    Parse,
    /// The console code read and put in SSA form.
    Ssa,
    /// Its branches put in nested form, with the lanes that run each block.
    Structure,
    /// Its descriptors traced to the root parameters.
    Resources,
    /// Its inputs and exports.
    Io,
    /// The lowering of the console code to the module.
    Lower,
    /// The module's own clean-up passes.
    CleanUp,
    /// The module written as a DXIL container.
    Dxil,
    /// DXC's passes over that container, and the validator.
    DxilOpt,
    /// The module written as SPIR-V.
    Spirv,
}

/// How many [`Phase`]s there are.
pub const PHASES: usize = 11;

/// The phases' names, by number.
pub const NAMES: [&str; PHASES] = [
    "other",
    "parse",
    "ssa",
    "structure",
    "resources",
    "io",
    "lower",
    "clean-up",
    "dxil",
    "dxil-opt",
    "spirv",
];

thread_local! {
    static AT: Cell<(usize, Option<Instant>)> = const { Cell::new((0, None)) };
    static NS: Cell<[u64; PHASES]> = const { Cell::new([0; PHASES]) };
    /// Programs lowered (a wave64 program can take several forms).
    static LOWERED: Cell<u32> = const { Cell::new(0) };
}

fn switch_to(phase: usize) -> usize {
    let now = Instant::now();
    let (was, since) = AT.replace((phase, Some(now)));
    if let Some(t) = since {
        let mut ns = NS.get();
        ns[was] += now.duration_since(t).as_nanos() as u64;
        NS.set(ns);
    }
    was
}

/// This thread is in a phase until this is dropped; then in the one before.
pub struct Span(usize);

impl Drop for Span {
    fn drop(&mut self) {
        switch_to(self.0);
    }
}

/// Enters `phase`.
#[must_use]
pub fn enter(phase: Phase) -> Span {
    if phase == Phase::Lower {
        LOWERED.set(LOWERED.get() + 1);
    }
    Span(switch_to(phase as usize))
}

/// This thread's times since the last call (ns, by [`Phase`]) and the
/// programs it lowered. What ran outside every phase is not counted.
pub fn take() -> ([u64; PHASES], u32) {
    AT.set((0, None));
    (NS.replace([0; PHASES]), LOWERED.replace(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_phase_inside_another_stops_the_outer_ones_clock() {
        take();
        {
            let _a = enter(Phase::Lower);
            {
                let _b = enter(Phase::CleanUp);
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        let (ns, lowered) = take();
        assert_eq!(lowered, 1);
        assert!(ns[Phase::CleanUp as usize] >= 20_000_000);
        assert!(ns[Phase::Lower as usize] < ns[Phase::CleanUp as usize]);
        assert_eq!(take(), ([0; PHASES], 0));
    }
}
