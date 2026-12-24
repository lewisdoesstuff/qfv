//! The optimizing middle of the shader compiler: a typed SSA form of a whole shader, a verifier
//! for it, and the passes over it.
//!
//! ```text
//! console code -> ir::Program -> emit::lower -> bitcode::Module -> emit_spirv
//!     -> SPIR-V words -> [read] -> Module -> [passes] -> Module -> [write] -> SPIR-V words
//! ```
//!
//! The lowering says exactly what the console code does, guards, half-word moves and lane masks
//! included, and leaves a program several times the size it needs to be. The passes here take
//! that down without changing what it does. They work on the program the card will get, so
//! everything the emitter adds (descriptor paths, casts, result structs) is in reach too.
//!
//! The form ([`module`]) is SPIR-V with its structure given back: values in one arena, blocks with
//! their joins, headers with their merge blocks. Its operations are SPIR-V's own ([`op`]), each
//! with what it does besides making a value, so a pass that asks that is right for every
//! operation, and SPIR-V's meaning (exactness, NaN, subgroups, descriptors) is the form's meaning.
//! What [`read`] does not know it refuses, and the shader is used as the emitter made it.
//!
//! `VICTORY_SHADER_SSA_IR` (on unless `=0`): `0` or `off` leaves every shader as the emitter made
//! it, word for word; `-name,-name` turns single passes off ([`passes::Pass`]). Part of the SPIR-V
//! cache's key ([`settings_key`]).

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
mod build;
#[cfg(test)]
mod card;
pub mod cfg;
pub mod eval;
#[cfg(test)]
mod interp;
pub mod known;
pub mod module;
pub mod op;
#[cfg(test)]
mod pass_tests;
pub mod passes;
pub mod print;
#[cfg(test)]
mod random;
#[cfg(test)]
mod random_wide;
pub mod read;
pub mod small;
pub mod verify;
#[cfg(test)]
mod verify_tests;
pub mod write;

pub use module::Module;
pub use passes::{Pass, Passes};

#[cfg(test)]
mod corpus_tests;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`passes_on`], for its thread only.
    pub(crate) static TEST_PASSES: std::cell::Cell<Option<Passes>> = const { std::cell::Cell::new(None) };
    /// The last program optimized on this thread, as the passes left it.
    pub(crate) static LAST: std::cell::RefCell<Option<Module>> = const { std::cell::RefCell::new(None) };
}

/// For tests of the emitter: what `emit` makes before the passes, once they were seen to make the
/// same program of it.
#[cfg(test)]
pub(crate) fn before_passes(
    emit: impl FnOnce() -> Result<Vec<u32>, String>,
) -> Result<Vec<u32>, String> {
    TEST_PASSES.set(Some(Passes::NONE));
    let words = emit();
    TEST_PASSES.set(None);
    if let Ok(words) = &words {
        let old = read::read(words).expect("the SSA form knows what the emitter writes");
        let mut new = old.clone();
        passes::run(&mut new, Passes::ALL, true).expect("the passes keep the rules");
        let new = write::write(&new);
        crate::emit_spirv::tests::validate_spirv_structure(&new).expect("SPIR-V after the passes");
        let new = read::read(&new).expect("what was written reads");
        for seed in 0..4 {
            interp::same(&old, &new, &interp::Setup::new(seed, old.wave_size))
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }
    }
    words
}

/// The passes shaders go through: `VICTORY_SHADER_SSA_IR`.
pub fn passes_on() -> Passes {
    #[cfg(test)]
    if let Some(p) = TEST_PASSES.get() {
        return p;
    }
    static ON: std::sync::OnceLock<Passes> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_SHADER_SSA_IR").ok().as_deref()))
}

/// `VICTORY_SHADER_SSA_IR`'s value. Unreadable parts are passed over.
fn parse(value: Option<&str>) -> Passes {
    let value = value.unwrap_or("").trim();
    if value == "0" || value.eq_ignore_ascii_case("off") {
        return Passes::NONE;
    }
    value
        .split(',')
        .filter_map(|v| v.trim().strip_prefix('-'))
        .filter_map(|name| Pass::ALL.into_iter().find(|p| p.name() == name))
        .fold(Passes::ALL, Passes::without)
}

/// What the choice of passes adds to the SPIR-V cache's key: nothing when they are off, so those
/// shaders keep the key they had.
pub fn settings_key() -> String {
    let on = passes_on();
    if on == Passes::NONE {
        return String::new();
    }
    let mut key = String::from(" ssa-ir=1");
    for p in Pass::ALL.into_iter().filter(|&p| !on.has(p)) {
        key.push_str(",-");
        key.push_str(p.name());
    }
    key
}

/// Shaders that came through the passes since the start, and those left as the emitter made them
/// because something was wrong ([`optimize`]). None count while the passes are off.
static THROUGH: AtomicU64 = AtomicU64::new(0);
static LEFT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Why this thread's last shader was left as it was, until it is asked for.
    static REFUSED: std::cell::Cell<Option<String>> = const { std::cell::Cell::new(None) };
}

/// Shaders that came through the passes since the start, and those left as they were.
pub fn counts() -> (u64, u64) {
    (
        THROUGH.load(Ordering::Relaxed),
        LEFT.load(Ordering::Relaxed),
    )
}

/// Why the last shader this thread translated goes without the passes, if it does. The host asks
/// after each translation and logs it: such a shader is right, only slower, so nothing else tells.
pub fn take_refusal() -> Option<String> {
    REFUSED.take()
}

/// Optimizes a shader as [`crate::emit_spirv`] wrote it. `marks` say what its instructions were
/// made for ([`read::read_marked`]); `wave_size` is the subgroup size its pipeline requires.
///
/// Gives `words` back unchanged when the passes are off, and when something is wrong: an
/// instruction the form does not know, a program the verifier refuses after the passes, a pass
/// that panics. A shader is then as large as the emitter made it, and right. Tests and debug
/// builds stop there instead.
pub fn optimize(words: Vec<u32>, marks: &[(usize, u32)], wave_size: Option<u32>) -> Vec<u32> {
    let on = passes_on();
    if on == Passes::NONE {
        return words;
    }
    let run = || optimized(&words, marks, wave_size, on);
    let new = if cfg!(debug_assertions) {
        run()
    } else {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err("a pass panicked".into()))
    };
    match new {
        Ok(new) => {
            THROUGH.fetch_add(1, Ordering::Relaxed);
            new
        }
        Err(e) => {
            debug_assert!(false, "the SSA form: {e}");
            LEFT.fetch_add(1, Ordering::Relaxed);
            REFUSED.set(Some(e));
            words
        }
    }
}

fn optimized(
    words: &[u32],
    marks: &[(usize, u32)],
    wave_size: Option<u32>,
    on: Passes,
) -> Result<Vec<u32>, String> {
    let mut m = read::read_marked(words, marks)?;
    m.wave_size = wave_size;
    // (after every pass where time does not count, else once, for a fortieth of the passes' own)
    let check = cfg!(debug_assertions);
    if check {
        verify::verify(&m).map_err(|e| format!("as emitted: {e}"))?;
    }
    passes::run(&mut m, on, check)?;
    if !check {
        verify::verify(&m)?;
    }
    let words = write::write(&m);
    #[cfg(test)]
    LAST.set(Some(m));
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_off_and_single_passes() {
        assert_eq!(parse(None), Passes::ALL);
        assert_eq!(parse(Some("1")), Passes::ALL);
        assert_eq!(parse(Some("0")), Passes::NONE);
        assert_eq!(parse(Some(" OFF ")), Passes::NONE);
        let p = parse(Some("-flow, -nothing,-dead"));
        assert!(!p.has(Pass::Flow) && !p.has(Pass::Dead) && p.has(Pass::Number));
    }

    /// What the form does not know goes on as the emitter made it. (A debug build stops there.)
    #[test]
    #[cfg(not(debug_assertions))]
    fn a_program_the_form_does_not_know_is_left_alone() {
        let mut b = build::Build::new();
        let x = b.read(b.lane);
        b.int(op::Op::IMul, &[x, x]);
        b.out(0, x);
        let words = write::write(&b.finish());
        assert!(optimize(words.clone(), &[], Some(32)).len() < words.len());
        // (an instruction of no meaning after the capabilities)
        let mut strange = words;
        strange.splice(7..7, [1 << 16 | 9999]);
        take_refusal();
        let left = counts().1;
        assert_eq!(optimize(strange.clone(), &[], Some(32)), strange);
        // (and says so, once)
        assert!(counts().1 > left);
        assert!(take_refusal().is_some() && take_refusal().is_none());
    }

    #[test]
    fn the_key_tells_the_passes_apart() {
        TEST_PASSES.set(Some(Passes::NONE));
        assert_eq!(settings_key(), "");
        TEST_PASSES.set(Some(Passes::ALL));
        assert_eq!(settings_key(), " ssa-ir=1");
        TEST_PASSES.set(Some(Passes::ALL.without(Pass::Number)));
        assert_eq!(settings_key(), " ssa-ir=1,-number");
        TEST_PASSES.set(None);
    }
}
