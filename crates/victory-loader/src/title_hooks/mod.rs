//! Hooks in the title's own calls, for speed (`docs/title-hooks.md`).
//!
//! Each hook is one entry of [`HOOKS`]: a switch, a class and a `plan`
//! function that says what it would change. At load, [`install_asked`] plans
//! every hook that is asked for ([`plan`]), checks each edit against the bytes
//! it expects, and writes a hook's edits only when all of them fit. A line in
//! the log says what became of each hook. The same planning runs on any host
//! against a copy of the title (`dry_run.rs`).
//!
//! **All are off by default** until they have been measured on a real PC.
//!
//! | Class | Meaning |
//! |---|---|
//! | [`Class::Parity`] | same picture, same game: a candidate for default-on |
//! | [`Class::Tier`] | gives up something visible for speed: opt-in only |
//! | [`Class::Fix`] | mends a crash or a hang of the title's own ([`fixes`]) |
//! | [`Class::Probe`] | changes nothing, writes a figure to the log |
//!
//! `VICTORY_TITLE_HOOKS=parity` asks for every parity hook at once; a hook's
//! own switch (`=0`, `=1` or its value) wins over that.
//!
//! The offsets are those of `game_scarlett_master.exe` 1.0.2.1. For any other
//! build nothing is even planned.
//!
//! Hook bodies use the `win64` ABI by name and reach the title only through
//! [`title`], so they also run on a host that is not Windows.

pub mod insn;
pub mod plan;

mod audio_zero;
mod block_arena;
mod ctx_clear;
pub mod fixes;
mod insertq;
mod job_wake;
pub mod lock_barge;
pub mod pool_close;
mod population;
pub mod recorders;
mod series_s_lod;
mod settings_tier;
pub mod stream_try;
mod visual_tier;
pub mod vram_budget;
pub mod wave_shadow;

#[cfg(test)]
mod dry_run;
#[cfg(all(test, target_arch = "x86_64"))]
mod exec;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

pub use plan::{Draft, Edit, Image, Plan, Refused};

/// The build the offsets are for (the start of its BLAKE3, hexadecimal).
pub const BUILD: &str = "b99f876b74d4a77f";

/// What a hook may change for the player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// The picture and the game stay the same.
    Parity,
    /// Less detail, density or rate, for speed.
    Tier,
    /// A fault of the title's own, mended ([`fixes`]).
    Fix,
    /// A figure for the log; the title is not changed.
    Probe,
}

/// One hook.
pub struct Hook {
    pub name: &'static str,
    pub switch: &'static str,
    pub class: Class,
    pub what: &'static str,
    /// Fills the draft for the switch's value; returns what the log says.
    pub plan: fn(&mut Draft, &str) -> Result<String, Refused>,
    /// The hook can be turned off and on while the title runs.
    pub live: Option<&'static AtomicBool>,
    /// A line on what it has done so far.
    pub report: Option<fn() -> String>,
}

/// Every hook, in the order in which they are planned.
pub const HOOKS: &[&Hook] = &[
    &recorders::HOOK,
    &lock_barge::HOOK,
    &wave_shadow::HOOK,
    &ctx_clear::HOOK,
    &audio_zero::HOOK,
    &insertq::HOOK,
    &job_wake::HOOK,
    &stream_try::HOOK,
    &pool_close::HOOK,
    &settings_tier::HOOK,
    &visual_tier::HOOK,
    &population::HOOK,
    &series_s_lod::HOOK,
    &vram_budget::HOOK,
    &block_arena::HOOK,
    &fixes::mixer_lock::HOOK,
    &fixes::comp_null::HOOK,
    &fixes::frame_pool::HOOK,
    &fixes::reflect_free::HOOK,
    &fixes::range_lock::HOOK,
    &fixes::element_pool::HOOK,
];

/// The switch for a whole class.
const GROUP: &str = "VICTORY_TITLE_HOOKS";

/// Whether a switch's value means no.
fn is_off(v: &str) -> bool {
    ["", "0", "off", "false", "no"]
        .iter()
        .any(|o| v.trim().eq_ignore_ascii_case(o))
}

/// Whether a switch's value is a plain yes.
fn is_on(v: &str) -> bool {
    ["1", "on", "true", "yes"]
        .iter()
        .any(|o| v.trim().eq_ignore_ascii_case(o))
}

/// The value that `hook` is asked for with, if it is. `env` reads a variable.
pub fn asked(hook: &Hook, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    if let Some(v) = env(hook.switch) {
        return (!is_off(&v)).then_some(v);
    }
    if fixes::by_default(hook, env) {
        return Some("1".to_owned());
    }
    let group = env(GROUP)?;
    (hook.class == Class::Parity && group.trim().eq_ignore_ascii_case("parity"))
        .then(|| "1".to_owned())
}

/// Whether a parity hook that lives outside [`HOOKS`] is asked for: by its own
/// switch, or with the group.
pub(crate) fn parity_asked(switch: &'static str) -> bool {
    let hook = Hook {
        name: "",
        switch,
        class: Class::Parity,
        what: "",
        plan: |_, _| Ok(String::new()),
        live: None,
        report: None,
    };
    asked(&hook, &|name| std::env::var(name).ok()).is_some()
}

/// What planning made of one hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    NotAsked,
    /// Its edits are this range of [`Plan::edits`].
    Planned {
        edits: std::ops::Range<usize>,
        says: String,
    },
    Refused(Refused),
}

/// Plans every hook that `asked` gives a value for. The arena will lie at
/// `arena_at`.
pub fn plan(
    image: Image,
    arena_at: usize,
    asked: &dyn Fn(&Hook) -> Option<String>,
) -> (Plan, Vec<Outcome>) {
    let mut plan = Plan::default();
    let mut outcomes = Vec::with_capacity(HOOKS.len());
    for hook in HOOKS {
        let Some(value) = asked(hook) else {
            outcomes.push(Outcome::NotAsked);
            continue;
        };
        let mut draft = Draft::new(image, arena_at, &plan);
        outcomes.push(match (hook.plan)(&mut draft, &value) {
            Ok(says) => {
                let (edits, arena) = draft.done();
                let from = plan.edits.len();
                plan.edits.extend(edits);
                plan.arena = arena;
                Outcome::Planned {
                    edits: from..plan.edits.len(),
                    says,
                }
            }
            Err(why) => Outcome::Refused(why),
        });
    }
    (plan, outcomes)
}

/// Where the hooks' bodies find the title: set before any of its code runs.
static BASE: AtomicUsize = AtomicUsize::new(0);
/// The slot of a thread's TLS array that holds the title's block.
static TLS_INDEX: AtomicUsize = AtomicUsize::new(0);

/// Tells the hooks' bodies where the image is.
pub fn set_title(base: usize, tls_index: usize) {
    BASE.store(base, Relaxed);
    TLS_INDEX.store(tls_index, Relaxed);
}

/// The address of the image offset `at`.
#[inline]
fn title(at: usize) -> usize {
    BASE.load(Relaxed) + at
}

/// The title's static TLS block of this thread.
#[cfg(target_arch = "x86_64")]
#[inline]
fn title_block() -> usize {
    let array: usize;
    // SAFETY: `gs:[58h]` is the thread's TLS array on Win64; the title's slot
    // is filled for every thread (its image is loaded).
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array,
            options(nostack, readonly, preserves_flags));
        *((array as *const usize).add(TLS_INDEX.load(Relaxed)))
    }
}

/// The title's `WaitForSingleObject(handle, INFINITE)` and `SetEvent`
/// wrappers.
const WAIT: usize = 0x17_84D0;

/// Waits for a handle as the title does.
fn wait_for(handle: usize) {
    // SAFETY: the title's own wrapper, a tail call of the import.
    let wait: extern "win64" fn(usize) -> u32 = unsafe { std::mem::transmute(title(WAIT)) };
    wait(handle);
}

static INSTALLED: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();

/// The names of the hooks that are in.
pub fn installed() -> &'static [&'static str] {
    INSTALLED.get().map_or(&[], Vec::as_slice)
}

/// Plans and writes the hooks that the environment asks for, and says what
/// became of each. `switched` tells whether an in-run comparison flips a
/// switch, and if so whether it is on now.
///
/// # Safety
/// The title's image of `size` bytes stays mapped at `base`, its imports are
/// bound, and no thread runs its code yet. `hash` is the BLAKE3 of its file.
#[cfg(windows)]
pub unsafe fn install_asked(
    base: usize,
    size: usize,
    hash: &str,
    switched: fn(&str) -> Option<bool>,
) {
    let env = |name: &str| std::env::var(name).ok();
    let want = |h: &Hook| asked(h, &env).or_else(|| switched(h.switch).map(|_| "1".to_owned()));
    if !HOOKS.iter().any(|h| want(h).is_some()) {
        tracing::info!("title hooks: none asked for ({GROUP}=parity, or a hook's own switch)");
        return;
    }
    if !hash.starts_with(BUILD) {
        tracing::warn!("title hooks: this is not the build they are for; none installed");
        return;
    }
    let Some(arena) = arena::Arena::near(base, size) else {
        tracing::warn!("title hooks: no memory within reach of the image; none installed");
        return;
    };
    set_title(base, crate::title_tls_index().unwrap_or(0) as usize);
    // SAFETY: the caller's promise.
    let image = unsafe { Image::mapped(base, size) };
    let (plan, outcomes) = plan(image, arena.address(), &want);
    if let Err(why) = arena.seal(&plan.arena) {
        tracing::warn!("title hooks: {why}; none installed");
        return;
    }
    let mut names = Vec::new();
    for (hook, outcome) in HOOKS.iter().zip(&outcomes) {
        let (switch, what) = (hook.switch, hook.what);
        match outcome {
            Outcome::NotAsked => {}
            Outcome::Refused(Refused::NotNeeded(why)) => {
                tracing::info!(switch, why, "title hook {}: not needed", hook.name)
            }
            Outcome::Refused(why) => {
                tracing::warn!(switch, ?why, "title hook {}: left out", hook.name)
            }
            Outcome::Planned { edits, says } => {
                let edits = &plan.edits[edits.clone()];
                // SAFETY: planned against this image; no title code runs yet.
                if let Err(why) = unsafe { write(base, edits) } {
                    tracing::warn!(switch, why, "title hook {}: not written", hook.name);
                    continue;
                }
                let at: Vec<String> = edits.iter().map(|e| format!("+{:#x}", e.at)).collect();
                let at = at.join(" ");
                tracing::info!(switch, class = ?hook.class, %at, what, "title hook {}: in ({says})", hook.name);
                names.push(hook.name);
            }
        }
    }
    let _ = INSTALLED.set(names);
    follow(switched);
}

/// Writes one hook's edits, or puts back what it wrote.
///
/// # Safety
/// The edits were planned against the image mapped at `base`, and no title
/// code runs yet.
#[cfg(windows)]
unsafe fn write(base: usize, edits: &[Edit]) -> Result<(), &'static str> {
    use crate::resolution::{Patched, poke};
    for (i, e) in edits.iter().enumerate() {
        // SAFETY: the caller's promise; the range is inside the image.
        if let Patched::Failed(why) = unsafe { poke(base + e.at, &e.new) } {
            for e in &edits[..i] {
                // SAFETY: as above.
                unsafe { poke(base + e.at, &e.old) };
            }
            return Err(why);
        }
    }
    Ok(())
}

/// One thread beside the hooks, if any of them needs it: it writes a line on
/// each every 10 s, and for an in-run comparison it hands the switches' state
/// on to those that can be turned off live. The hooks themselves never log:
/// they run on the title's threads, some of them inside its locks.
#[cfg(windows)]
fn follow(switched: fn(&str) -> Option<bool>) {
    use std::time::{Duration, Instant};
    let hooks: Vec<&'static Hook> = HOOKS
        .iter()
        .copied()
        .filter(|h| installed().contains(&h.name))
        .collect();
    let live: Vec<(&'static str, &'static AtomicBool)> = hooks
        .iter()
        .filter(|h| switched(h.switch).is_some())
        .filter_map(|h| Some((h.switch, h.live?)))
        .collect();
    if live.is_empty() && hooks.iter().all(|h| h.report.is_none()) {
        return;
    }
    let rest = Duration::from_millis(if live.is_empty() { 10_000 } else { 50 });
    let _ = std::thread::Builder::new()
        .name("title-hooks".into())
        .spawn(move || {
            let mut said = Instant::now();
            loop {
                std::thread::sleep(rest);
                for (switch, on) in &live {
                    on.store(switched(switch).unwrap_or(true), Relaxed);
                }
                if said.elapsed() >= Duration::from_secs(10) {
                    said = Instant::now();
                    for hook in &hooks {
                        if let Some(report) = hook.report {
                            tracing::info!("title hook {}: {}", hook.name, report());
                        }
                    }
                }
            }
        });
}

#[cfg(windows)]
mod arena {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const SIZE: usize = 0x4000;

    /// Memory within `rel32` reach of the image: writable while the hooks are
    /// planned, then executable and never written again. Never freed.
    pub(super) struct Arena(*mut u8);

    impl Arena {
        pub(super) fn near(base: usize, size: usize) -> Option<Arena> {
            crate::tls::near(base, size, SIZE).ok().map(Arena)
        }

        pub(super) fn address(&self) -> usize {
            self.0 as usize
        }

        pub(super) fn seal(self, code: &[u8]) -> Result<(), &'static str> {
            if code.len() > SIZE {
                return Err("the hooks' code does not fit its memory");
            }
            let mut old = 0;
            // SAFETY: `SIZE` writable bytes of our own, made executable once
            // filled.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), self.0, code.len());
                if VirtualProtect(self.0.cast(), SIZE, PAGE_EXECUTE_READ, &mut old) == 0 {
                    return Err("Windows would not make the hooks' code executable");
                }
                FlushInstructionCache(GetCurrentProcess(), self.0.cast(), SIZE);
            }
            Ok(())
        }
    }
}

/// `a:1,b:0.5` as pairs; a word without a value has an empty one.
fn pairs(spec: &str) -> Vec<(String, String)> {
    spec.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let (k, v) = s.split_once(':').unwrap_or((s, ""));
            (k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase())
        })
        .collect()
}

/// A share between `least` and 1.
fn share(key: &str, v: &str, least: f32) -> Result<f32, Refused> {
    v.parse::<f32>()
        .ok()
        .filter(|k| (least..=1.0).contains(k))
        .ok_or_else(|| Refused::Value(format!("{key}:{v}: expected {least} to 1")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hooks_own_switch_wins_over_the_group() {
        let hook = |class| Hook {
            name: "x",
            switch: "X",
            class,
            what: "",
            plan: |_, _| Ok(String::new()),
            live: None,
            report: None,
        };
        let ask = |class, own: Option<&str>, group: Option<&str>| {
            asked(&hook(class), &|n| {
                if n == "X" { own } else { group }.map(str::to_owned)
            })
        };
        assert_eq!(ask(Class::Parity, None, None), None);
        assert_eq!(
            ask(Class::Parity, None, Some("parity")).as_deref(),
            Some("1")
        );
        assert_eq!(ask(Class::Parity, Some("0"), Some("parity")), None);
        // A tier hook is never part of the group.
        assert_eq!(ask(Class::Tier, None, Some("parity")), None);
        assert_eq!(ask(Class::Tier, Some("a:1"), None).as_deref(), Some("a:1"));
        for off in ["", "0", "off", "No", "false"] {
            assert_eq!(ask(Class::Parity, Some(off), None), None, "{off:?}");
        }
    }

    #[test]
    fn every_hook_has_its_own_name_and_switch() {
        for (i, a) in HOOKS.iter().enumerate() {
            let kinds = ["HOOK_", "PATCH_", "FIX_", "LOG_"].map(|k| format!("VICTORY_{k}"));
            assert!(kinds.iter().any(|k| a.switch.starts_with(k)));
            assert!(!a.what.is_empty());
            for b in &HOOKS[i + 1..] {
                assert!(a.name != b.name && a.switch != b.switch);
            }
        }
    }

    #[test]
    fn values_parse() {
        let p = pairs(" gi:low , ai , Cars: 0.5,,");
        let want = [("gi", "low"), ("ai", ""), ("cars", "0.5")];
        assert_eq!(p.len(), 3);
        assert!(p.iter().zip(want).all(|(a, b)| (&*a.0, &*a.1) == b));
        assert_eq!(share("x", "0.5", 0.25), Ok(0.5));
        for bad in ["0.1", "1.5", "nan", "", "x"] {
            assert!(share("x", bad, 0.25).is_err(), "{bad}");
        }
    }

    #[test]
    fn another_image_gets_nothing() {
        let bytes = vec![0xCC; 0x1000];
        let image = Image::copy(0x1_4000_0000, &bytes);
        let every = |h: &Hook| Some(dry_run::value_for(h).to_owned());
        let (plan, outcomes) = plan(image, 0x1_3FFF_0000, &every);
        assert!(plan.edits.is_empty() && plan.arena.is_empty());
        assert!(outcomes.iter().all(|o| matches!(o, Outcome::Refused(_))));
    }
}
