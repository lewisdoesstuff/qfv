//! The title's busy-wait for a fence, replaced (`VICTORY_OPT_FENCE_WAIT`,
//! on unless `=0` / `off`; flips in-run with `VICTORY_AB`).
//!
//! Ported from ka1qux/clancy-larp (GPL-3.0), commit 0d66ded: the detour is
//! `apps/clancy/src/hooks.rs` (`fence_wait`, `fence_wait_detour`), the site
//! `crates/clancy-game/src/hooks.rs` (`FenceWait` of 1.0.2.1), the address
//! wait and wake `crates/clancy-gpu/src/fence.rs` (`wait_on_address`,
//! `wake_address`). Its guards are kept, every one; what is ours is how the
//! sleepers are woken under vk, where the card writes the fence word.
//!
//! **The site** (game_scarlett_master.exe 1.0.2.1, BLAKE3 `b99f876b…`;
//! the bytes below checked against the image): +0x4fb0ad0,
//! `wait(fence, expected, desc, mode)`, called by +0x4fb0a90 with
//! `desc = {context 0, compare +0x10a330}` from the command-allocator
//! recycle (+0x2474740; `vk/T3.3-RAGE-GRC-HLE-PLAN-2026-12-08.md` §3.2:
//! 1.17 ms a frame of spin). It reads the fence word at the address the
//! fence's slot 0x60 gives (`GetGPUVirtualAddress`: our fence's value, or
//! its slab slot under vk), compares it with a 56-bit wrap (+0x10a330 is
//! `sub rcx, rdx; bt rcx, 55; setae al; ret`) and, while it is short, loops
//! on `monitorx` / `mwaitx`, which this CPU does not run for the title:
//! each one is an exception emulated by victory-loader's `console_insn`. It
//! returns only when the value is reached (or through the title's own path
//! for a word of all ones, a removed device), and nothing reads its `rax`.
//!
//! **The detour**: the same compare on the word; reached at once, after 64
//! `pause` spins, or after `WaitOnAddress(word, seen, 8, 1 ms)` sleeps until
//! it is. Anything it does not know (a null fence or descriptor, a context,
//! another compare, a misaligned or null address, a word of all ones, a
//! phase of an A/B with it off) goes to the title's function as it was.
//!
//! **Wakes** ([`wake`], [`wake_sleepers`]): `WaitOnAddress` wakes on a
//! `WakeByAddressAll` of the word, else after its 1 ms. Every CPU store of
//! a title fence value wakes it: `fence::set` (D3D12) and
//! `FenceVk::cpu_signal` (vk). Under vk a queue `Signal` is the card's
//! store into the slab (`victory_vk::submit::signal_title_fence`, a compute
//! write then the timeline), which no CPU store follows: the submitter's
//! watcher, which waits on the timelines, calls [`wake_sleepers`] whenever a
//! queue's completed value moves (`victory_vk::submit::set_completed_hook`),
//! and that wakes every word a title thread sleeps on now ([`WAITING`]).
//! The 1 ms timeout stays as the floor for anything else.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The switch.
const NAME: &str = "VICTORY_OPT_FENCE_WAIT";

/// The build the site is for (its BLAKE3, hexadecimal).
pub const BUILD_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The title's fence wait and its default compare, by image offset.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    /// The wait.
    pub rva: usize,
    /// Its first whole instructions (what the detour's jump displaces):
    /// `push r15; push r14; push r13; push r12; push rsi; push rdi;
    /// push rbp; push rbx; sub rsp, 58h`.
    pub entry: &'static [u8],
    /// Offsets in `entry` of RIP-relative displacements (none).
    pub rip_relative: &'static [usize],
    /// The compare a default descriptor names.
    pub default_compare: usize,
}

/// 1.0.2.1's (clancy-larp's table, `FenceWait`).
pub const SITE_1_0_2_1: Site = Site {
    rva: 0x4fb_0ad0,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x58,
    ],
    rip_relative: &[],
    default_compare: 0x10_a330,
};

/// The site for the build of that hash, if there is one.
pub fn site(blake3_hex: &str) -> Option<Site> {
    blake3_hex
        .eq_ignore_ascii_case(BUILD_1_0_2_1)
        .then_some(SITE_1_0_2_1)
}

/// The switch at start: on unless `0` / `off`.
fn on_at_start() -> bool {
    std::env::var_os(NAME).is_none_or(|v| {
        let v = v.to_string_lossy();
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// Whether to install the detour: the switch is on, or an A/B flips it.
pub fn wanted() -> bool {
    on_at_start() || crate::ab::bit(NAME).is_some()
}

/// Whether the detour waits itself now (an A/B phase with it off: the
/// title's function as it was).
fn on_now() -> bool {
    static BIT: OnceLock<Option<u32>> = OnceLock::new();
    match *BIT.get_or_init(|| crate::ab::bit(NAME)) {
        Some(bit) => crate::ab::on(bit),
        None => true,
    }
}

/// The title's function as it was (the detour's copy of its entry).
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The default compare, as an absolute address.
static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
/// The detour is in place: the wakes are worth making.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Waits met at the first look, in the spins, after a wake, after a
/// timeout; timeouts with the value still short; calls given to the
/// title's function.
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static WAKE_HITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUT_HITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Puts the detour over the title's wait in the image at `base` of `size`
/// bytes, if `blake3_hex` is the build the site is for and the switch is
/// on; `detour` places it (victory-loader's, which compares `entry` with
/// the code first and leaves another build's alone).
pub fn install(
    blake3_hex: &str,
    base: usize,
    size: usize,
    detour: impl FnOnce(usize, &[u8], &[usize], usize, &'static AtomicUsize) -> Result<(), String>,
) {
    if !wanted() {
        tracing::info!("fence wait: the title's own ({NAME}=0)");
        return;
    }
    let Some(site) = site(blake3_hex) else {
        tracing::info!("fence wait: no site for this build, the title's own");
        return;
    };
    if site.rva + site.entry.len() > size || site.default_compare >= size {
        tracing::warn!("fence wait: the site lies outside the image, the title's own");
        return;
    }
    DEFAULT_COMPARE.store(base + site.default_compare, Ordering::Relaxed);
    match detour(
        base + site.rva,
        site.entry,
        site.rip_relative,
        fence_wait_detour as *const () as usize,
        &ORIGINAL,
    ) {
        Ok(()) => {
            INSTALLED.store(true, Ordering::Release);
            #[cfg(feature = "vk")]
            {
                victory_vk::submit::set_completed_hook(wake_sleepers);
                // Pump hold: a held title `Signal` someone sleeps on goes.
                victory_vk::submit_hold::set_title_sleep_words(sleep_words);
            }
            tracing::info!(
                "fence wait: the title's wait at +{:#x} sleeps on the fence word ({NAME}; from clancy-larp)",
                site.rva
            );
        }
        Err(error) => {
            tracing::warn!(%error, "fence wait: not installed, the title's own");
        }
    }
}

// ---- the sleepers and their wakes ------------------------------------------

/// Words title threads sleep on now (0: a free entry); more sleepers than
/// entries sleep all the same, on the 1 ms timeout.
static WAITING: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
/// Title threads in the sleeping loop now.
static SLEEPERS: AtomicU32 = AtomicU32::new(0);

/// A title thread sleeping on `addr`: counted, and its word listed for the
/// watcher's wakes, until dropped.
struct Sleeping(Option<usize>);

impl Sleeping {
    fn new(addr: usize) -> Self {
        SLEEPERS.fetch_add(1, Ordering::SeqCst);
        let entry = WAITING.iter().position(|w| {
            w.compare_exchange(0, addr, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
        });
        // A held pump (vk `submit_hold`) may carry this word's signal.
        #[cfg(feature = "vk")]
        victory_vk::pipe::nudge_hold();
        Sleeping(entry)
    }
}

impl Drop for Sleeping {
    fn drop(&mut self) {
        if let Some(i) = self.0 {
            WAITING[i].store(0, Ordering::Release);
        }
        SLEEPERS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A CPU store of a title fence value at `addr` was just made: the title
/// threads sleeping on it wake now (nothing without the detour or a
/// sleeper). The caller has stored the value already.
pub(crate) fn wake(addr: *const AtomicU64) {
    if !INSTALLED.load(Ordering::Relaxed) {
        return;
    }
    // The store before, the count after: a sleeper counted after this
    // look reads the value stored (it counts itself, then reads).
    std::sync::atomic::fence(Ordering::SeqCst);
    if SLEEPERS.load(Ordering::Relaxed) != 0 {
        // SAFETY: an address is only a key here; nothing is read through it.
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(addr.cast()) };
    }
}

/// The words title threads sleep on now (vk `submit_hold`'s look).
#[cfg(feature = "vk")]
fn sleep_words(f: &mut dyn FnMut(usize)) {
    if SLEEPERS.load(Ordering::SeqCst) == 0 {
        return;
    }
    for w in &WAITING {
        let addr = w.load(Ordering::Acquire);
        if addr != 0 {
            f(addr);
        }
    }
}

/// The card has moved a queue's completed value (the vk watcher): every
/// word a title thread sleeps on now is woken, to be read again.
#[cfg_attr(not(feature = "vk"), allow(dead_code))]
pub(crate) fn wake_sleepers() {
    if SLEEPERS.load(Ordering::SeqCst) == 0 {
        return;
    }
    for w in &WAITING {
        let addr = w.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: as in `wake`.
            unsafe {
                windows_sys::Win32::System::Threading::WakeByAddressAll(addr as *const c_void)
            };
        }
    }
}

// ---- the detour --------------------------------------------------------------

/// The descriptor the title passes: a context and a compare.
#[repr(C)]
struct FenceDesc {
    context: usize,
    compare: usize,
}

/// Whether `observed` has reached `expected`: the title's compare
/// (+0x10a330), bit 55 of the difference clear.
fn fence_reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

/// Says the counters: at the first of a kind, at each power of two from 64,
/// and every 4096.
fn say(hits: u64) {
    if hits == 1 || (hits >= 64 && hits.is_power_of_two()) || hits.is_multiple_of(4096) {
        tracing::info!(
            fast_hits = FAST_HITS.load(Ordering::Relaxed),
            spin_hits = SPIN_HITS.load(Ordering::Relaxed),
            wake_hits = WAKE_HITS.load(Ordering::Relaxed),
            timeout_hits = TIMEOUT_HITS.load(Ordering::Relaxed),
            timeouts = TIMEOUTS.load(Ordering::Relaxed),
            fallbacks = FALLBACKS.load(Ordering::Relaxed),
            "fence wait: counters"
        );
    }
}

type Wait = extern "system" fn(*const c_void, u64, *const FenceDesc, u8);

fn original(obj: *const c_void, expected: u64, desc: *const FenceDesc, mode: u8) {
    // SAFETY: the detour saved the original, with this signature, before
    // the title could call it.
    let original: Wait = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    original(obj, expected, desc, mode);
}

extern "system" fn fence_wait_detour(
    obj: *const c_void,
    expected: u64,
    desc: *const FenceDesc,
    mode: u8,
) {
    if !on_now() {
        return original(obj, expected, desc, mode);
    }
    let fallback = || {
        let n = FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            say(1);
        }
        original(obj, expected, desc, mode);
    };
    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: the title passes a live descriptor for the call.
    let d = unsafe { &*desc };
    if d.context != 0 || d.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return fallback();
    }
    type Address = extern "system" fn(*const c_void) -> u64;
    // SAFETY: the title's fence (ours) has its address method at 0x60, as
    // the title's own function calls it.
    let address: Address = unsafe {
        let vtable = *obj.cast::<*const usize>();
        std::mem::transmute(*vtable.add(0x60 / size_of::<usize>()))
    };
    let addr = address(obj) as usize;
    if addr == 0 || addr & 7 != 0 {
        return fallback();
    }
    // SAFETY: the fence keeps this aligned word for the call (the title
    // holds it while it waits).
    let value = unsafe { &*(addr as *const AtomicU64) };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if fence_reached(observed, expected) {
        FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..64 {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    let sleeping = Sleeping::new(addr);
    loop {
        // Again after counting this thread: a store before the count is
        // seen here, one after it wakes the word (or changes it under the
        // wait, which then returns at once).
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            drop(sleeping);
            return fallback();
        }
        if fence_reached(observed, expected) {
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // SAFETY: `addr` is an aligned live fence word, `observed` a local
        // of the same eight bytes.
        let woken = unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                addr as *const c_void,
                (&raw const observed).cast(),
                8,
                1,
            )
        } != 0;
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            drop(sleeping);
            return fallback();
        }
        if fence_reached(observed, expected) {
            let hits = if woken { &WAKE_HITS } else { &TIMEOUT_HITS };
            say(hits.fetch_add(1, Ordering::Relaxed) + 1);
            return;
        }
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_reached_at_and_past_the_one_waited_for() {
        assert!(fence_reached(5, 5));
        assert!(fence_reached(6, 5));
        assert!(!fence_reached(4, 5));
        assert!(!fence_reached(0, 1));
        assert!(fence_reached(1 << 54, 0));
        // Further ahead than 2^55 reads as behind (bit 55 of the difference).
        assert!(!fence_reached(1 << 55, 0));
    }

    #[test]
    fn the_compare_wraps_like_the_titles() {
        // Past the 64-bit wrap: reached.
        assert!(fence_reached(2, u64::MAX - 1));
        assert!(fence_reached(0, u64::MAX));
        // Just before it: still short.
        assert!(!fence_reached(u64::MAX - 1, 2));
        assert!(!fence_reached(u64::MAX, 0));
        // The title's +0x10a330: `sub rcx, rdx; bt rcx, 55; setae al`.
        let title = |a: u64, b: u64| (a.wrapping_sub(b) >> 55) & 1 == 0;
        for (a, b) in [
            (0, 0),
            (1, 0),
            (0, 1),
            (u64::MAX, 0),
            (0, u64::MAX),
            (1 << 55, 1),
            ((1 << 55) - 1, 0),
            (0x0080_0000_0000_0000, 0x0080_0000_0000_0001),
            (0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0 - 7),
        ] {
            assert_eq!(fence_reached(a, b), title(a, b), "{a:#x} {b:#x}");
        }
    }

    #[test]
    fn the_site_is_for_one_build_and_whole_instructions() {
        assert!(site(BUILD_1_0_2_1).is_some());
        assert!(site(&BUILD_1_0_2_1.to_ascii_uppercase()).is_some());
        assert!(site(&BUILD_1_0_2_1[..16]).is_none(), "the whole hash");
        assert!(site("").is_none());
        let s = SITE_1_0_2_1;
        // Eight pushes and `sub rsp, 58h`: 16 bytes, within the detour's 5-19.
        assert_eq!(s.entry.len(), 16);
        assert!(s.rip_relative.is_empty());
    }

    #[test]
    fn a_sleeper_lists_its_word_until_it_wakes() {
        let word = AtomicU64::new(0);
        let addr = (&raw const word) as usize;
        let listed = || WAITING.iter().any(|w| w.load(Ordering::Relaxed) == addr);
        assert!(!listed());
        {
            let s = Sleeping::new(addr);
            assert!(s.0.is_some());
            assert!(listed());
            assert!(SLEEPERS.load(Ordering::Relaxed) >= 1);
            // Waking with nobody asleep on the word is harmless.
            wake_sleepers();
        }
        assert!(!listed());
    }
}
