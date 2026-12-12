//! Wave 28B (`VICTORY_VK_W28B_REL_OPT`, default on; `=0` is the 56285f954
//! path exactly): serial CPU on the submitting thread's release
//! (`MemRelease::before_opts`) and in `begin_submission`, run 2136's
//! `sub_phases` (arm 477 ms, drain 413, hash 494, prep 363 a 10 s).
//!
//! Every cut gives the same answer as the path it replaces (the same
//! protections set, the same bytes pushed, the same textures dirtied); only
//! when and on which thread the work runs, and how it finds its data, change:
//!
//! - **Arm off the submitting thread** (`Engine::arm_split` +
//!   `Engine::arm_protect`, run by victory-vk's `mem::arm_async`): the
//!   re-arm's `VirtualProtect`s (run 2136: `vp_ms` 222 a 10 s, 54,676 calls)
//!   run on a helper thread while the submitting thread takes the binds and
//!   builds the copy plan, which read no title byte; the release waits for
//!   them before it reads any (the module rule of `release.rs`: guards
//!   before bytes). A submission with newly backed pages (whose protect
//!   shards `arm` holds across the table step and the protect) arms inline
//!   as before.
//! - **The hash, fills and copies without waiting for late helpers**
//!   (victory-vk `mem::claim_pool`): the release's fork-joins hand out
//!   their shares by a counter to the caller and the helpers that are
//!   running, and wait only for shares under way, not for every worker to
//!   wake (run 2136: the hash's wall 494 ms a 10 s for ~600 ms of hashing
//!   CPU in all). Every share runs once; the bytes hashed and copied are the
//!   same.
//! - **The arm's table step and the judge once a page**
//!   (`GuardTable::after_push`, `GuardTable::judge_prehashed_opt`): the
//!   pushed runs come sorted by page; one map look-up serves the runs of a
//!   page that come together (each run is still handled on its own, in
//!   order).
//! - **The drain's texture look-up only where a texture lies**
//!   (`WriteLog::drain`, `TextureIndex::any_at`): a class B page's written
//!   bytes are listed at each of its aliases only when some watched texture
//!   touches that alias's 64 KiB region. A range in a region no texture
//!   touches finds nothing in the look-up, and no texture's part changes by
//!   leaving it out (an extent that reached into the region would touch it),
//!   so the dirty textures are the same.
//! - **The section pages' bytes by section** (victory-hle `XPageBytes`): the
//!   committed check and its lock once per section and run of pages, not per
//!   page.
//!
//! Lap-flippable throughout: each release, drain, arm, judge and bytes call
//! reads the switch once. The only state a cut keeps is the texture index's
//! region bits, which both sides keep up to date (with the buckets, under
//! the index's lock), and the two helper pools (idle when off).
//!
//! The switch flips at run time ([`set_on`]; the bench A/B by lap sets it,
//! `victory-gpu/src/ab.rs`). Counters are kept apart by the side that ran
//! ([`report`]).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// 0: the environment decides; 1: off; 2: on.
static SET: AtomicU8 = AtomicU8::new(0);

fn env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W28B_REL_OPT").map_or(true, |v| v.trim() != "0"))
}

/// Whether Wave 28B is on now.
#[inline]
pub fn on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => env_on(),
    }
}

/// Sets [`on`] (the backend's in-run A/B).
pub fn set_on(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

/// Counters, `[off, on]` by the side in force (`C_*` indices).
pub static C: [[AtomicU64; C_N]; 2] = [const { [const { AtomicU64::new(0) }; C_N] }; 2];
/// Releases (`before_opts` calls).
pub const C_RELEASES: usize = 0;
/// Arms whose protect ran on the helper.
pub const C_ARM_ASYNC: usize = 1;
/// Arms run inline (switch off, newly backed pages, or no helper).
pub const C_ARM_INLINE: usize = 2;
/// ns in the arm's table step (`after_push`), either path.
pub const C_ARM_TABLE_NS: usize = 3;
/// ns of `VirtualProtect`s (the protector), either path and thread.
pub const C_ARM_VP_NS: usize = 4;
/// ns the submitting thread waited for the helper's protect.
pub const C_ARM_WAIT_NS: usize = 5;
/// Arm page ops.
pub const C_ARM_OPS: usize = 6;
/// OS protection calls the arm's protects made.
pub const C_ARM_OS: usize = 7;
/// ns of the drain's sort, group, backing and merge.
pub const C_DRAIN_SORT_NS: usize = 8;
/// ns of the drain's texture look-up.
pub const C_DRAIN_TEX_NS: usize = 9;
/// Alias ranges the drain listed for the texture look-up.
pub const C_TEX_KEPT: usize = 10;
/// Alias ranges left out (no texture in their region).
pub const C_TEX_SKIPPED: usize = 11;
/// ns of the release's copy plan (`prep`).
pub const C_PREP_NS: usize = 12;
/// ns of the release's parallel hash.
pub const C_HASH_NS: usize = 13;
/// ns of `with_page_bytes` outside the hash, judge and copy.
pub const C_WPB_NS: usize = 14;
/// Pushed runs whose page entry the table step reused from the run before.
pub const C_TABLE_REUSED: usize = 15;
/// ns of the whole release before the submission (`before_opts`).
pub const C_BEFORE_NS: usize = 16;
pub const C_N: usize = 17;

#[inline]
pub fn side(on: bool) -> usize {
    usize::from(on)
}

/// Adds `n` to counter `i` of side `on`.
#[inline]
pub fn add(on: bool, i: usize, n: u64) {
    if n != 0 {
        C[side(on)][i].fetch_add(n, Relaxed);
    }
}

/// Adds the ns since `t` to counter `i` of side `on`.
#[inline]
pub fn add_since(on: bool, i: usize, t: std::time::Instant) {
    add(on, i, t.elapsed().as_nanos() as u64);
}

fn take() -> [[u64; C_N]; 2] {
    std::array::from_fn(|s| std::array::from_fn(|i| C[s][i].swap(0, Relaxed)))
}

/// The counters since the last call, as one line's body (the release's 10 s
/// report, `vk w28b rel (10 s)`): per side that ran, the release's parts in
/// ms and the mechanism counts.
pub fn report() -> String {
    let c = take();
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut out = format!("on={}", u8::from(on()));
    for (s, name) in [(0usize, "off"), (1, "on")] {
        let k = &c[s];
        if k[C_RELEASES] == 0 && k[C_ARM_ASYNC] + k[C_ARM_INLINE] == 0 {
            continue;
        }
        out.push_str(&format!(
            " {name}[rel={} before_ms={:.0} arm[async={} inline={} ops={} os={} table_ms={:.0} vp_ms={:.0} wait_ms={:.0} reused={}] \
             drain[sort_ms={:.0} tex_ms={:.0} tex_kept={} tex_skipped={}] prep_ms={:.0} hash_ms={:.0} wpb_ms={:.0}]",
            k[C_RELEASES],
            ms(k[C_BEFORE_NS]),
            k[C_ARM_ASYNC],
            k[C_ARM_INLINE],
            k[C_ARM_OPS],
            k[C_ARM_OS],
            ms(k[C_ARM_TABLE_NS]),
            ms(k[C_ARM_VP_NS]),
            ms(k[C_ARM_WAIT_NS]),
            k[C_TABLE_REUSED],
            ms(k[C_DRAIN_SORT_NS]),
            ms(k[C_DRAIN_TEX_NS]),
            k[C_TEX_KEPT],
            k[C_TEX_SKIPPED],
            ms(k[C_PREP_NS]),
            ms(k[C_HASH_NS]),
            ms(k[C_WPB_NS]),
        ));
    }
    out
}
