//! Our walk in the title's place: a block of records is looked at (by this
//! thread or by the helper) and at once committed here, in the title's order.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::core::commit::Walk;
use super::core::head::head;
use super::core::mem::Process;
use super::core::walk::{Looks, end, look, look_block, records};
use super::hand::Hand;
use super::helpers::Help;
use super::{Asked, BLOCK, PLACES, Places, WALK, helpers, kept};

thread_local! {
    /// This thread's looks, kept between walks.
    static LOOKS: RefCell<Looks> = RefCell::new(Looks::default());
}

type WalkFn = extern "system" fn(usize);

fn ab_enabled() -> bool {
    static AB: OnceLock<bool> = OnceLock::new();
    *AB.get_or_init(|| std::env::var_os("VICTORY_EH_RT_GATHER_AB").is_some_and(|v| v == "1"))
}

fn origin() -> Instant {
    static T0: OnceLock<Instant> = OnceLock::new();
    *T0.get_or_init(Instant::now)
}

static OUR_WALKS: AtomicU64 = AtomicU64::new(0);
static OUR_NS: AtomicU64 = AtomicU64::new(0);
static ORIG_WALKS: AtomicU64 = AtomicU64::new(0);
static ORIG_NS: AtomicU64 = AtomicU64::new(0);
static LAST_LOG_SEC: AtomicU64 = AtomicU64::new(0);

/// In place of the title's walk of the scene at `scene`. The title's walk
/// returns nothing.
pub(super) extern "system" fn walk(scene: usize, _: usize, _: usize, _: usize) -> usize {
    let Some(places) = PLACES.get() else {
        tracing::error!(
            scene = format_args!("{scene:#x}"),
            "enginehook_cpu rt_gather: walk called before install"
        );
        return 0;
    };
    let ab = ab_enabled();
    let elapsed_s = origin().elapsed().as_secs();
    let use_orig = ab && ((elapsed_s / 10) & 1) == 1;
    let t = Instant::now();
    if use_orig {
        // SAFETY: `WALK` holds the verified original `0x3261fd0` target.
        let orig: WalkFn = unsafe { kept(&WALK) };
        orig(scene);
        ORIG_WALKS.fetch_add(1, Ordering::Relaxed);
        ORIG_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    } else {
        run(places, scene, helpers::taken());
        OUR_WALKS.fetch_add(1, Ordering::Relaxed);
        OUR_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let last = LAST_LOG_SEC.load(Ordering::Relaxed);
    if elapsed_s >= last + 10
        && LAST_LOG_SEC
            .compare_exchange(last, elapsed_s, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        let ow = OUR_WALKS.swap(0, Ordering::Relaxed);
        let ons = OUR_NS.swap(0, Ordering::Relaxed);
        let tw = ORIG_WALKS.swap(0, Ordering::Relaxed);
        let tns = ORIG_NS.swap(0, Ordering::Relaxed);
        if ow > 0 || tw > 0 {
            let our_us = if ow > 0 {
                ons as f64 / (ow as f64 * 1000.0)
            } else {
                0.0
            };
            let orig_us = if tw > 0 {
                tns as f64 / (tw as f64 * 1000.0)
            } else {
                0.0
            };
            tracing::info!(
                our_walks = ow,
                our_avg_us = format_args!("{our_us:.1}"),
                orig_walks = tw,
                orig_avg_us = format_args!("{orig_us:.1}"),
                "enginehook_cpu rt_gather: 10s timing"
            );
        }
    }
    0
}

fn run(places: &'static Places, scene: usize, help: Help) {
    // SAFETY: the walk reads and writes what the title's walk does, on the
    // thread that was about to run it.
    let (m, mut hand) = unsafe { (Process::new(), Hand::new(places)) };
    let s = scene as u64;
    LOOKS.with_borrow_mut(|looks| {
        let (world, asked) = (places.world(&m), Asked(places));
        let seen = head(&m, &asked, &world, s);
        let again = |hand: &Hand, record: u64, fresh: &mut Looks| {
            look(hand, &asked, &world, &seen, s, record, fresh)
        };
        let size = records(&m, s);
        // With a helper the walk's end is found first, and only the blocks
        // before it are handed out.
        let last = if help == Help::Nothing {
            size
        } else {
            end(&m, s, size)
        };
        let mut helper = helpers::open(places, s, world, seen, last, help);
        let mut walk = Walk::begin(&mut hand, &world, s);
        let mut from = 0;
        loop {
            let (k, to) = ((from / BLOCK) as usize, last.min(from + BLOCK));
            let (rows, on): (&Looks, bool) = match &mut helper {
                Some(helper) => {
                    let rows = helper.fetch(k, looks, |k, rows| {
                        rows.clear();
                        let from = k as u32 * BLOCK;
                        look_block(
                            &m,
                            &asked,
                            &world,
                            &seen,
                            s,
                            from,
                            last.min(from + BLOCK),
                            rows,
                        );
                    });
                    (rows, true)
                }
                None => {
                    looks.clear();
                    let on = look_block(&m, &asked, &world, &seen, s, from, to, looks);
                    (&*looks, on)
                }
            };
            walk.block(&mut hand, &asked, &world, s, rows, again);
            if !on || to >= last {
                break;
            }
            from = to;
        }
        if let Some(helper) = helper {
            helper.close(walk.late);
        }
        Walk::end(&mut hand, &world, s);
    });
}
