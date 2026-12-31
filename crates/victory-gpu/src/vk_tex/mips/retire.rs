//! What is left of a released handle, let go off the title's thread
//! (`vk-mips-retire`).
//!
//! The title releases handles on the thread that coordinates its render jobs,
//! after those are done: what that thread does then is frame time. Two things
//! must be true when [`release`] returns, and are done before it does, on the
//! title's thread: the handle's texture is out of the table ([`unlist`]) and
//! no descriptor slot names it (`vkdesc::forget_key`, or `forget_key_to`,
//! which hands the slots to the successor). The next descriptor sync, and any
//! list recorded after, can then find neither.
//!
//! The rest only gives things back, and nothing waits for it:
//!
//! - the views of handles released `handle_views::KEEP_FRAMES` ago leave the
//!   view table (`descriptor::handle_gone`: a write lock and tree walks).
//!   Late is safe, early is not, and here it is only ever later;
//! - the record is dropped: its images go to the dead queue when no list and
//!   no store holds them, its read memory to the pool;
//! - the dead queue's drain is woken.
//!
//! **Locks.** The queue's is a leaf: held to push or to take the queue, never
//! across a drop or a call. The helper holds nothing when it calls out, as the
//! title's thread did not, so it takes the same locks in the same order. It
//! runs at the locks' ceiling, as the table's lock is one the recording
//! threads want.

use super::*;

/// `VICTORY_VK_MIPS_ASYNC_RETIRE` (on; `=0`: all of it on the title's thread,
/// as before).
fn on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_ASYNC_RETIRE", on)
}

/// `VICTORY_VK_MIPS_ASYNC_LOADED_RETIRE` (on; `=0`: loaded handles retire
/// synchronously on the caller's thread, as before).
fn async_loaded() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_ASYNC_LOADED_RETIRE", on)
}

/// Records waiting to be let go past which the title's thread does its own.
const FULL: usize = 8192;
/// How long the helper lets a burst of releases gather: the title's thread
/// wakes it for the first of them only.
const GATHER: Duration = Duration::from_millis(4);

#[derive(Default)]
struct Queue {
    gone: Vec<(u64, Record)>,
    /// The helper waits to be woken.
    asleep: bool,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    gone: Vec::new(),
    asleep: false,
});
static WAKE: Condvar = Condvar::new();
/// The helper runs (tests that start none let go in place).
static RUNS: AtomicBool = AtomicBool::new(false);

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the helper once.
pub(super) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let started = std::thread::Builder::new()
            .name("vk-mips-retire".into())
            .spawn(run);
        RUNS.store(started.is_ok(), Relaxed);
    });
}

fn run() {
    let mut gone = Vec::new();
    loop {
        victory_mem::ceiling::helper(0);
        {
            let mut q = queue();
            while q.gone.is_empty() {
                q.asleep = true;
                q = WAKE.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.asleep = false;
        }
        std::thread::sleep(GATHER);
        #[cfg(test)]
        while HOLD.load(Relaxed) {
            std::thread::sleep(GATHER);
        }
        // (The two vectors take turns, each with its room.)
        std::mem::swap(&mut gone, &mut queue().gone);
        let _t = timed(Spot::retire);
        for (handle, r) in gone.drain(..) {
            let_go_now(handle, r);
        }
        super::super::global().drain_dead();
    }
}

/// Holds the helper before it takes the queue.
#[cfg(test)]
pub(super) static HOLD: AtomicBool = AtomicBool::new(false);

/// How many records wait.
#[cfg(test)]
pub(super) fn waiting() -> usize {
    queue().gone.len()
}

fn let_go_now(handle: u64, r: Record) {
    crate::descriptor::handle_gone(handle);
    drop(r);
}

/// The record `r` of `handle` is let go, `handle` being in no table and in no
/// slot any more. Loaded handles also queue here when
/// `VICTORY_VK_MIPS_ASYNC_LOADED_RETIRE` is on: `free()` removed the handle
/// from `Mips::entries` and set `vk.host_decommitted`, and `unlist()` removed
/// it from `table` (including `pending` and `held`), so neither future nor
/// in-flight visits can read `Loading::memory`. `descriptor::handle_gone` is
/// purely host-side view table cleanup, and `drop(r)` never dereferences
/// `Loading::memory`.
pub(super) fn retire(handle: u64, r: Record) {
    let loaded = r.loaded.is_some();
    if (!loaded || async_loaded()) && RUNS.load(Relaxed) && on() {
        let mut q = queue();
        if q.gone.len() < FULL {
            q.gone.push((handle, r));
            let wake = std::mem::take(&mut q.asleep);
            drop(q);
            if wake {
                WAKE.notify_one();
            }
            return;
        }
    }
    let_go_now(handle, r);
    super::super::global().drain_dead();
}

#[cfg(test)]
mod tests {
    use super::super::tests::{done, fake_image, mip_range};
    use super::*;

    /// A handle of texinfo `texinfo` that shows a stand-in image, and that
    /// image (watched only).
    fn shown(texinfo: usize) -> (u64, std::sync::Weak<TexImage>) {
        let h = hand_out(&mip_range(texinfo, 2, 0));
        let image = fake_image(2);
        let watched = Arc::downgrade(&image);
        finish(h, Some((image, true)), done(2), None);
        (h, watched)
    }

    /// When `release` returns, whatever the helper does, the handle is in no
    /// table and its record is gone; what it held goes later, all of it. Four
    /// threads release while others look the handles up; the helper is held
    /// for the first half.
    #[test]
    fn serial_a_released_handle_is_gone_before_the_helper_runs() {
        // In a process of its own: the other tests let go in place.
        if !crate::test_child::is_child() {
            let on = [("VICTORY_VK_MIPS_ASYNC_RETIRE", "1")];
            return crate::test_child::run_self_in_child(&on, "the helper stays, once started");
        }
        start();
        HOLD.store(true, Relaxed);
        const EACH: usize = 200;
        let round = |base: usize| -> Vec<std::sync::Weak<TexImage>> {
            let live: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            let over = AtomicBool::new(false);
            std::thread::scope(|s| {
                for _ in 0..2 {
                    s.spawn(|| {
                        while !over.load(Relaxed) {
                            let h = live.lock().unwrap().last().copied();
                            // (Either answer is right here: it must not hang
                            // or find half a texture.)
                            if let Some(t) = h.and_then(texture) {
                                assert_eq!(t.key(), TexKey::Handle(h.unwrap()));
                            }
                        }
                    });
                }
                let threads: Vec<_> = (0..4)
                    .map(|k| {
                        let live = &live;
                        s.spawn(move || {
                            let mut images = Vec::new();
                            for i in 0..EACH {
                                let (h, image) = shown(base + k * EACH + i);
                                live.lock().unwrap().push(h);
                                assert!(texture(h).is_some());
                                release(h);
                                let key = TexKey::Handle(h);
                                assert!(super::super::super::global().lookup(&key).is_none());
                                assert!(texture(h).is_none(), "no use finds it");
                                assert!(with_mips_ref(|m| record_ref(m, h).is_err()));
                                images.push(image);
                            }
                            images
                        })
                    })
                    .collect();
                let images = threads
                    .into_iter()
                    .flat_map(|t| t.join().expect("a releasing thread"))
                    .collect();
                over.store(true, Relaxed);
                images
            })
        };
        let first = round(0x7e71_0000);
        assert!(waiting() >= 4 * EACH, "held: {} wait", waiting());
        assert!(
            first.iter().all(|i| i.strong_count() > 0),
            "a held record keeps its image"
        );
        HOLD.store(false, Relaxed);
        let second = round(0x7e72_0000);
        let start = Instant::now();
        while first.iter().chain(&second).any(|i| i.strong_count() != 0) {
            assert!(start.elapsed().as_secs() < 5, "{} wait", waiting());
            std::thread::sleep(GATHER);
        }
    }

    /// A loaded handle released with `VICTORY_VK_MIPS_ASYNC_LOADED_RETIRE=1`
    /// marks `host_decommitted`, leaves `table` and `Mips::entries` before
    /// `field_names` returns, queues onto `vk-mips-retire`, and drops its
    /// image once the helper runs.
    #[test]
    fn serial_a_released_loaded_handle_retires_async() {
        if !crate::test_child::is_child() {
            let on = [
                ("VICTORY_VK_MIPS_ASYNC_RETIRE", "1"),
                ("VICTORY_VK_MIPS_ASYNC_LOADED_RETIRE", "1"),
            ];
            return crate::test_child::run_self_in_child(&on, "the helper stays, once started");
        }
        start();
        HOLD.store(true, Relaxed);
        let image = fake_image(2);
        let watched = Arc::downgrade(&image);
        let (h, vk) = with_mips(|m| {
            let rec = Record {
                range: mip_range(0x7e73_0000, 2, 0),
                key: [0; 14],
                shape: None,
                shown: Some(Shown {
                    first: 0,
                    image: image.clone(),
                    name: None,
                    whole: true,
                }),
                vk: None,
                target: 0,
                changes: VecDeque::new(),
                next_change: 0,
                ready: VecDeque::new(),
                busy: false,
                begun: false,
                cpu_image: None,
                loaded: Some(Box::new(Loading {
                    field: true,
                    told: true,
                    objects: 0,
                    memory: 0,
                    size: 0,
                    row_prefix: None,
                })),
                successor: 0,
                predecessor: 0,
            };
            let h = insert(m, rec);
            let vk = handle_texture(TexKey::Handle(h), image);
            super::super::super::global().handle_insert(TexKey::Handle(h), &vk);
            if let Ok(r) = record(m, h) {
                r.vk = Some(vk.clone());
            }
            (h, vk)
        });
        assert!(texture(h).is_some());
        assert!(
            !vk.host_decommitted
                .load(std::sync::atomic::Ordering::Acquire)
        );
        field_names(h, false);
        assert!(
            vk.host_decommitted
                .load(std::sync::atomic::Ordering::Acquire),
            "loaded handle must mark host_decommitted before retire queues"
        );
        drop(vk);
        assert!(
            super::super::super::global()
                .lookup(&TexKey::Handle(h))
                .is_none()
        );
        assert!(with_mips_ref(|m| record_ref(m, h).is_err()));
        assert!(
            waiting() >= 1,
            "loaded handle should queue on vk-mips-retire"
        );
        assert!(watched.strong_count() > 0, "held record keeps its image");
        HOLD.store(false, Relaxed);
        let start = Instant::now();
        while watched.strong_count() != 0 {
            assert!(start.elapsed().as_secs() < 5, "{} wait", waiting());
            std::thread::sleep(GATHER);
        }
    }
}
