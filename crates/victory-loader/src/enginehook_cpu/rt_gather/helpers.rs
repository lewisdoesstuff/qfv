//! The walk's helper thread: looks at 64-record blocks ahead of the walk's
//! thread while the walk's thread commits them in the title's order.
//!
//! Ported from `SavageCore/EngineHook` v3.3.0
//! (`a0f91fcef682c720306c84bc52eaa7717309973a`, GPL-3.0-or-later).

use std::cell::UnsafeCell;
use std::os::windows::io::AsRawHandle;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use windows_sys::Win32::System::Threading::{
    SetThreadPriority, THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
};

use super::core::handover::{Board, From};
use super::core::head::Head;
use super::core::mem::Process;
use super::core::title::Elsewhere;
use super::core::walk::{Looks, look_block_while};
use super::core::world::World;
use super::{Asked, BLOCK, Places};

/// One helper thread (EngineHook measured 1 helper as optimal).
pub(super) const HELPERS: usize = 1;
/// Fewest logical processors with which a walk takes the helper.
/// On 6c/12t CPUs (like Ryzen 5 5600X) the title + QFV already saturate 12
/// threads, so a NORMAL-priority helper gets preempted and drops blocks; gate
/// the helper on >= 16 logical processors (overridable via
/// `VICTORY_EH_RT_GATHER_HELPER=1|0`).
pub(super) const PROCESSORS: usize = 16;
/// Concurrent walks that can hold a desk at the same time.
const DESKS: usize = 2;
/// Blocks a board holds: scenes of up to `ROOM * BLOCK` records take the helper.
const ROOM: usize = 256;
/// How long close waits for a helper inside a look before logging and giving up.
const PATIENCE: Duration = Duration::from_secs(2);

/// What a walk gets of the helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Help {
    Nothing,
    Whole,
}

static TAKEN: AtomicBool = AtomicBool::new(false);
static REST: AtomicI32 = AtomicI32::new(THREAD_PRIORITY_NORMAL);

pub(super) fn take(taken: bool) {
    TAKEN.store(taken, Ordering::Relaxed);
}

pub(super) fn taken() -> Help {
    if TAKEN.load(Ordering::Relaxed) {
        Help::Whole
    } else {
        Help::Nothing
    }
}

#[derive(Clone, Copy)]
struct Job {
    scene: u64,
    world: World,
    head: Head,
    end: u32,
    mxcsr: u32,
    kind: u32,
}

struct Desk {
    held: AtomicBool,
    board: Board<Looks>,
    job: UnsafeCell<Option<Job>>,
}

// SAFETY: the job is written by the walk that holds the desk while its board
// is closed and no helper is inside; helpers read it only inside.
unsafe impl Sync for Desk {}

static DESK: OnceLock<[Desk; DESKS]> = OnceLock::new();
static CREW: OnceLock<Vec<JoinHandle<()>>> = OnceLock::new();

fn mxcsr() -> u32 {
    let mut value = 0u32;
    // SAFETY: stores MXCSR into the local variable.
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut value, options(nostack, preserves_flags))
    };
    value
}

fn set_mxcsr(value: u32) {
    // SAFETY: restores MXCSR previously read from the walk thread.
    unsafe {
        std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const value, options(nostack, preserves_flags, readonly))
    };
}

fn desks() -> &'static [Desk; DESKS] {
    DESK.get_or_init(|| {
        std::array::from_fn(|_| Desk {
            held: AtomicBool::new(false),
            board: Board::new(ROOM, HELPERS, Looks::default),
            job: UnsafeCell::new(None),
        })
    })
}

fn crew(places: &'static Places) -> &'static [JoinHandle<()>] {
    CREW.get_or_init(|| {
        let desks = desks();
        let mut started = Vec::with_capacity(HELPERS);
        for me in 0..HELPERS {
            match std::thread::Builder::new()
                .name(format!("rt-gather-helper-{me}"))
                .spawn(move || run(me, desks, places))
            {
                Ok(made) => started.push(made),
                Err(error) => {
                    tracing::warn!(helper = me, %error, "enginehook_cpu rt_gather: helper thread spawn failed; running single-threaded");
                    TAKEN.store(false, Ordering::Relaxed);
                    return Vec::new();
                }
            }
        }
        started
    })
}

fn run(me: usize, desks: &'static [Desk; DESKS], places: &'static Places) -> ! {
    // SAFETY: a helper reads title memory only inside a walk, where the
    // walk's thread reads the same.
    let m = unsafe { Process::new() };
    let asked = Asked(places);
    loop {
        let mut looked = 0;
        for desk in desks {
            if !desk.board.enter(me) {
                continue;
            }
            // SAFETY: inside the walk; job is immutable until this helper leaves.
            if let Some(job) = unsafe { *desk.job.get() } {
                set_mxcsr(job.mxcsr);
                let title = Elsewhere::new(&asked, job.kind);
                looked += desk.board.help(|k, rows, hold| {
                    rows.clear();
                    rows.afar = true;
                    let from = k as u32 * BLOCK;
                    look_block_while(
                        &m,
                        &title,
                        &job.world,
                        &job.head,
                        job.scene,
                        from,
                        job.end.min(from + BLOCK),
                        rows,
                        || hold.on(),
                    );
                });
            }
            desk.board.leave(me);
        }
        if looked == 0 {
            std::thread::park();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Without {
    MoreBlocksThanTheBoard,
    OneBlock,
}

pub(super) struct Helped {
    places: &'static Places,
    desk: &'static Desk,
    blocks: usize,
    own: u64,
    dropped: u64,
    here: [u64; ROOM / 64],
}

pub(super) fn fits(blocks: usize) -> Result<(), Without> {
    match blocks {
        0 | 1 => Err(Without::OneBlock),
        2..=ROOM => Ok(()),
        _ => Err(Without::MoreBlocksThanTheBoard),
    }
}

pub(super) fn open(
    places: &'static Places,
    scene: u64,
    world: World,
    head: Head,
    end: u32,
    help: Help,
) -> Option<Helped> {
    if help == Help::Nothing {
        return None;
    }
    let blocks = end.div_ceil(BLOCK) as usize;
    if fits(blocks).is_err() {
        return None;
    }
    let Some(kind) = places.thread_kind() else {
        tracing::warn!(
            scene = format_args!("{scene:#x}"),
            "enginehook_cpu rt_gather: walk thread has no title TLS; running without helper"
        );
        return None;
    };
    let crew = crew(places);
    if crew.is_empty() {
        return None;
    }
    if let Some(dead) = crew.iter().position(JoinHandle::is_finished) {
        tracing::error!(
            helper = dead,
            "enginehook_cpu rt_gather: helper thread exited; disabling helper"
        );
        TAKEN.store(false, Ordering::Relaxed);
        return None;
    }
    let desk = desks().iter().find(|desk| {
        desk.held
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    })?;
    // SAFETY: desk is ours and board is closed: no helper is inside.
    unsafe {
        *desk.job.get() = Some(Job {
            scene,
            world,
            head,
            end,
            mxcsr: mxcsr(),
            kind,
        });
    }
    desk.board.open(blocks);
    for helper in crew {
        helper.thread().unpark();
    }
    Some(Helped {
        places,
        desk,
        blocks,
        own: 0,
        dropped: 0,
        here: [0; ROOM / 64],
    })
}

fn lift(helper: &JoinHandle<()>, up: bool) {
    let to = if up {
        THREAD_PRIORITY_TIME_CRITICAL
    } else {
        REST.load(Ordering::Relaxed)
    };
    // SAFETY: live handle of our own helper thread.
    unsafe { SetThreadPriority(helper.as_raw_handle(), to) };
}

impl Helped {
    pub(super) fn fetch<'a>(
        &mut self,
        k: usize,
        own: &'a mut Looks,
        mut look: impl FnMut(usize, &mut Looks),
    ) -> &'a Looks {
        let mut looked = 0;
        let here = &mut self.here;
        let desk: &'static Desk = self.desk;
        let (rows, from) = desk.board.fetch(k, own, |k, rows| {
            looked += 1;
            here[k / 64] |= 1 << (k % 64);
            look(k, rows);
        });
        self.own += looked;
        self.dropped += u64::from(from == From::Own);
        rows
    }

    pub(super) fn close(self, _late: [u32; 4]) {
        let crew = crew(self.places);
        if let Err((helper, _)) = self
            .desk
            .board
            .close_within(PATIENCE, |helper, up| lift(&crew[helper], up))
        {
            tracing::error!(
                helper,
                blocks = self.blocks,
                waited_ms = PATIENCE.as_millis() as u64,
                "enginehook_cpu rt_gather: helper did not leave within patience; disabling helper"
            );
            TAKEN.store(false, Ordering::Relaxed);
        }
        self.desk.held.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_rejects_one_block_and_oversized_boards() {
        assert_eq!(
            [0, 1, 2, ROOM, ROOM + 1].map(fits),
            [
                Err(Without::OneBlock),
                Err(Without::OneBlock),
                Ok(()),
                Ok(()),
                Err(Without::MoreBlocksThanTheBoard),
            ]
        );
    }

    #[test]
    fn helper_priority_lifts_and_restores() {
        use windows_sys::Win32::System::Threading::GetThreadPriority;
        let (send, wait) = std::sync::mpsc::channel::<()>();
        let helper = std::thread::spawn(move || wait.recv().unwrap_or(()));
        // SAFETY: live handle of the thread just spawned.
        let of = |h: &JoinHandle<()>| unsafe { GetThreadPriority(h.as_raw_handle()) };
        lift(&helper, true);
        assert_eq!(of(&helper), THREAD_PRIORITY_TIME_CRITICAL);
        lift(&helper, false);
        assert_eq!(of(&helper), THREAD_PRIORITY_NORMAL);
        drop(send);
        helper.join().unwrap();
    }
}
