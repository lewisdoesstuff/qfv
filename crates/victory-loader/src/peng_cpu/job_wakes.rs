//! Chained worker waking (PengVIn 0.3.1 / Bedrock `420813ba`, GPL-3.0-or-later):
//!
//! The title's four job worker groups wake all workers demanded by a weight
//! sum via individual `SetEvent` calls (~60,000 wakes/s in the city). This
//! wakes at most `VICTORY_PENG_WAKES_MAX` (default `2`) workers per call; each
//! worker that picks up a job wakes the next batch while demand remains.

use std::mem::offset_of;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicUsize};

use windows_sys::Win32::System::Threading::SetEvent;

pub const WAKE_FOR_RVA: usize = 0x4da_4200;
pub const WAKE_FOR_BYTES: [u8; 17] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x83, 0xc6, 0x0f, 0xc1, 0xee,
    0x04,
];

pub const TAKE_RVA: usize = 0x4d9_d9f0;
pub const TAKE_BYTES: [u8; 14] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x63, 0x79, 0x18, 0x48, 0x85, 0xff,
];

#[repr(C)]
struct Worker {
    thread: usize,
    group: usize,
    busy: AtomicU32,
    _pad: u32,
    event: AtomicUsize,
    index: u32,
    _rest: [u32; 7],
}

const TURNS: usize = 0x800;

#[repr(C)]
struct Queue {
    put: AtomicU32,
    taken: AtomicU32,
    turns: [AtomicU32; TURNS],
    jobs: [AtomicUsize; TURNS],
}

#[repr(C)]
struct Group {
    workers: AtomicPtr<Worker>,
    queues: AtomicPtr<Queue>,
    id: u32,
    count: AtomicU32,
    last: AtomicI32,
    weight: AtomicI32,
    running: AtomicU32,
    _pad: u32,
    helper: AtomicPtr<Group>,
    helped: AtomicPtr<Group>,
    _rest: usize,
}

const _: () = {
    assert!(
        size_of::<Worker>() == 0x40
            && offset_of!(Worker, busy) == 0x10
            && offset_of!(Worker, event) == 0x18
    );
    assert!(
        size_of::<Queue>() == 0x6008
            && offset_of!(Queue, turns) == 8
            && offset_of!(Queue, jobs) == 0x2008
    );
    assert!(
        size_of::<Group>() == 0x40
            && offset_of!(Group, count) == 0x14
            && offset_of!(Group, last) == 0x18
    );
    assert!(offset_of!(Group, weight) == 0x1c && offset_of!(Group, helper) == 0x28);
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Limits {
    at_once: i32,
    awake: i32,
}

fn default_workers_max() -> i32 {
    let lps = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(16);
    // On <=12 logical processors (e.g. 6c/12t), capping each title job group to 6
    // concurrently awake workers avoids 14-worker kernel/scheduler oversubscription
    // against the 5 render threads (-1.2 ms p50 on 4K city-dense-drive, #3338 vs #3331).
    // Set VICTORY_PENG_WORKERS_MAX=0 to force uncapped.
    if lps <= 12 { 6 } else { i32::MAX }
}

fn limits() -> Limits {
    static ASKED: OnceLock<Limits> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let num = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<i32>().ok())
                .filter(|&n| n > 0)
        };
        let awake = match std::env::var("VICTORY_PENG_WORKERS_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
        {
            Some(0) => i32::MAX,
            Some(n) if n > 0 => n,
            _ => default_workers_max(),
        };
        Limits {
            at_once: num("VICTORY_PENG_WAKES_MAX").unwrap_or(2),
            awake,
        }
    })
}

impl Queue {
    fn take(&self) -> usize {
        let mut at = self.taken.load(Acquire);
        loop {
            let place = at as usize % TURNS;
            let next = at.wrapping_add(1);
            let turn = self.turns[place].load(Acquire);
            if turn != next {
                if (turn.wrapping_sub(next) as i32) < 0 {
                    return 0;
                }
                at = self.taken.load(Acquire);
                continue;
            }
            // Start loading `jobs[place]` (8 KiB away) while the CAS runs.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    self.jobs[place].as_ptr().cast(),
                );
            }
            match self.taken.compare_exchange(at, next, SeqCst, Acquire) {
                Ok(_) => {
                    let job = self.jobs[place].load(Acquire);
                    self.turns[place].store(at.wrapping_add(TURNS as u32), Release);
                    return job;
                }
                Err(now) => at = now,
            }
        }
    }
}

impl Group {
    fn workers(&self) -> &[Worker] {
        let (at, count) = (
            self.workers.load(Acquire),
            self.count.load(Relaxed) as usize,
        );
        if at.is_null() {
            &[]
        } else {
            // SAFETY: title's worker array stays alive for process lifetime.
            unsafe { std::slice::from_raw_parts(at, count) }
        }
    }

    fn wake(&self, wanted: i32, at_once: i32, set: impl Fn(usize)) {
        let workers = self.workers();
        let awake: i32 = workers.iter().map(|w| w.busy.load(Relaxed) as i32).sum();
        let mut left = wanted
            .min(workers.len() as i32)
            .wrapping_sub(awake)
            .min(at_once);
        for worker in workers {
            if left <= 0 {
                return;
            }
            if worker.busy.load(Relaxed) == 0 && worker.busy.swap(1, SeqCst) == 0 {
                set(worker.event.load(Relaxed));
                left -= 1;
            }
        }
    }

    fn wake_for(&self, weight: i32, limits: Limits, set: impl Fn(usize)) {
        let wanted = ((weight as u32).wrapping_add(15) >> 4) as i32;
        self.wake(wanted.min(limits.awake), limits.at_once, &set);
        let more = wanted.wrapping_sub(self.count.load(Relaxed) as i32);
        if more > 0 {
            // SAFETY: null or another of the title's four groups.
            if let Some(helper) = unsafe { self.helper.load(Acquire).as_ref() } {
                helper.wake(more.min(limits.awake), limits.at_once, &set);
            }
        }
    }

    fn take(&self, worker: Option<&Worker>, limits: Limits, set: impl Fn(usize)) -> usize {
        let queues = self.queues.load(Acquire);
        for i in (0..=self.last.load(Relaxed) as isize).rev() {
            // SAFETY: title's queue array, `last` is last valid index.
            let queue = unsafe { &*queues.offset(i) };
            // Prefetch next queue's `put`/`taken` line (24 KiB stride).
            #[cfg(target_arch = "x86_64")]
            if i > 0 {
                unsafe {
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                        queues.offset(i - 1).cast(),
                    );
                }
            }
            if queue.put.load(Relaxed) == queue.taken.load(Relaxed) {
                continue;
            }
            let job = queue.take();
            if job == 0 {
                continue;
            }
            if let Some(worker) = worker.filter(|w| w.busy.load(Relaxed) == 0) {
                worker.busy.swap(1, SeqCst);
            }
            let weight = self.weight.load(SeqCst);
            if weight > 16 {
                self.wake_for(weight, limits, set);
            }
            return job;
        }
        0
    }
}

fn set(event: usize) {
    // SAFETY: worker's auto-reset event created by the title.
    unsafe { SetEvent(event as _) };
}

unsafe extern "win64" fn wake_for(group: *const Group, weight: i32) {
    // SAFETY: called by title with one of its groups.
    unsafe { (*group).wake_for(weight, limits(), set) };
}

unsafe extern "win64" fn take(group: *const Group, worker: *const Worker) -> usize {
    // SAFETY: called by `take_entry` with worker loop's group and `rsi` worker.
    unsafe { (*group).take(worker.as_ref(), limits(), set) }
}

std::arch::global_asm!(
    ".globl victory_peng_job_take_entry",
    "victory_peng_job_take_entry:",
    "mov rdx, rsi",
    "jmp {take}",
    take = sym take,
);

unsafe extern "C" {
    #[link_name = "victory_peng_job_take_entry"]
    fn take_entry();
}

/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, WAKE_FOR_RVA, &WAKE_FOR_BYTES)?;
        super::patch::check_bytes(base, size, TAKE_RVA, &TAKE_BYTES)?;
        super::patch::replace_entry(
            base,
            size,
            arena,
            WAKE_FOR_RVA,
            &WAKE_FOR_BYTES,
            wake_for as *const () as usize,
        )?;
        super::patch::replace_entry(
            base,
            size,
            arena,
            TAKE_RVA,
            &TAKE_BYTES,
            take_entry as *const () as usize,
        )?;
    }
    tracing::info!(limits = ?limits(), "peng_cpu wakes: chained worker waking placed");
    Ok(())
}
