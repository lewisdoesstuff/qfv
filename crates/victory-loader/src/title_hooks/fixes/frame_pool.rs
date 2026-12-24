//! Frame pools used before they are set up.
//!
//! Each frame the title's threads take memory from six pools, each with a
//! cursor word: its low end and its high end. When a request does not fit
//! between them the title traps and then tries again *with the word that it
//! has already read*, for ever. At start a thread can come before the pools
//! are set up: the word is 0, nothing fits, and the title crashes. (Another
//! project counted about one start in 22.)
//!
//! Both places now wait and go back to where the function reads the pool's
//! figures:
//!
//! - a pool that is not there yet is waited for, [`SET_UP`] at most;
//! - a pool that is there and full is tried again each millisecond for
//!   [`FULL`], since the next frame empties it.
//!
//! After that it is the title's trap after all, with a line in the log.
//!
//! The function reads the pool's base before its cursor, and the title's
//! set-up writes the cursor first. So the wait is for both, and for a
//! millisecond more.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Acquire, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::super::plan::far_jump;
use super::super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "frame-pool-init",
    switch: "VICTORY_FIX_FRAME_POOL_INIT",
    class: Class::Fix,
    what: "a frame pool that is not set up yet is waited for",
    plan,
    live: None,
    report: Some(report),
};

/// `lock ; int3 ; unlock ; try again with the same word`, for requests from a
/// pool's top and from its bottom. Both are entered at their first byte.
const FROM_TOP: usize = 0x3_1F48;
const FROM_TOP_CODE: [u8; 19] = [
    0x48, 0x89, 0xE9, // mov rcx, rbp
    0xE8, 0xF0, 0x2B, 0xFD, 0xFF, // call lock
    0xCC, // int3
    0x48, 0x89, 0xE9, // mov rcx, rbp
    0xE8, 0x57, 0xBB, 0xD6, 0x04, // call unlock
    0xEB, 0xC3, // jmp back
];
const FROM_BOTTOM: usize = 0x3_2020;
const FROM_BOTTOM_CODE: [u8; 27] = [
    0x48, 0x8D, 0x0D, 0x81, 0xC4, 0x77, 0x07, // lea rcx, [rip+lock]
    0xE8, 0x14, 0x2B, 0xFD, 0xFF, // call lock
    0xCC, // int3
    0x48, 0x8D, 0x0D, 0x74, 0xC4, 0x77, 0x07, // lea rcx, [rip+lock]
    0xE8, 0x77, 0xBA, 0xD6, 0x04, // call unlock
    0xEB, 0xBC, // jmp back
];

/// Where the function reads the pool's figures. It gets there with the pool
/// in `r12`, and the alignment is `rbx / r8`, which goes to `rdi`. The low
/// byte of `rbp` then says which end to take from.
const AGAIN: usize = 0x3_1EB2;
const AGAIN_CODE: [u8; 64] = [
    0x48, 0x8D, 0x0D, 0xE7, 0xC3, 0x77, 0x07, // lea rcx, [rip+offsets]
    0x48, 0x8D, 0x35, 0x50, 0xC4, 0x77, 0x07, // lea rsi, [rip+bases]
    0x48, 0x89, 0xD8, // mov rax, rbx
    0x49, 0xF7, 0xF0, // div r8
    0x42, 0x8B, 0x1C, 0xA1, // mov ebx, [rcx+r12*4]
    0x4A, 0x03, 0x1C, 0xE6, // add rbx, [rsi+r12*8]
    0x48, 0x8D, 0x0D, 0xFB, 0xC2, 0x77, 0x07, // lea rcx, [rip+first bases]
    0x48, 0x89, 0xC7, // mov rdi, rax
    0x4B, 0x8D, 0x04, 0x64, // lea rax, [r12+r12*2]
    0x48, 0x2B, 0x1C, 0xC1, // sub rbx, [rcx+rax*8]
    0x48, 0x8D, 0x05, 0x59, 0xC4, 0x77, 0x07, // lea rax, [rip+cursors]
    0x4E, 0x8B, 0x34, 0xE0, // mov r14, [rax+r12*8]
    0x40, 0x84, 0xED, // test bpl, bpl
    0x0F, 0x84, 0xE1, 0x00, // je bottom (its first four bytes)
];

/// Each pool's cursor word and its base.
const CURSORS: usize = 0x77A_E340;
const BASES: usize = 0x77A_E310;
const POOLS: usize = 6;

const SET_UP: Duration = Duration::from_secs(30);
const FULL: Duration = Duration::from_secs(2);
const NAP: Duration = Duration::from_millis(1);

/// Waits for a set-up, tries at a full pool, and the longest wait (µs).
static SEEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The bytes that this fix writes: offset and length.
#[cfg(test)]
pub(super) fn places() -> [(usize, usize); 2] {
    [
        (FROM_TOP, FROM_TOP_CODE.len()),
        (FROM_BOTTOM, FROM_BOTTOM_CODE.len()),
    ]
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("frame pool's figures", AGAIN, &AGAIN_CODE)?;
    // mov rcx, r12 ; jmp wait
    let mut thunk = vec![0x4C, 0x89, 0xE1];
    thunk.extend(far_jump(wait as *const () as usize));
    let thunk = d.place(&thunk);
    // From the top, `rbp` holds the lock's address: its low byte is not 0.
    let (what, at) = ("frame pool, from the top", FROM_TOP);
    let new = wait_and_again(d, what, at, thunk, &[])?;
    d.code(what, at, &FROM_TOP_CODE, &new)?;
    // From the bottom it was used for something else: `xor ebp, ebp`.
    let (what, at) = ("frame pool, from the bottom", FROM_BOTTOM);
    let new = wait_and_again(d, what, at, thunk, &[0x31, 0xED])?;
    d.code(what, at, &FROM_BOTTOM_CODE, &new)?;
    Ok("waits, then reads the pool again".into())
}

/// `call thunk`, `more`, and back to [`AGAIN`] with the alignment over one.
fn wait_and_again(
    d: &Draft,
    what: &'static str,
    at: usize,
    thunk: usize,
    more: &[u8],
) -> Result<Vec<u8>, Refused> {
    let mut c = vec![0xE8];
    c.extend(d.rel32(what, at + 5, thunk)?);
    c.extend(more);
    c.extend([0x48, 0x89, 0xFB]); // mov rbx, rdi
    c.extend([0x31, 0xD2]); // xor edx, edx
    c.extend([0x44, 0x8D, 0x42, 0x01]); // lea r8d, [rdx+1]
    c.push(0xE9);
    let end = at + c.len() + 4;
    c.extend(d.rel32(what, end, d.image.base + AGAIN)?);
    Ok(c)
}

fn report() -> String {
    let n = |i: usize| SEEN[i].load(Relaxed);
    format!(
        "waited for a set-up {} times, tried again at a full pool {} times, longest wait {} ms",
        n(0),
        n(1),
        n(2) / 1000
    )
}

/// Whether a pool is set up: its cursor has an end, and it has a base.
fn is_set_up(cursor: u64, base: u64) -> bool {
    cursor != 0 && base != 0
}

/// How long this thread has been trying at full pools without a pause.
#[derive(Clone, Copy)]
struct Trying {
    since: Instant,
    last: Instant,
}

impl Trying {
    fn on(before: Option<Trying>, now: Instant) -> Trying {
        let since = before
            .filter(|t| now.duration_since(t.last) < 50 * NAP)
            .map_or(now, |t| t.since);
        Trying { since, last: now }
    }

    fn long(&self) -> Duration {
        self.last.duration_since(self.since)
    }
}

thread_local!(static TRYING: Cell<Option<Trying>> = const { Cell::new(None) });

/// In place of the title's trap: returns when it is worth another look at
/// `pool`.
extern "win64" fn wait(pool: usize) {
    let pool = pool.min(POOLS - 1);
    let word = |at: usize| {
        // SAFETY: aligned words of the title's data, which stays mapped.
        unsafe { (*(title(at + 8 * pool) as *const AtomicU64)).load(Acquire) }
    };
    let ready = || is_set_up(word(CURSORS), word(BASES));
    let began = Instant::now();
    let waited = if ready() {
        SEEN[1].fetch_add(1, Relaxed);
        let t = Trying::on(TRYING.get(), began);
        TRYING.set(Some(t));
        if t.long() > FULL {
            trap(pool, "is full and stays full");
        }
        std::thread::sleep(NAP);
        t.long()
    } else {
        SEEN[0].fetch_add(1, Relaxed);
        while !ready() {
            if began.elapsed() > SET_UP {
                trap(pool, "was never set up");
                break;
            }
            std::thread::sleep(NAP);
        }
        std::thread::sleep(NAP);
        began.elapsed()
    };
    SEEN[2].fetch_max(waited.as_micros() as u64, Relaxed);
}

/// What the title does about it: a breakpoint, which ends it with a report.
fn trap(pool: usize, why: &str) {
    tracing::error!("title fix {}: frame pool {pool} {why}", HOOK.name);
    // SAFETY: the title's own reaction at this place.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!("int3")
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_needs_its_cursor_and_its_base() {
        assert!(!is_set_up(0, 0) && !is_set_up(1 << 32, 0) && !is_set_up(0, 1));
        assert!(is_set_up(0x40_0000 << 32, 0x1000));
    }

    #[test]
    fn tries_in_a_row_add_up_and_a_pause_starts_again() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mut t = Trying::on(None, t0);
        assert_eq!(t.long(), Duration::ZERO);
        for i in 1..=2_100 {
            t = Trying::on(Some(t), ms(i));
        }
        assert!(t.long() > FULL);
        assert_eq!(Trying::on(Some(t), ms(2_200)).long(), Duration::ZERO);
    }
}
