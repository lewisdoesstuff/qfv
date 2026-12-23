//! The render thread's look at the mip lists, left for later when they are
//! busy.
//!
//! Once a frame, at the end of its work, the render thread goes through the
//! lists of streamed mips: it maps what has arrived and gives back what is no
//! longer used. A mutex guards the lists, and the streaming thread, which runs
//! below everything else, holds it for a whole pass. When the two meet on a
//! full PC, the frame waits for a thread that does not get a processor.
//!
//! The pass can wait. For this caller it only takes entries whose frame
//! number is due and whose card work has ended, and both are lower bounds: a
//! frame later they still hold. Whoever needs it finished calls it in
//! its blocking form, which stays. So this one call is left out while another
//! thread holds the mutex, [`MOST`] times in a row at most. A mip may appear
//! that much later.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, title, title_block};

pub static HOOK: Hook = Hook {
    name: "stream-try",
    switch: "VICTORY_HOOK_STREAM_TRY",
    class: Class::Parity,
    what: "streamed mips: the frame does not wait for the streaming thread's pass",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// The jump to the pass at the end of the render thread's frame (`cl` = 0: do
/// not wait for the card).
const CALL: usize = 0x11_FDC3;
const CALL_CODE: [u8; 5] = [0xE9, 0x08, 0x25, 0xEB, 0x04];
/// The pass, and the mutex that it takes first (the title's lock: the owner
/// is its upper half).
const PASS: usize = 0x4FD_22D0;
const MUTEX: usize = 0x9C3_E040;
const TLS_THREAD_ID: usize = 0x1454;
const NOBODY: u32 = !0;

/// Frames in a row that may leave the pass out.
const MOST: u32 = 4;

static SKIPPED_NOW: AtomicU32 = AtomicU32::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    let hook = pass as *const () as usize;
    d.retarget("mip lists' frame pass", CALL, CALL_CODE, hook)?;
    Ok(format!("left out {MOST} frames in a row at most"))
}

fn report() -> String {
    format!(
        "left out in {} of {} frames",
        SKIPPED.load(Relaxed),
        FRAMES.load(Relaxed)
    )
}

/// Whether to leave the pass out: somebody else holds the mutex, and it was
/// not left out too often already.
fn leave_out(owner: u32, me: u32, before: u32) -> bool {
    owner != NOBODY && owner != me && before < MOST
}

/// In place of the pass, for this caller.
extern "win64" fn pass(wait_for_card: u8) {
    FRAMES.fetch_add(1, Relaxed);
    // SAFETY: the title's mutex, and this thread's own TLS block.
    let (word, me) = unsafe {
        (
            (*(title(MUTEX) as *const AtomicU64)).load(Relaxed),
            ((title_block() + TLS_THREAD_ID) as *const u32).read(),
        )
    };
    let before = SKIPPED_NOW.load(Relaxed);
    if LIVE.load(Relaxed) && leave_out((word >> 32) as u32, me, before) {
        SKIPPED_NOW.store(before + 1, Relaxed);
        SKIPPED.fetch_add(1, Relaxed);
    } else {
        SKIPPED_NOW.store(0, Relaxed);
        // SAFETY: the title's own function, called as it was called here.
        let run: extern "win64" fn(u8) = unsafe { std::mem::transmute(title(PASS)) };
        run(wait_for_card);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_is_left_out_only_behind_somebody_else_and_not_forever() {
        assert!(leave_out(5, 7, 0));
        assert!(!leave_out(NOBODY, 7, 0), "free");
        assert!(!leave_out(7, 7, 0), "ours already");
        assert!(!leave_out(5, 7, MOST), "often enough");
        assert_eq!((0..).take_while(|&n| leave_out(5, 7, n)).count(), 4);
    }
}
