//! Reflection buffers that are freed twice.
//!
//! For each of three buffers the title keeps one at the size in use and one
//! at full size. Where reflections run at full size the first list gets the
//! second one's pointers, buffer and view. When the title resets its render
//! targets (another resolution or quality level) it frees both lists, so
//! those buffers twice.
//!
//! Before the reset, an entry of the first list that is the second's is now
//! cleared. The reset skips what is null, and frees the rest once.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "reflect-double-free",
    switch: "VICTORY_FIX_REFLECT_DOUBLE_FREE",
    class: Class::Fix,
    what: "a reset frees shared reflection buffers once",
    plan,
    live: None,
    report: Some(report),
};

/// The only call of the reset, `reset()`, and it.
const CALL: usize = 0x260_5A37;
const CALL_CODE: [u8; 5] = [0xE8, 0x34, 0x77, 0xF8, 0x00];
const RESET: usize = 0x358_D170;

/// The lists, as they are filled: the pointers at the size in use, and those
/// at full size. Buffers, then views.
const LISTS: [(usize, usize); 2] = [(0x876_E640, 0x876_E680), (0x876_E660, 0x876_E6A0)];
const ENTRIES: usize = 3;
/// The place where the title shares them: `lea rax, [rip+full] ; lea rcx,
/// [rip+in use]`.
const SHARED: usize = 0x1EE_CE61;
const SHARED_CODE: [u8; 14] = [
    0x48, 0x8D, 0x05, 0x18, 0x18, 0x88, 0x06, 0x48, 0x8D, 0x0D, 0xD1, 0x17, 0x88, 0x06,
];

static CLEARED: AtomicU64 = AtomicU64::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("reflection buffers shared", SHARED, &SHARED_CODE)?;
    let hook = reset as *const () as usize;
    d.retarget("reflection buffers' reset", CALL, CALL_CODE, hook)?;
    Ok(format!("{} buffers and their views", ENTRIES))
}

fn report() -> String {
    format!("{} pointers were shared at a reset", CLEARED.load(Relaxed))
}

/// Clears the entries of `in_use` that are `full`'s; how many.
fn unshare(in_use: &mut [usize; ENTRIES], full: &[usize; ENTRIES]) -> u64 {
    let mut n = 0;
    for (a, b) in in_use.iter_mut().zip(full) {
        if *a != 0 && a == b {
            *a = 0;
            n += 1;
        }
    }
    n
}

extern "win64" fn reset() {
    for (in_use, full) in LISTS {
        // SAFETY: two lists of the title's, apart from each other, which only
        // the thread that resets them uses now.
        let n = unsafe {
            unshare(
                &mut *(title(in_use) as *mut [usize; ENTRIES]),
                &*(title(full) as *const [usize; ENTRIES]),
            )
        };
        CLEARED.fetch_add(n, Relaxed);
    }
    // SAFETY: the title's own function, called as it was called here.
    let run: extern "win64" fn() = unsafe { std::mem::transmute(title(RESET)) };
    run();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_shared_entries_go() {
        let full = [10, 20, 30];
        let mut in_use = [10, 21, 30];
        assert_eq!(unshare(&mut in_use, &full), 2);
        assert_eq!((in_use, full), ([0, 21, 0], [10, 20, 30]));
        // Nothing made: nothing to clear, however often.
        let mut none = [0; 3];
        assert_eq!(unshare(&mut none, &[0; 3]), 0);
        assert_eq!(unshare(&mut in_use, &full), 0);
    }

    #[test]
    fn the_lists_do_not_overlap() {
        let mut at: Vec<usize> = LISTS.iter().flat_map(|l| [l.0, l.1]).collect();
        at.sort();
        assert!(at.windows(2).all(|w| w[0] + ENTRIES * 8 <= w[1]));
    }
}
