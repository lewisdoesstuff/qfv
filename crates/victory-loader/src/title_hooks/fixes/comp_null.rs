//! An unchecked component lookup.
//!
//! Two of the title's functions look for a value in three kinds of
//! component, one after the other. They test the first two answers for null and
//! read the third as it is. Without any of the three the title crashes, which
//! was seen in the main menu.
//!
//! The third lookup now answers with a component of zeros when there is none.
//! The one function then returns 0, as its neighbours do for a missing
//! component; the other takes its own way for "nothing here".

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "comp-null",
    switch: "VICTORY_FIX_COMP_NULL",
    class: Class::Fix,
    what: "a component that is not there reads as zeros",
    plan,
    live: None,
    report: Some(report),
};

/// `lookup(rcx store, edx entry) -> rax`: null, or the component.
const LOOKUP: usize = 0x28C_D220;
/// Its two callers, and what they read right after: the bytes at +0Eh and
/// at +0Fh (and, where that is not zero, the word at +4).
const CALLS: [(usize, [u8; 5], &[u8]); 2] = [
    (
        0x56_EDA6,
        [0xE8, 0x75, 0xE4, 0x35, 0x02],
        &[0x8A, 0x40, 0x0E, 0x0F, 0xB6, 0xC0],
    ),
    (
        0x28C_DEB8,
        [0xE8, 0x63, 0xF3, 0xFF, 0xFF],
        &[0x80, 0x78, 0x0F, 0x00, 0x75, 0x09, 0x31, 0xC0],
    ),
];

/// What a missing component reads as. Its readers never write.
static NOTHING: [u64; 2] = [0; 2];

static MISSING: AtomicU64 = AtomicU64::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    for (at, call, reads) in CALLS {
        d.relies_on("component's reader", at + 5, reads)?;
        d.retarget("component lookup", at, call, lookup as *const () as usize)?;
    }
    Ok(format!("{} lookups", CALLS.len()))
}

fn report() -> String {
    format!("{} components were missing", MISSING.load(Relaxed))
}

/// What the reader gets for the lookup's answer.
fn answer(found: usize) -> usize {
    if found == 0 {
        MISSING.fetch_add(1, Relaxed);
        return NOTHING.as_ptr() as usize;
    }
    found
}

extern "win64" fn lookup(store: usize, entry: u32) -> usize {
    // SAFETY: the title's own function, called as it was called here.
    let find: extern "win64" fn(usize, u32) -> usize =
        unsafe { std::mem::transmute(title(LOOKUP)) };
    answer(find(store, entry))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_component_is_sixteen_zeros() {
        assert_eq!(answer(0x1234), 0x1234);
        // SAFETY: the 16 bytes of `NOTHING`.
        let read = unsafe { *(answer(0) as *const [u8; 16]) };
        assert_eq!(read, [0; 16]);
    }
}
