//! Two threads that resize the same range.
//!
//! The title's job threads give an object more of a shared buffer when it
//! has outgrown its range: one step reads the size, one frees the range, one
//! takes a new one. Each step takes the allocator's lock for itself. When two
//! threads do this for the same object, both can see the old size and both
//! free it. The allocator's list of 16-bit links then runs in a circle (a
//! hang) or ends in nothing (a crash).
//!
//! The lock is now held around the whole function. The title's lock counts how
//! often its owner took it, and the function takes no other one, so there is
//! no new order of locks.

use super::super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "range-lock",
    switch: "VICTORY_FIX_RANGE_LOCK",
    class: Class::Fix,
    what: "an object's range is resized by one thread at a time",
    plan,
    live: None,
    report: None,
};

/// The only call of `resize(rcx object, edx bytes, r8 slots) -> rax`, and it.
const CALL: usize = 0x82_CD41;
const CALL_CODE: [u8; 5] = [0xE8, 0x3A, 0x36, 0x39, 0x00];
const RESIZE: usize = 0xBC_0380;
/// The allocator's lock, as a step names it: `lea rcx, [rip+lock]`.
const LOCK: usize = 0x76B_8E70;
const STEP: usize = 0xBC_04D8;
const STEP_CODE: [u8; 7] = [0x48, 0x8D, 0x0D, 0x91, 0x89, 0xAF, 0x06];
/// The title's `lock(rcx)` and `unlock(rcx)`.
const TAKE: usize = 0x4B40;
const GIVE: usize = 0x4D9_DAB0;

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("range allocator's lock", STEP, &STEP_CODE)?;
    let hook = resize as *const () as usize;
    d.retarget("range resize", CALL, CALL_CODE, hook)?;
    Ok("under one lock".into())
}

extern "win64" fn resize(object: usize, bytes: u32, slots: usize) -> usize {
    // SAFETY: the title's own functions, called as the title calls them.
    unsafe {
        let take: extern "win64" fn(usize) = std::mem::transmute(title(TAKE));
        let give: extern "win64" fn(usize) = std::mem::transmute(title(GIVE));
        let run: extern "win64" fn(usize, u32, usize) -> usize = std::mem::transmute(title(RESIZE));
        take(title(LOCK));
        let range = run(object, bytes, slots);
        give(title(LOCK));
        range
    }
}
