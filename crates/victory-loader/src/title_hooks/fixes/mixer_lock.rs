//! The audio mixer's early return, which kept its lock.
//!
//! The mixer takes a lock and leaves at once when it has no output to fill,
//! without giving the lock back. The next thread that wants it waits for
//! ever. The jump now goes to the function's other end, which returns the same
//! way through the unlock.

use super::super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "mixer-lock",
    switch: "VICTORY_FIX_MIXER_LOCK",
    class: Class::Fix,
    what: "the audio mixer gives its lock back when there is nothing to mix",
    plan,
    live: None,
    report: None,
};

/// `je end`, right after the lock and the test of the count.
const LEAVE: usize = 0x526_7747;
const LEAVE_CODE: [u8; 6] = [0x0F, 0x84, 0xAE, 0x05, 0x00, 0x00];
/// The end that unlocks: `mov rcx, rdi`, the same epilogue, `vzeroupper` and
/// a jump to the unlock. (`rdi` is the lock from the function's start on.)
const UNLOCK: usize = 0x526_7C7F;
const UNLOCK_CODE: [u8; 30] = [
    0x48, 0x89, 0xF9, // mov rcx, rdi
    0x48, 0x81, 0xC4, 0x68, 0x04, 0x00, 0x00, // add rsp, 468h
    0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, // pops
    0xC5, 0xF8, 0x77, // vzeroupper
    0xE9, 0x13, 0x5E, 0xB3, 0xFF, // jmp unlock
];

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("mixer's end", UNLOCK, &UNLOCK_CODE)?;
    let mut new = LEAVE_CODE;
    let to = d.image.base + UNLOCK;
    new[2..].copy_from_slice(&d.rel32("mixer's early return", LEAVE + 6, to)?);
    d.code("mixer's early return", LEAVE, &LEAVE_CODE, &new)?;
    Ok("the early return unlocks".into())
}
