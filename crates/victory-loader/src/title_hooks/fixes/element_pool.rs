//! A pool of elements that is full.
//!
//! One of the title's functions takes an element from a pool, fills it in
//! and returns it. When the pool has none left the title traps, and would then
//! fill in an element at address 0. The function also returns "none", when
//! what it is asked for is not known, and all of its callers take that for an
//! answer. A full pool now goes the same way. Nothing has been taken by then.

use super::super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "element-pool",
    switch: "VICTORY_FIX_ELEMENT_POOL",
    class: Class::Fix,
    what: "a full element pool answers none, and does not trap",
    plan,
    live: None,
    report: None,
};

/// `je trap`, right after the test for the end of the free list.
const EMPTY: usize = 0xC3_25E3;
const EMPTY_CODE: [u8; 2] = [0x74, 0x5D];
/// The way out with none: `xor edi, edi ; jmp end`.
const NONE: usize = 0xC3_263B;
const NONE_CODE: [u8; 7] = [0x31, 0xFF, 0xE9, 0xA6, 0x00, 0x00, 0x00];

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("element: none", NONE, &NONE_CODE)?;
    let new = [EMPTY_CODE[0], (NONE - (EMPTY + 2)) as u8];
    d.code("element pool is full", EMPTY, &EMPTY_CODE, &new)?;
    Ok("a full pool answers none".into())
}
