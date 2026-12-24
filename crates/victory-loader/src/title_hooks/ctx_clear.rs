//! The title's clear of a command context, with stores that stay in the cache.
//!
//! A command context is about 74 KB. Each list job clears 29 KB of its binding
//! tables when it begins and when it ends, with `clzero` loops. Two things are
//! wrong with that on a PC:
//! - `clzero` pushes the lines out of the cache, and the recorder reads them
//!   back from memory right after. Measured on a Zen CPU: clear and read again
//!   takes 4.8–5.3 µs, with plain stores 1.3–2.0 µs.
//! - An Intel CPU does not have the instruction. Each of the five loops raises
//!   an exception that [`crate::console_insn`] then answers.
//!
//! This function holds all of the title's `clzero`s. Its range checks (which
//! only a pointer at the top of the address space fails) and its loops become
//! one loop of 32-byte stores over the same bytes, and it goes on at its own
//! tail, which sets the registers it uses. `rcx` is the context, `rax` its
//! first table. The tail's own aligned stores show that the context is
//! aligned.

use super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "ctx-clear",
    switch: "VICTORY_PATCH_CTX_CLEAR",
    class: Class::Parity,
    what: "command context clear: stores that stay in the cache, no clzero",
    plan,
    live: None,
    report: None,
};

/// The first three range checks.
const AT: usize = 0x4E8_AA30;
const CODE: [u8; 38] = [
    0x48, 0x3D, 0x7F, 0xC6, 0xFF, 0xFF, // cmp rax, ..
    0x0F, 0x87, 0xE9, 0x00, 0x00, 0x00, // ja
    0x49, 0x81, 0xFA, 0x7F, 0xE4, 0xFF, 0xFF, // cmp r10, ..
    0x0F, 0x87, 0xDC, 0x00, 0x00, 0x00, // ja
    0x49, 0x81, 0xF9, 0x3F, 0xF3, 0xFF, 0xFF, // cmp r9, ..
    0x0F, 0x87, 0xCF, 0x00, 0x00, 0x00, // ja
];
/// The title's own tail: `vxorps xmm0, xmm0, xmm0 ; mov rax, imm64`.
const TAIL: usize = 0x4E8_AAFC;
const TAIL_CODE: [u8; 6] = [0xC5, 0xF8, 0x57, 0xC0, 0x48, 0xB8];
/// What the loops clear, from the context.
const CLEARED: std::ops::Range<usize> = 0x40..0x7440;

fn code() -> Vec<u8> {
    let mut c = vec![0xC5, 0xF8, 0x57, 0xC0]; // vxorps xmm0, xmm0, xmm0
    c.extend([0x48, 0x8D, 0x91]); // lea rdx, [rcx+end]
    c.extend((CLEARED.end as u32).to_le_bytes());
    let top = c.len();
    c.extend([0xC5, 0xFC, 0x29, 0x00]); // vmovaps [rax], ymm0
    c.extend([0xC5, 0xFC, 0x29, 0x40, 0x20]); // vmovaps [rax+20h], ymm0
    c.extend([0x48, 0x83, 0xC0, 0x40]); // add rax, 40h
    c.extend([0x48, 0x39, 0xD0]); // cmp rax, rdx
    let back = top as i64 - (c.len() as i64 + 2);
    c.extend([0x72, back as i8 as u8]); // jb top
    let tail = (TAIL as i64 - (AT + c.len() + 5) as i64) as i32;
    c.push(0xE9); // jmp tail
    c.extend(tail.to_le_bytes());
    c
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("context clear's tail", TAIL, &TAIL_CODE)?;
    d.code("context clear", AT, &CODE, &code())?;
    Ok(format!("{} bytes a clear", CLEARED.len()))
}

#[cfg(test)]
mod tests {
    use super::super::insn;
    use super::*;

    #[test]
    fn the_loop_goes_back_to_its_first_store_and_out_to_the_tail() {
        let c = code();
        assert!(c.len() <= CODE.len() && insn::is_whole(&c));
        let (mut at, mut targets, mut starts) = (0, vec![], vec![]);
        while at < c.len() {
            let i = insn::decode(&c[at..]).unwrap();
            starts.push(AT + at);
            targets.extend(i.target(&c[at..], (AT + at) as u64));
            at += i.len;
        }
        assert_eq!(targets, [starts[2] as u64, TAIL as u64]);
        assert_eq!(CLEARED.len() % 0x40, 0);
    }
}
