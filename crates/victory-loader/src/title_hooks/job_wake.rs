//! Two small races in the wake-ups of the title's job threads.
//!
//! Each job thread has an awake flag and an event. A thread that queues jobs
//! looks for threads whose flag is 0, sets the flag and signals the event.
//!
//! - **[`CLAIM`]**: looking at the flag and setting it are two steps. Two
//!   threads that queue jobs at once can pick the same sleeper: one wake-up is
//!   wasted and a job waits for a thread that is awake already. `lock bts`
//!   makes it one step, and the loser goes on to the next sleeper.
//! - **[`WOKEN`]**: a thread can take a job after it put its flag down and before
//!   it slept. A signal sent in between stays, and wakes it later with the flag
//!   still 0. Others then signal it again although it runs. It now
//!   sets its own flag when it wakes, as it does when it finds a job at that
//!   point.
//!
//! Both are the same length as what they replace, and nothing else changes.

use super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "job-wake",
    switch: "VICTORY_PATCH_JOB_WAKE",
    class: Class::Parity,
    what: "job threads: no two wake-ups for one sleeper",
    plan,
    live: None,
    report: None,
};

/// In the wake loop: `rax + rbx` is the flag, `edx` the wake-ups left, `rcx`
/// the scheduler. The next instruction calls `SetEvent(rcx)`.
const CLAIM: usize = 0x4DA_429B;
const CLAIM_CODE: [u8; 22] = [
    0xC7, 0x04, 0x18, 0x01, 0x00, 0x00, 0x00, // mov dword [rax+rbx], 1
    0xFF, 0xCA, // dec edx
    0x49, 0x89, 0xCE, // mov r14, rcx
    0x48, 0x8B, 0x44, 0x18, 0x08, // mov rax, [rax+rbx+8]
    0x89, 0xD5, // mov ebp, edx
    0x48, 0x89, 0xC1, // mov rcx, rax
];
const CLAIM_NEW: [u8; 22] = [
    0xF0, 0x0F, 0xBA, 0x2C, 0x18, 0x00, // lock bts dword [rax+rbx], 0
    0x72, 0x18, // jb: the next thread
    0xFF, 0xCA, // dec edx
    0x49, 0x89, 0xCE, // mov r14, rcx
    0x48, 0x8B, 0x4C, 0x18, 0x08, // mov rcx, [rax+rbx+8]
    0x89, 0xD5, // mov ebp, edx
    0x66, 0x90, // nop
];
/// Where the title's own test of the flag goes when it is set.
#[cfg(test)]
const NEXT: usize = 0x4DA_42BB;

/// After a job thread's wait: `rsi` is the thread, `rdi` its scheduler. `ebx`
/// has to be 0 afterwards.
const WOKEN: usize = 0x221_C3C2;
const WOKEN_CODE: [u8; 16] = [
    0x8B, 0x47, 0x20, // mov eax, [rdi+20h] (running)
    0xBB, 0x00, 0x00, 0x00, 0x00, // mov ebx, 0
    0x85, 0xC0, // test eax, eax
    0x0F, 0x85, 0x82, 0xFE, 0xFF, 0xFF, // jne loop
];
const WOKEN_NEW: [u8; 16] = [
    0x31, 0xDB, // xor ebx, ebx
    0x83, 0x4E, 0x10, 0x01, // or dword [rsi+10h], 1
    0x39, 0x5F, 0x20, // cmp [rdi+20h], ebx
    0x0F, 0x85, 0x83, 0xFE, 0xFF, 0xFF, // jne loop
    0x90, // nop
];

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.code("job wake claim", CLAIM, &CLAIM_CODE, &CLAIM_NEW)?;
    d.code("job thread woken", WOKEN, &WOKEN_CODE, &WOKEN_NEW)?;
    Ok("the claim is one step, a woken thread says so".into())
}

#[cfg(test)]
mod tests {
    use super::super::insn;
    use super::*;

    fn targets(code: &[u8], from: usize) -> Vec<u64> {
        let (mut at, mut out) = (0, vec![]);
        while at < code.len() {
            let i = insn::decode(&code[at..]).unwrap();
            out.extend(i.target(&code[at..], (from + at) as u64));
            at += i.len;
        }
        out
    }

    #[test]
    fn the_branches_go_where_the_titles_do() {
        assert_eq!(targets(&CLAIM_NEW, CLAIM), [NEXT as u64]);
        assert_eq!(targets(&WOKEN_NEW, WOKEN), targets(&WOKEN_CODE, WOKEN));
    }
}
