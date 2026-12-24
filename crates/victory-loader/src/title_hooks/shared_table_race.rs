//! A shared descriptor table that is finished is not written a second time.
//!
//! The title keeps 62 descriptor tables that all command lists of a frame
//! share. The first list to need one builds it: a callback writes constants to
//! the frame's memory and makes views of them, a copy puts the views into the
//! table, and a flag says that the table is built. The lists are recorded on
//! several threads, and none of this takes a lock. Two threads can both find
//! the flag clear, and the slower one then writes the table while the list of
//! the faster one is on the card.
//!
//! On the console this is harmless: the slower thread's constants are the same,
//! and there is one memory. On a PC they are at another address, whose copy in
//! the card's memory is made when the next list is released. Until then the
//! table names bytes of an earlier frame. A shader that takes the bounds of a
//! loop from them may never end, and the device is lost.
//!
//! The hook looks at the flag again right before the copy. **Set:** another
//! thread has finished the table, and the copy is left out, as the title leaves
//! it out for a thread that comes a little later. **Clear:** the copy is made
//! as before. This thread's constants were visible (`mfence`) before the flag
//! was read, so before the other thread sets it and before that thread's list
//! is released: the release takes them along.
//!
//! **The block of constants is not touched.** Some tables also get one, by a
//! second call right after the copy. The title unbinds the block before the
//! copy, so the copy makes the block's slot null and the second call has to
//! fill it, whatever the flag says by then. A hook that looked at the flag there
//! too left the null in a table that was in use, and a shader hung on the
//! zeros.
//!
//! `VICTORY_FIX_SHARED_TABLE_RACE=0` leaves the title as it is, and `=count`
//! counts the tables written twice but still writes them. The log has a line
//! every 10 s.
//!
//! What stays open, as without the hook: a thread that is already in its copy
//! when another finishes the table goes on to write it, and a table's block is
//! written even if the copy was left out. The block's constants are uploaded
//! after the look at the flag.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use super::{BASE, Class, Draft, Hook, Refused, is_on};

pub static HOOK: Hook = Hook {
    name: "shared-table-race",
    switch: "VICTORY_FIX_SHARED_TABLE_RACE",
    class: Class::Parity,
    what: "a shared descriptor table that another thread has finished is not written again",
    plan,
    live: None,
    report: Some(report),
};

/// `copy(rcx context, rdx table)`: the bound views into the table.
const COPY: usize = 0x4FD_29E0;

/// One of the two builders (graphics, compute). In both, `r15` is the table's
/// number and `r12` the flags' address from before the first look to after the
/// last write.
struct Builder {
    /// `mov al, [r15+r12] ; test al, 1`.
    look: usize,
    copy: (usize, [u8; 5]),
    /// `mov byte [r15+r12], 1`.
    built: usize,
}

const LOOK: [u8; 6] = [0x43, 0x8A, 0x04, 0x27, 0xA8, 0x01];
const BUILT: [u8; 5] = [0x43, 0xC6, 0x04, 0x27, 0x01];

const BUILDERS: [Builder; 2] = [
    Builder {
        look: 0x4D_589F,
        copy: (0x4D_5A17, [0xE8, 0xC4, 0xCF, 0xAF, 0x04]),
        built: 0x4D_5A79,
    },
    Builder {
        look: 0x10_284F,
        copy: (0x10_29D2, [0xE8, 0x09, 0x00, 0xED, 0x04]),
        built: 0x10_2A31,
    },
];

/// Tables there are room for (the title has 62).
const TABLES: usize = 64;
/// The table whose late write was seen to hang the card.
const WATCHED: usize = 0x3C;

/// Per table: how often it was finished when a thread was about to copy into
/// it.
static COPIES: [AtomicU64; TABLES] = [const { AtomicU64::new(0) }; TABLES];
/// What the installed stubs do with one, for the log.
static COUNT_ONLY: AtomicBool = AtomicBool::new(false);

/// A stub in place of the call of [`COPY`]. It changes `rax`, `r10` and the
/// flags, which neither the callee reads nor the caller after it (the callee
/// may change them too), and leaves the arguments and the stack alone. `$met`
/// is what it does once a finished table is counted: return, or go on.
macro_rules! stub {
    ($name:ident, $met:literal) => {
        #[unsafe(naked)]
        extern "win64" fn $name() {
            core::arch::naked_asm!(
                "mfence",
                "test byte ptr [r15 + r12], 1",
                "jz 2f",
                "mov eax, r15d",
                "and eax, {last}",
                "lea r10, [rip + {seen}]",
                "lock inc qword ptr [r10 + rax * 8]",
                $met,
                "2:",
                "mov rax, qword ptr [rip + {base}]",
                "add rax, {copy}",
                "jmp rax",
                last = const TABLES - 1,
                seen = sym COPIES,
                base = sym BASE,
                copy = const COPY,
            )
        }
    };
}

stub!(copy_once, "ret");
stub!(copy_counted, "");

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let count = value.trim().eq_ignore_ascii_case("count");
    if !count && !is_on(value) {
        return Err(Refused::Value(format!("{value}: expected 1, 0 or count")));
    }
    let copy = if count {
        copy_counted as *const ()
    } else {
        copy_once as *const ()
    };
    for b in &BUILDERS {
        d.relies_on("shared table's flag", b.look, &LOOK)?;
        d.relies_on("shared table's flag set", b.built, &BUILT)?;
        d.retarget("shared table's views", b.copy.0, b.copy.1, copy as usize)?;
    }
    COUNT_ONLY.store(count, Relaxed);
    Ok(if count {
        "only counted".into()
    } else {
        "left alone once finished".into()
    })
}

fn report() -> String {
    let what = if COUNT_ONLY.load(Relaxed) {
        "written again (only counted)"
    } else {
        "left alone"
    };
    line(what, &COPIES.each_ref().map(|n| n.load(Relaxed)))
}

/// Totals since the start, the watched table by itself, then the others that
/// were met, most often first.
fn line(what: &str, copies: &[u64; TABLES]) -> String {
    let mut others: Vec<(usize, u64)> = copies
        .iter()
        .copied()
        .enumerate()
        .filter(|&(id, n)| n != 0 && id != WATCHED)
        .collect();
    others.sort_by_key(|&(id, n)| (std::cmp::Reverse(n), id));
    let mut s = format!(
        "{} finished tables {what}, {} of them table {WATCHED:#x}",
        copies.iter().sum::<u64>(),
        copies[WATCHED],
    );
    if !others.is_empty() {
        let first: Vec<String> = others
            .iter()
            .take(8)
            .map(|(id, n)| format!("{id:#x}: {n}"))
            .collect();
        s.push_str(&format!("; other tables {}", first.join(", ")));
        if others.len() > first.len() {
            s.push_str(&format!(" and {} more", others.len() - first.len()));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::super::insn;
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    #[test]
    fn the_calls_go_to_the_copy() {
        for b in &BUILDERS {
            let (at, code) = b.copy;
            let i = insn::decode(&code).unwrap();
            assert_eq!(i.target(&code, at as u64), Some(COPY as u64));
            assert!((b.look..b.built).contains(&at));
        }
    }

    #[test]
    fn the_line_names_the_watched_table_and_the_busiest() {
        let mut copies = [0; TABLES];
        assert_eq!(
            line("left alone", &copies),
            "0 finished tables left alone, 0 of them table 0x3c"
        );
        copies[WATCHED] = 2;
        copies[1] = 1;
        copies[9] = 5;
        assert_eq!(
            line("left alone", &copies),
            "8 finished tables left alone, 2 of them table 0x3c; \
             other tables 0x9: 5, 0x1: 1"
        );
    }

    #[test]
    fn the_switch_takes_a_yes_or_count() {
        let bytes = [0u8; 16];
        let none = super::super::Plan::default();
        let ask = |v| {
            let mut d = Draft::new(super::super::Image::copy(0x1000, &bytes), 0, &none);
            plan(&mut d, v)
        };
        for v in ["1", "on", "count", " COUNT "] {
            assert!(matches!(ask(v), Err(Refused::Outside(..))), "{v}");
        }
        for v in ["2", "skip"] {
            assert!(matches!(ask(v), Err(Refused::Value(_))), "{v}");
        }
    }

    /// What the stub's target saw: its arguments and the stack pointer.
    static CALLED: Mutex<Vec<[u64; 5]>> = Mutex::new(Vec::new());

    extern "win64" fn called(rcx: u64, rdx: u64, r8: u64, r9: u64, rsp: u64) {
        CALLED.lock().unwrap().push([rcx, rdx, r8, r9, rsp]);
    }

    /// In place of the title's function: notes the call.
    #[unsafe(naked)]
    extern "win64" fn target() {
        core::arch::naked_asm!(
            "mov rax, rsp",
            "sub rsp, 40",
            "mov [rsp + 32], rax",
            "call {called}",
            "add rsp, 40",
            "ret",
            called = sym called,
        )
    }

    /// `BASE` such that the title's function at `at` is [`target`]. It is one
    /// for the process: the guard keeps the tests that run stubs apart, and no
    /// other test runs code that reads it.
    fn title_with(at: usize) -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        let guard = ONE.lock().unwrap_or_else(|e| e.into_inner());
        super::super::set_title((target as *const () as usize).wrapping_sub(at));
        CALLED.lock().unwrap().clear();
        guard
    }

    /// Calls `stub` as a builder does. Returns the registers a callee keeps
    /// (`rbx rbp rsi rdi r12 r13 r14 r15 rsp` before and after) and `xmm6`.
    fn call(stub: extern "win64" fn(), id: u64, flags: *const u8) -> [[u64; 10]; 2] {
        let mut out = [[0u64; 10]; 2];
        // SAFETY: the stub and its target keep to the ABI, which is what is
        // checked. Everything a callee may change is declared or pushed.
        unsafe {
            std::arch::asm!(
                "push rbx", "push rbp", "push r12", "push r15",
                "mov r15, rax", "mov r12, rcx",
                "mov rbx, 0x1111", "mov rbp, rsp",
                "mov rsi, 0x3333", "mov rdi, 0x4444",
                "mov r13, 0x6666",
                "movq xmm6, r13",
                "and rsp, -16", "sub rsp, 48",
                "mov [r14 + 0], rbx", "mov [r14 + 8], rbp",
                "mov [r14 + 16], rsi", "mov [r14 + 24], rdi",
                "mov [r14 + 32], r12", "mov [r14 + 40], r13",
                "mov [r14 + 48], r14", "mov [r14 + 56], r15",
                "mov [r14 + 64], rsp", "movq [r14 + 72], xmm6",
                "mov rcx, 0xC0", "mov rdx, 0xD0",
                "mov r8, 0x80", "mov r9, 0x90",
                "call r11",
                "mov [r14 + 80], rbx", "mov [r14 + 88], rbp",
                "mov [r14 + 96], rsi", "mov [r14 + 104], rdi",
                "mov [r14 + 112], r12", "mov [r14 + 120], r13",
                "mov [r14 + 128], r14", "mov [r14 + 136], r15",
                "mov [r14 + 144], rsp", "movq [r14 + 152], xmm6",
                "mov rsp, rbp",
                "pop r15", "pop r12", "pop rbp", "pop rbx",
                inout("rax") id => _,
                inout("rcx") flags => _,
                in("r14") out.as_mut_ptr(),
                inout("r11") stub => _,
                out("rdx") _, out("r8") _, out("r9") _, out("r10") _,
                out("rsi") _, out("rdi") _, out("r13") _,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                out("xmm4") _, out("xmm5") _, out("xmm6") _,
            );
        }
        out
    }

    /// Bit 0 clear: the title's function runs, with its arguments and the
    /// stack as the title called it. Set: only the counting stubs run it. No
    /// register that a callee keeps changes either way.
    #[test]
    fn serial_a_stub_calls_through_until_the_flag_is_set() {
        let _one = title_with(COPY);
        let stubs: [(extern "win64" fn(), bool); 2] = [(copy_once, false), (copy_counted, true)];
        for (stub, counts_only) in stubs {
            // Bits other than the first mean nothing.
            for (flag, id) in [(0u8, 0x3Cu64), (1, 0x3C), (0xFE, 5), (0xFF, 61)] {
                let mut flags = [0u8; 62];
                // Its neighbours say the opposite.
                flags.fill(!flag);
                flags[id as usize] = flag;
                let before = COPIES[id as usize].load(Relaxed);
                CALLED.lock().unwrap().clear();
                let [kept, after] = call(stub, id, flags.as_ptr());
                assert_eq!(kept, after, "flag {flag:#x}");
                let set = flag & 1 != 0;
                let calls = CALLED.lock().unwrap().clone();
                if set && !counts_only {
                    assert!(calls.is_empty(), "flag {flag:#x}");
                } else {
                    // The return address, and below it the caller's stack.
                    assert_eq!(calls, [[0xC0, 0xD0, 0x80, 0x90, kept[8] - 8]]);
                }
                let met = COPIES[id as usize].load(Relaxed) - before;
                assert_eq!(met, u64::from(set), "flag {flag:#x}");
                assert_eq!(flags[id as usize], flag, "the flag is only read");
            }
        }
    }
}
