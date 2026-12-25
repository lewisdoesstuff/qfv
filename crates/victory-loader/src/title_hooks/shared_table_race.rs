//! A shared descriptor table is written by one thread at a time, and once.
//!
//! The title keeps 62 descriptor tables that all command lists of a frame
//! share. The first list to need one builds it: a callback writes constants to
//! the frame's memory and makes views of them, a copy puts the views into the
//! table, for some tables a second call writes a block of constants and its
//! descriptor, and a flag says that the table is built. The lists are recorded
//! on several threads, and none of this takes a lock. Two threads can both find
//! the flag clear, and the slower one then writes the table while the list of
//! the faster one is on the card.
//!
//! On the console this is nearly harmless: the slower thread's constants are
//! the same, and there is one memory. On a PC they are at another address,
//! whose copy in the card's memory is made when the next list is released.
//! Until then the table names bytes of an earlier frame. A shader that takes
//! the bounds of a loop from them may never end, and the device is lost. A
//! table with a block is worse off: the copy makes the block's slot null until
//! the second call fills it.
//!
//! The hook stands in place of the copy. It takes the table's own lock, looks
//! at the flag again, and if it is still clear does everything that the title
//! does from there on: the copy, the block, the flag. Only then does it let go.
//! A thread that comes second waits for a few stores, finds the flag set and
//! leaves the whole table alone, as the title does for one that comes later
//! still. So a table that any list can have bound is complete, and is not
//! written again.
//!
//! Every constant that the table names was written before its flag was set, so
//! the release of any list that uses the table takes them along.
//!
//! **No thread can wait for ever.** The callback, which is the title's own and
//! may do anything, runs before the lock is taken. What runs under it takes
//! memory from the frame's allocator (a compare-exchange) and writes
//! descriptors. Should a thread hold the lock for [`PATIENCE`] all the same,
//! the others go on without it, as the title would, and the log counts them.
//!
//! `VICTORY_FIX_SHARED_TABLE_RACE=0` leaves the title as it is, and `=count`
//! counts the tables that were finished when a thread came to write them, but
//! still writes them. The log has a line every 10 s.

use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::time::{Duration, Instant};

use super::{BASE, Class, Draft, Hook, Refused, is_on, title};

pub static HOOK: Hook = Hook {
    name: "shared-table-race",
    switch: "VICTORY_FIX_SHARED_TABLE_RACE",
    class: Class::Parity,
    what: "a shared descriptor table is written by one thread, and once",
    plan,
    live: None,
    report: Some(report),
};

/// `copy(rcx context, rdx table)`: the bound views into the table.
const COPY: usize = 0x4FD_29E0;
/// `block(rcx context, rdx table, r8 0)`: the thread's block of constants into
/// the frame's memory, and its descriptor into the table.
const BLOCK: usize = 0x4E3_10F0;
/// `clean()`: this thread's constants count as unchanged from here on.
const CLEAN: usize = 0x4FD_2CF0;

/// One of the two builders (graphics, compute). In both, `r15` is the table's
/// number and `r12` the flags' address from before the first look to after the
/// last write.
struct Builder {
    /// `mov al, [r15+r12] ; test al, 1`.
    look: usize,
    copy: (usize, [u8; 5]),
    /// Right after the copy: is there a block? If not, on to `built`.
    has_block: (usize, &'static [u8]),
    /// The calls of [`BLOCK`] (from `mov rdx, rbx ; xor r8d, r8d`) and of
    /// [`CLEAN`], which the hook makes instead.
    block: (usize, [u8; 11]),
    clean: (usize, [u8; 5]),
    /// `mov byte [r15+r12], 1`.
    built: usize,
}

const LOOK: [u8; 6] = [0x43, 0x8A, 0x04, 0x27, 0xA8, 0x01];
const BUILT: [u8; 5] = [0x43, 0xC6, 0x04, 0x27, 0x01];

const BUILDERS: [Builder; 2] = [
    Builder {
        look: 0x4D_589F,
        copy: (0x4D_5A17, [0xE8, 0xC4, 0xCF, 0xAF, 0x04]),
        // cmp dword [rsp+24h], 0 ; je built
        has_block: (0x4D_5A1C, &[0x83, 0x7C, 0x24, 0x24, 0x00, 0x74, 0x56]),
        block: (
            0x4D_5A48,
            [
                0x48, 0x89, 0xDA, 0x45, 0x31, 0xC0, 0xE8, 0x9D, 0xB6, 0x95, 0x04,
            ],
        ),
        clean: (0x4D_5A74, [0xE8, 0x77, 0xD2, 0xAF, 0x04]),
        built: 0x4D_5A79,
    },
    Builder {
        look: 0x10_284F,
        copy: (0x10_29D2, [0xE8, 0x09, 0x00, 0xED, 0x04]),
        // test ebp, ebp ; je built
        has_block: (0x10_29D7, &[0x85, 0xED, 0x74, 0x56]),
        block: (
            0x10_2A00,
            [
                0x48, 0x89, 0xDA, 0x45, 0x31, 0xC0, 0xE8, 0xE5, 0xE6, 0xD2, 0x04,
            ],
        ),
        clean: (0x10_2A2C, [0xE8, 0xBF, 0x02, 0xED, 0x04]),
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
/// Per table: whether a thread is writing it. Both builders share the tables
/// and their flags, and so the locks.
static WRITING: [AtomicBool; TABLES] = [const { AtomicBool::new(false) }; TABLES];
/// How often a thread found another one writing the table that it came to
/// write, and how often it went on without the lock after [`PATIENCE`].
static WAITS: AtomicU64 = AtomicU64::new(0);
static GAVE_UP: AtomicU64 = AtomicU64::new(0);
/// What the installed stubs do with one, for the log.
static COUNT_ONLY: AtomicBool = AtomicBool::new(false);

/// How long a thread waits for another's few stores. Only one that is not
/// given a processor can need this long.
const PATIENCE: Duration = Duration::from_millis(250);

/// A table's lock, held.
struct Held<'a>(&'a AtomicBool);

impl Held<'_> {
    /// `None` if another thread kept it for `patience`.
    fn take(lock: &AtomicBool, patience: Duration) -> Option<Held<'_>> {
        let free = || !lock.load(Relaxed) && !lock.swap(true, SeqCst);
        if free() {
            return Some(Held(lock));
        }
        WAITS.fetch_add(1, Relaxed);
        for _ in 0..1000 {
            std::hint::spin_loop();
            if free() {
                return Some(Held(lock));
            }
        }
        // The holder may be waiting for this processor.
        let since = Instant::now();
        while since.elapsed() < patience {
            if since.elapsed() < Duration::from_millis(1) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
            if free() {
                return Some(Held(lock));
            }
        }
        GAVE_UP.fetch_add(1, Relaxed);
        None
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.store(false, Release);
    }
}

/// The rest of a build from the copy on: `flag` is the table's, `block` is not
/// 0 if the table has a block of constants, `id` is its number.
extern "win64" fn write_once(context: usize, table: usize, flag: &AtomicU8, block: u32, id: usize) {
    let id = id & (TABLES - 1);
    // SAFETY: the title's own functions, called as the title calls them from
    // the place that the stub stands in for.
    let (copy, block_into, clean) = unsafe {
        (
            std::mem::transmute::<usize, extern "win64" fn(usize, usize)>(title(COPY)),
            std::mem::transmute::<usize, extern "win64" fn(usize, usize, usize)>(title(BLOCK)),
            std::mem::transmute::<usize, extern "win64" fn()>(title(CLEAN)),
        )
    };
    {
        let _held = Held::take(&WRITING[id], PATIENCE);
        if flag.load(Acquire) & 1 != 0 {
            COPIES[id].fetch_add(1, Relaxed);
        } else {
            copy(context, table);
            if block != 0 {
                block_into(context, table, 0);
            }
            // The title sets it again when the stub returns.
            flag.store(1, SeqCst);
        }
    }
    if block != 0 {
        clean();
    }
}

/// A stub in place of the graphics builder's call of [`COPY`]. The builder
/// keeps whether there is a block at `[rsp+24h]`, and reads it only right after
/// this call: 0 there takes it past its own calls, to where it sets the flag.
#[unsafe(naked)]
extern "win64" fn graphics_once() {
    core::arch::naked_asm!(
        "sub rsp, 56",
        "lea r8, [r15 + r12]",
        "mov r9d, dword ptr [rsp + 56 + 8 + 0x24]",
        "mov qword ptr [rsp + 32], r15",
        "call {write}",
        "add rsp, 56",
        "mov dword ptr [rsp + 8 + 0x24], 0",
        "ret",
        write = sym write_once,
    )
}

/// The compute builder's: it keeps the same in `ebp`.
#[unsafe(naked)]
extern "win64" fn compute_once() {
    core::arch::naked_asm!(
        "sub rsp, 56",
        "lea r8, [r15 + r12]",
        "mov r9d, ebp",
        "mov qword ptr [rsp + 32], r15",
        "call {write}",
        "add rsp, 56",
        "xor ebp, ebp",
        "ret",
        write = sym write_once,
    )
}

/// For either builder: counts a finished table and goes on to [`COPY`]. It
/// changes `rax`, `r10` and the flags, which neither the callee reads nor the
/// caller after it, and leaves the arguments and the stack alone.
#[unsafe(naked)]
extern "win64" fn copy_counted() {
    core::arch::naked_asm!(
        "mfence",
        "test byte ptr [r15 + r12], 1",
        "jz 2f",
        "mov eax, r15d",
        "and eax, {last}",
        "lea r10, [rip + {seen}]",
        "lock inc qword ptr [r10 + rax * 8]",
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

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let count = value.trim().eq_ignore_ascii_case("count");
    if !count && !is_on(value) {
        return Err(Refused::Value(format!("{value}: expected 1, 0 or count")));
    }
    for (b, once) in BUILDERS.iter().zip([graphics_once, compute_once]) {
        d.relies_on("shared table's flag", b.look, &LOOK)?;
        d.relies_on("shared table's flag set", b.built, &BUILT)?;
        d.relies_on("whether it has a block", b.has_block.0, b.has_block.1)?;
        d.relies_on("shared table's block", b.block.0, &b.block.1)?;
        d.relies_on("constants unchanged", b.clean.0, &b.clean.1)?;
        let hook = if count { copy_counted } else { once };
        let hook = hook as *const () as usize;
        d.retarget("shared table's views", b.copy.0, b.copy.1, hook)?;
    }
    COUNT_ONLY.store(count, Relaxed);
    Ok(if count {
        "only counted".into()
    } else {
        "one thread at a time, left alone once finished".into()
    })
}

fn report() -> String {
    let copies = COPIES.each_ref().map(|n| n.load(Relaxed));
    if COUNT_ONLY.load(Relaxed) {
        return line("written again (only counted)", &copies);
    }
    format!(
        "{}; {} waits for a thread that was writing one, {} of them given up",
        line("left alone", &copies),
        WAITS.load(Relaxed),
        GAVE_UP.load(Relaxed),
    )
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
    fn the_calls_go_to_the_titles_functions() {
        for b in &BUILDERS {
            let (at, code) = b.copy;
            let to = |code: &[u8], at: usize| {
                let i = insn::decode(code).unwrap();
                i.target(code, at as u64).unwrap() as usize
            };
            assert_eq!(to(&code, at), COPY);
            assert_eq!(to(&b.block.1[6..], b.block.0 + 6), BLOCK);
            assert_eq!(to(&b.clean.1, b.clean.0), CLEAN);
            // No block: past both of them, to where the flag is set.
            let (test, jump) = b.has_block.1.split_at(b.has_block.1.len() - 2);
            assert_eq!(b.has_block.0, at + 5);
            assert_eq!(to(jump, b.has_block.0 + test.len()), b.built);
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

    /// What the stand-ins for the title's functions saw: which one, its three
    /// arguments, and the stack pointer.
    static CALLED: Mutex<Vec<[u64; 5]>> = Mutex::new(Vec::new());

    extern "win64" fn called(which: u64, rcx: u64, rdx: u64, r8: u64, rsp: u64) {
        CALLED.lock().unwrap().push([which, rcx, rdx, r8, rsp]);
    }

    /// In place of the title's function number `$which`: notes the call.
    macro_rules! stand_in {
        ($name:ident, $which:literal) => {
            #[unsafe(naked)]
            extern "win64" fn $name() {
                core::arch::naked_asm!(
                    "mov rax, rsp",
                    "sub rsp, 40",
                    "mov [rsp + 32], rax",
                    "mov r9, r8",
                    "mov r8, rdx",
                    "mov rdx, rcx",
                    concat!("mov ecx, ", $which),
                    "call {called}",
                    "add rsp, 40",
                    "ret",
                    called = sym called,
                )
            }
        };
    }
    stand_in!(copy_noted, 1);
    stand_in!(block_noted, 2);
    stand_in!(clean_noted, 3);

    /// A title with these three functions and nothing else. `BASE` is one for
    /// the process: the guard keeps the tests that run stubs apart, and no
    /// other test runs code that reads it.
    fn title_of(copy: usize, block: usize, clean: usize) -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        let guard = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let mut code = vec![0xCCu8; CLEAN + 16 - BLOCK];
        for (at, to) in [(COPY, copy), (BLOCK, block), (CLEAN, clean)] {
            let at = at - BLOCK;
            code[at..at + 14].copy_from_slice(&super::super::plan::far_jump(to));
        }
        super::super::set_title(super::super::exec::leak(&code).wrapping_sub(BLOCK));
        CALLED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        guard
    }

    /// Calls `stub` as a builder does, with `block` where each of the two
    /// builders keeps it. Returns the registers that a callee keeps (`rbx rsi
    /// rdi r12 r13 r14 r15 rsp xmm6`) and the two places of `block`, before
    /// and after.
    fn call(
        stub: extern "win64" fn(),
        id: u64,
        flags: *const u8,
        block: u32,
    ) -> [([u64; 9], [u64; 2]); 2] {
        let mut out = [[0u64; 11]; 2];
        // SAFETY: the stub and its targets keep to the ABI, which is what is
        // checked. Everything a callee may change is declared or pushed.
        unsafe {
            std::arch::asm!(
                "push rbx", "push rbp", "push r12", "push r15",
                "mov r15, rax", "mov r12, rcx",
                "mov rbx, rsp", "mov ebp, edx",
                "mov rsi, 0x3333", "mov rdi, 0x4444", "mov r13, 0x6666",
                "movq xmm6, r13",
                "and rsp, -16", "sub rsp, 48",
                "mov dword ptr [rsp + 0x20], 0x5555",
                "mov dword ptr [rsp + 0x24], edx",
                "mov dword ptr [rsp + 0x28], 0x7777",
                "mov [r14 + 0], rbx", "mov [r14 + 8], rsi",
                "mov [r14 + 16], rdi", "mov [r14 + 24], r12",
                "mov [r14 + 32], r13", "mov [r14 + 40], r14",
                "mov [r14 + 48], r15", "mov [r14 + 56], rsp",
                "movq [r14 + 64], xmm6",
                "mov [r14 + 72], rdx", "mov [r14 + 80], rbp",
                "mov rcx, 0xC0", "mov rdx, 0xD0",
                "call r11",
                "mov [r14 + 88], rbx", "mov [r14 + 96], rsi",
                "mov [r14 + 104], rdi", "mov [r14 + 112], r12",
                "mov [r14 + 120], r13", "mov [r14 + 128], r14",
                "mov [r14 + 136], r15", "mov [r14 + 144], rsp",
                "movq [r14 + 152], xmm6",
                "mov eax, dword ptr [rsp + 0x24]",
                "mov [r14 + 160], rax", "mov [r14 + 168], rbp",
                // Its neighbours on the stack are as they were.
                "xor dword ptr [rsp + 0x20], 0x5555",
                "xor dword ptr [rsp + 0x28], 0x7777",
                "mov eax, dword ptr [rsp + 0x20]",
                "or eax, dword ptr [rsp + 0x28]",
                "mov rsp, rbx",
                "pop r15", "pop r12", "pop rbp", "pop rbx",
                inout("rax") id => _,
                inout("rcx") flags => _,
                inout("rdx") u64::from(block) => _,
                in("r14") out.as_mut_ptr(),
                inout("r11") stub => _,
                out("r8") _, out("r9") _, out("r10") _,
                out("rsi") _, out("rdi") _, out("r13") _,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                out("xmm4") _, out("xmm5") _, out("xmm6") _,
            );
        }
        out.map(|o| (o[..9].try_into().unwrap(), [o[9], o[10]]))
    }

    /// Clear flag: the copy, and the block if there is one, with the title's
    /// arguments, then the flag. Set: neither. Either way the builder is told
    /// that there is no block, and finds its registers as they were.
    #[test]
    fn serial_a_stub_writes_a_table_whole_or_not_at_all() {
        let _one = title_of(
            copy_noted as *const () as usize,
            block_noted as *const () as usize,
            clean_noted as *const () as usize,
        );
        let stubs: [(extern "win64" fn(), usize); 2] = [(graphics_once, 0), (compute_once, 1)];
        for (stub, keeps) in stubs {
            // Bits other than the first mean nothing.
            for (flag, id) in [(0u8, 0x3Cu64), (1, 0x3C), (0xFE, 5), (0xFF, 61)] {
                for block in [0u32, 1 << 28] {
                    let mut flags = [!flag; 62];
                    flags[id as usize] = flag;
                    let before = COPIES[id as usize].load(Relaxed);
                    CALLED.lock().unwrap().clear();
                    let [(kept, _), (after, told)] = call(stub, id, flags.as_ptr(), block);
                    let of = format!("flag {flag:#x}, block {block:#x}, stub {keeps}");
                    assert_eq!(kept, after, "{of}");
                    assert_eq!(told[keeps], 0, "{of}");
                    assert_eq!(told[1 - keeps], u64::from(block), "{of}: not its own");
                    let set = flag & 1 != 0;
                    let calls = CALLED.lock().unwrap().clone();
                    let mut want = Vec::new();
                    if !set {
                        want.push(vec![1, 0xC0, 0xD0]);
                    }
                    if !set && block != 0 {
                        want.push(vec![2, 0xC0, 0xD0, 0]);
                    }
                    if block != 0 {
                        want.push(vec![3]);
                    }
                    assert_eq!(calls.len(), want.len(), "{of}: {calls:x?}");
                    for (call, want) in calls.iter().zip(&want) {
                        assert_eq!(call[..want.len()], want[..], "{of}");
                        // As right after a call from an aligned stack.
                        assert_eq!(call[4] % 16, 8, "{of}");
                    }
                    let met = COPIES[id as usize].load(Relaxed) - before;
                    assert_eq!(met, u64::from(set), "{of}");
                    assert_eq!(flags[id as usize], if set { flag } else { 1 }, "{of}");
                    assert!(!WRITING[id as usize].load(Relaxed), "{of}: still locked");
                    let others = (0..62).filter(|&i| i != id as usize);
                    assert!(others.into_iter().all(|i| flags[i] == !flag), "{of}");
                }
            }
        }
    }

    /// The counting stub always goes on to the copy, as the title called it.
    #[test]
    fn serial_the_counting_stub_only_counts() {
        let _one = title_of(copy_noted as *const () as usize, 0, 0);
        for (flag, id) in [(0u8, 0x3Cu64), (1, 0x3C), (0xFE, 5), (0xFF, 61)] {
            let mut flags = [!flag; 62];
            flags[id as usize] = flag;
            let before = COPIES[id as usize].load(Relaxed);
            CALLED.lock().unwrap().clear();
            let [(kept, was), (after, told)] = call(copy_counted, id, flags.as_ptr(), 4);
            assert_eq!((kept, was), (after, told), "flag {flag:#x}");
            let calls = CALLED.lock().unwrap().clone();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0][..3], [1, 0xC0, 0xD0]);
            // The return address, and below it the caller's stack.
            assert_eq!(calls[0][4], kept[7] - 8);
            let met = COPIES[id as usize].load(Relaxed) - before;
            assert_eq!(met, u64::from(flag & 1 != 0), "flag {flag:#x}");
            assert_eq!(flags[id as usize], flag, "the flag is only read");
        }
    }

    /// A table of the race below: what a list that has it bound reads.
    #[repr(C)]
    struct Shared {
        view: AtomicU64,
        block: AtomicU64,
    }

    /// The thread's own mark, in both places, as the context `rcx`.
    extern "win64" fn race_copy(mark: u64, table: &Shared) {
        table.view.store(mark, SeqCst);
        // As the title's: the block is unbound, so its slot becomes null.
        table.block.store(0, SeqCst);
        std::thread::yield_now();
    }
    extern "win64" fn race_block(mark: u64, table: &Shared, _: usize) {
        table.block.store(mark, SeqCst);
    }
    extern "win64" fn race_clean() {}

    /// Many threads come to the same table at once, again and again, some of
    /// them through each builder's stub. Once any of them has it bound it is
    /// whole, from one thread, and nobody writes it again.
    #[test]
    fn serial_threads_that_race_leave_one_whole_table() {
        const THREADS: u64 = 6;
        const ROUNDS: usize = 3000;
        const ID: usize = 0x3B;
        let _one = title_of(
            race_copy as *const () as usize,
            race_block as *const () as usize,
            race_clean as *const () as usize,
        );
        let gave_up = GAVE_UP.load(Relaxed);
        let met = COPIES[ID].load(Relaxed);
        let flag = AtomicU8::new(0);
        let table = Shared {
            view: AtomicU64::new(0),
            block: AtomicU64::new(0),
        };
        let start = std::sync::Barrier::new(THREADS as usize);
        std::thread::scope(|s| {
            for thread in 0..THREADS {
                let (flag, table, start) = (&flag, &table, &start);
                s.spawn(move || {
                    for round in 0..ROUNDS {
                        if start.wait().is_leader() {
                            flag.store(0, SeqCst);
                        }
                        start.wait();
                        let mark = 1 + thread + THREADS * round as u64;
                        let at: *const Shared = table;
                        write_once(mark as usize, at as usize, flag, 1, ID);
                        // Bound now: the same for as long as it is looked at.
                        let first = table.view.load(SeqCst);
                        for _ in 0..50 {
                            assert_ne!(first, 0);
                            assert_eq!(table.view.load(SeqCst), first);
                            assert_eq!(table.block.load(SeqCst), first);
                            std::hint::spin_loop();
                        }
                        assert_eq!((first - 1) / THREADS, round as u64);
                    }
                });
            }
        });
        // One thread wrote it in each round, all others left it alone.
        let left = COPIES[ID].load(Relaxed) - met;
        assert_eq!(left, (THREADS - 1) * ROUNDS as u64);
        assert_eq!(GAVE_UP.load(Relaxed), gave_up);
    }

    /// A thread that is never let in goes on after its patience, and does not
    /// free the lock that it does not have.
    #[test]
    fn serial_nobody_waits_for_ever() {
        // Its counts are not the race's above.
        let _one = title_of(0, 0, 0);
        let lock = AtomicBool::new(false);
        let holder = Held::take(&lock, PATIENCE).unwrap();
        let gave_up = GAVE_UP.load(Relaxed);
        let since = Instant::now();
        assert!(Held::take(&lock, Duration::from_millis(5)).is_none());
        assert!(since.elapsed() >= Duration::from_millis(5));
        assert_eq!(GAVE_UP.load(Relaxed) - gave_up, 1);
        assert!(lock.load(Relaxed));
        drop(holder);
        assert!(Held::take(&lock, PATIENCE).is_some());
        assert!(!lock.load(Relaxed));
    }
}
