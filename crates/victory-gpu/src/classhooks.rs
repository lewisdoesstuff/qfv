//! `VICTORY_CLASS_HOOKS=1` (off; stage 3 §5b, reaudit's
//! hooks-0x2404-2026-11-29.md): the title's writes into stage 3's moved
//! class (0x2404 views) told by hooks at its write sites, instead of found
//! by the guards' faults.
//!
//! The CPU writes three structures in the class (run 765's census): a pool
//! of 48-byte elements (A), a block heap of 16-byte granules (B) and per-slot
//! index lists (C). Each site below is patched to reach a stub of ours that
//! does what the site did and then notes the bytes written:
//!
//! - A2, the element filled (+0x4f3f733, the fill caller's jump to its
//!   epilogue): the element's 48 bytes, `[rsi, rsi + 0x30)`.
//! - B1, a block allocated (the five calls to +0xf9f00): the block, noted at
//!   once and again at the next flush (its routine fills it just after, and
//!   small sizes are copied inline, +0x4f96964 and +0x4f96975).
//! - B2, a block filled by memcpy (+0x4f96741, +0x249a929, +0x4f66a8e, and
//!   the tail jump at +0x4f96994): `[rcx, rcx + r8)`.
//! - B4, one index of a block heap table changed (the tail jumps at
//!   +0x1280a45 and +0x4f668d3 to +0x4f669b0): the table.
//! - C, an index list's append (+0x50ebb7d, +0x50ebc5f, 9 bytes each): the
//!   dword stored.
//!
//! A note is lock-free: it marks the 64 KiB blocks it touches written
//! (`crate::writeback`'s dirty bits, which `crate::watch`'s `drain_clwb`
//! turns into the guards' "opened", and S3.1 into a push of the page) and
//! hooked. A hooked block of the class is left unguarded when it is armed
//! ([`left_block`]), but for one in 16, which keeps its guard: a fault there
//! is checked against the notes ([`faulted`], the line's coverage). The
//! pool's drain (+0x5244d50) and initialisation (+0xcc0f80) write only the
//! links of free elements, which the card never reads: their faults are
//! counted as known, and their writes on unguarded blocks reach nobody.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The guards' unit.
const BLOCK: usize = 64 << 10;
/// Blocks under the title-VA table's span (2^37).
const BLOCKS: usize = 1 << 21;

/// What a site is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// A rel32 jump in the middle of a function: every register kept.
    A2,
    /// A call (or tail jump) to the block heap's allocate.
    B1,
    /// A call (or tail jump) to memcpy.
    B2,
    /// A tail jump to the one-index change.
    B4,
    /// The index list append's 9 bytes, the first and second site.
    C1,
    C2,
    /// Descriptor tables (`VICTORY_TABLE_HOOKS=1`): a 32-byte record stored
    /// into a draw's or dispatch's table by the graphics filler
    /// (+0x4d9efd0, three loops) or the compute one (+0x4eec8e0, three);
    /// the index into [`RECORD_STUBS`].
    Record(usize),
    /// The 128-byte table copy in +0x4d9f200 (its last two stores).
    Record128,
    /// A copier's call to memcpy (+0x4d9f200, +0x4d9f510): records.
    RecordCopy,
    /// Descriptor homes (`VICTORY_HOMES`, step 1): a call of a table filler
    /// (through its thunk, `rcx` the context, `rdx` the layout with the
    /// count at `word [rdx + 8]`, `r8` the table): the table is homed when
    /// the filler returns (`crate::descriptor::host::homes::filled`).
    Filler,
}

impl Kind {
    /// The descriptor-table set (`VICTORY_TABLE_HOOKS`), not the class's.
    pub fn table(self) -> bool {
        matches!(self, Kind::Record(_) | Kind::Record128 | Kind::RecordCopy)
    }
}

const KINDS: [&str; 5] = [
    "A2 element",
    "B1 block",
    "B2 memcpy",
    "B4 index",
    "C append",
];

/// A patch point: its image offset, kind and the bytes there (compared
/// before it is patched; game_scarlett_master.exe 1.0.2.1).
pub struct Hook {
    pub at: usize,
    pub kind: Kind,
    pub bytes: &'static [u8],
}

const C_BYTES: &[u8] = &[0x4e, 0x8b, 0x44, 0xc1, 0x28, 0x41, 0x89, 0x14, 0xb0];

pub const HOOKS: [Hook; 26] = [
    Hook {
        at: 0x4f3f733,
        kind: Kind::A2,
        bytes: &[0xe9, 0x1a, 0xff, 0xff, 0xff],
    },
    Hook {
        at: 0x4f96713,
        kind: Kind::B1,
        bytes: &[0xe8, 0xe8, 0x37, 0x16, 0xfb],
    },
    Hook {
        at: 0x4f9676b,
        kind: Kind::B1,
        bytes: &[0xe8, 0x90, 0x37, 0x16, 0xfb],
    },
    Hook {
        at: 0x4f66a65,
        kind: Kind::B1,
        bytes: &[0xe8, 0x96, 0x34, 0x19, 0xfb],
    },
    Hook {
        at: 0x249a8f7,
        kind: Kind::B1,
        bytes: &[0xe8, 0x04, 0xf6, 0xc5, 0xfd],
    },
    Hook {
        at: 0x4f969d3,
        kind: Kind::B1,
        bytes: &[0xe8, 0x28, 0x35, 0x16, 0xfb],
    },
    Hook {
        at: 0x4f96741,
        kind: Kind::B2,
        bytes: &[0xe8, 0x1a, 0x9e, 0xfa, 0x00],
    },
    Hook {
        at: 0x249a929,
        kind: Kind::B2,
        bytes: &[0xe8, 0x32, 0x5c, 0xaa, 0x03],
    },
    Hook {
        at: 0x4f66a8e,
        kind: Kind::B2,
        bytes: &[0xe8, 0xcd, 0x9a, 0xfd, 0x00],
    },
    Hook {
        at: 0x4f96994,
        kind: Kind::B2,
        bytes: &[0xe9, 0xc7, 0x9b, 0xfa, 0x00],
    },
    Hook {
        at: 0x1280a45,
        kind: Kind::B4,
        bytes: &[0xe9, 0x66, 0x5f, 0xce, 0x03],
    },
    Hook {
        at: 0x4f668d3,
        kind: Kind::B4,
        bytes: &[0xe9, 0xd8, 0x00, 0x00, 0x00],
    },
    Hook {
        at: 0x50ebb7d,
        kind: Kind::C1,
        bytes: C_BYTES,
    },
    Hook {
        at: 0x50ebc5f,
        kind: Kind::C2,
        bytes: C_BYTES,
    },
    // Descriptor tables (xmem review §3, §5.1; our own disassembly): the
    // record stores, each the one `vmovups ymmword ptr [base+index], ymm0`.
    Hook {
        at: 0x4d9f059,
        kind: Kind::Record(0),
        bytes: &[0xc5, 0xfc, 0x11, 0x04, 0x31],
    },
    Hook {
        at: 0x4d9f117,
        kind: Kind::Record(1),
        bytes: &[0xc5, 0xfc, 0x11, 0x04, 0x31],
    },
    Hook {
        at: 0x4d9f1a8,
        kind: Kind::Record(2),
        bytes: &[0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x31],
    },
    Hook {
        at: 0x4eec968,
        kind: Kind::Record(3),
        bytes: &[0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01],
    },
    Hook {
        at: 0x4eeca12,
        kind: Kind::Record(4),
        bytes: &[0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x07],
    },
    Hook {
        at: 0x4eeca8d,
        kind: Kind::Record(5),
        bytes: &[0xc4, 0x81, 0x7c, 0x11, 0x04, 0x02],
    },
    // The 128-byte copy's last two stores ([rbx+0x20], [rbx]); the window
    // ends at +0x4d9f272, a jump target.
    Hook {
        at: 0x4d9f269,
        kind: Kind::Record128,
        bytes: &[0xc5, 0xfc, 0x11, 0x4b, 0x20, 0xc5, 0xfc, 0x11, 0x03],
    },
    Hook {
        at: 0x4d9f386,
        kind: Kind::RecordCopy,
        bytes: &[0xe8, 0xd5, 0x11, 0x1a, 0x01],
    },
    Hook {
        at: 0x4d9f54c,
        kind: Kind::RecordCopy,
        bytes: &[0xe8, 0x0f, 0x10, 0x1a, 0x01],
    },
    // Descriptor homes (rt's design §9.3; our own read of the image): the
    // only calls of the two fillers' thunks, after `mov rcx, rsi; mov rdx,
    // r12; mov r8, r13/r15`: graphics (+0x4d9efc0) twice, compute
    // (+0x4eec8d0) once.
    Hook {
        at: 0x321d3,
        kind: Kind::Filler,
        bytes: &[0xe8, 0xe8, 0xcd, 0xd6, 0x04],
    },
    Hook {
        at: 0x248c413,
        kind: Kind::Filler,
        bytes: &[0xe8, 0xa8, 0x2b, 0x91, 0x02],
    },
    Hook {
        at: 0x248c7d3,
        kind: Kind::Filler,
        bytes: &[0xe8, 0xf8, 0x00, 0xa6, 0x02],
    },
];

/// Where A2 and the C sites go back to (image offsets).
const A2_BACK_AT: usize = 0x4f3f652;
const C1_BACK_AT: usize = 0x50ebb86;
const C2_BACK_AT: usize = 0x50ebc68;
/// Where the record sites go back to: after each store, after the 128-byte
/// copy's window.
const RECORD_BACK_AT: [usize; 6] = [
    0x4d9f05e, 0x4d9f11c, 0x4d9f1ae, 0x4eec96e, 0x4eeca18, 0x4eeca93,
];
const RECORD128_BACK_AT: usize = 0x4d9f272;
static RB0: AtomicUsize = AtomicUsize::new(0);
static RB1: AtomicUsize = AtomicUsize::new(0);
static RB2: AtomicUsize = AtomicUsize::new(0);
static RB3: AtomicUsize = AtomicUsize::new(0);
static RB4: AtomicUsize = AtomicUsize::new(0);
static RB5: AtomicUsize = AtomicUsize::new(0);
static RECORD_BACK: [&AtomicUsize; 6] = [&RB0, &RB1, &RB2, &RB3, &RB4, &RB5];
static RECORD128_BACK: AtomicUsize = AtomicUsize::new(0);
/// Known CPU-only writers of the class (links of free elements): the pool's
/// drain and initialisation, [start, end) by .pdata.
const KNOWN: [(usize, usize); 2] = [(0x5244d50, 0x5245198), (0xcc0f80, 0xcc13a9)];

static A2_BACK: AtomicUsize = AtomicUsize::new(0);
static C1_BACK: AtomicUsize = AtomicUsize::new(0);
static C2_BACK: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);

/// Whether the class's hooks are asked for (`VICTORY_CLASS_HOOKS=1`; off).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLASS_HOOKS").is_some_and(|v| v == "1"))
}

/// Whether the descriptor tables' hooks are asked for
/// (`VICTORY_TABLE_HOOKS=1`; off).
pub fn table_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_HOOKS").is_some_and(|v| v == "1"))
}

/// Whether site `h` is to be patched.
pub fn wanted(h: &Hook) -> bool {
    if h.kind == Kind::Filler {
        crate::descriptor::host::homes::launch_on()
    } else if h.kind.table() {
        table_on()
    } else {
        on()
    }
}

/// Whether any site is to be patched (the loader asks before
/// [`patches`]).
pub fn any() -> bool {
    on() || table_on() || crate::descriptor::host::homes::launch_on()
}

/// The class's sites (the rest of [`HOOKS`] are the tables').
const CLASS_SITES: u32 = 14;
const TABLE_SITES: u32 = 9;

/// Sites patched (the loader's `Done`): the class's, the tables'.
static PATCHED: AtomicU32 = AtomicU32::new(0);
static TABLE_PATCHED: AtomicU32 = AtomicU32::new(0);
/// Every table site patched: the record notes count.
static TABLE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// All sites patched and the class moved: notes count, hooked blocks are
/// left unguarded.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether hooked blocks are left to the hooks (every site patched, and the
/// class on the table).
pub(crate) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

/// The code to write at each of [`HOOKS`] for an image at `base` of `size`
/// bytes, with the trampolines it reaches made near it; `None` (said why)
/// if no memory near the image could be had.
pub fn patches(base: usize, size: usize) -> Option<Vec<Option<Vec<u8>>>> {
    BASE.store(base, Relaxed);
    A2_BACK.store(base + A2_BACK_AT, Relaxed);
    C1_BACK.store(base + C1_BACK_AT, Relaxed);
    C2_BACK.store(base + C2_BACK_AT, Relaxed);
    for (b, at) in RECORD_BACK.iter().zip(RECORD_BACK_AT) {
        b.store(base + at, Relaxed);
    }
    RECORD128_BACK.store(base + RECORD128_BACK_AT, Relaxed);
    const SLOT: usize = 32;
    let page = near(base, size, HOOKS.len() * SLOT)?;
    let mut out = Vec::with_capacity(HOOKS.len());
    for (i, h) in HOOKS.iter().enumerate() {
        if !wanted(h) {
            out.push(None);
            continue;
        }
        let t = page + i * SLOT;
        let site = base + h.at;
        let stub: usize = match h.kind {
            Kind::A2 => stub_a2 as usize,
            Kind::B1 => stub_b1 as usize,
            Kind::B2 => stub_b2 as usize,
            Kind::B4 => stub_b4 as usize,
            Kind::C1 => stub_c1 as usize,
            Kind::C2 => stub_c2 as usize,
            Kind::Record(k) => RECORD_STUBS[k] as usize,
            Kind::Record128 => stub_r128 as usize,
            Kind::RecordCopy => stub_rcopy as usize,
            Kind::Filler => stub_filler as usize,
        };
        // The trampoline: for a call or tail jump, the original target in
        // r11 (dead at a call), then to the stub; elsewhere straight to it.
        let mut tramp = Vec::with_capacity(SLOT);
        if matches!(
            h.kind,
            Kind::B1 | Kind::B2 | Kind::B4 | Kind::RecordCopy | Kind::Filler
        ) {
            let rel = i32::from_le_bytes(h.bytes[1..5].try_into().ok()?);
            let target = (site as i64 + 5 + i64::from(rel)) as u64;
            tramp.extend_from_slice(&[0x49, 0xbb]);
            tramp.extend_from_slice(&target.to_le_bytes());
        }
        tramp.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
        tramp.extend_from_slice(&(stub as u64).to_le_bytes());
        // SAFETY: our own page, read-write-execute, `SLOT` bytes a site.
        unsafe { std::ptr::copy_nonoverlapping(tramp.as_ptr(), t as *mut u8, tramp.len()) };
        let from = site + 5;
        let rel = i64::try_from(t).ok()? - i64::try_from(from).ok()?;
        let Ok(rel) = i32::try_from(rel) else {
            tracing::warn!(
                site = format_args!("{site:#x}"),
                "class hooks: trampoline out of reach"
            );
            return None;
        };
        // A call or jump keeps its opcode; a run of instructions becomes a
        // jump (what is left of the run is never reached).
        let mut code = vec![if matches!(
            h.kind,
            Kind::B1 | Kind::B2 | Kind::B4 | Kind::A2 | Kind::RecordCopy | Kind::Filler
        ) {
            h.bytes[0]
        } else {
            0xe9
        }];
        code.extend_from_slice(&rel.to_le_bytes());
        code.resize(h.bytes.len(), 0xcc);
        out.push(Some(code));
    }
    // SAFETY: flushing our own page's lines.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            page as *const _,
            HOOKS.len() * SLOT,
        );
    }
    Some(out)
}

/// Read-write-execute memory of at least `len` bytes within reach of a
/// rel32 from anywhere in `[base, base + size)`.
fn near(base: usize, size: usize, len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    let len = len.div_ceil(BLOCK) * BLOCK;
    let above = (base + size).div_ceil(BLOCK) * BLOCK;
    // Within 1 GiB either side: every site is within 2 GiB of it.
    for k in 0..(1usize << 30) / BLOCK {
        for at in [above + k * BLOCK, base.checked_sub((k + 1) * BLOCK)?] {
            // SAFETY: asks for free address space; nothing is overwritten.
            let got = unsafe {
                VirtualAlloc(
                    at as *const _,
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                )
            };
            if got as usize == at {
                return Some(at);
            }
        }
    }
    tracing::warn!("class hooks: no memory near the image for the trampolines");
    None
}

/// The loader's word on site `i` of [`HOOKS`].
pub fn said(i: usize, done: &str) {
    let h = &HOOKS[i];
    if h.kind == Kind::Filler {
        crate::descriptor::host::homes::site_said(done.ends_with("Done"));
        tracing::info!(
            done,
            at = format_args!("{:#x}", h.at),
            "a descriptor table filler's call hooked (VICTORY_HOMES)"
        );
        return;
    }
    if done.ends_with("Done") {
        if h.kind.table() {
            if TABLE_PATCHED.fetch_add(1, Relaxed) + 1 == TABLE_SITES {
                TABLE_ACTIVE.store(true, Relaxed);
            }
        } else if PATCHED.fetch_add(1, Relaxed) + 1 == CLASS_SITES && crate::s31::class_on() {
            ACTIVE.store(true, Relaxed);
        }
    }
    tracing::info!(
        done,
        at = format_args!("{:#x}", h.at),
        kind = ?h.kind,
        "a write site of stage 3's class hooked (VICTORY_CLASS_HOOKS=1)"
    );
}

/// Blocks a hook has noted (one bit each).
static HOOKED: [AtomicU64; BLOCKS / 64] = [const { AtomicU64::new(0) }; BLOCKS / 64];
/// B1's blocks, to be noted again at the next flush.
static AGAIN: [AtomicU64; BLOCKS / 64] = [const { AtomicU64::new(0) }; BLOCKS / 64];
static AGAIN_SUMMARY: [AtomicU64; BLOCKS / 64 / 64] =
    [const { AtomicU64::new(0) }; BLOCKS / 64 / 64];
/// The kept-guarded blocks (one in 16): the flush they were last noted at.
static NOTED: [AtomicU32; BLOCKS / 16] = [const { AtomicU32::new(0) }; BLOCKS / 16];

/// Since the last line: calls and bytes by [`KINDS`]; blocks newly hooked;
/// notes outside the span.
static CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static NEWLY: AtomicU64 = AtomicU64::new(0);
static OUTSIDE: AtomicU64 = AtomicU64::new(0);
/// Since the start: blocks hooked.
static HOOKED_ALL: AtomicU64 = AtomicU64::new(0);
/// Since the last line: blocks left unguarded when armed.
pub(crate) static LEFT: AtomicU64 = AtomicU64::new(0);

fn bit(map: &[AtomicU64], b: usize) -> bool {
    map[b / 64].load(Relaxed) & (1 << (b % 64)) != 0
}

/// Whether a hook has noted block `b`.
pub(crate) fn hooked(b: usize) -> bool {
    b < BLOCKS && bit(&HOOKED, b)
}

/// Whether armed block `block` is left to the hooks: hooked, in the class,
/// not one of the one in 16 kept guarded.
pub(crate) fn left_block(block: usize) -> bool {
    active()
        && !block.is_multiple_of(16)
        && hooked(block)
        && crate::s31::in_class((block * BLOCK) as u64)
}

fn note(kind: usize, start: usize, len: usize) {
    CALLS[kind].fetch_add(1, Relaxed);
    BYTES[kind].fetch_add(len as u64, Relaxed);
    if len == 0 || !active() {
        return;
    }
    let (first, last) = (start / BLOCK, (start + len - 1) / BLOCK);
    if last >= BLOCKS || last - first > 64 {
        OUTSIDE.fetch_add(1, Relaxed);
        return;
    }
    let flush = crate::s31::flushes() as u32;
    for b in first..=last {
        let w = &HOOKED[b / 64];
        let m = 1u64 << (b % 64);
        if w.load(Relaxed) & m == 0 && w.fetch_or(m, Relaxed) & m == 0 {
            NEWLY.fetch_add(1, Relaxed);
            HOOKED_ALL.fetch_add(1, Relaxed);
        }
        if b.is_multiple_of(16) {
            NOTED[b / 16].store(flush, Relaxed);
        }
    }
    crate::writeback::mark_dirty(start, len);
}

extern "C" fn note_a2(start: usize, len: usize) {
    note(0, start, len);
}

/// B1: `out` holds {block, 0} as the allocate wrote it, for `bytes`.
extern "C" fn note_b1(out: usize, bytes: usize) {
    if out == 0 {
        return;
    }
    // SAFETY: the allocate's out pointer (the caller's stack).
    let block = unsafe { (out as *const usize).read_unaligned() };
    let len = (bytes + 15) & !15;
    note(1, block, len);
    if active() && len > 0 && block / BLOCK < BLOCKS {
        for b in block / BLOCK..=(block + len - 1) / BLOCK {
            if b < BLOCKS {
                AGAIN[b / 64].fetch_or(1 << (b % 64), Relaxed);
                AGAIN_SUMMARY[b / 64 / 64].fetch_or(1 << ((b / 64) % 64), Relaxed);
            }
        }
    }
}

extern "C" fn note_b2(dst: usize, len: usize) {
    note(2, dst, len);
}

/// B4: after +0x4f669b0(this, slot), the table it changed: entry =
/// [this+0x30] + 16 · byte[[[this]]]; block = [entry]; length = 4 ·
/// byte[[this] + 0xcfd].
extern "C" fn note_b4(this: usize) {
    if this == 0 {
        return;
    }
    // SAFETY: the title's object, as +0x4f669b0 itself reads it.
    unsafe {
        let tbl = ((this + 0x30) as *const usize).read_unaligned();
        if tbl == 0 {
            CALLS[3].fetch_add(1, Relaxed);
            return;
        }
        let c = (this as *const usize).read_unaligned();
        let d = (c as *const usize).read_unaligned();
        let idx = usize::from((d as *const u8).read());
        let entry = tbl + 16 * idx;
        let block = (entry as *const usize).read_unaligned();
        let len = 4 * usize::from(((c + 0xcfd) as *const u8).read());
        note(3, block, len);
    }
}

extern "C" fn note_c(start: usize, len: usize) {
    note(4, start, len);
}

/// Call-like sites: r11 the original target, the stack as at its entry.
/// The target runs with the arguments as given; then the note; its rax
/// comes back.
macro_rules! call_stub {
    ($name:ident, $save:literal, $args:literal, $note:ident) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "push rbx",
                "push rsi",
                "push rdi",
                "sub rsp, 0x20",
                $save,
                "call r11",
                "mov rdi, rax",
                $args,
                "call {note}",
                "mov rax, rdi",
                "add rsp, 0x20",
                "pop rdi",
                "pop rsi",
                "pop rbx",
                "ret",
                note = sym $note,
            );
        }
    };
}
call_stub!(
    stub_b1,
    "mov rbx, rcx\nmov rsi, rdx",
    "mov rcx, rbx\nmov rdx, rsi",
    note_b1
);
call_stub!(
    stub_b2,
    "mov rbx, rcx\nmov rsi, r8",
    "mov rcx, rbx\nmov rdx, rsi",
    note_b2
);
call_stub!(stub_b4, "mov rbx, rcx", "mov rcx, rbx", note_b4);

/// Mid-function sites: `$pre` (the site's own instructions), then every
/// general register but rsp, the flags and ymm0-15 kept around the note
/// (`$args` sets rcx and rdx from the title's registers), then back.
macro_rules! mid_stub {
    ($name:ident, $pre:literal, $args:literal, $note:ident, $back:ident) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                $pre,
                "pushfq",
                "push rax",
                "push rcx",
                "push rdx",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push rbp",
                "mov rbp, rsp",
                "and rsp, -32",
                "sub rsp, 0x220",
                "vmovdqu [rsp + 0x20], ymm0",
                "vmovdqu [rsp + 0x40], ymm1",
                "vmovdqu [rsp + 0x60], ymm2",
                "vmovdqu [rsp + 0x80], ymm3",
                "vmovdqu [rsp + 0xa0], ymm4",
                "vmovdqu [rsp + 0xc0], ymm5",
                "vmovdqu [rsp + 0xe0], ymm6",
                "vmovdqu [rsp + 0x100], ymm7",
                "vmovdqu [rsp + 0x120], ymm8",
                "vmovdqu [rsp + 0x140], ymm9",
                "vmovdqu [rsp + 0x160], ymm10",
                "vmovdqu [rsp + 0x180], ymm11",
                "vmovdqu [rsp + 0x1a0], ymm12",
                "vmovdqu [rsp + 0x1c0], ymm13",
                "vmovdqu [rsp + 0x1e0], ymm14",
                "vmovdqu [rsp + 0x200], ymm15",
                $args,
                "call {note}",
                "vmovdqu ymm0, [rsp + 0x20]",
                "vmovdqu ymm1, [rsp + 0x40]",
                "vmovdqu ymm2, [rsp + 0x60]",
                "vmovdqu ymm3, [rsp + 0x80]",
                "vmovdqu ymm4, [rsp + 0xa0]",
                "vmovdqu ymm5, [rsp + 0xc0]",
                "vmovdqu ymm6, [rsp + 0xe0]",
                "vmovdqu ymm7, [rsp + 0x100]",
                "vmovdqu ymm8, [rsp + 0x120]",
                "vmovdqu ymm9, [rsp + 0x140]",
                "vmovdqu ymm10, [rsp + 0x160]",
                "vmovdqu ymm11, [rsp + 0x180]",
                "vmovdqu ymm12, [rsp + 0x1a0]",
                "vmovdqu ymm13, [rsp + 0x1c0]",
                "vmovdqu ymm14, [rsp + 0x1e0]",
                "vmovdqu ymm15, [rsp + 0x200]",
                "mov rsp, rbp",
                "pop rbp",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rdx",
                "pop rcx",
                "pop rax",
                "popfq",
                "jmp qword ptr [rip + {back}]",
                note = sym $note,
                back = sym $back,
            );
        }
    };
}
mid_stub!(stub_a2, "", "mov rcx, rsi\nmov edx, 0x30", note_a2, A2_BACK);
mid_stub!(
    stub_c1,
    "mov r8, qword ptr [rcx + r8*8 + 0x28]\nmov dword ptr [r8 + rsi*4], edx",
    "lea rcx, [r8 + rsi*4]\nmov edx, 4",
    note_c,
    C1_BACK
);
mid_stub!(
    stub_c2,
    "mov r8, qword ptr [rcx + r8*8 + 0x28]\nmov dword ptr [r8 + rsi*4], edx",
    "lea rcx, [r8 + rsi*4]\nmov edx, 4",
    note_c,
    C2_BACK
);

// Descriptor tables: each record store is made again in the stub, then the
// 32 bytes at the slot are noted.
mid_stub!(
    stub_r0,
    "vmovups ymmword ptr [rcx + rsi], ymm0",
    "lea rcx, [rcx + rsi]\nmov edx, 32",
    note_records,
    RB0
);
mid_stub!(
    stub_r1,
    "vmovups ymmword ptr [rcx + rsi], ymm0",
    "lea rcx, [rcx + rsi]\nmov edx, 32",
    note_records,
    RB1
);
mid_stub!(
    stub_r2,
    "vmovups ymmword ptr [r9 + rsi], ymm0",
    "lea rcx, [r9 + rsi]\nmov edx, 32",
    note_records,
    RB2
);
mid_stub!(
    stub_r3,
    "vmovups ymmword ptr [r9 + r8], ymm0",
    "lea rcx, [r9 + r8]\nmov edx, 32",
    note_records,
    RB3
);
mid_stub!(
    stub_r4,
    "vmovups ymmword ptr [rdi + r8], ymm0",
    "lea rcx, [rdi + r8]\nmov edx, 32",
    note_records,
    RB4
);
mid_stub!(
    stub_r5,
    "vmovups ymmword ptr [r10 + r8], ymm0",
    "lea rcx, [r10 + r8]\nmov edx, 32",
    note_records,
    RB5
);
mid_stub!(
    stub_r128,
    "vmovups ymmword ptr [rbx + 0x20], ymm1\nvmovups ymmword ptr [rbx], ymm0",
    "mov rcx, rbx\nmov edx, 0x80",
    note_records,
    RECORD128_BACK
);
call_stub!(
    stub_rcopy,
    "mov rbx, rcx\nmov rsi, r8",
    "mov rcx, rbx\nmov rdx, rsi",
    note_records
);

// Descriptor homes: the filler runs (its context, layout and table as
// given), then the table is homed (layout and table kept in rbx and rsi).
call_stub!(
    stub_filler,
    "mov rbx, rdx\nmov rsi, r8",
    "mov rcx, rbx\nmov rdx, rsi",
    note_filler
);

extern "C" fn note_filler(layout: usize, table: usize) {
    crate::descriptor::host::homes::filled(layout, table);
}

/// The record sites' stubs, by [`Kind::Record`]'s index.
static RECORD_STUBS: [unsafe extern "C" fn(); 6] =
    [stub_r0, stub_r1, stub_r2, stub_r3, stub_r4, stub_r5];

/// Since the last line: record notes (calls) and records.
static RECORD_CALLS: AtomicU64 = AtomicU64::new(0);
static RECORDS: AtomicU64 = AtomicU64::new(0);

/// A run of 32-byte descriptor records the title just stored at `dst`
/// (`len` bytes), on this thread: read back and handed on.
extern "C" fn note_records(dst: usize, len: usize) {
    if !TABLE_ACTIVE.load(Relaxed) || dst == 0 || len < 32 {
        return;
    }
    let n = len / 32;
    RECORD_CALLS.fetch_add(1, Relaxed);
    RECORDS.fetch_add(n as u64, Relaxed);
    // SAFETY: the bytes the title just stored, in its table.
    let records = unsafe { std::slice::from_raw_parts(dst as *const [u32; 8], n) };
    title_records_filled(dst, records);
}

/// Records copied into a draw's or dispatch's descriptor table: stage 2b's
/// (the GPU agent's: entry marks, buffer pages) and the heap's dirty slots
/// (inplace's), wired in by them. Lock-free: called by title threads.
pub(crate) fn title_records_filled(dst: usize, records: &[[u32; 8]]) {
    // Stage 2b's marks (`crate::fill_marks`).
    crate::fill_marks::title_records_filled(dst, records);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::t2census::noted(dst as u64, records.len(), crate::t2census::HOOK);
}

/// B1's blocks of the flush before, to be marked written at this one.
static PENDING: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Faults on kept-guarded hooked blocks: (block, title RIP, flush), to be
/// checked two flushes on.
static FAULTS: Mutex<Vec<(usize, usize, u32)>> = Mutex::new(Vec::new());
/// Since the last line: kept-guarded faults covered by a note, by known
/// CPU-only writers, missed; the missed by site.
static COVER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static MISSED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// A guard fault at `at` from title code at `rip` (`crate::watch`'s
/// handler): on a kept-guarded hooked block, to check.
pub(crate) fn faulted(at: usize, rip: usize) {
    if !active() {
        return;
    }
    let b = at / BLOCK;
    if !b.is_multiple_of(16) || !hooked(b) {
        return;
    }
    let base = BASE.load(Relaxed);
    FAULTS.lock().unwrap_or_else(|e| e.into_inner()).push((
        b,
        rip.wrapping_sub(base),
        crate::s31::flushes() as u32,
    ));
}

/// At S3.1's flush `now` (before it takes what is dirty): B1's blocks of the
/// flush before are marked written again; faults of two flushes ago are
/// checked against the notes.
pub(crate) fn flushed(now: u64) {
    if !active() {
        return;
    }
    let now = now as u32;
    let pending = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    for b in &pending {
        crate::writeback::mark_dirty(b * BLOCK, 1);
    }
    let mut next = Vec::new();
    for (s, summary) in AGAIN_SUMMARY.iter().enumerate() {
        let mut words = summary.swap(0, Relaxed);
        while words != 0 {
            let w = s * 64 + words.trailing_zeros() as usize;
            words &= words - 1;
            let mut bits = AGAIN[w].swap(0, Relaxed);
            while bits != 0 {
                next.push(w * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }
    *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = next;
    let mut faults = FAULTS.lock().unwrap_or_else(|e| e.into_inner());
    if faults.is_empty() {
        return;
    }
    let mut keep = Vec::new();
    for (b, rip, s) in faults.drain(..) {
        if s.saturating_add(2) > now {
            keep.push((b, rip, s));
            continue;
        }
        if NOTED[b / 16].load(Relaxed) >= s {
            COVER[0].fetch_add(1, Relaxed);
        } else if KNOWN.iter().any(|&(a, e)| (a..e).contains(&rip)) {
            COVER[1].fetch_add(1, Relaxed);
        } else {
            COVER[2].fetch_add(1, Relaxed);
            *MISSED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .entry(rip)
                .or_insert(0) += 1;
        }
    }
    *faults = keep;
}

/// The frame line (release builds too).
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let per = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames;
    if table_on() {
        tracing::info!(
            "descriptor table hooks per frame (VICTORY_TABLE_HOOKS, {} of {} sites, active {}): {:.0} notes, {:.0} records",
            TABLE_PATCHED.load(Relaxed),
            TABLE_SITES,
            TABLE_ACTIVE.load(Relaxed),
            per(&RECORD_CALLS),
            per(&RECORDS)
        );
    }
    if !on() {
        return;
    }
    let by: Vec<String> = (0..KINDS.len())
        .map(|k| {
            format!(
                "{} {:.0} ({:.2} MB)",
                KINDS[k],
                per(&CALLS[k]),
                per(&BYTES[k]) / 1048576.0
            )
        })
        .collect();
    let mut missed: Vec<(usize, u64)> = MISSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .map(|m| m.into_iter().collect())
        .unwrap_or_default();
    missed.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let sites: Vec<String> = missed
        .iter()
        .take(5)
        .map(|(rip, n)| format!("+{rip:#x} x{n}"))
        .collect();
    tracing::info!(
        "stage 3 class hooks per frame (VICTORY_CLASS_HOOKS, {} of {} sites, active {}): {}; blocks newly hooked {:.1} ({} in all), left unguarded when armed {:.1}, notes outside {:.1}; kept-guarded faults (1 in 16): covered by a note {:.2}, known CPU-only {:.2}, missed {:.2}{}",
        PATCHED.load(Relaxed),
        HOOKS.len(),
        active(),
        by.join(", "),
        per(&NEWLY),
        HOOKED_ALL.load(Relaxed),
        per(&LEFT),
        per(&OUTSIDE),
        per(&COVER[0]),
        per(&COVER[1]),
        per(&COVER[2]),
        if sites.is_empty() {
            String::new()
        } else {
            format!(" (missed at {})", sites.join(", "))
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mid-function stub runs the site's own instructions and goes back.
    #[test]
    fn the_c_stub_appends_and_notes() {
        // A "title" array: [this + 0x28 + 8 * kind] = array; the stub
        // stores edx at [array + rsi * 4].
        let mut array = [0u32; 8];
        let mut this = [0usize; 16];
        this[5] = array.as_mut_ptr() as usize; // 0x28 / 8 = 5: kind 0
        #[unsafe(naked)]
        unsafe extern "C" fn back() {
            core::arch::naked_asm!("ret");
        }
        C1_BACK.store(back as usize, Relaxed);
        // SAFETY: calls the stub as the site would reach it: rcx = this,
        // r8 = kind, rsi = index, edx = value; "back" returns to us.
        unsafe {
            core::arch::asm!(
                "push rsi",
                "mov rsi, 3",
                "call {stub}",
                "pop rsi",
                stub = sym stub_c1,
                in("rcx") this.as_ptr(),
                inout("r8") 0usize => _,
                in("edx") 0xabcdu32,
                clobber_abi("C"),
            );
        }
        assert_eq!(array[3], 0xabcd);
    }

    /// A record stub stores ymm0 at [rcx + rsi] as the filler's loop does
    /// and goes back with ymm0 kept.
    #[test]
    fn the_record_stub_stores_the_record() {
        #[unsafe(naked)]
        unsafe extern "C" fn back() {
            core::arch::naked_asm!("ret");
        }
        RB0.store(back as usize, Relaxed);
        let record: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut table = [[0u32; 8]; 4];
        let mut kept = [0u32; 8];
        // SAFETY: as the site reaches the stub: rcx the table, rsi the
        // offset, ymm0 the record; "back" returns to us.
        unsafe {
            core::arch::asm!(
                "push rsi",
                "mov rsi, 64",
                "vmovups ymm0, [{rec}]",
                "call {stub}",
                "vmovups [{kept}], ymm0",
                "pop rsi",
                rec = in(reg) record.as_ptr(),
                kept = in(reg) kept.as_mut_ptr(),
                stub = sym stub_r0,
                in("rcx") table.as_mut_ptr(),
                clobber_abi("C"),
            );
        }
        assert_eq!(table[2], record);
        assert_eq!(kept, record);
    }

    /// A call-like stub gives the target its arguments and returns its rax.
    #[test]
    fn the_b2_stub_calls_the_target_and_returns_its_rax() {
        extern "C" fn target(dst: *mut u8, src: *const u8, n: usize) -> usize {
            // SAFETY: the test's buffers.
            unsafe { std::ptr::copy_nonoverlapping(src, dst, n) };
            dst as usize
        }
        let src = [7u8; 32];
        let mut dst = [0u8; 32];
        let got: usize;
        // SAFETY: as the trampoline leaves it: r11 the target, the args.
        unsafe {
            core::arch::asm!(
                "call {stub}",
                stub = sym stub_b2,
                in("r11") target as usize,
                inout("rcx") dst.as_mut_ptr() => _,
                in("rdx") src.as_ptr(),
                in("r8") 32usize,
                lateout("rax") got,
                clobber_abi("C"),
            );
        }
        assert_eq!(got, dst.as_ptr() as usize);
        assert_eq!(dst, [7u8; 32]);
        assert!(CALLS[2].load(Relaxed) > 0);
    }
}
