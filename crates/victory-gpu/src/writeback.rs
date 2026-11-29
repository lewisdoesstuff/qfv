//! `VICTORY_CLWB_HOOK=1` (off by default; a counter passenger, step 3,
//! victory-notes gdk-survey-2026-11-29.md item 2): the title's own
//! write-backs of cached-garlic memory, against the write watch.
//!
//! Protection 0x2004 is cached garlic on the console: CPU-cached, GPU
//! read-write, not coherent. The title writes its CPU lines back before the
//! GPU reads them, through a helper (image offset 0x4e4b670, `start` in rcx,
//! `length` in rdx, `clwb` per 64-byte line; 33 callers) and one inlined
//! loop (+0x532f1b0, not hooked). The exe has no `clflush`. If those
//! write-backs cover what the write watch finds written, they are an exact
//! dirty signal: no write watch, guards or hashing for that memory, and no
//! copy-back of shader writes there.
//!
//! With the switch on, the loader points the helper's entry at [`thunk`],
//! which notes the range ([`note`]) and returns: the PC needs no write-back.
//! The write watch's walks ([`walked`]) count, per protection of the title's
//! reservation, the pages found written and how many of them a write-back
//! named since the line before last. The line ([`line`], every 5 s): the
//! calls and bytes a second, and per protection the pages found written, the
//! share covered, and the pages written back.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};

/// Image offset of the title's write-back helper (game_scarlett_master.exe
/// 1.0.2.1), and its first 16 bytes (`lea rax, [rdx+rcx-1]; and rcx, -64;
/// nop dword [rax+0]`), compared before it is patched.
pub const HELPER: usize = 0x4e4b670;
pub const HELPER_BYTES: [u8; 16] = [
    0x48, 0x8D, 0x44, 0x0A, 0xFF, 0x48, 0x83, 0xE1, 0xC0, 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00,
];

/// Whether the hook is asked for (`VICTORY_CLWB_HOOK=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLWB_HOOK").is_some_and(|v| v == "1"))
}

/// The loader's word on the patch at [`HELPER`] (`Done`, `Differs`, ...).
pub fn said_hooked(done: &str) {
    tracing::info!(
        done,
        at = format_args!("{HELPER:#x}"),
        "the title's write-back helper hooked (VICTORY_CLWB_HOOK=1)"
    );
}

/// The bytes the loader writes at the helper's entry: `mov rax, thunk;
/// jmp rax` (12 bytes).
pub fn entry_code() -> Vec<u8> {
    let mut code = vec![0x48, 0xB8];
    code.extend_from_slice(&(thunk as usize as u64).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]);
    code
}

const PAGE: usize = 4096;

/// Pages written back: since the last line (0) and in the span before (1).
static PAGES: Mutex<[Option<HashSet<usize>>; 2]> = Mutex::new([None, None]);

/// The title's reservations: start -> (end, protection).
static REGIONS: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());

/// Since the last line: calls, bytes written back.
static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last line, by protection: pages the write watch found
/// written, of them written back, and pages written back.
static BY_PROTECT: Mutex<Option<HashMap<u32, [u64; 3]>>> = Mutex::new(None);

fn protection(at: usize) -> u32 {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions
        .range(..=at)
        .next_back()
        .filter(|(_, (end, _))| at < *end)
        .map_or(0, |(_, (_, protect))| *protect)
}

fn count(protect: u32, field: usize, n: u64) {
    let mut by = BY_PROTECT.lock().unwrap_or_else(|e| e.into_inner());
    by.get_or_insert_with(HashMap::new)
        .entry(protect)
        .or_default()[field] += n;
}

/// A title reservation (`watch::title_memory_reserved`). Kept whatever
/// the switches: [`skip_declared`] and [`changed_back`] read it too.
pub(crate) fn reserved(at: usize, len: usize, protect: u32) {
    if len == 0 {
        return;
    }
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    regions.insert(at, (at.saturating_add(len), protect));
}

/// The title wrote back `[start, start + len)`.
pub extern "C" fn note(start: usize, len: usize) {
    CALLS[0].fetch_add(1, Relaxed);
    CALLS[1].fetch_add(len as u64, Relaxed);
    if len == 0 {
        return;
    }
    let (first, last) = (start / PAGE, (start + len - 1) / PAGE);
    {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let set = pages[0].get_or_insert_with(HashSet::new);
        for page in first..=last {
            set.insert(page);
        }
    }
    count(protection(start), 2, (last - first + 1) as u64);
}

/// The helper's replacement: the title's registers as a call leaves them
/// (every volatile one kept, so a caller that knows the helper's own few
/// is safe), [`note`] called with its two arguments.
#[unsafe(naked)]
pub unsafe extern "C" fn thunk() {
    core::arch::naked_asm!(
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "sub rsp, 0x88",
        "movdqu [rsp + 0x20], xmm0",
        "movdqu [rsp + 0x30], xmm1",
        "movdqu [rsp + 0x40], xmm2",
        "movdqu [rsp + 0x50], xmm3",
        "movdqu [rsp + 0x60], xmm4",
        "movdqu [rsp + 0x70], xmm5",
        "call {note}",
        "movdqu xmm0, [rsp + 0x20]",
        "movdqu xmm1, [rsp + 0x30]",
        "movdqu xmm2, [rsp + 0x40]",
        "movdqu xmm3, [rsp + 0x50]",
        "movdqu xmm4, [rsp + 0x60]",
        "movdqu xmm5, [rsp + 0x70]",
        "add rsp, 0x88",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "ret",
        note = sym note,
    );
}

/// The write watch found the 4 KiB pages at `found` written (addresses).
pub(crate) fn walked(found: &[usize]) {
    if !on() || found.is_empty() {
        return;
    }
    let mut tally: HashMap<u32, [u64; 2]> = HashMap::new();
    {
        let pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        for &at in found {
            let page = at / PAGE;
            let covered = pages
                .iter()
                .any(|set| set.as_ref().is_some_and(|s| s.contains(&page)));
            let t = tally.entry(protection(at)).or_default();
            t[0] += 1;
            t[1] += u64::from(covered);
        }
    }
    let mut by = BY_PROTECT.lock().unwrap_or_else(|e| e.into_inner());
    let by = by.get_or_insert_with(HashMap::new);
    for (protect, [dirty, covered]) in tally {
        let e = by.entry(protect).or_default();
        e[0] += dirty;
        e[1] += covered;
    }
}

/// Whether the title's reservation at `at` gives the GPU no write: read-only
/// (0x1000), execute (0x4000) or execute-read (0x8000), and neither
/// read-write (0x2000), execute-read-write (0x10000) nor "no access"
/// (0x800, which placeholders carry whatever their pages' real bits are:
/// the pool takes them from its physical mapping). The console's GPU page
/// tables enforce these bits (gdk-survey-2026-11-29.md item 4).
pub(crate) fn no_gpu_write(at: usize) -> bool {
    let p = protection(at);
    p & (0x1000 | 0x4000 | 0x8000) != 0 && p & (0x800 | 0x2000 | 0x10000) == 0
}

/// `VICTORY_GPU_BITS_RULE` (toggled!, live, off): shader writes declared
/// into memory whose reservation gives the GPU no write ([`no_gpu_write`])
/// are not declared: no snapshot, no copy-back fetch and compare. Region
/// [11] (0x8404, GPU execute-read) declared 125-350 MB a frame of shader
/// writes and changed 0.00 (runs 686, 697). Every 16th frame they are
/// declared as before, a canary: [`changed_back`] counts the bytes a
/// copy-back then finds changed there, which must stay 0.
pub(crate) fn gpu_bits_rule() -> bool {
    crate::toggled!("VICTORY_GPU_BITS_RULE")
}

/// Since the last line: shader-write declarations [`skip_declared`] left
/// out and their bytes; bytes a copy-back found changed in memory without
/// GPU write ([`changed_back`]), and in how many write-backs.
static GPU_BITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `Shadow::gpu_writes`: whether to leave out a declaration of `len`
/// bytes at `at` ([`gpu_bits_rule`]).
pub(crate) fn skip_declared(at: usize, len: usize) -> bool {
    if !gpu_bits_rule() || crate::frame::current().is_multiple_of(16) || !no_gpu_write(at) {
        return false;
    }
    GPU_BITS[0].fetch_add(1, Relaxed);
    GPU_BITS[1].fetch_add(len as u64, Relaxed);
    true
}

/// `Shadow::write_back`: a copy-back found `len` bytes at `at` changed and
/// writes them into title memory. Counted when the GPU may not write there.
pub(crate) fn changed_back(at: usize, len: usize) {
    if no_gpu_write(at) {
        GPU_BITS[2].fetch_add(len as u64, Relaxed);
        GPU_BITS[3].fetch_add(1, Relaxed);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                len,
                "a copy-back found bytes changed in memory whose reservation gives the GPU no write"
            );
        }
    }
}

/// Every five seconds, `secs` since the last: the lines.
pub(crate) fn line(secs: f64) {
    let secs = secs.max(0.001);
    let [skipped, skipped_bytes, changed, writes] =
        [0, 1, 2, 3].map(|i| GPU_BITS[i].swap(0, Relaxed));
    if gpu_bits_rule() || changed > 0 {
        tracing::info!(
            "memory without GPU write, a second (VICTORY_GPU_BITS_RULE={}): {:.1} shader-write declarations left out ({:.1} MB); {:.0} bytes found changed by copy-backs there, in {:.1} write-backs (the canary: 0)",
            u8::from(gpu_bits_rule()),
            skipped as f64 / secs,
            skipped_bytes as f64 / secs / f64::from(1u32 << 20),
            changed as f64 / secs,
            writes as f64 / secs,
        );
    }
    if !on() {
        return;
    }
    let [calls, bytes] = [0, 1].map(|i| CALLS[i].swap(0, Relaxed));
    let by = BY_PROTECT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        pages[1] = pages[0].take();
    }
    let mut rows: Vec<(u32, [u64; 3])> = by.into_iter().collect();
    rows.sort_by_key(|(_, c)| std::cmp::Reverse(c[0].max(c[2])));
    let text: Vec<String> = rows
        .iter()
        .take(8)
        .map(|(protect, [dirty, covered, back])| {
            format!(
                "{protect:#x}: {:.0} pages a second written, {:.1}% of them written back, {:.0} pages written back",
                *dirty as f64 / secs,
                if *dirty > 0 {
                    100.0 * *covered as f64 / *dirty as f64
                } else {
                    0.0
                },
                *back as f64 / secs
            )
        })
        .collect();
    tracing::info!(
        "the title's write-backs (VICTORY_CLWB_HOOK=1): {:.0} calls a second, {:.1} MB a second; by its reservations' protection: {}",
        calls as f64 / secs,
        bytes as f64 / secs / f64::from(1u32 << 20),
        text.join("; ")
    );
}

#[cfg(test)]
mod tests {
    /// Read-only, execute and execute-read reservations give the GPU no
    /// write; read-write, execute-read-write and placeholders' "no access"
    /// do not count as such, nor does memory no reservation holds.
    #[test]
    fn the_gpu_bits_say_which_memory_shaders_cannot_write() {
        let base = 0x3000_0000_0000usize;
        for (i, (protect, none)) in [
            (0x8404u32, true),
            (0x1004, true),
            (0x4004, true),
            (0x2404, false),
            (0x2004, false),
            (0x10004, false),
            (0x801, false),
        ]
        .into_iter()
        .enumerate()
        {
            let at = base + i * 0x10_0000;
            super::reserved(at, 0x10_0000, protect);
            assert_eq!(super::no_gpu_write(at + 0x1000), none, "{protect:#x}");
        }
        assert!(!super::no_gpu_write(base - 0x1000));
    }

    /// The thunk keeps the registers a call to the helper leaves, and the
    /// range it notes is the one passed.
    #[test]
    fn the_thunk_notes_the_range_and_keeps_the_registers() {
        let before = super::CALLS[0].load(std::sync::atomic::Ordering::Relaxed);
        let (r8, r9, r10, r11): (u64, u64, u64, u64);
        // SAFETY: the thunk follows the helper's convention (rcx, rdx in;
        // rax the only register it may change).
        unsafe {
            core::arch::asm!(
                "mov r8, 8",
                "mov r9, 9",
                "mov r10, 10",
                "mov r11, 11",
                "call {thunk}",
                thunk = sym super::thunk,
                in("rcx") 0x7000_0000usize,
                in("rdx") 100usize,
                out("r8") r8,
                out("r9") r9,
                out("r10") r10,
                out("r11") r11,
                out("rax") _,
                clobber_abi("C"),
            );
        }
        assert_eq!((r8, r9, r10, r11), (8, 9, 10, 11));
        assert!(super::CALLS[0].load(std::sync::atomic::Ordering::Relaxed) > before);
        let pages = super::PAGES.lock().unwrap();
        assert!(
            pages[0]
                .as_ref()
                .is_some_and(|s| s.contains(&(0x7000_0000 / 4096)))
        );
    }
}
