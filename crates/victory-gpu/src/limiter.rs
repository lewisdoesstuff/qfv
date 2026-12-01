//! The title's frame-latency limiter, replaced (`VICTORY_TITLE_FRAMES`;
//! not hooked without it). A measurement, not a fix: the user approved it
//! on 11-30 to test how far the title's fence wait is the frame.
//!
//! The title calls +0x2474740 once a frame (from +0x24848c5, its queue
//! wrapper) with that frame's fence token. Its own code keeps two tokens
//! (+0x75ddb60) and waits (+0x4fb0a50, a MONITORX loop on our fence's
//! value) for the older one, so at most two frames are in flight. Then it
//! steps its frame counters and frees one frame of its deferred releases
//! (+0x75d5b60, 4096 entries, a null between frames) and puts a null in.
//!
//! The hook jumps from the entry to [`entry`], which builds the same frame,
//! calls [`wait`] in place of the two-token ring, and goes on at
//! +0x24747c0, the title's own counters and releases. [`wait`] keeps
//! `K - 1` frames in flight: `K` is 3 with `VICTORY_TITLE_FRAMES` on, 2
//! (the title's own) off, flipped in-run when it is in `VICTORY_AB`.
//!
//! The releases: a frame's are freed one frame later than with 2. The first
//! time `K` is 3, [`wait`] puts one more null in the release ring, so every
//! frame's releases wait one call more, and they keep waiting it (more lag
//! is safe). Nothing else reads the two-token ring (`riprefs.py` over the
//! image's .text: only this function names +0x75ddb60..78).
//!
//! The title's own triple buffering (`VICTORY_TITLE_BUFFERS`, on with the
//! hook unless `0`; the user's go, 11-30): the title keeps its per-frame
//! data in `[+0xa94390c]` copies, set at +0x22435f2 from a settings flag as
//! `flag | 2`, so 2 or 3, and 2 here. Run 896 ran 3 frames in flight with
//! 2 copies and the title crashed two frames after the switch went on. The
//! patch makes it 3 (`mov eax, 3`), read when the settings are applied, so
//! from the first frame: with 3 copies, 3 in flight is the title's own
//! arrangement (one built, two queued), and 2 is merely cautious, so the
//! hook's switch still flips in-run.
//!
//! Input lags one frame more at 3.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// The limiter's entry, and what is there.
pub const AT: usize = 0x2474740;
/// `push rsi; push rdi; push rbp; push rbx; sub rsp, 28h; mov edx, [rip+..]`
/// (14 bytes; the 12 of `mov rax, imm64; jmp rax` overwrite them).
pub const BYTES: [u8; 14] = [
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x15, 0xDE, 0x43, 0x99, 0x04,
];
/// Where the title's counters and releases begin, after its ring.
const BACK_AT: usize = 0x24747c0;
/// The title's wait for a token (rcx the token, dl 1).
const WAIT_AT: usize = 0x4fb0a50;
/// The title's push into its release ring (rcx the object; null between
/// frames).
const PUSH_AT: usize = 0xbfb010;
/// Its release ring's reader and writer indices (u32 each, 4096 entries).
const READ_AT: usize = 0x75d5b50;
const WRITE_AT: usize = 0x75d5b54;
/// Its frame index and the count it wraps at (frames it buffers).
const FRAME_AT: usize = 0xa9437b0;
const FRAMES_AT: usize = 0xa9437b4;
/// The per-frame copies the title sized its arrays by (+0x247ac20), from
/// its settings (+0x22435fc); `FRAMES_AT` is copied from it (+0x247937e).
const COPIES_AT: usize = 0xa94390c;

/// Whether the title keeps 3 copies of its per-frame data now: both its
/// count and its frame index's wrap read 3 (run 901: the wrap read 2 with
/// the settings patched, and 3 in flight crashed). Without an image
/// (tests): yes.
fn copies_three() -> bool {
    BASE.load(Relaxed) == 0 || (title_u32(FRAMES_AT) >= 3 && title_u32(COPIES_AT) >= 3)
}

/// Calls at 3 refused because the title keeps fewer copies.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The image's base (0 in tests: the title's counters are not read), and
/// the title's code [`entry`] and [`wait`] go to.
static BASE: AtomicUsize = AtomicUsize::new(0);
static BACK: AtomicUsize = AtomicUsize::new(0);
static WAIT: AtomicUsize = AtomicUsize::new(0);
static PUSH: AtomicUsize = AtomicUsize::new(0);

/// A u64 of the title's at `at` (0 without an image; diagnostics' reads).
#[cfg(all(feature = "diagnostics", not(test)))]
fn title_u64(at: usize) -> u64 {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return 0;
    }
    // SAFETY: inside the title's image, where its own code reads it.
    unsafe { std::ptr::read_volatile((base + at) as *const u64) }
}

/// reaudit's open item (limiter-slots §2b): +0x2e69a50 picks one of two
/// pointers by `[+0xa509364] & 1`. Whether that steps once a title frame
/// and the pointers are memory the card reads (a 2-deep pair 3 frames in
/// flight would overrun): the first 48 changes of the counter, with the
/// title's frame counter and the four pointers' memory protection
/// (diagnostics builds).
#[cfg(all(feature = "diagnostics", not(test)))]
fn pair_watch() {
    const STEP_AT: usize = 0xa509364;
    const PTRS: [usize; 4] = [
        0x84dc078 + 0x70,
        0x84dc078 + 0x78,
        0x84dc078 + 0x2207d0,
        0x84dc078 + 0x2207d8,
    ];
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    static SAID: AtomicU64 = AtomicU64::new(0);
    let step = u64::from(title_u32(STEP_AT));
    if LAST.swap(step, Relaxed) == step || SAID.fetch_add(1, Relaxed) >= 48 {
        return;
    }
    let shown: Vec<String> = PTRS
        .iter()
        .map(|&at| {
            let p = title_u64(at);
            let protection = if p == 0 {
                0
            } else {
                crate::writeback::protection_of(p as usize)
            };
            format!("[+{at:#x}] {p:#x} (protection {protection:#x})")
        })
        .collect();
    tracing::info!(
        step,
        frame = title_u32(FRAME_AT),
        "+0x2e69a50's pair (VICTORY_TITLE_FRAMES): [+0xa509364] changed; {}",
        shown.join(", ")
    );
}

/// The fence the title's frame token names, as +0x4fb0a50 finds it (the
/// first 16 tokens; diagnostics builds): bits 56-63 pick an object from the
/// table at +0x68929d0 (5..=10: the one at [+0x75e7088] instead), whose
/// +0x10 is the fence; bits 0-55 are the value waited for. To compare with
/// the fences our queue lines hold (run 920's dump: 0x62000e0).
#[cfg(all(feature = "diagnostics", not(test)))]
fn token_fence(token: u64) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) >= 16 {
        return;
    }
    let index = (token >> 56) as usize;
    let value = token & ((1 << 56) - 1);
    let object = if (5..=10).contains(&index) {
        title_u64(0x75e7088)
    } else {
        title_u64(0x68929d0 + index * 8)
    };
    let fence = if object == 0 || (5..=10).contains(&index) {
        object
    } else {
        // SAFETY: the title's own object, read where its code reads it.
        unsafe { std::ptr::read_volatile((object as usize + 0x10) as *const u64) }
    };
    let now = if fence == 0 {
        0
    } else {
        crate::fence::completed(fence as crate::object::This)
    };
    tracing::info!(
        token = format_args!("{token:#x}"),
        index,
        value,
        object = format_args!("{object:#x}"),
        fence = format_args!("{fence:#x}"),
        now,
        "the title's frame token: its fence (VICTORY_TITLE_FRAMES)"
    );
}

/// Who owns title memory at `address` (reaudit/limiter-slots §3.5;
/// diagnostics builds): 1 an upload block (its header's index), 2 a slot of
/// the 2-slot per-frame arena (the slot), 0 neither. With the arena's slot
/// index now and the title's frame counter.
#[cfg(all(feature = "diagnostics", not(test)))]
pub(crate) fn owner_of(address: u64) -> (u8, u32, u32, u32) {
    const ARENA_BYTES: u64 = 0x1A8000;
    let index = title_u32(0x75a4824);
    let counter = title_u32(FRAME_AT);
    for slot in 0..2u32 {
        let base = title_u64(0x75a4800 + slot as usize * 8);
        if base != 0 && (base..base + ARENA_BYTES).contains(&address) {
            return (2, slot, index, counter);
        }
    }
    let headers = title_u64(0x75df1c0);
    let count = title_u32(0x75df1c8).min(4096);
    let bytes = u64::from(title_u32(0x75df1cc));
    if headers != 0 && bytes != 0 {
        for i in 0..count {
            // SAFETY: the title's own header table, read where its code reads it.
            let block = unsafe {
                std::ptr::read_volatile((headers as usize + i as usize * 0x58 + 0x10) as *const u64)
            };
            if block != 0 && (block..block + bytes).contains(&address) {
                return (1, i, index, counter);
            }
        }
    }
    (0, 0, index, counter)
}

/// The object of the title's 48-byte entry pools at `address`, if any
/// (reaudit §3.1/3.5: records at [+0x75df220 + 16 i], a base and a count),
/// with its sequence (+8) and "retired up to" (+0xC).
#[cfg(all(feature = "diagnostics", not(test)))]
pub(crate) fn pool_object_of(address: u64) -> Option<(u64, u32, u32)> {
    const OBJECT: u64 = 0x30;
    for i in 0..16usize {
        let base = title_u64(0x75df220 + 16 * i);
        let count = u64::from(title_u32(0x75df220 + 16 * i + 8)).min(1 << 20);
        if base == 0 || count == 0 {
            continue;
        }
        if (base..base + count * OBJECT).contains(&address) {
            let obj = base + (address - base) / OBJECT * OBJECT;
            // SAFETY: the title's own pool object, read where its code reads it.
            let (seq, retired) = unsafe {
                (
                    std::ptr::read_volatile((obj + 8) as *const u32),
                    std::ptr::read_volatile((obj + 0xC) as *const u32),
                )
            };
            return Some((obj, seq, retired));
        }
    }
    None
}

/// The title's frame counter (diagnostics' reads).
#[cfg(all(feature = "diagnostics", not(test)))]
pub(crate) fn title_frame() -> u32 {
    title_u32(FRAME_AT)
}

/// reaudit's patch candidates for the 3-frame hang (§3.4), each its own
/// launch-time switch, off by default: H1 (`VICTORY_TITLE_ARENA_OFF=1`) the
/// 2-slot per-frame arena off (+0x5bbd96d: its flag stored 0; all takes go
/// to the heap); H3 (`VICTORY_TITLE_POOL48=1`) the upload pool 48 blocks,
/// not 32 (+0x5c5ff4a `mov r14d, 32`).
pub const HANG_SITES: [(usize, &[u8], &[u8], &str); 2] = [
    (
        0x5bbd96d,
        &[0xC6, 0x05, 0xAC, 0x6E, 0x9E, 0x01, 0x01],
        &[0xC6, 0x05, 0xAC, 0x6E, 0x9E, 0x01, 0x00],
        "VICTORY_TITLE_ARENA_OFF",
    ),
    (
        0x5c5ff4a,
        &[0x41, 0xBE, 0x20, 0x00, 0x00, 0x00],
        &[0x41, 0xBE, 0x30, 0x00, 0x00, 0x00],
        "VICTORY_TITLE_POOL48",
    ),
];

/// The loader's word on a [`HANG_SITES`] patch.
pub fn said_hang(switch: &str, at: usize, done: &str) {
    tracing::info!(
        switch,
        at = format_args!("{at:#x}"),
        done,
        "VICTORY_TITLE_FRAMES: a 3-frame hang candidate patched (reaudit §3.4)"
    );
}

/// A u32 of the title's at `at` (0 without an image).
fn title_u32(at: usize) -> u32 {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return 0;
    }
    // SAFETY: inside the title's image, where its own code reads it.
    unsafe { std::ptr::read_volatile((base + at) as *const u32) }
}

/// Whether the hook is wanted: `VICTORY_TITLE_FRAMES` set, or named in
/// `VICTORY_AB`.
pub fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_TITLE_FRAMES").is_some()
            || crate::ab::bit("VICTORY_TITLE_FRAMES").is_some()
    })
}

fn three() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::THREE.with(|t| t.get()) {
        return on;
    }
    crate::toggled!("VICTORY_TITLE_FRAMES")
}

/// The image's base, noted with or without the limiter: the title's
/// counters ([`title_frame`], the owners `crate::ei_diag` asks) are read at
/// 2 frames too (`VICTORY_EI_DIAG=2`'s parity log).
pub fn note_base(base: usize) {
    BASE.store(base, Relaxed);
}

/// The bytes the loader writes at [`AT`] for an image at `base`: `mov rax,
/// entry; jmp rax`.
pub fn entry_code(base: usize) -> Vec<u8> {
    BASE.store(base, Relaxed);
    BACK.store(base + BACK_AT, Relaxed);
    WAIT.store(base + WAIT_AT, Relaxed);
    PUSH.store(base + PUSH_AT, Relaxed);
    let mut code = vec![0x48, 0xB8];
    code.extend_from_slice(&(entry as usize as u64).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]);
    code
}

/// Every read of the title's per-frame copy count `[+0xa94390c]`, and its
/// one write from the settings (`flag | 2`), made the constant 3: the
/// bytes there and what they become (run 906: the count read 3 and the
/// wrap 2, so the arrays and the wrap had been set from a 2 that no write
/// we patched gave; with every read 3, who wrote what no longer matters).
/// - +0x22435f2 `movzx eax, byte [rsi+20Ch]; or eax, 2` (the settings):
///   `mov eax, 3`, 5-byte nop.
/// - +0x2479373 and +0x248d954 `mov eax, [count]`, each before the wrap's
///   two writes (renderer init; the re-init after +0x247ad10): `mov eax,
///   3; nop`.
/// - +0x247ae5f, +0x247af05 (+0x247ad10's array loops), +0x5eb270d (a loop
///   of the same shape) and +0x1205a7 `mov eax, [count]`; +0x24823a4 `mov
///   ecx, [count]`: the constant.
/// - +0x247adf2 and +0x5eb2660 `cmp dword [count], 0`, each read by a `je`
///   only: `test rsp, rsp` (ZF clear, as for a count of 3) and a 4-byte
///   nop.
/// - +0x247ad45 `mov eax, 5200000h; mov ecx, 4000000h`: the two sizes of
///   the arena +0x247ad10 makes its per-copy targets in (an allocation hook,
///   +0x56a2a60, base at [+0x75e6ff0]): room for two 0x1FE0000 targets, so
///   the third overflowed it (run 911's int3 at +0x56a2afd). Half as much
///   again: 0x7B00000 and 0x6000000 (its own check at +0x247af25 wants
///   under 2 MB left: 384 KB at three).
pub const BUFFER_SITES: [(usize, &[u8], &[u8]); 11] = [
    (
        0x247ad45,
        &[0xB8, 0x00, 0x00, 0x20, 0x05, 0xB9, 0x00, 0x00, 0x00, 0x04],
        &[0xB8, 0x00, 0x00, 0xB0, 0x07, 0xB9, 0x00, 0x00, 0x00, 0x06],
    ),
    (
        0x22435f2,
        &[0x0F, 0xB6, 0x86, 0x0C, 0x02, 0x00, 0x00, 0x83, 0xC8, 0x02],
        &[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    ),
    (0x2479373, &[0x8B, 0x05, 0x93, 0xA5, 0x4C, 0x08], &MOV_EAX_3),
    (0x248d954, &[0x8B, 0x05, 0xB2, 0x5F, 0x4B, 0x08], &MOV_EAX_3),
    (0x247ae5f, &[0x8B, 0x05, 0xA7, 0x8A, 0x4C, 0x08], &MOV_EAX_3),
    (0x247af05, &[0x8B, 0x05, 0x01, 0x8A, 0x4C, 0x08], &MOV_EAX_3),
    (0x5eb270d, &[0x8B, 0x05, 0xF9, 0x11, 0xA9, 0x04], &MOV_EAX_3),
    (0x1205a7, &[0x8B, 0x05, 0x5F, 0x33, 0x82, 0x0A], &MOV_EAX_3),
    (
        0x24823a4,
        &[0x8B, 0x0D, 0x62, 0x15, 0x4C, 0x08],
        &[0xB9, 0x03, 0x00, 0x00, 0x00, 0x90],
    ),
    (
        0x247adf2,
        &[0x83, 0x3D, 0x13, 0x8B, 0x4C, 0x08, 0x00],
        &NONZERO,
    ),
    (
        0x5eb2660,
        &[0x83, 0x3D, 0xA5, 0x12, 0xA9, 0x04, 0x00],
        &NONZERO,
    ),
];
const MOV_EAX_3: [u8; 6] = [0xB8, 0x03, 0x00, 0x00, 0x00, 0x90];
const NONZERO: [u8; 7] = [0x48, 0x85, 0xE4, 0x0F, 0x1F, 0x40, 0x00];

/// The title's waits of two frames on its frame counter `[+0xa9437ac]`,
/// made three (reaudit/limiter-slots-2026-11-30.md; run 914 still crashed
/// at +0x4e9b54a with every count read 3: an upload block's
/// deferred-release node named memory reused under it).
/// - +0x122147 (fn +0x121f20) and +0x43c5409 (fn +0x43c50a0) `add eax, 2`:
///   the deadline of a deferred free (`[obj+0x88]`, drained by +0x4fd22d0
///   once the counter reaches it).
/// - +0x2a65af4 `add esi, 2`: a gate restamped at `counter + 2`.
/// - +0x25f1eba `cmp edx, 2`: a mode switch's drain wait.
/// - +0x32be735 `cmp r8d, 2` and +0x32be17d `cmp rax, 2`: one state
///   machine's two legs, `counter - [g] >= 2`.
pub const AGE_SITES: [(usize, &[u8], &[u8]); 6] = [
    (0x122147, &[0x83, 0xC0, 0x02], &[0x83, 0xC0, 0x03]),
    (0x43c5409, &[0x83, 0xC0, 0x02], &[0x83, 0xC0, 0x03]),
    (0x2a65af4, &[0x83, 0xC6, 0x02], &[0x83, 0xC6, 0x03]),
    (0x25f1eba, &[0x83, 0xFA, 0x02], &[0x83, 0xFA, 0x03]),
    (
        0x32be735,
        &[0x41, 0x83, 0xF8, 0x02],
        &[0x41, 0x83, 0xF8, 0x03],
    ),
    (
        0x32be17d,
        &[0x48, 0x83, 0xF8, 0x02],
        &[0x48, 0x83, 0xF8, 0x03],
    ),
];

/// The age past which +0xe81c80 writes −1 into a slot (set at run time
/// through a pointer; reaudit: if 1 or 2 it wants one more too).
const SENTINEL_AGE_AT: usize = 0x76b23b4;

/// The loader's word on [`AGE_SITES`]` [i]`.
pub fn said_ages(i: usize, done: &str) {
    tracing::info!(
        done,
        at = format_args!("{:#x}", AGE_SITES[i].0),
        "the title waits three frames where it waited two (VICTORY_TITLE_BUFFERS)"
    );
}

/// Whether the title is made to keep 3 copies of its per-frame data
/// (with the hook; `VICTORY_TITLE_BUFFERS=0`: not).
pub fn buffers_wanted() -> bool {
    wanted() && std::env::var_os("VICTORY_TITLE_BUFFERS").is_none_or(|v| v != "0")
}

/// The loader's word on [`BUFFER_SITES`]` [i]`.
pub fn said_buffers(i: usize, done: &str) {
    tracing::info!(
        done,
        at = format_args!("{:#x}", BUFFER_SITES[i].0),
        // (Before the title runs: both are zero-initialised data.)
        copies_now = title_u32(COPIES_AT),
        wrap_now = title_u32(FRAMES_AT),
        "the title keeps 3 copies of its per-frame data (VICTORY_TITLE_BUFFERS)"
    );
}

/// The loader's word.
pub fn said(done: &str) {
    tracing::info!(
        done,
        at = format_args!("{AT:#x}"),
        frames = if three() { 3 } else { 2 },
        "the title's frame limiter hooked (VICTORY_TITLE_FRAMES)"
    );
}

/// The title's frame as its entry builds it (rsp 16-aligned at the call),
/// then [`wait`], then on to its counters and releases.
#[unsafe(naked)]
unsafe extern "C" fn entry() {
    core::arch::naked_asm!(
        "push rsi",
        "push rdi",
        "push rbp",
        "push rbx",
        "sub rsp, 0x28",
        "call {wait}",
        "mov rax, qword ptr [rip + {back}]",
        "jmp rax",
        wait = sym wait,
        back = sym BACK,
    );
}

struct Ring {
    tokens: std::collections::VecDeque<u64>,
    /// One more null put in the release ring (the first call at 3).
    lagged: bool,
    /// Since the last line: calls, those at 3, waits, time waiting.
    calls: u64,
    at3: u64,
    waits: u64,
    waited: std::time::Duration,
    since: Option<Instant>,
}

static RING: Mutex<Ring> = Mutex::new(Ring {
    tokens: std::collections::VecDeque::new(),
    lagged: false,
    calls: 0,
    at3: 0,
    waits: 0,
    waited: std::time::Duration::ZERO,
    since: None,
});
static CALLS: AtomicU64 = AtomicU64::new(0);

/// In place of the title's two-token ring: `token` in, then the oldest
/// waited for until `K - 1` are left.
extern "system" fn wait(token: u64) {
    // SAFETY: the title's own functions, at the addresses its code calls.
    let title_wait: extern "system" fn(u64, u8) =
        unsafe { std::mem::transmute::<usize, _>(WAIT.load(Relaxed)) };
    let push: extern "system" fn(usize) =
        unsafe { std::mem::transmute::<usize, _>(PUSH.load(Relaxed)) };
    #[cfg(all(feature = "diagnostics", not(test)))]
    pair_watch();
    #[cfg(all(feature = "diagnostics", not(test)))]
    token_fence(token);
    let asked = three();
    let k = if asked && copies_three() {
        3
    } else {
        if asked && REFUSED.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                wrap = title_u32(FRAMES_AT),
                copies = title_u32(COPIES_AT),
                "VICTORY_TITLE_FRAMES: 3 frames refused, the title keeps fewer than 3 copies of its per-frame data (kept at 2)"
            );
        }
        2
    };
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.tokens.push_back(token);
    let began = Instant::now();
    let mut waits = 0;
    while ring.tokens.len() >= k {
        let Some(t) = ring.tokens.pop_front() else {
            break;
        };
        if t != u64::MAX {
            title_wait(t, 1);
            waits += 1;
        }
    }
    let waited = began.elapsed();
    if k == 3 && !ring.lagged {
        ring.lagged = true;
        push(0);
        let (frame, frames) = (title_u32(FRAME_AT), title_u32(FRAMES_AT));
        tracing::info!(
            frame,
            frames,
            "title frames in flight now 3 (VICTORY_TITLE_FRAMES): its releases one frame later; its frame index wraps at {frames}"
        );
    }
    ring.calls += 1;
    ring.at3 += u64::from(k == 3);
    ring.waits += waits;
    ring.waited += waited;
    let now = Instant::now();
    let since = *ring.since.get_or_insert(now);
    if CALLS.fetch_add(1, Relaxed) == 0 || now.duration_since(since).as_secs_f64() >= 2.0 {
        let (read, write, frames, copies) = (
            title_u32(READ_AT),
            title_u32(WRITE_AT),
            title_u32(FRAMES_AT),
            title_u32(COPIES_AT),
        );
        let n = ring.calls.max(1) as f64;
        tracing::info!(
            "title frame limiter (VICTORY_TITLE_FRAMES): {} calls, {} at 3 frames; waits {:.2} a call, {:.2} ms a call waiting; in flight after {}; release ring {} entries behind; frame index wraps at {}, per-frame copies {}; 3 refused for fewer copies {} calls since the start; sentinel age [+0x76b23b4] {}",
            ring.calls,
            ring.at3,
            ring.waits as f64 / n,
            ring.waited.as_secs_f64() * 1e3 / n,
            ring.tokens.len(),
            write.wrapping_sub(read) & 0xfff,
            frames,
            copies,
            REFUSED.load(Relaxed),
            title_u32(SENTINEL_AGE_AT),
        );
        ring.calls = 0;
        ring.at3 = 0;
        ring.waits = 0;
        ring.waited = std::time::Duration::ZERO;
        ring.since = Some(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The switch as the test sets it.
        pub(super) static THREE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
    static WAITED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static PUSHED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    extern "system" fn fake_wait(token: u64, flag: u8) {
        assert_eq!(flag, 1);
        WAITED.lock().unwrap().push(token);
    }
    extern "system" fn fake_push(object: usize) {
        PUSHED.lock().unwrap().push(object);
    }

    /// The title's tail after its ring: its frame undone, back to the caller.
    #[unsafe(naked)]
    unsafe extern "C" fn fake_back() {
        core::arch::naked_asm!(
            "add rsp, 0x28",
            "pop rbx",
            "pop rbp",
            "pop rdi",
            "pop rsi",
            "ret",
        );
    }

    /// Calls [`entry`] as the title does, with the callee-saved registers
    /// set, and says whether they came back.
    fn call(token: u64) -> bool {
        let same: u64;
        // SAFETY: entry keeps the title's frame and returns through
        // fake_back; volatile registers are declared clobbered.
        unsafe {
            core::arch::asm!(
                "push rbx",
                "push rbp",
                "push rsi",
                "push rdi",
                "mov rbx, 0x1111",
                "mov rbp, 0x2222",
                "mov rsi, 0x3333",
                "mov rdi, 0x4444",
                // The asm starts 16-aligned and four pushes keep it so; 0x20
                // (shadow space only) keeps it at the call, so `entry` gets
                // rsp 8 mod 16 as from the title's call and `wait` an
                // aligned stack. (0x28 left `wait` 8 off: its Rust code's
                // aligned stores faulted with mimalloc, reaudit 12-01.)
                "sub rsp, 0x20",
                "call {entry}",
                "add rsp, 0x20",
                "xor eax, eax",
                "cmp rbx, 0x1111",
                "jne 2f",
                "cmp rbp, 0x2222",
                "jne 2f",
                "cmp rsi, 0x3333",
                "jne 2f",
                "cmp rdi, 0x4444",
                "jne 2f",
                "mov eax, 1",
                "2:",
                "pop rdi",
                "pop rsi",
                "pop rbp",
                "pop rbx",
                entry = sym entry,
                in("rcx") token,
                out("rax") same,
                clobber_abi("system"),
            );
        }
        same == 1
    }

    /// Two frames: each call waits for the one before (the title's own);
    /// a token of all ones is not waited for. Three (in-run): one more in
    /// flight, and one more null in the release ring, once.
    #[test]
    fn keeps_k_minus_one_in_flight_and_lags_releases_once() {
        BACK.store(fake_back as usize, Relaxed);
        WAIT.store(fake_wait as usize, Relaxed);
        PUSH.store(fake_push as usize, Relaxed);
        THREE.with(|t| t.set(Some(false)));
        assert!(call(u64::MAX));
        assert!(call(10));
        assert!(call(11));
        assert!(call(12));
        assert_eq!(*WAITED.lock().unwrap(), [10, 11]);
        assert!(PUSHED.lock().unwrap().is_empty());
        THREE.with(|t| t.set(Some(true)));
        assert!(call(13));
        assert!(call(14));
        assert!(call(15));
        assert_eq!(*WAITED.lock().unwrap(), [10, 11, 12, 13]);
        assert_eq!(*PUSHED.lock().unwrap(), [0]);
        THREE.with(|t| t.set(Some(false)));
        assert!(call(16));
        assert_eq!(*WAITED.lock().unwrap(), [10, 11, 12, 13, 14, 15]);
        THREE.with(|t| t.set(Some(true)));
        assert!(call(17));
        assert_eq!(*PUSHED.lock().unwrap(), [0]);
    }
}
