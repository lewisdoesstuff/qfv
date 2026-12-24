//! The title's static descriptor-slot free list, kept out of the guarded
//! descriptor heap (`VICTORY_OPT_DESC_FREELIST`, Track 2a, 12-15; on for
//! the 1.0.2.1 build unless `=0` / `off`).
//!
//! **Why.** Run 2414 (`VICTORY_RE_TRACE`): every one of its 86,693
//! `fault_desc_heap` write faults came from two instructions of this free
//! list, which keeps each free slot's next link in the slot's first dword,
//! inside the 10 MiB descriptor heap our watch guards: Push's
//! `mov [rcx], edx` (+0x4fb05b8, 99.8%) and Init's link loop (+0x555e3b1).
//! Here the links live in an array of ours; nothing is written into the heap.
//!
//! **The sites** (game_scarlett_master.exe 1.0.2.1, BLAKE3 `b99f876b…`;
//! every byte below compared with the image before anything is written, by
//! `victory_loader::mips_tex_hooks::install`, and the thunks and the one
//! Init call by [`check_extra`]). Disassembled with Capstone 5.0.7 over the
//! whole `.text` (12-15): `[0x75e74e0]` (pool descriptor), `[0x75e74e8]`
//! (base) and `[0x75e74f0]` (head) have RIP-relative references in these
//! three functions only, and no absolute pointer to them is in the image;
//! the neighbouring `0x75e74f8..0x75e7538` are three sibling lists' own
//! (+0x1f76f20 / +0x1f76fb0 / +0x1f77040), never these three words.
//! - **Init** +0x555e340 (`.pdata` `[0x555e340, 0x555e3cf)`), `rcx = n`,
//!   called once (+0x2478f3c, `ecx = [a] + [b]`, `rax` unused): takes `n`
//!   slots from the pool at +0x75e7378 (`+0x156c220(&pool, &out, n, 1)`),
//!   stores `[0x75e74e0] = [0x75e7378]`, `[0x75e74e8] = out`,
//!   `[0x75e74f0] = 0`, then `[slot i] = i + 1` and `[slot n-1] = -1`
//!   (n = 0: `[slot 0] = -1`). Returns the last slot (0 if the pool had
//!   none, the words left as they were).
//! - **Push** +0x4fb0580 (a leaf of 0x58 bytes, no `.pdata`; reached only
//!   through the jumps +0x108670 and +0x4fb0570), `rcx = slot`: `idx =
//!   (slot - base) / [pool + 0x30]`; loop { `[slot] = head.lo`; CAS head
//!   `(head & !0xffffffff | idx) + (1 << 32)` }. Returns the head it
//!   replaced (two callers return it on).
//! - **Pop** +0x55ac240 (`.pdata` `[0x55ac240, 0x55ac2a8)`; reached only
//!   through the jump +0x6de60), `rcx = qword *out`: loop { `idx =
//!   head.lo`; -1: `*out = 0`; else CAS head `head & !0xffffffff |
//!   [base + idx * stride]` }; `*out = base + idx * stride`. Returns the head
//!   it replaced, or when empty the pool descriptor (first look) or the head
//!   it read last (after a lost CAS). Its callers read `*out`, not `rax`.
//!
//! **The replacement** keeps all of that, the head word with its tag (Push
//! adds 1 << 32, Pop keeps it) at `[0x75e74f0]` and the pool and base words,
//! with one change: slot `i`'s link is `links[i]`. A slot outside the
//! array (none in a sane run) keeps its link in the slot, as before. A freed
//! slot keeps its last record (no link over its tag), and Push tells the
//! create-time pins (`crate::create_pin`) that its handles let go.
//!
//! **A freed slot rests** ([`resting_on`]). The title's list is last in,
//! first out: the next view it makes gets the slot it freed last, while lists
//! in flight or being recorded can still name that slot by its number and
//! would read the new view. So Push puts the slot aside, and it goes on the
//! list once no list from before can read it ([`crate::late`]: [`REST_FRAMES`]
//! frames, then the card). Push returns the head as it is. The title does not
//! look for an empty list everywhere: with the list empty Pop takes the
//! slots that rested longest, and no more than a quarter of all slots rest.

use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

/// The switch.
const NAME: &str = "VICTORY_OPT_DESC_FREELIST";

/// The build the sites are for (its BLAKE3, hexadecimal).
pub const BUILD_1_0_2_1: &str = crate::fence_wait::BUILD_1_0_2_1;

/// Whether a freed slot rests (on unless `0` / `off`).
const REST: &str = "VICTORY_DESC_FREELIST_REST";
/// Frames a freed slot rests before the card is asked: those whose lists may
/// be recorded when it is freed.
const REST_FRAMES: u64 = 3;
/// Slots Pop takes from the resting ones when the list is empty.
const EARLY: usize = 64;

/// Image offsets of 1.0.2.1.
const INIT_RVA: usize = 0x555_e340;
const PUSH_RVA: usize = 0x4fb_0580;
const POP_RVA: usize = 0x55a_c240;
/// The pool the slots come from, and its allocation (a jump thunk).
const POOL_OBJ: usize = 0x75e_7378;
const POOL_TAKE: usize = 0x156_c220;
/// The list's words: pool descriptor, base, head.
const G_POOL: usize = 0x75e_74e0;
const G_BASE: usize = 0x75e_74e8;
const G_HEAD: usize = 0x75e_74f0;
/// The pool descriptor's slot stride.
const STRIDE_AT: u64 = 0x30;

/// Init, whole (`.pdata` `[0x555e340, 0x555e3cf)`).
const INIT_BYTES: [u8; 143] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0x48, 0x8D, 0x7C, 0x24, 0x20, 0x48, 0x8D,
    0x0D, 0x23, 0x90, 0x08, 0x02, 0x41, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x48, 0x89, 0xFA, 0x49, 0x89,
    0xF0, 0xE8, 0xBA, 0xDE, 0x00, 0xFC, 0x48, 0x8B, 0x07, 0x48, 0x85, 0xC0, 0x74, 0x5A, 0x48, 0x8B,
    0x0D, 0x03, 0x90, 0x08, 0x02, 0x48, 0xFF, 0xCE, 0x48, 0x89, 0x0D, 0x61, 0x91, 0x08, 0x02, 0x48,
    0x89, 0x05, 0x62, 0x91, 0x08, 0x02, 0x48, 0xC7, 0x05, 0x5F, 0x91, 0x08, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x48, 0x8B, 0x49, 0x30, 0x48, 0x0F, 0xAF, 0xF1, 0x48, 0x01, 0xC6, 0x48, 0x39, 0xF0, 0x73,
    0x21, 0x48, 0x89, 0xC2, 0x41, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x48, 0x01, 0xCA, 0x4C, 0x8D, 0x0C,
    0x0A, 0x44, 0x89, 0x00, 0x41, 0xFF, 0xC0, 0x48, 0x89, 0xD0, 0x48, 0x39, 0xF2, 0x4C, 0x89, 0xCA,
    0x72, 0xEB, 0xC7, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3,
];

/// Push, whole (to its `ret` at +0x4fb05d7).
const PUSH_BYTES: [u8; 88] = [
    0x48, 0x89, 0xC8, 0x48, 0x2B, 0x05, 0x5E, 0x6F, 0x63, 0x02, 0x4C, 0x8B, 0x05, 0x4F, 0x6F, 0x63,
    0x02, 0x31, 0xD2, 0x49, 0xB9, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x49, 0xBA, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x49, 0xF7, 0x70, 0x30, 0x48, 0x8B, 0x15, 0x3E, 0x6F,
    0x63, 0x02, 0x41, 0x89, 0xC0, 0x49, 0x89, 0xD3, 0x89, 0x11, 0x48, 0x89, 0xD0, 0x4D, 0x21, 0xCB,
    0x4D, 0x09, 0xC3, 0x4D, 0x01, 0xD3, 0xF0, 0x4C, 0x0F, 0xB1, 0x1D, 0x21, 0x6F, 0x63, 0x02, 0x48,
    0x39, 0xC2, 0x48, 0x89, 0xC2, 0x75, 0xDE, 0xC3,
];

/// Pop, whole (`.pdata` `[0x55ac240, 0x55ac2a8)`).
const POP_BYTES: [u8; 104] = [
    0x56, 0x57, 0x53, 0x48, 0x8B, 0x05, 0x96, 0xB2, 0x03, 0x02, 0x4C, 0x8B, 0x0D, 0x97, 0xB2, 0x03,
    0x02, 0x45, 0x31, 0xC0, 0x41, 0xBB, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0xBE, 0x00, 0x00, 0x00, 0x00,
    0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x8B, 0x50, 0x30, 0x48, 0x8B, 0x15, 0x81, 0xB2, 0x03, 0x02, 0x89,
    0xD7, 0x4C, 0x39, 0xDF, 0x74, 0x2B, 0x49, 0x0F, 0xAF, 0xFA, 0x48, 0x89, 0xD3, 0x48, 0x21, 0xF3,
    0x42, 0x8B, 0x04, 0x0F, 0x48, 0x09, 0xC3, 0x48, 0x89, 0xD0, 0xF0, 0x48, 0x0F, 0xB1, 0x1D, 0x5D,
    0xB2, 0x03, 0x02, 0x48, 0x39, 0xC2, 0x48, 0x89, 0xC2, 0x75, 0xD4, 0x4C, 0x01, 0xCF, 0x49, 0x89,
    0xF8, 0x4C, 0x89, 0x01, 0x5B, 0x5F, 0x5E, 0xC3,
];

/// The code that reaches the three, as found (12-15): Push's two jump
/// thunks, Pop's one, Init's one call, and the pool's allocation thunk.
const EXTRA: [(&str, usize, [u8; 5]); 5] = [
    ("push thunk", 0x10_8670, [0xE9, 0x0B, 0x7F, 0xEA, 0x04]),
    ("push thunk", 0x4fb_0570, [0xE9, 0x0B, 0x00, 0x00, 0x00]),
    ("pop thunk", 0x6_de60, [0xE9, 0xDB, 0xE3, 0x53, 0x05]),
    ("init call", 0x247_8f3c, [0xE8, 0xFF, 0x53, 0x0E, 0x03]),
    ("pool take thunk", POOL_TAKE, [0xE9, 0x1B, 0x00, 0x00, 0x00]),
];

/// A function replaced whole: its name, image offset, the bytes it must
/// hold, the replacement (as `victory_loader::mips_tex_hooks::Replace`).
pub struct Replace {
    pub name: &'static str,
    pub rva: usize,
    pub entry: &'static [u8],
    pub hook: usize,
}

/// The switch: on unless `0` / `off`.
pub fn wanted() -> bool {
    on_unless_off(NAME)
}

fn on_unless_off(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| {
        let v = v.to_string_lossy();
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// [`REST`], read once.
fn resting_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off(REST))
}

/// The three replacements for the build of this hash (the full 64-digit
/// BLAKE3), if there are any.
pub fn sites(blake3_hex: &str) -> Option<Vec<Replace>> {
    if !blake3_hex.eq_ignore_ascii_case(BUILD_1_0_2_1) {
        return None;
    }
    Some(vec![
        Replace {
            name: "desc freelist init",
            rva: INIT_RVA,
            entry: &INIT_BYTES,
            hook: init_hook as *const () as usize,
        },
        Replace {
            name: "desc freelist push",
            rva: PUSH_RVA,
            entry: &PUSH_BYTES,
            hook: push_hook as *const () as usize,
        },
        Replace {
            name: "desc freelist pop",
            rva: POP_RVA,
            entry: &POP_BYTES,
            hook: pop_hook as *const () as usize,
        },
    ])
}

/// Compares the code that reaches the three (and the pool's thunk) with
/// what was found, and keeps the image base for the hooks. Call before
/// installing, before any title code runs.
///
/// # Safety
/// The image of `size` bytes at `base` is mapped.
pub unsafe fn check_extra(base: usize, size: usize) -> Result<(), String> {
    for (name, rva, bytes) in EXTRA {
        if rva + bytes.len() > size {
            return Err(format!("{name} at +{rva:#x} outside the image"));
        }
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) };
        if there != bytes {
            return Err(format!("{name} at +{rva:#x} differs"));
        }
    }
    if G_HEAD + 8 > size || POOL_OBJ + 8 > size {
        return Err("the list's words lie outside the image".into());
    }
    BASE.store(base, Release);
    Ok(())
}

/// The replacements are in: the 10 s line starts.
pub fn installed() {
    INSTALLED.store(1, Release);
    tracing::info!(
        "desc freelist: the title's static descriptor free list keeps its links out of the heap \
         (+{INIT_RVA:#x} / +{PUSH_RVA:#x} / +{POP_RVA:#x}; {NAME})"
    );
    let spawned = std::thread::Builder::new()
        .name("desc-freelist".into())
        .spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                tick();
                tracing::info!("{}", line());
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(%e, "desc freelist: no thread for its line");
    }
}

/// Says why the replacements are not in.
pub fn said(why: &str) {
    tracing::info!("desc freelist: the title's own ({why})");
}

/// The 10 s line (counts since the last; `init_n` the slots Init took).
pub fn line() -> String {
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    format!(
        "desc freelist (10 s): init_n={} links={} pushes={} pops={} empty={} in_slot={} \
         resting={} early={}",
        INIT_N.load(Relaxed),
        LINKS_LEN.load(Relaxed),
        take(&PUSHES),
        take(&POPS),
        take(&EMPTY),
        take(&IN_SLOT),
        RESTING.len(),
        take(&EARLY_N),
    )
}

// ---- the replacements ---------------------------------------------------------

static BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicUsize = AtomicUsize::new(0);
/// The links (`links[i]`: slot `i`'s next, as the slot's first dword was),
/// leaked so a reader never sees them go.
static LINKS: AtomicPtr<AtomicU32> = AtomicPtr::new(std::ptr::null_mut());
static LINKS_LEN: AtomicUsize = AtomicUsize::new(0);
static INIT_N: AtomicU64 = AtomicU64::new(0);
static PUSHES: AtomicU64 = AtomicU64::new(0);
static POPS: AtomicU64 = AtomicU64::new(0);
static EMPTY: AtomicU64 = AtomicU64::new(0);
/// Pushes and pops whose slot lay outside the links (its link in the slot).
static IN_SLOT: AtomicU64 = AtomicU64::new(0);

/// The slots Push put aside, by index (all inside the links).
static RESTING: crate::late::Queue<u32> = crate::late::Queue::new();
/// Slots that went on the list before their time (none left, or too many
/// resting).
static EARLY_N: AtomicU64 = AtomicU64::new(0);

/// The low half of the head: a slot index, `u32::MAX` for none.
const LO: u64 = 0xffff_ffff;
const TAG: u64 = 1 << 32;

fn word(rva: usize) -> &'static AtomicU64 {
    let at = BASE.load(Acquire) + rva;
    // SAFETY: an 8-byte aligned word of the title's `.data` (checked inside
    // the image at install); the title's code reads it with `lock cmpxchg`
    // and plain loads, which these atomics match.
    unsafe { &*(at as *const AtomicU64) }
}

fn links() -> &'static [AtomicU32] {
    let p = LINKS.load(Acquire);
    if p.is_null() {
        return &[];
    }
    // SAFETY: a leaked boxed slice of `LINKS_LEN` links, published by the
    // Release store of `LINKS` after its length.
    unsafe { std::slice::from_raw_parts(p, LINKS_LEN.load(Relaxed)) }
}

/// The pool descriptor's slot stride.
fn stride(pool: u64) -> u64 {
    // SAFETY: the pool descriptor the title's own Init stored; its code reads
    // `[pool + 0x30]` the same way.
    unsafe { ((pool + STRIDE_AT) as *const u64).read_volatile() }
}

/// The pool's allocation: `(pool, &out, n, 1)` (the title's).
type PoolTake = unsafe extern "system" fn(u64, *mut u64, u64, u32) -> u64;

/// Init (`rcx = n`).
extern "system" fn init_hook(n: u64) -> u64 {
    let base = BASE.load(Acquire);
    let mut out = 0u64;
    // SAFETY: the title's allocation (a jump thunk checked at install) with
    // the arguments its Init passes.
    unsafe {
        let take: PoolTake = std::mem::transmute::<usize, PoolTake>(base + POOL_TAKE);
        take((base + POOL_OBJ) as u64, &mut out, n, 1);
    }
    if out == 0 {
        return 0;
    }
    // SAFETY: the pool object's first word, as Init reads it.
    let pool = unsafe { ((base + POOL_OBJ) as *const u64).read_volatile() };
    let stride = stride(pool);
    // n = 0 links slot 0 to nothing, as the title's loop does.
    let len = n.max(1);
    let last = out.wrapping_add((len - 1).wrapping_mul(stride));
    if len < u64::from(u32::MAX) {
        let links: Box<[AtomicU32]> = (0..len)
            .map(|i| {
                AtomicU32::new(if i + 1 == len {
                    u32::MAX
                } else {
                    (i + 1) as u32
                })
            })
            .collect();
        LINKS_LEN.store(links.len(), Relaxed);
        LINKS.store(Box::leak(links).as_mut_ptr(), Release);
    } else {
        // Not for a sane run: the title's own links, in the slots.
        LINKS.store(std::ptr::null_mut(), Release);
        LINKS_LEN.store(0, Relaxed);
        let mut at = out;
        let mut i = 1u32;
        while at < last {
            // SAFETY: the slots the pool just handed out.
            unsafe { (at as *mut u32).write_volatile(i) };
            i = i.wrapping_add(1);
            at = at.wrapping_add(stride);
        }
        // SAFETY: as above.
        unsafe { (last as *mut u32).write_volatile(u32::MAX) };
    }
    word(G_POOL).store(pool, SeqCst);
    word(G_BASE).store(out, SeqCst);
    word(G_HEAD).store(0, SeqCst);
    INIT_N.store(n, Relaxed);
    last
}

/// Push (`rcx = slot`).
extern "system" fn push_hook(slot: u64) -> u64 {
    let pool = word(G_POOL).load(Relaxed);
    let base = word(G_BASE).load(Relaxed);
    let stride = stride(pool);
    // `div` as the title's (64-bit, its low half kept); a zero stride
    // faulted there and is a zero index here.
    let idx = slot.wrapping_sub(base).checked_div(stride).unwrap_or(0) as u32;
    PUSHES.fetch_add(1, Relaxed);
    let inside = (idx as usize) < links().len();
    let head = if inside && resting_on() {
        // The title frees slots on its streaming thread, below the job threads,
        // whose view creations take the same lock.
        let _up = victory_mem::ceiling::raise();
        if RESTING.push(idx, crate::frame::current()) > links().len() / 4 {
            give_back_early(1);
        }
        word(G_HEAD).load(Relaxed)
    } else {
        if !inside {
            IN_SLOT.fetch_add(1, Relaxed);
        }
        put(&[idx], slot)
    };
    // The slot's handles hold no Class B pin from now (late).
    crate::create_pin::slot_freed(slot, stride);
    head
}

/// Puts slots `idx` on the list, the last one on top (one outside the links,
/// at address `slot`, comes alone). Returns the head it replaced.
fn put(idx: &[u32], slot: u64) -> u64 {
    let head = word(G_HEAD);
    let mut cur = head.load(Relaxed);
    let (Some(&bottom), Some(&top)) = (idx.first(), idx.last()) else {
        return cur;
    };
    let links = links();
    for pair in idx.windows(2) {
        links[pair[1] as usize].store(pair[0], Relaxed);
    }
    loop {
        match links.get(bottom as usize) {
            Some(l) => l.store(cur as u32, Relaxed),
            // SAFETY: the title's own store, at the slot it passed.
            None => unsafe { (slot as *mut u32).write_volatile(cur as u32) },
        }
        let new = ((cur & !LO) | u64::from(top)).wrapping_add(TAG);
        match head.compare_exchange(cur, new, SeqCst, SeqCst) {
            Ok(_) => return cur,
            Err(now) => cur = now,
        }
    }
}

/// The slots that have rested go on the list (the descriptor sync's start, at
/// every submission; one load when none rests).
pub(crate) fn tick() {
    if RESTING.len() == 0 {
        return;
    }
    let Some(b) = crate::backend::vk_if_made() else {
        return;
    };
    let _up = victory_mem::ceiling::raise();
    let rested = RESTING.take_done(
        crate::frame::current(),
        REST_FRAMES,
        || b.submit.handle().submitted(),
        || b.submit.retire().done(),
    );
    put(&rested, 0);
}

/// The `n` slots that rested longest go on the list now. Whether there was one.
fn give_back_early(n: usize) -> bool {
    let early = RESTING.take_oldest(n);
    put(&early, 0);
    EARLY_N.fetch_add(early.len() as u64, Relaxed);
    !early.is_empty()
}

/// Pop (`rcx = qword *out`).
extern "system" fn pop_hook(out: *mut u64) -> u64 {
    let pool = word(G_POOL).load(Relaxed);
    let base = word(G_BASE).load(Relaxed);
    let stride = stride(pool);
    let links = links();
    let head = word(G_HEAD);
    let mut cur = head.load(Acquire);
    let mut first = true;
    loop {
        let idx = cur as u32;
        if idx == u32::MAX {
            if RESTING.len() != 0 && give_back_early(EARLY) {
                cur = head.load(Acquire);
                continue;
            }
            // SAFETY: the title's out pointer.
            unsafe { out.write(0) };
            EMPTY.fetch_add(1, Relaxed);
            return if first { pool } else { cur };
        }
        let at = u64::from(idx).wrapping_mul(stride).wrapping_add(base);
        let next = match links.get(idx as usize) {
            Some(l) => l.load(Relaxed),
            None => {
                IN_SLOT.fetch_add(1, Relaxed);
                // SAFETY: the title's own load, at the slot the head names.
                unsafe { (at as *const u32).read_volatile() }
            }
        };
        let new = (cur & !LO) | u64::from(next);
        match head.compare_exchange(cur, new, SeqCst, SeqCst) {
            Ok(_) => {
                // SAFETY: the title's out pointer.
                unsafe { out.write(at) };
                POPS.fetch_add(1, Relaxed);
                return cur;
            }
            Err(now) => {
                cur = now;
                first = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test owns the statics (they are process-wide): Init over a fake
    /// image, then pushes and pops against what the title's code does.
    #[test]
    fn the_list_keeps_the_titles_head_and_order_with_links_of_its_own() {
        // A fake image: the list's words and the pool object, at their
        // offsets from a base; the pool take is not called (Init is not
        // run): the words are set as Init leaves them.
        const N: usize = 5;
        const STRIDE: u64 = 64;
        let image = vec![0u64; (G_HEAD + 64) / 8].into_boxed_slice();
        let base = Box::leak(image).as_ptr() as usize;
        let slots = vec![0xAAAA_AAAAu32; (N + 1) * STRIDE as usize / 4].into_boxed_slice();
        let slots = Box::leak(slots).as_ptr() as u64;
        let pool_desc = vec![0u64; 8].into_boxed_slice();
        let pool_desc = Box::leak(pool_desc).as_mut_ptr();
        // SAFETY: our leaked descriptor.
        unsafe { pool_desc.add(STRIDE_AT as usize / 8).write(STRIDE) };
        BASE.store(base, Release);
        word(G_POOL).store(pool_desc as u64, SeqCst);
        word(G_BASE).store(slots, SeqCst);
        word(G_HEAD).store(0, SeqCst);
        let own: Box<[AtomicU32]> = (0..N as u32)
            .map(|i| AtomicU32::new(if i + 1 == N as u32 { u32::MAX } else { i + 1 }))
            .collect();
        LINKS_LEN.store(own.len(), Relaxed);
        LINKS.store(Box::leak(own).as_mut_ptr(), Release);
        let slot = |i: u64| slots + i * STRIDE;
        let mut out = 0u64;
        // Pops in order 0, 1, 2; the head keeps its tag; rax is the head
        // replaced.
        assert_eq!(pop_hook(&mut out), 0);
        assert_eq!(out, slot(0));
        assert_eq!(pop_hook(&mut out), 1);
        assert_eq!(out, slot(1));
        assert_eq!(pop_hook(&mut out), 2);
        assert_eq!(out, slot(2));
        assert_eq!(word(G_HEAD).load(SeqCst), 3);
        // Push 1 without a rest: head = 1 with the tag up one; its link is the
        // old head; rax is the head replaced.
        assert_eq!(put(&[1], slot(1)), 3);
        assert_eq!(word(G_HEAD).load(SeqCst), TAG | 1);
        assert_eq!(links()[1].load(SeqCst), 3);
        // Nothing was written into the slots.
        // SAFETY: our leaked slots.
        let first = |i: u64| unsafe { (slot(i) as *const u32).read() };
        assert!((0..N as u64).all(|i| first(i) == 0xAAAA_AAAA));
        // Pop 1, 3, 4, then empty: `*out = 0`, rax the pool descriptor.
        assert_eq!(pop_hook(&mut out), TAG | 1);
        assert_eq!(out, slot(1));
        assert_eq!(pop_hook(&mut out), TAG | 3);
        assert_eq!(out, slot(3));
        assert_eq!(pop_hook(&mut out), TAG | 4);
        assert_eq!(out, slot(4));
        out = 7;
        assert_eq!(pop_hook(&mut out), pool_desc as u64);
        assert_eq!(out, 0);
        assert_eq!(word(G_HEAD).load(SeqCst), TAG | LO);
        // A slot past the links (slot N: the slots have room for one more)
        // keeps its link in the slot, as the title's code does.
        assert_eq!(push_hook(slot(N as u64)), TAG | LO);
        assert_eq!(first(N as u64), u32::MAX);
        assert_eq!(IN_SLOT.load(SeqCst), 1);
        assert_eq!(word(G_HEAD).load(SeqCst), (2 * TAG) | N as u64);
        assert_eq!(pop_hook(&mut out), (2 * TAG) | N as u64);
        assert_eq!(out, slot(N as u64));
        assert_eq!(IN_SLOT.load(SeqCst), 2);

        // A freed slot rests: the list and its head stay as they are, and the
        // next pop gets another slot although this one was freed last. All
        // five are out; 2 and 4 go back without a rest first.
        let head = put(&[2, 4], 0);
        assert_eq!(head, (2 * TAG) | LO);
        assert_eq!(word(G_HEAD).load(SeqCst), (3 * TAG) | 4);
        let give = |now, epoch| {
            let e = || victory_mem::GpuEpoch([epoch; 3]);
            let rested = RESTING.take_done(now, REST_FRAMES, e, e);
            put(&rested, 0);
            rested
        };
        assert_eq!(push_hook(slot(0)), (3 * TAG) | 4);
        assert_eq!(word(G_HEAD).load(SeqCst), (3 * TAG) | 4);
        assert_eq!(links()[0].load(SeqCst), 1, "no link of its own yet");
        assert_eq!(pop_hook(&mut out), (3 * TAG) | 4);
        assert_eq!(out, slot(4));
        // Rested, it is on top. (Far ahead of the frame clock it was put
        // aside with, which other tests may move.)
        assert_eq!(give(0, 9), []);
        assert_eq!(give(u64::MAX, 9), [0]);
        assert_eq!(pop_hook(&mut out), 4 * TAG);
        assert_eq!(out, slot(0));
        assert_eq!(pop_hook(&mut out), (4 * TAG) | 2);
        assert_eq!(out, slot(2));
        // Empty with a slot resting: that one, before its time, not "none".
        push_hook(slot(3));
        assert_eq!(EARLY_N.load(SeqCst), 0);
        pop_hook(&mut out);
        assert_eq!(out, slot(3));
        assert_eq!(EARLY_N.load(SeqCst), 1);
        // More than a quarter of the slots resting: the oldest goes back.
        push_hook(slot(1));
        push_hook(slot(2));
        assert_eq!((RESTING.len(), EARLY_N.load(SeqCst)), (1, 2));
        pop_hook(&mut out);
        assert_eq!(out, slot(1));
        pop_hook(&mut out);
        assert_eq!(out, slot(2));
        pop_hook(&mut out);
        assert_eq!(out, 0, "none left");
    }

    #[test]
    fn the_sites_are_for_the_one_build_and_whole_functions() {
        assert!(sites("0000").is_none());
        let s = sites(&BUILD_1_0_2_1.to_ascii_uppercase()).expect("1.0.2.1");
        assert_eq!(s.len(), 3);
        // Each ends in `ret`; Init and Pop span their `.pdata` ranges.
        assert!(s.iter().all(|r| r.entry.last() == Some(&0xC3)));
        assert_eq!(INIT_RVA + INIT_BYTES.len(), 0x555_e3cf);
        assert_eq!(POP_RVA + POP_BYTES.len(), 0x55a_c2a8);
        assert_eq!(PUSH_RVA + PUSH_BYTES.len(), 0x4fb_05d8);
        // The thunks land on the functions.
        let lands = |rva: usize, b: [u8; 5]| {
            (rva as i64 + 5 + i64::from(i32::from_le_bytes([b[1], b[2], b[3], b[4]]))) as usize
        };
        assert_eq!(lands(EXTRA[0].1, EXTRA[0].2), PUSH_RVA);
        assert_eq!(lands(EXTRA[1].1, EXTRA[1].2), PUSH_RVA);
        assert_eq!(lands(EXTRA[2].1, EXTRA[2].2), POP_RVA);
        assert_eq!(lands(EXTRA[3].1, EXTRA[3].2), INIT_RVA);
    }
}
