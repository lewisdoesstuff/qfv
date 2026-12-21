//! A guard for map data the title registered without a loader object
//! (`VICTORY_PATCH_MAPDATA_GUARD`, on; `=0` / `off`: the title's code as it
//! is), and the diagnostics that tell why.
//!
//! **The crash** (12-19, frame 49,698, ~20 min into play, SRL
//! `int_air_int_air_mcs3_boss_wife_captured` prestreaming): an unhandled
//! null read at +0x7b619c, `mov r15, [rdi]` with `rdi = 0`, inside the map
//! data store's place function. Image offsets below are
//! `game_scarlett_master.exe` 1.0.2.1 (BLAKE3 `b99f876b74d4a77f…`); any
//! other build is left alone.
//!
//! **The store** (vtable at +0x61ced80): slot 3 (+0x4659b0) registers a
//! finished type-4 request (the drain at +0x9da810 calls it for each, sets
//! the job's state to 8 and queues it for placement); slot 6 (+0x7b60f0)
//! places it (the placement loop at +0x258b150 calls it through
//! `call [rax+0x30]` at +0x258bd6d, ignores its return value, sets the
//! request's state to 5 and queues the job on the engine's +0x16718 list);
//! slot 7 (+0xba4bb0) activates it (the update at +0x9d9750 pops that list
//! and calls `call [rax+0x38]` at +0x9d9a23).
//!
//! - **Registration** builds a 0x98-byte record on its stack and inserts it,
//!   keyed by the global streaming index, in a table shared with two other
//!   stores (+0x7528c50, lock +0x7528c58) through +0x465ad0 `(index, rec)`.
//!   `rec+0x10` is the loader object. It is zeroed first and set only by
//!   +0x9dfd80, through +0x465c20; it stays null when +0x4080d30 returns
//!   null (+0x9dfd80 is not called), when the parse +0x4080d90 reports 0 or
//!   a status other than 1/2, when +0x1b164c0 fails (+0x9e0063), or when
//!   a type lookup (+0x4e95f70) misses: every one a failure to parse the
//!   map data's bytes. The title writes those zeros on purpose; nothing
//!   downstream checks for them.
//! - **Place** (+0x7b60f0): `index = (store[+8] + (local & 0x3fffff)) &
//!   0xfffffff`; +0x54067b0 copies the record out (**inserting a zeroed one
//!   when there is none**), +0x7b6330 erases it, +0x4da24a0 finds the def
//!   slot, then `mov r15, [rdi]` (+0x7b619c) calls the loader's slot 1,
//!   whose return (the placed object) gets the loader at +0x28 and the
//!   record's +0x18..+0x8a, and is stored in the def slot. `rdi == 0` there
//!   is either **H2** (registered with a null loader) or **H1** (no record:
//!   never registered, or placed already).
//! - **Activate** (+0xba4bb0) reads the placed object (`mov rax, [def]`,
//!   +0xba4be6) and its +0xa0 and +0x28 with no check either.
//!
//! **The guard** (three sites, all checked against FNV-1a hashes of their
//! functions and the exact bytes they displace before anything is written):
//! - **B, place** (+0x7b619c, 8 bytes): `jmp` to a stub that runs the three
//!   displaced instructions when the loader is there and returns to
//!   +0x7b61a4; when it is null, it calls [`on_null_place`] and leaves
//!   through the function's own epilogue (+0x7b6242). By then the record is
//!   consumed (erased) and the def slot is untouched (no placed object), so
//!   the store's table is as after any placement; the caller reads nothing
//!   back.
//! - **C, activate** (+0xba4be6, 6 bytes): the request still goes to state 5
//!   and is activated next frame, and the activation would fault on the
//!   empty def slot. The stub loads the placed object; when it is null it
//!   calls [`on_null_activate`] and leaves through +0xba4ce0 (nothing was
//!   written before that point; no instance is made, the dependencies keep
//!   their counts). Slot 22 (+0x1f6e470, asked right after) checks the
//!   object for null itself. The map data stays unloaded: whatever it
//!   placed is missing from the world, instead of the process ending.
//!   B is placed only if C is.
//! - **A, register** (the map data store's own `call +0x465ad0` at
//!   +0x465a53, pointed at a relay of ours; the insert itself is shared with
//!   two other stores, whose records may hold no loader by design: run 2421
//!   saw two at boot when the whole insert was detoured): a map data record
//!   inserted with a null loader is noted in a ring of the last [`RING`]
//!   indices ([`NullRing`]) with a rate-limited warning; one inserted with a
//!   loader takes its index back out. B's warning says which case it hit.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The build the offsets are for (the start of its BLAKE3, hexadecimal).
pub const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// A title function compared whole before any of it is patched.
#[derive(Debug, Clone, Copy)]
pub struct Func {
    pub name: &'static str,
    pub at: usize,
    pub len: usize,
    /// FNV-1a 64 of its bytes (`spin_fixes::fnv1a`).
    pub fnv: u64,
}

/// The store's place function (slot 6).
pub const PLACE_FN: Func = Func {
    name: "map data place (+0x7b60f0)",
    at: 0x7b_60f0,
    len: 0x167,
    fnv: 0x35cd_38d0_18a4_d344,
};
/// The store's activate function (slot 7).
pub const ACTIVATE_FN: Func = Func {
    name: "map data activate (+0xba4bb0)",
    at: 0xba_4bb0,
    len: 0x260,
    fnv: 0x4540_7da2_0a68_05d8,
};
/// The store's register function (slot 3), which ends with the insert.
pub const REGISTER_FN: Func = Func {
    name: "map data register (+0x4659b0)",
    at: 0x46_59b0,
    len: 0xb8,
    fnv: 0xf0c6_29a9_cffa_6123,
};
/// The record insert `(index, rec)` registration ends with (shared).
pub const INSERT_FN: Func = Func {
    name: "map data record insert (+0x465ad0)",
    at: 0x46_5ad0,
    len: 0x65,
    fnv: 0x1bf0_7679_42e4_32a1,
};

/// A site replaced by a `jmp rel32` to a stub of ours.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub at: usize,
    /// The whole instructions the jump covers (the stub runs them).
    pub bytes: &'static [u8],
    /// Where the stub goes on when the pointer is there.
    pub resume: usize,
    /// The function's epilogue, for a null.
    pub bail: usize,
}

/// B: `mov r15, [rdi] ; mov rcx, rdi ; mov edx, ebx`.
pub const PLACE_SITE: Site = Site {
    at: 0x7b_619c,
    bytes: &[0x4c, 0x8b, 0x3f, 0x48, 0x89, 0xf9, 0x89, 0xda],
    resume: 0x7b_61a4,
    bail: 0x7b_6242,
};
/// C: `mov rax, [rax] ; xor r9d, r9d`.
pub const ACTIVATE_SITE: Site = Site {
    at: 0xba_4be6,
    bytes: &[0x48, 0x8b, 0x00, 0x45, 0x31, 0xc9],
    resume: 0xba_4bec,
    bail: 0xba_4ce0,
};
/// A: register's `call +0x465ad0` (`e8 rel32`), whose target becomes a
/// relay to [`insert_hook`]; the hook calls the insert itself.
pub const INSERT_CALL: usize = 0x46_5a53;
/// Its bytes: `call +0x465ad0`.
pub const INSERT_CALL_BYTES: [u8; 5] = [0xe8, 0x78, 0, 0, 0];

/// The bytes of a `call rel32` at `at` to `to`; `None` out of reach.
pub fn call_rel32(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let r = rel.to_le_bytes();
    Some([0xe8, r[0], r[1], r[2], r[3]])
}

/// The record's loader object and the resource it was made from.
const REC_LOADER: usize = 0x10;
const REC_ROOT: usize = 0x08;
/// The global streaming index's bits.
const INDEX_MASK: u32 = 0x0fff_ffff;

/// Whether the guard is wanted (`VICTORY_PATCH_MAPDATA_GUARD`, on unless
/// `0` / `off`).
pub fn wanted() -> bool {
    std::env::var("VICTORY_PATCH_MAPDATA_GUARD").map_or(true, |v| {
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

// ---- the stubs --------------------------------------------------------------

/// `jmp [rip+0]` followed by the target.
fn jump_abs(code: &mut Vec<u8>, to: usize) {
    code.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    code.extend_from_slice(&(to as u64).to_le_bytes());
}

/// B's stub. Non-null: the displaced `mov r15, [rdi] ; mov rcx, rdi ; mov
/// edx, ebx`, then `resume`. Null: `handler(ecx = [rsp+0x28] the index, edx
/// = ebx the local index, r8 = rax the def slot, r9 = r14 the store)`, then
/// `bail`. The frame is 16-byte aligned at the site and its own 32 bytes of
/// home space are free (the function calls with this `rsp`).
pub fn place_stub(handler: usize, resume: usize, bail: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(80);
    c.extend_from_slice(&[0x48, 0x85, 0xff]); // test rdi, rdi
    c.extend_from_slice(&[0x74, 0]); // jz null
    let jz = c.len();
    c.extend_from_slice(&[0x4c, 0x8b, 0x3f]); // mov r15, [rdi]
    c.extend_from_slice(&[0x48, 0x89, 0xf9]); // mov rcx, rdi
    c.extend_from_slice(&[0x89, 0xda]); // mov edx, ebx
    jump_abs(&mut c, resume);
    c[jz - 1] = (c.len() - jz) as u8;
    c.extend_from_slice(&[0x8b, 0x4c, 0x24, 0x28]); // mov ecx, [rsp+0x28]
    c.extend_from_slice(&[0x89, 0xda]); // mov edx, ebx
    c.extend_from_slice(&[0x49, 0x89, 0xc0]); // mov r8, rax
    c.extend_from_slice(&[0x4d, 0x89, 0xf1]); // mov r9, r14
    call_tail(&mut c, handler, bail);
    c
}

/// C's stub. `mov rax, [rax]`; non-null: the displaced `xor r9d, r9d`,
/// then `resume`. Null: `handler(ecx = esi the local index, rdx = rdi the
/// store)`, then `bail` (aligned and with home space as B's).
pub fn activate_stub(handler: usize, resume: usize, bail: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(64);
    c.extend_from_slice(&[0x48, 0x8b, 0x00]); // mov rax, [rax]
    c.extend_from_slice(&[0x48, 0x85, 0xc0]); // test rax, rax
    c.extend_from_slice(&[0x74, 0]); // jz null
    let jz = c.len();
    c.extend_from_slice(&[0x45, 0x31, 0xc9]); // xor r9d, r9d
    jump_abs(&mut c, resume);
    c[jz - 1] = (c.len() - jz) as u8;
    c.extend_from_slice(&[0x89, 0xf1]); // mov ecx, esi
    c.extend_from_slice(&[0x48, 0x89, 0xfa]); // mov rdx, rdi
    call_tail(&mut c, handler, bail);
    c
}

/// `call [rip+d] ; jmp [rip+0] ; dq bail ; dq handler`.
fn call_tail(c: &mut Vec<u8>, handler: usize, bail: usize) {
    // The handler's address follows the 6-byte call and the 14-byte jump.
    c.extend_from_slice(&[0xff, 0x15]);
    c.extend_from_slice(&14i32.to_le_bytes());
    jump_abs(c, bail);
    c.extend_from_slice(&(handler as u64).to_le_bytes());
}

/// The bytes over a site: `jmp rel32` to `stub`, `int3`s after it (never
/// run: the stub comes back past them). `None` out of a rel32's reach.
pub fn site_jump(site_at: usize, len: usize, stub: usize) -> Option<Vec<u8>> {
    let rel = i32::try_from(stub as i64 - (site_at as i64 + 5)).ok()?;
    let mut c = vec![0xe9];
    c.extend_from_slice(&rel.to_le_bytes());
    c.resize(len.max(5), 0xcc);
    Some(c)
}

// ---- H1 / H2 ----------------------------------------------------------------

/// Indices the ring remembers.
pub const RING: usize = 64;
const EMPTY: u32 = u32::MAX;

/// The last [`RING`] streaming indices registered with a null loader.
/// Lock-free: a note overwrites the oldest slot; an index registered again
/// with a loader is taken out.
pub struct NullRing {
    slots: [AtomicU32; RING],
    next: AtomicUsize,
    /// Indices ever noted (a miss past [`RING`] of them may be an evicted H2).
    noted: AtomicU64,
}

impl Default for NullRing {
    fn default() -> Self {
        Self::new()
    }
}

impl NullRing {
    pub const fn new() -> NullRing {
        NullRing {
            slots: [const { AtomicU32::new(EMPTY) }; RING],
            next: AtomicUsize::new(0),
            noted: AtomicU64::new(0),
        }
    }

    pub fn note(&self, index: u32) {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % RING;
        self.slots[i].store(index & INDEX_MASK, Ordering::Release);
        self.noted.fetch_add(1, Ordering::Relaxed);
    }

    pub fn contains(&self, index: u32) -> bool {
        let index = index & INDEX_MASK;
        self.slots
            .iter()
            .any(|s| s.load(Ordering::Acquire) == index)
    }

    /// Takes `index` out (it was registered again, with a loader).
    pub fn clear(&self, index: u32) {
        if self.noted.load(Ordering::Relaxed) == 0 {
            return;
        }
        let index = index & INDEX_MASK;
        for s in &self.slots {
            let _ = s.compare_exchange(index, EMPTY, Ordering::AcqRel, Ordering::Relaxed);
        }
    }

    pub fn noted(&self) -> u64 {
        self.noted.load(Ordering::Relaxed)
    }

    /// Which case a null at placement of `index` is.
    pub fn classify(&self, index: u32) -> Case {
        if self.contains(index) {
            Case::H2
        } else if self.noted() > RING as u64 {
            Case::H1OrEvicted
        } else {
            Case::H1
        }
    }
}

/// Why a placement found no loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Case {
    /// Registered with a null loader (the map data's bytes did not parse).
    H2,
    /// No record at placement (never registered, or placed already).
    H1,
    /// Not in the ring, but more nulls were registered than it keeps.
    H1OrEvicted,
}

impl Case {
    pub fn label(self) -> &'static str {
        match self {
            Case::H2 => "H2 (registered with a null loader: its map data did not parse)",
            Case::H1 => "H1 (no record at placement: never registered, or placed already)",
            Case::H1OrEvicted => "H1, or an H2 evicted from the ring",
        }
    }
}

static NULLS: NullRing = NullRing::new();
/// Nulls registered, placements skipped (H2, H1), activations skipped.
static REGISTERED_NULL: AtomicU64 = AtomicU64::new(0);
static PLACED_H2: AtomicU64 = AtomicU64::new(0);
static PLACED_H1: AtomicU64 = AtomicU64::new(0);
static ACTIVATED_NULL: AtomicU64 = AtomicU64::new(0);
static ORIG_INSERT: AtomicUsize = AtomicUsize::new(0);

/// The first 16 of a kind are logged, then every power of two.
fn loud(n: u64) -> bool {
    n <= 16 || n.is_power_of_two()
}

/// What the guard has seen: (registered null, placed H2, placed H1,
/// activations skipped).
pub fn counts() -> [u64; 4] {
    [
        REGISTERED_NULL.load(Ordering::Relaxed),
        PLACED_H2.load(Ordering::Relaxed),
        PLACED_H1.load(Ordering::Relaxed),
        ACTIVATED_NULL.load(Ordering::Relaxed),
    ]
}

/// A record of `index` registered (`rec` its 0x98 bytes): a null loader is
/// noted, a loader takes the index out of the ring.
///
/// # Safety
/// `rec` is null or the title's record, alive for the call.
pub unsafe fn note_registration(ring: &NullRing, index: u32, rec: *const u8) -> bool {
    if rec.is_null() {
        return false;
    }
    // SAFETY: the record's first 0x18 bytes, by the contract.
    let (loader, root) = unsafe {
        (
            rec.add(REC_LOADER).cast::<u64>().read_unaligned(),
            rec.add(REC_ROOT).cast::<u64>().read_unaligned(),
        )
    };
    if loader != 0 {
        ring.clear(index);
        return false;
    }
    ring.note(index);
    let n = REGISTERED_NULL.fetch_add(1, Ordering::Relaxed) + 1;
    if loud(n) {
        tracing::warn!(
            index = format_args!("{:#x}", index & INDEX_MASK),
            root = format_args!("{root:#x}"),
            count = n,
            "mapdata guard: a map data record was registered with a null loader \
             (its bytes did not parse; H2 if it is placed)"
        );
    }
    true
}

extern "system" fn insert_hook(index: u64, rec: *const u8) -> u64 {
    // SAFETY: the insert as it was (two arguments; `rax` passed back).
    let original: extern "system" fn(u64, *const u8) -> u64 =
        unsafe { std::mem::transmute(ORIG_INSERT.load(Ordering::Acquire)) };
    // SAFETY: the record the title passes, on its caller's stack.
    unsafe { note_registration(&NULLS, index as u32, rec) };
    original(index, rec)
}

/// B's handler: a placement found no loader and is skipped.
pub extern "system" fn on_null_place(index: u32, local: u32, def: usize, store: usize) {
    let case = NULLS.classify(index);
    let counter = if case == Case::H2 {
        &PLACED_H2
    } else {
        &PLACED_H1
    };
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if loud(n) {
        // The def slot's placed object (an H1 placed twice keeps its first).
        let placed = if def == 0 {
            0
        } else {
            // SAFETY: the def slot the title just looked up, in its pool.
            unsafe { (def as *const u64).read_volatile() }
        };
        tracing::warn!(
            case = case.label(),
            index = format_args!("{:#x}", index & INDEX_MASK),
            local = format_args!("{local:#x}"),
            def = format_args!("{def:#x}"),
            placed = format_args!("{placed:#x}"),
            store = format_args!("{store:#x}"),
            count = n,
            "mapdata guard: map data placed without a loader object; placement skipped \
             (the title would have crashed at +0x7b619c)"
        );
    }
}

/// C's handler: an activation found no placed object and is skipped.
pub extern "system" fn on_null_activate(local: u32, store: usize) {
    let n = ACTIVATED_NULL.fetch_add(1, Ordering::Relaxed) + 1;
    if loud(n) {
        tracing::warn!(
            local = format_args!("{local:#x}"),
            store = format_args!("{store:#x}"),
            count = n,
            "mapdata guard: map data activated without a placed object; activation skipped \
             (it stays unloaded)"
        );
    }
}

// ---- checks and install -----------------------------------------------------

/// Whether `f` hashes as expected in the image at `base` (`size` bytes).
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
pub unsafe fn func_matches(base: usize, size: usize, f: &Func) -> bool {
    if f.at.checked_add(f.len).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: inside the mapped image.
    let bytes = unsafe { std::slice::from_raw_parts((base + f.at) as *const u8, f.len) };
    crate::spin_fixes::fnv1a(&[bytes]) == f.fnv
}

/// Whether the image's bytes at `at` are `want`.
///
/// # Safety
/// As [`func_matches`].
pub unsafe fn bytes_are(base: usize, size: usize, at: usize, want: &[u8]) -> bool {
    if at.checked_add(want.len()).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: inside the mapped image.
    unsafe { std::slice::from_raw_parts((base + at) as *const u8, want.len()) == want }
}

/// What [`install`] did.
#[derive(Debug)]
pub struct Installed {
    /// A: the registration observer.
    pub register: Result<(), String>,
    /// C, then B (B only with C).
    pub activate: Result<(), String>,
    pub place: Result<(), String>,
}

/// Checks everything first: the build, the three functions' hashes and
/// the bytes at each site.
///
/// # Safety
/// As [`func_matches`].
pub unsafe fn check(base: usize, size: usize, hash: &str) -> Result<(), String> {
    if !hash.starts_with(BUILD_1_0_2_1) {
        return Err(format!("not 1.0.2.1 ({BUILD_1_0_2_1}…)"));
    }
    for f in [&PLACE_FN, &ACTIVATE_FN, &REGISTER_FN, &INSERT_FN] {
        // SAFETY: the caller's promise.
        if !unsafe { func_matches(base, size, f) } {
            return Err(format!("{}: its bytes are not the ones expected", f.name));
        }
    }
    for (what, at, bytes) in [
        ("place site", PLACE_SITE.at, PLACE_SITE.bytes),
        ("activate site", ACTIVATE_SITE.at, ACTIVATE_SITE.bytes),
        (
            "register's insert call",
            INSERT_CALL,
            &INSERT_CALL_BYTES[..],
        ),
    ] {
        // SAFETY: the caller's promise.
        if !unsafe { bytes_are(base, size, at, bytes) } {
            return Err(format!(
                "{what} {at:#x}: its bytes are not the ones expected"
            ));
        }
    }
    Ok(())
}

/// Writes `code` over the title's bytes at `at` (made writable, given their
/// protection back, the instruction cache flushed).
///
/// # Safety
/// `at..at + code.len()` is mapped code no thread runs.
#[cfg(windows)]
unsafe fn write_code(at: usize, code: &[u8]) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0u32;
    // SAFETY: by the contract.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(format!("the code at {at:#x} cannot be made writable"));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        let mut ignored = 0u32;
        VirtualProtect(at as *const _, code.len(), old, &mut ignored);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Ok(())
}

/// Places B's and C's stubs and A's relay on a page of ours near the
/// image; their addresses.
#[cfg(windows)]
fn place_stubs(base: usize) -> Result<(usize, usize, usize), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let page = crate::streamed_wcheap_hooks::near_page(base + PLACE_SITE.at)
        .ok_or("no free page near the image")?;
    let place = place_stub(
        on_null_place as *const () as usize,
        base + PLACE_SITE.resume,
        base + PLACE_SITE.bail,
    );
    let activate = activate_stub(
        on_null_activate as *const () as usize,
        base + ACTIVATE_SITE.resume,
        base + ACTIVATE_SITE.bail,
    );
    let mut relay = Vec::with_capacity(14);
    jump_abs(&mut relay, insert_hook as *const () as usize);
    let (b, c) = (page, page + place.len().next_multiple_of(16));
    let a = c + activate.len().next_multiple_of(16);
    // SAFETY: our fresh read-write page, big enough for all three (< 256
    // bytes).
    unsafe {
        std::ptr::copy_nonoverlapping(place.as_ptr(), b as *mut u8, place.len());
        std::ptr::copy_nonoverlapping(activate.as_ptr(), c as *mut u8, activate.len());
        std::ptr::copy_nonoverlapping(relay.as_ptr(), a as *mut u8, relay.len());
        let mut old = 0u32;
        if VirtualProtect(page as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err("our stub page cannot be made executable".into());
        }
        FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x1000);
    }
    Ok((b, c, a))
}

/// Installs the guard in the image of `size` bytes at `base` whose BLAKE3
/// is `hash`: everything is checked first ([`check`]), then C, then B (only
/// with C), then A.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize, hash: &str) -> Result<Installed, String> {
    // SAFETY: the caller's promise.
    unsafe { check(base, size, hash) }?;
    let (place, activate, relay) = match place_stubs(base) {
        Ok(stubs) => (Ok(stubs.0), Ok(stubs.1), Ok(stubs.2)),
        Err(e) => (Err(e.clone()), Err(e.clone()), Err(e)),
    };
    let activate = activate.and_then(|stub| {
        let code = site_jump(base + ACTIVATE_SITE.at, ACTIVATE_SITE.bytes.len(), stub)
            .ok_or("the stub is out of a jump's reach")?;
        // SAFETY: checked above; nothing runs the title yet.
        unsafe { write_code(base + ACTIVATE_SITE.at, &code) }
    });
    let place = match (&activate, place) {
        (Err(_), _) => Err("not without the activate site".to_string()),
        (Ok(()), Err(e)) => Err(e),
        (Ok(()), Ok(stub)) => {
            site_jump(base + PLACE_SITE.at, PLACE_SITE.bytes.len(), stub)
                .ok_or_else(|| "the stub is out of a jump's reach".to_string())
                .and_then(|code| {
                    // SAFETY: as above.
                    unsafe { write_code(base + PLACE_SITE.at, &code) }
                })
        }
    };
    // The hook calls the insert as it is (only this call goes through it).
    ORIG_INSERT.store(base + INSERT_FN.at, Ordering::Release);
    let register = relay.and_then(|relay| {
        let code =
            call_rel32(base + INSERT_CALL, relay).ok_or("the relay is out of a call's reach")?;
        // SAFETY: checked above; the relay jumps to a hook with the insert's
        // signature.
        unsafe { write_code(base + INSERT_CALL, &code) }
    });
    Ok(Installed {
        register,
        activate,
        place,
    })
}

/// [`install`] when [`wanted`], with its startup line.
///
/// # Safety
/// As [`install`].
#[cfg(windows)]
pub unsafe fn install_asked(base: usize, size: usize, hash: &str) {
    if !wanted() {
        tracing::info!("mapdata guard: off (VICTORY_PATCH_MAPDATA_GUARD=0)");
        return;
    }
    // SAFETY: forwarded.
    match unsafe { install(base, size, hash) } {
        Ok(Installed {
            register: Ok(()),
            activate: Ok(()),
            place: Ok(()),
        }) => tracing::info!(
            "mapdata guard: installed (place +0x7b619c, activate +0xba4be6, register +0x465a53; \
             VICTORY_PATCH_MAPDATA_GUARD=0 off)"
        ),
        Ok(partly) => tracing::warn!(?partly, "mapdata guard: not every site was placed"),
        Err(why) => tracing::warn!(%why, "mapdata guard: not installed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sites_lie_in_their_functions_and_the_jumps_fit() {
        for (site, f) in [(PLACE_SITE, PLACE_FN), (ACTIVATE_SITE, ACTIVATE_FN)] {
            let end = f.at + f.len;
            assert!(
                site.at > f.at && site.at + site.bytes.len() <= end,
                "{}",
                f.name
            );
            assert_eq!(site.resume, site.at + site.bytes.len(), "{}", f.name);
            assert!(site.bail > site.resume && site.bail < end, "{}", f.name);
            assert!(site.bytes.len() >= 5);
        }
        // A's call lies in register and reaches the insert.
        const {
            assert!(
                INSERT_CALL > REGISTER_FN.at && INSERT_CALL + 5 <= REGISTER_FN.at + REGISTER_FN.len
            );
        }
        assert_eq!(
            call_rel32(INSERT_CALL, INSERT_FN.at),
            Some(INSERT_CALL_BYTES)
        );
        assert!(call_rel32(0x1_0000_0000, 0x10).is_none());
        assert_eq!(PLACE_SITE.bail, 0x7b_6242, "add rsp, 0x140 ; pops ; ret");
        assert_eq!(ACTIVATE_SITE.bail, 0xba_4ce0, "add rsp, 0x38 ; pops ; ret");
    }

    #[test]
    fn a_site_jump_reaches_its_stub_and_pads_with_int3() {
        let j = site_jump(0x1000, 8, 0x2000).unwrap();
        assert_eq!(j.len(), 8);
        assert_eq!(j[0], 0xe9);
        let rel = i32::from_le_bytes(j[1..5].try_into().unwrap());
        assert_eq!(0x1000 + 5 + rel as i64, 0x2000);
        assert_eq!(&j[5..], &[0xcc; 3]);
        // Backwards too, and out of reach is refused.
        let j = site_jump(0x8000_0000, 6, 0x7000_0000).unwrap();
        let rel = i32::from_le_bytes(j[1..5].try_into().unwrap());
        assert_eq!(0x8000_0000i64 + 5 + rel as i64, 0x7000_0000);
        assert!(site_jump(0x1_0000_0000, 6, 0x10).is_none());
    }

    /// The stubs' layout: the branch over the non-null path lands on the
    /// null path, the call reads the handler's address at the stub's end,
    /// and each absolute jump carries its target.
    #[test]
    fn the_stubs_are_laid_out_as_encoded() {
        let (h, r, b) = (
            0x1111_2222_3333_4444,
            0x5555_6666_7777_8888,
            0x9999_aaaa_bbbb_cccc,
        );
        let check = |c: &[u8], jz_at: usize, displaced: &[u8]| {
            assert_eq!(c[jz_at], 0x74);
            let null = jz_at + 2 + c[jz_at + 1] as usize;
            // Non-null: the displaced instructions, then `jmp [rip+0] ; resume`.
            let after = jz_at + 2;
            assert_eq!(&c[after..after + displaced.len()], displaced);
            let j = after + displaced.len();
            assert_eq!(&c[j..j + 6], &[0xff, 0x25, 0, 0, 0, 0]);
            assert_eq!(u64::from_le_bytes(c[j + 6..j + 14].try_into().unwrap()), r);
            assert_eq!(null, j + 14);
            // Null: ... `call [rip+d]`, `jmp [rip+0] ; bail`, the handler.
            let call = c.len() - 8 - 14 - 6;
            assert_eq!(&c[call..call + 2], &[0xff, 0x15]);
            let d = i32::from_le_bytes(c[call + 2..call + 6].try_into().unwrap()) as usize;
            assert_eq!(call + 6 + d, c.len() - 8);
            assert_eq!(u64::from_le_bytes(c[c.len() - 8..].try_into().unwrap()), h);
            assert_eq!(&c[call + 6..call + 12], &[0xff, 0x25, 0, 0, 0, 0]);
            assert_eq!(
                u64::from_le_bytes(c[call + 12..call + 20].try_into().unwrap()),
                b
            );
            null
        };
        let p = place_stub(h as usize, r as usize, b as usize);
        assert_eq!(&p[..3], &[0x48, 0x85, 0xff], "test rdi, rdi");
        let null = check(&p, 3, PLACE_SITE.bytes);
        // ecx = [rsp+0x28], edx = ebx, r8 = rax, r9 = r14.
        assert_eq!(
            &p[null..null + 12],
            &[
                0x8b, 0x4c, 0x24, 0x28, 0x89, 0xda, 0x49, 0x89, 0xc0, 0x4d, 0x89, 0xf1
            ]
        );
        let a = activate_stub(h as usize, r as usize, b as usize);
        assert_eq!(&a[..6], &[0x48, 0x8b, 0x00, 0x48, 0x85, 0xc0]);
        let null = check(&a, 6, &ACTIVATE_SITE.bytes[3..]);
        // ecx = esi, rdx = rdi.
        assert_eq!(&a[null..null + 5], &[0x89, 0xf1, 0x48, 0x89, 0xfa]);
        // Both fit one page together.
        assert!(p.len().next_multiple_of(16) + a.len() < 0x1000);
    }

    #[test]
    fn the_ring_tells_h2_from_h1() {
        let ring = NullRing::new();
        assert_eq!(ring.classify(0x123), Case::H1);
        ring.note(0x123);
        ring.note(0xf000_0456); // masked to 28 bits
        assert_eq!(ring.classify(0x123), Case::H2);
        assert_eq!(ring.classify(0x456), Case::H2);
        assert_eq!(ring.classify(0x789), Case::H1);
        // Registered again with a loader: no longer H2.
        ring.clear(0x123);
        assert_eq!(ring.classify(0x123), Case::H1);
        assert_eq!(ring.classify(0x456), Case::H2);
        // Past the ring's size the oldest go, and a miss may be an evicted H2.
        for i in 0..RING as u32 {
            ring.note(0x1000 + i);
        }
        assert_eq!(ring.classify(0x456), Case::H1OrEvicted);
        assert_eq!(ring.classify(0x1000), Case::H2);
        assert_eq!(ring.classify(0x1000 + RING as u32 - 1), Case::H2);
        ring.note(0x2000);
        assert_eq!(ring.classify(0x1000), Case::H1OrEvicted, "the oldest went");
        assert_eq!(ring.noted(), 2 + RING as u64 + 1);
    }

    #[test]
    fn the_ring_is_safe_from_many_threads() {
        let ring = std::sync::Arc::new(NullRing::new());
        let threads: Vec<_> = (0..8u32)
            .map(|t| {
                let ring = std::sync::Arc::clone(&ring);
                std::thread::spawn(move || {
                    for i in 0..1000u32 {
                        ring.note(t << 16 | i);
                        ring.clear(t << 16 | (i / 2));
                        let _ = ring.contains(i);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(ring.noted(), 8000);
        assert!(
            ring.slots
                .iter()
                .all(|s| s.load(Ordering::Relaxed) == EMPTY || s.load(Ordering::Relaxed) >> 16 < 8)
        );
    }

    #[test]
    fn a_registration_notes_only_a_null_loader() {
        let ring = NullRing::new();
        let mut rec = [0u8; 0x98];
        rec[REC_ROOT..REC_ROOT + 8].copy_from_slice(&0x1_2345_6000u64.to_le_bytes());
        // SAFETY: our record.
        assert!(unsafe { note_registration(&ring, 0x77, rec.as_ptr()) });
        assert_eq!(ring.classify(0x77), Case::H2);
        rec[REC_LOADER..REC_LOADER + 8].copy_from_slice(&0xdead_0000u64.to_le_bytes());
        // SAFETY: as above.
        assert!(!unsafe { note_registration(&ring, 0x77, rec.as_ptr()) });
        assert_eq!(
            ring.classify(0x77),
            Case::H1,
            "registered again, with a loader"
        );
        // SAFETY: null is refused.
        assert!(!unsafe { note_registration(&ring, 0x77, std::ptr::null()) });
    }

    #[test]
    fn the_checks_want_the_build_the_functions_and_the_bytes() {
        // An image of zeros: the build is right, the functions are not.
        let image = vec![0u8; 0xc0_0000];
        let base = image.as_ptr() as usize;
        // SAFETY: our buffer as the image.
        unsafe {
            assert!(
                check(base, image.len(), "0123")
                    .unwrap_err()
                    .contains("not 1.0.2.1")
            );
            assert!(
                check(base, image.len(), "b99f876b74d4a77fdeadbeef")
                    .unwrap_err()
                    .contains("map data place")
            );
            assert!(!func_matches(base, 0x10, &PLACE_FN), "past the image's end");
            assert!(bytes_are(base, image.len(), 0x10, &[0, 0]));
            assert!(!bytes_are(base, image.len(), 0x10, &[0, 1]));
            assert!(!bytes_are(base, image.len(), image.len() - 1, &[0, 0]));
        }
        assert_eq!(crate::spin_fixes::fnv1a(&[b"a"]), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn rate_limit_logs_the_first_and_then_powers_of_two() {
        let logged: Vec<u64> = (1..=300).filter(|&n| loud(n)).collect();
        assert_eq!(&logged[..16], &(1..=16).collect::<Vec<_>>()[..]);
        assert_eq!(&logged[16..], &[32, 64, 128, 256]);
    }

    // ---- the stubs, run --------------------------------------------------

    #[cfg(windows)]
    mod run {
        use super::super::*;
        use std::sync::Mutex;

        static SEEN: Mutex<Vec<[u64; 4]>> = Mutex::new(Vec::new());
        /// Serializes the tests that share [`SEEN`].
        static ONE: Mutex<()> = Mutex::new(());

        extern "system" fn place_handler(index: u32, local: u32, def: usize, store: usize) {
            SEEN.lock()
                .unwrap()
                .push([index.into(), local.into(), def as u64, store as u64]);
        }

        extern "system" fn activate_handler(local: u32, store: usize) {
            SEEN.lock()
                .unwrap()
                .push([local.into(), store as u64, 0, 0]);
        }

        /// An executable page of ours.
        struct Page(usize);

        impl Page {
            fn new() -> Page {
                use windows_sys::Win32::System::Memory::{
                    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
                };
                // SAFETY: a fresh page anywhere.
                let p = unsafe {
                    VirtualAlloc(
                        std::ptr::null(),
                        0x1000,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE,
                    )
                };
                assert!(!p.is_null());
                Page(p as usize)
            }

            fn put(&self, at: usize, code: &[u8]) {
                assert!(at + code.len() <= 0x1000);
                // SAFETY: inside our page.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        code.as_ptr(),
                        (self.0 + at) as *mut u8,
                        code.len(),
                    )
                };
            }

            fn u64_at(&self, at: usize) -> u64 {
                // SAFETY: inside our page.
                unsafe { ((self.0 + at) as *const u64).read_unaligned() }
            }
        }

        impl Drop for Page {
            fn drop(&mut self) {
                use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
                // SAFETY: our page; nothing runs it any more.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }

        const HARNESS: usize = 0;
        const STUB: usize = 0x400;
        const OUT: usize = 0x800;

        /// A frame like the title's: 5 pushes and `sub rsp, 0x40` (16-byte
        /// aligned, home space free, `[rsp+0x28]` inside it).
        const PRO: &[u8] = &[
            0x53, 0x56, 0x57, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xec, 0x40,
        ];
        /// Its epilogue.
        const EPI: &[u8] = &[
            0x48, 0x83, 0xc4, 0x40, 0x41, 0x5f, 0x41, 0x5e, 0x5f, 0x5e, 0x5b, 0xc3,
        ];

        /// Builds `harness(rcx, rdx, r8) -> rax` at [`HARNESS`]: `setup`,
        /// then a jump to the stub; at `resume` the registers `save` stores
        /// go to [`OUT`] and it returns 1; at `bail` it returns 2. Returns
        /// (resume, bail) addresses.
        fn harness(page: &Page, setup: &[u8], save: &[u8]) -> (usize, usize) {
            let mut c = PRO.to_vec();
            c.extend_from_slice(setup);
            c.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
            c.extend_from_slice(&((page.0 + STUB) as u64).to_le_bytes());
            let resume = page.0 + HARNESS + c.len();
            // mov r10, OUT
            c.extend_from_slice(&[0x49, 0xba]);
            c.extend_from_slice(&((page.0 + OUT) as u64).to_le_bytes());
            c.extend_from_slice(save);
            c.extend_from_slice(&[0xb8, 1, 0, 0, 0]); // mov eax, 1
            c.extend_from_slice(EPI);
            let bail = page.0 + HARNESS + c.len();
            c.extend_from_slice(&[0xb8, 2, 0, 0, 0]); // mov eax, 2
            c.extend_from_slice(EPI);
            page.put(HARNESS, &c);
            (resume, bail)
        }

        fn run(page: &Page, a: u64, b: u64, c: u64) -> u64 {
            // SAFETY: the harness at the page's start: three arguments, Win64.
            let f: extern "system" fn(u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(page.0 + HARNESS) };
            f(a, b, c)
        }

        /// B: rdi = rcx (the loader), ebx = 0x1234 (local), [rsp+0x28] =
        /// 0xabcdef (index), rax = rdx (def slot), r14 = r8 (store).
        #[test]
        fn the_place_stub_runs_both_ways() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let page = Page::new();
            let setup = [
                0x48, 0x89, 0xcf, // mov rdi, rcx
                0xbb, 0x34, 0x12, 0, 0, // mov ebx, 0x1234
                0xc7, 0x44, 0x24, 0x28, 0xef, 0xcd, 0xab, 0, // mov dword [rsp+0x28], 0xabcdef
                0x48, 0x89, 0xd0, // mov rax, rdx
                0x4d, 0x89, 0xc6, // mov r14, r8
                0x41, 0xbf, 0xff, 0xff, 0xff, 0xff, // mov r15d, -1
            ];
            let save = [
                0x4d, 0x89, 0x3a, // mov [r10], r15
                0x49, 0x89, 0x4a, 0x08, // mov [r10+8], rcx
                0x49, 0x89, 0x52, 0x10, // mov [r10+0x10], rdx
                0x49, 0x89, 0x42, 0x18, // mov [r10+0x18], rax
            ];
            let (resume, bail) = harness(&page, &setup, &save);
            page.put(
                STUB,
                &place_stub(place_handler as *const () as usize, resume, bail),
            );
            SEEN.lock().unwrap().clear();
            // A loader: its first word read, rcx = the loader, edx = local,
            // rax (the def slot) kept; no handler call.
            let loader = Box::new(0x0bad_cafe_u64);
            let at = &*loader as *const u64 as u64;
            assert_eq!(run(&page, at, 0x5000, 0x6000), 1);
            assert_eq!(page.u64_at(OUT), 0x0bad_cafe);
            assert_eq!(page.u64_at(OUT + 8), at);
            assert_eq!(page.u64_at(OUT + 0x10) as u32, 0x1234);
            assert_eq!(page.u64_at(OUT + 0x18), 0x5000);
            assert!(SEEN.lock().unwrap().is_empty());
            // None: the handler with (index, local, def, store), then out.
            assert_eq!(run(&page, 0, 0x5000, 0x6000), 2);
            assert_eq!(
                SEEN.lock().unwrap().as_slice(),
                &[[0xab_cdef, 0x1234, 0x5000, 0x6000]]
            );
        }

        /// C: rax = rcx (the def slot), esi = edx (local), rdi = r8 (store),
        /// r9 = -1 before.
        #[test]
        fn the_activate_stub_runs_both_ways() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let page = Page::new();
            let setup = [
                0x48, 0x89, 0xc8, // mov rax, rcx
                0x89, 0xd6, // mov esi, edx
                0x4c, 0x89, 0xc7, // mov rdi, r8
                0x49, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff, // mov r9, -1
            ];
            let save = [
                0x49, 0x89, 0x02, // mov [r10], rax
                0x4d, 0x89, 0x4a, 0x08, // mov [r10+8], r9
            ];
            let (resume, bail) = harness(&page, &setup, &save);
            page.put(
                STUB,
                &activate_stub(activate_handler as *const () as usize, resume, bail),
            );
            SEEN.lock().unwrap().clear();
            // A placed object: rax = it, r9 = 0.
            let def = Box::new(0x7777_0000_u64);
            let slot = &*def as *const u64 as u64;
            assert_eq!(run(&page, slot, 0x42, 0x9000), 1);
            assert_eq!(page.u64_at(OUT), 0x7777_0000);
            assert_eq!(page.u64_at(OUT + 8), 0);
            assert!(SEEN.lock().unwrap().is_empty());
            // None: the handler with (local, store), then out.
            let empty = Box::new(0u64);
            let slot = &*empty as *const u64 as u64;
            assert_eq!(run(&page, slot, 0x42, 0x9000), 2);
            assert_eq!(SEEN.lock().unwrap().as_slice(), &[[0x42, 0x9000, 0, 0]]);
        }
    }
}
