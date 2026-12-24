//! The fixes, the streaming budget and the arena's figure
//! (`title_hooks::{fixes, vram_budget}`) through the loader's own path, on
//! Windows: the title's functions run into each fault, made on purpose, and
//! come out of it. As `title_hooks.rs` does it for the speed hooks.
//!
//! ```text
//! VICTORY_TITLE_EXE=<the title's exe> cargo test -p victory-loader --test title_fixes
//! ```
//!
//! Without the variable the test does nothing.
#![cfg(windows)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::Duration;

use victory_loader::title_hooks::{self, vram_budget};
use victory_loader::{ImportResolver, Provenance, Resolution, UnimplementedPolicy, prepare};
use victory_pe::ImportSymbol;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};

extern "system" fn fill(at: *mut u8, byte: i32, len: usize) -> *mut u8 {
    // SAFETY: the C function's contract.
    unsafe { std::ptr::write_bytes(at, byte as u8, len) };
    at
}

/// Kernel functions from this PC and `memset`; anything else is a stub that
/// traps.
struct Host;

impl ImportResolver for Host {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let ImportSymbol::Name { name, .. } = symbol else {
            return Resolution::Missing;
        };
        if name == "memset" {
            return Resolution::Found {
                address: fill as *const () as usize,
                provenance: Provenance::Host,
            };
        }
        if !dll.to_ascii_lowercase().starts_with("api-ms-win-core") {
            return Resolution::Missing;
        }
        let name = std::ffi::CString::new(name.as_str()).unwrap();
        // SAFETY: NUL-terminated names; kernel32 is always loaded.
        let found = unsafe {
            let kernel = LoadLibraryA(c"kernel32.dll".as_ptr().cast());
            GetProcAddress(kernel, name.as_ptr().cast())
        };
        found.map_or(Resolution::Missing, |f| Resolution::Found {
            address: f as *const () as usize,
            provenance: Provenance::Host,
        })
    }
}

/// The mapped image.
#[derive(Clone, Copy)]
struct Title(usize);

impl Title {
    fn set<T>(self, at: usize, v: T) {
        // SAFETY: the tests write only the title's own data, before anything
        // of the title runs that would use it.
        unsafe { ((self.0 + at) as *mut T).write_volatile(v) }
    }

    fn get<T: Copy>(self, at: usize) -> T {
        // SAFETY: inside the mapped image.
        unsafe { ((self.0 + at) as *const T).read_volatile() }
    }

    /// Where the `E8 rel32` at `at` goes.
    fn called(self, at: usize) -> usize {
        assert_eq!(self.get::<u8>(at), 0xE8);
        let d = unsafe { ((self.0 + at + 1) as *const i32).read_unaligned() };
        (self.0 + at + 5).wrapping_add_signed(d as isize)
    }
}

/// A free lock of the title's that is probed for as long as it takes: a wait
/// in the kernel needs the title's run-time library, which is not set up here.
const FREE: [u32; 8] = [0, u32::MAX, 0x7F, 0, 0, 0, 0, i32::MAX as u32];

#[test]
fn each_fault_is_survived() {
    let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
        println!("VICTORY_TITLE_EXE is not set: nothing to check");
        return;
    };
    // SAFETY: the only test of this process, before it makes a thread.
    unsafe {
        // The speed hooks are `title_hooks.rs`'s.
        std::env::set_var("VICTORY_TITLE_HOOKS", "0");
        std::env::set_var("VICTORY_TITLE_FIXES", "1");
        std::env::set_var("VICTORY_HOOK_VRAM_BUDGET", "1");
        std::env::set_var("VICTORY_LOG_BLOCK_ARENA", "1");
    }
    let prepared = prepare(&std::fs::read(path).unwrap()).unwrap();
    let hash = prepared.original_hash.to_hex();
    let folder = tempfile::tempdir().unwrap();
    let image = victory_loader::load(&prepared, folder.path()).unwrap();
    image
        .bind_imports(&Host, UnimplementedPolicy::Trap)
        .unwrap();
    let (base, size) = (image.base(), image.info().size_of_image as usize);
    // SAFETY: mapped and bound just now; none of its code has run.
    unsafe { title_hooks::install_asked(base, size, &hash, |_| None) };
    assert_eq!(
        title_hooks::installed(),
        [
            "vram-budget",
            "block-arena",
            "mixer-lock",
            "comp-null",
            "frame-pool-init",
            "reflect-double-free",
            "range-lock",
            "element-pool"
        ]
    );
    let t = Title(base);
    let faults: [(&str, fn(Title)); 9] = [
        (
            "the mixer gives its lock back",
            the_mixer_gives_its_lock_back,
        ),
        ("a missing component is zero", a_missing_component_is_zero),
        ("a frame pool is waited for", a_frame_pool_is_waited_for),
        (
            "a full frame pool is tried again",
            a_full_frame_pool_is_tried_again,
        ),
        (
            "a full element pool answers none",
            a_full_element_pool_answers_none,
        ),
        (
            "a range is resized under the lock",
            a_range_is_resized_under_the_lock,
        ),
        (
            "a shared buffer is freed once",
            a_shared_buffer_is_freed_once,
        ),
        (
            "the streaming hears of a full card",
            the_streaming_hears_of_a_full_card,
        ),
        ("the arena is read", the_arena_is_read),
    ];
    for (what, check) in faults {
        println!("{what}");
        check(t);
    }
    // The arena's thread goes on looking at the image: it stays.
    std::mem::forget(image);
}

fn the_mixer_gives_its_lock_back(t: Title) {
    #[repr(C, align(64))]
    struct Mixer([u32; 0x400]);
    let mut m = Box::new(Mixer([0; 0x400]));
    m.0[..8].copy_from_slice(&FREE);
    // SAFETY: the title's function on a mixer with nothing to fill.
    unsafe {
        let mix: extern "system" fn(*mut Mixer, usize) = std::mem::transmute(t.0 + 0x526_7720);
        mix(&raw mut *m, 0);
    }
    assert_eq!(m.0[..2], FREE[..2], "still locked");
}

fn a_missing_component_is_zero(t: Title) {
    // A store with no component: its kind's count is 0.
    let kind = [0u64; 8];
    let store = [0, kind.as_ptr() as u64, 0, 0, kind.as_ptr() as u64, 0, 0, 0];
    // SAFETY: the title's function on that store.
    let got = unsafe {
        let value: extern "system" fn(*const u64, u32) -> u32 =
            std::mem::transmute(t.0 + 0x56_ED70);
        value(store.as_ptr(), 3)
    };
    assert_eq!(got, 0);
}

const POOL: usize = 2;
const CURSOR: usize = 0x77A_E340 + 8 * POOL;
const BASE: usize = 0x77A_E310 + 8 * POOL;
const FIRST: usize = 0x77A_E1D0 + 24 * POOL;
const AT: u64 = 0x1_0000_0000;

fn take(t: Title, size: usize, top: bool) -> u64 {
    // SAFETY: the title's function `(size, from the top, alignment's index,
    // count, pool)`.
    unsafe {
        let take: extern "system" fn(usize, u8, u32, usize, u32) -> u64 =
            std::mem::transmute(t.0 + 0x3_1E30);
        take(size, u8::from(top), 0, 1, POOL as u32)
    }
}

/// Runs `f`, which must not end before `then` has run.
fn waits_for(f: impl FnOnce() -> u64 + Send, then: impl FnOnce()) -> u64 {
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let waiting = s.spawn(|| {
            let v = f();
            done.store(true, SeqCst);
            v
        });
        std::thread::sleep(Duration::from_millis(60));
        assert!(!done.load(SeqCst), "did not wait");
        then();
        waiting.join().unwrap()
    })
}

fn a_frame_pool_is_waited_for(t: Title) {
    // The guard of a lock on the way counts as set up: the title's run-time
    // library, which would do that, is not.
    t.set(0x77A_E4C8, i32::MIN);
    for (top, want) in [(true, 0xFF00), (false, 0)] {
        t.set(CURSOR, 0u64);
        t.set(BASE, 0u64);
        t.set(FIRST, 0u64);
        let got = waits_for(
            || take(t, 0x100, top),
            || {
                // In the title's order, with a gap that it could have.
                t.set(CURSOR, 0x1_0000u64 << 32);
                std::thread::sleep(Duration::from_millis(5));
                t.set(FIRST, AT);
                t.set(BASE, AT);
            },
        );
        assert_eq!(got, AT + want, "from the top: {top}");
        let left = if top {
            0xFF00u64 << 32
        } else {
            0x1_0000 << 32 | 0x100
        };
        assert_eq!(t.get::<u64>(CURSOR), left);
    }
}

fn a_full_frame_pool_is_tried_again(t: Title) {
    for (top, want) in [(true, 0xFF00), (false, 0)] {
        t.set(CURSOR, 0x80u64 << 32 | 0x40);
        // The next frame: another base, an empty pool.
        let got = waits_for(
            || take(t, 0x100, top),
            || {
                t.set(BASE, AT);
                t.set(CURSOR, 0x1_0000u64 << 32);
            },
        );
        assert_eq!(got, AT + want, "from the top: {top}");
    }
}

fn a_full_element_pool_answers_none(t: Title) {
    // One known key, whose entry 0 is there.
    let (key, value, live) = ([77u64], [0u32, 0], [1u8; 8]);
    let entry = [key.as_ptr() as u64; 2];
    t.set(0x76D_5CD4, 1u32);
    t.set(0x76D_5CDC, 1u32);
    t.set(0x76D_5CE0, key.as_ptr() as usize);
    t.set(0x76D_5CF0, value.as_ptr() as usize);
    t.set(0x76D_5CC0, live.as_ptr() as usize);
    t.set(0x76D_5C98, entry.as_ptr() as usize);
    t.set(0x76D_5CA0, 8u32);
    // A pool whose free list is at its end.
    let mut pool = [0u64; 16];
    pool[4] = 0x7_0001_FFFE;
    t.set(0xA9E_C960, pool.as_ptr() as usize);
    let template = [0u8; 0x200];
    // SAFETY: the title's function on those.
    let got = unsafe {
        let make: extern "system" fn(u32, *const u8, *const u64, u8, u32) -> usize =
            std::mem::transmute(t.0 + 0xC3_2580);
        make(0, template.as_ptr(), key.as_ptr(), 0, 0)
    };
    assert_eq!((got, pool[4]), (0, 0x7_0001_FFFE));
}

fn a_range_is_resized_under_the_lock(t: Title) {
    const LOCK: usize = 0x76B_8E70;
    t.set(LOCK, FREE);
    let ranges = vec![0u64; 64];
    t.set(0x908_EFF0, ranges.as_ptr() as usize);
    t.set(0x908_F020, ranges.as_ptr() as usize);
    let object = vec![0u8; 0x200];
    let slots = [0u32, u32::MAX];
    let resize = t.called(0x82_CD41);
    let run = || {
        // SAFETY: what the title calls there, on an object without a range.
        unsafe {
            let resize: extern "system" fn(*const u8, u32, *const u32) -> u64 =
                std::mem::transmute(resize);
            resize(object.as_ptr(), 64, slots.as_ptr())
        }
    };
    assert_eq!(run(), 0);
    assert_eq!(t.get::<[u32; 2]>(LOCK), [0, u32::MAX], "still locked");
    // Somebody else has the lock: it waits for it from the start.
    // SAFETY: the title's own lock and unlock.
    let (take, give): (extern "system" fn(usize), extern "system" fn(usize)) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn(usize)>(t.0 + 0x4B40),
            std::mem::transmute::<usize, extern "system" fn(usize)>(t.0 + 0x4D9_DAB0),
        )
    };
    take(t.0 + LOCK);
    assert_eq!(waits_for(run, || give(t.0 + LOCK)), 0);
    assert_eq!(t.get::<[u32; 2]>(LOCK), [0, u32::MAX], "still locked");
}

static FREED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

extern "system" fn free(p: usize) {
    if p != 0 {
        FREED.lock().unwrap().push(p);
    }
}

extern "system" fn nothing(_: usize, _: u32) {}

fn a_shared_buffer_is_freed_once(t: Title) {
    // The title's two ways to free are noted, not done.
    for at in [0x4FA_F600, 0x1B7_8860] {
        let mut old = 0;
        // SAFETY: 12 bytes at the start of a function that nothing runs.
        unsafe {
            let p = (t.0 + at) as *mut u8;
            let ok = VirtualProtect(p.cast(), 12, PAGE_EXECUTE_READWRITE, &mut old);
            assert_ne!(ok, 0);
            let mut code = vec![0x48, 0xB8]; // mov rax, free ; jmp rax
            code.extend((free as *const () as usize).to_le_bytes());
            code.extend([0xFF, 0xE0]);
            std::ptr::copy_nonoverlapping(code.as_ptr(), p, 12);
        }
    }
    // The object that the reset ends first.
    let table = [nothing as *const () as usize; 4];
    t.set(0x876_E9E8, table.as_ptr() as usize);
    // Buffers and views: the first and the third are shared, the second not.
    t.set(0x876_E640, [0x10usize, 0x21, 0x30]);
    t.set(0x876_E680, [0x10usize, 0x20, 0x30]);
    t.set(0x876_E660, [0x110usize, 0x121, 0x130]);
    t.set(0x876_E6A0, [0x110usize, 0x120, 0x130]);
    // SAFETY: what the title calls there.
    unsafe { std::mem::transmute::<usize, extern "system" fn()>(t.called(0x260_5A37))() };
    let mut freed = std::mem::take(&mut *FREED.lock().unwrap());
    freed.sort();
    let want = [0x10, 0x20, 0x21, 0x30, 0x110, 0x120, 0x121, 0x130];
    assert_eq!(freed, want);
    assert_eq!(t.get::<[usize; 3]>(0x876_E680), [0; 3]);
}

fn the_streaming_hears_of_a_full_card(t: Title) {
    const MB: u64 = 1 << 20;
    const LOADING: usize = 0xAB7_31E0;
    let ask = |at: usize| {
        // SAFETY: what the title calls there: `used() -> bytes`.
        unsafe { std::mem::transmute::<usize, extern "system" fn() -> u64>(t.called(at))() / MB }
    };
    let (evicts, loads, left) = (0x3E4_48A8, 0x1B_2BFC, 0x67_E4CE);
    let all = || [ask(evicts), ask(loads), ask(left)];
    // SAFETY: the title's "how much is left".
    let still_left: extern "system" fn() -> u64 = unsafe { std::mem::transmute(t.0 + 0x67_E4C0) };
    assert!(vram_budget::wanted());
    t.set(0x9C3_E060, 6_000 * MB);
    t.set(0x98D_26D8, 5_000 * MB);
    assert_eq!(all(), [5_000; 3]);
    // 800 MB of the heap beside it are free: the smaller of the two is left.
    // (The guard of "which console" counts as set up, as above.)
    t.set(0x71B_63B4, i32::MIN);
    t.set(0x98D_26E0 + 7 * 8, 800 * MB);
    assert_eq!(still_left(), 800 * MB);
    let full = vram_budget::Reading {
        demoted: 500 * MB,
        room: 0,
        capacity: 13_000 * MB,
    };
    for _ in 0..39 {
        vram_budget::reading(Some(full));
    }
    assert_eq!(all(), [5_000; 3], "left to QFV for ten seconds");
    for _ in 0..20 {
        vram_budget::reading(Some(full));
    }
    // 500 + 192 MB are missing: the pass that gives back is told so, the
    // others that nothing is left.
    assert_eq!(all(), [6_692, 6_000, 6_000]);
    // (As unsigned, -692 MB would be more than the 800.)
    assert_eq!(still_left(), 0);
    // The title waits for a load: its own figures.
    t.set(LOADING, 1u8);
    assert_eq!(all(), [5_000; 3]);
    t.set(LOADING, 0u8);
    assert_eq!(ask(evicts), 6_692);
    // The card holds as much as before: back to the title's own size in steps,
    // though there is little room.
    let empty = vram_budget::Reading {
        demoted: 0,
        room: 300 * MB,
        capacity: 15_000 * MB,
    };
    for _ in 0..19 {
        vram_budget::reading(Some(empty));
    }
    assert_eq!(ask(evicts), 6_692);
    for _ in 0..80 {
        vram_budget::reading(Some(empty));
    }
    assert_eq!(all(), [5_000; 3]);
    // The trap of a load over its budget is gone.
    assert_eq!(t.get::<u8>(0x227_9DAA), 0x90);
    println!("{}", report("vram-budget"));
}

fn report(name: &str) -> String {
    let hook = title_hooks::HOOKS.iter().find(|h| h.name == name).unwrap();
    hook.report.unwrap()()
}

fn the_arena_is_read(t: Title) {
    const MB: usize = 1 << 20;
    const ARENA: usize = 0x71C_2808;
    assert_eq!(report("block-arena"), "not made yet");
    // The title's own constructor `(object, bytes, memory, blocks, table)`.
    let blocks = 64u32;
    let mut table = vec![0u8; blocks as usize * 20 + 0x1000];
    // SAFETY: the title's function with room for its table. The memory it
    // hands out is never touched here.
    unsafe {
        let make: extern "system" fn(usize, usize, usize, u32, *mut u8) -> usize =
            std::mem::transmute(t.0 + 0x5B1_A7D0);
        make(
            t.0 + ARENA,
            2_199 * MB,
            0x10_0000,
            blocks,
            table.as_mut_ptr(),
        );
    }
    assert_eq!(
        report("block-arena"),
        "used_mb=0 size_mb=2199 peak_mb=0 never_used_mb=2199"
    );
    // Its allocator's own `alloc(blocks, bytes, alignment)` and `free(blocks,
    // offset)`: the counter follows, the peak stays.
    // SAFETY: as above; the lock that the title holds here is ours alone.
    unsafe {
        let alloc: extern "system" fn(usize, usize, usize) -> usize =
            std::mem::transmute(t.0 + 0x10C_A6D0);
        let free: extern "system" fn(usize, usize) = std::mem::transmute(t.0 + 0x53E_A050);
        let at = alloc(t.0 + ARENA + 0x38, 600 * MB, 0x1_0000);
        assert_ne!(at, u32::MAX as usize);
        assert_eq!(
            report("block-arena"),
            "used_mb=600 size_mb=2199 peak_mb=600 never_used_mb=1599"
        );
        free(t.0 + ARENA + 0x38, at);
    }
    assert_eq!(
        report("block-arena"),
        "used_mb=0 size_mb=2199 peak_mb=600 never_used_mb=1599"
    );
}
