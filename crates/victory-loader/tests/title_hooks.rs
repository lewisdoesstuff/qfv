//! The title's hooks through the loader's own path, on Windows: the user's
//! file is prepared, mapped, bound and hooked as for a run, and a few of its
//! functions are called. Its entry point never runs.
//!
//! ```text
//! VICTORY_TITLE_EXE=<the title's exe> cargo test -p victory-loader --test title_hooks
//! ```
//!
//! Without the variable the test does nothing. The mapped copy goes to the
//! system's folder for temporary files and is deleted. `dry_run.rs` checks
//! every edit against the whole image; this checks that Windows lets them be
//! made, and that the hooked code runs.
#![cfg(windows)]

use victory_loader::{
    ImportResolver, Provenance, Resolution, UnimplementedPolicy, prepare, title_hooks,
};
use victory_pe::ImportSymbol;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

/// Kernel functions from this PC; anything else is a stub that traps.
struct Host;

impl ImportResolver for Host {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let ImportSymbol::Name { name, .. } = symbol else {
            return Resolution::Missing;
        };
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

/// A function of the title, `flags(ecx)`, which sets bits of a word in the thread's TLS block and returns.
const FLAGS: usize = 0x4FA_B4B0;
const TLS_FLAGS: usize = 0x12D8;

#[test]
fn the_hooks_go_in_and_the_hooked_code_runs() {
    let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
        println!("VICTORY_TITLE_EXE is not set: nothing to check");
        return;
    };
    // SAFETY: the only test of this process, before it makes a thread.
    unsafe {
        std::env::set_var("VICTORY_HOOK_INSERTQ", "force");
        std::env::set_var("VICTORY_HOOK_SETTINGS_TIER", "gi:low");
        std::env::set_var("VICTORY_HOOK_VISUAL_TIER", "probes:0.5,series-s");
        std::env::set_var(
            "VICTORY_PATCH_POPULATION",
            "cars:0.75,parked:0.75,people:0.75",
        );
        std::env::set_var("VICTORY_PATCH_SERIES_S_LOD", "1");
        // Run by `title_fixes.rs`; here they only have to go in beside the rest.
        std::env::set_var("VICTORY_TITLE_FIXES", "1");
        std::env::set_var("VICTORY_HOOK_VRAM_BUDGET", "1");
        std::env::set_var("VICTORY_LOG_BLOCK_ARENA", "1");
        std::env::set_var("VICTORY_HOOK_STREAM_LATE", "1");
    }
    let prepared = prepare(&std::fs::read(path).unwrap()).unwrap();
    let hash = prepared.original_hash.to_hex();
    let folder = tempfile::tempdir().unwrap();
    // A thread from before the image: it gets the title's TLS all the same.
    let (go, wait) = std::sync::mpsc::channel::<usize>();
    let early = std::thread::spawn(move || flags_reach_the_block(wait.recv().unwrap()));
    let image = victory_loader::load(&prepared, folder.path()).unwrap();
    image
        .bind_imports(&Host, UnimplementedPolicy::Trap)
        .unwrap();
    let (base, size) = (image.base(), image.info().size_of_image as usize);
    // SAFETY: mapped and bound just now; none of its code has run.
    unsafe { title_hooks::install_asked(base, size, &hash, |_| None) };
    let all: Vec<_> = title_hooks::HOOKS.iter().map(|h| h.name).collect();
    assert_eq!(title_hooks::installed(), all);

    // `flags` begins with a TLS load: it is still a load, not a call.
    // SAFETY: a byte of the mapped image.
    assert_eq!(unsafe { *((base + FLAGS) as *const u8) }, 0x65);

    go.send(base).unwrap();
    early.join().unwrap();
    flags_reach_the_block(base);
    std::thread::spawn(move || flags_reach_the_block(base))
        .join()
        .unwrap();
    for (build, slot) in BUILDERS {
        two_threads_build_a_table(base, build, slot, Held::Copy);
        two_threads_build_a_table(base, build, slot, Held::Callback);
    }
    many_threads_build_a_table(base);
    // SAFETY: nothing runs in it any more. (Its copy cannot be deleted while
    // it is mapped.)
    unsafe { image.unload() };
}

/// The title's TLS load, hooked or not, reaches this thread's own block.
fn flags_reach_the_block(base: usize) {
    // SAFETY: the title's function: it sets bits in the calling thread's
    // block, which the loader gave it.
    unsafe {
        let array: *const usize;
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array);
        let index = victory_loader::title_tls_index().unwrap() as usize;
        let word = (*array.add(index) + TLS_FLAGS) as *const u32;
        let before = word.read_volatile();
        let flags: extern "system" fn(u32) = std::mem::transmute(base + FLAGS);
        flags(0x4000_0000);
        assert_eq!(word.read_volatile(), before | 0x4000_0000);
    }
}

/// The title's two functions that build a shared descriptor table and bind it,
/// `build(rcx context, edx table)` for graphics and for compute, and where in
/// the context they put its address.
const BUILDERS: [(usize, usize); 2] = [(0x4D_5880, 0x3_2160), (0x10_2830, 0x3_1CE0)];
const TABLE: usize = 0x3C;
/// `bool make()` of each table; each table's two copies and which
/// is in use; the flags.
const CALLBACKS: usize = 0x620_2AF0;
const TABLES: usize = 0x765_0D90;
const FLAGS_BUILT: usize = 0x765_1190;
/// Which tables have a block of constants, the block's binding (times four),
/// and the function that writes the block into a table.
const WITH_BLOCK: usize = 0x765_1178;
const BLOCK_BINDING: usize = 0x765_1170;
const BLOCK_FN: usize = 0x4E3_10F0;
/// The size of a descriptor, what an unbound buffer's slot gets, the device,
/// and the card's address of the heap.
const STEP: usize = 0x75E_7000;
const UNBOUND: usize = 0x75E_7540;
const DEVICE: usize = 0x875_9D00;
const HEAP: usize = 0x75E_73B0;
/// In a thread's TLS block: whether its initialisers ran, and its context.
const TLS_READY: usize = 8;
const TLS_CONTEXT: usize = 0x12A8;

/// A command context, as far as the builders use one, and one bound view.
#[repr(C)]
struct Context {
    bytes: [u8; 0x4_0000],
    /// The view: the address of its descriptor at +18h.
    view: [usize; 4],
    descriptor: [u8; 32],
}
/// The bindings that the table's two descriptors come from: a view, and the
/// block of constants.
const BINDING: usize = 5;
const BLOCK: usize = 7;

thread_local! {
    /// The context that this thread records to.
    static CONTEXT: std::cell::Cell<*mut Context> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
}

/// Where the slow thread is held up until the other has built the table.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    /// In the table's callback: it finds the table finished at its copy.
    Callback,
    /// In its copy: the table was not finished yet when the copy began. The
    /// other thread has to wait for it.
    Copy,
}

type Rest = (
    Held,
    std::sync::mpsc::Sender<()>,
    std::sync::mpsc::Receiver<()>,
);
static REST: std::sync::Mutex<Option<Rest>> = std::sync::Mutex::new(None);

/// This thread's context, and a rest here if it is the slow one and is to have
/// one.
fn context_at(place: Held) -> &'static mut Context {
    // SAFETY: this thread's context (`build_on_this_thread`).
    let c = unsafe { &mut *CONTEXT.get() };
    if c.descriptor[0] == 2 {
        let rest = REST.lock().unwrap().take_if(|r| r.0 == place);
        if let Some((_, there, go_on)) = rest {
            there.send(()).unwrap();
            go_on.recv().unwrap();
        }
    }
    c
}

extern "system" fn make() -> bool {
    let c = context_at(Held::Callback);
    c.view[3] = c.descriptor.as_ptr() as usize;
    let view = c.view.as_ptr() as usize;
    c.bytes[0x40 + 8 * BINDING..][..8].copy_from_slice(&view.to_le_bytes());
    true
}

/// The device's copy of descriptors, as the title's copy calls it.
extern "system" fn copy(_: usize, count: u32, to: *mut [u8; 32], from: *const [u8; 32], _: u32) {
    context_at(Held::Copy);
    // SAFETY: a slot of the table and a descriptor, both of this test.
    unsafe { to.copy_from(from, count as usize) };
}

/// In place of the title's function that writes a table's block of constants:
/// the descriptor alone, marked as the thread's.
extern "system" fn block(_: *mut Context, table: *const [usize; 3], _: usize) {
    // SAFETY: this thread's context, and the test's table.
    unsafe {
        let mark = (*CONTEXT.get()).descriptor;
        ((*table)[2] as *mut [u8; 32]).add(1).write(mark);
    }
}

/// Runs the title's builder with a context whose view is `mark` throughout;
/// returns what it bound.
fn build_on_this_thread(base: usize, (build, slot): (usize, usize), mark: u8) -> usize {
    // SAFETY: all zeros is a context; far too large for the stack.
    let mut c: Box<Context> = unsafe { Box::new_zeroed().assume_init() };
    c.descriptor = [mark; 32];
    CONTEXT.set(&mut *c);
    // SAFETY: the calling thread's block of the title's TLS, and the title's
    // function with everything it reads in place.
    unsafe {
        let array: *const usize;
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array);
        let block = *array.add(victory_loader::title_tls_index().unwrap() as usize);
        *((block + TLS_READY) as *mut u8) = 1;
        *((block + TLS_CONTEXT) as *mut *mut Context) = &mut *c;
        let run: extern "system" fn(*mut Context, u32) = std::mem::transmute(base + build);
        run(&mut *c, TABLE as u32);
    }
    usize::from_le_bytes(c.bytes[slot..slot + 8].try_into().unwrap())
}

/// Everything that the title's builders read for one table with a view and a
/// block of constants, whose slot the copy makes null and a second call fills.
struct Scene {
    base: usize,
    /// Two buffers: binding 5 in the first slot, the block in the second.
    layout: [u32; 8],
    written: [[u8; 32]; 2],
    table: [usize; 3],
    with_block: [u32; 2],
    unbound: [u8; 32],
    functions: [usize; 0xC0 / 8 + 1],
    device: [usize; 4],
}

impl Scene {
    fn set(base: usize) -> Box<Scene> {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect,
        };
        let mut layout = [0u32; 8];
        layout[2] = 2 << 16;
        layout[6] = BINDING as u32;
        layout[7] = BLOCK as u32 | 1 << 16;
        let mut s = Box::new(Scene {
            base,
            layout,
            written: [[0xFF; 32]; 2],
            table: [0; 3],
            with_block: [u32::MAX; 2],
            unbound: [0; 32],
            // A device whose descriptors are copied by its own function.
            functions: [copy as *const () as usize; 0xC0 / 8 + 1],
            device: [0, 0, 0, 1],
        });
        s.table = [0, s.layout.as_ptr() as usize, &raw mut s.written as usize];
        s.device[0] = s.functions.as_ptr() as usize;
        let word = |at: usize| (base + at) as *mut usize;
        let writable = |at: *mut usize, len, how| {
            let mut old = 0;
            // SAFETY: bytes of the mapped image, which only this test uses.
            assert_ne!(unsafe { VirtualProtect(at.cast(), len, how, &mut old) }, 0);
        };
        writable(word(CALLBACKS + 8 * TABLE), 8, PAGE_READWRITE);
        writable(word(BLOCK_FN), 14, PAGE_EXECUTE_READWRITE);
        // SAFETY: as above.
        unsafe {
            *word(CALLBACKS + 8 * TABLE) = make as *const () as usize;
            let to_block = title_hooks::plan::far_jump(block as *const () as usize);
            word(BLOCK_FN).cast::<[u8; 14]>().write_unaligned(to_block);
            *word(TABLES + 16 * TABLE) = s.table.as_ptr() as usize;
            *word(WITH_BLOCK) = s.with_block.as_ptr() as usize;
            *word(BLOCK_BINDING).cast::<u16>() = 4 * BLOCK as u16;
            *word(UNBOUND) = s.unbound.as_ptr() as usize;
            *word(DEVICE) = s.device.as_ptr() as usize;
            *word(HEAP) = 0x10_0000;
            *word(STEP).cast::<u32>() = 32;
        }
        s.not_built();
        s
    }

    fn flag(&self) -> &std::sync::atomic::AtomicU8 {
        // SAFETY: a byte of the mapped image that only the builders use.
        unsafe { &*((self.base + FLAGS_BUILT + TABLE) as *const _) }
    }

    fn not_built(&self) {
        self.flag().store(0, std::sync::atomic::Ordering::SeqCst);
    }

    /// The marks of the two slots now: the view's, the block's.
    fn now(&self) -> [u8; 2] {
        // SAFETY: written through the table's pointer by the builders.
        unsafe { (&raw const self.written).read_volatile() }.map(|d| d[0])
    }

    /// What a list that has the table bound reads.
    fn bound(&self) -> usize {
        0x10_0000 + self.table[2]
    }
}

fn only_counted() -> bool {
    std::env::var("VICTORY_FIX_SHARED_TABLE_RACE").is_ok_and(|v| v == "count")
}

/// The race of the shared table's hook, in the title's own code: two threads
/// find a table not built, and one of them is held up while the other comes to
/// build it.
///
/// Held in the callback, the slow thread leaves the finished table alone, the
/// block too. Held in its copy, it has the table to itself: the fast one waits,
/// and then leaves alone what the slow one wrote. (With
/// `VICTORY_FIX_SHARED_TABLE_RACE=count` in the environment the slow thread
/// writes over the finished table both times, as without the hook.)
fn two_threads_build_a_table(base: usize, build: usize, slot: usize, held: Held) {
    let counted = only_counted();
    let scene = Scene::set(base);
    let report = || {
        let hook = title_hooks::HOOKS
            .iter()
            .find(|h| h.name == "shared-table-race");
        hook.unwrap().report.unwrap()()
    };
    let met = |s: &str| -> u64 { s.split(' ').next().unwrap().parse().unwrap() };
    let before = met(&report());
    let (there, waiting) = std::sync::mpsc::channel();
    let (go, go_on) = std::sync::mpsc::channel();
    *REST.lock().unwrap() = Some((held, there, go_on));
    let waits = held == Held::Copy && !counted;
    let bound = std::thread::scope(|s| {
        let slow = s.spawn(move || build_on_this_thread(base, (build, slot), 2));
        waiting.recv().unwrap();
        let fast = s.spawn(move || build_on_this_thread(base, (build, slot), 1));
        if waits {
            // Well within the hook's patience.
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!fast.is_finished(), "+{build:#x}: it did not wait");
            assert_eq!(scene.now(), [0xFF; 2]);
            go.send(()).unwrap();
            [fast.join().unwrap(), slow.join().unwrap()]
        } else {
            let fast = fast.join().unwrap();
            assert_eq!(scene.now(), [1, 1]);
            go.send(()).unwrap();
            [fast, slow.join().unwrap()]
        }
    });
    let left_alone = held == Held::Callback && !counted;
    let mark = if left_alone { 1 } else { 2 };
    assert_eq!(scene.now(), [mark; 2], "+{build:#x} {held:?}: view, block");
    // Both lists have the table bound.
    assert_eq!(bound, [scene.bound(); 2]);
    let says = report();
    let finished = u64::from(held == Held::Callback || waits);
    assert_eq!(met(&says) - before, finished, "{says}");
    assert!(says.contains("table 0x3c"), "{says}");
    println!("+{build:#x} {held:?}: {says}");
}

/// Six threads come to one table at the same moment, a few thousand times, half
/// of them through each of the title's two builders. From when a builder has
/// bound it, the table has to be whole, of one thread, and never change.
///
/// With `VICTORY_FIX_SHARED_TABLE_RACE=count` it is as the title leaves it:
/// then this only prints how many threads had a bad table bound.
fn many_threads_build_a_table(base: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    const THREADS: u8 = 6;
    const ROUNDS: u32 = 3000;
    let scene = Scene::set(base);
    let start = std::sync::Barrier::new(usize::from(THREADS));
    let [torn, changed] = [const { AtomicU64::new(0) }; 2];
    std::thread::scope(|s| {
        for thread in 0..THREADS {
            let (scene, start, torn, changed) = (&scene, &start, &torn, &changed);
            s.spawn(move || {
                let builder = BUILDERS[usize::from(thread % 2)];
                for _ in 0..ROUNDS {
                    if start.wait().is_leader() {
                        scene.not_built();
                    }
                    start.wait();
                    let bound = build_on_this_thread(base, builder, 10 + thread);
                    assert_eq!(bound, scene.bound());
                    let first = scene.now();
                    torn.fetch_add(u64::from(first[0] != first[1]), SeqCst);
                    let same = (0..200).all(|_| scene.now() == first);
                    changed.fetch_add(u64::from(!same), SeqCst);
                }
            });
        }
    });
    let bad = [torn.into_inner(), changed.into_inner()];
    println!(
        "{} builds: {} had a torn table bound, {} saw it change",
        u32::from(THREADS) * ROUNDS,
        bad[0],
        bad[1]
    );
    if !only_counted() {
        assert_eq!(bad, [0, 0]);
    }
}
