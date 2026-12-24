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
