//! Beer RR on the title's side (`VICTORY_DLSS_RR_RAW=1`, default off):
//! traces the title's reflections at full render resolution and hands them
//! on unfiltered so DLSS Ray Reconstruction can denoise them directly.
//!
//! Ported from `sanzaru-js/Bedrock` (`420813ba6`, `crates/larp-hle/src/beer.rs`,
//! GPL-3.0-or-later; originally `larp-more-better` v0.8.1, GPL-3.0-or-later).
//!
//! Three of the seven verified 1.0.2.1 sites are data tables changed once at
//! boot before any title thread starts. The other four are code instructions
//! redirected (`E8 rel32` + `NOP` padding) to small stubs on a near page
//! that run either the raw-reflection behavior or the title's own instruction
//! depending on one atomic byte ([`STOCK`]). No title code is modified at
//! runtime; if DLSS Ray Reconstruction stands down or is turned off,
//! [`turn_stock`] flips [`STOCK`] to `1` and restores the title's saved
//! `UPSCALE` flag so the title's own filtering resumes on its next settings
//! callback.

use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};

/// One verified site in `game_scarlett_master.exe` 1.0.2.1.
#[derive(Clone, Copy)]
struct Site {
    name: &'static str,
    rva: usize,
    stock: &'static [u8],
    change: Change,
}

#[derive(Clone, Copy)]
enum Change {
    /// Replacement bytes written once for the whole run.
    Data(&'static [u8]),
    /// `call rel32` to a stub built for `base`. Preserves every register
    /// except `rcx` (saved/restored unless the title's own instruction sets
    /// `ecx`), and preserves flags except where the title's own instruction
    /// sets them.
    Stub(fn(usize) -> Vec<u8>),
}

const HALF_GRID: &[u8] = &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL_GRID: &[u8] = &[0; 12];

const SITES: [Site; 7] = [
    // `seta [UPSCALE]`: reflections are traced at full render size instead of half.
    Site {
        name: "upscale_store",
        rva: 0x015E_B674,
        stock: &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05],
        change: Change::Stub(upscale_stub),
    },
    // `mov ecx, [rbp+0x138]`: skip the title's spatial reflection filter passes.
    Site {
        name: "spatial_store",
        rva: 0x01EE_D726,
        stock: &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00],
        change: Change::Stub(spatial_stub),
    },
    // `cmp byte [HISTORY], 0`, before the branch that keeps it: drop title history each frame.
    Site {
        name: "cut_each_frame",
        rva: 0x0022_AF02,
        stock: &[0x80, 0x3d, 0x2f, 0x31, 0x92, 0x06, 0x00],
        change: Change::Stub(cut_stub),
    },
    Site {
        name: "grid_low",
        rva: 0x06B4_D780,
        stock: HALF_GRID,
        change: Change::Data(FULL_GRID),
    },
    Site {
        name: "grid_medium",
        rva: 0x06B4_D880,
        stock: HALF_GRID,
        change: Change::Data(FULL_GRID),
    },
    Site {
        name: "grid_high",
        rva: 0x06B4_D980,
        stock: HALF_GRID,
        change: Change::Data(FULL_GRID),
    },
    // `vucomiss xmm0, [SCREEN_SPACE]`, before `setae al`: trace every reflection,
    // never fall back to screen-space.
    Site {
        name: "no_screen_space",
        rva: 0x0359_2871,
        stock: &[0xc5, 0xf8, 0x2e, 0x05, 0x5f, 0x46, 0xa3, 0x02],
        change: Change::Stub(screen_space_stub),
    },
];

/// What `upscale_store` writes: whether half-size reflections are upscaled to full size.
const UPSCALE: usize = 0x06B4_DF58;
/// What the title compares at `cut_each_frame` and `no_screen_space`.
const HISTORY: usize = 0x06B4_E038;
const SCREEN_SPACE: usize = 0x05FC_6ED8;

/// Spatial filter sample count written from `spatial_store`'s `ecx` at [`SAMPLES_STORE`].
const SAMPLES: usize = 0x06B4_E030;
/// `mov [SAMPLES], ecx`, left untouched; verified at boot to confirm the 1.0.2.1 build.
const SAMPLES_STORE: (usize, &[u8]) = (0x01EE_D73E, &[0x89, 0x0d, 0xec, 0x08, 0xc6, 0x04]);

/// `0` = raw reflections (Beer RR), `1` = title's own instructions (stock fallback).
static STOCK: AtomicU8 = AtomicU8::new(0);
/// What the title's own `upscale_store` instruction would have written to [`UPSCALE`].
static UPSCALE_OWN: AtomicU8 = AtomicU8::new(1);

static ARMED: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);

/// Builder for small x86-64 stubs. Uses only `rcx` (saved/restored unless the
/// title's own instruction sets `ecx`) and leaves RFLAGS untouched across
/// `push`, `pop`, `mov`, `movzx`, and `jrcxz`.
#[derive(Default)]
struct Code(Vec<u8>);

impl Code {
    /// `mov rcx, imm64`
    fn at(mut self, at: usize) -> Self {
        self.0.extend_from_slice(&[0x48, 0xb9]);
        self.0.extend_from_slice(&(at as u64).to_le_bytes());
        self
    }

    fn at_byte(self, byte: &'static AtomicU8) -> Self {
        self.at(byte.as_ptr() as usize)
    }

    fn then(mut self, bytes: &[u8]) -> Self {
        self.0.extend_from_slice(bytes);
        self
    }

    /// `movzx ecx, byte [STOCK]`; `jrcxz raw`; `stock`; `raw`.
    fn by_mode(self, stock: Code, raw: Code) -> Vec<u8> {
        let over = i8::try_from(stock.0.len()).expect("stub branch must fit in rel8") as u8;
        self.at_byte(&STOCK)
            .then(&[0x0f, 0xb6, 0x09, 0xe3, over])
            .then(&stock.0)
            .then(&raw.0)
            .0
    }
}

const PUSH_RCX: u8 = 0x51;
const POP_RCX: u8 = 0x59;
const RET: u8 = 0xc3;

fn upscale_stub(base: usize) -> Vec<u8> {
    let store = |set: &[u8]| {
        Code::default()
            .at(base + UPSCALE)
            .then(set)
            .then(&[POP_RCX, RET])
    };
    // seta [UPSCALE_OWN]; then either seta [UPSCALE] (stock) or mov byte [UPSCALE], 0 (raw)
    Code::default()
        .then(&[PUSH_RCX])
        .at_byte(&UPSCALE_OWN)
        .then(&[0x0f, 0x97, 0x01])
        .by_mode(store(&[0x0f, 0x97, 0x01]), store(&[0xc6, 0x01, 0x00]))
}

fn spatial_stub(_: usize) -> Vec<u8> {
    // Stock: mov ecx, [rbp+0x138]. Raw: rcx is already 0 from `jrcxz`.
    let own = Code::default().then(&[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00, RET]);
    Code::default().by_mode(own, Code::default().then(&[RET]))
}

fn cut_stub(base: usize) -> Vec<u8> {
    // Stock: cmp byte [HISTORY], 0. Raw: cmp rsp, 0 (ZF=0, never equal).
    Code::default().then(&[PUSH_RCX]).by_mode(
        Code::default()
            .at(base + HISTORY)
            .then(&[0x80, 0x39, 0x00, POP_RCX, RET]),
        Code::default().then(&[0x48, 0x83, 0xfc, 0x00, POP_RCX, RET]),
    )
}

fn screen_space_stub(base: usize) -> Vec<u8> {
    // Stock: vucomiss xmm0, [SCREEN_SPACE]. Raw: stc (CF=1, "below").
    Code::default().then(&[PUSH_RCX]).by_mode(
        Code::default()
            .at(base + SCREEN_SPACE)
            .then(&[0xc5, 0xf8, 0x2e, 0x01, POP_RCX, RET]),
        Code::default().then(&[0xf9, POP_RCX, RET]),
    )
}

/// Whether the user requested `VICTORY_DLSS_RR_RAW=1`.
pub fn wanted() -> bool {
    std::env::var("VICTORY_DLSS_RR_RAW").is_ok_and(|v| v.trim() == "1")
}

/// Whether the Beer raw reflection patches are armed for this run.
pub fn armed() -> bool {
    ARMED.load(Relaxed)
}

/// Whether the stubs are currently executing in stock (filtered) fallback mode.
pub fn is_stock_mode() -> bool {
    STOCK.load(SeqCst) == 1
}

fn upscale(base: usize) -> &'static AtomicU8 {
    // SAFETY: mapped title data byte, accessed atomically as a byte by title code.
    unsafe { &*((base + UPSCALE) as *const AtomicU8) }
}

fn samples(base: usize) -> &'static AtomicU32 {
    // SAFETY: mapped, aligned title u32, accessed as a dword by title code.
    unsafe { &*((base + SAMPLES) as *const AtomicU32) }
}

/// Switches all four code stubs back to the title's own reflection filtering
/// instructions and restores [`UPSCALE`] to its last stock value.
/// Safe to call from any thread; no title code is written at runtime.
pub fn turn_stock() {
    let was = STOCK.swap(1, SeqCst);
    let base = BASE.load(Acquire);
    if base != 0 {
        upscale(base).store(UPSCALE_OWN.load(SeqCst), SeqCst);
    }
    if was == 0 && ARMED.load(Relaxed) {
        tracing::info!("Beer RR: raw reflections stood down; title reflection filtering restored");
    }
}

/// Switches the four code stubs back to raw mode (for when RR is re-enabled live).
pub fn turn_raw() {
    if !ARMED.load(Relaxed) {
        return;
    }
    let was = STOCK.swap(0, SeqCst);
    let base = BASE.load(Acquire);
    if base != 0 {
        upscale(base).store(0, SeqCst);
    }
    if was == 1 {
        tracing::info!("Beer RR: raw reflections re-enabled");
    }
}

/// Returns true once [`turn_stock`] has been called and the title's own
/// settings callback has applied a non-zero spatial sample count.
pub fn is_stock() -> bool {
    let base = BASE.load(Acquire);
    base != 0
        && STOCK.load(SeqCst) == 1
        && samples(base).load(SeqCst) > 0
        && upscale(base).load(SeqCst) == UPSCALE_OWN.load(SeqCst)
}

/// Result of attempting to arm Beer raw reflections at boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// `VICTORY_DLSS_RR_RAW` was not requested.
    Off,
    /// DLSS Ray Reconstruction is not ready at boot.
    NoRayReconstruction,
    /// Image bytes did not match 1.0.2.1; nothing written.
    SiteMismatch(&'static str),
    /// Patching failed cleanly and all prior sites were rolled back.
    Failed(&'static str),
    /// All 7 sites patched and active.
    Armed,
}

#[cfg(windows)]
unsafe fn write_bytes(target: usize, expected: &[u8], replacement: &[u8]) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if expected.len() != replacement.len() {
        return Err(format!(
            "replacement length {} != expected {}",
            replacement.len(),
            expected.len()
        ));
    }
    // SAFETY: caller guarantees `target` is inside the mapped title image.
    let current = unsafe { std::slice::from_raw_parts(target as *const u8, expected.len()) };
    if current != expected {
        return Err(format!(
            "bytes at {target:#x} changed unexpectedly ({current:02x?})"
        ));
    }
    let mut old = 0u32;
    // SAFETY: mapped title page, restored immediately after the write.
    if unsafe {
        VirtualProtect(
            target as *const _,
            expected.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        )
    } == 0
    {
        return Err(format!("VirtualProtect failed at {target:#x}"));
    }
    // SAFETY: page is RWX for the duration of this copy; no title thread runs yet.
    unsafe {
        std::ptr::copy_nonoverlapping(replacement.as_ptr(), target as *mut u8, replacement.len())
    };
    let mut ignored = 0u32;
    // SAFETY: restore original protection and flush I-cache.
    unsafe {
        VirtualProtect(target as *const _, expected.len(), old, &mut ignored);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, expected.len());
    }
    Ok(())
}

#[cfg(windows)]
unsafe fn alloc_stub_page(near: usize) -> Option<usize> {
    crate::streamed_wcheap_hooks::near_page(near)
}

/// Writes `E8 rel32` + `NOP` padding to call `stub_addr`, preserving exact length.
fn call_stub_bytes(site_addr: usize, len: usize, stub_addr: usize) -> Result<Vec<u8>, String> {
    if len < 5 {
        return Err(format!("site too short for rel32 call ({len} < 5)"));
    }
    let rel = i32::try_from(stub_addr as i64 - (site_addr as i64 + 5))
        .map_err(|_| format!("stub at {stub_addr:#x} out of rel32 reach from {site_addr:#x}"))?;
    let mut out = vec![0x90u8; len];
    out[0] = 0xE8;
    out[1..5].copy_from_slice(&rel.to_le_bytes());
    Ok(out)
}

#[cfg(windows)]
unsafe fn place_sites(
    base: usize,
    sites: &[Site],
    mut write: impl FnMut(usize, &Site) -> Result<(), String>,
) -> Result<(), (&'static str, String)> {
    for (at, site) in sites.iter().enumerate() {
        if let Err(err) = write(base + site.rva, site) {
            for done in &sites[..at] {
                let target = base + done.rva;
                // SAFETY: mapped image, reverting prior site bytes before any thread runs.
                let there =
                    unsafe { std::slice::from_raw_parts(target as *const u8, done.stock.len()) }
                        .to_vec();
                if let Err(rb_err) = unsafe { write_bytes(target, &there, done.stock) } {
                    return Err((done.name, format!("{err}; rollback failed: {rb_err}")));
                }
            }
            return Err((site.name, err));
        }
    }
    Ok(())
}

/// Verifies all 7 Beer sites and `SAMPLES_STORE` inside `image_bytes` (file or mapped view).
pub fn verify_image_bytes(image: &[u8]) -> Result<(), &'static str> {
    for site in &SITES {
        let Some(end) = site.rva.checked_add(site.stock.len()) else {
            return Err(site.name);
        };
        let Some(got) = image.get(site.rva..end) else {
            return Err(site.name);
        };
        if got != site.stock {
            return Err(site.name);
        }
    }
    let (rva, stock) = SAMPLES_STORE;
    let Some(end) = rva.checked_add(stock.len()) else {
        return Err("samples_store");
    };
    let Some(got) = image.get(rva..end) else {
        return Err("samples_store");
    };
    if got != stock {
        return Err("samples_store");
    }
    Ok(())
}

/// Arms Beer raw reflections before any title thread starts.
///
/// # Safety
/// `base` must be the mapped title image of at least `size` bytes, with no
/// title threads running yet.
#[cfg(windows)]
pub unsafe fn arm_at_boot(base: usize, size: usize, rr_ready: bool) -> Outcome {
    if !wanted() {
        return Outcome::Off;
    }
    if !rr_ready {
        tracing::warn!(
            "Beer RR: VICTORY_DLSS_RR_RAW=1 ignored because DLSS Ray Reconstruction is not active"
        );
        return Outcome::NoRayReconstruction;
    }
    if size < 0x0700_0000 {
        tracing::warn!(
            size = format_args!("{size:#x}"),
            "Beer RR: title image too small"
        );
        return Outcome::SiteMismatch("image_size");
    }
    // SAFETY: mapped image of `size` bytes checked above.
    let img = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
    if let Err(name) = verify_image_bytes(img) {
        tracing::warn!(
            site = name,
            "Beer RR: site bytes did not match 1.0.2.1; raw reflections disabled"
        );
        return Outcome::SiteMismatch(name);
    }

    // Allocate one near executable page for all 4 stubs.
    let Some(page) = (unsafe { alloc_stub_page(base + SITES[0].rva) }) else {
        tracing::warn!("Beer RR: failed to allocate near stub page; raw reflections disabled");
        return Outcome::Failed("stub_alloc");
    };
    let mut cursor = page;
    let mut stub_addrs = [0usize; 7];
    for (i, site) in SITES.iter().enumerate() {
        if let Change::Stub(build) = site.change {
            let code = build(base);
            if cursor + code.len() > page + 0x1000 {
                tracing::warn!("Beer RR: stub page overflow; raw reflections disabled");
                return Outcome::Failed("stub_overflow");
            }
            // SAFETY: freshly allocated RW page owned by us.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), cursor as *mut u8, code.len());
            }
            stub_addrs[i] = cursor;
            cursor = (cursor + code.len() + 15) & !15;
        }
    }
    {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut old = 0u32;
        // SAFETY: transition our stub page RW -> RX before patching any call site.
        if unsafe { VirtualProtect(page as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old) } == 0 {
            tracing::warn!("Beer RR: failed to mark stub page RX; raw reflections disabled");
            return Outcome::Failed("stub_protect");
        }
        unsafe { FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x1000) };
    }

    UPSCALE_OWN.store(upscale(base).load(Relaxed), Relaxed);
    STOCK.store(0, SeqCst);
    BASE.store(base, Release);

    let mut idx = 0usize;
    let placed = unsafe {
        place_sites(base, &SITES, |target, site| {
            let i = idx;
            idx += 1;
            match site.change {
                Change::Data(raw) => write_bytes(target, site.stock, raw),
                Change::Stub(_) => {
                    let patch = call_stub_bytes(target, site.stock.len(), stub_addrs[i])?;
                    write_bytes(target, site.stock, &patch)
                }
            }
        })
    };
    if let Err((name, err)) = placed {
        tracing::warn!(site = name, error = %err, "Beer RR: failed to patch site");
        BASE.store(0, Release);
        return Outcome::Failed(name);
    }

    ARMED.store(true, Relaxed);
    tracing::info!(
        sites = SITES.len(),
        "Beer RR: raw reflections armed (full-res RT reflections, no title spatial/temporal/SSR filtering)"
    );
    Outcome::Armed
}

#[cfg(not(windows))]
pub unsafe fn arm_at_boot(_base: usize, _size: usize, _rr_ready: bool) -> Outcome {
    Outcome::Off
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_change_keeps_length_and_no_two_overlap() {
        for site in &SITES {
            if let Change::Data(raw) = site.change {
                assert_eq!(site.stock.len(), raw.len(), "{}", site.name);
                assert_ne!(site.stock, raw, "{}", site.name);
            }
            assert!(site.stock.len() >= 5, "{}", site.name);
        }
        for (i, a) in SITES.iter().enumerate() {
            for b in &SITES[i + 1..] {
                assert!(
                    a.rva + a.stock.len() <= b.rva || b.rva + b.stock.len() <= a.rva,
                    "{} and {}",
                    a.name,
                    b.name
                );
            }
        }
        let (rva, bytes) = SAMPLES_STORE;
        for s in &SITES {
            assert!(
                s.rva + s.stock.len() <= rva || rva + bytes.len() <= s.rva,
                "SAMPLES_STORE overlaps {}",
                s.name
            );
        }
    }

    #[test]
    fn rip_relative_targets_match_named_constants() {
        // Verify disp32 inside each RIP-relative stock instruction points to the expected RVA.
        let disp_target = |rva: usize, stock: &[u8], disp_off: usize| -> usize {
            let disp = i32::from_le_bytes([
                stock[disp_off],
                stock[disp_off + 1],
                stock[disp_off + 2],
                stock[disp_off + 3],
            ]);
            (rva as i64 + stock.len() as i64 + disp as i64) as usize
        };
        let upscale_site = SITES.iter().find(|s| s.name == "upscale_store").unwrap();
        assert_eq!(
            disp_target(upscale_site.rva, upscale_site.stock, 3),
            UPSCALE
        );

        let cut_site = SITES.iter().find(|s| s.name == "cut_each_frame").unwrap();
        // `80 3d disp32 00` -> imm8 is last byte, disp32 ends at len-1.
        let cut_disp = i32::from_le_bytes([
            cut_site.stock[2],
            cut_site.stock[3],
            cut_site.stock[4],
            cut_site.stock[5],
        ]);
        assert_eq!(
            (cut_site.rva as i64 + 7 + cut_disp as i64) as usize,
            HISTORY
        );

        let ssr_site = SITES.iter().find(|s| s.name == "no_screen_space").unwrap();
        assert_eq!(disp_target(ssr_site.rva, ssr_site.stock, 4), SCREEN_SPACE);

        let (srva, sbytes) = SAMPLES_STORE;
        assert_eq!(disp_target(srva, sbytes, 2), SAMPLES);
    }

    #[test]
    fn call_stub_bytes_encodes_exact_rel32_and_nop_pad() {
        let patch = call_stub_bytes(0x1_4000_1000, 7, 0x1_3F00_1000).unwrap();
        assert_eq!(patch.len(), 7);
        assert_eq!(patch[0], 0xE8);
        assert_eq!(&patch[5..], &[0x90, 0x90]);
        let rel = i32::from_le_bytes([patch[1], patch[2], patch[3], patch[4]]);
        assert_eq!((0x1_4000_1000i64 + 5 + rel as i64) as usize, 0x1_3F00_1000);
    }

    #[test]
    fn stubs_build_within_rel8_branch_limits() {
        for site in &SITES {
            if let Change::Stub(build) = site.change {
                let code = build(0x1_4000_0000);
                assert!(!code.is_empty(), "{}", site.name);
                assert!(code.len() <= 64, "{}: {}", site.name, code.len());
                assert_eq!(*code.last().unwrap(), RET, "{}", site.name);
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn title_exe_matches_all_beer_sites() {
        let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
            println!("VICTORY_TITLE_EXE not set: skipping byte check");
            return;
        };
        let file = std::fs::read(&path).expect("read VICTORY_TITLE_EXE");
        // Parse minimal PE32+ section table to map RVAs -> file offsets.
        let pe = u32::from_le_bytes(file[0x3c..0x40].try_into().unwrap()) as usize;
        assert_eq!(&file[pe..pe + 4], b"PE\0\0");
        let nsec = u16::from_le_bytes(file[pe + 6..pe + 8].try_into().unwrap()) as usize;
        let opt_size = u16::from_le_bytes(file[pe + 20..pe + 22].try_into().unwrap()) as usize;
        let img_size =
            u32::from_le_bytes(file[pe + 24 + 56..pe + 24 + 60].try_into().unwrap()) as usize;
        let sec_off = pe + 24 + opt_size;
        let mut mapped = vec![0u8; img_size];
        for i in 0..nsec {
            let s = &file[sec_off + i * 40..sec_off + (i + 1) * 40];
            let vaddr = u32::from_le_bytes(s[12..16].try_into().unwrap()) as usize;
            let raw_size = u32::from_le_bytes(s[16..20].try_into().unwrap()) as usize;
            let raw_ptr = u32::from_le_bytes(s[20..24].try_into().unwrap()) as usize;
            let copy_len = raw_size
                .min(img_size.saturating_sub(vaddr))
                .min(file.len().saturating_sub(raw_ptr));
            mapped[vaddr..vaddr + copy_len].copy_from_slice(&file[raw_ptr..raw_ptr + copy_len]);
        }
        verify_image_bytes(&mapped).unwrap_or_else(|site| {
            panic!(
                "Beer RR site '{site}' did not match {}",
                path.to_string_lossy()
            );
        });
    }

    #[cfg(windows)]
    #[test]
    fn the_stubs_run_raw_until_turned_stock() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc,
        };
        const RCX: u64 = 0x5ee_d0ff_1234_5678;
        let base =
            unsafe { VirtualAlloc(std::ptr::null(), 0x0700_0000, MEM_RESERVE, PAGE_READWRITE) }
                as usize;
        assert_ne!(base, 0);
        for at in [UPSCALE, SCREEN_SPACE] {
            let p = unsafe {
                VirtualAlloc(
                    (base + (at & !0xfff)) as *const _,
                    0x2000,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            assert!(!p.is_null());
        }
        let code = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(code, 0);

        let run = |name: &str, (a, b): (u32, u32), held: f32, samp: u32| -> (u64, [bool; 3]) {
            let site = SITES.iter().find(|s| s.name == name).unwrap();
            let Change::Stub(build) = site.change else {
                panic!()
            };
            let stub = build(base);
            let mut frame = [0u8; 0x140];
            frame[0x138..0x13c].copy_from_slice(&samp.to_le_bytes());
            let (mut rcx, mut above, mut equal, mut not_below) = (RCX, 0u8, 0u8, 0u8);
            unsafe {
                std::ptr::copy_nonoverlapping(stub.as_ptr(), code as *mut u8, stub.len());
                std::arch::asm!(
                    "push rbp",
                    "mov rbp, {frame}",
                    "cmp {a:e}, {b:e}",
                    "call {code}",
                    "seta {above}",
                    "sete {equal}",
                    "setae {not_below}",
                    "pop rbp",
                    frame = in(reg) frame.as_ptr(),
                    a = in(reg) a,
                    b = in(reg) b,
                    code = in(reg) code,
                    above = out(reg_byte) above,
                    equal = out(reg_byte) equal,
                    not_below = out(reg_byte) not_below,
                    inout("rcx") rcx,
                    in("xmm0") held,
                );
            }
            (rcx, [above, equal, not_below].map(|x| x != 0))
        };

        let flags = |(a, b): (u32, u32)| [a > b, a == b, a >= b];
        BASE.store(base, Release);
        STOCK.store(0, SeqCst);
        unsafe {
            ((base + HISTORY) as *mut u8).write(0);
            ((base + SCREEN_SPACE) as *mut f32).write(0.5);
        }

        // Raw mode
        for pair in [(2, 1), (1, 1), (1, 2)] {
            upscale(base).store(7, Relaxed);
            assert_eq!(run("upscale_store", pair, 0.0, 0), (RCX, flags(pair)));
            assert_eq!(upscale(base).load(Relaxed), 0);
            assert_eq!(UPSCALE_OWN.load(Relaxed), u8::from(pair.0 > pair.1));
            assert_eq!(run("spatial_store", pair, 0.0, 9), (0, flags(pair)));
        }
        let (rcx, set) = run("cut_each_frame", (1, 1), 0.0, 0);
        assert!(rcx == RCX && !set[1]);
        let (rcx, set) = run("no_screen_space", (1, 1), 0.9, 0);
        assert!(rcx == RCX && !set[2]);
        assert!(!is_stock());

        // Turn stock
        run("upscale_store", (2, 1), 0.0, 0);
        turn_stock();
        assert_eq!(upscale(base).load(Relaxed), 1);
        for pair in [(2, 1), (1, 1), (1, 2)] {
            assert_eq!(run("upscale_store", pair, 0.0, 0), (RCX, flags(pair)));
            assert_eq!(upscale(base).load(Relaxed), u8::from(pair.0 > pair.1));
            assert_eq!(run("spatial_store", pair, 0.0, 9), (9, flags(pair)));
        }
        samples(base).store(4, Relaxed);
        assert!(is_stock());

        for (v, eq) in [(0u8, true), (1u8, false)] {
            unsafe { ((base + HISTORY) as *mut u8).write(v) };
            let (rcx, set) = run("cut_each_frame", (2, 1), 0.0, 0);
            assert_eq!((rcx, set[1]), (RCX, eq));
        }
        for (held, taken) in [(0.4f32, false), (0.5f32, true), (0.6f32, true)] {
            let (rcx, set) = run("no_screen_space", (1, 2), held, 0);
            assert_eq!((rcx, set[2]), (RCX, taken));
        }

        BASE.store(0, Release);
        STOCK.store(0, SeqCst);
        UPSCALE_OWN.store(1, Relaxed);
    }

    #[cfg(windows)]
    #[test]
    fn a_site_that_fails_rolls_back_all_prior_sites() {
        let size = 0x200usize;
        let fake_sites: Vec<Site> = SITES
            .iter()
            .enumerate()
            .map(|(i, s)| Site {
                name: s.name,
                rva: i * 0x20,
                stock: s.stock,
                change: Change::Data(&[]),
            })
            .collect();
        for fail_at in 0..=fake_sites.len() {
            let buf = Box::leak(vec![0u8; size].into_boxed_slice());
            for s in &fake_sites {
                buf[s.rva..s.rva + s.stock.len()].copy_from_slice(s.stock);
            }
            let start = buf.to_vec();
            let base = buf.as_ptr() as usize;
            let mut n = 0usize;
            let res = unsafe {
                place_sites(base, &fake_sites, |target, s| {
                    let cur = n;
                    n += 1;
                    if cur == fail_at {
                        return Err("simulated failure".to_owned());
                    }
                    write_bytes(target, s.stock, &vec![0x90; s.stock.len()])
                })
            };
            let now: Vec<u8> = (0..size)
                .map(|i| unsafe { ((base + i) as *const u8).read_volatile() })
                .collect();
            match fake_sites.get(fail_at) {
                Some(s) => {
                    assert_eq!(res.unwrap_err().0, s.name);
                    assert_eq!(now, start);
                }
                None => {
                    assert!(res.is_ok());
                    assert_ne!(now, start);
                }
            }
        }
    }
}
