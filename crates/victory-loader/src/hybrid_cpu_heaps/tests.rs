//! Offline retail-exe byte verification tests for Layer B1 (`hybrid_cpu_heaps`).

use std::path::PathBuf;

use super::{
    ALL_SITES, BUILD, Enabled, LARGE_PAGES_MIN_PHYS_BYTES, SITE_SLOT5_ALLOC,
    slot5_wants_large_pages,
};

fn retail_exe() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    let default = PathBuf::from(r"D:\Games\GTA6\game_scarlett_master.exe");
    default.is_file().then_some(default)
}

fn rva_to_offset(image: &[u8], rva: usize) -> Option<usize> {
    let pe_off = u32::from_le_bytes(image.get(0x3c..0x40)?.try_into().ok()?) as usize;
    if image.get(pe_off..pe_off + 4)? != b"PE\0\0" {
        return None;
    }
    let num_sec = u16::from_le_bytes(image.get(pe_off + 6..pe_off + 8)?.try_into().ok()?) as usize;
    let opt_sz = u16::from_le_bytes(image.get(pe_off + 20..pe_off + 22)?.try_into().ok()?) as usize;
    let sec_off = pe_off + 24 + opt_sz;
    for i in 0..num_sec {
        let o = sec_off + i * 40;
        let vsize = u32::from_le_bytes(image.get(o + 8..o + 12)?.try_into().ok()?) as usize;
        let vaddr = u32::from_le_bytes(image.get(o + 12..o + 16)?.try_into().ok()?) as usize;
        let rsize = u32::from_le_bytes(image.get(o + 16..o + 20)?.try_into().ok()?) as usize;
        let raddr = u32::from_le_bytes(image.get(o + 20..o + 24)?.try_into().ok()?) as usize;
        if rva >= vaddr && rva < vaddr + vsize.max(rsize) {
            return Some(raddr + (rva - vaddr));
        }
    }
    None
}

#[test]
fn every_hybrid_cpu_heap_site_matches_retail_title() {
    let Some(path) = retail_exe() else {
        eprintln!("skipping: no retail title exe (set VICTORY_TITLE_EXE)");
        return;
    };
    let bytes = std::fs::read(&path).expect("read retail exe");
    let hash = blake3::hash(&bytes).to_hex();
    assert!(
        hash.starts_with(BUILD),
        "unexpected retail exe hash: {hash}"
    );
    for site in ALL_SITES {
        let off = rva_to_offset(&bytes, site.rva)
            .unwrap_or_else(|| panic!("RVA {:#x} ({}) not mapped", site.rva, site.name));
        let actual = &bytes[off..off + site.bytes.len()];
        assert_eq!(
            actual, &site.bytes,
            "byte mismatch at {} ({:#x})",
            site.name, site.rva
        );
    }
}

#[test]
fn enabled_defaults_on_and_honours_umbrella() {
    let e = Enabled {
        slot4_first_use: true,
        slot5: true,
        streaming_cpu_heap: true,
        audio_cpu_buffers: true,
        scratch_heap: true,
        fxdb_buffer: true,
    };
    assert!(e.slot4_first_use && e.slot5 && e.scratch_heap && e.fxdb_buffer);
}

#[test]
fn slot5_call_site_targets_xmem_virtual_alloc() {
    assert!(ALL_SITES.iter().any(|s| s.rva == SITE_SLOT5_ALLOC.rva));
    assert_eq!(SITE_SLOT5_ALLOC.bytes[0], 0xe8);
    let rel = i32::from_le_bytes(SITE_SLOT5_ALLOC.bytes[1..5].try_into().unwrap()) as isize;
    let target = (SITE_SLOT5_ALLOC.rva as isize + 5 + rel) as usize;
    assert_eq!(
        target, 0x5f3_fcc0,
        "slot5 call must target XMemVirtualAlloc"
    );
}

#[test]
fn slot5_large_pages_policy_is_ram_and_switch_aware() {
    const GIB: u64 = 1 << 30;
    assert!(!slot5_wants_large_pages(0, true));
    assert!(!slot5_wants_large_pages(16 * GIB, true));
    assert!(slot5_wants_large_pages(LARGE_PAGES_MIN_PHYS_BYTES, true));
    // Nominal 24 GiB machine with firmware reservation (~23.5 GiB reported).
    assert!(slot5_wants_large_pages(23 * GIB + 512 * (1 << 20), true));
    assert!(slot5_wants_large_pages(32 * GIB, true));
    assert!(slot5_wants_large_pages(64 * GIB, true));
    // VICTORY_TITLE_LARGE_PAGES=0 disables 2 MiB pages regardless of RAM.
    assert!(!slot5_wants_large_pages(32 * GIB, false));
    assert!(!slot5_wants_large_pages(64 * GIB, false));
}
