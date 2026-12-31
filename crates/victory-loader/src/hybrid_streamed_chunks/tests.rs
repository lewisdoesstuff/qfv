//! Offline unit tests for Hybrid No-UMA Layer B3 (`hybrid_streamed_chunks`).

use std::path::PathBuf;

use super::page_count;
use super::{ALL_SITES, BUILD};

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
fn every_streamed_chunks_site_matches_retail_title() {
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
            actual, site.bytes,
            "byte mismatch at {} ({:#x})",
            site.name, site.rva
        );
    }
}

#[test]
fn page_count_decode_accepts_expected_shape_and_rejects_bad() {
    let mut map = page_count::Map {
        count_a: 2,
        count_b: 0,
        pages: 5,
        entries: [page_count::Entry::default(); page_count::MAX_ENTRIES],
    };
    map.entries[0] = page_count::Entry {
        base: 0x1000_0000,
        size: 0x4000,
    };
    map.entries[1] = page_count::Entry {
        base: 0x2000_0000,
        size: 0xF800,
    };
    let plan = page_count::decode(&map).expect("valid shape");
    assert_eq!(plan.whole_count, 1);
    assert_eq!(plan.keep, 5 * 0x1000);
    assert_eq!(plan.cut.base, 0x2000_0000);

    // Reject class B present.
    map.count_b = 1;
    assert!(page_count::decode(&map).is_none());
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn alloc_decommit_and_tail_give_back_roundtrip() {
    super::imp::test_alloc_release_and_decommit();
    super::imp::test_tail_give_back();
}
