//! The built DLL, loaded as a diagnostics build loads it.
#![cfg(windows)]

use std::path::PathBuf;

use victory_shader_abi::{HostValues, Library};

/// The DLL cargo built for these tests: next to the test executable (in
/// `deps`) or one folder up.
fn built() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let deps = exe.parent().unwrap();
    [deps, deps.parent().unwrap()]
        .iter()
        .map(|d| d.join("victory_shader_dll.dll"))
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("no victory_shader_dll.dll near {}", exe.display()))
}

const HOST: HostValues = HostValues {
    max_wave: 32,
    view_heap_limit: 0,
    nvidia: false,
    khr_derivatives: false,
};

/// A console shader container holding one compute program: `code`, with
/// `threads` threads per group, in waves of 32 lanes. The layout mirrors
/// `victory_shader::native` (its offsets are private to it; its own tests
/// build containers the same way). Kept here rather than as a helper in
/// `victory-shader`: any change to that crate's files changes the
/// translator's fingerprint, and with it every shader cache key.
fn compute_container(code: &[u32], threads: [u32; 3]) -> Vec<u8> {
    const XDAT_OFFSET: usize = 0x18;
    const KIND_NATIVE: u32 = 0x0d;
    const XBCH_VERSION: u32 = 3;
    const FSSM_VERSION: u32 = 0x101;
    const GRAPHICS_SLOT_COUNT: u64 = 6;
    const SLOTS: [usize; 8] = [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60];
    const CS_SLOT: usize = 0x60;
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const RECORD_SIZE: u64 = 0x54;
    const FLAG_WAVE32: u32 = 1 << 5;
    const RECORD_REGS: usize = 0x50;
    const CS_THREADS: usize = 0x28;
    const PS_PATCHES: usize = 0x14c;
    const MRTS: usize = 8;
    const PATCH_BYTES: usize = 4 + 10 * 10 * 4;

    // Stage data as the native tests make it: no semantics, every export
    // patch absent; and the group size.
    let stage_data = PS_PATCHES + MRTS * PATCH_BYTES;
    let mut data = vec![0u8; stage_data];
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    for (i, n) in threads.into_iter().enumerate() {
        data[CS_THREADS + 4 * i..][..4].copy_from_slice(&n.to_le_bytes());
    }
    let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
    payload.resize(CS_SLOT + 8, 0);
    for at in SLOTS {
        payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    let record = payload.len() as u64;
    payload[CS_SLOT..CS_SLOT + 8].copy_from_slice(&record.to_le_bytes());
    let code_at = record + RECORD_SIZE + stage_data as u64;
    payload.extend_from_slice(&code_at.to_le_bytes());
    payload.extend_from_slice(&(4 * code.len() as u64).to_le_bytes());
    payload.extend_from_slice(&[0; 4]);
    payload.extend_from_slice(&FLAG_WAVE32.to_le_bytes());
    payload.resize(record as usize + RECORD_REGS, 0);
    payload.extend_from_slice(&(8u32 | 31 << 20).to_le_bytes());
    payload.extend_from_slice(&data);
    payload.extend(code.iter().flat_map(|w| w.to_le_bytes()));

    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);
    let mut buf = vec![0u8; zlib_rs::compress_bound(fssm.len())];
    let (stream, rc) = zlib_rs::compress_slice(&mut buf, &fssm, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let mut blob = b"XBCH".to_vec();
    blob.extend_from_slice(&XBCH_VERSION.to_le_bytes());
    blob.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    blob.extend_from_slice(stream);

    let mut part = vec![0u8; XDAT_OFFSET];
    part.extend_from_slice(b"XDAT");
    part.extend_from_slice(&1u32.to_le_bytes());
    part.extend_from_slice(&0x24u32.to_le_bytes());
    let offset = part.len() + 12;
    for v in [KIND_NATIVE, offset as u32, blob.len() as u32] {
        part.extend_from_slice(&v.to_le_bytes());
    }
    part.extend_from_slice(&blob);

    // The DXBC container around the one DXIL part.
    let table = 32 + 4;
    let total = table + 8 + part.len();
    let mut out = b"DXBC".to_vec();
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(table as u32).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(part.len() as u32).to_le_bytes());
    out.extend_from_slice(&part);
    out
}

#[test]
fn the_container_builder_makes_one_compute_program() {
    let bytes = compute_container(&[0x7E02_0300, 0xBF81_0000], [64, 2, 1]);
    let c = victory_shader::Container::parse(&bytes).unwrap();
    let found = victory_shader::native_programs(c.part(victory_shader::FourCC::DXIL).unwrap().data)
        .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].stage, victory_shader::HwStage::Cs);
    assert!(!found[0].wave64);
}

#[test]
fn the_loaded_dll_translates_as_the_linked_translator() {
    let bytes = std::fs::read(built()).unwrap();
    let library = Library::load(&bytes).unwrap();
    assert_ne!(library.path(), built(), "a copy is loaded");
    assert_eq!(
        library.fingerprint(),
        victory_shader::TRANSLATOR_FINGERPRINT
    );

    // The linked translator with the same host values (its statics are this
    // test process's; the DLL has its own).
    HOST.apply();
    let settings = library.settings(HOST).unwrap();
    assert_eq!(settings, victory_shader::emit::translation_settings());

    // v_mov_b32 v1, v0; s_endpgm
    let container = compute_container(&[0x7E02_0300, 0xBF81_0000], [64, 1, 1]);
    let direct = victory_shader::emit::translate(&container).map_err(|e| e.to_string());
    assert!(direct.is_ok(), "{direct:?}");
    assert_eq!(library.translate(&container, HOST), direct);
    assert_eq!(
        library.translate(b"DXBC", HOST),
        Err(victory_shader::emit::translate(b"DXBC")
            .unwrap_err()
            .to_string())
    );

    // A second load is another copy, usable alongside the first.
    let again = Library::load(&bytes).unwrap();
    assert_ne!(again.path(), library.path());
    assert!(again.translate(&container, HOST).is_ok());
    assert!(library.translate(&container, HOST).is_ok());
}

#[test]
fn files_that_are_not_translator_dlls_are_refused() {
    assert!(Library::load(b"not a DLL").is_err());
    // A DLL without the exports.
    let other = std::fs::read(r"C:\Windows\System32\version.dll").unwrap();
    let e = Library::load(&other).err().unwrap();
    assert!(e.contains("does not export victory_shader_abi"), "{e}");
}
