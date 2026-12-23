//! A console shader container around one native compute program, for tests
//! that run the translator as a title's shader does. The format is
//! `victory_shader::native`'s, whose offsets are private to it (its own
//! tests and `victory-shader-dll`'s build containers the same way; a helper
//! in that crate would change the translator's fingerprint, and with it
//! every shader cache key).

use victory_shader::RootType;
use victory_shader::native::{NativeProgram, StageIo};

/// The container of `p`, a compute program with root constants only.
pub(super) fn compute_container(p: &NativeProgram) -> Vec<u8> {
    const XDAT_OFFSET: usize = 0x18;
    const KIND_NATIVE: u32 = 0x0d;
    const XBCH_VERSION: u32 = 3;
    const FSSM_VERSION: u32 = 0x101;
    const GRAPHICS_SLOT_COUNT: u64 = 6;
    const SLOTS: [usize; 8] = [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60];
    const CS_SLOT: usize = 0x60;
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const RECORD_SIZE: usize = 0x54;
    const FLAG_WAVE32: u32 = 1 << 5;
    const RECORD_LAYOUT: usize = 0x28;
    const RECORD_COUNTS: usize = 0x38;
    const RECORD_REGS: usize = 0x50;
    const CS_RSRC2: usize = 0x24;
    const CS_THREADS: usize = 0x28;

    let StageIo::Cs(io) = &p.io else {
        panic!("a compute program");
    };
    assert!(p.used.is_empty());
    let mut stage_data = vec![0u8; CS_THREADS + 12];
    stage_data[CS_RSRC2..][..4].copy_from_slice(&io.rsrc2.to_le_bytes());
    for (i, n) in io.threads.into_iter().enumerate() {
        stage_data[CS_THREADS + 4 * i..][..4].copy_from_slice(&n.to_le_bytes());
    }
    let mut layout = Vec::new();
    for r in &p.layout {
        assert_eq!(r.root, RootType::Constants);
        for v in [0, r.table_offset_dwords, r.sgprs, r.base_register] {
            layout.extend_from_slice(&v.to_le_bytes());
        }
        layout.extend_from_slice(&[r.user_data, r.slot, 0, 0]);
    }

    let record_at = CS_SLOT + 8;
    let layout_at = record_at + RECORD_SIZE + stage_data.len();
    let code_at = layout_at + layout.len();
    let mut record = [0u8; RECORD_SIZE];
    record[..8].copy_from_slice(&(code_at as u64).to_le_bytes());
    record[8..16].copy_from_slice(&(p.code.len() as u64).to_le_bytes());
    let flags = if p.wave64 { 0 } else { FLAG_WAVE32 };
    record[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
    record[RECORD_LAYOUT..][..8].copy_from_slice(&(layout_at as u64).to_le_bytes());
    record[RECORD_COUNTS..][..4].copy_from_slice(&(p.layout.len() as u32).to_le_bytes());
    record[RECORD_REGS..].copy_from_slice(&(u32::from(p.vgprs) | 31 << 20).to_le_bytes());

    let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
    payload.resize(record_at, 0);
    for at in SLOTS {
        payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    payload[CS_SLOT..].copy_from_slice(&(record_at as u64).to_le_bytes());
    for part in [&record[..], &stage_data, &layout, &p.code] {
        payload.extend_from_slice(part);
    }

    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);
    let mut packed = vec![0u8; zlib_rs::compress_bound(fssm.len())];
    let (stream, rc) = zlib_rs::compress_slice(&mut packed, &fssm, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let mut blob = b"XBCH".to_vec();
    blob.extend_from_slice(&XBCH_VERSION.to_le_bytes());
    blob.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    blob.extend_from_slice(stream);

    // The part: an index of the one blob.
    let mut part = vec![0u8; XDAT_OFFSET];
    part.extend_from_slice(b"XDAT");
    for v in [1u32, 0x24, KIND_NATIVE] {
        part.extend_from_slice(&v.to_le_bytes());
    }
    part.extend_from_slice(&(part.len() as u32 + 8).to_le_bytes());
    part.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    part.extend_from_slice(&blob);

    // The DXBC container around the one DXIL part.
    let part_at = 32 + 4;
    let mut out = b"DXBC".to_vec();
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    for v in [part_at + 8 + part.len() as u32, 1, part_at] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(part.len() as u32).to_le_bytes());
    out.extend_from_slice(&part);
    out
}
