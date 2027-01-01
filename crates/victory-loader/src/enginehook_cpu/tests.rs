//! Unit tests + `VICTORY_TITLE_EXE` retail `1.0.2.1` byte/digest verification
//! for every `enginehook_cpu` hook.

use super::*;
use victory_pe::ImageInfo;

fn load_mapped(path: &std::ffi::OsStr) -> Vec<u8> {
    let file = std::fs::read(path).expect("VICTORY_TITLE_EXE");
    let hash = blake3::hash(&file).to_hex();
    assert!(
        hash.starts_with(BUILD),
        "unexpected title build hash: {hash}"
    );
    let info = ImageInfo::parse(&file).expect("PE parse");
    let mut image = vec![0u8; info.size_of_image as usize];
    for s in &info.sections {
        let at = s.rva as usize;
        let Some(from) = info.rva_to_file_offset(s.rva) else {
            continue;
        };
        let raw = &file[from as usize..];
        let len = (s.virtual_size.min(s.file_size) as usize).min(raw.len());
        image[at..at + len].copy_from_slice(&raw[..len]);
    }
    image
}

#[test]
fn env_switches_default_on_and_disable_cleanly() {
    let all_on = Enabled::from_lookup(|_| None).unwrap();
    assert_eq!(
        all_on,
        Enabled {
            recorder_priority: true,
            first_list: true,
            batch_list_fill: true,
            wide_clear: true,
            rt_gather: true,
            sound_commands: true,
            job_workers: true,
        }
    );
    assert!(
        Enabled::from_lookup(|k| (k == "VICTORY_ENGINEHOOK_CPU").then(|| "0".into())).is_none()
    );
    let one_off =
        Enabled::from_lookup(|k| (k == "VICTORY_EH_FIRST_LIST").then(|| "off".into())).unwrap();
    assert!(!one_off.first_list);
    assert!(
        one_off.recorder_priority
            && one_off.batch_list_fill
            && one_off.wide_clear
            && one_off.rt_gather
            && one_off.sound_commands
            && one_off.job_workers
    );
    let rt_off =
        Enabled::from_lookup(|k| (k == "VICTORY_EH_RT_GATHER").then(|| "0".into())).unwrap();
    assert!(!rt_off.rt_gather);
    assert!(
        rt_off.recorder_priority
            && rt_off.first_list
            && rt_off.batch_list_fill
            && rt_off.wide_clear
            && rt_off.sound_commands
            && rt_off.job_workers
    );
    let sc_off =
        Enabled::from_lookup(|k| (k == "VICTORY_EH_SOUND_COMMANDS").then(|| "0".into())).unwrap();
    assert!(!sc_off.sound_commands);
    assert!(sc_off.job_workers && sc_off.wide_clear);
    let jw_off =
        Enabled::from_lookup(|k| (k == "VICTORY_EH_JOB_WORKERS").then(|| "0".into())).unwrap();
    assert!(!jw_off.job_workers);
    assert!(jw_off.sound_commands && jw_off.wide_clear);
}

#[test]
fn recorder_priority_only_raises() {
    assert_eq!(recorder_priority::given(-2, 2), Some(2));
    assert_eq!(recorder_priority::given(1, 2), Some(2));
    assert_eq!(recorder_priority::given(2, 2), None);
    assert_eq!(recorder_priority::given(15, 2), None);
    assert_eq!(recorder_priority::given(i32::MAX, 2), None);
}

#[test]
fn batch_list_fill_encoding_and_padding() {
    let loop_bytes = batch_list_fill::plain_loop();
    assert_eq!(loop_bytes.len(), batch_list_fill::WRITTEN);
    assert_eq!(
        &loop_bytes[..batch_list_fill::PLAIN.len()],
        &batch_list_fill::PLAIN
    );
    assert!(
        loop_bytes[batch_list_fill::PLAIN.len()..]
            .iter()
            .all(|&b| b == 0xCC)
    );
    // Both exit branches (`je the end` at 27..29, `jmp the end` at 43..45)
    // must land at offset `LOOP_LEN + 4 = 88` from the start of the loop.
    let end = batch_list_fill::LOOP_LEN + batch_list_fill::WAY_OUT.len();
    assert_eq!(29 + loop_bytes[28] as usize, end);
    assert_eq!(45 + loop_bytes[44] as usize, end);
}

#[test]
fn first_list_moves_wanted_entry_to_front_preserving_order() {
    use first_list::{Batch, Step, step};
    let mut ring = [0usize; 8];
    // Queue starts after `read = 6` -> slot 7, 0, 1, 2.
    ring[7] = 10;
    ring[0] = 20;
    ring[1] = 0x4E;
    ring[2] = 30;
    let mut batch = Batch::NEW;
    let s = step(&mut ring, 6, 4, &mut batch, 0x4E, |e| e as u32, || true).unwrap();
    assert_eq!(s, Step::First(2));
    assert_eq!([ring[7], ring[0], ring[1], ring[2]], [0x4E, 10, 20, 30]);
    assert!(batch.open && batch.found);

    // Second take sees no duplicate.
    let s2 = step(&mut ring, 7, 3, &mut batch, 0x4E, |e| e as u32, || true).unwrap();
    assert_eq!(s2, Step::Nothing);

    // Empty sentinel resets batch.
    ring[0] = 0;
    let s3 = step(&mut ring, 7, 1, &mut batch, 0x4E, |e| e as u32, || true).unwrap();
    assert_eq!(s3, Step::Nothing);
    assert_eq!(batch, Batch::NEW);
}

#[test]
fn first_list_rejects_bad_shape_and_duplicates() {
    use first_list::{Batch, step};
    let mut ring = [0usize; 4];
    let mut batch = Batch::NEW;
    assert!(step(&mut ring, 4, 1, &mut batch, 0x4E, |e| e as u32, || true).is_err());
    assert!(step(&mut ring, 0, 0, &mut batch, 0x4E, |e| e as u32, || true).is_err());
    ring[1] = 0x4E;
    ring[2] = 0x4E;
    assert!(step(&mut ring, 0, 2, &mut batch, 0x4E, |e| e as u32, || true).is_err());
}

#[test]
fn wide_clear_zero_state_machine() {
    let z = wide_clear::Zero::new();
    // First clear of texture 0x1000 is not skipped; now it holds zero.
    assert!(!z.clearing(0x1000));
    // With 0 effects and no draws, pass finishes with target still zero.
    assert!(z.still(false));
    // Next pass begins with 0 effects and no draws -> clear skipped.
    assert_eq!(z.begins(false, 0), 0);
    assert!(z.clearing(0x1000));
    // If a draw occurred, target is no longer known zero.
    assert!(!z.still(true));
    assert_eq!(z.begins(true, 0), 0);
    assert!(!z.clearing(0x1000));
    // Recreating target forgets its content.
    z.forget();
    assert!(!z.clearing(0x1000));
}

#[test]
fn every_enginehook_cpu_site_matches_retail_title() {
    let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
        return;
    };
    let image = load_mapped(&path);
    let base = image.as_ptr() as usize;
    let size = image.len();

    use crate::peng_cpu::patch::{check_blake3, check_bytes};
    // SAFETY: `image` is a valid heap buffer of `size` bytes.
    unsafe {
        // recorder_priority
        check_bytes(
            base,
            size,
            recorder_priority::RECORDER_RVA,
            &recorder_priority::RECORDER_BYTES,
        )
        .expect("recorder_priority recorder");
        check_bytes(
            base,
            size,
            recorder_priority::RENDER_RVA,
            &recorder_priority::RENDER_BYTES,
        )
        .expect("recorder_priority render");
        assert_eq!(
            call_target(
                recorder_priority::RECORDER_RVA,
                &recorder_priority::RECORDER_BYTES
            ),
            Some(recorder_priority::RECORDER_TARGET_RVA)
        );
        assert_eq!(
            call_target(
                recorder_priority::RENDER_RVA,
                &recorder_priority::RENDER_BYTES
            ),
            Some(recorder_priority::RENDER_TARGET_RVA)
        );

        // first_list
        check_bytes(
            base,
            size,
            first_list::SET_UP_RVA,
            &first_list::SET_UP_BYTES,
        )
        .expect("first_list set_up");
        check_bytes(
            base,
            size,
            first_list::INPUTS_RVA,
            &first_list::INPUTS_BYTES,
        )
        .expect("first_list inputs");
        check_bytes(base, size, first_list::TAKE_RVA, &first_list::TAKE_BYTES)
            .expect("first_list take");
        check_bytes(
            base,
            size,
            first_list::BODY_RVA,
            &first_list::BODY_BYTES_FULL,
        )
        .expect("first_list body");
        check_bytes(base, size, first_list::WRAP_RVA, &first_list::WRAP_BYTES)
            .expect("first_list wrap");
        assert_eq!(
            call_target(first_list::TAKE_RVA, &first_list::TAKE_BYTES),
            Some(first_list::TAKE_TARGET_RVA)
        );

        // batch_list_fill
        check_bytes(
            base,
            size,
            batch_list_fill::SET_UP_RVA,
            &batch_list_fill::SET_UP_BYTES,
        )
        .expect("batch_list_fill set_up");
        check_blake3(
            base,
            size,
            batch_list_fill::SET_UP_RVA,
            batch_list_fill::SET_UP_RVA + batch_list_fill::SET_UP_BYTES.len(),
            batch_list_fill::SET_UP_BLAKE3,
        )
        .expect("batch_list_fill set_up blake3");
        check_bytes(
            base,
            size,
            batch_list_fill::LOOP_RVA,
            &batch_list_fill::LOOP_BYTES,
        )
        .expect("batch_list_fill loop");
        check_blake3(
            base,
            size,
            batch_list_fill::LOOP_RVA,
            batch_list_fill::LOOP_RVA + batch_list_fill::LOOP_BYTES.len(),
            batch_list_fill::LOOP_BLAKE3,
        )
        .expect("batch_list_fill loop blake3");
        check_bytes(
            base,
            size,
            batch_list_fill::LOOP_END_RVA,
            &batch_list_fill::LOOP_END_BYTES,
        )
        .expect("batch_list_fill loop_end");
        check_blake3(
            base,
            size,
            batch_list_fill::LOOP_END_RVA,
            batch_list_fill::LOOP_END_RVA + batch_list_fill::LOOP_END_BYTES.len(),
            batch_list_fill::LOOP_END_BLAKE3,
        )
        .expect("batch_list_fill loop_end blake3");

        // wide_clear
        check_bytes(base, size, wide_clear::BEGIN_RVA, &wide_clear::BEGIN_BYTES)
            .expect("wide_clear begin");
        check_bytes(base, size, wide_clear::CLEAR_RVA, &wide_clear::CLEAR_BYTES)
            .expect("wide_clear clear");
        check_bytes(base, size, wide_clear::MAKE_RVA, &wide_clear::MAKE_BYTES)
            .expect("wide_clear make");
        check_bytes(base, size, wide_clear::READ_RVA, &wide_clear::READ_BYTES)
            .expect("wide_clear read");
        check_bytes(
            base,
            size,
            wide_clear::ENTRIES_RVA,
            &wide_clear::ENTRIES_BYTES,
        )
        .expect("wide_clear entries");
        check_bytes(
            base,
            size,
            wide_clear::DRAWN_MAIN_RVA,
            &wide_clear::DRAWN_MAIN_BYTES,
        )
        .expect("wide_clear drawn_main");
        check_bytes(
            base,
            size,
            wide_clear::DRAWN_OTHER_RVA,
            &wide_clear::DRAWN_OTHER_BYTES,
        )
        .expect("wide_clear drawn_other");
        assert_eq!(
            wide_clear::global_target(wide_clear::ENTRIES_RVA, &wide_clear::ENTRIES_BYTES),
            Some(wide_clear::ENTRIES_GLOBAL_RVA)
        );
        assert_eq!(
            wide_clear::global_target(wide_clear::DRAWN_MAIN_RVA, &wide_clear::DRAWN_MAIN_BYTES),
            Some(wide_clear::DRAWN_MAIN_GLOBAL_RVA)
        );
        assert_eq!(
            wide_clear::global_target(wide_clear::DRAWN_OTHER_RVA, &wide_clear::DRAWN_OTHER_BYTES),
            Some(wide_clear::DRAWN_OTHER_GLOBAL_RVA)
        );

        // rt_gather (all 20 site rows + BLAKE3 + shape)
        rt_gather::sites::verify_all(base, size).expect("rt_gather sites");

        // sound_commands (all 19 site rows + BLAKE3 + call/RIP targets)
        sound_commands::verify_all(base, size).expect("sound_commands sites");

        // file_handles (prerequisite for job_workers: both calls + BLAKE3 + lea rcx + mov edx)
        file_handles::verify(base, size).expect("file_handles sites");

        // job_workers (.rdata row + BLAKE3 + lea rdx reader)
        job_workers::verify(base, size).expect("job_workers row and reader");
    }
}

#[test]
fn file_handles_take_give_roundtrip_and_guards() {
    let shape = file_handles::Shape {
        list: 0x1000,
        size: 64,
    };
    let block = file_handles::take_inner(shape, 0x1000, 64).expect("take");
    assert!(!block.is_null());
    assert_eq!(block.addr() % 16, 0);
    assert!(file_handles::take_inner(shape, 0x2000, 64).is_err());
    assert!(file_handles::take_inner(shape, 0x1000, 32).is_err());
    // SAFETY: `block` was just allocated by `take_inner` with `shape`.
    unsafe {
        assert!(file_handles::give_inner(shape, 0x2000, block).is_err());
        assert!(file_handles::give_inner(shape, 0x1000, std::ptr::null_mut()).is_err());
        file_handles::give_inner(shape, 0x1000, block).expect("give");
    }
    assert_eq!(
        file_handles::lea_target(0x1000, &[0x48, 0x8D, 0x0D, 0x09, 0x00, 0x00, 0x00]),
        Some(0x1010)
    );
    assert_eq!(
        file_handles::mov_edx(&[0xBA, 0x30, 0x00, 0x01, 0x00]),
        Some(0x10030)
    );
    assert_eq!(file_handles::mov_edx(&[0xB9, 0x30, 0x00, 0x01, 0x00]), None);
}

#[test]
fn job_workers_count_and_lea_target() {
    assert_eq!(job_workers::worker_count(1, 5, 8), 5);
    assert_eq!(job_workers::worker_count(7, 5, 8), 5);
    assert_eq!(job_workers::worker_count(8, 5, 8), 5);
    assert_eq!(job_workers::worker_count(12, 5, 8), 5);
    assert_eq!(job_workers::worker_count(14, 5, 8), 6);
    assert_eq!(job_workers::worker_count(16, 5, 8), 8);
    assert_eq!(job_workers::worker_count(32, 5, 8), 8);
    assert_eq!(
        job_workers::lea_target(0x1000, &[0x48, 0x8D, 0x15, 0x09, 0x00, 0x00, 0x00]),
        Some(0x1010)
    );
    assert_eq!(
        job_workers::lea_target(0x1000, &[0x48, 0x8B, 0x15, 0x00, 0x00, 0x00, 0x00]),
        None
    );
    assert_eq!(job_workers::lea_target(0x1000, &[0x48, 0x8D, 0x15]), None);
}

#[test]
fn sound_commands_ring_layout_and_collect_stub() {
    assert_eq!(sound_commands::ring::TITLE_BYTES, 0xD8);
    assert_eq!(sound_commands::ring::BYTES, 0x1B0);
    assert_eq!(sound_commands::ring::RING, [0, 1, 6, 7]);
    let stub = sound_commands::collect_stub(
        0x1122_3344_5566_7788,
        0x99AA_BBCC_DDEE_FF00,
        0x0102_0304_0506_0708,
        0x090A_0B0C_0D0E_0F10,
    );
    assert_eq!(stub.len(), 67);
    assert_eq!(&stub[0..3], &[0x49, 0x8B, 0x06]);
    assert_eq!(&stub[16..18], &[0x74, 0x10]);
    // je target lands at offset 34 (`mov rcx, rsi`).
    assert_eq!(&stub[34..37], &[0x48, 0x89, 0xF1]);
    assert_eq!(&stub[53..59], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
}

#[test]
fn rt_gather_site_table_shape_and_lanes_fit_avx2() {
    rt_gather::sites::verify_shape(&rt_gather::sites::SITES).expect("rt_gather shape");
    assert!(
        rt_gather::core::lanes::fits(),
        "expected AVX2+FMA or AVX-512 lane form on x86_64 host"
    );
}
