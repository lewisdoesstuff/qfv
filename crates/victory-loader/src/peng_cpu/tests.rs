//! Unit tests + `VICTORY_TITLE_EXE` retail `1.0.2.1` byte/digest verification
//! for every `peng_cpu` patch.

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
fn rel_jump_and_call_encode_displacements() {
    let j = patch::rel_jump(0x1000, 0x1010).unwrap();
    assert_eq!(j, [0xe9, 0x0b, 0x00, 0x00, 0x00]);
    let c = patch::rel_call(0x1010, 0x1000).unwrap();
    assert_eq!(c, [0xe8, 0xeb, 0xff, 0xff, 0xff]);
    assert!(patch::rel_jump(0, 1usize << 33).is_err());
}

#[test]
fn every_peng_cpu_site_matches_retail_title() {
    let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
        return;
    };
    let image = load_mapped(&path);
    let base = image.as_ptr() as usize;
    let size = image.len();

    // SAFETY: `image` is a valid heap buffer of `size` bytes.
    unsafe {
        // stream
        patch::check_bytes(
            base,
            size,
            stream::STREAM_BIT_RVA,
            &stream::STREAM_BIT_ORIGINAL,
        )
        .expect("stream_bit original");
        patch::check_blake3(
            base,
            size,
            stream::STREAM_BIT_RVA,
            stream::STREAM_BIT_RVA + stream::STREAM_BIT_ORIGINAL.len(),
            stream::STREAM_BIT_BLAKE3,
        )
        .expect("stream_bit blake3");
        patch::check_bytes(base, size, stream::TUPDATE_RVA, &stream::TUPDATE_BODY)
            .expect("tupdate original");
        patch::check_blake3(
            base,
            size,
            stream::TUPDATE_RVA,
            stream::TUPDATE_RVA + stream::TUPDATE_BODY.len(),
            stream::TUPDATE_BLAKE3,
        )
        .expect("tupdate blake3");

        // workers
        patch::check_bytes(
            base,
            size,
            workers::BEFORE_SLEEP_RVA,
            &workers::BEFORE_SLEEP_BYTES,
        )
        .expect("workers BEFORE_SLEEP");

        // jobs
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            patch::check_bytes(
                base,
                size,
                jobs::SPHERE_SELECT_RVA,
                &jobs::SPHERE_SELECT_ENTRY,
            )
            .expect("jobs sphere_select");
            patch::check_bytes(
                base,
                size,
                jobs::RECYCLE_BUCKETS_RVA,
                &jobs::RECYCLE_BUCKETS_ENTRY,
            )
            .expect("jobs recycle_buckets");

            // deps
            patch::check_bytes(
                base,
                size,
                dependencies::RELEASE_DEPS_RVA,
                &dependencies::RELEASE_DEPS_ENTRY,
            )
            .expect("deps release_dependencies");
            patch::check_blake3(
                base,
                size,
                dependencies::ADD_DEPS_START,
                dependencies::ADD_DEPS_END,
                dependencies::ADD_DEPS_BLAKE3,
            )
            .expect("deps add_dependencies blake3");
            patch::check_blake3(
                base,
                size,
                dependencies::COMBINE_DEPS_START,
                dependencies::COMBINE_DEPS_END,
                dependencies::COMBINE_DEPS_BLAKE3,
            )
            .expect("deps combine_dependencies blake3");

            // visibility
            patch::check_blake3(
                base,
                size,
                visibility::VIS_BODY_START,
                visibility::VIS_BODY_END,
                visibility::VIS_BODY_BLAKE3,
            )
            .expect("visibility body blake3");

            // simulation
            for &(start, end, digest, name) in simulation::SIM_DIGESTS {
                patch::check_blake3(base, size, start, end, digest)
                    .unwrap_or_else(|e| panic!("sim {name}: {e}"));
            }
            patch::check_bytes(base, size, 0x267_7814, &[0xe8, 0x87, 0x31, 0x87, 0x02])
                .expect("sim call 1");
            patch::check_bytes(base, size, 0x267_7864, &[0xe8, 0x37, 0x31, 0x87, 0x02])
                .expect("sim call 2");
            patch::check_bytes(base, size, 0x111_03d, &[0xe8, 0x7e, 0x16, 0xc9, 0x04])
                .expect("sim links call");
            patch::check_bytes(base, size, 0x21c_3a9a, &[0xe8, 0xf1, 0x2a, 0xac, 0xff])
                .expect("sim ranges call");

            // job_wakes
            patch::check_bytes(
                base,
                size,
                job_wakes::WAKE_FOR_RVA,
                &job_wakes::WAKE_FOR_BYTES,
            )
            .expect("job_wakes wake_for");
            patch::check_bytes(base, size, job_wakes::TAKE_RVA, &job_wakes::TAKE_BYTES)
                .expect("job_wakes take");

            // entity_prefetch
            patch::check_bytes(
                base,
                size,
                entity_prefetch::LOOP_RVA,
                &entity_prefetch::LOOP_BYTES,
            )
            .expect("entity_prefetch loop");
            patch::check_bytes(
                base,
                size,
                entity_prefetch::FILTER_RVA,
                &entity_prefetch::FILTER_BYTES,
            )
            .expect("entity_prefetch filter");
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn entity_prefetch_trampoline_branch_targets_match() {
    let p = &entity_prefetch::TRAMPOLINE_PREFIX;
    // jbe rel8 at 14..16 must jump to end of prefix (38).
    assert_eq!(p[14], 0x76);
    assert_eq!(16 + p[15] as usize, p.len());
    // jz rel8 at 25..27 must jump to pop rcx at 37.
    assert_eq!(p[25], 0x74);
    assert_eq!(27 + p[26] as usize, 37);
    assert_eq!(p[37], 0x59);
    // REX.W | REX.X prefix for `[rax + r13*8 + 0x20]`.
    assert_eq!(p[17], 0x4A);
}
