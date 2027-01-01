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
fn enabled_switches_default_on_and_disable_individually() {
    let all_on = Enabled::from_lookup(|_| None).unwrap();
    assert!(all_on.key_scan);
    assert!(all_on.wc_bar_copy);
    assert!(all_on.dot_search);
    assert!(all_on.biquad_iir);
    assert!(all_on.audio_iir);
    assert!(all_on.rt_prefetch);
    assert!(all_on.refresh_prefetch);
    assert!(all_on.zero_scan);
    assert!(all_on.tls_hoist);
    assert!(all_on.shrink_wrap_leaf);
    assert!(all_on.entry_prefetch);
    assert!(all_on.dead_shift_hoist);
    assert!(all_on.sse_loop_avx2);
    assert!(all_on.bone_prefetch);
    assert!(all_on.dsp_vm_avx2);
    assert!(all_on.draw_slot_prefetch);
    assert!(all_on.bump_batch);
    assert!(all_on.occ_loop_hoist);
    assert!(all_on.skel_tls_hoist);
    assert!(all_on.vis_lock_or);

    for (var, check) in [
        (
            "VICTORY_PENG_DOT_SEARCH",
            (|e: &Enabled| !e.dot_search && e.biquad_iir) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_BIQUAD_IIR",
            (|e: &Enabled| !e.biquad_iir && e.audio_iir) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_AUDIO_IIR",
            (|e: &Enabled| !e.audio_iir && e.rt_prefetch) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_RT_PREFETCH",
            (|e: &Enabled| !e.rt_prefetch && e.refresh_prefetch) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_REFRESH_PREFETCH",
            (|e: &Enabled| !e.refresh_prefetch && e.zero_scan) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_ZERO_SCAN",
            (|e: &Enabled| !e.zero_scan && e.tls_hoist) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_TLS_HOIST",
            (|e: &Enabled| !e.tls_hoist && e.shrink_wrap_leaf) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_SHRINK_WRAP_LEAF",
            (|e: &Enabled| !e.shrink_wrap_leaf && e.entry_prefetch) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_ENTRY_PREFETCH",
            (|e: &Enabled| !e.entry_prefetch && e.dead_shift_hoist) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_DEAD_SHIFT_HOIST",
            (|e: &Enabled| !e.dead_shift_hoist && e.sse_loop_avx2) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_SSE_LOOP_AVX2",
            (|e: &Enabled| !e.sse_loop_avx2 && e.bone_prefetch) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_BONE_PREFETCH",
            (|e: &Enabled| !e.bone_prefetch && e.dsp_vm_avx2) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_DSP_VM_AVX2",
            (|e: &Enabled| !e.dsp_vm_avx2 && e.draw_slot_prefetch) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_DRAW_SLOT_PREFETCH",
            (|e: &Enabled| !e.draw_slot_prefetch && e.zero_scan) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_BUMP_BATCH",
            (|e: &Enabled| !e.bump_batch && e.occ_loop_hoist) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_OCC_LOOP_HOIST",
            (|e: &Enabled| !e.occ_loop_hoist && e.skel_tls_hoist) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_SKEL_TLS_HOIST",
            (|e: &Enabled| !e.skel_tls_hoist && e.vis_lock_or) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_VIS_LOCK_OR",
            (|e: &Enabled| !e.vis_lock_or && e.bump_batch) as fn(&Enabled) -> bool,
        ),
    ] {
        let e = Enabled::from_lookup(|k| (k == var).then(|| "0".into())).unwrap();
        assert!(check(&e), "env var {var}=0 did not isolate its flag");
    }
    assert!(all_on.list_prefetch);
    assert!(all_on.stream);

    assert!(Enabled::from_lookup(|k| (k == "VICTORY_PENG_CPU").then(|| "0".into())).is_none());

    let no_key_scan =
        Enabled::from_lookup(|k| (k == "VICTORY_PENG_KEY_SCAN").then(|| "0".into())).unwrap();
    assert!(!no_key_scan.key_scan);
    assert!(no_key_scan.wc_bar_copy);

    let no_wc_bar_copy =
        Enabled::from_lookup(|k| (k == "VICTORY_PENG_WC_BAR_COPY").then(|| "off".into())).unwrap();
    assert!(no_wc_bar_copy.key_scan);
    assert!(!no_wc_bar_copy.wc_bar_copy);

    let empty_stays_default =
        Enabled::from_lookup(|k| (k == "VICTORY_PENG_KEY_SCAN").then(|| "  ".into())).unwrap();
    assert!(empty_stays_default.key_scan);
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
        rage9_draw_hooks::verify(base, size).expect("RAGE9 emitters");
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

            // hot_entity_prefetch (0x4f2aca9 / hot PC 0x4f2acfb)
            patch::check_bytes(
                base,
                size,
                hot_entity_prefetch::CTX_RVA,
                &hot_entity_prefetch::CTX_BYTES,
            )
            .expect("hot_entity_prefetch ctx");
            patch::check_bytes(
                base,
                size,
                hot_entity_prefetch::SITE_RVA,
                &hot_entity_prefetch::SITE_BYTES,
            )
            .expect("hot_entity_prefetch site");

            // comp_find (0x50705d0 / hot PC 0x50705ff)
            patch::check_bytes(base, size, comp_find::FN_RVA, &comp_find::FN_BYTES)
                .expect("comp_find fn");

            // aabb_prefetch (0x5383480 / hot PC 0x53834ec)
            patch::check_bytes(
                base,
                size,
                aabb_prefetch::LOOP_RVA,
                &aabb_prefetch::CTX_BYTES,
            )
            .expect("aabb_prefetch ctx");

            // dead_ymm_prefetch (0x0075809 / hot PC 0x0075813)
            patch::check_bytes(
                base,
                size,
                dead_ymm_prefetch::LOOP_RVA,
                &dead_ymm_prefetch::LOOP_BYTES,
            )
            .expect("dead_ymm_prefetch loop");
            patch::check_bytes(
                base,
                size,
                dead_ymm_prefetch::CALL_RVA,
                &dead_ymm_prefetch::CALL_BYTES,
            )
            .expect("dead_ymm_prefetch overwrite call");

            // getdef_inline (0x4da2450 / hot PC 0x4da245c)
            patch::check_bytes(base, size, getdef_inline::FN_RVA, &getdef_inline::FN_BYTES)
                .expect("getdef_inline wrapper");
            patch::check_bytes(
                base,
                size,
                getdef_inline::CALLEE_RVA,
                &getdef_inline::CALLEE_BYTES,
            )
            .expect("getdef_inline callee");

            // hash_lookup (0x0047dc0 / hot PC 0x0047de9)
            patch::check_bytes(base, size, hash_lookup::FN_RVA, &hash_lookup::FN_BYTES)
                .expect("hash_lookup fn");

            // branchless_dist (0x4e9a65a / hot PC 0x4e9a636)
            patch::check_bytes(
                base,
                size,
                branchless_dist::SITE_RVA,
                &branchless_dist::SITE_BYTES,
            )
            .expect("branchless_dist site");
            patch::check_bytes(
                base,
                size,
                branchless_dist::ABS_MASK_RVA,
                &branchless_dist::ABS_MASK_BYTES,
            )
            .expect("branchless_dist abs mask");

            // bsearch_prefetch (0x01cfe60 / hot PC 0x01cfe95)
            patch::check_bytes(
                base,
                size,
                bsearch_prefetch::FN_RVA,
                &bsearch_prefetch::FN_BYTES,
            )
            .expect("bsearch_prefetch fn");

            // list_prefetch (0x0111086, 0x0111223, 0x01112a0 / hot PC 0x0111226)
            patch::check_bytes(
                base,
                size,
                list_prefetch::SITE1_RVA,
                &list_prefetch::SITE1_BYTES,
            )
            .expect("list_prefetch site1");
            patch::check_bytes(
                base,
                size,
                list_prefetch::SITE2_RVA,
                &list_prefetch::SITE2_BYTES,
            )
            .expect("list_prefetch site2");
            patch::check_bytes(
                base,
                size,
                list_prefetch::SITE3_RVA,
                &list_prefetch::SITE3_BYTES,
            )
            .expect("list_prefetch site3");

            // key_scan (0x4f42240..0x4f4227e)
            patch::check_bytes(base, size, key_scan::FN_RVA, &key_scan::FN_BYTES)
                .expect("key_scan fn");

            // wc_bar_copy (5 PCIe-BAR WC readback memcpy call sites)
            for site in wc_bar_copy::SITES {
                patch::check_bytes(base, size, site.ctx_rva, site.ctx_bytes)
                    .unwrap_or_else(|e| panic!("wc_bar_copy {}: {e}", site.name));
            }

            // Wave C title-binary CPU patches (BLAKE3 + entry/site byte verification)
            patch::check_blake3(
                base,
                size,
                dot_search::FN_START,
                dot_search::FN_END,
                dot_search::FN_BLAKE3,
            )
            .expect("dot_search blake3");
            patch::check_bytes(base, size, dot_search::FN_START, &dot_search::FN_ENTRY)
                .expect("dot_search entry");

            patch::check_blake3(
                base,
                size,
                biquad_iir::FN_START,
                biquad_iir::FN_END,
                biquad_iir::FN_BLAKE3,
            )
            .expect("biquad_iir blake3");
            patch::check_bytes(base, size, biquad_iir::FN_START, &biquad_iir::FN_ENTRY)
                .expect("biquad_iir entry");

            patch::check_blake3(
                base,
                size,
                audio_iir::FN_START,
                audio_iir::FN_END,
                audio_iir::FN_BLAKE3,
            )
            .expect("audio_iir fn blake3");
            patch::check_blake3(
                base,
                size,
                audio_iir::LOOP_RVA,
                audio_iir::RESUME_RVA,
                audio_iir::LOOP_BLAKE3,
            )
            .expect("audio_iir loop blake3");
            patch::check_bytes(base, size, audio_iir::LOOP_RVA, &audio_iir::LOOP_ENTRY)
                .expect("audio_iir loop entry");

            patch::check_blake3(
                base,
                size,
                rt_prefetch::RT_FN_START,
                rt_prefetch::RT_FN_END,
                rt_prefetch::RT_FN_BLAKE3,
            )
            .expect("rt_prefetch fn blake3");
            patch::check_bytes(
                base,
                size,
                rt_prefetch::RT_SITE_RVA,
                &rt_prefetch::RT_SITE_BYTES,
            )
            .expect("rt_prefetch site");
            patch::check_bytes(
                base,
                size,
                rt_prefetch::RT_CHECK_RVA,
                &rt_prefetch::RT_CHECK_BYTES,
            )
            .expect("rt_prefetch check");

            patch::check_blake3(
                base,
                size,
                rt_prefetch::RS_FN_START,
                rt_prefetch::RS_FN_END,
                rt_prefetch::RS_FN_BLAKE3,
            )
            .expect("refresh_prefetch fn blake3");
            patch::check_bytes(
                base,
                size,
                rt_prefetch::RS_ENTRY_RVA,
                &rt_prefetch::RS_ENTRY_BYTES,
            )
            .expect("refresh_prefetch entry");
            patch::check_bytes(
                base,
                size,
                rt_prefetch::RS_CALL_RVA,
                &rt_prefetch::RS_CALL_BYTES,
            )
            .expect("refresh_prefetch call");

            // Wave D: 5RT Pack
            patch::check_bytes(base, size, zero_scan::FN_START, &zero_scan::FN_ENTRY)
                .expect("zero_scan entry");
            patch::check_bytes(
                base,
                size,
                zero_scan::SCAN_MID_RVA,
                &zero_scan::SCAN_MID_BYTES,
            )
            .expect("zero_scan mid");
            patch::check_bytes(
                base,
                size,
                zero_scan::SCAN_END_RVA,
                &zero_scan::SCAN_END_BYTES,
            )
            .expect("zero_scan end");

            patch::check_bytes(base, size, tls_hoist::FN_START, &tls_hoist::FN_ENTRY)
                .expect("tls_hoist entry");
            patch::check_bytes(
                base,
                size,
                tls_hoist::HELPER_A0_TAIL_RVA,
                &tls_hoist::HELPER_A0_TAIL_BYTES,
            )
            .expect("tls_hoist helper a0 tail");
            patch::check_bytes(
                base,
                size,
                tls_hoist::HELPER_C0_TAIL_RVA,
                &tls_hoist::HELPER_C0_TAIL_BYTES,
            )
            .expect("tls_hoist helper c0 tail");
            patch::check_bytes(
                base,
                size,
                tls_hoist::HELPER_E0_TAIL_RVA,
                &tls_hoist::HELPER_E0_TAIL_BYTES,
            )
            .expect("tls_hoist helper e0 tail");
            patch::check_bytes(base, size, tls_hoist::TAIL_RVA, &tls_hoist::TAIL_BYTES)
                .expect("tls_hoist tail");

            patch::check_bytes(
                base,
                size,
                shrink_wrap_leaf::FN_START,
                &shrink_wrap_leaf::PROLOGUE_ORIGINAL,
            )
            .expect("shrink_wrap_leaf prologue");
            patch::check_bytes(
                base,
                size,
                shrink_wrap_leaf::EPILOGUE_RVA,
                &shrink_wrap_leaf::EPILOGUE_ORIGINAL,
            )
            .expect("shrink_wrap_leaf epilogue");

            patch::check_bytes(
                base,
                size,
                entry_prefetch::SITE_RVA,
                &entry_prefetch::SITE_BYTES,
            )
            .expect("entry_prefetch site");
            patch::check_bytes(
                base,
                size,
                entry_prefetch::NEXT_RVA,
                &entry_prefetch::NEXT_BYTES,
            )
            .expect("entry_prefetch next");

            // Wave D: Compute Pack
            patch::check_bytes(
                base,
                size,
                dead_shift_hoist::INIT_ZERO_RVA,
                &dead_shift_hoist::INIT_ZERO_BYTES,
            )
            .expect("dead_shift_hoist init zero");
            patch::check_bytes(
                base,
                size,
                dead_shift_hoist::PATCH_RVA,
                &dead_shift_hoist::PATCH_ORIGINAL,
            )
            .expect("dead_shift_hoist site");

            patch::check_bytes(
                base,
                size,
                sse_loop_avx2::LOOP_START_RVA,
                &sse_loop_avx2::LOOP_ENTRY_BYTES,
            )
            .expect("sse_loop_avx2 entry");
            patch::check_bytes(
                base,
                size,
                sse_loop_avx2::LOOP_TAIL_RVA,
                &sse_loop_avx2::LOOP_TAIL_BYTES,
            )
            .expect("sse_loop_avx2 tail");

            patch::check_bytes(
                base,
                size,
                bone_prefetch::PATCH_RVA,
                &bone_prefetch::PATCH_ORIGINAL,
            )
            .expect("bone_prefetch site");

            // Wave F6: Audio DSP VM AVX2 + 5RT draw slot prefetch
            patch::check_bytes(base, size, dsp_vm_avx2::MUL_RVA, &dsp_vm_avx2::MUL_ORIGINAL)
                .expect("dsp_vm_avx2 mul");
            patch::check_bytes(base, size, dsp_vm_avx2::ADD_RVA, &dsp_vm_avx2::ADD_ORIGINAL)
                .expect("dsp_vm_avx2 add");
            patch::check_bytes(base, size, dsp_vm_avx2::SUB_RVA, &dsp_vm_avx2::SUB_ORIGINAL)
                .expect("dsp_vm_avx2 sub");

            patch::check_bytes(
                base,
                size,
                draw_slot_prefetch::S1_RVA,
                &draw_slot_prefetch::S1_BYTES,
            )
            .expect("draw_slot_prefetch s1");
            patch::check_bytes(
                base,
                size,
                draw_slot_prefetch::S2_RVA,
                &draw_slot_prefetch::S2_BYTES,
            )
            .expect("draw_slot_prefetch s2");
            patch::check_bytes(
                base,
                size,
                draw_slot_prefetch::S3_RVA,
                &draw_slot_prefetch::S3_BYTES,
            )
            .expect("draw_slot_prefetch s3");

            // Wave I: shrink-wrapped XMM early-out + 5RT r9==0 early-out
            patch::check_bytes(
                base,
                size,
                shrink_wrap_xmm::FN_START,
                &shrink_wrap_xmm::PROLOGUE_ORIGINAL,
            )
            .expect("shrink_wrap_xmm prologue");
            patch::check_bytes(
                base,
                size,
                shrink_wrap_xmm::CHECK_RVA,
                &shrink_wrap_xmm::CHECK_ORIGINAL,
            )
            .expect("shrink_wrap_xmm check");
            patch::check_bytes(
                base,
                size,
                early_out_r9::FN_START,
                &early_out_r9::ENTRY_ORIGINAL,
            )
            .expect("early_out_r9 entry");

            // Wave J: batch bump allocator + occlusion prefetch + skeletal TLS hoist + vis lock-or
            patch::check_bytes(
                base,
                size,
                bump_batch::BATCH1_RVA,
                &bump_batch::BATCH1_ENTRY,
            )
            .expect("bump_batch batch1 entry");
            patch::check_bytes(base, size, 0x04F2_C0B4, &bump_batch::BATCH1_TAIL)
                .expect("bump_batch batch1 tail");
            patch::check_bytes(
                base,
                size,
                bump_batch::BATCH2_RVA,
                &bump_batch::BATCH2_ENTRY,
            )
            .expect("bump_batch batch2 entry");
            patch::check_bytes(base, size, 0x04F2_C7BB, &bump_batch::BATCH2_TAIL)
                .expect("bump_batch batch2 tail");
            patch::check_bytes(
                base,
                size,
                occ_loop_hoist::LOOP_START,
                &occ_loop_hoist::LOOP_ORIGINAL,
            )
            .expect("occ_loop_hoist loop");
            patch::check_bytes(
                base,
                size,
                skel_tls_hoist::FN_START,
                &skel_tls_hoist::SKEL_NODE_ENTRY,
            )
            .expect("skel_tls_hoist entry");
            patch::check_bytes(base, size, 0x0395_D676, &skel_tls_hoist::SKEL_NODE_MID)
                .expect("skel_tls_hoist mid");
            patch::check_bytes(base, size, 0x0395_D74B, &skel_tls_hoist::SKEL_NODE_TAIL)
                .expect("skel_tls_hoist tail");
            patch::check_bytes(
                base,
                size,
                skel_tls_hoist::CHILD_LOOP_RVA,
                &skel_tls_hoist::CHILD_LOOP_BYTES,
            )
            .expect("skel_tls_hoist child loop");
            patch::check_bytes(
                base,
                size,
                vis_lock_or::R11_INIT_RVA,
                &vis_lock_or::R11_INIT_BYTES,
            )
            .expect("vis_lock_or r11 init");
            patch::check_bytes(base, size, vis_lock_or::SITE_RVA, &vis_lock_or::SITE_BYTES)
                .expect("vis_lock_or site");
            patch::check_bytes(
                base,
                size,
                shrink_wrap_sphere_grid::SITE_RVA,
                &shrink_wrap_sphere_grid::SITE_BYTES,
            )
            .expect("shrink_wrap_sphere_grid site");
            patch::check_bytes(
                base,
                size,
                shrink_wrap_sphere_grid::CHECK_RVA,
                &shrink_wrap_sphere_grid::CHECK_BYTES,
            )
            .expect("shrink_wrap_sphere_grid check");
            patch::check_bytes(
                base,
                size,
                shrink_wrap_sphere_grid::EARLY_TARGET_RVA,
                &shrink_wrap_sphere_grid::EARLY_TARGET_BYTES,
            )
            .expect("shrink_wrap_sphere_grid early target");
            patch::check_bytes(
                base,
                size,
                entity_flag_early_out::SITE_RVA,
                &entity_flag_early_out::SITE_BYTES,
            )
            .expect("entity_flag_early_out site");
            patch::check_bytes(
                base,
                size,
                entity_flag_early_out::CHECK_RVA,
                &entity_flag_early_out::CHECK_BYTES,
            )
            .expect("entity_flag_early_out check");
            patch::check_bytes(
                base,
                size,
                entity_flag_early_out::EARLY_STORE_RVA,
                &entity_flag_early_out::EARLY_STORE_BYTES,
            )
            .expect("entity_flag_early_out early store");
            patch::check_bytes(
                base,
                size,
                frustum_stlf_fix::STORE_RVA,
                &frustum_stlf_fix::STORE_BYTES,
            )
            .expect("frustum_stlf_fix store");
            patch::check_bytes(
                base,
                size,
                frustum_stlf_fix::SITE_RVA,
                &frustum_stlf_fix::SITE_BYTES,
            )
            .expect("frustum_stlf_fix site");

            // Wave M title-binary CPU patches (5RT + Worker)
            patch::check_bytes(
                base,
                size,
                bone_prefetch::PARENT_PF_RVA,
                &bone_prefetch::PARENT_PF_ORIGINAL,
            )
            .expect("bone_prefetch parent pf");
            patch::check_bytes(
                base,
                size,
                bone_prefetch::STLF2_RVA,
                &bone_prefetch::STLF2_ORIGINAL,
            )
            .expect("bone_prefetch stlf2");
            patch::check_bytes(
                base,
                size,
                bone_prefetch::STLF2_GUARD_RVA,
                &bone_prefetch::STLF2_GUARD_ORIGINAL,
            )
            .expect("bone_prefetch stlf2 guard");
            patch::check_bytes(base, size, vhaddps_clamp::S1_RVA, &vhaddps_clamp::S1_BYTES)
                .expect("vhaddps_clamp s1");
            patch::check_bytes(base, size, vhaddps_clamp::S2_RVA, &vhaddps_clamp::S2_BYTES)
                .expect("vhaddps_clamp s2");
            patch::check_bytes(
                base,
                size,
                vhaddps_clamp::CLAMP_RVA,
                &vhaddps_clamp::CLAMP_BYTES,
            )
            .expect("vhaddps_clamp clamp");
            patch::check_bytes(base, size, vhaddps_clamp::S3_RVA, &vhaddps_clamp::S3_BYTES)
                .expect("vhaddps_clamp s3");
            patch::check_bytes(
                base,
                size,
                shrink_wrap_slot::FN_RVA,
                &shrink_wrap_slot::FN_ENTRY_BYTES,
            )
            .expect("shrink_wrap_slot entry");
            patch::check_bytes(
                base,
                size,
                bit_scan_tzcnt::SITE_RVA,
                &bit_scan_tzcnt::SITE_BYTES,
            )
            .expect("bit_scan_tzcnt site");
            patch::check_bytes(
                base,
                size,
                div_pow2_fast::CTX_RVA,
                &div_pow2_fast::CTX_BYTES,
            )
            .expect("div_pow2_fast ctx");
            patch::check_bytes(
                base,
                size,
                div_pow2_fast::SITE_RVA,
                &div_pow2_fast::SITE_BYTES,
            )
            .expect("div_pow2_fast site");
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn wave_m_switches_and_branch_targets_match() {
    let all_on = Enabled::from_lookup(|_| None).unwrap();
    assert!(all_on.vhaddps_clamp);
    assert!(all_on.shrink_wrap_slot);
    assert!(all_on.bit_scan_tzcnt && all_on.rage9_draw_hooks);
    assert!(all_on.div_pow2_fast);

    for (var, check) in [
        (
            "VICTORY_PENG_VHADDPS_CLAMP",
            (|e: &Enabled| !e.vhaddps_clamp && e.shrink_wrap_slot) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_SHRINK_WRAP_SLOT",
            (|e: &Enabled| !e.shrink_wrap_slot && e.bit_scan_tzcnt) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_BIT_SCAN_TZCNT",
            (|e: &Enabled| !e.bit_scan_tzcnt && e.div_pow2_fast) as fn(&Enabled) -> bool,
        ),
        (
            "VICTORY_PENG_DIV_POW2_FAST",
            (|e: &Enabled| !e.div_pow2_fast && e.vhaddps_clamp) as fn(&Enabled) -> bool,
        ),
    ] {
        let e = Enabled::from_lookup(|k| (k == var).then(|| "0".to_string())).unwrap();
        assert!(check(&e), "{var}=0 did not isolate its switch");
    }

    // rt_prefetch extended RS_CALL_STUB_PREFIX double-deref null guards land at end (24).
    let rs = &rt_prefetch::RS_CALL_STUB_PREFIX;
    assert_eq!(rs[7], 0x74);
    assert_eq!(9 + rs[8] as usize, rs.len());
    assert_eq!(rs[18], 0x74);
    assert_eq!(20 + rs[19] as usize, rs.len());

    // rt_prefetch extended RT_STUB_PREFIX guards & jmp to .done (73).
    let rt = &rt_prefetch::RT_STUB_PREFIX;
    assert_eq!(rt[15], 0x74);
    assert_eq!(17 + rt[16] as usize, 23); // je .rdi_null
    assert_eq!(rt[21], 0xEB);
    assert_eq!(23 + rt[22] as usize, 73); // jmp .done
    assert_eq!(rt[36], 0x73);
    assert_eq!(38 + rt[37] as usize, 73); // jae .done
    assert_eq!(rt[45], 0x74);
    assert_eq!(47 + rt[46] as usize, 73); // je .done
    assert_eq!(rt[68], 0x74);
    assert_eq!(70 + rt[69] as usize, 73); // je .done
    assert_eq!(&rt[73..], &[0x42, 0x0F, 0xB7, 0x04, 0x60]);

    // bit_scan_tzcnt branch target checks inside 90B stub.
    let bs = &bit_scan_tzcnt::STUB_PREFIX;
    assert_eq!(21 + bs[20] as usize, 76); // je .zero
    assert_eq!(26 + bs[25] as usize, 90); // je .done
    assert_eq!(36 + bs[35] as usize, 90); // jae .done
    assert_eq!(51 + bs[50] as usize, 70); // jae .clear
    assert_eq!((70i32 + (bs[69] as i8) as i32) as usize, 21); // jmp .loop
    assert_eq!((76i32 + (bs[75] as i8) as i32) as usize, 21); // jmp .loop
    assert_eq!(84 + bs[83] as usize, 90); // je .done
    assert_eq!((90i32 + (bs[89] as i8) as i32) as usize, 41); // jmp .body

    // div_pow2_fast branch targets inside 34B stub.
    let dv = &div_pow2_fast::STUB_PREFIX;
    assert_eq!(5 + dv[4] as usize, 29); // je .slow
    assert_eq!(14 + dv[13] as usize, 29); // jne .slow
    assert_eq!(29 + dv[28] as usize, 34); // jmp .done
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn wave_l_peng_trampolines_branch_targets_and_parity() {
    // shrink_wrap_sphere_grid: jae rel8 at 9..11 lands on xor eax,eax; ret at 21 (0x15).
    let sw = &shrink_wrap_sphere_grid::STUB_TEMPLATE;
    assert_eq!(sw[9], 0x73);
    assert_eq!(11 + sw[10] as usize, 0x15);
    assert_eq!(&sw[0x15..], &[0x31, 0xC0, 0xC3]);

    // entity_flag_early_out: jne rel8 at 7..9 lands on mov [rcx+0x10], r8d; ret at 33 (0x21).
    let ef = &entity_flag_early_out::STUB_TEMPLATE;
    assert_eq!(ef[7], 0x75);
    assert_eq!(9 + ef[8] as usize, 0x21);
    assert_eq!(&ef[0x21..], &[0x44, 0x89, 0x41, 0x10, 0xC3]);

    // frustum_stlf_fix: exact 10-byte replacement (`vmovaps xmm10, xmm9` + 5B NOP).
    assert_eq!(
        frustum_stlf_fix::PATCH_BYTES.len(),
        frustum_stlf_fix::SITE_BYTES.len()
    );
    assert_eq!(
        &frustum_stlf_fix::PATCH_BYTES[..5],
        &[0xC4, 0x41, 0x78, 0x28, 0xD1]
    );

    // Execute early-out paths inside a VirtualAlloc PAGE_EXECUTE_READWRITE page.
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
        fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    let page = unsafe {
        VirtualAlloc(
            std::ptr::null_mut(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    };
    assert!(!page.is_null(), "VirtualAlloc failed");

    // 1. Test shrink_wrap_sphere_grid early-out for radius <= 0.0f.
    unsafe {
        std::ptr::copy_nonoverlapping(sw.as_ptr(), page, sw.len());
        let f: extern "system" fn(*const u8, *const f32) -> u32 = std::mem::transmute(page);
        let sphere_zero = [0.0f32, 0.0, 0.0, 0.0];
        let sphere_neg = [1.0f32, 2.0, 3.0, -5.0];
        assert_eq!(f(std::ptr::null(), sphere_zero.as_ptr()), 0);
        assert_eq!(f(std::ptr::null(), sphere_neg.as_ptr()), 0);
    }

    // 2. Test entity_flag_early_out early-out when `[rcx + 0x33d] & 2 != 0`.
    unsafe {
        std::ptr::copy_nonoverlapping(ef.as_ptr(), page, ef.len());
        let f: extern "system" fn(*mut u8, *const u8, u32) = std::mem::transmute(page);
        let mut obj = vec![0u8; 0x400];
        obj[0x33d] = 0x02;
        f(obj.as_mut_ptr(), std::ptr::null(), 0x1234_5678);
        let written = u32::from_le_bytes(obj[0x10..0x14].try_into().unwrap());
        assert_eq!(written, 0x1234_5678);
        VirtualFree(page, 0, MEM_RELEASE);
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

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn uprof_opt_trampoline_branch_targets_match() {
    // hot_entity_prefetch: all three short jumps land on pop rcx at 55.
    let h = &hot_entity_prefetch::TRAMPOLINE_PREFIX_PFW;
    assert_eq!(23 + h[22] as usize, 55);
    assert_eq!(38 + h[37] as usize, 55);
    assert_eq!(48 + h[47] as usize, 55);
    assert_eq!(h[55], 0x59);
    assert_eq!(h[49], 0x0D); // prefetchw opcode byte (patched to 0x18 if unsupported)

    // aabb_prefetch: jb lands on test r10,r10 (29), jz lands on pop r11 (27).
    let a = &aabb_prefetch::TRAMPOLINE_PREFIX;
    assert_eq!(10 + a[9] as usize, 29);
    assert_eq!(22 + a[21] as usize, 27);
    assert_eq!(a[27], 0x41);
    assert_eq!(a[28], 0x5B);

    // dead_ymm_prefetch: jbe lands on pop rcx (35).
    let d = &dead_ymm_prefetch::TRAMPOLINE_PREFIX;
    assert_eq!(26 + d[25] as usize, 35);
    assert_eq!(d[35], 0x59);

    // getdef_inline: jne lands at 19, jae lands at 60 (.null).
    let g = &getdef_inline::REPLACEMENT;
    assert_eq!(14 + g[13] as usize, 19);
    assert_eq!(48 + g[47] as usize, 60);
    assert_eq!(g[59], 0xC3);
    assert_eq!(g[65], 0xC3);

    // comp_find: branch targets inside 150-byte replacement.
    let c = &comp_find::REPLACEMENT;
    assert_eq!(24 + c[23] as usize, 147);
    assert_eq!(33 + c[32] as usize, 147);
    assert_eq!(52 + c[51] as usize, 125);
    assert_eq!(91 + c[90] as usize, 149);
    assert_eq!(101 + c[100] as usize, 149);
    assert_eq!(111 + c[110] as usize, 149);
    assert_eq!(119 + c[118] as usize, 149);
    assert_eq!((125i32 + (c[124] as i8) as i32) as usize, 40);
    assert_eq!(130 + c[129] as usize, 147);
    assert_eq!(139 + c[138] as usize, 149);
    assert_eq!((147i32 + (c[146] as i8) as i32) as usize, 130);
    assert_eq!(c[149], 0xC3);

    // hash_lookup: in-place 37B loop inside 76B window.
    let hl = &hash_lookup::REPLACEMENT;
    assert!(hl.len() <= hash_lookup::SITE_LEN);
    assert_eq!(9 + hl[8] as usize, 22); // je .hit
    assert_eq!(15 + hl[14] as usize, 33); // je .miss
    assert_eq!((22i32 + (hl[21] as i8) as i32) as usize, 0); // jmp .loop
    assert_eq!(hl[32], 0xC3);
    assert_eq!(hl[36], 0xC3);

    // branchless_dist: 75B prefix ends with vblendvps xmm1, xmm5, xmm1, xmm6.
    let bd = &branchless_dist::TRAMPOLINE_PREFIX;
    assert_eq!(&bd[69..], &[0xC4, 0xE3, 0x51, 0x4A, 0xC9, 0x60]);

    // bsearch_prefetch: branch targets inside 129B leaf replacement.
    let bs = &bsearch_prefetch::REPLACEMENT;
    assert_eq!(25 + bs[24] as usize, 111); // je .done
    assert_eq!(46 + bs[45] as usize, 82); // jb .no_pf
    assert_eq!((111i32 + (bs[110] as i8) as i32) as usize, 25); // jg .loop
    assert_eq!(116 + bs[115] as usize, 126); // je .ret_null
    assert_eq!(bs[125], 0xC3);
    assert_eq!(bs[128], 0xC3);

    // list_prefetch: je skips prefetcht0 and lands on mov rdx, r14/r12.
    let l1 = &list_prefetch::SITE1_PREFIX;
    assert_eq!(12 + l1[11] as usize, 17);
    assert_eq!(&l1[17..], &[0x4C, 0x89, 0xF2]);
    let l2 = &list_prefetch::SITE2_PREFIX;
    assert_eq!(12 + l2[11] as usize, 17);
    assert_eq!(&l2[17..], &[0x4C, 0x89, 0xE2]);
    let l3 = &list_prefetch::SITE3_PREFIX;
    assert_eq!(12 + l3[11] as usize, 16);
    assert_eq!(&l3[16..], &[0x4C, 0x89, 0xE2]);

    // key_scan: branch targets inside 136B AVX2 leaf replacement.
    let ks = &key_scan::STUB;
    assert_eq!(10 + ks[9] as usize, 117); // jz .empty
    assert_eq!(29 + ks[28] as usize, 96); // jb .scalar
    assert_eq!(79 + ks[78] as usize, 120); // jnz .found_avx
    assert_eq!((88i32 + (ks[87] as i8) as i32) as usize, 56); // jb .avx_loop
    assert_eq!(96 + ks[95] as usize, 117); // jae .empty
    assert_eq!(109 + ks[108] as usize, 131); // je .found_scalar
    assert_eq!((117i32 + (ks[116] as i8) as i32) as usize, 96); // jb .scalar
    assert_eq!(ks[119], 0xC3);
    assert_eq!(ks[135], 0xC3);
}
