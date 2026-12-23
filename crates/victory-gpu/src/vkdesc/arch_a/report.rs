//! The card's writer's 10 s line.

use super::*;

// ---- the 10 s line ---------------------------------------------------------------

/// `vk true-arch-a (10 s): ...` (nothing with the writer off).
pub(crate) fn log_10s(b: &Backend) {
    let Some(g) = b.heap.gpu_desc() else { return };
    let Some(xg) = g.xlat.as_ref() else { return };
    if xl::verify_requested() {
        verify_check(b, heap_start());
    }
    let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let card = xg.take_stats();
    let core = victory_vk::desc::gpu::take_counts();
    let ar = xg.arena_counts();
    let ms = |ns: u64| ns as f64 / 1e6;
    let dict = c[C_EXC_DICT_IMG] + c[C_EXC_DICT_TEXEL] + c[C_EXC_DICT_BUSY] + c[C_EXC_DICT_CAP];
    let mut line = format!(
        "vk true-arch-a (10 s): flushes={} dirty_pages={} slots={} stage_mb={:.1} copy_ms={:.1} prefilter_ms={:.1} cpu_path_ms={:.1} cpu_calls={} gpu_slots={} cpu_unch={} cpu_lazy={} exc_cpu={} exc_tex={} exc_class_b={} exc_dict={} exc_dict_img={} exc_dict_texel={} exc_dict_busy={} exc_dict_cap={} exc_state_clr={} exc_other={} claims={} img_claims={} releases={} copies={} singles={} fallback={} deferred={} repoints={} verify_ok={} verify_mismatches={} verify_skip={} verify_later={} verify_deferred={} verify_b1={} gpu_texel={} tx_seeds={} dx=[sampler={} accel={} null_img={} texel_cpu={} other={} moved={}] leave_batches={}",
        c[C_FLUSHES],
        c[C_PAGES],
        c[C_SLOTS],
        c[C_STAGE_BYTES] as f64 / 1048576.0,
        ms(c[C_COPY_NS]),
        ms(c[C_PREFILTER_NS]),
        ms(c[C_CPU_NS]),
        c[C_CPU_CALLS],
        c[C_GPU],
        c[C_CPU_UNCH],
        c[C_CPU_LAZY],
        c[C_EXC_TEX] + c[C_EXC_CLASS_B] + dict + c[C_EXC_STATE] + c[C_EXC_OTHER],
        c[C_EXC_TEX],
        c[C_EXC_CLASS_B],
        dict,
        c[C_EXC_DICT_IMG],
        c[C_EXC_DICT_TEXEL],
        c[C_EXC_DICT_BUSY],
        c[C_EXC_DICT_CAP],
        c[C_EXC_STATE],
        c[C_EXC_OTHER],
        c[C_CLAIMS],
        c[C_IMG_CLAIMS],
        c[C_RELEASES],
        c[C_COPIES],
        c[C_SINGLES],
        c[C_FALLBACK],
        c[C_DEFERRED],
        c[C_REPOINTS],
        c[C_VERIFY_OK],
        c[C_VERIFY_BAD],
        c[C_VERIFY_SKIP],
        c[C_VERIFY_LATER],
        c[C_VERIFY_DEFER],
        c[C_VERIFY_B1],
        c[C_GPU_TEXEL],
        c[C_TX_SEEDS],
        c[C_DX_SAMPLER],
        c[C_DX_ACCEL],
        c[C_DX_NULL_IMG],
        c[C_DX_TEXEL_CPU],
        c[C_DX_OTHER],
        c[C_DX_MOVED],
        c[C_LEAVE_BATCHES],
    );
    // V4: texture views on the card, the pre-filter's split, the book.
    let ic: [u64; img::I_N] = std::array::from_fn(|i| img::ICOUNTS[i].swap(0, Relaxed));
    let (live, dead, unordered) = img::sizes();
    let pf_loop = c[C_PREFILTER_NS]
        .saturating_sub(c[C_PF_IMG_NS])
        .saturating_sub(c[C_PF_LOCK_NS])
        .saturating_sub(c[C_PF_STAGE_NS]);
    line.push_str(&format!(
        " gpu_img={} img_skip_static={} img_busy={} verify_b2={} pf=[img={:.1} lock={:.1} stage={:.1} loop={:.1}] img_book=[live={} dead={} sets={} kills={} fixes={} kept={} alt={} retry={} sticky={} named={}]",
        c[C_GPU_IMG],
        c[C_IMG_SKIP_STATIC],
        c[C_IMG_BUSY],
        c[C_VERIFY_B2],
        ms(c[C_PF_IMG_NS]),
        ms(c[C_PF_LOCK_NS]),
        ms(c[C_PF_STAGE_NS]),
        ms(pf_loop),
        live,
        dead,
        ic[img::I_SETS],
        ic[img::I_KILLS],
        ic[img::I_FIXES],
        ic[img::I_KEPT],
        ic[img::I_ALT],
        ic[img::I_RETRY],
        ic[img::I_STICKY],
        ic[img::I_NAMED],
    ));
    // V5: its entries (unordered views of any kind, keys of placed views held,
    // given and let go for age).
    line.push_str(&format!(
        " v5=[on={} unordered={unordered} placed_held={} placed_new={} placed_aged={}]",
        u8::from(img::v5_on(xg)),
        img::placed::held(),
        ic[img::I_PLACED],
        ic[img::I_AGED],
    ));
    // The title's view table: entries in use, its highest, and the first the
    // card has no room for; the shapes of placed views, and the first the card
    // has none for; and the released texture handles whose views waited once
    // more, as records still named them.
    let (used, top, shapes) = crate::descriptor::view_table_sizes();
    line.push_str(&format!(
        " views=[entries={used}/{top} of={} shapes={shapes} of={} handles_waited={}]",
        img::placed::OWN_BASE,
        xl::SHAPE_CAP,
        crate::descriptor::handles_waited(),
    ));
    if xl::verify_requested() {
        let (same, other, none) = img::audit(b);
        line.push_str(&format!(
            " img_audit=[same={same} other={other} none={none}]"
        ));
    }
    line.push_str(" card=[");
    for (k, name) in xl::STAT_NAMES.iter().enumerate() {
        if k > 0 {
            line.push(' ');
        }
        line.push_str(&format!("{name}={}", card[k]));
    }
    line.push_str("] core=[");
    let mut sep = "";
    for (name, v) in victory_vk::desc::gpu::COUNT_NAMES.iter().zip(core) {
        if v == 0 {
            continue;
        }
        line.push_str(&format!("{sep}{name}={v}"));
        sep = " ";
    }
    line.push_str(&format!(
        "] arenas=[builds={} full={} busy={} entries={}]",
        ar[0], ar[1], ar[2], ar[3]
    ));
    eprintln!("{line}");
    tracing::info!("{line}");
    if victory_vk::desc::cbv_vec4::align_probe() {
        // cbv-ubo-lab REPORT §3: the host's heap CBVs and the card's
        // translated ones by base mod 64 and range (`xlat.comp` cbv_probe).
        let host = victory_vk::desc::cbv_vec4::probe_take();
        let mut p = String::from("vk heap cbv align (10 s): host=[");
        for (i, (name, v)) in victory_vk::desc::cbv_vec4::PROBE_NAMES
            .iter()
            .zip(host)
            .enumerate()
        {
            p.push_str(&format!("{}{name}={v}", if i > 0 { " " } else { "" }));
        }
        p.push_str("] xlat=[");
        for (i, name) in xl::PROBE_STAT_NAMES.iter().enumerate() {
            p.push_str(&format!(
                "{}{name}={}",
                if i > 0 { " " } else { "" },
                card[xl::PROBE_STAT_AT + i]
            ));
        }
        p.push(']');
        eprintln!("{p}");
        tracing::info!("{p}");
    }
    let bad = std::mem::take(&mut *BAD.lock().unwrap_or_else(|e| e.into_inner()));
    for (slot, words, want, got) in bad.iter().take(8) {
        let msg = format!(
            "vk true-arch-a VERIFY: slot {slot} record {words:08x?}: the CPU path makes {:02x?} strides {:x?} binding 1 {:02x?} binding 2 {:02x?}, the card wrote {:02x?} strides {:x?} binding 1 {:02x?} binding 2 {:02x?}",
            want.b0, want.st, want.b1, want.b2, got.b0, got.st, got.b1, got.b2
        );
        eprintln!("{msg}");
        tracing::warn!("{msg}");
    }
}
