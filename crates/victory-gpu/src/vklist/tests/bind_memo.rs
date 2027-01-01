//! The bind path's memo and stage keeps against a model that binds everything
//! every time.

use super::*;

// ---- T2.7: the bind path's memo (CPU) -----------------------------------------------------

/// A stage reading `user_data`, root CBVs `cbvs` and root SRVs `srvs`.
fn stage_host(user_data: Vec<UserData>, cbvs: Vec<u8>, srvs: Vec<u8>) -> HostShader {
    let mut h = host_shader(Vec::new(), user_data, srvs, Vec::new());
    h.root_cbvs = cbvs;
    h
}

// Wave 28A: a stage's view plan is `bind_stage`'s walk of its root views (CBVs, SRVs,
// UAVs, in order), each with the bias `bind_stage` finds and `special` on every slot it
// gives itself (memory path, TLAS, host slots); `plain_views` exactly when `host_views`
// passes whatever the switches.
#[test]
fn vk_cpu_w28a_view_plan_is_bind_stages_walk() {
    let walk = |t: &Translated, f: &StageFacts| -> Vec<(RootViewKind, u8, bool, bool)> {
        view_slots(&t.host)
            .into_iter()
            .flat_map(|(k, s)| s.iter().map(move |&s| (k, s)))
            .map(|(k, s)| {
                let special = s == victory_shader::emit::SLOT_MEMORY
                    || s == victory_shader::emit::SLOT_FAULTS
                    || crate::vkrt::is_tlas_slot(s)
                    || s >= HOST_SLOTS;
                (k, s, f.biased(&t.host, s), special)
            })
            .collect()
    };
    let plan = |f: &StageFacts| -> Vec<(RootViewKind, u8, bool, bool)> {
        f.views
            .iter()
            .map(|v| (v.kind, v.slot, v.biased, v.special))
            .collect()
    };
    let mut h = stage_host(
        vec![
            user(0, 2, RootType::Other(USER_VIEW_BIAS), 0),
            user(1, 70, RootType::Other(USER_VIEW_BIAS), 0),
            user(2, 3, RootType::Constants, 0),
        ],
        vec![1],
        vec![2, SLOT_STRIDES, 70],
    );
    h.root_uavs = vec![5];
    let t = Translated {
        host: h,
        used: Vec::new(),
        stores: false,
    };
    let f = StageFacts::of(&t);
    assert_eq!(plan(&f), walk(&t, &f));
    assert_eq!(
        plan(&f),
        vec![
            (RootViewKind::Cbv, 1, false, false),
            (RootViewKind::Srv, 2, true, false),
            (RootViewKind::Srv, SLOT_STRIDES, false, true),
            (RootViewKind::Srv, 70, true, false),
            (RootViewKind::Uav, 5, false, false),
        ]
    );
    assert!(f.plain_views);
    assert!(host_views(&t.host, false).is_ok());
    for slots in [
        vec![victory_shader::emit::SLOT_MEMORY],
        vec![victory_shader::emit::SLOT_RECORDS],
        vec![HOST_SLOTS + 1],
    ] {
        let t = Translated {
            host: stage_host(Vec::new(), Vec::new(), slots.clone()),
            used: Vec::new(),
            stores: false,
        };
        let f = StageFacts::of(&t);
        assert!(!f.plain_views, "{slots:?}");
        assert_eq!(plan(&f), walk(&t, &f));
        assert!(f.views.iter().all(|v| v.special), "{slots:?}");
    }
}

// A stage's mask holds every root slot its user data and root views read; the strides
// table is the backend's (no slot); title memory, the bindless records and a lifted
// ray-tracing structure can change with no root call, so such a stage has no mask.
#[test]
fn vk_cpu_t27_stage_roots_are_the_slots_a_stage_reads() {
    let h = stage_host(
        vec![
            user(0, 0, RootType::Constants, 0),
            user(1, 2, RootType::Table, 0),
            user(2, 4, RootType::Other(USER_VIEW_ADDRESS), 1),
        ],
        vec![1],
        vec![3, SLOT_STRIDES],
    );
    assert_eq!(stage_roots(&h), Some(0b1_1111));
    let mut uav = stage_host(Vec::new(), Vec::new(), Vec::new());
    uav.root_uavs = vec![6];
    assert_eq!(stage_roots(&uav), Some(1 << 6));
    // Slots from 63 up share the top bit.
    let high = stage_host(
        vec![user(0, 70, RootType::Constants, 0)],
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(stage_roots(&high), Some(1 << 63));
    let mut b = BindMemo::default();
    b.set(64);
    assert_eq!(b.dirty(), 1 << 63, "a high slot set marks the shared bit");
    // Nothing read: an empty mask (kept whatever roots change).
    assert_eq!(
        stage_roots(&stage_host(Vec::new(), Vec::new(), Vec::new())),
        Some(0)
    );
    for (what, h) in [
        (
            "memory directory",
            stage_host(
                Vec::new(),
                Vec::new(),
                vec![victory_shader::emit::SLOT_MEMORY],
            ),
        ),
        (
            "memory base word",
            stage_host(
                vec![user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
                Vec::new(),
                Vec::new(),
            ),
        ),
        (
            "bindless records",
            stage_host(
                Vec::new(),
                Vec::new(),
                vec![victory_shader::emit::SLOT_RECORDS],
            ),
        ),
        (
            "lifted TLAS",
            stage_host(Vec::new(), Vec::new(), vec![crate::vkrt::SLOT_TLAS_BASE]),
        ),
    ] {
        assert_eq!(stage_roots(&h), None, "{what}");
    }
}

// The memo builds only on a complete bind of the same pipeline under the same heaps, with
// the switch on and no more stages than it keeps; then it keeps exactly the stages none of
// whose slots were set since, and a stage with no mask never.
#[test]
fn vk_cpu_t27_memo_keeps_only_untouched_stages_of_the_same_bind() {
    let (p, q, h) = (0x1000usize, 0x2000usize, 7u64);
    let mut m = BindMemo::default();
    assert!(!m.start(true, p, h, 3), "nothing to build on yet");
    let mut stages = [None; MEMO_STAGES];
    stages[0] = Some(0b0011);
    stages[1] = Some(0b0100);
    stages[2] = None;
    m.done(p, h, stages, Some(0b1000));
    assert_eq!(m.dirty(), 0);
    // Slot 2 set: stage 1 rebinds, stage 0 keeps, stage 2 (no mask) always rebinds.
    m.set(2);
    let mut probe = m;
    assert!(probe.start(true, p, h, 3));
    let partial = true;
    assert!(probe.keeps(partial, 0));
    assert!(!probe.keeps(partial, 1));
    assert!(!probe.keeps(partial, 2));
    assert!(probe.keeps_uavs(partial), "slot 3 not set");
    assert!(
        !probe.start(true, p, h, 3),
        "a started bind is no base until done"
    );
    // Slot 3 set: the claims are made again.
    let mut uavs = m;
    uavs.set(3);
    assert!(uavs.start(true, p, h, 3));
    assert!(!uavs.keeps_uavs(true));
    // Another pipeline, other heaps, the switch off, too many stages: a whole bind.
    for (on, pipe, heaps, n) in [
        (true, q, h, 3),
        (true, p, h + 1, 3),
        (false, p, h, 3),
        (true, p, h, MEMO_STAGES + 1),
    ] {
        let mut t = m;
        assert!(!t.start(on, pipe, heaps, n), "{on} {pipe:#x} {heaps} {n}");
        assert!(!t.keeps(false, 0) && !t.keeps_uavs(false));
    }
    // A finished bind clears the slots set and takes the new masks.
    let mut d = m;
    let mut next = [None; MEMO_STAGES];
    next[0] = Some(1);
    d.done(q, h, next, None);
    assert_eq!(
        (d.dirty(), d.base, d.stages()[0], d.uavs()),
        (0, Some((q, h)), Some(1), None)
    );
    assert!(d.start(true, q, h, 1));
    assert!(!d.keeps_uavs(true), "no UAV mask: claimed at every bind");
}

// Root calls: a value equal to the slot's is no change (generation and memo stay); any
// other bumps the generation and marks the slot, for its bind point only; with the switch
// off every call counts, as before.
#[test]
fn vk_cpu_t27_root_calls_mark_only_real_changes_per_bind_point() {
    let mut roots = [Vec::new(), Vec::new()];
    let mut generation = [0u64; 2];
    let mut memo = [BindMemo::default(); 2];
    let mut spare = Vec::new();
    macro_rules! at {
        ($i:expr) => {
            RootsMut {
                roots: &mut roots[$i],
                generation: &mut generation[$i],
                memo: &mut memo[$i],
                spare: &mut spare,
            }
        };
    }
    put_root(at!(0), 3, Root::Table(0x40), true);
    assert_eq!(
        (generation, memo[0].dirty(), memo[1].dirty()),
        ([1, 0], 1 << 3, 0)
    );
    memo[0].done(1, 0, [None; MEMO_STAGES], None);
    put_root(at!(0), 3, Root::Table(0x40), true);
    assert_eq!(
        (generation[0], memo[0].dirty()),
        (1, 0),
        "the same table again"
    );
    put_root(at!(0), 3, Root::Table(0x80), true);
    assert_eq!((generation[0], memo[0].dirty()), (2, 1 << 3));
    put_root(at!(0), 3, Root::View(0x80), true);
    assert_eq!(generation[0], 3, "a view where a table was is a change");
    // Compute: its own generation and memo.
    put_constants(at!(1), 1, &[5, 6], 0, true);
    assert_eq!((generation, memo[1].dirty()), ([3, 1], 1 << 1));
    memo[1].done(2, 0, [None; MEMO_STAGES], None);
    put_constants(at!(1), 1, &[5, 6], 0, true);
    put_constants(at!(1), 1, &[6], 1, true);
    assert_eq!(
        (generation[1], memo[1].dirty()),
        (1, 0),
        "the words it holds"
    );
    put_constants(at!(1), 1, &[7], 1, true);
    assert_eq!((generation[1], memo[1].dirty()), (2, 1 << 1));
    assert_eq!(roots[1][1], Root::Constants(vec![5, 7]));
    // Past the words it holds: a change (the slot grows).
    put_constants(at!(1), 1, &[], 4, true);
    assert_eq!(
        (generation[1], &roots[1][1]),
        (3, &Root::Constants(vec![5, 7, 0, 0]))
    );
    assert_eq!(memo[0].dirty(), 1 << 3, "graphics untouched by compute");
    // Switch off: equal values still count.
    put_root(at!(0), 3, Root::View(0x80), false);
    put_constants(at!(1), 1, &[5], 0, false);
    assert_eq!(generation, [4, 4]);
}

// Root constants past the user-data words' inline cap keep every word, zeros before the
// first offset set, and a slot that becomes constants again takes a buffer an earlier slot
// gave back (no allocation); a stage reads the same words through either.
#[test]
fn vk_cpu_t27_constants_past_the_inline_cap_reuse_spare_buffers() {
    let mut roots = Vec::new();
    let mut generation = 0u64;
    let mut memo = BindMemo::default();
    let mut spare = Vec::new();
    macro_rules! at {
        () => {
            RootsMut {
                roots: &mut roots,
                generation: &mut generation,
                memo: &mut memo,
                spare: &mut spare,
            }
        };
    }
    let words: Vec<u32> = (100..180).collect();
    put_constants(at!(), 2, &words[..40], 10, true);
    put_constants(at!(), 2, &words[40..], 50, true);
    let Root::Constants(c) = &roots[2] else {
        panic!("constants");
    };
    assert_eq!(c.len(), 90);
    assert!(c[..10].iter().all(|&w| w == 0));
    assert_eq!(&c[10..], &words[..]);
    let ptr = c.as_ptr();
    let data: Vec<UserData> = (0..80)
        .map(|i| user(i, 2, RootType::Constants, i + 10))
        .collect();
    let none = |_: u64| None;
    let read = |roots: &[Root]| {
        user_words(&data, 80, roots, none, none, None)
            .expect("no memory path")
            .words
            .to_vec()
    };
    assert_eq!(read(&roots), words);
    // A table over it gives the buffer back; constants on another slot take it.
    put_root(at!(), 2, Root::Table(0x10), true);
    assert_eq!(spare.len(), 1);
    put_constants(at!(), 5, &words, 10, true);
    let Root::Constants(c) = &roots[5] else {
        panic!("constants");
    };
    assert_eq!(c.as_ptr(), ptr, "the spare buffer, not a new one");
    assert!(c[..10].iter().all(|&w| w == 0), "emptied before reuse");
    assert_eq!(&c[10..], &words[..]);
    assert!(spare.is_empty());
    let data5: Vec<UserData> = (0..80)
        .map(|i| user(i, 5, RootType::Constants, i + 10))
        .collect();
    assert_eq!(
        user_words(&data5, 80, &roots, none, none, None)
            .expect("no memory path")
            .words
            .to_vec(),
        words
    );
    // At most SPARE_CONSTANTS are kept, and no empty buffer.
    let mut many = Vec::new();
    for _ in 0..SPARE_CONSTANTS + 4 {
        keep_spare(&mut many, vec![1]);
    }
    keep_spare(&mut many, Vec::new());
    assert_eq!(many.len(), SPARE_CONSTANTS);
}

/// The draw path's bind as `Side::draw_timed` makes it, over a model recorder that keeps
/// each stage's words until they are set again (`Recorder::set_user_data`): `stages` are
/// the pipeline's stages (their user data), `heap` the bound heap's start. Returns the
/// stages given to the recorder.
#[allow(clippy::too_many_arguments)]
fn model_bind(
    memo: &mut BindMemo,
    last: &mut Option<(usize, u64, u64)>,
    recorder: &mut [Vec<u32>; MEMO_STAGES],
    pipeline: usize,
    generation: u64,
    heap: u64,
    stages: &[Vec<UserData>],
    roots: &[Root],
) -> usize {
    let words = |data: &[UserData]| {
        user_words(data, 8, roots, |_| Some(heap), |_| None, None)
            .expect("no memory path")
            .words
            .to_vec()
    };
    let key = (pipeline, generation, heap);
    if *last == Some(key) {
        return 0;
    }
    *last = None;
    let partial = memo.start(true, pipeline, heap, stages.len());
    let mut masks = if partial {
        memo.stages()
    } else {
        [None; MEMO_STAGES]
    };
    let mut bound = 0;
    for (i, data) in stages.iter().enumerate() {
        if memo.keeps(partial, i) {
            continue;
        }
        recorder[i] = words(data);
        bound += 1;
        masks[i] = stage_roots(&stage_host(data.clone(), Vec::new(), Vec::new()));
    }
    memo.done(pipeline, heap, masks, None);
    *last = Some(key);
    bound
}

// Exactness: over a long random run of root calls (tables, constants past the inline cap,
// views, equal values), pipeline changes and heap changes, the model recorder's words after
// every bind with the memo are those of a full bind, for graphics and compute alike; and
// the memo keeps a good share of the stages.
#[test]
fn vk_cpu_t27_memo_binds_give_the_words_of_a_full_bind() {
    let t = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Table, dword);
    let k = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Constants, dword);
    // Two graphics pipelines (vertex / pixel, and a three-stage one) and one compute one.
    let gfx: [Vec<Vec<UserData>>; 2] = [
        vec![vec![k(0, 0, 0), t(1, 0, 1)], vec![t(2, 0, 0), k(3, 70, 1)]],
        vec![
            vec![k(0, 1, 0)],
            vec![t(4, 0, 0)],
            vec![k(3, 0, 0), t(2, 0, 1)],
        ],
    ];
    let cmp: Vec<Vec<UserData>> = vec![vec![k(0, 2, 0), t(5, 0, 1), k(6, 0, 2)]];
    let mut roots = [Vec::new(), Vec::new()];
    let mut generation = [0u64; 2];
    let mut memo = [BindMemo::default(); 2];
    let mut spare = Vec::new();
    let mut last = [None; 2];
    let mut rec = [
        std::array::from_fn::<_, MEMO_STAGES, _>(|_| Vec::new()),
        std::array::from_fn::<_, MEMO_STAGES, _>(|_| Vec::new()),
    ];
    let (mut pipe, mut heap) = (0usize, 0x1_0000u64);
    let (mut bound, mut binds) = (0usize, 0usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for _ in 0..20_000 {
        let point = next(2) as usize;
        let slot = next(7) as u32;
        let r = RootsMut {
            roots: &mut roots[point],
            generation: &mut generation[point],
            memo: &mut memo[point],
            spare: &mut spare,
        };
        match next(10) {
            0..=2 => put_root(r, slot, Root::Table(0x1_0000 + 0x40 * next(4)), true),
            3 => put_root(r, slot, Root::View(0x9000 + next(3)), true),
            4..=6 => {
                let n = 1 + next(80) as usize;
                let v: Vec<u32> = (0..n).map(|_| next(3) as u32).collect();
                put_constants(r, slot, &v, next(4) as u32, true);
            }
            7 => pipe = next(2) as usize,
            8 if next(8) == 0 => heap = 0x1_0000 - 0x100 * next(2),
            _ => {}
        }
        // A draw and a dispatch.
        let stages = &gfx[pipe];
        let p = 0x100 + pipe;
        bound += model_bind(
            &mut memo[0],
            &mut last[0],
            &mut rec[0],
            p,
            generation[0],
            heap,
            stages,
            &roots[0],
        );
        binds += stages.len();
        bound += model_bind(
            &mut memo[1],
            &mut last[1],
            &mut rec[1],
            0x300,
            generation[1],
            heap,
            &cmp,
            &roots[1],
        );
        binds += cmp.len();
        for (point, stages) in [(0, stages), (1, &cmp)] {
            for (i, data) in stages.iter().enumerate() {
                let full = user_words(data, 8, &roots[point], |_| Some(heap), |_| None, None)
                    .expect("no memory path")
                    .words
                    .to_vec();
                assert_eq!(rec[point][i], full, "bind point {point}, stage {i}");
            }
        }
    }
    assert!(
        bound * 2 < binds,
        "the memo kept most stages: {bound} of {binds} bound"
    );
}

// ---- H23 (`VICTORY_VK_REC_OPT`, CPU) ------------------------------------------------------

fn h23_layout(words: u32, views: &[(u32, RootViewKind)]) -> RootLayout {
    RootLayout {
        user_data_words: words,
        root_views: views.to_vec(),
        ..Default::default()
    }
}

// A stage keep holds only for the same shader and translation, the same layout (word count
// and views), the same heaps, and none of its roots set since; a stage given in full with
// no mask, or a layout past `KEEP_VIEWS`, is never kept.
#[test]
fn vk_cpu_h23_a_stage_keep_needs_the_same_shader_layout_heaps_and_roots() {
    let l = h23_layout(3, &[(0, RootViewKind::Cbv), (1, RootViewKind::Srv)]);
    let mut m = BindMemo::default();
    let ids = (0x1000, 0x2000);
    let mask = root_bit(3) | root_bit(70);
    assert_eq!(
        m.stage_keeps_ids(Stage::Vertex, ids, &l, 1),
        None,
        "nothing kept"
    );
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), Some(mask));
    // Another stage keeps its own.
    assert_eq!(m.stage_keeps_ids(Stage::Pixel, ids, &l, 1), None);
    assert_eq!(
        m.stage_keeps_ids(Stage::Vertex, (0x1000, 0x2001), &l, 1),
        None
    );
    assert_eq!(
        m.stage_keeps_ids(Stage::Vertex, (0x1001, 0x2000), &l, 1),
        None
    );
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 2), None, "heaps");
    for other in [
        h23_layout(4, &[(0, RootViewKind::Cbv), (1, RootViewKind::Srv)]),
        h23_layout(3, &[(0, RootViewKind::Cbv), (1, RootViewKind::Uav)]),
        h23_layout(3, &[(0, RootViewKind::Cbv), (2, RootViewKind::Srv)]),
        h23_layout(3, &[(0, RootViewKind::Cbv)]),
        h23_layout(
            3,
            &[
                (0, RootViewKind::Cbv),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Srv),
            ],
        ),
    ] {
        assert_eq!(
            m.stage_keeps_ids(Stage::Vertex, ids, &other, 1),
            None,
            "{other:?}"
        );
    }
    // Parts of the layout `bind_stage` does not read do not matter.
    let mut same = l.clone();
    same.push_base = 64;
    same.bounded = 1;
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &same, 1), Some(mask));
    // A root it does not read leaves it; one it reads (or any from 63 up) does not.
    m.set(5);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), Some(mask));
    m.set(90);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    m.set(3);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // A complete bind of the T2.7 memo does not clear what a stage was set since.
    m.done(1, 1, [None; MEMO_STAGES], None);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // No mask (a miss, or what roots do not say), or no translation: nothing kept.
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, None);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    m.stage_done_ids(Stage::Vertex, None, &l, 1, Some(mask));
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // Forgotten.
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    m.stage_forget(Stage::Vertex);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // A layout with more root views than a keep holds.
    let views: Vec<(u32, RootViewKind)> = (0..=KEEP_VIEWS as u32)
        .map(|r| (r, RootViewKind::Srv))
        .collect();
    let wide = h23_layout(3, &views);
    m.stage_done_ids(Stage::Vertex, Some(ids), &wide, 1, Some(mask));
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &wide, 1), None);
}

/// One stage of a model pipeline for the H23 model: its Vulkan stage, its shader (by id),
/// its user data and its layout.
type H23Stage = (Stage, usize, Vec<UserData>, RootLayout);

/// What the model recorder holds for a Vulkan stage: the shader, the layout and the words
/// it was last given.
type H23Held = Option<(usize, RootLayout, Vec<u32>)>;

/// The draw path's bind as `Side::draw_timed` makes it with H23 (`keep`) or without, over a
/// model recorder that keeps each Vulkan stage's arguments until that stage is given
/// arguments again, whatever the pipeline. Returns (stages given, stages kept by H23).
#[allow(clippy::too_many_arguments)]
fn h23_model_bind(
    memo: &mut BindMemo,
    last: &mut Option<(usize, u64, u64)>,
    recorder: &mut [H23Held; KEEP_STAGES],
    pipeline: usize,
    generation: u64,
    heap: u64,
    stages: &[H23Stage],
    roots: &[Root],
    keep: bool,
) -> (usize, usize) {
    let key = (pipeline, generation, heap);
    if *last == Some(key) {
        return (0, 0);
    }
    *last = None;
    let partial = memo.start(true, pipeline, heap, stages.len());
    let mut masks = if partial {
        memo.stages()
    } else {
        [None; MEMO_STAGES]
    };
    let (mut bound, mut kept) = (0, 0);
    for (i, (stage, id, data, layout)) in stages.iter().enumerate() {
        if memo.keeps(partial, i) {
            continue;
        }
        let ids = (*id, *id + 1);
        if keep && let Some(m) = memo.stage_keeps_ids(*stage, ids, layout, heap) {
            masks[i] = Some(m);
            kept += 1;
            continue;
        }
        let words = user_words(
            data,
            layout.user_data_words as usize,
            roots,
            |_| Some(heap),
            |_| None,
            None,
        )
        .expect("no memory path")
        .words
        .to_vec();
        recorder[*stage as usize] = Some((*id, layout.clone(), words));
        bound += 1;
        let mask = stage_roots(&stage_host(data.clone(), Vec::new(), Vec::new()));
        masks[i] = mask;
        memo.stage_done_ids(*stage, Some(ids), layout, heap, mask);
    }
    memo.done(pipeline, heap, masks, None);
    *last = Some(key);
    (bound, kept)
}

// Exactness of the keep across pipelines: over a long random run of root calls, pipeline
// changes between pipelines that share shaders (some with another layout for the same
// shader) and heap changes, the model recorder holds after every draw, for each stage of
// the draw's pipeline, exactly what a full bind of that stage gives; and the keep gives a
// good share of the stages T2.7 alone gives again.
#[test]
fn vk_cpu_h23_stage_keeps_across_pipelines_give_the_words_of_a_full_bind() {
    let t = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Table, dword);
    let k = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Constants, dword);
    let l2 = h23_layout(2, &[(0, RootViewKind::Cbv)]);
    let l3 = h23_layout(3, &[(0, RootViewKind::Cbv)]);
    let l2b = h23_layout(2, &[(1, RootViewKind::Cbv)]);
    // Shaders: vertex 1 and 2, pixel 10 and 11, geometry 20.
    let vs1 = vec![k(0, 0, 0), t(1, 0, 1)];
    let vs2 = vec![k(0, 1, 0)];
    let ps10 = vec![t(2, 0, 0), k(3, 0, 1)];
    let ps11 = vec![t(4, 0, 0), k(3, 1, 1), k(5, 0, 2)];
    let gs20 = vec![k(6, 0, 0)];
    let s = |st: Stage, id: usize, d: &Vec<UserData>, l: &RootLayout| -> H23Stage {
        (st, id, d.clone(), l.clone())
    };
    let pipes: Vec<Vec<H23Stage>> = vec![
        vec![
            s(Stage::Vertex, 1, &vs1, &l2),
            s(Stage::Pixel, 10, &ps10, &l2),
        ],
        vec![
            s(Stage::Vertex, 1, &vs1, &l2),
            s(Stage::Pixel, 11, &ps11, &l3),
        ],
        vec![
            s(Stage::Vertex, 2, &vs2, &l2),
            s(Stage::Pixel, 10, &ps10, &l2),
        ],
        vec![
            s(Stage::Vertex, 1, &vs1, &l2),
            s(Stage::Geometry, 20, &gs20, &l2),
            s(Stage::Pixel, 11, &ps11, &l3),
        ],
        // The same vertex shader with another layout: never kept from the others.
        vec![
            s(Stage::Vertex, 1, &vs1, &l2b),
            s(Stage::Pixel, 10, &ps10, &l3),
        ],
    ];
    for keep in [false, true] {
        let mut roots = Vec::new();
        let mut generation = 0u64;
        let mut memo = BindMemo::default();
        let mut spare = Vec::new();
        let mut last = None;
        let mut rec: [H23Held; KEEP_STAGES] = Default::default();
        let (mut pipe, mut heap) = (0usize, 0x1_0000u64);
        let (mut bound, mut kept) = (0usize, 0usize);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..30_000 {
            let slot = next(7) as u32;
            let r = RootsMut {
                roots: &mut roots,
                generation: &mut generation,
                memo: &mut memo,
                spare: &mut spare,
            };
            match next(12) {
                0..=1 => put_root(r, slot, Root::Table(0x1_0000 + 0x40 * next(4)), true),
                2 => put_root(r, slot, Root::View(0x9000 + next(3)), true),
                3..=4 => {
                    let n = 1 + next(4) as usize;
                    let v: Vec<u32> = (0..n).map(|_| next(3) as u32).collect();
                    put_constants(r, slot, &v, next(2) as u32, true);
                }
                5..=9 => pipe = next(pipes.len() as u64) as usize,
                10 if next(16) == 0 => heap = 0x1_0000 - 0x100 * next(2),
                _ => {}
            }
            let stages = &pipes[pipe];
            let (b, kx) = h23_model_bind(
                &mut memo,
                &mut last,
                &mut rec,
                0x100 + pipe,
                generation,
                heap,
                stages,
                &roots,
                keep,
            );
            bound += b;
            kept += kx;
            for (stage, id, data, layout) in stages {
                let full = user_words(
                    data,
                    layout.user_data_words as usize,
                    &roots,
                    |_| Some(heap),
                    |_| None,
                    None,
                )
                .expect("no memory path")
                .words
                .to_vec();
                assert_eq!(
                    rec[*stage as usize],
                    Some((*id, layout.clone(), full)),
                    "keep {keep}, pipeline {pipe}, stage {stage:?}"
                );
            }
        }
        if keep {
            assert!(
                kept * 5 > bound,
                "the keep across pipelines kept a good share: {kept} kept, {bound} bound"
            );
        } else {
            assert_eq!(kept, 0);
        }
    }
}

// ---- Wave 12B (`VICTORY_VK_RECORD_OPT`, CPU) ---------------------------------------------

pub(super) fn used(
    kind: victory_shader::ResourceType,
    root: RootType,
    slot: u8,
    offset: u32,
) -> victory_shader::UsedResource {
    victory_shader::UsedResource {
        kind,
        root,
        table_offset_dwords: offset,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot,
    }
}

// A shader's facts are what the bind path asked of its translation at every bind: the
// memory path, the stage's root mask, which root views are biased (below and from slot
// 64), and its table UAVs in `used` order with their slots' mask.
#[test]
fn vk_cpu_w12b_stage_facts_match_the_walks() {
    use victory_shader::ResourceType as R;
    let hosts = [
        stage_host(
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 2, RootType::Table, 0),
                user(2, 3, RootType::Other(USER_VIEW_BIAS), 0),
                user(3, 70, RootType::Other(USER_VIEW_BIAS), 0),
            ],
            vec![1],
            vec![3, SLOT_STRIDES],
        ),
        stage_host(
            vec![user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
            Vec::new(),
            Vec::new(),
        ),
        stage_host(
            Vec::new(),
            Vec::new(),
            vec![victory_shader::emit::SLOT_MEMORY],
        ),
        stage_host(Vec::new(), Vec::new(), Vec::new()),
    ];
    let used_list = vec![
        used(R::Srv, RootType::Table, 2, 0),
        used(R::Uav, RootType::Table, 5, 3),
        used(R::Uav, RootType::Other(9), 6, 0),
        used(R::Uav, RootType::Table, 1, 7),
        used(R::Cbv, RootType::Table, 4, 0),
    ];
    for (i, host) in hosts.into_iter().enumerate() {
        let t = Translated {
            host,
            used: used_list.clone(),
            stores: true,
        };
        let f = StageFacts::of(&t);
        assert_eq!(f.uses_memory, uses_memory(&t.host), "host {i}");
        assert_eq!(f.roots, stage_roots(&t.host), "host {i}");
        for slot in 0..=255u8 {
            let scan = t
                .host
                .user_data
                .iter()
                .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS));
            assert_eq!(f.biased(&t.host, slot), scan, "host {i} slot {slot}");
        }
        assert_eq!(&f.table_uavs[..], &[(5, 3), (1, 7)], "host {i}");
        assert_eq!(f.uav_roots, (1 << 5) | (1 << 1), "host {i}");
    }
    let empty = StageFacts::of(&translated(Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    assert!(empty.table_uavs.is_empty());
    assert_eq!(empty.uav_roots, 0);
    assert_eq!(empty.roots, Some(0));
    assert!(!empty.uses_memory);
}

/// A pipeline of handle `n`.
fn pipe(n: u64) -> Pipeline {
    use ash::vk::Handle;
    Pipeline {
        pipeline: vk::Pipeline::from_raw(n),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        optimised: true,
        push: [victory_vk::shader::pipeline::StagePush::default(); 6],
        push_bytes: 0,
        robust: false,
        strip_cut: false,
        uav_writes: false,
        has_dynamic_stride: false,
        uses_ray_query: false,
    }
}

// A list's pipeline cache answers only for the key it was given, a key that maps to the
// same entry goes beside it or replaces it, and a cleared cache (a new recording) answers nothing.
#[test]
fn vk_cpu_w12b_pipe_cache_answers_its_keys_only() {
    let mut c: PipeCache<GfxKey> = PipeCache::new();
    let k1: GfxKey = (0x1000, [28, 0, 0, 0, 0, 0, 0, 0], 1, 45, 1, false);
    let mut k2 = k1;
    k2.5 = true;
    let mut k3 = k1;
    k3.1[0] = 10;
    assert_eq!(c.get(gfx_slot(&k1), &k1), None);
    c.put(gfx_slot(&k1), k1, pipe(1));
    assert_eq!(
        c.get(gfx_slot(&k1), &k1).map(|p| p.pipeline),
        Some(pipe(1).pipeline)
    );
    for other in [k2, k3] {
        assert_eq!(c.get(gfx_slot(&other), &other), None, "{other:?}");
    }
    // The same entry under another key: the two stay side by side, and a third takes the
    // place of the first.
    let at = gfx_slot(&k1);
    let held = |c: &PipeCache<GfxKey>, k: &GfxKey| c.get(at, k).map(|p| p.pipeline);
    c.put(at, k2, pipe(2));
    assert_eq!(held(&c, &k1), Some(pipe(1).pipeline));
    assert_eq!(held(&c, &k2), Some(pipe(2).pipeline));
    c.put(at, k3, pipe(3));
    assert_eq!(held(&c, &k1), None);
    assert_eq!(held(&c, &k2), Some(pipe(2).pipeline));
    assert_eq!(held(&c, &k3), Some(pipe(3).pipeline));
    c.clear();
    assert_eq!(c.get(gfx_slot(&k1), &k2), None);
    let mut m: PipeCache<usize> = PipeCache::new();
    for a in (0..64usize).map(|i| 0x7000_0000 + i * 0x340) {
        m.put(pipe_slot(a), a, pipe(a as u64));
        assert_eq!(
            m.get(pipe_slot(a), &a).map(|p| p.pipeline),
            Some(pipe(a as u64).pipeline)
        );
    }
    let hits = (0..64usize)
        .map(|i| 0x7000_0000 + i * 0x340)
        .filter(|a| m.get(pipe_slot(*a), a).is_some())
        .count();
    assert!(hits <= PIPE_CACHE, "a cache of {PIPE_CACHE}");
}

// A stage with a view in no known buffer is kept until a buffer holds the address: up to
// four such views, and none with the switch off.
#[test]
fn serial_vk_cpu_views_in_no_known_buffer_are_asked_about_again() {
    const AT: u64 = 0x6_1234_0000_0000;
    let mut u = Unknown::default();
    assert!(u.still(), "a stage without any");
    assert!(u.add(AT) && u.add(AT + 0x5000));
    let mut memo = BindMemo::default();
    memo.unknown_views(1, Some(Stage::Pixel), u);
    let still = |memo: &BindMemo| {
        let at = memo.still_unknown_at(Stage::Pixel);
        assert!(at.is_none_or(|a| a == u));
        (memo.still_unknown(1), at.is_some())
    };
    assert_eq!(still(&memo), (true, true));
    // The stages beside it have none.
    assert!(memo.still_unknown(0) && memo.still_unknown_at(Stage::Vertex).is_some());
    // The title makes a buffer over the second one, and releases it.
    crate::title_buffers::register(0x61, AT + 0x4000, 0x2000);
    assert_eq!(still(&memo), (false, false));
    crate::title_buffers::unregister(0x61, AT + 0x4000);
    assert_eq!(still(&memo), (true, true));
    assert!(u.add(AT + 1) && u.add(AT + 2));
    assert!(
        !u.add(AT + 3),
        "no room: the stage is given again at each bind"
    );
}

// The pipelines of a recording that draws with more of them than the small cache holds,
// and none of an earlier recording's.
#[test]
fn vk_cpu_a_recordings_pipelines_do_not_outlive_it() {
    let mut c: PipeCache<GfxKey, GFX_CACHE> = PipeCache::new();
    let key = |i: usize| -> GfxKey {
        (
            0x1000 + i * 0x90,
            [28, 0, 0, 0, 0, 0, 0, 0],
            1,
            40,
            1,
            false,
        )
    };
    let hits = |c: &PipeCache<GfxKey, GFX_CACHE>| {
        (0..24)
            .filter(|&i| c.get(gfx_slot(&key(i)), &key(i)).is_some())
            .count()
    };
    assert_eq!(hits(&c), 0);
    for round in 0..3 {
        for i in 0..24 {
            c.put(gfx_slot(&key(i)), key(i), pipe(i as u64 + 1));
        }
        for i in 0..24 {
            if let Some(p) = c.get(gfx_slot(&key(i)), &key(i)) {
                assert_eq!(p.pipeline, pipe(i as u64 + 1).pipeline);
            }
        }
        assert!(hits(&c) >= 20, "round {round}: {} of 24", hits(&c));
        c.clear();
        assert_eq!(hits(&c), 0, "round {round}");
    }
}
