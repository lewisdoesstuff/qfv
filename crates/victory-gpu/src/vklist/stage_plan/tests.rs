use super::*;

fn host(user_data: Vec<UserData>, srvs: Vec<u8>, uavs: Vec<u8>) -> HostShader {
    HostShader {
        stage: victory_shader::HwStage::Vs,
        dxil: Vec::new(),
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: srvs,
        root_uavs: uavs,
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    }
}

fn plan(host: &HostShader) -> Option<&'static StagePlan> {
    let t = crate::pipeline::Translated {
        host: host.clone(),
        used: Vec::new(),
        stores: false,
    };
    StageFacts::of(&t).plan
}

fn layout(h: &HostShader) -> RootLayout {
    RootLayout::for_title(
        &h.root_cbvs,
        &h.root_srvs,
        &h.root_uavs,
        h.user_data_dwords(),
        true,
    )
}

fn data(index: u32, slot: u8, root: RootType, dword: u32) -> UserData {
    UserData {
        index,
        slot,
        root,
        dword,
    }
}

/// Numbers below `n`, the same in every run.
struct Dice(u64);
impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

// A plan gives the words and the counts that the user data give, whatever the
// roots hold: of the kind asked for or not, long enough or not, set or not.
#[test]
fn vk_cpu_a_plan_gives_the_words_of_its_user_data() {
    let mut d = Dice(0x9E37_79B9_7F4A_7C15);
    let heap = |h: u64| (0x1_0000..0x2_0000).contains(&h).then_some(0x1_0000u64);
    let entry = |a: u64| (a % 3 != 0).then_some(a << 20 | 7);
    let mut runs = 0;
    for _ in 0..4000 {
        let mut user = Vec::new();
        let mut index = 0;
        while index < 24 && d.below(12) != 0 {
            let slot = d.below(6) as u8;
            let dword = d.below(5) as u32;
            let kind = match d.below(8) {
                0..=3 => RootType::Constants,
                4 | 5 => RootType::Table,
                6 => RootType::Other(USER_VIEW_BIAS),
                _ => RootType::Other(USER_VIEW_ADDRESS + d.below(2) as u32),
            };
            let n = if kind == RootType::Constants {
                1 + d.below(5) as u32
            } else {
                1
            };
            for k in 0..n {
                user.push(data(index, slot, kind, dword + k));
                index += 1;
            }
            // (A word that nothing gives.)
            index += u32::from(d.below(8) == 0);
        }
        let h = host(user, vec![], vec![]);
        let Some(p) = plan(&h) else {
            assert!(runs_of(&h.user_data).is_none(), "{:?}", h.user_data);
            continue;
        };
        runs += usize::from(p.runs);
        let l = layout(&h);
        assert!(p.is_of(&l));
        assert_eq!(Some(p.roots), stage_roots(&h));
        let mut got = Words::default();
        for _ in 0..8 {
            let roots: Vec<Root> = (0..d.below(8))
                .map(|_| match d.below(5) {
                    0 => Root::None,
                    1 => Root::View(0x5000 + d.below(64)),
                    2 | 3 => Root::Constants((0..d.below(9)).map(|_| d.below(99) as u32).collect()),
                    _ => Root::Table(0xF000 + d.below(0x40) * 0x100),
                })
                .collect();
            p.words(&mut got, &roots, heap, entry);
            let len = l.user_data_words as usize;
            let want = user_words(&h.user_data, len, &roots, heap, entry, None).unwrap();
            assert_eq!(got, want, "{:?} of {roots:?}", h.user_data);
        }
    }
    assert!(runs > 4000, "{runs}");
}

// Two stages that ask for the same have one plan; its views are at the places of
// the stage's layout, each with its bias. A stage that reads what is not of its
// roots has none.
#[test]
fn vk_cpu_one_plan_for_all_that_ask_the_same() {
    let user = || {
        vec![
            data(0, 1, RootType::Constants, 0),
            data(1, 9, RootType::Other(USER_VIEW_BIAS), 0),
        ]
    };
    let a = host(user(), vec![9, 4, SLOT_STRIDES], vec![2]);
    let mut b = host(user(), vec![9, 4, SLOT_STRIDES], vec![2]);
    b.dxil = vec![1, 2, 3];
    let p = plan(&a).unwrap();
    assert!(std::ptr::eq(p, plan(&b).unwrap()));
    let l = layout(&a);
    assert_eq!(p.views().len(), l.root_views.len());
    for v in p.views() {
        let at = (u32::from(v.slot), v.kind);
        assert_eq!(l.root_views[usize::from(v.index)], at);
        assert_eq!(v.biased, v.slot == 9);
    }
    let other = host(user(), vec![9, 5, SLOT_STRIDES], vec![2]);
    let q = plan(&other).unwrap();
    assert!(!std::ptr::eq(p, q));
    assert!(p.is_of(&l) && !q.is_of(&l));

    let memory = data(0, 0, RootType::Other(USER_MEMORY_BASE), 0);
    let odd = data(0, 0, RootType::ResourceHeap, 0);
    for h in [
        host(vec![memory], vec![], vec![]),
        host(vec![odd], vec![], vec![]),
        host(vec![], vec![victory_shader::emit::SLOT_RECORDS], vec![]),
        host(vec![], (0..=VIEWS as u8).collect(), vec![]),
        host(vec![data(64, 0, RootType::Constants, 0)], vec![], vec![]),
        host(
            (0..=RUNS as u32)
                .map(|i| data(i, i as u8, RootType::Table, 0))
                .collect(),
            vec![],
            vec![],
        ),
    ] {
        assert!(plan(&h).is_none(), "{:?} {:?}", h.user_data, h.root_srvs);
    }
}

// What a stage was given by a plan holds for that plan and those heaps, until a
// root it reads is set or the stage is given something else.
#[test]
fn vk_cpu_a_stage_is_kept_by_its_plan() {
    let table = |slot| host(vec![data(0, slot, RootType::Table, 0)], vec![], vec![]);
    let (p, q) = (plan(&table(3)).unwrap(), plan(&table(4)).unwrap());
    let (vs, ps) = (Stage::Vertex, Stage::Pixel);
    let mut m = BindMemo::default();
    assert!(!m.stage_keeps_plan(vs, p, 1), "nothing given yet");
    m.stage_done_plan(vs, p, 1, true);
    assert!(m.stage_keeps_plan(vs, p, 1));
    assert!(!m.stage_keeps_plan(vs, q, 1), "another plan");
    assert!(!m.stage_keeps_plan(vs, p, 2), "other heaps");
    assert!(!m.stage_keeps_plan(ps, p, 1), "another stage");
    m.set(4);
    assert!(m.stage_keeps_plan(vs, p, 1));
    m.set(3);
    assert!(!m.stage_keeps_plan(vs, p, 1), "a root it reads");
    m.stage_done_plan(vs, p, 1, false);
    assert!(!m.stage_keeps_plan(vs, p, 1), "it missed something");
    m.stage_done_plan(vs, p, 1, true);
    m.stage_forget(vs);
    assert!(!m.stage_keeps_plan(vs, p, 1));
    // Given by a shader without a plan, and the reverse.
    let l = RootLayout::default();
    m.stage_done_plan(vs, p, 1, true);
    m.stage_done_ids(vs, Some((0x1000, 0x2000)), &l, 1, Some(0));
    assert!(!m.stage_keeps_plan(vs, p, 1));
    m.stage_done_plan(vs, p, 1, true);
    assert_eq!(m.stage_keeps_ids(vs, (0x1000, 0x2000), &l, 1), None);
}

// Direct `StagePlan::write_into` produces the exact same words and missing counts
// as `StagePlan::words`, zeros uncovered gaps and short/unset tails, and sets
// `dirty == false` on identical repeated calls.
#[test]
fn vk_cpu_stage_plan_write_into_matches_words_and_tracks_dirty() {
    let mut d = Dice(0xD1B5_4A32_D192_ED03);
    let heap = |h: u64| (0x1_0000..0x2_0000).contains(&h).then_some(0x1_0000u64);
    let entry = |a: u64| (a % 3 != 0).then_some(a << 20 | 7);
    let mut clean_repeats = 0usize;
    let mut dirty_updates = 0usize;
    for _ in 0..2000 {
        let mut user = Vec::new();
        let mut index = 0;
        while index < 24 && d.below(12) != 0 {
            let slot = d.below(6) as u8;
            let dword = d.below(5) as u32;
            let kind = match d.below(8) {
                0..=3 => RootType::Constants,
                4 | 5 => RootType::Table,
                6 => RootType::Other(USER_VIEW_BIAS),
                _ => RootType::Other(USER_VIEW_ADDRESS + d.below(2) as u32),
            };
            let n = if kind == RootType::Constants {
                1 + d.below(5) as u32
            } else {
                1
            };
            for k in 0..n {
                user.push(data(index, slot, kind, dword + k));
                index += 1;
            }
            // Uncovered gap word (must be zeroed when previously non-zero).
            index += u32::from(d.below(6) == 0);
        }
        let h = host(user, vec![], vec![]);
        let Some(p) = plan(&h) else {
            continue;
        };
        let len = usize::from(p.words);
        // Seed destination with non-zero garbage so uncovered gaps and unset tails are tested.
        let mut dst = [0xDEAD_BEEFu32; WORDS];
        let mut ref_words = Words::default();
        for _ in 0..6 {
            let roots: Vec<Root> = (0..d.below(8))
                .map(|_| match d.below(5) {
                    0 => Root::None,
                    1 => Root::View(0x5000 + d.below(64)),
                    2 | 3 => Root::Constants((0..d.below(9)).map(|_| d.below(99) as u32).collect()),
                    _ => Root::Table(0xF000 + d.below(0x40) * 0x100),
                })
                .collect();
            p.words(&mut ref_words, &roots, heap, entry);
            let prev = dst;
            let (dirty, unset, outside, no_address) =
                p.write_into(&mut dst[..len], &roots, heap, entry);
            assert_eq!(
                &dst[..len],
                &ref_words.words[..],
                "{:?} of {roots:?}",
                h.user_data
            );
            assert_eq!(
                (unset, outside, no_address),
                (ref_words.unset, ref_words.outside, ref_words.no_address)
            );
            assert_eq!(dirty, dst[..len] != prev[..len]);
            if dirty {
                dirty_updates += 1;
            }
            // Immediate identical repeat MUST report `dirty == false`.
            let (dirty2, unset2, outside2, no_address2) =
                p.write_into(&mut dst[..len], &roots, heap, entry);
            assert!(!dirty2, "identical repeat must not mark dirty");
            assert_eq!(
                (unset2, outside2, no_address2),
                (unset, outside, no_address)
            );
            assert_eq!(&dst[..len], &ref_words.words[..]);
            clean_repeats += 1;
        }
    }
    assert!(dirty_updates > 1000, "dirty_updates={dirty_updates}");
    assert!(clean_repeats > 5000, "clean_repeats={clean_repeats}");

    // Edge case: full 64-word plan (tests `words == 64` mask without shift overflow)
    // with uncovered words in the middle and at word 63 covered.
    let h64 = host(
        vec![
            data(0, 0, RootType::Constants, 0),
            data(1, 0, RootType::Constants, 1),
            data(63, 1, RootType::Table, 0),
        ],
        vec![],
        vec![],
    );
    let p64 = plan(&h64).expect("64-word plan fits");
    assert_eq!(p64.words, 64);
    let roots = vec![Root::Constants(vec![42]), Root::Table(0x1_0400)];
    let mut dst = [0xCAFE_BABEu32; 64];
    let (dirty, unset, outside, no_address) = p64.write_into(&mut dst, &roots, heap, entry);
    assert!(dirty);
    assert_eq!((unset, outside, no_address), (0, 0, 0));
    assert_eq!(dst[0], 42);
    assert_eq!(dst[1], 0); // short constant tail zeroed
    assert!(dst[2..63].iter().all(|&w| w == 0)); // uncovered gap zeroed
    assert_eq!(dst[63], 0x400);
    let (dirty_repeat, _, _, _) = p64.write_into(&mut dst, &roots, heap, entry);
    assert!(!dirty_repeat);
}
