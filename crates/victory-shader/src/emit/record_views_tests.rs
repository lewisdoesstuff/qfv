//! `VICTORY_RECORD_VIEWS=1` (`lower/record_views.rs`), run on WARP and on the hardware
//! adapter: a table at title slots reads the view its record's key names in the record map; a
//! record the map does not hold, or not of ours, reads SLOT_VIEW's table; a table in dynamic
//! slots reads its host slots as they are.

use super::host::{Dispatch, Host, Root, View};
use super::raw_cbv_tests::{LOADS, lowered, program};
use super::{
    RECORD_DYNAMIC_BASE, RECORD_MAP_GROUPS_LOG2, RECORD_VIEW_TAG, SLOT_RECORD_MAP, SLOT_RECORDS,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_VIEW_AT, record_map_group,
};

/// The title slot of the table under test (the UAV there, the constant buffer after it).
const TITLE: u32 = 5;

/// A key (`i`, `g`) of view list index at least `from` whose group is below 16 (so the map's
/// buffer here is small).
fn key_from(from: u32, g: u32) -> (u32, u32) {
    (from..)
        .map(|i| (i, g))
        .find(|&(i, g)| record_map_group(i, g) < 16)
        .unwrap()
}

/// The lowering with the switches as given.
fn with(views: bool, verify: bool) -> super::HostShader {
    super::lower::record_views::TEST_ON.with(|c| c.set(views));
    super::lower::record_views::TEST_VERIFY.with(|c| c.set(verify));
    super::lower::slot_view::TEST_ON.with(|c| c.set(views));
    let s = lowered(&program(), 0);
    super::lower::record_views::TEST_ON.with(|c| c.set(false));
    super::lower::record_views::TEST_VERIFY.with(|c| c.set(false));
    super::lower::slot_view::TEST_ON.with(|c| c.set(false));
    s
}

#[test]
fn the_switch_reads_the_records_the_map_and_the_slot_table() {
    let off = with(false, false);
    let on = with(true, false);
    let verify = with(true, true);
    assert_ne!(off.dxil, on.dxil);
    for slot in [SLOT_RECORD_MAP, SLOT_RECORDS, SLOT_STRIDES] {
        assert!(on.root_srvs.contains(&slot), "{slot}: {:?}", on.root_srvs);
    }
    assert!(on.root_uavs.is_empty(), "{:?}", on.root_uavs);
    assert!(
        verify.root_uavs.contains(&super::SLOT_RECORD_VERIFY),
        "{:?}",
        verify.root_uavs
    );
}

/// The heap: the UAV the title's table names (0), two constant buffers (1: A, 2: B), and a
/// dynamic table's copy of the UAV and B (3, 4).
#[test]
fn gpu_a_table_reads_the_view_its_record_names_or_falls_back() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let shader = with(true, false);
    let a: Vec<u32> = (0..64u32).map(|i| 0xa000_0000 | i).collect();
    let b: Vec<u32> = (0..64u32).map(|i| 0xb000_0000 | i).collect();
    let want = |data: &[u32]| -> Vec<u32> {
        let mut w = Vec::new();
        for (dwords, _, offset) in LOADS {
            w.extend((0..dwords).map(|k| data[(offset / 4 + k) as usize]));
        }
        w
    };
    let n = want(&a).len() as u32;
    let (uav_key, cbv_key) = (key_from(100, 1), key_from(5000, 3));
    // The record map: groups 0-15 (with room for a key table never read
    // here: verify is off).
    let map_with = |keys: &[((u32, u32), u32)]| -> Vec<u32> {
        let mut m = vec![0u32; 16 * 16];
        for &((i, g), entry) in keys {
            let first = record_map_group(i, g) * 4;
            let bucket = (first..first + 4)
                .find(|&b| m[super::record_map_word(b, 1) as usize] == 0)
                .unwrap();
            for (field, v) in [(2, entry), (0, i), (1, g)] {
                m[super::record_map_word(bucket, field) as usize] = v;
            }
        }
        m
    };
    // Records by title slot: the table's two.
    let records_with = |cbv_tag: u32| -> Vec<u32> {
        let mut r = vec![0u32; 8 * (TITLE as usize + 2)];
        let at = |s: u32| 8 * s as usize;
        r[at(TITLE)..at(TITLE) + 3].copy_from_slice(&[RECORD_VIEW_TAG, uav_key.0, uav_key.1]);
        r[at(TITLE + 1)..at(TITLE + 1) + 3].copy_from_slice(&[cbv_tag, cbv_key.0, cbv_key.1]);
        r
    };
    // SLOT_VIEW's table: the UAV at 0, the constant buffer at A.
    let mut strides = vec![0u32; (SLOT_VIEW_AT / 4) as usize + TITLE as usize + 2];
    strides[(SLOT_VIEW_AT / 4 + TITLE) as usize] = 0;
    strides[(SLOT_VIEW_AT / 4 + TITLE + 1) as usize] = 1;
    const {
        assert!(SLOT_VIEW_AT / 4 + TITLE + 2 < SLOT_STRIDES_COUNT * 4);
    }
    let _ = RECORD_MAP_GROUPS_LOG2;
    let cases: [(&str, u32, Vec<u32>, Vec<u32>, usize, Vec<u32>); 4] = [
        (
            "the map's entries",
            TITLE * 32,
            map_with(&[(uav_key, 0), (cbv_key, 2)]),
            records_with(RECORD_VIEW_TAG),
            0,
            want(&b),
        ),
        (
            "a key the map lacks: SLOT_VIEW's",
            TITLE * 32,
            map_with(&[(uav_key, 0)]),
            records_with(RECORD_VIEW_TAG),
            0,
            want(&a),
        ),
        (
            "a record not of ours: SLOT_VIEW's",
            TITLE * 32,
            map_with(&[(uav_key, 0), (cbv_key, 2)]),
            records_with(0x1234_5678),
            0,
            want(&a),
        ),
        (
            "a dynamic table: its host slots",
            (RECORD_DYNAMIC_BASE + 3) * 32,
            map_with(&[]),
            records_with(RECORD_VIEW_TAG),
            1,
            want(&b),
        ),
    ];
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
        for (case, table, map, records, out, want) in &cases {
            let ud = vec![*table; shader.user_data_dwords().max(4) as usize];
            // Root views follow the user data by slot: 250, 251, 255.
            let roots = vec![
                (0, Root::Constants(ud)),
                (
                    1,
                    Root::View {
                        srv: true,
                        data: map.clone(),
                    },
                ),
                (
                    2,
                    Root::View {
                        srv: true,
                        data: records.clone(),
                    },
                ),
                (
                    3,
                    Root::View {
                        srv: true,
                        data: strides.clone(),
                    },
                ),
            ];
            let got = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &[
                            View::RawUav(n),
                            View::Cbv(&a),
                            View::Cbv(&b),
                            View::RawUav(n),
                            View::Cbv(&b),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(&got[*out], want, "{label}: {case}");
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}

/// The cost of the switch on the title's programs (`VICTORY_D1_SAMPLE=<dir>` of `.cdxil`
/// containers; ignored): per mode (off, on, on with verify), the DXIL bytes, the translation
/// time and the driver's pipeline time with its cache off, summed, and the descriptor reads the
/// lookup was emitted at (root views it reads). GPU: one at a time, beside no game run.
#[test]
#[ignore]
fn record_views_cost_on_a_sample() {
    let Ok(dir) = std::env::var("VICTORY_D1_SAMPLE") else {
        return;
    };
    let host = Host::new(false).ok();
    // A register of this run's own: no pipeline of an earlier run is the
    // driver's to give back from its cache.
    let salt = 1
        + (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            % 100_000) as u32;
    super::host::ROOT_SALT.store(salt, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = &host {
        let _ = h.driver_cache_off();
    }
    let files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    // (name, record views, verify, slot view); "index": review3 step 4's
    // slice 0 (tables by the record's host index, `TEST_INDEX`).
    // All with `VICTORY_PORT_CBV=aligned` (as the runs have it); "k": slice K (table
    // constant buffers through root CBVs), "index+k": both.
    let modes = [
        ("off", false, false, false),
        ("slotview", false, false, true),
        ("index", true, false, true),
        ("k", false, false, true),
        ("index+k", true, false, true),
        ("indexf+k", true, false, true),
        // VICTORY_RECORD_ROOTS as built: A (dwords 1-2, fallback), K, P.
        ("roots", false, false, true),
    ];
    let mut sums = [(0usize, 0f64, 0f64, 0usize, 0usize); 7];
    // Root signature dwords per mode: the most, and programs past 64.
    let mut roots = [(0u32, 0usize); 7];
    super::shader::CONSTANTS_RAW_HERE.with(|c| c.set(Some(2)));
    for f in &files {
        let bytes = std::fs::read(f).unwrap();
        let mut line = format!("{:>60}", f.file_name().unwrap().to_string_lossy());
        for (m, &(name, views, verify, slots)) in modes.iter().enumerate() {
            super::lower::record_views::TEST_ON.with(|c| c.set(views));
            super::lower::record_views::TEST_VERIFY.with(|c| c.set(verify));
            super::lower::slot_view::TEST_ON.with(|c| c.set(slots));
            super::lower::record_views::TEST_INDEX.with(|c| c.set(name.starts_with("index")));
            super::lower::raw_cbv::TEST_K.with(|c| c.set(name.ends_with('k')));
            super::lower::record_views::TEST_FALLBACK.with(|c| c.set(name.starts_with("indexf")));
            super::lower::record_views::TEST_ROOTS.with(|c| c.set(name == "roots"));
            super::lower::record_views::LOOKUPS.with(|n| n.set([0; 3]));
            let t = std::time::Instant::now();
            let s = super::translate(&bytes);
            let lookups = super::lower::record_views::LOOKUPS.with(std::cell::Cell::get);
            let translate_ms = t.elapsed().as_secs_f64() * 1e3;
            super::lower::record_views::TEST_ON.with(|c| c.set(false));
            super::lower::record_views::TEST_VERIFY.with(|c| c.set(false));
            super::lower::slot_view::TEST_ON.with(|c| c.set(false));
            super::lower::record_views::TEST_INDEX.with(|c| c.set(false));
            super::lower::raw_cbv::TEST_K.with(|c| c.set(false));
            super::lower::record_views::TEST_FALLBACK.with(|c| c.set(false));
            super::lower::record_views::TEST_ROOTS.with(|c| c.set(false));
            let Ok(s) = s else {
                line += &format!(" | {name}: fails");
                continue;
            };
            let dwords = s.user_data_dwords()
                + 2 * (s.root_cbvs.len()
                    + s.root_srvs.len()
                    + s.root_uavs.len()
                    + s.root_indexed_views.len()) as u32;
            roots[m].0 = roots[m].0.max(dwords);
            roots[m].1 += usize::from(dwords > 64);
            let t = std::time::Instant::now();
            let made = host.as_ref().map(|h| match s.stage {
                crate::native::HwStage::Cs => h.compute_pipeline(&s).map(|_| ()),
                crate::native::HwStage::Ps => {
                    super::host::stub_vs(&s).and_then(|vs| h.pipeline(&vs, &s).map(|_| ()))
                }
                _ => Err("not timed".into()),
            });
            let pipe_ms = t.elapsed().as_secs_f64() * 1e3;
            let timed = matches!(made, Some(Ok(())));
            let e = &mut sums[m];
            e.0 += s.dxil.len();
            e.1 += translate_ms;
            if timed {
                e.2 += pipe_ms;
                e.3 += 1;
            }
            e.4 += 1;
            line += &format!(
                " | {name}: {} B {translate_ms:.1} ms {} lookups {lookups:?}",
                s.dxil.len(),
                if timed {
                    format!("{pipe_ms:.1} ms")
                } else {
                    "-".into()
                }
            );
        }
        eprintln!("{line}");
    }
    for (m, (name, ..)) in modes.iter().enumerate() {
        let (bytes, tr, pipe, timed, n) = sums[m];
        eprintln!(
            "{name:>7}: {n} programs, DXIL {bytes} B, translation {tr:.0} ms, pipelines {pipe:.0} ms ({timed} timed); root signature at most {} dwords, {} programs past 64",
            roots[m].0, roots[m].1
        );
    }
}

/// Review3 step 4, slice 0 (ignored; GPU, one at a time): a table read by its record's host
/// index (`TEST_INDEX`: dword 3 and the generation table, no SLOT_VIEW table, no map).
/// Checked on WARP and the card (the CBV's record names host slot 2, the UAV's slot 3), then
/// timed on the card per mode over 1M one-wave groups (the lookups are hoisted per wave):
/// the time a wave's two table lookups add, against `off`.
#[test]
#[ignore]
fn index_mode_reads_and_its_card_cost() {
    use super::{RECORD_GEN_AT, RECORD_INDEX_BITS};
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let lower = |name: &str| {
        let (views, slots) = match name {
            "off" => (false, false),
            "slotview" => (false, true),
            _ => (true, true),
        };
        super::lower::record_views::TEST_ON.with(|c| c.set(views));
        super::lower::slot_view::TEST_ON.with(|c| c.set(slots));
        super::lower::record_views::TEST_INDEX.with(|c| c.set(name == "index"));
        let s = lowered(&program(), 0);
        super::lower::record_views::TEST_ON.with(|c| c.set(false));
        super::lower::slot_view::TEST_ON.with(|c| c.set(false));
        super::lower::record_views::TEST_INDEX.with(|c| c.set(false));
        s
    };
    let a: Vec<u32> = (0..64u32).map(|i| 0xa000_0000 | i).collect();
    let b: Vec<u32> = (0..64u32).map(|i| 0xb000_0000 | i).collect();
    let want: Vec<u32> = LOADS
        .iter()
        .flat_map(|&(dwords, _, offset)| (0..dwords).map(move |k| (offset / 4 + k) as usize))
        .map(|k| b[k])
        .collect();
    let n = want.len() as u32;
    let (uav_key, cbv_key) = (key_from(100, 1), key_from(5000, 3));
    let generation = 7u32;
    let mut records = vec![0u32; 8 * (TITLE as usize + 2)];
    let at = |s: u32| 8 * s as usize;
    records[at(TITLE)..at(TITLE) + 4].copy_from_slice(&[
        RECORD_VIEW_TAG,
        uav_key.0,
        uav_key.1,
        3 | generation << RECORD_INDEX_BITS,
    ]);
    records[at(TITLE + 1)..at(TITLE + 1) + 4].copy_from_slice(&[
        RECORD_VIEW_TAG,
        cbv_key.0,
        cbv_key.1,
        2 | generation << RECORD_INDEX_BITS,
    ]);
    // The strides SRV: SLOT_VIEW's table (UAV 3, CBV B) and the generation table.
    let mut strides = vec![0u32; (RECORD_GEN_AT / 4) as usize + 8];
    strides[(SLOT_VIEW_AT / 4 + TITLE) as usize] = 3;
    strides[(SLOT_VIEW_AT / 4 + TITLE + 1) as usize] = 2;
    strides[(RECORD_GEN_AT / 4) as usize] = u32::MAX;
    for h in [2, 3] {
        strides[(RECORD_GEN_AT / 4 + h) as usize] = generation;
    }
    let map = vec![0u32; 16 * 16];
    // `off` binds the table as a descriptor table (another harness): SLOT_VIEW is the
    // baseline here, the shipping way.
    let modes = ["slotview", "index"];
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        for name in modes {
            eprintln!("{label} {name}: lowering");
            let shader = lower(name);
            eprintln!("{label} {name}: pipeline");
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{name}: compute_pipeline: {e}"));
            let ud = vec![TITLE * 32; shader.user_data_dwords().max(4) as usize];
            // Root views follow the user data by slot, only those declared.
            let mut slots = shader.root_srvs.clone();
            slots.sort_unstable();
            let roots = || {
                let mut r = vec![(0, Root::Constants(ud.clone()))];
                for (k, &slot) in slots.iter().enumerate() {
                    let data = match slot {
                        s if s == SLOT_RECORD_MAP => map.clone(),
                        s if s == SLOT_RECORDS => records.clone(),
                        s if s == SLOT_STRIDES => strides.clone(),
                        s => panic!("{name}: an unexpected root view {s}"),
                    };
                    r.push((k as u32 + 1, Root::View { srv: true, data }));
                }
                r
            };
            let run = |groups: [u32; 3]| {
                let t = std::time::Instant::now();
                let got = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: roots(),
                            views: &[
                                View::RawUav(n),
                                View::Cbv(&a),
                                View::Cbv(&b),
                                View::RawUav(n),
                                View::Cbv(&b),
                            ],
                            samplers: &[],
                            groups,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{name}: dispatch failed: {e}"));
                (got, t.elapsed().as_secs_f64() * 1e3)
            };
            eprintln!("{label} {name}: one group");
            let (got, _) = run([1, 1, 1]);
            if name == "index" || name == "slotview" {
                // Both name UAV 3 (the second UAV) and constant buffer B.
                assert_eq!(&got[1], &want, "{label}: {name}");
            }
            if warp {
                continue;
            }
            // Fixed cost (pipeline state, uploads, read-back) once, then the
            // work: the best of five.
            let base = (0..5).map(|_| run([1, 1, 1]).1).fold(f64::MAX, f64::min);
            let big = (0..5)
                .map(|_| run([65535, 256, 1]).1)
                .fold(f64::MAX, f64::min);
            eprintln!(
                "{name:>8}: 16,776,960 waves in {:.2} ms past the fixed {base:.2} ms ({:.2} ns a wave)",
                big - base,
                (big - base) * 1e6 / 16_776_960.0
            );
        }
    }
}

/// `VICTORY_RECORD_ROOTS=1` as built, on WARP and the card. The table's UAV is a view of the
/// view list (record kind 0, index 1): live in the generation table it is read at the base
/// (2) plus its index, host slot 3 (the second UAV); dead it is read at SLOT_VIEW's slot 0
/// (the first). The table's constant buffer is root CBV 224 (slice K), its bytes 16 past the
/// view's start, the per-draw parameters giving that one row, and the view's bytes: all 256
/// of B, or 0x5C (cpath 11-29), past which the reads give 0 (the load of two dwords at 0x58
/// split by it) as the console's descriptor bounds them.
#[test]
fn gpu_record_roots_read_by_view_index_and_root_cbv() {
    use super::{RECORD_GEN_AT, RECORD_VIEW_BASE_AT};
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    super::lower::slot_view::TEST_ON.with(|c| c.set(true));
    super::lower::record_views::TEST_ROOTS.with(|c| c.set(true));
    let shader = lowered(&program(), 0);
    super::lower::slot_view::TEST_ON.with(|c| c.set(false));
    super::lower::record_views::TEST_ROOTS.with(|c| c.set(false));
    assert!(
        shader.root_cbvs.contains(&super::ROOT_CBV0),
        "{:?}",
        shader.root_cbvs
    );
    assert!(
        shader.root_srvs.contains(&super::SLOT_ROOT_PARAMS),
        "{:?}",
        shader.root_srvs
    );
    let a: Vec<u32> = (0..64u32).map(|i| 0xa000_0000 | i).collect();
    let b: Vec<u32> = (0..64u32).map(|i| 0xb000_0000 | i).collect();
    let want_for = |bound: u32| -> Vec<u32> {
        LOADS
            .iter()
            .flat_map(|&(dwords, _, offset)| (0..dwords).map(move |k| offset / 4 + k))
            .map(|k| if 4 * k + 4 <= bound { b[k as usize] } else { 0 })
            .collect()
    };
    let n = want_for(256).len() as u32;
    assert!(want_for(0x5C).contains(&0) && want_for(0x5C).contains(&b[0x58 / 4]));
    let generation = 5u32;
    let mut records = vec![0u32; 8 * (TITLE as usize + 2)];
    let at = |s: u32| 8 * s as usize;
    records[at(TITLE)..at(TITLE) + 3].copy_from_slice(&[RECORD_VIEW_TAG, 1, generation]);
    let strides_with = |live: bool| {
        let mut s = vec![0u32; (RECORD_VIEW_BASE_AT / 4) as usize + 1];
        s[(SLOT_VIEW_AT / 4 + TITLE) as usize] = 0;
        if live {
            s[(RECORD_GEN_AT / 4 + 1) as usize] = generation;
            s[(RECORD_VIEW_BASE_AT / 4) as usize] = 2;
        }
        s
    };
    // Root CBV 224: a row of padding, then B; the parameters: one row.
    let mut cbv = vec![0u32; 4];
    cbv.extend(&b);
    let params_for = |bound: u32| {
        let mut params = vec![0u32; super::ROOT_PARAMS_DWORDS as usize];
        params[0] = 1;
        params[32] = bound;
        params
    };
    let mut slots: Vec<(u8, u8)> = shader
        .root_cbvs
        .iter()
        .map(|&s| (s, 0))
        .chain(shader.root_srvs.iter().map(|&s| (s, 1)))
        .collect();
    slots.sort_unstable();
    let mut ran = Vec::new();
    for (label, warp) in [("warp", true), ("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("compute_pipeline: {e}"));
        for (case, live, out, bound) in [
            ("live: its own slot", true, 1, 256),
            ("dead: SLOT_VIEW's", false, 0, 256),
            ("live, the view's bytes 0x5C", true, 1, 0x5C),
        ] {
            let params = params_for(bound);
            let want = want_for(bound);
            let ud = vec![TITLE * 32; shader.user_data_dwords().max(4) as usize];
            let mut roots = vec![(0, Root::Constants(ud))];
            for (k, &(slot, kind)) in slots.iter().enumerate() {
                let (srv, data) = match (slot, kind) {
                    (s, 0) if s == super::ROOT_CBV0 => (false, cbv.clone()),
                    (s, 1) if s == super::SLOT_ROOT_PARAMS => (true, params.clone()),
                    (s, 1) if s == SLOT_RECORDS => (true, records.clone()),
                    (s, 1) if s == SLOT_STRIDES => (true, strides_with(live)),
                    other => panic!("an unexpected root view {other:?}"),
                };
                roots.push((k as u32 + 1, Root::View { srv, data }));
            }
            let got = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &[
                            View::RawUav(n),
                            View::Cbv(&a),
                            View::Cbv(&a),
                            View::RawUav(n),
                            View::Cbv(&a),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(&got[out], &want, "{label}: {case}");
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}
