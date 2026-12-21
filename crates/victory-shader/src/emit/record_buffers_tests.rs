//! `VICTORY_RECORD_BUFFERS=1` (stage 2a, `lower/raw_cbv.rs`'s `record_buffer`), run on WARP
//! and on the hardware adapter: a table buffer read untyped is read through the window its
//! record's inline address picks (the C4 table's, or the home arena's), from the address's
//! place in it, bounded by the record's bytes; a record without the inline form, or a view not
//! whole in its window, reads 0.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::raw_cbv_tests::lowered;
use super::{
    RECORD_VIEW_TAG, RECORD_WINDOW_STEP_LOG2, RECORD_WINDOWS_AT, RECORD_WINDOWS_PER_PART,
    SLOT_RECORDS, SLOT_STRIDES, SLOT_VIEW_AT, record_buffer_check, record_buffer_windowed,
    record_window_bytes,
};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

/// The title slot of the table under test (the UAV there, the buffer after it).
const TITLE: u32 = 5;
/// The byte offsets the program loads a dword at.
const AT: [u32; 4] = [0x0, 0x4, 0x40, 0x5C];

/// One thread: a dword at each of [`AT`] from the buffer at table slot 1 (untyped,
/// `buffer_load_dword` at an immediate offset), stored to the raw UAV at slot 0 in turn.
fn program() -> NativeProgram {
    program_with(false)
}

/// [`program`], or with `indexed` each load by index (`idxen`, index v0 = 0) of a structured
/// buffer of stride 16.
fn program_with(indexed: bool) -> NativeProgram {
    let idxen = if indexed { 1 << 13 } else { 0 };
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0 (the UAV)
        0x3D << 26 | 0x02 << 18 | 12 << 6 | 2,
        125 << 25 | 0x20, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the buffer)
        0xBF8C_C07F,      // s_waitcnt lgkmcnt(0)
        0x7E00_0280,      // v_mov_b32 v0, 0
    ];
    for (n, &at) in AT.iter().enumerate() {
        // buffer_load_dword v(1 + n), off, s[12:15], 0 offset:at
        words.extend([
            0x38 << 26 | 0x0C << 18 | idxen | at,
            0x80 << 24 | 3 << 16 | (1 + n as u32) << 8,
        ]);
    }
    words.push(0xBF8C_0000); // s_waitcnt 0
    for n in 0..AT.len() as u32 {
        // buffer_store_dword v(1 + n), off, s[8:11], 0 offset:4n
        words.extend([
            0x38 << 26 | 0x1C << 18 | (4 * n),
            0x80 << 24 | 2 << 16 | (1 + n) << 8,
        ]);
    }
    words.push(0xBF81_0000); // s_endpgm
    let entry = |kind, offset| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: offset,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            entry(ResourceType::Uav, 0),
            UsedResource {
                stride: if indexed { 16 } else { 0 },
                ..entry(ResourceType::Srv, 8)
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The lowering with slot views, root views and record buffers on (`on`) or root views alone.
fn with(on: bool) -> super::HostShader {
    with_program(&program(), on, false)
}

/// [`with`] of `p`, verifying too (`VICTORY_RECORD_BUFFERS_VERIFY`) if `verify`.
fn with_program(p: &NativeProgram, on: bool, verify: bool) -> super::HostShader {
    super::lower::slot_view::TEST_ON.with(|c| c.set(true));
    super::lower::record_views::TEST_ROOTS.with(|c| c.set(true));
    super::lower::raw_cbv::TEST_RECORD_BUFFERS.with(|c| c.set(on));
    super::lower::raw_cbv::TEST_VERIFY.with(|c| c.set(verify));
    let s = lowered(p, 0);
    super::lower::slot_view::TEST_ON.with(|c| c.set(false));
    super::lower::record_views::TEST_ROOTS.with(|c| c.set(false));
    super::lower::raw_cbv::TEST_RECORD_BUFFERS.with(|c| c.set(false));
    super::lower::raw_cbv::TEST_VERIFY.with(|c| c.set(false));
    s
}

/// `VICTORY_RECORD_BUFFERS_VERIFY` (main, after run 822): reads raw and by index of a
/// structured buffer also read the view's own slot and add to the verify counters, and the
/// program validates.
#[test]
fn verifying_reads_the_slot_too_and_counts() {
    for indexed in [false, true] {
        let p = program_with(indexed);
        let plain = with_program(&p, true, false);
        let verify = with_program(&p, true, true);
        assert_ne!(plain.dxil, verify.dxil, "indexed {indexed}");
        assert!(
            !plain.root_uavs.contains(&super::SLOT_RECORD_VERIFY),
            "indexed {indexed}: {:?}",
            plain.root_uavs
        );
        for slot in [super::SLOT_RECORD_VERIFY, super::SLOT_RECORD_MARKS] {
            assert!(
                verify.root_uavs.contains(&slot),
                "indexed {indexed}, slot {slot}: {:?}",
                verify.root_uavs
            );
        }
    }
}

#[test]
fn the_switch_reads_records_and_windows_not_a_root_srv() {
    let off = with(false);
    let on = with(true);
    assert_ne!(off.dxil, on.dxil);
    assert!(
        off.root_srvs.contains(&super::ROOT_SRV0),
        "{:?}",
        off.root_srvs
    );
    assert!(
        !on.root_srvs.contains(&super::ROOT_SRV0),
        "{:?}",
        on.root_srvs
    );
    for slot in [SLOT_RECORDS, SLOT_STRIDES] {
        assert!(on.root_srvs.contains(&slot), "{slot}: {:?}", on.root_srvs);
    }
}

/// The C4 table's windows the heap holds: parts 0 and 1 (32).
const TABLE_WINDOWS: u32 = 2 * RECORD_WINDOWS_PER_PART;

/// The heap: the output UAV (0), the held-pages bitmap (1), the C4 table's first
/// [`TABLE_WINDOWS`] windows (2-33, each with bytes of its own), the home arena's first window
/// (34), and F (35), the view the host made at the buffer's slot. The arena is title pages
/// [0x10, 0x20); the table holds every page of its first two parts but window 5's first.
#[test]
fn gpu_a_table_buffer_reads_the_window_its_record_names() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let shader = with(true);
    // Window w's B (the home arena's: w = 0xff).
    let b = |w: u32| -> Vec<u32> { (0..64u32).map(|i| 0xb000_0000 | w << 16 | i).collect() };
    // A window's bytes with its B from byte `at`.
    let window = |w: u32, at: u32| -> Vec<u32> {
        let mut v = vec![0x5555_5555u32; 0x400];
        v[(at / 4) as usize..(at / 4) as usize + 64].copy_from_slice(&b(w));
        v
    };
    let (table_at, home_at) = (0x100u32, 0x40u32);
    let table_w: Vec<Vec<u32>> = (0..TABLE_WINDOWS).map(|w| window(w, table_at)).collect();
    let home_w = window(0xff, home_at);
    let want_in = |w: u32, bytes: u32| -> Vec<u32> {
        AT.iter()
            .map(|&at| {
                if at + 4 <= bytes {
                    b(w)[(at / 4) as usize]
                } else {
                    0
                }
            })
            .collect()
    };
    let want = |bytes: u32| want_in(0, bytes);
    let step = 1u64 << RECORD_WINDOW_STEP_LOG2;
    // Title address `table_at` of window w (title address = table byte).
    let in_window = |w: u32| u64::from(w) * step + u64::from(table_at);
    let (last, second) = (RECORD_WINDOWS_PER_PART - 1, RECORD_WINDOWS_PER_PART - 2);
    let room = |w: u32| record_window_bytes(w) - table_at;
    assert_eq!(record_window_bytes(last), (1 << 28) - 64);
    assert_eq!(record_window_bytes(second), (1 << 29) - 64);
    assert_eq!(record_window_bytes(0), 1 << 29);
    // The table's records: the UAV's (any of ours; SLOT_VIEW names it), the buffer's inline.
    let records_with = |address: u64, bytes: u32, tag: u32| -> Vec<u32> {
        let mut r = vec![0u32; 8 * (TITLE as usize + 2)];
        let at = |s: u32| 8 * s as usize;
        r[at(TITLE)..at(TITLE) + 3].copy_from_slice(&[RECORD_VIEW_TAG, 0, 1]);
        r[at(TITLE + 1)..at(TITLE + 2)].copy_from_slice(&[
            RECORD_VIEW_TAG,
            1,
            1,
            0x1234,
            address as u32,
            (address >> 32) as u32 & 0xFF,
            bytes,
            tag,
        ]);
        r
    };
    // Dword 7 for the buffer's lower half, and for another record's.
    let good = record_buffer_check(RECORD_VIEW_TAG, 1, 1);
    let other = record_buffer_check(RECORD_VIEW_TAG, 2, 1);
    assert_ne!(good, other);
    // F's heap slot: past the windows.
    let f_slot = 3 + TABLE_WINDOWS;
    // The held pages: all of parts 0 and 1 but window 5's first.
    let mut bitmap = vec![0u32; 1 << 16];
    let held_pages = (u64::from(TABLE_WINDOWS) << RECORD_WINDOW_STEP_LOG2 >> 16) as usize;
    bitmap[..held_pages / 32].fill(!0);
    let unheld = (in_window(5) >> 16) as u32;
    bitmap[(unheld >> 5) as usize] &= !(1 << (unheld & 31));
    let held = |a: u32, b: u32| {
        let bit = |p: u32| {
            bitmap
                .get((p >> 5) as usize)
                .is_some_and(|w| w >> (p & 31) & 1 != 0)
        };
        bit(a) && bit(b)
    };
    // The strides: SLOT_VIEW names the UAV's slot (0) and the buffer's (F); the windows'
    // dwords, with `dynamic_from` the first dynamic slot.
    let cfg_with = |dynamic_from: u32| [2, 2 + TABLE_WINDOWS, 0x10, 0x20, 0, 0, 0, dynamic_from];
    let strides_with = |dynamic_from: u32| {
        let mut s = vec![0u32; (RECORD_WINDOWS_AT / 4) as usize + 4];
        s[(SLOT_VIEW_AT / 4 + TITLE) as usize] = 0;
        s[(SLOT_VIEW_AT / 4 + TITLE + 1) as usize] = f_slot;
        let cfg = cfg_with(dynamic_from);
        s[(RECORD_WINDOWS_AT / 4) as usize..][..4].copy_from_slice(&cfg[..4]);
        s[(RECORD_WINDOWS_AT / 4 - 8) as usize..][..4].copy_from_slice(&cfg[4..]);
        s
    };
    let f: Vec<u32> = (0..64u32).map(|i| 0xf000_0000 | i).collect();
    let fallback: Vec<u32> = AT.iter().map(|&at| f[(at / 4) as usize]).collect();
    let home = 0x10u64 << 16;
    // (case, records, first dynamic slot, read through a window, what it reads)
    let cases: [(&str, Vec<u32>, u32, bool, Vec<u32>); 20] = [
        (
            "an upper half another record's: its slot",
            records_with(u64::from(table_at), 256, other),
            0,
            false,
            fallback.clone(),
        ),
        (
            "the C4 table's window",
            records_with(u64::from(table_at), 256, good),
            0,
            true,
            want(256),
        ),
        (
            "another index and generation (0xABCDEF, 0x7F31): the window",
            {
                let (i, g) = (0x00AB_CDEF, 0x0000_7F31);
                let mut r = records_with(
                    u64::from(table_at),
                    256,
                    record_buffer_check(RECORD_VIEW_TAG, i, g),
                );
                r[8 * (TITLE as usize + 1) + 1] = i;
                r[8 * (TITLE as usize + 1) + 2] = g;
                r
            },
            0,
            true,
            want(256),
        ),
        (
            "index 999,999, generation 0xFFFF_FFFF: the window",
            {
                let (i, g) = (999_999, u32::MAX);
                let mut r = records_with(
                    u64::from(table_at),
                    256,
                    record_buffer_check(RECORD_VIEW_TAG, i, g),
                );
                r[8 * (TITLE as usize + 1) + 1] = i;
                r[8 * (TITLE as usize + 1) + 2] = g;
                r
            },
            0,
            true,
            want(256),
        ),
        (
            "the arena's window",
            records_with(home + u64::from(home_at), 256, good),
            0,
            true,
            want_in(0xff, 256),
        ),
        (
            "the record's bytes, 0x5C, bound the reads",
            records_with(u64::from(table_at), 0x5C, good),
            0,
            true,
            want(0x5C),
        ),
        (
            "no inline form: its slot",
            records_with(u64::from(table_at), 256, 0),
            0,
            false,
            fallback.clone(),
        ),
        (
            "not whole in its window: its slot",
            records_with(u64::from(table_at), (1 << 29) - 0x80, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "past the table's 2^37 bytes: its slot",
            records_with((1u64 << 37) + u64::from(table_at), 256, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "a table in dynamic slots: its slot",
            records_with(u64::from(table_at), 256, good),
            TITLE + 1,
            false,
            fallback.clone(),
        ),
        (
            "window 3 of part 0",
            records_with(in_window(3), 256, good),
            0,
            true,
            want_in(3, 256),
        ),
        (
            "a part's last window (15), to its end 64 bytes short of 4 GiB",
            records_with(in_window(last), room(last), good),
            0,
            true,
            want_in(last, room(last)),
        ),
        (
            "a part's last window, 4 bytes past its end: its slot",
            records_with(in_window(last), room(last) + 4, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "a part's last but one (14), to its end",
            records_with(in_window(second), room(second), good),
            0,
            true,
            want_in(second, room(second)),
        ),
        (
            "a part's last but one, 4 bytes past its end: its slot",
            records_with(in_window(second), room(second) + 4, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "part 1's first window (16)",
            records_with(in_window(RECORD_WINDOWS_PER_PART), 256, good),
            0,
            true,
            want_in(RECORD_WINDOWS_PER_PART, 256),
        ),
        (
            "part 1's last window (31), 4 bytes past its end: its slot",
            records_with(in_window(TABLE_WINDOWS - 1), room(last) + 4, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "a page the table does not hold: its slot",
            records_with(in_window(5), 256, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "its last page not held (window 4 into window 5's first page): its slot",
            records_with(in_window(5) - 0x200, 0x400, good),
            0,
            false,
            fallback.clone(),
        ),
        (
            "a console descriptor placed over ours (dword 0 not our tag, dword 7 its hash): its slot",
            {
                let placed = 0x1234_5678;
                let mut r =
                    records_with(u64::from(table_at), 256, record_buffer_check(placed, 1, 1));
                r[8 * (TITLE as usize + 1)] = placed;
                r
            },
            0,
            false,
            fallback,
        ),
    ];
    for (case, records, dynamic_from, windowed, _) in &cases {
        let words: [u32; 8] = records[8 * (TITLE as usize + 1)..][..8].try_into().unwrap();
        assert_eq!(
            record_buffer_windowed(words, TITLE + 1, cfg_with(*dynamic_from), &held),
            *windowed,
            "the host's rule: {case}"
        );
    }
    // A base in a part's last 64 bytes is in no window (the host's rule; the shader's too).
    let words: [u32; 8] = records_with((1 << 32) - 32, 16, good)[8 * (TITLE as usize + 1)..][..8]
        .try_into()
        .unwrap();
    assert!(!record_buffer_windowed(
        words,
        TITLE + 1,
        cfg_with(0),
        &held
    ));
    let mut slots: Vec<u8> = shader.root_srvs.clone();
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
        for (case, records, dynamic_from, _, want) in &cases {
            let strides = strides_with(*dynamic_from);
            let ud = vec![TITLE * 32; shader.user_data_dwords().max(4) as usize];
            let mut roots = vec![(0, Root::Constants(ud))];
            for (k, &slot) in slots.iter().enumerate() {
                let data = match slot {
                    s if s == SLOT_RECORDS => records.clone(),
                    s if s == SLOT_STRIDES => strides.clone(),
                    other => panic!("an unexpected root view {other}"),
                };
                roots.push((k as u32 + 1, Root::View { srv: true, data }));
            }
            let mut views = vec![
                View::RawUav(AT.len() as u32),
                View::Buffer {
                    data: &bitmap,
                    stride: Stride::Raw,
                },
            ];
            views.extend(table_w.iter().map(|data| View::Buffer {
                data,
                stride: Stride::Raw,
            }));
            views.push(View::Buffer {
                data: &home_w,
                stride: Stride::Raw,
            });
            views.push(View::Buffer {
                data: &f,
                stride: Stride::Raw,
            });
            let got = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            assert_eq!(&got[0], want, "{label}: {case}");
        }
        ran.push(label);
    }
    assert!(!ran.is_empty(), "no SM 6.6 device");
}

/// Runs 798/803 (ignored; no GPU): the title's programs named in `VICTORY_RB_DUMP_IN`
/// (`.cdxil` paths, `;`-separated) translated as the runs had them (SLOT_VIEW, RECORD_ROOTS,
/// K), with `VICTORY_RECORD_BUFFERS` off and on: their table resources, and both DXILs as
/// text into `VICTORY_RB_DUMP_OUT` (`<stem>.off.ll`, `<stem>.on.ll`).
#[test]
#[ignore]
fn dump_programs_with_and_without_record_buffers() {
    let (Ok(inputs), Ok(out)) = (
        std::env::var("VICTORY_RB_DUMP_IN"),
        std::env::var("VICTORY_RB_DUMP_OUT"),
    ) else {
        return;
    };
    let mut dxc = super::dxc::Dxc::load(super::dxc::Dxc::default_path().as_deref())
        .expect("dxcompiler for the text");
    for path in inputs.split(';').filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(path).unwrap();
        let stem = std::path::Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let c = crate::dxbc::Container::parse(&bytes).unwrap();
        let part = c.part(crate::dxbc::FourCC::DXIL).unwrap();
        let mut text = String::new();
        for p in crate::native_programs(part.data).unwrap() {
            text += &format!("program {:?} wave64 {}\n", p.stage, p.wave64);
            for u in &p.used {
                text += &format!("  used {u:?}\n");
            }
        }
        for (name, on) in [("off", false), ("on", true)] {
            super::lower::slot_view::TEST_ON.with(|c| c.set(true));
            super::lower::record_views::TEST_ROOTS.with(|c| c.set(true));
            super::lower::raw_cbv::TEST_K.with(|c| c.set(true));
            super::lower::raw_cbv::TEST_RECORD_BUFFERS.with(|c| c.set(on));
            let s = super::translate(&bytes);
            super::lower::slot_view::TEST_ON.with(|c| c.set(false));
            super::lower::record_views::TEST_ROOTS.with(|c| c.set(false));
            super::lower::raw_cbv::TEST_K.with(|c| c.set(false));
            super::lower::raw_cbv::TEST_RECORD_BUFFERS.with(|c| c.set(false));
            match s {
                Ok(s) => {
                    text += &format!(
                        "{name}: {} B, root srvs {:?}, root cbvs {:?}, record srvs {:?}\n",
                        s.dxil.len(),
                        s.root_srvs,
                        s.root_cbvs,
                        s.record_srvs
                    );
                    let ll = dxc.disassemble(&s.dxil).unwrap_or_else(|e| e);
                    std::fs::write(format!("{out}/{stem}.{name}.ll"), ll).unwrap();
                }
                Err(e) => text += &format!("{name}: fails: {e:?}\n"),
            }
        }
        std::fs::write(format!("{out}/{stem}.txt"), &text).unwrap();
        eprintln!("{stem}:\n{text}");
    }
}
