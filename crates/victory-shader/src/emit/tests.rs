//! Tests of the emitter as a whole: its switches, early depth, sampler slots, refusals, and whole
//! programs through the validator and the card.

#[cfg(windows)]
use super::bitcode::Attr;
use super::lower::LOOP_LIMIT;
use super::parse_loop_limit;

#[test]
fn the_clean_up_switch_parses_or_runs_every_pass() {
    let all = super::bitcode::opt::ALL;
    assert_eq!(parse_shader_opt(None), all);
    assert_eq!(parse_shader_opt(Some("0")), 0);
    assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
    assert_eq!(parse_shader_opt(Some("0x1")), 1);
    assert_eq!(parse_shader_opt(Some("0xffffffff")), all);
    assert_eq!(parse_shader_opt(Some("on")), all);
}

#[test]
fn the_loop_limit_switch_parses_or_falls_back() {
    assert_eq!(LOOP_LIMIT, 0);
    assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
    assert_eq!(parse_loop_limit(Some("4096")), 4096);
    assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
    assert_eq!(parse_loop_limit(Some("1")), 1);
    for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
        assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
    }
}

/// Every `VICTORY_*` switch the translator's code reads is either part
/// of the shader cache's key ([`translation_settings`]) or known to
/// leave the emitted code alone: a new switch must be put in one list.
#[test]
fn every_translation_switch_is_in_the_cache_key() {
    // Values listed by `translation_settings` itself.
    const BY_VALUE: &[&str] = &[
        "VICTORY_SHADER_LOOP_LIMIT",
        "VICTORY_GROUP_SYNC",
        "VICTORY_DXIL_OPT",
        "VICTORY_SHADER_OPT",
        // Hardware ray tracing (`hw_rt`, `hw_rt_lift`): ` hw-rt=1` and
        // ` hw-rt-lift=0` when on (the backend only as part of the gate).
        "VICTORY_HW_RT",
        "VICTORY_VK_HW_RT",
        "VICTORY_BACKEND",
        "VICTORY_HW_RT_LIFT",
        // ` hw-rt-min-t=1` when on with lifting (`hw_rt_min_t`).
        "VICTORY_HWRT_MIN_T",
        // T3.4 P4: ` overrides=<hash of the file>` (`overrides::settings_key`).
        "VICTORY_SHADER_OVERRIDES",
        // Wave 13B: ` nan-scrub=1` when on (`lower::nan_scrub::settings_key`).
        "VICTORY_SHADER_NAN_SCRUB",
        // Wave 21A: ` fctrl=<mask>` when not the default (`emit_spirv::options_key`).
        "VICTORY_SHADER_W21A_FCTRL",
        // vk Bug 2: ` early-depth=<rule>` when on (`early_depth_rule`).
        "VICTORY_EARLY_DEPTH",
        "VICTORY_EARLY_DEPTH_COVERAGE_LATE",
        "VICTORY_EARLY_DEPTH_KILL_LATE",
        // ` mul-class-slice=1` unless `=0` (`lower::class_slice::settings_key`).
        "VICTORY_MUL_CLASS_SLICE",
        // ` mul-narrow=1` unless `=0` (`bitcode::legacy::settings_key`).
        "VICTORY_MUL_NARROW",
        // ` pair-turns=1` unless `=0` (`lower::turns::settings_key`).
        "VICTORY_PAIR_TURNS",
        // ` ssa-ir=1` unless `=0` (`ssa::settings_key`, in `emit_spirv::options_key`).
        "VICTORY_SHADER_SSA_IR",
    ];
    // Logging, host checks, test inputs, and the build's own fingerprint.
    const NEUTRAL: &[&str] = &[
        // A diagnostic print of why a descriptor read stops translation.
        "VICTORY_DESC_WHY",
        "VICTORY_WAVE_WHY",
        // Why a traversal loop is not lifted (`rayquery.rs`), printed.
        "VICTORY_HW_RT_WHY",
        "VICTORY_CFG_DUMP_DIR",
        "VICTORY_SHADER_CENSUS",
        "VICTORY_WARP",
        // Set by `tools/runq/gpu-test.sh`; the test build's host gate (`host.rs`) reads it.
        "VICTORY_GPU_LOCK",
        // The card suites' host (`test_host.rs`): D3D12 or Vulkan; tests only.
        "VICTORY_SHADER_TEST_BACKEND",
        "VICTORY_D3D12_DEBUG",
        "VICTORY_DXIL",
        "VICTORY_TRANSLATOR_FINGERPRINT",
        "VICTORY_CONSOLE_DXC",
        "VICTORY_PC_DXC",
        "VICTORY_DIFF_ONLY",
        "VICTORY_EMIT_DUMP",
        "VICTORY_REF_VS",
        "VICTORY_REF_PS",
        // Read by tests only (`pair_turns_tests.rs`).
        "VICTORY_TURNS_DIFF_LIST",
        "VICTORY_TURNS_DIFF_SEEDS",
        "VICTORY_TURNS_DIFF_STEPS",
        // Read by tests only (`record_buffers_tests.rs`, `record_views_tests.rs`).
        "VICTORY_RB_DUMP_IN",
        "VICTORY_RB_DUMP_OUT",
        "VICTORY_D1_SAMPLE",
        // The ignored `rayquery_tests.rs` count over a local shader cache.
        "VICTORY_KNOWN_SHADERS",
        // The ignored `emit_spirv` hot-shader report's containers.
        "VICTORY_HOT_CONTAINERS",
        "VICTORY_HOT_OUT",
    ];
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                walk(&e.path(), out);
            } else if e.path().extension().is_some_and(|x| x == "rs") {
                out.push(e.path());
            }
        }
    }
    let mut files = Vec::new();
    walk(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    let mut found = 0;
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        for (at, _) in text.match_indices("\"VICTORY_") {
            let name: String = text[at + 1..]
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                .collect();
            if name == "VICTORY_" {
                continue; // this test's own search
            }
            found += 1;
            assert!(
                TRANSLATION_SWITCHES.contains(&name.as_str())
                    || BY_VALUE.contains(&name.as_str())
                    || NEUTRAL.contains(&name.as_str()),
                "{name} (read in {}) is in neither TRANSLATION_SWITCHES nor the neutral list",
                file.display()
            );
        }
    }
    assert!(found > TRANSLATION_SWITCHES.len());
    let settings = translation_settings();
    assert!(settings.starts_with("loop-limit="), "{settings}");
}
use super::container::SigElement;
#[cfg(windows)]
use super::shader::Shader;
use super::*;
use crate::native::{ComputeIo, StageIo};

/// Which pixel programs keep the console's early depth test: those whose
/// `DB_SHADER_CONTROL` asks for it and that write neither depth nor
/// stencil, with the switch on (trustno1-coder/VIctory-NVIDIA 41b4a056),
/// less those the guards keep late: a coverage export (PR #2043) and a
/// program that may discard and writes no unordered views
/// (duckey-dev/VIctory-Duckey e762481474). Ported from 96a082ae1.
#[test]
fn early_depth_is_given_where_the_console_tests_before_the_program() {
    let el = |kind| SigElement {
        name: String::new(),
        index: 0,
        kind,
        comp: 0,
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };
    let rule = |on, coverage_late, kill_late| EarlyDepthRule {
        on,
        coverage_late,
        kill_late,
    };
    let all = rule(true, true, true);
    let none = rule(true, false, false);
    let off = rule(false, true, true);
    let target = [el(16)];
    // The title's transparent pass: early Z then late Z, kill, run for
    // no-op colour writes, depth before the program; it writes its depth
    // and motion with atomics (unordered views).
    let glass = 0x1450;
    for r in [all, none] {
        assert_eq!(
            early_depth_of(glass, &target, true, r),
            EarlyDepth::Given,
            "{r:?}"
        );
    }
    assert_eq!(early_depth_of(glass, &target, true, off), EarlyDepth::Off);
    assert_eq!(
        early_depth_of(glass, &target, false, rule(false, false, false)),
        EarlyDepth::Off
    );
    // Plain opaque: depth before the program, no kill, no views written.
    let opaque = 0x1410;
    assert_eq!(
        early_depth_of(opaque, &target, false, all),
        EarlyDepth::Given
    );
    assert_eq!(early_depth_of(opaque, &target, false, off), EarlyDepth::Off);
    // Early Z then late Z alone is the hardware's choice, not the title's.
    assert_eq!(
        early_depth_of(0x50, &target, false, all),
        EarlyDepth::NotAsked
    );
    assert_eq!(early_depth_of(0, &target, false, all), EarlyDepth::NotAsked);
    // A depth or stencil export keeps the late test, whatever the switches.
    for r in [all, none, off] {
        for flag in [1, 2, 4] {
            assert_eq!(
                early_depth_of(glass | flag, &target, true, r),
                EarlyDepth::Exports,
                "{flag} {r:?}"
            );
        }
        for kind in 17..=20 {
            assert_eq!(
                early_depth_of(glass, &[el(16), el(kind)], true, r),
                EarlyDepth::Exports,
                "{kind} {r:?}"
            );
        }
    }
    // A coverage export (MASK_EXPORT_ENABLE or SV_Coverage) keeps the late
    // test with its guard, also where it writes views; without the guard,
    // the early test as before.
    let coverage = [el(16), el(14)];
    for (control, outputs) in [
        (opaque | MASK_EXPORT_ENABLE, &target[..]),
        (opaque, &coverage[..]),
    ] {
        for uavs in [false, true] {
            assert_eq!(
                early_depth_of(control, outputs, uavs, all),
                EarlyDepth::Coverage,
                "{control:#x}"
            );
            assert_eq!(
                early_depth_of(control, outputs, uavs, rule(true, true, false)),
                EarlyDepth::Coverage
            );
            assert_eq!(
                early_depth_of(control, outputs, uavs, none),
                EarlyDepth::Given
            );
            assert_eq!(early_depth_of(control, outputs, uavs, off), EarlyDepth::Off);
        }
    }
    // A program that may discard and writes no unordered views (the
    // dither fade-in) keeps the late test with its guard; one that writes
    // views (glass) keeps the early one; without the guard, early as before.
    let dither = opaque | KILL_ENABLE;
    assert_eq!(dither, glass);
    assert_eq!(
        early_depth_of(dither, &target, false, all),
        EarlyDepth::Discards
    );
    assert_eq!(
        early_depth_of(dither, &target, false, rule(true, false, true)),
        EarlyDepth::Discards
    );
    assert_eq!(
        early_depth_of(dither, &target, true, all),
        EarlyDepth::Given
    );
    assert_eq!(
        early_depth_of(dither, &target, false, none),
        EarlyDepth::Given
    );
    assert_eq!(early_depth_of(dither, &target, false, off), EarlyDepth::Off);
    // A coverage export that may discard counts as a coverage export.
    assert_eq!(
        early_depth_of(dither | MASK_EXPORT_ENABLE, &target, false, all),
        EarlyDepth::Coverage
    );
}

/// The rule's cache-key bits, and [`translation_settings`]' ` early-depth=` part: 7 by
/// default, nothing at all with `VICTORY_EARLY_DEPTH=0` (the key as before, whatever
/// the guards).
#[test]
fn the_early_depth_rule_is_keyed_only_when_on() {
    let rule = |on, coverage_late, kill_late| EarlyDepthRule {
        on,
        coverage_late,
        kill_late,
    };
    assert_eq!(rule(true, true, true).bits(), 7);
    assert_eq!(rule(true, false, true).bits(), 5);
    assert_eq!(rule(true, true, false).bits(), 3);
    assert_eq!(rule(true, false, false).bits(), 1);
    for (c, k) in [(false, false), (false, true), (true, false), (true, true)] {
        assert_eq!(rule(false, c, k).bits(), 0);
    }
    let settings = |on, guards| {
        EARLY_DEPTH_FOR_TESTS.with(|c| c.set(on));
        EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(guards));
        let s = translation_settings();
        EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
        EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(None));
        s
    };
    let on = settings(Some(true), Some((true, true)));
    assert!(on.contains(" early-depth=7"), "{on}");
    assert!(settings(Some(true), Some((false, true))).contains(" early-depth=5"));
    for guards in [Some((true, true)), Some((false, false))] {
        let off = settings(Some(false), guards);
        assert!(!off.contains("early-depth"), "{off}");
        assert_eq!(off, on.replace(" early-depth=7", ""));
    }
}

/// A pixel program whose console code tests depth before it declares
/// the host's early depth-stencil test (ShaderFlags bit 3; SPIR-V
/// `EarlyFragmentTests`) with `VICTORY_EARLY_DEPTH` on, and not with it off
/// nor where the console tests after it; with the guards on, not for a
/// program that may discard and writes no unordered views nor for a
/// coverage export (whose translation is then the one the switch off
/// gives); dxil.dll, where there is one, takes the declaration. Ported
/// from 96a082ae1, plus the direct SPIR-V route.
#[test]
fn the_consoles_early_depth_test_is_declared_with_the_switch() {
    // (spirv: through `emit_spirv`'s capture, as `translate_spirv` lowers)
    let translate = |db_shader_control: u32, on: bool, spirv: bool| {
        EARLY_DEPTH_FOR_TESTS.with(|c| c.set(Some(on)));
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0xF800_180F,
            0x0000_0000, // exp mrt0, v0, v0, v0, v0 done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 1,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let target = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let outputs = signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs,
            prims: vec![],
            mesh_stride: 0,
            geometry: None,
        })
        .unwrap();
        let route = |spirv| {
            if spirv {
                early_depth_counts_spirv()
            } else {
                early_depth_counts()
            }
        };
        let before = route(spirv);
        let (dxil, words) = if spirv {
            let (out, words) = crate::emit_spirv::capture_for_test(&Default::default(), || {
                emit(&c, &native, &p, &st, &io, &res)
            });
            out.unwrap();
            (Vec::new(), words.unwrap().0)
        } else {
            (
                emit(&c, &native, &p, &st, &io, &res).unwrap().dxil,
                Vec::new(),
            )
        };
        let after = route(spirv);
        EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
        (lowered.early_depth, dxil, words, before, after)
    };
    // (This program writes no unordered views.)
    let guarded = |db_shader_control: u32, on: bool, guards: Option<(bool, bool)>| {
        EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(guards));
        let (early, dxil, _, before, after) = translate(db_shader_control, on, false);
        EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(None));
        (early, dxil, before, after)
    };
    let both = Some((true, true));
    // Plain opaque: depth before the program, early Z then late Z, no kill.
    let (given, dxil, before, after) = guarded(0x1410, true, both);
    assert!(given, "asked for and switched on: declared");
    assert!(after[0] > before[0], "counted as given");
    // With kill: the late test for its discards (the dither fade-in).
    let (discards, _, before, after) = guarded(0x1450, true, both);
    assert!(
        !discards,
        "may discard, writes no unordered views: the late test"
    );
    assert!(
        after[4] > before[4],
        "counted as left late for its discards"
    );
    let (kill_early, _, _, _) = guarded(0x1450, true, Some((true, false)));
    assert!(
        kill_early,
        "VICTORY_EARLY_DEPTH_KILL_LATE=0: the early test, as before"
    );
    // A coverage export: the late test, and the translation the switch off gives.
    let (coverage, mask_dxil, before, after) = guarded(0x1510, true, both);
    assert!(!coverage, "a coverage export keeps the late test");
    assert!(
        after[3] > before[3],
        "counted as left late for its coverage"
    );
    let (_, off_dxil, _, _) = guarded(0x1510, false, both);
    assert_eq!(
        mask_dxil, off_dxil,
        "a coverage export's translation changed with the switch"
    );
    let (coverage_early, _, _, _) = guarded(0x1510, true, Some((false, true)));
    assert!(
        coverage_early,
        "VICTORY_EARLY_DEPTH_COVERAGE_LATE=0: the early test, as before"
    );
    let (off, off_opaque, before, after) = guarded(0x1410, false, both);
    assert!(!off, "switched off: the late test, as before");
    assert!(after[1] > before[1], "counted as left late");
    assert_ne!(
        dxil, off_opaque,
        "the declaration is in the DXIL (so in vkpipe's SPIR-V key)"
    );
    let (late, _, _, _) = guarded(0, true, both);
    assert!(!late, "the console tests after the program: the late test");
    // The direct SPIR-V route: `OpExecutionMode %main EarlyFragmentTests` exactly where
    // the flag is, counted apart.
    let early_fragment_tests = |words: &[u32]| {
        let mut at = 5;
        let mut n = 0;
        while at < words.len() {
            let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
            // (OpExecutionMode, mode 9)
            if op == 16 && words.get(at + 2) == Some(&9) {
                assert_eq!(len, 3, "EarlyFragmentTests takes no operands");
                n += 1;
            }
            at += len.max(1);
        }
        n
    };
    EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(both));
    let (given, _, words, before, after) = translate(0x1410, true, true);
    assert!(given);
    assert_eq!(
        early_fragment_tests(&words),
        1,
        "opaque: EarlyFragmentTests"
    );
    assert!(after[0] > before[0], "counted as given on the SPIR-V route");
    crate::emit_spirv::tests::validate_spirv_structure(&words).unwrap();
    crate::emit_spirv::tests::spirv_val(&words);
    for (control, on) in [(0x1410, false), (0x1450, true), (0x1510, true), (0, true)] {
        let (early, _, words, _, _) = translate(control, on, true);
        assert!(!early, "{control:#x} {on}");
        assert_eq!(early_fragment_tests(&words), 0, "{control:#x} {on}: late");
    }
    EARLY_DEPTH_GUARDS_FOR_TESTS.with(|c| c.set(None));
    #[cfg(windows)]
    if let Some(path) = super::validator::Validator::default_path() {
        let mut v = super::validator::Validator::load(Some(&path)).unwrap();
        v.validate(&mut dxil.clone()).unwrap();
        v.validate(&mut mask_dxil.clone()).unwrap();
    }
    let _ = (dxil, mask_dxil);
}

/// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
/// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
/// output signature has SV_StencilRef, and the feature bit
/// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
/// both against the module.
#[test]
fn a_stencil_export_declares_the_stencil_ref_feature() {
    let words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0x7E02_0285,    // v_mov_b32 v1, 5
        0xF800_1883,
        0x0000_0100, // exp mrtz v0, v1, off, off done vm
        0xBF81_0000,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 2,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let el = |name: &str, kind, comp| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp,
        interp: 0,
        row: None,
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };
    let osg1 = container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
    // dxil.dll, where there is one, checks the flags against the module.
    #[cfg(windows)]
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut out.dxil.clone()).unwrap();
    }
    let host = Container::parse(&out.dxil).unwrap();
    let sfi0 = host.part(FourCC::SFI0).unwrap().data;
    let features = u64::from_le_bytes(sfi0.try_into().unwrap());
    assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
}

#[test]
fn immediate_sampler_slots_distinguish_comparison_uses() {
    let words = [
        0xBE81_0380u32, // s_mov_b32 s1, 0
        0xF40C_0000,
        0xFA00_0000, // s_load_dwordx8 s[0:7], s[0:1], null
        0xBE88_0380, // s_mov_b32 s8, 0
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x7E00_02F0, // v_mov_b32 v0, 0.5 (comparison reference)
        0x7E02_02F0, // v_mov_b32 v1, 0.5 (u)
        0x7E04_02F0, // v_mov_b32 v2, 0.5 (v)
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xF080_0108,
        0x0040_0301, // image_sample v3, v[1:2], s[0:7], s[8:11]
        0xF0A0_0108,
        0x0040_0400, // image_sample_c v4, v[0:2], s[0:7], s[8:11]
        0xF0BC_0108,
        0x0040_0500, // image_sample_c_lz v5, v[0:2], s[0:7], s[8:11]
        0xF080_0108,
        0x0040_0601, // image_sample v6, v[1:2], s[0:7], s[8:11]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xF800_180F,
        0x0605_0403, // exp mrt0, v3, v4, v5, v6 done vm
        0xBF81_0000,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 7,
        layout: vec![crate::native::RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![crate::native::UsedResource {
            kind: crate::native::ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let output = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let osg1 = container::signature(&[output], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let out = emit(&c, &native, &p, &st, &io, &res).unwrap();

    let sampler = StaticSampler::from_words([0; 4]);
    let comparison = StaticSampler {
        filter: sampler.filter | 0x80,
        ..sampler
    };
    assert_eq!(out.samplers, [[0; 4]; 2]);
    assert_eq!(out.static_samplers, [sampler, comparison]);
    #[cfg(windows)]
    if let Some(path) = super::validator::Validator::default_path() {
        let mut v = super::validator::Validator::load(Some(&path)).unwrap();
        v.validate(&mut out.dxil.clone()).unwrap();
    }
}

/// A wave64 compute program that writes only EXEC's high dword
/// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask was
/// opaque and keyed by the unchanged low dword, so building its lane bit
/// needed the mask's own value: lowering recursed until the stack
/// overflowed, which takes the whole process down (found by
/// random-input testing). Now that low dword, seen with two high
/// dwords, has no mask, and the instruction fails like any other that
/// cannot be expressed: its result is missing, and only a side effect
/// that uses it would stop the translation.
#[test]
fn an_exec_high_write_does_not_overflow_the_stack() {
    // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
    let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 2,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 0,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let container = crate::dxbc::build(&[]);
    let c = Container::parse(&container).unwrap();
    if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
        assert!(e.to_string().contains("its own value"), "{e}");
    }
}

/// A wave64 compute program: `body`, then a store of v1 to a UAV.
fn stores_v1(body: &[u32]) -> Result<(), ShaderError> {
    use crate::native::RootParam;
    use crate::{ResourceType, RootType, UsedResource};
    // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0
    let mut words = vec![0xBE81_0380, 0xF408_0200, 0xFA00_0000];
    words.extend_from_slice(body);
    // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen;
    // s_endpgm
    words.extend_from_slice(&[0x3406_0082, 0xE070_1000, 0x8002_0103, 0xBF81_0000]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    let container = crate::dxbc::build(&[]);
    let c = Container::parse(&container).unwrap();
    emit(&c, &native, &p, &st, &io, &res).map(|_| ())
}

/// The high dword of a wave64 mask rewritten alone (`s_mov_b32 vcc_hi`
/// or `exec_hi`): lanes 32-63 took the mask the low dword was first
/// written with (the compare's, EXEC's on entry). Now the store refuses;
/// without the write it translates.
#[test]
fn a_mask_whose_high_dword_is_rewritten_is_refused() {
    // v_cmp_eq_u32 vcc, 0, v0; v_mov_b32 v2, 11; v_cndmask_b32 v1, 0, v2, vcc
    let select = [0x7D84_0080, 0x7E04_028B, 0x0202_0480];
    // The same with v_add_co_ci_u32 v1, vcc, 0, v2, vcc.
    let carry = [0x7D84_0080, 0x7E04_028B, 0x5002_0480];
    // v_mov_b32 v1, 7
    let mov = [0x7E02_0287];
    for body in [&select[..], &carry, &mov] {
        stores_v1(body).unwrap();
    }
    // s_mov_b32 vcc_hi, 0 after the compare.
    let select_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x0202_0480];
    let carry_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x5002_0480];
    // s_mov_b32 exec_hi, 0; v_mov_b32 v1, 7, then the same after
    // s_mov_b64 s[2:3], exec.
    let exec_hi = [0xBEFF_0380, 0x7E02_0287];
    let exec_hi_saved = [0xBE82_047E, 0xBEFF_0380, 0x7E02_0287];
    for body in [&select_hi[..], &carry_hi, &exec_hi, &exec_hi_saved] {
        assert!(stores_v1(body).is_err(), "{body:x?}");
    }
}

/// `ds_bpermute_b32` stores nothing: each lane reads the lane its address
/// names. It stopped as "LDS the program does not allocate" (sticky lips)
/// or "an LDS operation" (the checkerboard shadow masks).
#[test]
fn a_backward_permute_reads_the_lane_its_address_names() {
    // v_mov_b32 v2, 11; ds_bpermute_b32 v1, v0, v2
    stores_v1(&[0x7E04_028B, 0xDACC_0000, 0x0100_0200]).unwrap();
}

/// A carry-in reading a join of compares after a divergent branch. A
/// lane that skipped the inner compare has VCC clear there (VOPC clears
/// inactive lanes), not the first compare's bit, so the join is no
/// per-lane phi: lowering refuses it.
#[test]
fn a_carry_in_from_a_divergent_join_is_refused() {
    let body = [
        0x7E04_028B, // v_mov_b32 v2, 11
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE82_376A, // s_andn1_saveexec_b64 s[2:3], vcc
        0xBF88_0001, // s_cbranch_execz 1
        0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
        0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
        0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
    ];
    let e = stores_v1(&body).unwrap_err().to_string();
    assert!(e.contains("a carry-in from an untracked mask"), "{e}");
}

/// A pixel shader writing a constant colour.
#[cfg(windows)]
fn constant_color() -> Vec<u8> {
    let mut s = Shader::new(true);
    s.outputs.push(SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    });
    let b = s.entry;
    for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
        let args = [
            s.m.i32(0),
            s.m.i32(0),
            s.m.i8(c as u8),
            s.m.f32(v.to_bits()),
        ];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b, super::bitcode::Term::Ret);
    s.finish()
}

#[test]
#[cfg(windows)]
fn gpu_stub_pipeline_is_created() {
    let Ok(host) = super::host::Host::new(false) else {
        eprintln!("no SM 6.6 device; skipped");
        return;
    };
    let ps = super::HostShader {
        stage: crate::HwStage::Ps,
        dxil: constant_color(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    };
    let file = |var: &str, stage| {
        std::env::var(var).ok().map(|p| super::HostShader {
            stage,
            dxil: std::fs::read(p).unwrap(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        })
    };
    let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
    let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
        .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut vs.dxil.clone()).unwrap();
    }
    host.pipeline(&vs, &ps).unwrap();
    // The runtime checks the container hash: no hash or a wrong one is
    // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
    // value; ours works with older ones too.)
    let mut wrong = ps.dxil[4..20].to_vec();
    wrong[0] ^= 1;
    for digest in [&[0u8; 16][..], &wrong] {
        let mut other = ps.clone();
        other.dxil[4..20].copy_from_slice(digest);
        assert!(
            host.pipeline(&vs, &other).is_err(),
            "digest {digest:02x?} accepted"
        );
    }
}

#[test]
#[cfg(windows)]
fn constant_color_validates() {
    let mut c = constant_color();
    let path = super::validator::Validator::default_path();
    let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
        eprintln!("no dxil.dll; skipped");
        return;
    };
    let ours = c[4..20].to_vec();
    v.validate(&mut c).unwrap();
    assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
}

/// A pixel shader interpolating at sample positions (PERSP_SAMPLE
/// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
/// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
/// whenever an input is interpolated per sample.
#[test]
fn sample_interpolated_inputs_set_psv_sample_frequency() {
    let words = [
        0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
        0xF800_180F,
        0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
        0xBF81_0000,
    ];
    let psv_of = |input_addr: u32| {
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, usage| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage,
            half: false,
        };
        let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
        let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
        let bytes =
            crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks PSV0 against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = super::Container::parse(&out.dxil).unwrap();
        host.part(super::FourCC::PSV0).unwrap().data.to_vec()
    };
    // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
    let center = psv_of(1 << 1);
    assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
    let sample = psv_of(1 << 0);
    assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
}

/// A pixel shader reading channel z of an input whose element starts at
/// w. Looking the channel up subtracted the element's first channel
/// before checking the channel lies in it, so in a build with overflow
/// checks (tests, debug) any read below an element that starts at z or
/// w panicked, whichever row it was in (found by random-input testing).
#[test]
fn reading_a_channel_below_an_input_element_does_not_underflow() {
    // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
    let words = [0xC80E_0202u32, 0xBF81_0000];
    let native = super::NativeProgram {
        stage: super::HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: crate::native::StageIo::Ps {
            inputs: vec![crate::native::PsInput {
                usage: crate::native::Usage::Generic,
                row: 0,
                mask: 0b1000,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let w_only = SigElement {
        name: "TEXCOORD".into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 3,
        cols: 1,
        usage: 0,
        half: false,
    };
    let isg1 = super::container::signature(&[w_only], true);
    let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
    let c = super::Container::parse(&bytes).unwrap();
    let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    // Translated or refused with a reason; it must not panic.
    let _ = super::emit(&c, &native, &p, &st, &io, &res);
}

#[test]
fn gpu_valu_div_f32_sequence_executes_on_gpu() {
    let words: &[u32] = &[
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x340E_0083, // v_lshlrev_b32 v7, 3, v0
        0xE034_1000,
        0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
        0xD56D_6A03,
        0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
        0xD56D_1008,
        0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
        0x7E08_5503, // v_rcp_f32 v4, v3
        0xD54B_0005,
        0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
        0xD54B_0004,
        0x0412_0905, // v_fma_f32 v4, v5, v4, v4
        0x100A_0908, // v_mul_f32 v5, v8, v4
        0xD54B_0006,
        0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
        0xD56F_0004,
        0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
        0xD55F_0001,
        0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0xE070_1000,
        0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 9,
        layout: vec![
            crate::RootParam {
                root: crate::RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            crate::RootParam {
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            crate::UsedResource {
                kind: crate::ResourceType::Srv,
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            crate::UsedResource {
                kind: crate::ResourceType::Uav,
                root: crate::RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo {
            rsrc2: 5 << 1,
            threads: [7, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let l = super::lower::lower(&super::lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        geometry: None,
    })
    .unwrap();
    #[cfg_attr(not(windows), allow(unused_mut, unused_variables))]
    let mut dxil = l.dxil;
    #[cfg(windows)]
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut dxil).unwrap();
    }
    #[cfg(windows)]
    if let Ok(host) = super::host::Host::new(false) {
        let cs = super::HostShader {
            stage: super::HwStage::Cs,
            dxil,
            user_data: l.user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: Vec::new(),
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        };
        let (root, pso) = host.compute_pipeline(&cs).unwrap();
        let inputs: Vec<u32> = [
            7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35,
        ]
        .into_iter()
        .map(f32::to_bits)
        .collect();
        let out = host
            .dispatch(
                &root,
                &pso,
                &super::host::Dispatch {
                    roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                    views: &[
                        super::host::View::Buffer {
                            data: &inputs,
                            stride: super::host::Stride::Raw,
                        },
                        super::host::View::RawUav(64),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
        assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "got {:?}", got);
        assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits());
        assert!(
            (got[2] - 1e-35).abs() <= 1e-40,
            "lane 2 got {:?} ({:#x})",
            got[2],
            out[0][2]
        );
        assert!(
            (got[3] - 10.0).abs() < 1e-5,
            "lane 3 got {:?} ({:#x})",
            got[3],
            out[0][3]
        );
        assert_eq!(out[0][4], 0xFFC0_0000);
        assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits());
        assert!(
            (got[6] - (-1.0)).abs() < 1e-6,
            "lane 6 got {:?} ({:#x})",
            got[6],
            out[0][6]
        );
    }
}
