//! Ignored checks and reports over local containers (`VICTORY_HOT_CONTAINERS` names those of the
//! hot shader report).

use super::*;

#[test]
#[ignore]
fn corpus_check_eaaf3a4f() {
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::Kit;

    let hashes = [
        "5f534ee8ed14f12f",
        "01cceb8d45b52bf8",
        "9873da147d397d5d",
        "899f64092bf8442a",
        "c2000f6516dcdc3f",
        "726205f726e842e7",
    ];
    let kit = Kit::for_test();
    for h in hashes {
        let path = format!("D:/victory-data/cache/pipelines/containers/{h}.cdxil");
        let bytes = std::fs::read(&path).expect("read cdxil");
        let host = crate::emit::translate(&bytes).expect("DXIL translate failed");
        let vk_root = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            false,
        );
        let layout = SpirvLayout {
            user_data_words: vk_root.user_data_words,
            root_views: vk_root
                .root_views
                .iter()
                .map(|&(r, k)| {
                    (
                        r,
                        match k {
                            RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                            RootViewKind::Srv => SpirvRootViewKind::Srv,
                            RootViewKind::Uav => SpirvRootViewKind::Uav,
                        },
                    )
                })
                .collect(),
            push_base: 0,
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bounded: vk_root.bounded,
            bda_rooms: vk_root.bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: false,
            root_cbv_a16: false,
            cbv_vec4: false,
            view_heap_limit: 1_245_184,
        };
        let (words, wave) = match super::super::translate_spirv(&bytes, &layout) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FALLBACK {h}: {e}");
                continue;
            }
        };
        validate_spirv_structure(&words)
            .unwrap_or_else(|e| panic!("{h}: validate_spirv_structure failed: {e}"));
        if let Some(kit) = kit {
            let _ = kit.compute_spirv(&words, &vk_root);
            if let Err(e) = kit.vvl_check() {
                panic!("{h} (words={} wave={wave:?}): VVL error:\n{e}", words.len());
            }
            eprintln!("OK {h}: words={} wave={wave:?}", words.len());
        }
    }
}

#[test]
#[ignore]
fn corpus_sweep_200() {
    use std::collections::BTreeMap;
    use victory_vk::shader::layout::{RootLayout, RootViewKind};
    use victory_vk::testkit::Kit;

    let kit = Kit::for_test();
    let dir = "D:/victory-data/cache/pipelines/containers";
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .expect("read containers dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cdxil"))
        .collect();
    entries.sort();
    let limit = entries.len().min(300);
    let mut ok = 0usize;
    let mut translate_skip = 0usize;
    let mut emit_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut val_errs: BTreeMap<String, usize> = BTreeMap::new();
    let mut vvl_errs: BTreeMap<String, usize> = BTreeMap::new();

    for path in entries.into_iter().take(limit) {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(host) = crate::emit::translate(&bytes) else {
            translate_skip += 1;
            continue;
        };
        let vk_root = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            true,
        );
        let layout = SpirvLayout {
            user_data_words: vk_root.user_data_words,
            root_views: vk_root
                .root_views
                .iter()
                .map(|&(r, k)| {
                    (
                        r,
                        match k {
                            RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                            RootViewKind::Srv => SpirvRootViewKind::Srv,
                            RootViewKind::Uav => SpirvRootViewKind::Uav,
                        },
                    )
                })
                .collect(),
            push_base: 0,
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bounded: vk_root.bounded,
            bda_rooms: vk_root.bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: false,
            root_cbv_a16: false,
            cbv_vec4: false,
            view_heap_limit: 1_245_184,
        };
        match super::super::translate_spirv(&bytes, &layout) {
            Ok((words, _)) => match validate_spirv_structure(&words) {
                Ok(()) => {
                    if let Some(kit) = kit {
                        if let Err(e) = kit.validate_spirv_module(&words) {
                            let msg = e
                                .lines()
                                .find(|l| {
                                    !l.contains("validation error")
                                        && !l.contains("vkCreateShaderModule")
                                        && !l.trim().is_empty()
                                })
                                .unwrap_or(&e)
                                .chars()
                                .take(100)
                                .collect::<String>();
                            *vvl_errs
                                .entry(format!("{:?}: {msg}", host.stage))
                                .or_default() += 1;
                            continue;
                        }
                    }
                    ok += 1;
                }
                Err(e) => {
                    let key = e.chars().take(80).collect::<String>();
                    *val_errs.entry(key).or_default() += 1;
                }
            },
            Err(e) => {
                let key = e.chars().take(80).collect::<String>();
                *emit_errs.entry(key).or_default() += 1;
            }
        }
    }
    for (k, v) in emit_errs.iter().take(10) {
        eprintln!("  EMIT ERR x{v}: {k}");
    }
    for (k, v) in val_errs.iter().take(10) {
        eprintln!("  VAL  ERR x{v}: {k}");
    }
    for (k, v) in vvl_errs.iter().take(25) {
        eprintln!("  VVL  ERR x{v}: {k}");
    }
    eprintln!(
        "CORPUS VVL SWEEP ({limit} shaders): ok={ok} skip={translate_skip} emit_err={} val_err={} vvl_err={}",
        emit_errs.values().sum::<usize>(),
        val_errs.values().sum::<usize>(),
        vvl_errs.values().sum::<usize>()
    );
}

/// T2.6b: `VICTORY_HOT_CONTAINERS=<a.cdxil>;<b.cdxil>` (console containers):
/// each translated to SPIR-V on a 32-lane host, with the wave form the
/// translation took (`VICTORY_WAVE_WHY=1` says why), the word count and an
/// opcode histogram (barriers, subgroup ops, loops, workgroup memory);
/// `VICTORY_HOT_OUT=<dir>` writes `<name>.spv` there. Nothing runs on a card.
#[test]
#[ignore]
fn hot_shader_report() {
    use std::collections::BTreeMap;
    use victory_vk::shader::layout::{RootLayout, RootViewKind};

    let Ok(list) = std::env::var("VICTORY_HOT_CONTAINERS") else {
        return;
    };
    crate::emit::set_host_max_wave(32);
    for path in list.split(';').filter(|s| !s.is_empty()) {
        let bytes = std::fs::read(path).expect("read container");
        let host = match crate::emit::translate(&bytes) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("{path}: translate failed: {e}");
                continue;
            }
        };
        let vk_root = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            true,
        );
        let layout = SpirvLayout {
            user_data_words: vk_root.user_data_words,
            root_views: vk_root
                .root_views
                .iter()
                .map(|&(r, k)| {
                    (
                        r,
                        match k {
                            RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                            RootViewKind::Srv => SpirvRootViewKind::Srv,
                            RootViewKind::Uav => SpirvRootViewKind::Uav,
                        },
                    )
                })
                .collect(),
            push_base: 0,
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bounded: vk_root.bounded,
            bda_rooms: vk_root.bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: false,
            root_cbv_a16: false,
            cbv_vec4: false,
            view_heap_limit: 1_245_184,
        };
        let (words, wave) = match super::super::translate_spirv(&bytes, &layout) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{path}: SPIR-V failed: {e}");
                continue;
            }
        };
        let mut ops: BTreeMap<u32, usize> = BTreeMap::new();
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16).max(1) as usize;
            *ops.entry(words[i] & 0xffff).or_default() += 1;
            i += n;
        }
        // Names of the opcodes worth a look (SPIR-V 1.6 unified spec).
        let name = |op: u32| match op {
            59 => "OpVariable",
            61 => "OpLoad",
            62 => "OpStore",
            65 => "OpAccessChain",
            224 => "OpControlBarrier",
            225 => "OpMemoryBarrier",
            246 => "OpLoopMerge",
            247 => "OpSelectionMerge",
            249 => "OpBranch",
            250 => "OpBranchConditional",
            251 => "OpSwitch",
            252 => "OpKill",
            245 => "OpPhi",
            166 => "OpLogicalOr",
            167 => "OpLogicalAnd",
            168 => "OpLogicalNot",
            169 => "OpSelect",
            229..=242 => "OpAtomic*",
            333..=366 => "OpGroupNonUniform*",
            4421 => "OpSubgroupBallotKHR",
            4422 => "OpSubgroupFirstInvocationKHR",
            87 | 88 | 89 | 90 | 95 | 96 | 97 | 98 | 99 | 100 | 104 => "OpImage*",
            _ => "",
        };
        let short = std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("x")
            .to_string();
        eprintln!("== {short}: words={} wave={wave:?} histogram:", words.len());
        // (T3.4: the structure checked; float16, narrowed stages)
        if let Err(e) = validate_spirv_structure(&words) {
            eprintln!("   INVALID: {e}");
        }
        eprintln!(
            "   Float16: {} narrow-marker: {}",
            has_capability(&words, CAP_FLOAT16),
            source_extensions(&words)
                .iter()
                .any(|s| s == super::super::options::NARROW_MARKER)
        );
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (&op, &n) in &ops {
            let nm = name(op);
            if !nm.is_empty() {
                *by_name.entry(nm).or_default() += n;
            }
            if (333..=366).contains(&op) {
                eprintln!("   GroupNonUniform op {op}: {n}");
            }
        }
        for (nm, n) in by_name {
            eprintln!("   {nm}: {n}");
        }
        eprintln!("   total instructions: {}", ops.values().sum::<usize>());
        if let Some(dir) = std::env::var_os("VICTORY_HOT_OUT") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("{short}.spv")), b);
        }
    }
}
