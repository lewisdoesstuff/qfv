//! Sweeps over a folder of real modules (`SSA_CORPUS`, `.spv` files), run by hand.

use super::*;

pub fn corpus() -> Vec<(String, Vec<u32>)> {
    let dir = std::env::var("SSA_CORPUS").expect("SSA_CORPUS");
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_none_or(|x| x != "spv") {
            continue;
        }
        let bytes = std::fs::read(&p).unwrap();
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.push((p.file_stem().unwrap().to_string_lossy().into_owned(), words));
    }
    out.sort();
    out
}

#[test]
#[ignore = "takes a folder of modules"]
fn round_trip() {
    for (name, words) in corpus() {
        let m = read::read(&words).unwrap_or_else(|e| panic!("{name}: {e}"));
        verify::verify(&m).unwrap_or_else(|e| {
            if let Ok(to) = std::env::var("SSA_DUMP") {
                std::fs::write(to, print::program(&m)).unwrap();
            }
            panic!("{name}: {e}")
        });
        let once = write::write(&m);
        let again = read::read(&once).unwrap_or_else(|e| panic!("{name}: again: {e}"));
        verify::verify(&again).unwrap();
        assert_eq!(m.size(), again.size(), "{name}");
        assert!(write::write(&again) == once, "{name}: not stable");
        eprintln!("{name}: {} -> {} words", words.len(), once.len());
    }
}

/// Lifts a folder of containers (`SSA_CONTAINERS`) to SPIR-V as the vk host does on an
/// NVIDIA card, into `SSA_CORPUS`.
#[test]
#[ignore = "takes a folder of containers"]
fn lift() {
    use crate::emit_spirv::{SpirvLayout, SpirvRootViewKind, translate_spirv};
    crate::emit::set_host_max_wave(32);
    crate::emit_spirv::options::set_float_controls(crate::emit_spirv::options::PRESERVE_F32);
    crate::emit::set_host_nvidia(true);
    let from = std::env::var("SSA_CONTAINERS").expect("SSA_CONTAINERS");
    let to = std::env::var("SSA_CORPUS").expect("SSA_CORPUS");
    std::fs::create_dir_all(&to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        let bytes = std::fs::read(&p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        let host = match crate::emit::translate(&bytes) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("{name}: {e}");
                continue;
            }
        };
        let kind = |k: SpirvRootViewKind| move |&r: &u8| (u32::from(r), k);
        let mut root_views: Vec<(u32, SpirvRootViewKind)> = Vec::new();
        root_views.extend(host.root_cbvs.iter().map(kind(SpirvRootViewKind::Cbv)));
        root_views.extend(host.root_srvs.iter().map(kind(SpirvRootViewKind::Srv)));
        root_views.extend(host.root_uavs.iter().map(kind(SpirvRootViewKind::Uav)));
        root_views.sort_unstable();
        root_views.dedup();
        let bda_rooms = root_views
            .iter()
            .enumerate()
            .filter(|&(i, &(_, k))| i < 32 && k != SpirvRootViewKind::Cbv)
            .fold(0u32, |m, (i, _)| m | 1 << i);
        let layout = SpirvLayout {
            user_data_words: host.user_data_dwords().max(1),
            root_views,
            static_samplers: (0..host.samplers.len() as u32).map(|i| (i, i)).collect(),
            bda_rooms,
            image_binding: 2,
            texel_binding: 1,
            cbv_ssbo: true,
            root_cbv_a16: true,
            cbv_vec4: true,
            view_heap_limit: 1_245_184,
            ..Default::default()
        };
        match translate_spirv(&bytes, &layout) {
            Ok((words, wave)) => {
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(format!("{to}/{name}.spv"), bytes).unwrap();
                eprintln!(
                    "{name}: {} words, wave {wave:?}, {:?}",
                    words.len(),
                    host.stage
                );
            }
            Err(e) => eprintln!("{name}: {e}"),
        }
    }
}

/// Writes every module of `SSA_CORPUS` as text, beside it.
#[test]
#[ignore = "takes a folder of modules"]
fn dump() {
    let to = std::env::var("SSA_DUMP").expect("SSA_DUMP");
    std::fs::create_dir_all(&to).unwrap();
    for (name, words) in corpus() {
        let m = read::read(&words).unwrap();
        std::fs::write(format!("{to}/{name}.txt"), print::program(&m)).unwrap();
    }
}

/// Every module runs, and as itself.
#[test]
#[ignore = "takes a folder of modules"]
fn runs() {
    for (name, words) in corpus() {
        let m = read::read(&words).unwrap();
        for seed in 0..3 {
            let r = interp::same(&m, &m, &interp::Setup::new(seed, Some(32)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let events: usize = r.events.iter().map(Vec::len).sum();
            eprintln!(
                "{name}: seed {seed}: {} steps, done {}, {events} events",
                r.steps, r.done
            );
        }
    }
}

/// The passes over every module: verified after each, and the same program for a few made-up
/// inputs. `SSA_OUT`: where to write what they made.
#[test]
#[ignore = "takes a folder of modules"]
fn optimize() {
    let seeds: u64 = std::env::var("SSA_SEEDS").map_or(4, |s| s.parse().unwrap());
    let out = std::env::var("SSA_OUT").ok();
    let modules = corpus();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicUsize::new(0);
    let (total, total_after) = (
        std::sync::atomic::AtomicUsize::new(0),
        std::sync::atomic::AtomicUsize::new(0),
    );
    use std::sync::atomic::Ordering::Relaxed;
    let one = |name: &str, words: &[u32]| -> Result<(), String> {
        let old = read::read(words)?;
        for wave in [None, Some(32)] {
            let mut new = old.clone();
            new.wave_size = wave;
            let ran = passes::run(&mut new, passes::Passes::ALL, true)?;
            for seed in 0..seeds {
                interp::same(&old, &new, &interp::Setup::new(seed, Some(32)))
                    .map_err(|e| format!("seed {seed}: {e}"))?;
            }
            let after = write::write(&new);
            let again = read::read(&after)?;
            verify::verify(&again)?;
            if wave.is_none() {
                let took: std::time::Duration = ran.iter().map(|r| r.took).sum();
                eprintln!(
                    "{name}: {} -> {} words, {} -> {} instructions, {took:?}",
                    words.len(),
                    after.len(),
                    old.size(),
                    new.size()
                );
                total.fetch_add(words.len(), Relaxed);
                total_after.fetch_add(after.len(), Relaxed);
                if let Some(out) = &out {
                    std::fs::create_dir_all(out).unwrap();
                    let bytes: Vec<u8> = after.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(format!("{out}/{name}.spv"), bytes).unwrap();
                }
            }
        }
        Ok(())
    };
    std::thread::scope(|s| {
        for _ in 0..12 {
            s.spawn(|| {
                while let Some((name, words)) = modules.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = one(name, words) {
                        failed.fetch_add(1, Relaxed);
                        eprintln!("FAILED {name}: {e}");
                    }
                }
            });
        }
    });
    eprintln!(
        "all: {} -> {} words",
        total.load(Relaxed),
        total_after.load(Relaxed)
    );
    assert_eq!(failed.load(Relaxed), 0);
}

/// The validation layer finds nothing in what the passes make of the modules
/// (`VICTORY_VK_VVL=1`).
#[test]
#[ignore = "takes a folder of modules"]
fn vk_gpu_what_the_passes_make_is_valid() {
    let Some(kit) = victory_vk::testkit::Kit::for_test() else {
        eprintln!("no Vulkan device (set VICTORY_GPU_LOCK=1); skipped");
        return;
    };
    let modules = corpus();
    let mut bad = 0;
    for (name, words) in &modules {
        let after = optimize_words(words);
        for (what, words) in [("as emitted", words), ("optimized", &after)] {
            if let Err(e) = kit.validate_spirv_module(words) {
                bad += usize::from(what == "optimized");
                eprintln!("{name}, {what}: {e}");
            }
        }
    }
    eprintln!("{} modules, {bad} with errors", modules.len());
    assert_eq!(bad, 0);
}

fn optimize_words(words: &[u32]) -> Vec<u32> {
    optimized(words, &[], Some(32), Passes::ALL).unwrap()
}

/// What the passes save and what they cost, module by module and pass by pass: run it in a
/// release build.
#[test]
#[ignore = "takes a folder of modules"]
fn report() {
    let (mut before, mut after) = ([0; 2], [0; 2]);
    let mut took = std::collections::BTreeMap::<&str, std::time::Duration>::new();
    for (name, words) in corpus() {
        let start = std::time::Instant::now();
        let mut m = read::read(&words).unwrap();
        m.wave_size = Some(32);
        *took.entry("(read)").or_default() += start.elapsed();
        let size = m.size();
        for r in passes::run(&mut m, Passes::ALL, false).unwrap() {
            *took.entry(r.pass.name()).or_default() += r.took;
        }
        let start = std::time::Instant::now();
        verify::verify(&m).unwrap();
        *took.entry("(verify)").or_default() += start.elapsed();
        let start = std::time::Instant::now();
        let new = write::write(&m);
        *took.entry("(write)").or_default() += start.elapsed();
        eprintln!(
            "{name}: {} -> {} words, {size} -> {} instructions",
            words.len(),
            new.len(),
            m.size()
        );
        for (sum, x) in before.iter_mut().zip([words.len(), size]) {
            *sum += x;
        }
        for (sum, x) in after.iter_mut().zip([new.len(), m.size()]) {
            *sum += x;
        }
    }
    let less = |k: usize| 100.0 - 100.0 * after[k] as f64 / before[k] as f64;
    eprintln!(
        "all: {} -> {} words (-{:.1}%), {} -> {} instructions (-{:.1}%)\ntook {:?}: {took:?}",
        before[0],
        after[0],
        less(0),
        before[1],
        after[1],
        less(1),
        took.values().sum::<std::time::Duration>()
    );
}
