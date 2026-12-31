//! The M0 probes as card tests (run only through gpu-test.sh; see lib.rs).

use crate::ctx::{Ctx, Options};
use crate::{caps, corpus, draws, family, gate, record, report, rt, scaling, sparse, validation};

fn ctx(heap: bool) -> Ctx {
    gate();
    match Ctx::new(Options { heap }) {
        Ok(c) => c,
        Err(e) => panic!("no Vulkan context: {e}"),
    }
}

fn check(tag: &str, r: Result<(), String>) {
    let clean = validation(tag);
    match r {
        Ok(()) => report(
            &format!("{tag}.result"),
            if clean {
                "pass"
            } else {
                "pass-with-vvl-errors"
            },
        ),
        Err(e) => {
            report(&format!("{tag}.result"), format!("FAIL: {e}"));
            panic!("{tag}: {e}");
        }
    }
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v01_caps() {
    let c = ctx(false);
    report("vvl", c.vvl);
    caps::run(&c);
    check("caps", Ok(()));
}

/// A device with VK_EXT_descriptor_heap's feature on: creates, and the
/// validation layer accepts it.
#[test]
#[ignore = "hardware probe"]
fn gpu_v01_heap_device() {
    gate();
    let r = Ctx::new(Options { heap: true }).map(|c| {
        report(
            "heap.enabled",
            c.enabled.iter().any(|e| e == "VK_EXT_descriptor_heap"),
        );
        report("heap.feature", c.feats.heap.descriptor_heap != 0);
    });
    check("heap_device", r);
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v01_two_family() {
    let c = ctx(false);
    let r = family::two_family(&c);
    check("two_family", r);
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v01_host_import() {
    let c = ctx(false);
    let a = family::host_import(&c, false);
    let b = family::host_import(&c, true);
    check("host_import", a.and(b));
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v02_corpus() {
    let c = ctx(false);
    let dir =
        std::env::var("VK_PROBE_SPV_DIR").expect("VK_PROBE_SPV_DIR=<dir of .spv from dxil-spirv>");
    let limit = std::env::var("VK_PROBE_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let threads = std::env::var("VK_PROBE_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let out = corpus::run(&c, std::path::Path::new(&dir), limit, threads);
    let mut by_stage: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut ms: Vec<f64> = Vec::new();
    let mut fails = Vec::new();
    for o in &out {
        let e = by_stage.entry(o.stage.clone()).or_default();
        match &o.result {
            Ok(t) => {
                e.0 += 1;
                ms.push(*t);
            }
            Err(err) => {
                e.1 += 1;
                fails.push(format!("{}\t{err}", o.hash));
            }
        }
    }
    ms.sort_by(f64::total_cmp);
    let pct = |p: f64| {
        ms.get(((ms.len() as f64 - 1.0) * p) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    report("corpus.total", out.len());
    report("corpus.created", ms.len());
    report("corpus.failed", fails.len());
    report(
        "corpus.create_ms",
        format!(
            "median {:.2} p90 {:.2} p99 {:.2} max {:.2} sum {:.0} (threads {threads})",
            pct(0.5),
            pct(0.9),
            pct(0.99),
            pct(1.0),
            ms.iter().sum::<f64>()
        ),
    );
    for (stage, (ok, bad)) in &by_stage {
        report(
            &format!("corpus.stage.{stage}"),
            format!("{ok} ok, {bad} failed"),
        );
    }
    for f in fails.iter().take(20) {
        report("corpus.fail", f);
    }
    if let Ok(p) = std::env::var("VK_PROBE_FAILS") {
        let _ = std::fs::write(p, fails.join("\n"));
    }
    check("corpus", Ok(()));
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v03_record() {
    let c = ctx(false);
    let r = record::run(&c);
    check("record", r);
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v03_sparse() {
    let c = ctx(false);
    let r = sparse::run(&c, 950, false)
        .and_then(|()| sparse::run(&c, 128, false))
        .and_then(|()| sparse::run(&c, 950, true));
    check("sparse", r);
}

/// What the way our images are made costs the card (long GPU steps, 12-22).
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_images() {
    let c = ctx(false);
    let r = scaling::images(&c);
    check("scaling_images", r);
}

/// Which places in card memory give an image big pages.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_placement() {
    let c = ctx(false);
    let r = scaling::placement(&c);
    check("scaling_placement", r);
}

/// How often each way of placing an image gets big pages.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_page_luck() {
    let c = ctx(false);
    let r = scaling::page_luck(&c);
    check("scaling_page_luck", r);
}

/// What a dispatch costs the card's front end.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_calls() {
    let c = ctx(false);
    let r = scaling::calls(&c);
    check("scaling_calls", r);
}

/// What a meshlet's declared output costs.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_meshlets() {
    let c = ctx(false);
    let r = draws::meshlets(&c);
    check("scaling_meshlets", r);
}

/// What a stream of draws costs by the length of its mesh programs.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_streams() {
    let c = ctx(false);
    let r = draws::streams(&c);
    check("scaling_streams", r);
}

/// What a meshlet's shared reads cost, in the mesh program and ahead of it.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_ahead() {
    let c = ctx(false);
    let r = draws::ahead(&c);
    check("scaling_ahead", r);
}

/// Gate G3: a mesh draw against the same with its reads made ahead.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_mesh_split() {
    let c = ctx(false);
    let r = draws::split::mesh_split(&c);
    check("scaling_mesh_split", r);
}

/// Gate G3's C7 arm: small groups of long programs packed into large ones.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_packed() {
    let c = ctx(false);
    let r = draws::split::packed(&c);
    check("scaling_packed", r);
}

/// Gate G4b: whether a draw overlaps an earlier dispatch.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_overlap() {
    let c = ctx(false);
    let r = draws::split::overlap(&c);
    check("scaling_overlap", r);
}

/// What 64 KiB pages cost mesh programs.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_mesh_pages() {
    let c = ctx(false);
    let r = draws::mesh_pages(&c);
    check("scaling_mesh_pages", r);
}

/// What a draw and a change of its programs cost.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_draws() {
    let c = ctx(false);
    let r = draws::draws(&c);
    check("scaling_draws", r);
}

/// What a program's length costs.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_code() {
    let c = ctx(false);
    let r = draws::code(&c);
    check("scaling_code", r);
}

/// What a program's first run costs.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_cold() {
    let c = ctx(false);
    let r = draws::cold(&c);
    check("scaling_cold", r);
}

/// What the card-time marks measure, and what barriers cost.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_stamps() {
    let c = ctx(false);
    let r = scaling::stamps(&c);
    check("scaling_stamps", r);
}

/// How often each way of placing a buffer gets big pages.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_buffer_luck() {
    let c = ctx(false);
    let r = scaling::buffer_luck(&c);
    check("scaling_buffer_luck", r);
}

/// What a buffer's declaration in the shader costs its reads.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_declared() {
    let c = ctx(false);
    let r = scaling::declared(&c);
    check("scaling_declared", r);
}

/// What our memory's 64 KiB pages cost the card's reads.
#[test]
#[ignore = "hardware probe"]
fn gpu_scaling_buffers() {
    let c = ctx(false);
    let r = scaling::buffers(&c);
    check("scaling_buffers", r);
}

#[test]
#[ignore = "hardware probe"]
fn gpu_v04_rt() {
    let c = ctx(false);
    let r = rt::run(&c);
    // The spliced title trace programs (local/rt c83967bd8, VICTORY_RT_SPLICE=1, through dxil-spirv), if given.
    let spliced: Result<(), String> = match std::env::var("VK_PROBE_RT_SPV") {
        Ok(list) => list.split(';').filter(|p| !p.is_empty()).try_for_each(|p| {
            let bytes = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
            let (stage, ms) = corpus::create(&c, &bytes, 256)?;
            report(
                "rt.spliced",
                format!("{p}: {stage} pipeline created in {ms:.1} ms"),
            );
            Ok(())
        }),
        Err(_) => Ok(()),
    };
    check("rt", r.and(spliced));
}
