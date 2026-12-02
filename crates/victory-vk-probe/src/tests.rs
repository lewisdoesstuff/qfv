//! The M0 probes as card tests (run only through gpu-test.sh; see lib.rs).

use crate::ctx::{Ctx, Options};
use crate::{caps, corpus, family, gate, record, report, rt, sparse, validation};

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
fn gpu_v01_caps() {
    let c = ctx(false);
    report("vvl", c.vvl);
    caps::run(&c);
    check("caps", Ok(()));
}

/// A device with VK_EXT_descriptor_heap's feature on: creates, and the
/// validation layer accepts it.
#[test]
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
fn gpu_v01_two_family() {
    let c = ctx(false);
    let r = family::two_family(&c);
    check("two_family", r);
}

#[test]
fn gpu_v01_host_import() {
    let c = ctx(false);
    let a = family::host_import(&c, false);
    let b = family::host_import(&c, true);
    check("host_import", a.and(b));
}

#[test]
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
fn gpu_v03_record() {
    let c = ctx(false);
    let r = record::run(&c);
    check("record", r);
}

#[test]
fn gpu_v03_sparse() {
    let c = ctx(false);
    let r = sparse::run(&c, 950, false)
        .and_then(|()| sparse::run(&c, 128, false))
        .and_then(|()| sparse::run(&c, 950, true));
    check("sparse", r);
}

#[test]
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
