//! What the title's pipelines take in memory (`vkpipe::diet`).

use super::*;

/// The process's working set and private bytes.
fn memory() -> (i64, i64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as i64, c.PagefileUsage as i64)
}

// What a pipeline of a stream takes beside its shaders: many made of the same
// two, as the title makes tens of thousands of a few thousand programs.
#[test]
fn gpu_vk_many_psos_of_few_shaders_take_little_memory() {
    if !in_vk() {
        return;
    }
    backend();
    let (vs, ps) = (
        b"p4 test container: vertex, POSITION and BLENDINDICES".to_vec(),
        b"p4 test container: pixel".to_vec(),
    );
    prime_translation(
        "vertex",
        &vs,
        host(HwStage::Vs, hex(VS_DXIL), 1, vec![], vec![]),
    );
    prime_translation(
        "pixel",
        &ps,
        host(HwStage::Ps, hex(PS_DXIL), 1, vec![], vec![]),
    );
    let elements = [
        element(b"BLENDINDICES\0", 0, 42, 1, 0),
        element(b"POSITION\0", 0, 16, 0, u32::MAX),
    ];
    let stream = rich_stream(&elements, &[(1, bytecode(&vs)), (2, bytecode(&ps))], false);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let make = || {
        let mut p: This = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        p
    };
    const N: usize = 20_000;
    let mut all = Vec::with_capacity(N + 256);
    all.extend((0..256).map(|_| make()));
    let before = memory();
    let t = std::time::Instant::now();
    all.extend((0..N).map(|_| make()));
    let took = t.elapsed();
    let after = memory();
    let each = |a: i64, b: i64| (b - a) / N as i64;
    eprintln!(
        "bytes a PSO: resident {}, private {}; {:.2} us each",
        each(before.0, after.0),
        each(before.1, after.1),
        took.as_secs_f64() * 1e6 / N as f64
    );
    // (2,399 with a state, stages and maps of each one's own.)
    assert!(each(before.0, after.0) < 1200, "too much a PSO");
    for p in all {
        assert_eq!(release(p), 0);
    }
}

/// The translation of the one compute program there are words for: an immediate
/// sampler, and nothing before its part of the push block.
fn prime_compute(container: &[u8]) {
    let sampler = StaticSampler {
        filter: 0x55,
        address: [1, 3, 3],
        mip_lod_bias: 0.0,
        max_anisotropy: 4,
        comparison: 8,
        border: 0,
        min_lod: 0.0,
        max_lod: 8.0,
    };
    let t = host(HwStage::Cs, hex(CS_DXIL), 2, vec![0], vec![sampler]);
    prime_translation("compute", container, t);
}

// With the SPIR-V let go: a new set of formats, a new pipeline of the same
// shaders and the same formats again are the pipelines that they are with it in
// memory, and equal stages and states are one object.
#[test]
fn gpu_vk_pipelines_are_made_with_the_words_let_go() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let (vs, ps, cs) = (
        b"w10b test container: VS_DietVertex".to_vec(),
        b"w10b test container: PS_DietPixel".to_vec(),
        b"w10b test container: CS_DietCompute".to_vec(),
    );
    let (v, p) = (hex(VS_DXIL), hex(PS_DXIL));
    prime_translation("vertex", &vs, host(HwStage::Vs, v, 1, vec![], vec![]));
    prime_translation("pixel", &ps, host(HwStage::Ps, p, 1, vec![], vec![]));
    prime_compute(&cs);
    let elements = [
        element(b"BLENDINDICES\0", 0, 42, 1, 0),
        element(b"POSITION\0", 0, 16, 0, u32::MAX),
    ];
    let stream = rich_stream(&elements, &[(1, bytecode(&vs)), (2, bytecode(&ps))], false);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let make = || {
        let mut p: This = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        p
    };
    let p = make();
    let pso = vk_of(p).expect("a vk PSO");
    let first = graphics(pso, &[28], 0, 1, false).expect("a ticket");
    made(b, first).expect("made");
    let c = compute_pso(&cs);
    let compute = vk_of(c).unwrap().compute_ticket().expect("a ticket");
    made(b, compute).expect("made");

    victory_vk::shader::keep::cool(1 << 40);
    victory_vk::shader::keep::flush_zip();
    for s in pso.stages() {
        assert!(s.spirv.held().is_none(), "{:?}'s words are gone", s.stage);
    }
    let shaders = crate::pipeline::shaders_of(p);
    assert_eq!(shaders[1].program_name().as_deref(), Some("PS_DietPixel"));
    assert!(!shaders[0].is_st_ds() && !shaders[0].resolves_light());

    let second = graphics(pso, &[10], 40, 1, false).expect("a ticket");
    assert_ne!(first, second);
    let m = made(b, second).expect("made of the words read again");
    assert_eq!(m.bind_point, vk::PipelineBindPoint::GRAPHICS);
    assert_eq!((m.push_bytes, m.push[Stage::Pixel as usize].base), (32, 16));
    assert_eq!(graphics(pso, &[28], 0, 1, false), Ok(first));
    victory_vk::shader::keep::cool(1 << 41);
    let q = make();
    let again = vk_of(q).expect("a vk PSO");
    assert_eq!(
        graphics(again, &[28], 0, 1, false),
        Ok(first),
        "one pipeline"
    );
    for (x, y) in pso.stages().iter().zip(again.stages()) {
        assert!(Arc::ptr_eq(x, y), "equal stages are one");
    }
    assert!(std::ptr::eq(pso.state().unwrap(), again.state().unwrap()));
    let d = compute_pso(&cs);
    assert_eq!(vk_of(d).unwrap().compute_ticket(), Some(compute));
    vvl_clean();
    for o in [p, q, c, d] {
        assert_eq!(release(o), 0);
    }
}

// Threads that make pipelines of one stage at the same time leave no words that
// can never go.
#[test]
fn gpu_vk_stages_made_by_threads_at_once_can_all_be_let_go() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let cs = b"w10b test container: a stage made by many at once".to_vec();
    prime_compute(&cs);
    let mut found = None;
    crate::pipeline::each_shader(&mut |s| {
        if s.container == cs {
            found = Some(s.clone());
        }
    });
    let shader = found.expect("primed");
    for round in 0..60u64 {
        let gate = std::sync::Barrier::new(8);
        let kept: Vec<_> = std::thread::scope(|s| {
            let made: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        gate.wait();
                        prepare(b, &shader, Stage::Compute, 0).expect("a stage").0
                    })
                })
                .collect();
            made.into_iter().map(|t| t.join().unwrap()).collect()
        });
        victory_vk::shader::keep::cool((1 << 42) + round * 1000);
        victory_vk::shader::keep::flush_zip();
        for p in &kept {
            assert!(p.spirv.held().is_none(), "round {round}: held for good");
        }
    }
    vvl_clean();
}
