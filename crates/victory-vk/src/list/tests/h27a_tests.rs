//! H27A (`stage_track`): after a pass and the render-target barrier that
//! covers it, the title's UAV barriers drop their graphics source stages,
//! and a graphics-only execution barrier keeps only `DRAW_INDIRECT`. On the
//! card the results are exact and VVL (with `VICTORY_VK_VVL_SYNC=1`,
//! synchronization validation) is clean.
//!
//! Synchronization validation does not follow accesses through buffer
//! device addresses (the root views and every title buffer), only through
//! bound buffers and images. So the hazards it can check here are the
//! copies' (a buffer by handle, images), which only the narrowed barriers
//! order; the dispatches' adds (through an address) are checked by value.

use super::*;
use crate::list::stage_track::G_ONLY;
use crate::sync::{ConsoleBarrier, state};
use vk::AccessFlags2 as A;
use vk::PipelineStageFlags2 as S;

fn uav() -> ConsoleBarrier {
    ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    }
}

fn barriers(r: &Recorder) -> Vec<(S, A, S, A)> {
    r.fence_log
        .iter()
        .filter_map(|e| match *e {
            FenceEv::Barrier(ss, sa, ds, da) => Some((ss, sa, ds, da)),
            _ => None,
        })
        .collect()
}

/// Target 1 (R32_UINT) into the readback buffer at word `at`.
fn copy_target(r: &mut Recorder, w: &World, at: u64) {
    r.copy_image_to_buffer(
        w.back.buffer,
        w.colors[1].image,
        &[vk::BufferImageCopy2::default()
            .buffer_offset(at * 4)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })],
    );
}

#[test]
fn vk_gpu_h27a_compute_after_a_covered_pass_narrows_and_stays_exact() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "h27a-narrow");
    let _ = k.vvl_check();
    let count = counter_pipeline(&w);
    let cnt = args_buffer(dev);
    let n = u64::from(W * H);
    let mut r = w.recorder(dev);
    // A full barrier: the command buffer's earlier work is covered.
    r.barrier(&[ConsoleBarrier::Global {
        sync_before: 0,
        sync_after: 0,
        access_before: 0,
        access_after: 0,
    }]);
    // A pass: the left half drawn.
    setup(&mut r, &w, 0);
    r.draw(3, 1, 0, 0);
    // The title's RT -> copy source barrier: waits for colour output (so
    // for every graphics stage) and makes the colour writes available.
    r.barrier(&[ConsoleBarrier::Transition {
        image: Some(w.colors[1].image),
        buffer: None,
        subresource: 0,
        before: state::RENDER_TARGET,
        after: state::COPY_SOURCE,
    }]);
    let first = barriers(&r).len() + 1;
    // Dispatches adding into one word and copies into one buffer range,
    // a UAV barrier between each: the second copy's write after the
    // first's (a write-after-write sync validation checks) is ordered only
    // by the narrowed barriers.
    r.set_pipeline(&count);
    r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
    r.dispatch(1, 1, 1);
    r.barrier(&[uav()]);
    copy_target(&mut r, &w, 0);
    r.barrier(&[uav()]);
    r.dispatch(1, 1, 1);
    r.barrier(&[uav()]);
    copy_target(&mut r, &w, 0);
    r.barrier(&[uav()]);
    r.dispatch(1, 1, 1);
    // A graphics-only execution barrier (pixel-shader reads before later
    // writes), alone before a copy into the other half of the buffer.
    r.barrier(&[ConsoleBarrier::Transition {
        image: Some(w.colors[0].image),
        buffer: None,
        subresource: 0,
        before: state::PIXEL_SHADER_RESOURCE,
        after: state::UNORDERED_ACCESS,
    }]);
    copy_target(&mut r, &w, n);
    r.barrier(&[uav()]);
    let b = barriers(&r);
    // The render-target barrier (emitted before the first dispatch, a pass
    // having run) waits for colour output as asked.
    let rt = b[first - 1];
    assert!(rt.0.contains(S::COLOR_ATTACHMENT_OUTPUT), "{rt:?}");
    // The four UAV barriers: no graphics stage; compute, transfer and
    // their writes kept; everything after waits and sees them.
    assert_eq!(b.len(), first + 5, "{b:?}");
    for &(ss, sa, ds, da) in &b[first..first + 4] {
        assert!(!ss.intersects(G_ONLY), "{ss:?}");
        assert!(ss.contains(S::COMPUTE_SHADER | S::ALL_TRANSFER), "{ss:?}");
        assert!(sa.contains(A::SHADER_WRITE | A::TRANSFER_WRITE), "{sa:?}");
        assert_eq!(ds, S::ALL_COMMANDS);
        assert_eq!(da, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    // The graphics-only execution barrier: `DRAW_INDIRECT` only.
    let g = b[first + 4];
    assert_eq!((g.0, g.1), (S::DRAW_INDIRECT, A::NONE), "{g:?}");
    w.run(dev, r.finish().unwrap());
    assert_eq!(cnt.words()[0], 3, "three dispatches, one group each");
    let words = w.back.words();
    for half in 0..2 {
        for y in 0..H {
            for x in 0..W / 2 {
                let i = half * n as usize + (y * W + x) as usize;
                assert_eq!(words[i], 0xDEAD_BEEF, "drawn ({x},{y}) copy {half}");
            }
        }
    }
    dev.free(&cnt);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The control for the test above: with `VICTORY_VK_VVL=1
/// VICTORY_VK_VVL_SYNC=1`, the same two copies into one buffer range with
/// no barrier between them are a hazard synchronization validation reports
/// (so a clean run above means the narrowed barriers were checked).
/// Without both, nothing to check.
#[test]
fn vk_gpu_h27a_sync_validation_sees_a_missing_barrier() {
    let sync = std::env::var("VICTORY_VK_VVL").is_ok_and(|v| v == "1")
        && std::env::var("VICTORY_VK_VVL_SYNC").is_ok_and(|v| v == "1");
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "h27a-control");
    let _ = k.vvl_check();
    let mut r = w.recorder(dev);
    copy_target(&mut r, &w, 0);
    copy_target(&mut r, &w, 0);
    w.run(dev, r.finish().unwrap());
    let got = k.vvl_check();
    if sync {
        let e = got.expect_err("synchronization validation reports the missing barrier");
        assert!(e.contains("WRITE_AFTER_WRITE"), "{e}");
        eprintln!(
            "h27a control: sync validation is live: {}",
            &e[..e.len().min(200)]
        );
    }
    w.end(dev);
    let _ = k.vvl_check();
}

/// Off (`barrier_opt_on` false through `StageTrack::emit`'s `on`): the
/// barrier is recorded as asked.
#[test]
fn vk_cpu_h27a_off_records_barriers_as_asked() {
    let mut t = StageTrack::COVERED;
    let want = crate::sync::Tracker::dependency_dirty(&[uav()], true, true, 1).unwrap();
    assert_eq!(t.emit(false, want), (want, Narrow::No));
    assert!(want.0.intersects(G_ONLY));
}
