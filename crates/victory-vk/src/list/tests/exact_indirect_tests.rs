//! P1 (`indirect_vis`): the card still sees indirect arguments that earlier
//! commands wrote, and the visibility for them is asked for just before the
//! calls. Run under VVL with sync validation.

use super::*;
use vk::AccessFlags2 as A;
use vk::PipelineStageFlags2 as S;

/// Host memory for argument records and where they are copied from.
fn records(dev: &Device) -> Buf {
    let b = dev
        .buffer(
            4096,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            host(),
        )
        .unwrap();
    b.words().fill(0);
    b
}

/// Whether each barrier recorded so far shows memory to indirect reads.
fn shown(r: &Recorder) -> Vec<bool> {
    r.exact_log
        .iter()
        .map(|(_, _, ds, da)| {
            ds.intersects(S::ALL_COMMANDS | S::DRAW_INDIRECT)
                && da.intersects(A::MEMORY_READ | A::INDIRECT_COMMAND_READ)
        })
        .collect()
}

#[test]
fn vk_gpu_exact_indirect_shows_arguments_only_before_the_call() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "exact-indirect");
    let count = counter_pipeline(&w);
    let args = records(dev);
    args.words()[64..67].copy_from_slice(&[2, 3, 4]);
    let cnt = args_buffer(dev);
    let mut r = w.recorder(dev);
    r.set_pipeline(&count);
    r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
    r.copy_buffer((args.buffer, 0), (args.buffer, 256), 12);
    r.full_barrier();
    r.dispatch(1, 1, 1);
    r.full_barrier();
    r.dispatch(1, 1, 1);
    if indirect_vis::on() {
        let log = shown(&r);
        assert!(log.contains(&false), "split barriers: {log:?}");
        assert!(!log.contains(&true), "nothing reads them yet");
        assert!(r.owed.any());
    }
    // No barrier between: the call pays by itself.
    r.indirect_direct(Indirect::DispatchSingle, (args.buffer, 0), 12, 1, None);
    assert!(!r.owed.any());
    // A barrier right before a call is whole.
    r.full_barrier();
    r.indirect_direct(Indirect::DispatchSingle, (args.buffer, 0), 12, 1, None);
    assert!(!r.owed.any());
    if indirect_vis::on() {
        assert_eq!(shown(&r).iter().filter(|&&s| s).count(), 2);
    }
    let rec = r.finish().unwrap();
    w.run(dev, rec);
    assert_eq!(
        cnt.words()[0],
        2 + 2 * 24,
        "both calls saw the copied record"
    );
    dev.free(&args);
    dev.free(&cnt);
    w.end(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_exact_indirect_ends_a_pass_that_owes_once() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "exact-indirect-pass");
    let args = records(dev);
    args.words()[64..68].copy_from_slice(&[3, 1, 0, 0]);
    // (Another test may have had a pipeline of this handle.)
    indirect_vis::HINTS.forget();
    let mut r = w.recorder(dev);
    r.copy_buffer((args.buffer, 0), (args.buffer, 256), 16);
    r.full_barrier();
    setup(&mut r, &w, 0);
    r.draw(3, 1, 0, 0);
    r.set_scissors(&[half((W / 2) as i32)]);
    // The pass was begun by a plain draw: it ends for the first call only.
    r.indirect_direct(Indirect::Draw, (args.buffer, 0), 16, 1, None);
    assert!(r.pass_open && !r.owed.any());
    r.indirect_direct(Indirect::Draw, (args.buffer, 0), 16, 1, None);
    let passes = |r: &Recorder| {
        let pass = |e: &&FenceEv| matches!(e, FenceEv::Pass);
        r.fence_log.iter().filter(pass).count()
    };
    let first = if indirect_vis::on() { 2 } else { 1 };
    assert_eq!(passes(&r), first);
    // The next pass that begins with this pipeline has paid.
    r.full_barrier();
    r.draw(3, 1, 0, 0);
    assert!(r.pass_open && !r.owed.any());
    r.indirect_direct(Indirect::Draw, (args.buffer, 0), 16, 1, None);
    assert_eq!(passes(&r), first + 1);
    let rec = r.finish().unwrap();
    w.run(dev, rec);
    let p = w.pixels(dev);
    for (x, y) in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)] {
        assert!(drawn(&p, x, y), "({x},{y})");
    }
    dev.free(&args);
    w.end(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_exact_indirect_pays_for_the_command_buffer_before() {
    // The record is copied and fenced in one list, read in the next.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "exact-indirect-lists");
    let count = counter_pipeline(&w);
    let args = records(dev);
    args.words()[64..67].copy_from_slice(&[5, 1, 2]);
    let cnt = args_buffer(dev);
    let mut a = w.recorder(dev);
    a.copy_buffer((args.buffer, 0), (args.buffer, 256), 12);
    a.full_barrier();
    let a = a.finish().unwrap();
    let mut b = w.recorder(dev);
    b.set_pipeline(&count);
    b.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
    b.indirect_direct(Indirect::DispatchSingle, (args.buffer, 0), 12, 1, None);
    let b = b.finish().unwrap();
    let cbs: Vec<_> = [&a, &b]
        .into_iter()
        .flat_map(|r| r.segments.iter())
        .flat_map(|s| s.cbs())
        .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb))
        .collect();
    let d = &dev.device;
    // SAFETY: recorded, ended command buffers of ours; waited for.
    unsafe {
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        let si = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
        d.queue_submit2(dev.queue, &si, fence).unwrap();
        d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        d.destroy_fence(fence, None);
    }
    w.arenas.give_back(a.arena);
    w.arenas.give_back(b.arena);
    assert_eq!(cnt.words()[0], 10);
    dev.free(&args);
    dev.free(&cnt);
    w.end(dev);
    k.vvl_check().unwrap();
}
