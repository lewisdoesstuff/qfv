//! On the card: a structure built again in place is not compacted to the size
//! its earlier contents had.

use super::*;
use crate::test_card::{backend, in_vk_with, title, vvl_clean};

/// Triangles of each structure: enough that its compacted size is far below
/// the one it was built with.
const TRIANGLES: usize = 1024;
/// Structures of the first op, past the fewest a compaction pass takes.
const N: u64 = 30;

/// `TRIANGLES` triangles at title address `at`, in the title's quantised
/// positions (which the host decodes into a buffer of its own): a flat grid,
/// or (`volume`) long ones all over a volume.
fn write_mesh(at: usize, volume: bool) {
    let (f, one) = (|x: f32| x.to_bits(), 1.0f32);
    // The header: no bias, the axes in order, a scale of 1.
    let header = [0, 0, 0, 2, f(one), f(one), f(one), 0];
    let vertex = |x: u32, y: u32, z: u32| [x << 8 | y & 0xFF, z << 16 | y >> 8];
    let vertices = (0..TRIANGLES as u32).flat_map(|i| {
        let (x, y) = (i % 32 * 10, i / 32 * 10);
        let (z, far) = if volume { (i * 37 % 101, 400) } else { (0, 8) };
        [
            vertex(x, y, z),
            vertex(x + far, y, z),
            vertex(x, y + far, z),
        ]
    });
    let words = header.into_iter().chain(vertices.flatten());
    for (i, w) in words.enumerate() {
        // SAFETY: the test's own title memory, a megabyte a mesh.
        unsafe { ((at - 0x20) as *mut u32).add(i).write_volatile(w) };
    }
}

fn request(dest_va: u64, vertices: usize) -> OwnedBuild {
    OwnedBuild {
        dest_va,
        source_va: 0,
        is_tlas: false,
        is_rehydrate: false,
        flags: 0,
        num_descs: 1,
        instance_descs_va: 0,
        geometries: vec![OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: 0,
            index_format: 0,
            vertex_format: TITLE_QUANT24_VFMT,
            index_count: 0,
            vertex_count: TRIANGLES as u32 * 3,
            index_buffer: 0,
            vertex_buffer: vertices as u64,
            vertex_stride: 8,
        }],
        postbuild: Vec::new(),
        span: 0,
    }
}

#[test]
fn gpu_vk_a_blas_built_again_in_place_is_not_compacted_to_its_old_size() {
    if !in_vk_with(&[("VICTORY_VK_HW_RT", "1")]) {
        return;
    }
    let b = backend();
    if !rt::supported(&b.dev) || !rt::compact_on() {
        eprintln!("SKIPPED: no ray tracing on this card");
        return;
    }
    let m = manager().expect("a structure builder");
    let (flat, volume) = (title() + 0x100, title() + (1 << 20));
    write_mesh(flat, false);
    write_mesh(volume, true);
    let va = |i: u64| 0x6000_0000_0000 + i * 0x10_0000;
    let handle = b.submit.handle();
    // One op in a list of its own, run to its end; what it kept.
    let run = |builds: Vec<OwnedBuild>| -> RtKeep {
        let keep = RtKeep::new(b);
        let mut op = Some(VkRtOp::Build(builds));
        let mut snap = b.addr();
        let ran = handle.run_item_ex(QueueKind::Graphics, GpuEpoch::default(), &mut |_, cb| {
            if let Some(op) = op.take() {
                m.execute_op(&mut snap, cb, &keep, op);
            }
        });
        let (_, _, epoch) = ran.expect("the op runs");
        assert!(handle.wait_epoch(epoch, 10_000_000_000).expect("the card"));
        keep
    };
    let at = |i: u64| -> Arc<Owned> {
        let map = m.as_map.read().unwrap();
        map.get(&va(i)).expect("built").accel.clone()
    };
    // The structures, their sizes asked for; before the sizes are read, the
    // title builds the first one again: the same shape, so in place.
    let first = run((0..N).map(|i| request(va(i), flat)).collect());
    let before: Vec<Arc<Owned>> = (0..N).map(at).collect();
    let second = run(vec![request(va(0), volume)]);
    assert!(Arc::ptr_eq(&at(0), &before[0]), "in place");
    drop(first);
    drop(second);
    let queued = m.compact_queue.lock().unwrap().len() as u64;
    assert_eq!(queued, N - 1, "all but the first");
    // One built again once its size is queued.
    m.compact_queue
        .lock()
        .unwrap()
        .iter()
        .find(|(c, _)| c.va == va(1))
        .expect("queued")
        .0
        .src
        .built_again();
    // Any op compacts what is queued.
    drop(run(vec![request(va(N), flat)]));
    for i in 0..2 {
        assert!(Arc::ptr_eq(&at(i), &before[i as usize]), "structure {i}");
    }
    for i in 2..N {
        assert!(at(i).size() < before[i as usize].size(), "structure {i}");
    }
    vvl_clean();
}
