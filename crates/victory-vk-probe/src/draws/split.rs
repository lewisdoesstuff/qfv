//! Whether work moved out of the mesh programs pays (gates G3 and G4b of the
//! GPU scaling plan, 12-22), with programs of our own:
//!
//! - [`mesh_split`]: draws of a title's shape (108 vertices and 86 triangles a
//!   meshlet, outputs declared for 128 of each) whose vertices come after a
//!   chain of dependent reads. The same with the chain walked by a compute
//!   program ahead of the pass, also in pieces of 64 vertices; and with whole
//!   vertices made by it, drawn by a vertex program.
//! - [`packed`]: many long compute programs, a few groups each: as groups of
//!   64 threads, or 4 or 16 of those in one group (which one shader core runs).
//! - [`overlap`]: whether a draw starts while an earlier dispatch still runs,
//!   with no barrier between them, and what going back and forth costs.

use ash::vk;

use super::{CodePush, First, PIXEL, Rig, grow, module};
use crate::ctx::{Ctx, bytes_of};
use crate::scaling::{ROUNDS, table};
use crate::spv::{draws as programs, split as spv};

/// `shaders/split.hlsl.txt`'s.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    place: u32,
    pixel: u32,
    verts: u32,
    prims: u32,
    addr: u64,
    mask: u32,
    reads: u32,
    colour: [f32; 4],
    first: u32,
    whole: u32,
    out: u64,
}

/// `shaders/pack.comp.txt`'s.
#[repr(C)]
#[derive(Clone, Copy)]
struct PackPush {
    out: u64,
    rows: u64,
    mask: u32,
    reads: u32,
    seed: u32,
    y: f32,
}

/// A title's meshlet, on average.
const VERTS: u32 = 108;
const PRIMS: u32 = 86;
/// One of two pieces of it: they share some vertices.
const PIECE: (u32, u32) = (60, 43);

/// Draws of a frame by meshlets a draw, counted in a title's frame:
/// `(meshlets, draws)`, a bucket's mean size.
const HISTOGRAM: [(u32, u32); 9] = [
    (1, 2646),
    (2, 1061),
    (4, 985),
    (7, 767),
    (12, 570),
    (23, 318),
    (45, 188),
    (88, 71),
    (175, 31),
];

/// The sizes of a third of a frame's draws, in a mixed order.
fn mixed_draws() -> Vec<u32> {
    let mut left: Vec<(u32, u32)> = HISTOGRAM.iter().map(|&(m, n)| (m, n / 3)).collect();
    let total: u32 = left.iter().map(|b| b.1).sum();
    let mut out = Vec::with_capacity(total as usize);
    let mut s = 0x9e37_79b9u32;
    for n in (1..=total).rev() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        let mut at = s % n;
        for b in &mut left {
            if at < b.1 {
                b.1 -= 1;
                out.push(b.0);
                break;
            }
            at -= b.1;
        }
    }
    out
}

fn compute(
    c: &Ctx,
    layout: vk::PipelineLayout,
    spv: &[u32],
    name: &std::ffi::CStr,
    threads: Option<u32>,
) -> Result<vk::Pipeline, String> {
    let d = &c.device;
    let m = module(c, spv)?;
    let entry = [vk::SpecializationMapEntry::default().constant_id(1).size(4)];
    let data = threads.unwrap_or(0).to_le_bytes();
    let spec = vk::SpecializationInfo::default()
        .map_entries(&entry)
        .data(&data);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(m)
        .name(name);
    if threads.is_some() {
        stage = stage.specialization_info(&spec);
    }
    let ci = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    // SAFETY: valid create info; the module goes after the pipeline is made.
    let p = unsafe {
        let p = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
        d.destroy_shader_module(m, None);
        p
    }
    .map_err(|(_, e)| format!("compute pipeline: {e}"))?;
    Ok(p[0])
}

/// A compute program's writes, for the reads of `stage`.
fn after_compute(c: &Ctx, cb: vk::CommandBuffer, stage: vk::PipelineStageFlags2) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(stage)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
    // SAFETY: recording outside a pass.
    unsafe {
        c.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
    };
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    /// All reads in a mesh program that declares 128 vertices.
    Today,
    /// The same in pieces of 64, each reading for itself.
    HalvesOwn,
    /// Compute walks the chain; the mesh program reads its result, and then
    /// makes this many of the reads itself.
    Record(u32),
    /// That in pieces of 64.
    Halves(u32),
    /// Compute makes the vertices; a vertex program reads them.
    Expand,
    /// The compute part alone, with the barrier after it.
    GatherAlone,
    ExpandAlone,
}

/// One pass of draws of a title's meshlets, the compute ahead of it
/// included. ns a meshlet.
pub fn mesh_split(c: &Ctx) -> Result<(), String> {
    const FAR: u64 = 512 << 20;
    /// (name, shared and own reads, rows they are in)
    const READS: [(&str, u32, u32, u64); 3] = [
        ("2+3 near", 2, 3, (8 << 20) / 16),
        ("2+3 far", 2, 3, FAR / 16),
        ("4+8 far", 4, 8, FAR / 16),
    ];
    let mut mixes: Vec<(String, Vec<u32>)> = [1u32, 8, 32]
        .map(|n| (format!("{n} a draw"), vec![n; (16_384 / n) as usize]))
        .into();
    mixes.push(("title's mix".into(), mixed_draws()));
    let most = mixes
        .iter()
        .map(|m| m.1.iter().sum::<u32>())
        .max()
        .unwrap_or(0);
    let d = &c.device;
    let r = Rig::sized(c, size_of::<Push>())?;
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let rows_buf = c.buffer(FAR, storage, local)?;
    let made = c.buffer(u64::from(most) * u64::from(VERTS) * 96, storage, local)?;
    let index_bytes = u64::from(most) * u64::from(PRIMS) * 12;
    let indices = c.buffer(
        index_bytes,
        vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        local,
    )?;
    let staging = c.buffer(
        index_bytes,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let words = staging.words().iter_mut();
    let wanted = (0..most).flat_map(|m| {
        (0..PRIMS).flat_map(move |t| {
            let a = m * VERTS + t * (VERTS - 3) / (PRIMS - 1);
            [a, a + 1, a + 2]
        })
    });
    words.zip(wanted).for_each(|(w, v)| *w = v);
    c.once(|cb| {
        // SAFETY: recording; ours, of these sizes.
        unsafe {
            d.cmd_fill_buffer(cb, rows_buf.buffer, 0, vk::WHOLE_SIZE, 0);
            let all = [vk::BufferCopy::default().size(index_bytes)];
            d.cmd_copy_buffer(cb, staging.buffer, indices.buffer, &all);
        }
        c.barrier(cb);
    })?;
    let gather = compute(c, r.layout, spv::GATHER, c"gather", None)?;
    let expand = compute(c, r.layout, spv::EXPAND, c"expand", None)?;
    let shapes = [
        (
            "13 slots",
            programs::FRAG12,
            [
                spv::TODAY12,
                spv::HALVES_OWN12,
                spv::RECORD12,
                spv::HALVES12,
                spv::VERT12,
            ],
        ),
        (
            "8 slots",
            programs::FRAG7,
            [
                spv::TODAY7,
                spv::HALVES_OWN7,
                spv::RECORD7,
                spv::HALVES7,
                spv::VERT7,
            ],
        ),
    ];
    let mut pipes = vec![gather, expand];
    let mut subjects = Vec::new();
    for (shape, frag, code) in shapes {
        let mut p = [vk::Pipeline::null(); 5];
        for (k, (to, code)) in p.iter_mut().zip(code).enumerate() {
            let first = if k == 4 {
                First::Vertex(code)
            } else {
                First::Mesh(code)
            };
            *to = r.pipeline(c, first, frag, (0, 0), false)?;
        }
        pipes.extend(p);
        for (name, arm, pipe) in [
            ("today", Arm::Today, p[0]),
            ("pieces of 64, own reads", Arm::HalvesOwn, p[1]),
            ("gather", Arm::Record(0), p[2]),
            ("gather, 1 read left", Arm::Record(1), p[2]),
            ("gather, pieces of 64", Arm::Halves(0), p[3]),
            ("gather, pieces of 64, 1 read left", Arm::Halves(1), p[3]),
            ("compute makes the vertices", Arm::Expand, p[4]),
        ] {
            subjects.push((format!("{shape}: {name}"), arm, pipe));
        }
    }
    let null = vk::Pipeline::null();
    subjects.push(("(gather alone)".into(), Arm::GatherAlone, null));
    subjects.push(("(making vertices alone)".into(), Arm::ExpandAlone, null));
    let mut columns = Vec::new();
    for read in READS {
        for (name, draws) in &mixes {
            columns.push((format!("{}, {name}", read.0), read, draws));
        }
    }
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = subjects
        .iter()
        .map(|s| (s.0.clone(), vec![Vec::new(); columns.len()]))
        .collect();
    for round in 0..=ROUNDS as u32 {
        for (row, (name, arm, pipe)) in rows.iter_mut().zip(&subjects) {
            for (k, (column, (_, shared, own, span), draws)) in columns.iter().enumerate() {
                let total: u32 = draws.iter().sum();
                let (pieces, size, left) = match arm {
                    Arm::HalvesOwn => (2, PIECE, 0),
                    Arm::Halves(l) => (2, PIECE, *l),
                    Arm::Record(l) => (1, (VERTS, PRIMS), *l),
                    _ => (1, (VERTS, PRIMS), 0),
                };
                let ahead = match arm {
                    Arm::Today | Arm::HalvesOwn => None,
                    Arm::Expand | Arm::ExpandAlone => Some(expand),
                    _ => Some(gather),
                };
                let mut push = Push {
                    place: PIXEL,
                    // (other rows each round)
                    pixel: round * most,
                    verts: size.0,
                    prims: size.1,
                    addr: rows_buf.address,
                    mask: *span as u32 - 1,
                    reads: shared | (own - left) << 8 | left << 16,
                    colour: [0.0; 4],
                    first: 0,
                    whole: VERTS,
                    out: made.address,
                };
                let put = |cb, push: &Push| {
                    // SAFETY: recording; the layout has the range.
                    unsafe {
                        d.cmd_push_constants(
                            cb,
                            r.layout,
                            vk::ShaderStageFlags::ALL,
                            0,
                            bytes_of(push),
                        )
                    };
                };
                r.meter.name(format!("{name} | {column}"));
                let t = r.meter.ms(c, |cb| {
                    if let Some(p) = ahead {
                        put(cb, &push);
                        // SAFETY: recording; live pipeline.
                        unsafe {
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                            d.cmd_dispatch(cb, total, 1, 1);
                        }
                        let to = if *arm == Arm::Expand {
                            vk::PipelineStageFlags2::VERTEX_SHADER
                        } else {
                            vk::PipelineStageFlags2::MESH_SHADER_EXT
                        };
                        after_compute(c, cb, to);
                    }
                    if *pipe == null {
                        return;
                    }
                    r.render(c, cb, |cb| {
                        // SAFETY: recording; live pipeline and buffer.
                        unsafe {
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, *pipe);
                            if *arm == Arm::Expand {
                                let at = vk::IndexType::UINT32;
                                d.cmd_bind_index_buffer(cb, indices.buffer, 0, at);
                            }
                        }
                        push.first = 0;
                        for n in draws.iter() {
                            // (a title's draws each have constants of their own)
                            put(cb, &push);
                            // SAFETY: recording; inside the index buffer.
                            unsafe {
                                if *arm == Arm::Expand {
                                    let i = PRIMS * 3;
                                    d.cmd_draw_indexed(cb, n * i, 1, push.first * i, 0, 0);
                                } else {
                                    r.mesh.cmd_draw_mesh_tasks(cb, n * pieces, 1, 1);
                                }
                            }
                            push.first += n;
                        }
                    });
                })?;
                if round > 0 {
                    row.1[k].push(t * 1e6 / f64::from(total));
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0.as_str()).collect();
    table("scaling.mesh_split (ns a meshlet)", &names, &rows);
    for b in [&rows_buf, &made, &indices, &staging] {
        c.free(b);
    }
    r.destroy(c, pipes);
    Ok(())
}

/// [`PROGRAMS`] long programs one after the other with no barrier, each on a
/// few groups of 64 threads: as they are, or packed 4 or 16 to a group. us.
pub fn packed(c: &Ctx) -> Result<(), String> {
    const PROGRAMS: u32 = 64;
    const KIB: [u32; 4] = [4, 16, 48, 96];
    const PACK: [u32; 3] = [1, 4, 16];
    /// Groups of 64 threads a program.
    const GROUPS: [u32; 3] = [16, 64, 256];
    const READS: [u32; 2] = [0, 6];
    const SPAN: u64 = 64 << 20;
    let d = &c.device;
    let r = Rig::sized(c, size_of::<PackPush>())?;
    let out = c.buffer(
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let mut sets = Vec::new();
    for kib in KIB {
        // The programs one by one, or one for all of them.
        let codes: Vec<Vec<u32>> = (0..PROGRAMS)
            .map(|i| grow(spv::PACK, kib * 64, kib * 1000 + i))
            .collect();
        for pack in PACK {
            let pipes = codes
                .iter()
                .map(|code| compute(c, r.layout, code, c"main", Some(64 * pack)))
                .collect::<Result<Vec<_>, _>>()?;
            sets.push((kib, pack, pipes));
        }
    }
    let mut columns = Vec::new();
    for reads in READS {
        for groups in GROUPS {
            columns.push((format!("{groups} groups, {reads} reads"), reads, groups));
        }
    }
    let mut rows = Vec::new();
    for (kib, pack, _) in &sets {
        for own in [true, false] {
            let what = if own { "64 programs" } else { "1 program" };
            rows.push((
                format!("{kib} KiB, {what}, {pack} to a group"),
                vec![Vec::new(); columns.len()],
            ));
        }
    }
    for round in 0..=ROUNDS as u32 {
        for (n, row) in rows.iter_mut().enumerate() {
            let (_, pack, pipes) = &sets[n / 2];
            for (k, (column, reads, groups)) in columns.iter().enumerate() {
                r.meter.name(format!("{} | {column}", row.0));
                let t = r.meter.ms(c, |cb| {
                    for i in 0..PROGRAMS {
                        let push = PackPush {
                            out: out.address,
                            rows: r.data.address,
                            mask: (SPAN / 16) as u32 - 1,
                            reads: *reads,
                            seed: (round * PROGRAMS + i).wrapping_mul(0x9e37),
                            y: 0.5,
                        };
                        let p = pipes[if n % 2 == 0 { i as usize } else { 0 }];
                        // SAFETY: recording; live pipelines and buffers.
                        unsafe {
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                            d.cmd_push_constants(
                                cb,
                                r.layout,
                                vk::ShaderStageFlags::ALL,
                                0,
                                bytes_of(&push),
                            );
                            d.cmd_dispatch(cb, groups.div_ceil(*pack), 1, 1);
                        }
                    }
                })?;
                if round > 0 {
                    row.1[k].push(t * 1e3);
                }
            }
        }
    }
    let names: Vec<&str> = columns.iter().map(|c| c.0.as_str()).collect();
    table("scaling.packed (us in all)", &names, &rows);
    c.free(&out);
    r.destroy(c, sets.into_iter().flat_map(|s| s.2));
    Ok(())
}

/// A dispatch and a pass that share nothing, one after the other with no
/// barrier, against each alone and against both with a barrier between. Then
/// many short ones in turns or grouped. us.
pub fn overlap(c: &Ctx) -> Result<(), String> {
    /// Meshlets of the long pass; it waits for memory.
    const MESHLETS: u32 = 16_384;
    /// Short dispatches and passes.
    const TURNS: u32 = 64;
    let d = &c.device;
    let r = Rig::sized(c, size_of::<Push>())?;
    let out = c.buffer(
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    // Two programs, so that a change of program is there too.
    let codes = [1, 2].map(|i| grow(programs::CODE, 128, i));
    let work = [
        compute(c, r.layout, &codes[0], c"main", None)?,
        compute(c, r.layout, &codes[1], c"main", None)?,
    ];
    let first = First::Mesh(spv::TODAY7);
    let draw = r.pipeline(c, first, programs::FRAG7, (0, 0), false)?;
    // A few subgroups on each shader core, for long: room is left for others.
    let dispatch = |cb: vk::CommandBuffer, which: usize, iters: u32| {
        let push = CodePush {
            out: out.address,
            iters,
            spin: 0,
            y: 0.5,
            pad: 0,
        };
        // SAFETY: recording; live pipeline and buffer.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, work[which]);
            d.cmd_push_constants(cb, r.layout, vk::ShaderStageFlags::ALL, 0, bytes_of(&push));
            d.cmd_dispatch(cb, 70 * 4, 1, 1);
        }
    };
    let pass = |cb: vk::CommandBuffer, meshlets: u32, seed: u32| {
        r.render(c, cb, |cb| {
            let push = Push {
                place: PIXEL,
                pixel: seed,
                verts: VERTS,
                prims: PRIMS,
                addr: r.data.address,
                mask: (super::DATA / 16) as u32 - 1,
                reads: 2 | 3 << 8,
                colour: [0.0; 4],
                first: 0,
                whole: VERTS,
                out: 0,
            };
            // SAFETY: recording; live pipeline.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, draw);
                d.cmd_push_constants(cb, r.layout, vk::ShaderStageFlags::ALL, 0, bytes_of(&push));
                r.mesh.cmd_draw_mesh_tasks(cb, meshlets, 1, 1);
            }
        });
    };
    const LONG: u32 = 2400;
    const SHORT: u32 = 4;
    const FEW: u32 = 128;
    type Case<'a> = (&'a str, Box<dyn Fn(vk::CommandBuffer, u32) + 'a>);
    let turns = |cb: vk::CommandBuffer, seed: u32, fenced: bool| {
        for i in 0..TURNS {
            dispatch(cb, 0, SHORT);
            if fenced {
                c.barrier(cb);
            }
            pass(cb, FEW, seed + i * FEW);
            if fenced {
                c.barrier(cb);
            }
        }
    };
    let cases: Vec<Case<'_>> = vec![
        ("dispatch", Box::new(|cb, _| dispatch(cb, 0, LONG))),
        ("pass", Box::new(|cb, s| pass(cb, MESHLETS, s))),
        (
            "dispatch, pass",
            Box::new(|cb, s| {
                dispatch(cb, 0, LONG);
                pass(cb, MESHLETS, s);
            }),
        ),
        (
            "pass, dispatch",
            Box::new(|cb, s| {
                pass(cb, MESHLETS, s);
                dispatch(cb, 0, LONG);
            }),
        ),
        (
            "dispatch, barrier, pass",
            Box::new(|cb, s| {
                dispatch(cb, 0, LONG);
                c.barrier(cb);
                pass(cb, MESHLETS, s);
            }),
        ),
        (
            "dispatch, dispatch",
            Box::new(|cb, _| {
                dispatch(cb, 0, LONG);
                dispatch(cb, 1, LONG);
            }),
        ),
        (
            "dispatch, barrier, dispatch",
            Box::new(|cb, _| {
                dispatch(cb, 0, LONG);
                c.barrier(cb);
                dispatch(cb, 1, LONG);
            }),
        ),
        (
            "64 short dispatches",
            Box::new(|cb, _| (0..TURNS).for_each(|_| dispatch(cb, 0, SHORT))),
        ),
        (
            "64 short passes",
            Box::new(|cb, s| (0..TURNS).for_each(|i| pass(cb, FEW, s + i * FEW))),
        ),
        (
            "64 short of each, grouped",
            Box::new(|cb, s| {
                (0..TURNS).for_each(|_| dispatch(cb, 0, SHORT));
                (0..TURNS).for_each(|i| pass(cb, FEW, s + i * FEW));
            }),
        ),
        (
            "64 short of each, in turns",
            Box::new(|cb, s| turns(cb, s, false)),
        ),
        (
            "64 short of each, in turns, barriers",
            Box::new(|cb, s| turns(cb, s, true)),
        ),
    ];
    let mut rows: Vec<(String, Vec<Vec<f64>>)> = cases
        .iter()
        .map(|c| (c.0.to_string(), vec![Vec::new()]))
        .collect();
    for round in 0..=ROUNDS as u32 {
        for (row, (name, f)) in rows.iter_mut().zip(&cases) {
            r.meter.name((*name).to_string());
            let t = r.meter.ms(c, |cb| f(cb, round * MESHLETS))?;
            if round > 0 {
                row.1[0].push(t * 1e3);
            }
        }
    }
    drop(cases);
    table("scaling.overlap (us)", &["median"], &rows);
    c.free(&out);
    r.destroy(c, [work[0], work[1], draw]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mix_is_a_third_of_a_frames_draws() {
        let draws = mixed_draws();
        assert_eq!(draws.len() as u32, HISTOGRAM.iter().map(|b| b.1 / 3).sum());
        for (m, n) in HISTOGRAM {
            assert_eq!(draws.iter().filter(|&&d| d == m).count() as u32, n / 3);
        }
        // Not sorted by size.
        assert!(draws[..100].iter().any(|&d| d > 4));
    }

    #[test]
    fn a_meshlets_triangles_use_all_its_vertices() {
        for (verts, prims) in [(VERTS, PRIMS), PIECE] {
            let last = (prims - 1) * (verts - 3) / (prims - 1) + 2;
            assert_eq!(last, verts - 1);
        }
    }
}
