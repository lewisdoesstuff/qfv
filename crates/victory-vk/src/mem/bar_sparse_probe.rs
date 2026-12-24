//! Can a sparse buffer be bound to card memory that the CPU maps (ReBAR)?
//!
//! A class C arena ([`super::bar`]) is made whole: the title's block arena
//! takes its full 2.2 GB of card memory, used or not. If a sparse buffer takes
//! `DEVICE_LOCAL | HOST_VISIBLE` memory, the arena can be one buffer (one
//! address, one descriptor range) whose chunks are allocated, mapped and bound
//! as the title hands them out.
//!
//! **RTX 3070 Ti, driver 595.99.02, Linux, validation layer clean (12-24): no.**
//! With any sparse flag, and whatever the usage, `memoryTypeBits` is `0b10`: the
//! card-only type 1. A plain buffer takes type 5 (`DEVICE_LOCAL | HOST_VISIBLE |
//! HOST_COHERENT`) as well. Binding it all the same would be invalid use. That
//! card shows the CPU 246 MiB (ReBAR is off there); run the test where it is on
//! before relying on the answer for such a card. Over card-only memory the
//! granularity is 64 KiB, and one binding of 64 KiB to 32 MiB takes ~0.15 ms in
//! the call and 0.3 to 0.6 ms until it is done; 512 scattered pages take 21 ms.
//!
//! The test prints what the card says (`--nocapture`) and, where it allows the
//! binding, holds it to what the arena would need: the CPU and the card see the
//! same bytes through scattered bindings, an unbound hole reads zero, and a
//! chunk can be bound elsewhere. No card has run that part yet.

use std::time::{Duration, Instant};

use ash::vk;

use super::TITLE_BUFFER_USAGE;
use super::sparse::heap_usage;
use crate::device::Device;
use crate::testkit::Kit;

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
/// The whole arena: far more than a card without ReBAR shows the CPU (256 MiB).
const ARENA: u64 = 2200 * MIB;
/// A chunk: the least that can be placed at an address (`bar::MIN_PLACED`).
const CHUNK: u64 = 32 * MIB;
const PAGE: u64 = 64 * KIB;
const SECOND: u64 = 1_000_000_000;

const BINDING: vk::BufferCreateFlags = vk::BufferCreateFlags::SPARSE_BINDING;
const RESIDENCY: vk::BufferCreateFlags = vk::BufferCreateFlags::from_raw(
    BINDING.as_raw() | vk::BufferCreateFlags::SPARSE_RESIDENCY.as_raw(),
);
const ALIASED: vk::BufferCreateFlags = vk::BufferCreateFlags::from_raw(
    RESIDENCY.as_raw() | vk::BufferCreateFlags::SPARSE_ALIASED.as_raw(),
);

/// A buffer, and what memory it takes.
fn buffer(
    dev: &Device,
    size: u64,
    flags: vk::BufferCreateFlags,
    usage: vk::BufferUsageFlags,
) -> (vk::Buffer, vk::MemoryRequirements) {
    let ci = vk::BufferCreateInfo::default()
        .size(size)
        .flags(flags)
        .usage(usage);
    // SAFETY: valid create info; the caller destroys it.
    unsafe {
        let b = dev.device.create_buffer(&ci, None).expect("a buffer");
        (b, dev.device.get_buffer_memory_requirements(b))
    }
}

/// Memory of `ty`, mapped if the CPU can.
struct Chunk {
    memory: vk::DeviceMemory,
    at: *mut u32,
}

impl Chunk {
    fn new(dev: &Device, ty: u32, size: u64) -> Result<Chunk, vk::Result> {
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        let visible = dev.mem.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        // SAFETY: valid allocate info; fresh host-visible memory, mapped once.
        unsafe {
            let memory = dev.device.allocate_memory(&ai, None)?;
            let at = if visible {
                let whole = vk::WHOLE_SIZE;
                let none = vk::MemoryMapFlags::empty();
                dev.device.map_memory(memory, 0, whole, none)?.cast()
            } else {
                std::ptr::null_mut()
            };
            Ok(Chunk { memory, at })
        }
    }

    fn write(&self, offset: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            // SAFETY: inside the mapped chunk (the callers' offsets).
            unsafe { self.at.add(offset as usize / 4 + i).write_volatile(w) };
        }
    }

    fn read(&self, offset: u64) -> u32 {
        // SAFETY: as in `write`.
        unsafe { self.at.add(offset as usize / 4).read_volatile() }
    }

    fn free(self, dev: &Device) {
        // SAFETY: ours, bound nowhere the card still uses (the callers wait).
        unsafe { dev.device.free_memory(self.memory, None) };
    }
}

/// `size` bytes at `to` of the sparse buffer show `memory` (none: nothing)
/// from `from`.
fn bind(to: u64, size: u64, memory: Option<(&Chunk, u64)>) -> vk::SparseMemoryBind {
    let b = vk::SparseMemoryBind::default()
        .resource_offset(to)
        .size(size);
    match memory {
        Some((c, from)) => b.memory(c.memory).memory_offset(from),
        None => b,
    }
}

/// Binds and waits: the time of the call, and until the card has done it.
fn bind_now(dev: &Device, b: vk::Buffer, binds: &[vk::SparseMemoryBind]) -> (Duration, Duration) {
    let buffers = [vk::SparseBufferMemoryBindInfo::default()
        .buffer(b)
        .binds(binds)];
    let info = [vk::BindSparseInfo::default().buffer_binds(&buffers)];
    let d = &dev.device;
    let _one = dev.transfer_queue.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: our buffer, memory and fence; the queue's lock is held.
    unsafe {
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("a fence");
        let t = Instant::now();
        d.queue_bind_sparse(dev.queues.transfer, &info, fence)
            .expect("vkQueueBindSparse");
        let called = t.elapsed();
        d.wait_for_fences(&[fence], true, 10 * SECOND)
            .expect("the binding is done");
        let done = t.elapsed();
        d.destroy_fence(fence, None);
        (called, done)
    }
}

/// The words the card reads at each of `offsets` of `b`.
fn card_reads(dev: &Device, b: vk::Buffer, offsets: &[u64]) -> Vec<u32> {
    let out = dev
        .buffer(
            offsets.len() as u64 * 4,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("a buffer to read back");
    let copies: Vec<_> = (offsets.iter().zip(0..))
        .map(|(&from, i)| {
            vk::BufferCopy::default()
                .src_offset(from)
                .dst_offset(i * 4)
                .size(4)
        })
        .collect();
    dev.once(|cb| {
        // SAFETY: recording; ranges inside both buffers.
        unsafe { dev.device.cmd_copy_buffer(cb, b, out.buffer, &copies) };
        dev.host_read_barrier(cb);
    })
    .expect("the copy");
    let words = out.words()[..offsets.len()].to_vec();
    dev.free(&out);
    words
}

fn median(mut v: Vec<Duration>) -> f64 {
    v.sort_unstable();
    v[v.len() / 2].as_secs_f64() * 1e6
}

/// The time of a binding by its shape, over `chunk` of [`CHUNK`] bytes.
fn time_binds(dev: &Device, b: vk::Buffer, name: &str, chunk: &Chunk) {
    let pages = |n: u64, size: u64, apart: u64| -> Vec<_> {
        (0..n)
            .map(|i| (256 * MIB + i * apart, size, i * size))
            .collect()
    };
    for (shape, ranges) in [
        ("1 x 64 KiB", pages(1, PAGE, 0)),
        ("1 x 2 MiB", pages(1, 2 * MIB, 0)),
        ("1 x 32 MiB", pages(1, CHUNK, 0)),
        ("16 x 2 MiB apart", pages(16, 2 * MIB, 4 * MIB)),
        ("512 x 64 KiB apart", pages(512, PAGE, 2 * PAGE)),
    ] {
        let to = |bound: bool| -> Vec<_> {
            (ranges.iter())
                .map(|&(at, size, from)| bind(at, size, bound.then_some((chunk, from))))
                .collect()
        };
        let mut times: [Vec<Duration>; 4] = Default::default();
        for _ in 0..25 {
            for (i, bound) in [true, false].into_iter().enumerate() {
                let (call, done) = bind_now(dev, b, &to(bound));
                times[2 * i].push(call);
                times[2 * i + 1].push(done);
            }
        }
        let [call, done, un_call, un_done] = times.map(median);
        eprintln!(
            "  {name} {shape}: bind {call:.0} us in the call, {done:.0} us to done; unbind {un_call:.0} / {un_done:.0} us"
        );
    }
}

#[test]
fn vk_gpu_a_sparse_buffer_takes_card_memory_the_cpu_maps() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let d = &dev.device;
    let f = &dev.feats.core.features;
    if f.sparse_binding == vk::FALSE || f.sparse_residency_buffer == vk::FALSE {
        eprintln!("SKIPPED: no sparse buffers on this card");
        return;
    }
    let bar = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;

    // What the card says.
    for i in 0..dev.mem.memory_type_count {
        let t = dev.mem.memory_types[i as usize];
        let heap = dev.mem.memory_heaps[t.heap_index as usize].size / MIB;
        eprintln!(
            "memory type {i}: heap {} ({heap} MiB) {:?}",
            t.heap_index, t.property_flags
        );
    }
    // The arena's usage, and the least there is: what a buffer takes may
    // depend on it.
    let mut takes = Vec::new();
    for (name, flags) in [
        ("plain", vk::BufferCreateFlags::empty()),
        ("SPARSE_BINDING", BINDING),
        ("BINDING | RESIDENCY", RESIDENCY),
        ("BINDING | RESIDENCY | ALIASED", ALIASED),
    ] {
        for (what, usage) in [
            ("an arena's usage", TITLE_BUFFER_USAGE),
            ("copies only", vk::BufferUsageFlags::TRANSFER_DST),
        ] {
            let (b, req) = buffer(dev, ARENA, flags, usage);
            // SAFETY: ours, bound to nothing.
            unsafe { d.destroy_buffer(b, None) };
            let ty = dev.memory_type(req.memory_type_bits, bar);
            eprintln!(
                "{name}, {what}: memory types {:#b}, alignment {}, CPU-mapped card memory: {ty:?}",
                req.memory_type_bits, req.alignment
            );
            takes.push(ty);
        }
    }
    // SAFETY: a plain query.
    let extensions =
        unsafe { dev.instance.enumerate_device_extension_properties(dev.pdev) }.unwrap_or_default();
    for name in [c"VK_KHR_map_memory2", c"VK_EXT_map_memory_placed"] {
        let has = (extensions.iter()).any(|e| e.extension_name_as_c_str() == Ok(name));
        eprintln!("{}: {has}", name.to_string_lossy());
    }
    let (b, req) = buffer(dev, ARENA, RESIDENCY, TITLE_BUFFER_USAGE);
    assert_eq!(req.alignment, PAGE, "a binding's granularity");
    match dev.memory_type(req.memory_type_bits, bar) {
        Some(ty) => {
            arena_in_mapped_memory(dev, b, ty);
            let c = Chunk::new(dev, ty, CHUNK).expect("CPU-mapped card memory");
            time_binds(dev, b, "CPU-mapped card memory", &c);
            c.free(dev);
        }
        // Not for any usage or flags: nothing in between to rely on.
        None => assert_eq!(takes[2..], [None; 6]),
    }
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let ty = dev.memory_type(req.memory_type_bits, local);
    let c = Chunk::new(dev, ty.expect("card memory"), CHUNK).expect("card memory");
    time_binds(dev, b, "card memory", &c);
    eprintln!(
        "VERDICT: a sparse buffer {} card memory that the CPU maps (a plain one: {})",
        if takes[2].is_some() {
            "takes"
        } else {
            "does NOT take"
        },
        if takes[0].is_some() {
            "takes it"
        } else {
            "does not"
        },
    );
    // SAFETY: ours; every use was waited for.
    unsafe { d.destroy_buffer(b, None) };
    c.free(dev);
    k.vvl_check().unwrap();
}

/// What the arena would need of sparse buffer `b` ([`ARENA`] bytes) over
/// CPU-mapped card memory `ty`.
fn arena_in_mapped_memory(dev: &Device, b: vk::Buffer, ty: u32) {
    let d = &dev.device;
    let heap = dev.mem.memory_types[ty as usize].heap_index;
    let used = || heap_usage(dev, heap).unwrap_or(0);
    // SAFETY: a buffer with the device-address usage.
    let address =
        unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) };
    assert_ne!(address, 0);
    let empty = used();

    let t = Instant::now();
    let chunks: Vec<Chunk> = (0..3)
        .map(|_| Chunk::new(dev, ty, CHUNK).expect("CPU-mapped card memory"))
        .collect();
    let made = t.elapsed() / 3;
    let bound = used();
    eprintln!(
        "heap {heap}: {} MiB in use with the {} MiB buffer, {} with 3 chunks of {} MiB ({:.1} ms each to allocate and map)",
        empty / MIB,
        ARENA / MIB,
        bound / MIB,
        CHUNK / MIB,
        made.as_secs_f64() * 1e3
    );

    // The start, the end, and one chunk in two halves with a hole between.
    let end = ARENA - CHUNK;
    let (left, right, half) = (1024 * MIB, 1100 * MIB, CHUNK / 2);
    let [first, last, split] = &chunks[..] else {
        unreachable!("three chunks")
    };
    bind_now(
        dev,
        b,
        &[
            bind(0, CHUNK, Some((first, 0))),
            bind(end, CHUNK, Some((last, 0))),
            bind(left, half, Some((split, 0))),
            bind(right, half, Some((split, half))),
        ],
    );
    // The CPU writes, the card reads.
    first.write(0, &[0x1111]);
    first.write(CHUNK - 4, &[0x2222]);
    last.write(0, &[0x3333]);
    last.write(CHUNK - 4, &[0x4444]);
    split.write(half - 4, &[0x5555, 0x6666]);
    let at = [
        0,
        CHUNK - 4,
        end,
        ARENA - 4,
        left + half - 4,
        right,
        // Holes.
        CHUNK,
        left + half,
        end - 4,
    ];
    let seen = card_reads(dev, b, &at);
    assert_eq!(
        seen[..6],
        [0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666],
        "the card reads what the CPU wrote"
    );
    if dev.props.sparse_properties.residency_non_resident_strict == vk::TRUE {
        assert_eq!(seen[6..], [0; 3], "a hole reads zero");
    }
    // The card writes, the CPU reads.
    dev.once(|cb| {
        // SAFETY: recording; bound ranges of our buffer.
        unsafe {
            d.cmd_fill_buffer(cb, b, right, 256, 0x7777);
            d.cmd_fill_buffer(cb, b, ARENA - 256, 256, 0x8888);
        }
        dev.host_read_barrier(cb);
    })
    .unwrap();
    assert_eq!((split.read(half), split.read(half + 256)), (0x7777, 0));
    assert_eq!(last.read(CHUNK - 4), 0x8888);
    // One page of a chunk moves to another place, by itself.
    bind_now(
        dev,
        b,
        &[bind(0, PAGE, None), bind(512 * MIB, PAGE, Some((first, 0)))],
    );
    let seen = card_reads(dev, b, &[512 * MIB, 0, CHUNK - 4]);
    assert_eq!((seen[0], seen[2]), (0x1111, 0x2222));
    if dev.props.sparse_properties.residency_non_resident_strict == vk::TRUE {
        assert_eq!(seen[1], 0);
    }

    bind_now(dev, b, &[bind(0, ARENA, None)]);
    for c in chunks {
        c.free(dev);
    }
}
