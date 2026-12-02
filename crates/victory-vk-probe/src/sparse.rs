//! V0.3b: sparse buffer binds as the `0x801` section pool would use them: a
//! 64 GiB sparse buffer, N scattered 64 KiB pages of one memory block bound in
//! ONE vkQueueBindSparse, timed on the CPU and to the fence. Then the card
//! writes every page through the buffer's device address, the pages are moved
//! to new places (unbind old + bind new in one batch) and read back, so the
//! data must follow the memory, in queue order.

use std::time::Instant;

use ash::vk;

use crate::ctx::Ctx;
use crate::family::{Fill, FillArgs, expected};
use crate::report;

const PAGE: u64 = 64 << 10;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// `n` distinct page slots in `0..slots`.
fn scatter(
    rng: &mut Rng,
    n: usize,
    slots: u64,
    avoid: &std::collections::HashSet<u64>,
) -> Vec<u64> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let s = rng.next() % slots;
        if !avoid.contains(&s) && seen.insert(s) {
            out.push(s);
        }
    }
    out
}

fn bind(
    c: &Ctx,
    queue: vk::Queue,
    buffer: vk::Buffer,
    binds: &[vk::SparseMemoryBind],
    fence: vk::Fence,
) -> Result<(f64, f64), String> {
    let bb = [vk::SparseBufferMemoryBindInfo::default()
        .buffer(buffer)
        .binds(binds)];
    let info = [vk::BindSparseInfo::default().buffer_binds(&bb)];
    let t0 = Instant::now();
    // SAFETY: our buffer and memory; the fence is unsignalled.
    unsafe { c.device.queue_bind_sparse(queue, &info, fence) }
        .map_err(|e| format!("bind sparse: {e}"))?;
    let call = t0.elapsed().as_secs_f64() * 1e3;
    // SAFETY: our fence.
    unsafe { c.device.wait_for_fences(&[fence], true, 10_000_000_000) }
        .map_err(|e| format!("wait: {e}"))?;
    let done = t0.elapsed().as_secs_f64() * 1e3;
    // SAFETY: our fence.
    unsafe { c.device.reset_fences(&[fence]) }.map_err(|e| e.to_string())?;
    Ok((call, done))
}

/// Latency (ms) of 200 tiny dispatches submitted one at a time on the main
/// queue, each waited for: (max, median). With `on`, a sparse bind is issued
/// on the other queue from another thread after the 20th dispatch.
fn stall_probe(
    c: &Ctx,
    fill: &Fill,
    on: Option<(vk::Queue, vk::Buffer, &[vk::SparseMemoryBind])>,
) -> Result<(f64, f64), String> {
    let target = c.buffer(
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let go = std::sync::atomic::AtomicBool::new(false);
    let mut lat = Vec::new();
    let r: Result<(), String> = std::thread::scope(|s| {
        let h = on.map(|(q, buffer, binds)| {
            let go = &go;
            s.spawn(move || -> Result<(), String> {
                while !go.load(std::sync::atomic::Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                // SAFETY: valid create info.
                let f = unsafe { c.device.create_fence(&vk::FenceCreateInfo::default(), None) }
                    .map_err(|e| e.to_string())?;
                let r = bind(c, q, buffer, binds, f);
                // SAFETY: ours, signalled or failed.
                unsafe { c.device.destroy_fence(f, None) };
                r.map(|_| ())
            })
        });
        for i in 0..200 {
            if i == 20 {
                go.store(true, std::sync::atomic::Ordering::Release);
            }
            let t0 = Instant::now();
            c.once(|cb| {
                fill.record(
                    c,
                    cb,
                    FillArgs {
                        addr: target.address,
                        count: 64,
                        seed: i,
                        stride: 1,
                    },
                )
            })?;
            lat.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        go.store(true, std::sync::atomic::Ordering::Release);
        if let Some(h) = h {
            h.join().map_err(|_| "bind thread panicked".to_string())??;
        }
        Ok(())
    });
    c.free(&target);
    r?;
    let max = lat.iter().copied().fold(0.0, f64::max);
    lat.sort_by(f64::total_cmp);
    Ok((max, lat[lat.len() / 2]))
}

pub fn run(c: &Ctx, pages: usize, use_second_queue: bool) -> Result<(), String> {
    let d = &c.device;
    let size: u64 = 64 << 30;
    if c.props.limits.sparse_address_space_size < size {
        return Err(format!(
            "sparse address space {} GiB < 64",
            c.props.limits.sparse_address_space_size >> 30
        ));
    }
    let queue = if use_second_queue {
        c.queue2.unwrap_or(c.queue)
    } else {
        c.queue
    };
    let tag = format!("sparse{pages}{}", if use_second_queue { "q2" } else { "" });
    let bci = vk::BufferCreateInfo::default()
        .size(size)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        );
    // SAFETY: valid create info.
    let buffer =
        unsafe { d.create_buffer(&bci, None) }.map_err(|e| format!("sparse buffer: {e}"))?;
    // SAFETY: our buffer.
    let req = unsafe { d.get_buffer_memory_requirements(buffer) };
    report(&format!("{tag}.alignment"), req.alignment);
    if req.alignment > PAGE {
        return Err(format!("sparse block {} > 64 KiB", req.alignment));
    }
    let ty = c
        .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .ok_or("no device memory type for the sparse buffer")?;
    // One memory block holding every page (an arena, as victory-mem would hand out).
    let block = pages as u64 * PAGE;
    // SAFETY: valid allocate info.
    let memory = unsafe {
        d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(block)
                .memory_type_index(ty),
            None,
        )
    }
    .map_err(|e| format!("pool memory: {e}"))?;
    // SAFETY: valid create info.
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|e| e.to_string())?;
    // SAFETY: device-address usage.
    let base = unsafe {
        d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    let slots = size / PAGE;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ pages as u64);
    let first = scatter(&mut rng, pages, slots, &Default::default());
    let mk = |at: &[u64], unbind: bool| -> Vec<vk::SparseMemoryBind> {
        at.iter()
            .enumerate()
            .map(|(k, &s)| {
                let mut b = vk::SparseMemoryBind::default()
                    .resource_offset(s * PAGE)
                    .size(PAGE);
                if !unbind {
                    b = b.memory(memory).memory_offset(k as u64 * PAGE);
                }
                b
            })
            .collect()
    };
    // 1. Bind every page, timed (first bind of a fresh buffer).
    let (call, done) = bind(c, queue, buffer, &mk(&first, false), fence)?;
    report(
        &format!("{tag}.first_bind_ms"),
        format!(
            "call {call:.3} fence {done:.3} ({:.2} us/page)",
            done * 1e3 / pages as f64
        ),
    );
    // 2. The card writes 16 words at the start of each page (page index in the seed).
    let fill = Fill::new(c)?;
    c.once(|cb| {
        for (k, &s) in first.iter().enumerate() {
            fill.record(
                c,
                cb,
                FillArgs {
                    addr: base + s * PAGE,
                    count: 16,
                    seed: k as u32,
                    stride: 1,
                },
            );
        }
        c.barrier(cb);
    })?;
    // 3. Move: unbind the old places and bind new ones, one batch, timed (repeat for a median).
    let mut avoid: std::collections::HashSet<u64> = first.iter().copied().collect();
    let mut now = first.clone();
    let mut moves = Vec::new();
    for _ in 0..8 {
        let next = scatter(&mut rng, pages, slots, &avoid);
        let mut binds = mk(&now, true);
        binds.extend(mk(&next, false));
        let (call, done) = bind(c, queue, buffer, &binds, fence)?;
        moves.push((call, done));
        avoid = next.iter().copied().collect();
        now = next;
    }
    moves.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (mc, md) = moves[moves.len() / 2];
    report(
        &format!("{tag}.move_ms_median"),
        format!(
            "call {mc:.3} fence {md:.3} ({} binds, {:.2} us/bind)",
            2 * pages,
            md * 1e3 / (2 * pages) as f64
        ),
    );
    report(
        &format!("{tag}.move_ms_worst"),
        format!("{:.3}", moves.last().map_or(0.0, |m| m.1)),
    );
    // 4. Read the moved pages back: each must hold what was written into its memory page.
    let back = c.buffer(
        pages as u64 * 64,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    c.once(|cb| {
        let regions: Vec<vk::BufferCopy> = now
            .iter()
            .enumerate()
            .map(|(k, &s)| vk::BufferCopy {
                src_offset: s * PAGE,
                dst_offset: k as u64 * 64,
                size: 64,
            })
            .collect();
        // SAFETY: recording; bound pages only.
        unsafe { d.cmd_copy_buffer(cb, buffer, back.buffer, &regions) };
        c.barrier(cb);
    })?;
    let w = back.words();
    let mut wrong = 0;
    for k in 0..pages {
        for i in 0..16 {
            if w[k * 16 + i] != expected(k as u32, i as u32) {
                wrong += 1;
            }
        }
    }
    report(&format!("{tag}.moved_words_wrong"), wrong);
    // 4b. Where the cost comes from: unbind everything, then bind the same number of pages
    //     (a) back where they were (page tables exist), (b) as one contiguous run,
    //     (c) in 2 MiB clusters (32 pages) at scattered places, (d) at fresh scattered places.
    let unbind_now = mk(&now, true);
    bind(c, queue, buffer, &unbind_now, fence)?;
    let mut layouts: Vec<(&str, Vec<u64>)> = vec![("same_places", now.clone())];
    let run_start = (rng.next() % (slots - pages as u64)) & !31;
    layouts.push((
        "contiguous",
        (0..pages as u64).map(|k| run_start + k).collect(),
    ));
    let mut clusters = Vec::new();
    let mut used = std::collections::HashSet::new();
    while clusters.len() < pages {
        let base2m = (rng.next() % (slots / 32)) * 32;
        if !used.insert(base2m) {
            continue;
        }
        for k in 0..32 {
            if clusters.len() < pages {
                clusters.push(base2m + k);
            }
        }
    }
    layouts.push(("clusters_2MiB", clusters));
    layouts.push(("fresh_scatter", scatter(&mut rng, pages, slots, &avoid)));
    for (name, at) in &layouts {
        let (call, done) = bind(c, queue, buffer, &mk(at, false), fence)?;
        let (ucall, udone) = bind(c, queue, buffer, &mk(at, true), fence)?;
        report(
            &format!("{tag}.layout.{name}"),
            format!(
                "bind call {call:.3} fence {done:.3} ms; unbind call {ucall:.3} fence {udone:.3} ms"
            ),
        );
    }
    // 4c. Does a big bind on this queue hold up work on the other queue? Small dispatches on the
    //     main queue, one fence each, timed while the bind runs (and before it, as the baseline).
    if let Some(q2) = c.queue2.filter(|_| use_second_queue) {
        let (base_max, base_med) = stall_probe(c, &fill, None)?;
        let at = scatter(&mut rng, pages, slots, &Default::default());
        let binds = mk(&at, false);
        let (busy_max, busy_med) = stall_probe(c, &fill, Some((q2, buffer, &binds)))?;
        report(
            &format!("{tag}.other_queue_latency_ms"),
            format!(
                "alone: median {base_med:.3} max {base_max:.3}; during a {pages}-page bind: median {busy_med:.3} max {busy_max:.3}"
            ),
        );
        bind(c, q2, buffer, &mk(&at, true), fence)?;
    }
    // Rebind the moved pages for the single-page test below.
    bind(c, queue, buffer, &mk(&now, false), fence)?;
    // 5. Many small batches instead of one (as a per-tile path would do): 1 page a call.
    let t0 = Instant::now();
    let single: Vec<u64> = now.iter().take(64).copied().collect();
    for (k, &s) in single.iter().enumerate() {
        let b = [vk::SparseMemoryBind::default()
            .resource_offset(s * PAGE)
            .size(PAGE)
            .memory(memory)
            .memory_offset(k as u64 * PAGE)];
        bind(c, queue, buffer, &b, fence)?;
    }
    report(
        &format!("{tag}.one_page_per_call_us"),
        format!(
            "{:.1}",
            t0.elapsed().as_secs_f64() * 1e6 / single.len() as f64
        ),
    );
    c.free(&back);
    fill.destroy(c);
    // SAFETY: idle; ours.
    unsafe {
        d.device_wait_idle().map_err(|e| e.to_string())?;
        d.destroy_fence(fence, None);
        d.destroy_buffer(buffer, None);
        d.free_memory(memory, None);
    }
    if wrong > 0 {
        return Err(format!("{wrong} words did not follow their memory"));
    }
    Ok(())
}
