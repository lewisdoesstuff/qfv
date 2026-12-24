//! What WDDM does to our memory near the card's limit, measured (ignored:
//! run by name through gpu-test.sh, on Windows only; the 12-23 playtest's
//! spill). Allocations of the backend's classes and priorities fill the card,
//! a spike pushes past it and goes away again, and every block's read speed
//! on the card says where its bytes are: card memory reads at hundreds of
//! GB/s, a demoted block at the bus's ~25.

use std::time::{Duration, Instant};

use ash::vk;

use crate::device::Device;
use crate::testkit::Kit;

const MB: u64 = 1 << 20;
/// Bytes read of each block in a measuring pass.
const LOOK: u64 = MB;
/// Slower than this is read over the bus.
const SLOW_GBS: f64 = 45.0;

struct Mem {
    group: &'static str,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

fn make(dev: &Device, group: &'static str, size: u64, prio: f32, host: bool) -> Option<Mem> {
    let d = &dev.device;
    let bci = vk::BufferCreateInfo::default().size(size).usage(
        vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    );
    // SAFETY: valid create info.
    let buffer = unsafe { d.create_buffer(&bci, None) }.ok()?;
    // SAFETY: our buffer.
    let req = unsafe { d.get_buffer_memory_requirements(buffer) };
    let ty = (0..dev.mem.memory_type_count).find(|&i| {
        let f = dev.mem.memory_types[i as usize].property_flags;
        req.memory_type_bits & (1 << i) != 0
            && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) == host
    })?;
    let mut p = vk::MemoryPriorityAllocateInfoEXT::default().priority(prio);
    let mut fl =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut fl)
        .push_next(&mut p);
    // SAFETY: valid allocate info.
    let Ok(memory) = (unsafe { d.allocate_memory(&ai, None) }) else {
        // SAFETY: never bound.
        unsafe { d.destroy_buffer(buffer, None) };
        return None;
    };
    // SAFETY: fresh buffer and memory.
    unsafe { d.bind_buffer_memory(buffer, memory, 0) }.ok()?;
    Some(Mem {
        group,
        buffer,
        memory,
        size,
    })
}

fn drop_mem(dev: &Device, m: Mem) {
    // SAFETY: ours, idle (`once` waits).
    unsafe {
        dev.device.destroy_buffer(m.buffer, None);
        dev.device.free_memory(m.memory, None);
    }
}

/// GB/s of each block's read on the card, in order.
fn speeds(dev: &Device, all: &[Mem], sink: &Mem, turn: u64) -> Vec<f64> {
    let d = &dev.device;
    let n = all.len() as u32;
    let qci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2 * n);
    // SAFETY: valid create info; destroyed below, after `once` waited.
    let pool = unsafe { d.create_query_pool(&qci, None) }.unwrap();
    dev.once(|cb| {
        // SAFETY: recording; every range is inside its buffer.
        unsafe {
            d.cmd_reset_query_pool(cb, pool, 0, 2 * n);
            for (i, m) in all.iter().enumerate() {
                let i = i as u32;
                let len = LOOK.min(m.size);
                let at = (turn * LOOK) % (m.size - len + 1).max(1) / 65536 * 65536;
                dev.barrier(cb);
                d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 2 * i);
                let c = [vk::BufferCopy::default().src_offset(at).size(len)];
                d.cmd_copy_buffer(cb, m.buffer, sink.buffer, &c);
                dev.barrier(cb);
                d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 2 * i + 1);
            }
        }
    })
    .unwrap();
    let mut t = vec![0u64; 2 * all.len()];
    // SAFETY: `once` waited; the pool is ours.
    unsafe {
        d.get_query_pool_results(
            pool,
            0,
            &mut t,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
        .unwrap();
        d.destroy_query_pool(pool, None);
    }
    let ns = f64::from(dev.props.limits.timestamp_period);
    all.iter()
        .enumerate()
        .map(|(i, m)| {
            let dt = (t[2 * i + 1] - t[2 * i]) as f64 * ns;
            LOOK.min(m.size) as f64 / dt.max(1.0)
        })
        .collect()
}

/// Frames that read a little of every block, at ~60 Hz for `secs`.
fn frames(dev: &Device, all: &[Mem], sink: &Mem, secs: f64) -> f64 {
    let d = &dev.device;
    let t0 = Instant::now();
    let (mut n, mut busy) = (0u32, 0.0);
    while t0.elapsed().as_secs_f64() < secs {
        let t = Instant::now();
        dev.once(|cb| {
            for m in all {
                let len = (256 << 10).min(m.size);
                let at = (u64::from(n) * len) % (m.size - len + 1).max(1) / 65536 * 65536;
                let c = [vk::BufferCopy::default().src_offset(at).size(len)];
                // SAFETY: recording; inside both buffers.
                unsafe { d.cmd_copy_buffer(cb, m.buffer, sink.buffer, &c) };
            }
        })
        .unwrap();
        busy += t.elapsed().as_secs_f64() * 1e3;
        n += 1;
        if let Some(rest) = Duration::from_millis(16).checked_sub(t.elapsed()) {
            std::thread::sleep(rest);
        }
    }
    busy / f64::from(n.max(1))
}

/// One line: usage by every meter, and per group the blocks read slowly.
fn say(dev: &Device, what: &str, all: &[Mem], sink: &Mem) -> Vec<usize> {
    let s = speeds(dev, all, sink, 3);
    let b = super::usage(dev);
    let t = Instant::now();
    let _ = crate::platform::wddm_residency(super::device_luid(dev).unwrap());
    let took = t.elapsed();
    let os = crate::platform::os_budget(super::device_luid(dev).unwrap()).unwrap_or_default();
    let w = crate::platform::wddm_residency(super::device_luid(dev).unwrap()).unwrap_or_default();
    let mut groups: std::collections::BTreeMap<&str, (u32, u32, u64, f64)> = Default::default();
    let mut slow = Vec::new();
    for (i, (m, v)) in all.iter().zip(&s).enumerate() {
        let g = groups.entry(m.group).or_default();
        g.0 += 1;
        g.3 += v;
        if *v < SLOW_GBS {
            g.1 += 1;
            g.2 += m.size;
            slow.push(i);
        }
    }
    let g: Vec<String> = groups
        .iter()
        .map(|(k, v)| {
            format!(
                "{k} slow {}/{} {}MB avg {:.0}GB/s",
                v.1,
                v.0,
                v.2 / MB,
                v.3 / f64::from(v.0)
            )
        })
        .collect();
    eprintln!(
        "[{what}] vk {}/{} shared {} | dxgi {}/{} | wddm local={} elsewhere={} demoted={} seg {}/{} ({took:?}) | {}",
        b.device_usage / MB,
        b.device_budget / MB,
        b.host_usage / MB,
        os.usage / MB,
        os.budget / MB,
        w.local / MB,
        w.elsewhere / MB,
        w.elsewhere.saturating_sub(b.host_usage) / MB,
        w.segment_resident / MB,
        w.segment_limit / MB,
        g.join("; ")
    );
    slow
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "fills the card's memory: by name, through gpu-test.sh, on Windows"]
fn vk_gpu_wddm_spill_probe() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let budget = super::budget(dev).device_budget / MB;
    let sink = make(dev, "sink", 4 * MB, 1.0, false).unwrap();
    let mut all = Vec::new();
    let add = |all: &mut Vec<Mem>, g, n: u64, mb: u64, prio, host| {
        for _ in 0..n {
            match make(dev, g, mb * MB, prio, host) {
                Some(m) => all.push(m),
                None => {
                    eprintln!("{g}: allocation refused");
                    break;
                }
            }
        }
    };
    // The playtest's classes: BAR 2,200 MB (1.0), buffers 1.3 GB (0.9),
    // sparse 2.6 GB in 4 MB blocks (0.25), images (0.75) up to `base`.
    add(&mut all, "bar", 1, 2200, 1.0, true);
    add(&mut all, "buf", 80, 16, 0.9, false);
    add(&mut all, "sparse", 650, 4, 0.25, false);
    let base = env("PROBE_BASE_MB", budget - 700);
    while super::budget(dev).device_usage / MB + 16 <= base {
        let n = all.len();
        add(&mut all, "img", 1, 16, 0.75, false);
        if all.len() == n {
            break;
        }
    }
    // Every block written once, so its pages exist.
    dev.once(|cb| {
        for m in &all {
            // SAFETY: recording; our buffers.
            unsafe {
                dev.device
                    .cmd_fill_buffer(cb, m.buffer, 0, vk::WHOLE_SIZE, 1)
            };
        }
    })
    .unwrap();
    eprintln!("frames {:.1} ms", frames(dev, &all, &sink, 2.0));
    say(dev, "base", &all, &sink);
    // The spike: images in 128 MB steps to `peak` over the budget.
    let peak = env("PROBE_PEAK_MB", budget + 600);
    let kept = all.len();
    let mut i = 0;
    while super::budget(dev).device_usage / MB < peak {
        let n = all.len();
        add(&mut all, "spike", 8, 16, 0.75, false);
        if all.len() == n {
            break;
        }
        let ms = frames(dev, &all, &sink, 0.5);
        i += 1;
        say(dev, &format!("spike {i} ({ms:.1} ms)"), &all, &sink);
    }
    let ms = frames(dev, &all, &sink, 5.0);
    say(dev, &format!("held 5 s ({ms:.1} ms)"), &all, &sink);
    // The spike goes, as a save reload or the texture policy would.
    for m in all.drain(kept..).collect::<Vec<_>>() {
        drop_mem(dev, m);
    }
    let mut slow = say(dev, "spike freed", &all, &sink);
    for s in [1.0, 2.0, 5.0, 10.0] {
        let ms = frames(dev, &all, &sink, s);
        slow = say(dev, &format!("+{s} s of frames ({ms:.1} ms)"), &all, &sink);
    }
    std::thread::sleep(Duration::from_secs(3));
    slow = if slow.is_empty() {
        slow
    } else {
        say(dev, "3 s idle", &all, &sink)
    };
    // More headroom: 512 MB of images go.
    let mut gone = 0;
    while gone < env("PROBE_ROOM_MB", 512) {
        let Some(i) = all.iter().rposition(|m| m.group == "img") else {
            break;
        };
        let m = all.swap_remove(i);
        gone += m.size / MB;
        drop_mem(dev, m);
    }
    if !slow.is_empty() {
        let ms = frames(dev, &all, &sink, 5.0);
        slow = say(
            dev,
            &format!("{gone} MB more freed, 5 s ({ms:.1} ms)"),
            &all,
            &sink,
        );
    }
    // Remedy 1: the priority set again, then to 1.0.
    let pdl = ash::ext::pageable_device_local_memory::Device::new(&dev.instance, &dev.device);
    for (what, p) in [("0.0 then 1.0", [0.0f32, 1.0]), ("1.0 again", [1.0, 1.0])] {
        if slow.is_empty() {
            break;
        }
        for &i in &slow {
            for v in p {
                // SAFETY: the pageable feature is on (`WANTED`); our memory.
                unsafe {
                    (pdl.fp().set_device_memory_priority_ext)(dev.device.handle(), all[i].memory, v)
                };
            }
        }
        let ms = frames(dev, &all, &sink, 3.0);
        slow = say(
            dev,
            &format!("priority {what}, 3 s ({ms:.1} ms)"),
            &all,
            &sink,
        );
    }
    // Remedy 2: each slow block made again (a new allocation, the bytes
    // copied, the old one freed).
    let (t, n) = (Instant::now(), slow.len());
    for &i in &slow {
        let (g, size) = (all[i].group, all[i].size);
        let p = match g {
            "sparse" => 0.25,
            "img" => 0.75,
            "buf" => 0.9,
            _ => 1.0,
        };
        let Some(new) = make(dev, g, size, p, g == "bar") else {
            continue;
        };
        dev.once(|cb| {
            let c = [vk::BufferCopy::default().size(size)];
            // SAFETY: recording; both whole.
            unsafe {
                dev.device
                    .cmd_copy_buffer(cb, all[i].buffer, new.buffer, &c)
            };
        })
        .unwrap();
        drop_mem(dev, std::mem::replace(&mut all[i], new));
    }
    if n > 0 {
        eprintln!("{n} blocks made again in {:?}", t.elapsed());
        say(dev, "made again", &all, &sink);
        let ms = frames(dev, &all, &sink, 3.0);
        say(dev, &format!("made again, 3 s ({ms:.1} ms)"), &all, &sink);
    }
    for m in all {
        drop_mem(dev, m);
    }
    drop_mem(dev, sink);
}

/// The whole of `mem::wddm` against WDDM itself: a sparse pool of the game's
/// size and its other memory fill the card, a spike demotes a few hundred MB
/// of the pool and goes, title work reads the pool all the while, and the
/// watch brings every block back, its bytes as they were.
#[test]
#[ignore = "fills the card's memory: by name, through gpu-test.sh, on Windows"]
fn vk_gpu_spill_watch_brings_the_pool_back() {
    use std::sync::Arc;

    use victory_mem::PAGE;

    use super::wddm::{Watch, figures, report};
    use crate::submit::{DevRef, QueueKind};

    let Some(k) = Kit::for_test() else { return };
    let (dev, d) = (&k.dev, &k.dev.device);
    let r = crate::submit::tests::rig(k);
    let blocks = env("PROBE_BLOCKS", 650) as u32;
    let n = blocks * super::sparse::block_pages();
    let pool = super::wddm::tests::pool_of(k, &r, n);
    let buffer = pool.lock().unwrap().buffer;
    let bytes = u64::from(n) * PAGE;
    let mut others = vec![make(dev, "bar", 2200 * MB, 1.0, true).unwrap()];
    let budget = super::usage(dev).device_budget / MB;
    let base = env("PROBE_BASE_MB", budget - 700);
    while super::usage(dev).device_usage / MB + 16 <= base {
        others.push(make(dev, "img", 16 * MB, 0.75, false).unwrap());
    }
    let sink = make(dev, "sink", 256 * MB, 1.0, false).unwrap();
    // Title work: the whole pool (a word a page is `page + frame`'s low
    // half when `write`), and a little of everything else.
    let work = |write: Option<u32>| {
        let l = r.list(
            dev,
            vec![(None, vec![], &|cb| {
                dev.barrier(cb);
                // SAFETY: recording; inside every buffer.
                unsafe {
                    match write {
                        Some(w) => d.cmd_fill_buffer(cb, buffer, 0, bytes, w),
                        None => {
                            for at in (0..bytes).step_by((256 * MB) as usize) {
                                let c = [vk::BufferCopy::default()
                                    .src_offset(at)
                                    .size((256 * MB).min(bytes - at))];
                                d.cmd_copy_buffer(cb, buffer, sink.buffer, &c);
                            }
                        }
                    }
                    for m in &others {
                        let c = [vk::BufferCopy::default().size(256 << 10)];
                        d.cmd_copy_buffer(cb, m.buffer, sink.buffer, &c);
                    }
                }
                dev.barrier(cb);
            })],
        );
        let t = Instant::now();
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        assert!(r.h.wait_epoch(e, 20_000_000_000).unwrap());
        t.elapsed().as_secs_f64() * 1e3
    };
    work(Some(0x5151_0001));
    let avg = |n: u32| (0..n).map(|_| work(None)).sum::<f64>() / f64::from(n);
    let healthy = avg(20);
    eprintln!(
        "healthy: {healthy:.1} ms a pass over the pool; {}",
        report()
    );
    let watch = Watch::start(DevRef::Static(dev), &pool, r.h.clone()).unwrap();
    // The spike, over the budget and gone again.
    let mut spike = Vec::new();
    let peak = env("PROBE_PEAK_MB", budget + 600);
    while super::usage(dev).device_usage / MB < peak {
        match make(dev, "spike", 16 * MB, 0.75, false) {
            Some(m) => spike.push(m),
            None => break,
        }
        if spike.len() % 8 == 0 {
            work(None);
        }
    }
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(3) {
        work(None);
    }
    let spilled = avg(5);
    let f = figures().unwrap();
    eprintln!("spilled: {spilled:.1} ms; {}", report());
    assert!(f.demoted >= 64 * MB, "the spike demoted nothing");
    for m in spike {
        drop_mem(dev, m);
    }
    let t = Instant::now();
    let mut back = None;
    while t.elapsed() < Duration::from_secs(20) {
        let ms = work(None);
        let f = figures().unwrap();
        if f.demoted == 0 && back.is_none() {
            back = Some(t.elapsed());
            eprintln!("back after {:?} ({ms:.1} ms); {}", t.elapsed(), report());
        }
        if back.is_some_and(|b| t.elapsed() > b + Duration::from_secs(2)) {
            break;
        }
    }
    let after = avg(20);
    eprintln!("after: {after:.1} ms; {}", report());
    drop(watch);
    // Not by the watch's own figures: every block of the pool read on the
    // card, none of them over the bus.
    let left = super::wddm::tests::slow_now(k, &r, &pool);
    eprintln!("blocks still read over the bus: {}", left.len());
    // Every word of the pool is what was written before the spike.
    let host = dev
        .buffer(
            256 * MB,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )
        .unwrap();
    for at in (0..bytes).step_by((256 * MB) as usize) {
        let len = (256 * MB).min(bytes - at);
        dev.once(|cb| {
            let c = [vk::BufferCopy::default().src_offset(at).size(len)];
            // SAFETY: recording; inside both buffers.
            unsafe { d.cmd_copy_buffer(cb, buffer, host.buffer, &c) };
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let bad = host.words()[..(len / 4) as usize]
            .iter()
            .position(|&w| w != 0x5151_0001);
        assert_eq!(bad, None, "a word lost at {at:#x} + 4 * this");
    }
    dev.free(&host);
    for m in others {
        drop_mem(dev, m);
    }
    drop_mem(dev, sink);
    r.end(dev);
    Arc::into_inner(pool)
        .unwrap()
        .into_inner()
        .unwrap()
        .destroy(dev);
    assert!(back.is_some(), "not back in 20 s");
    assert!(left.is_empty(), "{} blocks left behind", left.len());
    assert!(
        after < healthy * 1.3 + 1.0,
        "{after:.1} ms after, {healthy:.1} before"
    );
}
