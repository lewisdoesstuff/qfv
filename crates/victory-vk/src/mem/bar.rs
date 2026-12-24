//! Class C: ReBAR card memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`)
//! placed at the title's own address, whole (no kind split: Option E failed
//! twice). Package: WP-13 (Sonnet; Windows-only checks).
//!
//! **Probe Q1 (12-02, 5070 Ti):** `vkAllocateMemory` + `vkMapMemory` made
//! *inside* xmem's squeeze land at the chosen address on the first try for
//! 32 MiB to 2.3 GB (small allocations are sub-allocated and miss, as in
//! D3D12 under 48 MiB). Mapping alone inside the squeeze never lands: the
//! address is fixed at allocation. The bytes are card memory and read at
//! full speed, **provided the squeeze leaves 512 MiB spare** (none spare: a
//! one-time ~230 ms stall on the card's first reads). Port the method from
//! victory-gpu's `squeeze.rs` / `vram_home::place_at` through
//! [`crate::platform::place`].
//!
//! **First squeeze stall** (re-review 2 E3-13): the first squeeze in a
//! process stalls ~10.6 s in the driver (q1q3.log:16, q1b.log:4; the same
//! as `vram_home.rs` J4 on D3D12). [`BarArena::warm`] pays it once at
//! device start-up, off the title's threads.
//!
//! **Under [`MIN_PLACED`]** the driver sub-allocates and placement misses:
//! such a class C arena is refused here (`Unsupported`), and the backend
//! serves it as class A (host import of the title's pages) instead.
//!
//! **No guard page** past the title's range (D3, open): the page after
//! `at + len` isn't ours to map.

use ash::vk;
use victory_mem::ArenaId;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::platform;

/// Copies `len` bytes out of BAR (write-combined card) memory with
/// streaming loads (MOVNTDQA), four threads from 8 MiB up, as D3D12's
/// `vram_home::copy_from`. Plain loads of the mapping run ~44 MB/s on the
/// 5070 Ti, streaming ones ~150 MB/s a thread (main 12-04,
/// `vk_gpu_bar_read_speed`).
///
/// # Safety
/// `len` bytes readable at `src` and writable at `dst`, not overlapping.
pub unsafe fn read_bar(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe fn stream(s: usize, d: usize, n: usize) {
        use std::arch::x86_64::{
            __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_stream_load_si128,
        };
        let _ = _mm_loadu_si128;
        let mut i = 0;
        while i + 64 <= n {
            // SAFETY: the caller's; `s` is 16-aligned (the head was split off).
            unsafe {
                let p = (s + i) as *mut __m128i;
                let q = (d + i) as *mut __m128i;
                let a = _mm_stream_load_si128(p);
                let b = _mm_stream_load_si128(p.add(1));
                let c = _mm_stream_load_si128(p.add(2));
                let e = _mm_stream_load_si128(p.add(3));
                _mm_storeu_si128(q, a);
                _mm_storeu_si128(q.add(1), b);
                _mm_storeu_si128(q.add(2), c);
                _mm_storeu_si128(q.add(3), e);
            }
            i += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn stream(s: usize, d: usize, n: usize) {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, n) };
    }
    if len == 0 {
        return;
    }
    let head = ((16 - (src as usize & 15)) & 15).min(len);
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
    let body = (len - head) & !63;
    let (s, d) = (src as usize + head, dst as usize + head);
    const SPLIT: usize = 8 << 20;
    if body >= SPLIT {
        let part = (body / 4) & !63;
        std::thread::scope(|scope| {
            for t in 0..4 {
                let n = if t == 3 { body - 3 * part } else { part };
                let (s, d) = (s + t * part, d + t * part);
                // SAFETY: disjoint parts of the caller's ranges.
                scope.spawn(move || unsafe { stream(s, d, n) });
            }
        });
    } else if body > 0 {
        // SAFETY: as above.
        unsafe { stream(s, d, body) };
    }
    let done = head + body;
    // SAFETY: the caller's: the tail.
    unsafe { std::ptr::copy_nonoverlapping(src.add(done), dst.add(done), len - done) };
}

/// Address space left free in the squeeze while the memory is made (Q1).
pub const SQUEEZE_SPARE: u64 = 512 << 20;
/// Smallest arena that places reliably (Q1).
pub const MIN_PLACED: u64 = 32 << 20;

pub struct BarArena {
    pub arena: ArenaId,
    pub memory: vk::DeviceMemory,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// The title's address (= the mapping).
    pub at: u64,
    pub len: u64,
}

impl BarArena {
    /// One small placement and release at start-up, so the driver's
    /// first-squeeze stall (~10.6 s) is paid before the title runs. Run on
    /// the backend's start-up thread; `Unsupported` without ReBAR or on Linux
    /// (then a no-op for the caller).
    pub fn warm(dev: &Device) -> Result<std::time::Duration> {
        let started = std::time::Instant::now();
        // A free hole for the throwaway: reserved by the OS, then given back
        // (the address is ours to try, as in the test's `hole`).
        let probe = crate::platform::host_alloc(MIN_PLACED as usize, false)?;
        let at = probe.ptr as u64;
        crate::platform::host_free(probe);
        let arena = BarArena::place(dev, ArenaId(u32::MAX), at, MIN_PLACED, 3)?;
        arena.destroy(dev);
        Ok(started.elapsed())
    }

    /// `len` bytes (≥ [`MIN_PLACED`]) of ReBAR memory mapped exactly at `at`,
    /// zero-filled on the card. Up to `tries` attempts; a miss leaves the
    /// title's reservation as it was. `Unsupported` without ReBAR, on Linux,
    /// or under `MIN_PLACED`.
    ///
    /// The zero fill uses `Device::once` on the graphics queue: only before a
    /// `Submitter` exists (start-up, `warm`, tests). Once one runs, use
    /// [`BarArena::place_on`] (core review L9: the submitter owns the queues).
    pub fn place(dev: &Device, arena: ArenaId, at: u64, len: u64, tries: u32) -> Result<BarArena> {
        Self::place_with(dev, arena, at, len, tries, &mut |buffer| {
            dev.once(|cb| {
                // SAFETY: recording; the buffer is bound and has TRANSFER_DST.
                unsafe { dev.device.cmd_fill_buffer(cb, buffer, 0, len, 0) };
                dev.host_read_barrier(cb);
            })
            .map_err(Error::Other)
        })
    }

    /// As [`BarArena::place`], zero-filled through the submitter
    /// (`SubmitHandle::run_item`, then a wait for it): safe from title
    /// threads while the submitter uses the queues (core review L9).
    pub fn place_on(
        dev: &Device,
        submit: &crate::submit::SubmitHandle,
        arena: ArenaId,
        at: u64,
        len: u64,
        tries: u32,
    ) -> Result<BarArena> {
        Self::place_with(dev, arena, at, len, tries, &mut |buffer| {
            let e = submit.run_item(
                crate::submit::QueueKind::Graphics,
                crate::submit::GpuEpoch::default(),
                &mut |d, cb| {
                    // SAFETY: recording; the buffer is bound and has
                    // TRANSFER_DST; nothing else uses it yet.
                    unsafe { d.cmd_fill_buffer(cb, buffer, 0, len, 0) };
                    dev.host_read_barrier(cb);
                },
            )?;
            if submit.wait_epoch(e, 10_000_000_000)? {
                Ok(())
            } else {
                Err(Error::Other(
                    "BarArena zero fill: no completion in 10 s".into(),
                ))
            }
        })
    }

    fn place_with(
        dev: &Device,
        arena: ArenaId,
        at: u64,
        len: u64,
        tries: u32,
        zero: &mut dyn FnMut(vk::Buffer) -> Result<()>,
    ) -> Result<BarArena> {
        if len < MIN_PLACED {
            return Err(Error::Unsupported(
                "class C arena under 32 MiB (the driver sub-allocates it; serve as class A)",
            ));
        }
        // The buffer and the memory type, made on the first attempt (so
        // nothing is touched where `platform::place` refuses, as on Linux).
        let mut prep: Option<(vk::Buffer, u32)> = None;
        let mut make = || -> Result<(Made<'_>, u64)> {
            let (_, ty) = match prep {
                Some(p) => p,
                None => *prep.insert(prepare(dev, len)?),
            };
            // Exactly `len` bytes: the squeeze leaves a hole of exactly that
            // size, and a mapping any longer could not land in it.
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
                .priority(crate::vram::priority(crate::vram::Site::Bar).unwrap_or(0.5));
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(len)
                .memory_type_index(ty)
                .push_next(&mut flags);
            if crate::vram::priority(crate::vram::Site::Bar).is_some() {
                ai = ai.push_next(&mut prio);
            }
            // SAFETY: valid allocate info; the memory is ours.
            let memory = unsafe { dev.device.allocate_memory(&ai, None) }
                .map_err(|r| Error::vk("vkAllocateMemory", r))?;
            let made = Made { dev, memory };
            // SAFETY: host-visible memory of ours, not mapped yet.
            let p = unsafe {
                dev.device
                    .map_memory(memory, 0, len, vk::MemoryMapFlags::empty())
            }
            .map_err(|r| Error::vk("vkMapMemory", r))?;
            Ok((made, p as usize as u64))
        };
        let placed = platform::place(at, len, SQUEEZE_SPARE, tries, &mut make);
        let buffer = prep.map(|(b, _)| b);
        let made = match placed {
            Ok(m) => m,
            Err(e) => {
                if let Some(b) = buffer {
                    // SAFETY: made by `prepare`, never bound or used.
                    unsafe { dev.device.destroy_buffer(b, None) };
                }
                return Err(e);
            }
        };
        let memory = made.memory;
        std::mem::forget(made);
        // `placed` is Ok only after `make` ran, which made the buffer.
        let buffer = buffer.expect("a placed arena has its buffer");
        let mut finish = || -> Result<vk::DeviceAddress> {
            // SAFETY: a fresh buffer and memory of ours, offset 0, size
            // checked by `prepare`.
            unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) }
                .map_err(|r| Error::vk("vkBindBufferMemory", r))?;
            // Zero-filled on the card (DESIGN §4): the card writes its own
            // memory at full speed, where a CPU fill would crawl through the
            // BAR; this is also the card's first read of the arena.
            zero(buffer)?;
            // SAFETY: a buffer made with SHADER_DEVICE_ADDRESS usage, bound.
            Ok(unsafe {
                dev.device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                )
            })
        };
        match finish() {
            Ok(address) => Ok({
                crate::vram::made(crate::vram::Site::Bar, len);
                victory_mem::committed::note_committed(at, len, 0x04);
                BarArena {
                    arena,
                    memory,
                    buffer,
                    address,
                    at,
                    len,
                }
            }),
            Err(e) => {
                // SAFETY: ours; nothing else has seen them (a device error
                // here leaves them to the driver's own teardown).
                unsafe {
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.free_memory(memory, None);
                }
                Err(e)
            }
        }
    }

    /// Hands the arena to the retire queue (freed after `last`; then the
    /// range is free address space, as after [`BarArena::destroy`]).
    pub fn retire(self, dev: &Device, retire: &crate::submit::Retire, last: victory_mem::GpuEpoch) {
        // H32: bracketed until the memory is freed, in the retire below.
        let going = victory_mem::committed::going(self.at, self.len);
        let device = dev.device.clone();
        let (buffer, memory) = (self.buffer, self.memory);
        let len = self.len;
        retire.after(
            last,
            Box::new(move || {
                // SAFETY: ours; `last` has passed on every queue, so the card
                // is done with both; each is freed once (`self` was consumed).
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                }
                drop(going);
                crate::vram::freed(crate::vram::Site::Bar, len);
            }),
        );
    }

    /// Frees it now (the caller knows the card is done: tests, teardown).
    /// The title's range is then free address space: the caller (xmem,
    /// WP-M7) puts back its own reservation or placeholder, as with D3D12's
    /// `place_at`.
    pub fn destroy(self, dev: &Device) {
        // H32: bracketed until the memory is freed.
        let going = victory_mem::committed::going(self.at, self.len);
        // SAFETY: ours, and the caller says the card is done with them.
        // Freeing the memory unmaps it, so `[at, at + len)` is free again
        // (the caller's reservation of it is the caller's to put back).
        unsafe {
            dev.device.destroy_buffer(self.buffer, None);
            dev.device.free_memory(self.memory, None);
        }
        drop(going);
        crate::vram::freed(crate::vram::Site::Bar, self.len);
    }
}

/// ReBAR memory made inside the squeeze that did not (yet) become a
/// [`BarArena`]: freed on drop (a miss, kept aside until the squeeze is gone).
struct Made<'a> {
    dev: &'a Device,
    memory: vk::DeviceMemory,
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        // SAFETY: ours and never used by the card; freeing unmaps it.
        unsafe { self.dev.device.free_memory(self.memory, None) };
    }
}

/// The arena's buffer (all of it, never split) and the ReBAR memory type
/// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`, on the biggest heap).
fn prepare(dev: &Device, len: u64) -> Result<(vk::Buffer, u32)> {
    // Wave 17B: shared with the compute family under `async_compute`.
    let mut share = [0u32; 3];
    let bci = dev.share_buffer(
        vk::BufferCreateInfo::default()
            .size(len)
            .usage(super::TITLE_BUFFER_USAGE),
        &mut share,
    );
    // SAFETY: valid create info; a fresh buffer.
    let buffer = unsafe { dev.device.create_buffer(&bci, None) }
        .map_err(|r| Error::vk("vkCreateBuffer", r))?;
    // SAFETY: our buffer.
    let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
    let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let ty = (0..dev.mem.memory_type_count)
        .filter(|&i| {
            req.memory_type_bits & (1 << i) != 0
                && dev.mem.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
        .max_by_key(|&i| {
            dev.mem.memory_heaps[dev.mem.memory_types[i as usize].heap_index as usize].size
        });
    let fail = |e: Error| {
        // SAFETY: ours, unbound.
        unsafe { dev.device.destroy_buffer(buffer, None) };
        Err(e)
    };
    let Some(ty) = ty else {
        return fail(Error::Unsupported(
            "no DEVICE_LOCAL | HOST_VISIBLE memory type (no ReBAR)",
        ));
    };
    if req.size > len {
        // The memory is exactly `len` (see `place`); the buffer needs more.
        return fail(Error::Other(format!(
            "class C buffer of {len} bytes needs {} bytes of memory (len not a multiple of its alignment {})",
            req.size, req.alignment
        )));
    }
    Ok((buffer, ty))
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use ash::vk;
    use victory_mem::ArenaId;

    use super::BarArena;
    #[cfg(windows)]
    use super::MIN_PLACED;
    use crate::testkit::Kit;

    #[test]
    fn vk_gpu_bar_arenas_placed_from_title_threads_go_through_the_submitter() {
        placed_from_title_threads(2);
    }

    /// The same, many rounds, counting the holes the driver refused (WP-M22b:
    /// the flake's rate). `serial_` and ignored:
    /// `-- --ignored serial_bar_placement_stress --nocapture`.
    #[test]
    #[ignore = "stress: prints the refusal count (WP-M22b)"]
    fn vk_gpu_serial_bar_placement_stress() {
        placed_from_title_threads(60);
    }

    /// Maps `place` makes per hole. After arenas are freed the driver maps the
    /// next ones at the addresses it freed (a handful, kept aside by `place`
    /// while it tries again) in preference to the hole left free for it, and
    /// hands the same ones back every call: three tries ended on the third of
    /// them, every call, for as long as those addresses were cached (WP-M22b:
    /// "memory did not land", eight holes in a row). The hole comes up after
    /// the cached ones are used.
    #[cfg(windows)]
    const TRIES: u32 = 16;

    fn placed_from_title_threads(rounds: u32) {
        // Core review L9 (Neon 2.4): `place` zero-filled with Device::once on
        // the graphics queue from title threads, racing the submitter's
        // vkQueueSubmit2 (external sync). `place_on` goes through run_item.
        use crate::list::{CmdArenaPool, ValueWriter};
        #[cfg(windows)]
        use crate::submit::QueueKind;
        use crate::submit::{DevRef, FenceSlab, SubmitDeps, Submitter};
        use std::sync::Arc;
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let arenas = Arc::new(CmdArenaPool::new(d));
        let writer = Arc::new(ValueWriter::new(d).unwrap());
        let slab = Arc::new(FenceSlab::new(d, 4).unwrap());
        let s = Submitter::new(
            DevRef::Static(d),
            SubmitDeps {
                mem: None,
                prelude: Arc::new(crate::sync::Prelude::default()),
                arenas: arenas.clone(),
                writer: writer.clone(),
                slab: slab.clone(),
                read: Box::new(|_, _| false),
                on_release: None,
            },
        )
        .unwrap();
        let h = s.handle();
        #[cfg(not(windows))]
        {
            let _ = rounds; // only the Windows placements loop
            assert!(BarArena::place_on(d, &h, ArenaId(9), 1 << 36, 64 << 20, 3).is_err());
        }
        #[cfg(windows)]
        {
            let slot = slab.take(0).unwrap();
            // Holes are found one thread at a time (two threads could find
            // the same one); the zero fills still race the signals below.
            let pick = std::sync::Mutex::new(());
            std::thread::scope(|sc| {
                for t in 0..4u32 {
                    let (h, pick) = (h.clone(), &pick);
                    sc.spawn(move || {
                        for _ in 0..rounds {
                            let len = MIN_PLACED;
                            let b = {
                                let _g = pick.lock().unwrap();
                                // `hole` releases its reservation, so another
                                // allocation (the validation layer's, under
                                // sync validation) can take the address before
                                // the map: a fresh hole then. The title's
                                // addresses stay reserved by xmem, so this
                                // race is the test's own.
                                // A hole the driver refuses stays reserved, so
                                // the next search gives another one.
                                place_in_some_hole(len as usize, 8, &mut |at| {
                                    BarArena::place_on(d, &h, ArenaId(20 + t), at, len, TRIES)
                                })
                                .expect("a BAR arena placed in one of 8 holes")
                            };
                            // SAFETY: the arena is mapped at `b.at`, `len` bytes.
                            let cpu = unsafe {
                                std::slice::from_raw_parts(b.at as *const u8, len as usize)
                            };
                            assert!(cpu.iter().step_by(4096).all(|&x| x == 0), "zero-filled");
                            // Under the same lock as the placements: the unmap
                            // frees 32 MiB of address space, and one freed
                            // between another thread's squeeze and its map is a
                            // second free range for the driver to land in (WP-M22b:
                            // the map landed beside the squeeze's spare, same
                            // address each time, "memory did not land").
                            let _g = pick.lock().unwrap();
                            b.destroy(d);
                        }
                    });
                }
                for v in 1..=50 {
                    s.signal_title_fence(d, QueueKind::Graphics, &slot, v)
                        .unwrap();
                }
            });
            let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while slot.value() < 50 {
                assert!(std::time::Instant::now() < until, "signals done");
                std::thread::yield_now();
            }
            slab.give_back(slot, s.handle().submitted(), s.retire());
        }
        drop(h);
        s.destroy(d);
        Arc::into_inner(arenas).unwrap().destroy(d);
        Arc::into_inner(writer).unwrap().destroy(d);
        Arc::into_inner(slab).unwrap().destroy(d);
        k.vvl_check().unwrap();
    }

    /// Calls `attempt` with the address of a free hole of `len` bytes, up to
    /// `tries` times, and returns the first success. A hole `attempt` refuses is
    /// not tried again: the old loop released every hole and asked for another,
    /// and the OS hands back the same lowest free address each time, so a hole
    /// the driver would not map at was retried to the end (run of 12-03, "hole
    /// 0x21b48400000 taken" eight times). Refused holes stay reserved (the
    /// next search cannot return them) until this returns.
    #[cfg(windows)]
    fn place_in_some_hole<T, E: std::fmt::Display>(
        len: usize,
        tries: usize,
        attempt: &mut dyn FnMut(u64) -> Result<T, E>,
    ) -> Option<T> {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        let mut held: Vec<usize> = Vec::new();
        let mut won = None;
        for _ in 0..tries {
            let at = hole(len);
            match attempt(at) {
                Ok(x) => {
                    won = Some(x);
                    break;
                }
                Err(e) => {
                    eprintln!("hole {at:#x} taken: {e}");
                    // Keep it out of the next search. (If something took the
                    // address meanwhile the reserve fails and it is not ours.)
                    // SAFETY: a plain reservation, released below.
                    let p = unsafe {
                        VirtualAlloc(at as usize as *const _, len, MEM_RESERVE, PAGE_NOACCESS)
                    };
                    if !p.is_null() {
                        held.push(p as usize);
                    }
                }
            }
        }
        for p in held {
            // SAFETY: our own reservations from above.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
        won
    }

    /// An attempt that refuses the first hole it is offered finds another one
    /// (it does not get the same address again), and the refused hole is free
    /// again when the search is over.
    #[cfg(windows)]
    #[test]
    fn vk_cpu_bar_hole_search_moves_past_a_refused_hole() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        let len = MIN_PLACED as usize;
        let mut offered = Vec::new();
        let got = place_in_some_hole(len, 8, &mut |at| {
            offered.push(at);
            if offered.len() == 1 {
                Err("memory did not land at the requested address")
            } else {
                Ok(at)
            }
        });
        assert_eq!(
            offered.len(),
            2,
            "one refusal, then a success: {offered:x?}"
        );
        assert_ne!(
            offered[0], offered[1],
            "the refused hole is not offered again"
        );
        assert_eq!(got, Some(offered[1]));
        // A refusal every time: each try is a different hole, the number of
        // tries is respected, and everything is released afterwards.
        let mut seen = Vec::new();
        let none: Option<u64> = place_in_some_hole(len, 8, &mut |at| {
            seen.push(at);
            Err::<u64, _>("refused")
        });
        assert_eq!(none, None);
        let mut distinct = seen.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(seen.len(), 8);
        assert_eq!(distinct.len(), 8, "eight different holes: {seen:x?}");
        // Nothing is left held: every offered hole can be reserved again.
        for &at in offered.iter().chain(&seen) {
            // SAFETY: a probe reservation at an address that should be free,
            // released at once.
            unsafe {
                let p = VirtualAlloc(at as *const _, len, MEM_RESERVE, PAGE_NOACCESS);
                assert!(!p.is_null(), "{at:#x} is still held");
                VirtualFree(p, 0, MEM_RELEASE);
            }
        }
    }

    /// A free hole of `len` bytes in this process's address space (reserved,
    /// then released, so its address is known and free).
    #[cfg(windows)]
    fn hole(len: usize) -> u64 {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a fresh reservation, released at once.
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!p.is_null());
            VirtualFree(p, 0, MEM_RELEASE);
            p as u64
        }
    }

    /// Main 12-04: CPU read speed of a placed BarArena against an ordinary
    /// mapped ReBAR buffer (plain copy and MOVNTDQA streaming loads). M20c
    /// measured 3-11 MB/s on a placed arena; D3D12's GPU_UPLOAD mapping
    /// reads ~6.5 GB/s streaming. Run by name; prints, asserts nothing.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    #[ignore]
    fn vk_gpu_bar_read_speed() {
        use std::arch::x86_64::{__m128i, _mm_store_si128, _mm_stream_load_si128};
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        const N: usize = 16 << 20;
        let mut out = vec![0u8; N + 64];
        let o = (out.as_mut_ptr() as usize + 63) & !63;
        let time = |what: &str, src: *const u8| {
            for pass in 0..2 {
                let t = std::time::Instant::now();
                // SAFETY: `src` has N readable bytes; `o` N writable.
                unsafe { std::ptr::copy_nonoverlapping(src, o as *mut u8, N) };
                let plain = t.elapsed();
                let t = std::time::Instant::now();
                // SAFETY: as above, 16-byte aligned (both are 64-aligned).
                unsafe {
                    let mut i = 0;
                    while i < N {
                        let s = src.add(i) as *mut __m128i;
                        let dd = (o + i) as *mut __m128i;
                        let a = _mm_stream_load_si128(s);
                        let b = _mm_stream_load_si128(s.add(1));
                        let c = _mm_stream_load_si128(s.add(2));
                        let e = _mm_stream_load_si128(s.add(3));
                        _mm_store_si128(dd, a);
                        _mm_store_si128(dd.add(1), b);
                        _mm_store_si128(dd.add(2), c);
                        _mm_store_si128(dd.add(3), e);
                        i += 64;
                    }
                }
                let stream = t.elapsed();
                let mbs = |t: std::time::Duration| (N as f64 / 1e6) / t.as_secs_f64();
                eprintln!(
                    "{what} pass {pass}: plain {:.0} MB/s, streaming {:.0} MB/s",
                    mbs(plain),
                    mbs(stream)
                );
            }
        };
        // An ordinary mapped ReBAR buffer.
        let rebar = d
            .buffer(
                N as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        time("ordinary ReBAR buffer", rebar.mapped);
        // A placed arena, as class C makes them.
        let stall = BarArena::warm(d).unwrap();
        eprintln!("first-squeeze warm: {stall:?}");
        let len = 64u64 << 20;
        let at = hole(len as usize);
        let b = BarArena::place(d, ArenaId(7), at, len, 3).unwrap();
        time("placed BarArena", at as *const u8);
        // Host memory for scale.
        let host = vec![1u8; N + 64];
        let h = (host.as_ptr() as usize + 63) & !63;
        time("host RAM", h as *const u8);
        b.destroy(d);
        d.free(&rebar);
    }

    #[test]
    fn vk_gpu_bar_arena_lands_at_the_address_and_round_trips() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        #[cfg(not(windows))]
        {
            assert!(BarArena::place(d, ArenaId(7), 1 << 36, 64 << 20, 3).is_err());
            assert!(BarArena::warm(d).is_err());
        }
        #[cfg(windows)]
        {
            let stall = BarArena::warm(d).unwrap();
            eprintln!("first-squeeze warm: {stall:?}");
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let dst = d
                .buffer(1 << 20, vk::BufferUsageFlags::TRANSFER_DST, host)
                .unwrap();
            for len in [64u64 << 20, 1 << 30] {
                let at = hole(len as usize);
                let b = BarArena::place(d, ArenaId(7), at, len, 3).unwrap();
                assert_eq!((b.at, b.len), (at, len));
                assert_ne!(b.address, 0);
                // Zero-filled, and the CPU writes at the title's address.
                // SAFETY: the arena is mapped at `at`, `len` bytes.
                let cpu = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len as usize) };
                assert!(cpu[..4096].iter().all(|&x| x == 0));
                assert!(cpu[(len as usize) - 4096..].iter().all(|&x| x == 0));
                for (i, x) in cpu[0x10_0000..0x20_0000].iter_mut().enumerate() {
                    *x = (i * 13 + 1) as u8;
                }
                // The card reads it; the first copy is not the 230 ms stall.
                let t = std::time::Instant::now();
                d.once(|cb| {
                    let r = [vk::BufferCopy::default()
                        .src_offset(0x10_0000)
                        .size(1 << 20)];
                    // SAFETY: recording; both buffers live.
                    unsafe { d.device.cmd_copy_buffer(cb, b.buffer, dst.buffer, &r) };
                    d.host_read_barrier(cb);
                })
                .unwrap();
                assert!(
                    t.elapsed() < std::time::Duration::from_millis(100),
                    "{:?}",
                    t.elapsed()
                );
                // SAFETY: mapped, 1 MiB.
                let got = unsafe { std::slice::from_raw_parts(dst.mapped, 1 << 20) };
                assert_eq!(got, &cpu[0x10_0000..0x20_0000]);
                // The card writes; the CPU reads it at the title's address.
                d.once(|cb| {
                    // SAFETY: recording; the arena lives.
                    unsafe {
                        d.device
                            .cmd_fill_buffer(cb, b.buffer, 0x30_0000, 4096, 0x5A5A_5A5A)
                    };
                    d.host_read_barrier(cb);
                })
                .unwrap();
                assert!(cpu[0x30_0000..0x30_1000].iter().all(|&x| x == 0x5A));
                b.destroy(d);
            }
            // Under MIN_PLACED: refused (the backend serves it as class A).
            let at = hole(16 << 20);
            assert!(BarArena::place(d, ArenaId(8), at, MIN_PLACED / 2, 3).is_err());
            d.free(&dst);
        }
        k.vvl_check().unwrap();
    }
}
