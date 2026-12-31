//! Batched simulation updates, link prefetches, and dynamic range draining
//! (PengVIn 0.3.1 / Bedrock `420813ba`, GPL-3.0-or-later):
//!
//! - `simulation_object_updates` (`+0x267_7814`, `+0x267_7864` -> `updates::drain`)
//! - `simulation_links` (`+0x111_03D` -> `visit` with link prefetch)
//! - `simulation_ranges` (`+0x21C_3A9A` -> `register` with adaptive range drain)

pub mod updates;

use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

#[repr(C)]
struct Dispatch {
    jobs: i32,
    group: *mut u8,
}

#[repr(C)]
pub struct Ranges {
    pub next: AtomicU32,
    pub pieces: u32,
}

const _: () = assert!(size_of::<Ranges>() == 8);

type Register = unsafe extern "win64" fn(*const [usize; 4], u32, usize) -> usize;
type Launch = unsafe extern "win64" fn(*const Dispatch) -> u8;
type Process = unsafe extern "win64" fn(u32, u32);
type Visit = unsafe extern "win64" fn(usize, *const u8);

pub struct Simulation {
    pub base: usize,
    register: Register,
    launch: Launch,
    process: Process,
    visit: Visit,
}

pub static TITLE: OnceLock<Simulation> = OnceLock::new();

unsafe extern "win64" fn visit(context: usize, node: *const u8) {
    let title = TITLE.get().unwrap();
    unsafe {
        for offset in [0x18, 0x1c] {
            let link = node.add(offset).cast::<u32>().read_unaligned();
            let index = link & 0x7fff_ffff;
            if index != 0 {
                let pool = if link >> 31 == 0 {
                    0x9fe_5f78
                } else {
                    0x9fe_64f0
                };
                let start = ((title.base + pool) as *const *const i8).read();
                _mm_prefetch::<_MM_HINT_T0>(start.wrapping_add(index as usize + 0x10));
            }
        }
        (title.visit)(context, node);
    }
}

unsafe extern "win64" fn register(descriptor: *const [usize; 4], id: u32, parent: usize) -> usize {
    let title = TITLE.get().unwrap();
    unsafe {
        if id == 0x2ec6_dc84 && (*descriptor)[1] == title.base + 0x21c_3b20 {
            let mut local = descriptor.read();
            local[1] = launch as *const () as usize;
            (title.register)(&local, id, parent)
        } else {
            (title.register)(descriptor, id, parent)
        }
    }
}

unsafe extern "win64" fn launch(dispatch: *const Dispatch) -> u8 {
    let title = TITLE.get().unwrap();
    unsafe {
        let jobs = (*dispatch).jobs;
        let group = (*dispatch).group;
        let capture = group.add(group.align_offset(16));
        let invoke = group.add(0x30).cast::<usize>();
        let run = drain as *const () as usize;
        if !(8..=2040).contains(&jobs)
            || jobs % 8 != 0
            || capture.add(8).cast::<usize>().read() != title.base + 0x4200
            || (invoke.read() != title.base + 0x512_9810 && invoke.read() != run)
        {
            return (title.launch)(dispatch);
        }
        let objects = ((title.base + 0x898_2144) as *const i32).read().max(1) as u32;
        let workers = jobs as u32 / 8;
        let pieces = objects
            .div_ceil(32)
            .clamp(jobs as u32, jobs as u32 * 2)
            .min(objects);
        let populated = objects.div_ceil(128).min(8);
        let active = (workers * 2).max(populated).min(pieces);
        capture.cast::<Ranges>().write(Ranges {
            next: AtomicU32::new(active),
            pieces,
        });
        invoke.write(run);
        (title.launch)(&Dispatch {
            jobs: active as i32,
            group,
        })
    }
}

unsafe extern "win64" fn drain(ranges: *const Ranges, job: *const u8) {
    unsafe {
        let title = TITLE.get().unwrap();
        let process = title.process;
        let ranges = &*ranges;
        let mut part = job.add(0x20).cast::<u32>().read();
        let mut end = part + 1;
        while part < ranges.pieces {
            let start = std::arch::x86_64::_rdtsc();
            let first = part;
            while part < end {
                process(part, ranges.pieces);
                part += 1;
            }
            if ranges.next.load(Ordering::Relaxed) >= ranges.pieces {
                break;
            }
            let elapsed = std::arch::x86_64::_rdtsc().wrapping_sub(start);
            let width = if elapsed < 12_000 * u64::from(end - first) {
                4
            } else {
                1
            };
            part = ranges.next.fetch_add(width, Ordering::Relaxed);
            end = (part + width).min(ranges.pieces);
        }
    }
}

pub const SIM_DIGESTS: &[(usize, usize, &str, &str)] = &[
    (
        0x267_77b0,
        0x267_787f,
        "ad7c4956a9a80ae0f45fc678564609a2fac6d16d8d01f37b397b49ddd33616f1",
        "object_updates_caller",
    ),
    (
        0x4ee_a9a0,
        0x4ee_aa6d,
        "45f47cb8dab55d69db4cbedb32a0707c35425df3fa9306bf026103bbe8940e01",
        "object_updates_body",
    ),
    (
        0x110_ed0,
        0x111_391,
        "fc2c8943d4a3751a6f90f0a35f9c371d1d7448d0210a005d3d3fa9db3791f121",
        "simulation_links_caller",
    ),
    (
        0x21c_3a50,
        0x21c_3b5e,
        "7e0ec1b1e3977c09a816b1b0a519507b7491bc5bb42fc5c43d3de95bf418c71c",
        "simulation_ranges_caller",
    ),
    (
        0x1f4_1c4c,
        0x1f4_1cb3,
        "a1b5aff0a50ad1c4aa471fb975f7ffd79bbc243264fee53fda642e890440111d",
        "simulation_ranges_helper1",
    ),
    (
        0x4200,
        0x4211,
        "b436e5d5802744fa92f9396712d70b448d62b66b87b8579789771dac142a17d7",
        "simulation_ranges_capture",
    ),
    (
        0x4d9_c460,
        0x4d9_d6f2,
        "0c7c49233d6b6d45e281aeed60c73fa50a16d2dcf40da11765d05a7197844372",
        "simulation_ranges_process",
    ),
    (
        0x512_9810,
        0x512_982a,
        "a1d6be6ab139bf4cad1f494657ae30c683bc1c1bf9c438de3767d8e362203b43",
        "simulation_ranges_invoke",
    ),
];

/// Returns the number of simulation call sites placed (0..=4).
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<usize, &'static str> {
    let title = unsafe {
        Simulation {
            base,
            register: std::mem::transmute::<usize, Register>(base + 0x1c8_6590),
            launch: std::mem::transmute::<usize, Launch>(base + 0x21c_3b20),
            process: std::mem::transmute::<usize, Process>(base + 0x4d9_c460),
            visit: std::mem::transmute::<usize, Visit>(base + 0x4da_26c0),
        }
    };
    let _ = TITLE.set(title);

    let same = |start: usize, end: usize, digest: &str| {
        // SAFETY: caller's promise.
        unsafe { super::patch::check_blake3(base, size, start, end, digest).is_ok() }
    };

    let mut placed = 0usize;

    if same(SIM_DIGESTS[0].0, SIM_DIGESTS[0].1, SIM_DIGESTS[0].2)
        && same(SIM_DIGESTS[1].0, SIM_DIGESTS[1].1, SIM_DIGESTS[1].2)
    {
        for (rva, disp) in [(0x267_7814usize, 0x87u8), (0x267_7864usize, 0x37u8)] {
            // SAFETY: caller's promise.
            if unsafe {
                super::patch::retarget_call(
                    base,
                    size,
                    arena,
                    rva,
                    [0xe8, disp, 0x31, 0x87, 0x02],
                    updates::drain as *const () as usize,
                )
            }
            .is_ok()
            {
                placed += 1;
            }
        }
    }

    if same(SIM_DIGESTS[2].0, SIM_DIGESTS[2].1, SIM_DIGESTS[2].2) {
        // SAFETY: caller's promise.
        if unsafe {
            super::patch::retarget_call(
                base,
                size,
                arena,
                0x111_03d,
                [0xe8, 0x7e, 0x16, 0xc9, 0x04],
                visit as *const () as usize,
            )
        }
        .is_ok()
        {
            placed += 1;
        }
    }

    if SIM_DIGESTS[3..].iter().all(|&(s, e, h, _)| same(s, e, h)) {
        // SAFETY: caller's promise.
        if unsafe {
            super::patch::retarget_call(
                base,
                size,
                arena,
                0x21c_3a9a,
                [0xe8, 0xf1, 0x2a, 0xac, 0xff],
                register as *const () as usize,
            )
        }
        .is_ok()
        {
            placed += 1;
        }
    }

    tracing::info!(placed, "peng_cpu sim: installed native simulation paths");
    Ok(placed)
}
