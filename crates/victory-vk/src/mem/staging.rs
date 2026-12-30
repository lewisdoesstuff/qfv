//! The staging ring: write-combined host-visible slabs for uploads (class B
//! pushes, texture data detiled on the CPU) and host-cached slabs for
//! copy-backs, recycled by timeline. No per-upload allocation: on D3D12,
//! creating and releasing staging buffers cost 117 ms in one frame (run
//! 383) before `STAGING_SLABS`. Package: WP-19 (Haiku, t3-OK).
//!
//! **Epochs come at submission** (re-review 2 C-new-3.4). A recording
//! thread takes space before anyone knows which submission (and so which
//! epoch) will carry it, and holdback may delay that submission. So
//! [`StagingRing::take`] hands out a [`Ticket`]; the recorder keeps it in
//! `Recorded::staged`; the submitter calls [`StagingRing::commit`] with the
//! epoch when the list is *released* to a queue. Space is never recycled
//! before its ticket is committed and its epoch has passed. A recording
//! that is dropped unsubmitted gives its space back with
//! [`StagingRing::cancel`].
//!
//! **Card pieces** (vk-submit-gpu-bubble, 12-10): [`Direction::Card`] is
//! device-local and unmapped, for bytes only the card writes and reads: the
//! GPU detile's linear rows (`crate::tex`), which before went to an up slab
//! in system memory and so crossed PCIe twice more (the shader's writes,
//! then the image copy's reads; run 1890's PCIe TX tracked upload volume).
//! `VICTORY_VK_DETILE_VRAM=0` turns it off; `VICTORY_VK_DETILE_VRAM_MB`
//! (default 128) caps its slabs. A refusal there falls back to an up piece.
//!
//! **Card slabs are small** (vk-submit-pace-and-detile, 12-10;
//! `VICTORY_VK_DETILE_SLAB_MB`, default 16): a slab is reused only once
//! every piece in it has passed, and the house pan moves ~70 MB of detile
//! rows a frame (8 GB / 10 s at ~11 fps, run 1916). With the ring's 64 MB
//! slabs the 128 MB cap was two slabs, each held by its newest piece, and
//! 2,600-8,600 pieces a 10 s window fell back to system memory. Eight
//! 16 MB slabs turn over as each eighth of the stream passes, in the same
//! video memory.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use ash::vk;

use crate::device::{Buf, Device};
use crate::error::{Error, Result};

pub(crate) mod spare;

/// A claim on ring space until its submission's epoch passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(pub u64);

/// A piece of a slab: where to write on the CPU, where the card reads.
#[derive(Clone, Copy, Debug)]
pub struct Staged {
    pub ptr: *mut u8,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub len: u64,
    pub ticket: Ticket,
}

// SAFETY: `ptr` points into a host-mapped slab owned by the `StagingRing` that
// handed it out (null for a `Card` piece, which the CPU never touches). The ring keeps that mapping until `destroy`, and no two live
// pieces overlap, so the holder may write the piece from another thread.
unsafe impl Send for Staged {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// CPU writes, card reads (write-combined).
    Up,
    /// Card writes, CPU reads (host-cached).
    Down,
    /// Card writes, card reads (device-local, unmapped: `Staged::ptr` is
    /// null).
    Card,
}

fn dir_index(dir: Direction) -> usize {
    match dir {
        Direction::Up => 0,
        Direction::Down => 1,
        Direction::Card => 2,
    }
}

/// Whether the GPU detile writes its linear rows to [`Direction::Card`]
/// pieces (`VICTORY_VK_DETILE_VRAM`, on by default).
pub fn detile_vram() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DETILE_VRAM").map_or(true, |v| v != "0"))
}

/// Bytes the `Card` direction may hold (`VICTORY_VK_DETILE_VRAM_MB`, 128;
/// 32 on 16 GB mid-VRAM and tight-VRAM cards <= 13 GiB).
pub(crate) fn card_cap() -> u64 {
    static ENV: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_DETILE_VRAM_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
    });
    let default_mb = super::by_vram(32, 32, 128);
    env.unwrap_or(default_mb) << 20
}

/// Bytes of one `Card` slab (`VICTORY_VK_DETILE_SLAB_MB`, 16; 8 on mid/tight-VRAM
/// cards; at most the cap). A piece bigger than this goes to an up piece
/// ([`CARD_BIG`]).
pub(crate) fn card_slab() -> u64 {
    static ENV: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_DETILE_SLAB_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
    });
    let default_mb = super::by_vram(8, 8, 16);
    let mb = env.unwrap_or(default_mb).max(1);
    (mb << 20).min(card_cap().max(1 << 20))
}

/// The most `Card` slabs (the cap over the slab size, 1..=256).
fn card_slabs() -> usize {
    (card_cap() / card_slab()).clamp(1, 256) as usize
}

/// `[Card pieces taken, bytes, refusals]` (the submit line's 10 s figures).
pub(crate) static CARD_DIAG: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `Card` pieces refused for being bigger than a card slab (the 10 s line).
pub(crate) static CARD_BIG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One mapped buffer, filled from the front by a bump pointer. Its space is
/// reused only once no piece of it is pending (taken, or committed and not
/// yet passed).
struct Slab {
    buf: Buf,
    /// Bytes handed out from the front of the slab.
    used: u64,
    /// Pieces of this slab not yet freed.
    pending: u32,
    /// H35a: when a piece was last taken from it (the trim's idle clock).
    last: std::time::Instant,
}

/// H35a: the PC is short of physical memory (set by victory-gpu's look at
/// it, the `vk-mips` worker's: free under 3 GiB, until over 4 GiB; W4
/// `VICTORY_VK_HOST_TRIM_EARLY=0`: under 2 GiB, until over 3 GiB).
static HOST_PRESSURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// True physical-RAM pressure (`avail_mb < low`, ignoring commit-only
/// pressure): when `false`, `Direction::Up` keeps [`up_trim_floor`] slabs
/// (default 4 = 256 MiB) and a full-slab spare trigger so driving bursts do
/// not stall `fill` on inline 64 MiB `vkAllocateMemory`.
static PHYS_PRESSURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the ring (and anything else here that sizes host memory) whether
/// the PC is short of physical memory or commit headroom.
pub fn set_host_pressure(on: bool) {
    HOST_PRESSURE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Tells the ring whether free physical RAM itself is below the low mark
/// (distinct from high system commit with plenty of free physical RAM).
pub fn set_phys_pressure(on: bool) {
    PHYS_PRESSURE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the PC was short of physical memory or commit headroom at the last look.
pub fn host_pressure() -> bool {
    HOST_PRESSURE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether free physical RAM itself was below the low mark at the last look.
pub fn phys_pressure() -> bool {
    PHYS_PRESSURE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Minimum `Direction::Up` slabs kept when physical RAM is not short
/// (`VICTORY_VK_STAGING_UP_FLOOR`, default 4 = 256 MiB; falls back to
/// [`TRIM_FLOOR`] = 2 under [`phys_pressure`]).
pub(super) fn up_trim_floor() -> usize {
    static FLOOR: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *FLOOR.get_or_init(|| {
        std::env::var("VICTORY_VK_STAGING_UP_FLOOR")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(TRIM_FLOOR, 8)
    });
    if phys_pressure() { TRIM_FLOOR } else { n }
}

/// H35a (`VICTORY_VK_STAGING_TRIM`, on; `=0`: slabs live until the ring
/// goes, as before): under host memory pressure ([`host_pressure`]) the
/// watcher's [`StagingRing::recycle`] frees the up and down directions'
/// trailing slabs that have held no piece for [`TRIM_IDLE`], down to
/// [`TRIM_FLOOR`] slabs a direction.
///
/// **Why.** The up direction grows to its cap (`staging_up` 512 MB on
/// a69f0f0ee's 4K `city-drive`, of `sysmem` 2,103 MB) in a burst (a load,
/// a teleport) and never gave a slab back, with the PC at 2.9-3.1 GB free
/// and compressing memory. A slab is filled front first ([`StagingRing::take`]
/// goes to a later slab only when the earlier ones are full), so the
/// trailing ones are the idle ones. **Sound:** only a slab no piece is in
/// (`pending == 0`: every piece of it was freed after its epoch passed, or
/// cancelled) and only from the end (pieces name slabs by index). A later
/// burst makes slabs again, as at the start.
fn trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STAGING_TRIM").map_or(true, |v| v.trim() != "0"))
}

/// How long a trailing slab must have held no piece before the trim under
/// host memory pressure.
const TRIM_IDLE: std::time::Duration = std::time::Duration::from_secs(10);
/// How long a trailing slab must have held no piece before trimming
/// unconditionally (even without host memory pressure), since `Maker`
/// allocates a spare slab off-thread ahead of surges.
const TRIM_IDLE_ALWAYS: std::time::Duration = std::time::Duration::from_secs(20);
/// The slabs a direction keeps.
const TRIM_FLOOR: usize = 2;
/// How often `recycle` looks (it runs every watcher turn).
const TRIM_LOOK: std::time::Duration = std::time::Duration::from_secs(1);

/// `[slabs freed, bytes]` by the trim since the last [`take_trim_report`].
static TRIMMED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The trim's 10 s figures (`staging_trim=on/pressure freed/MB`), zeroed.
pub fn take_trim_report() -> String {
    let n = TRIMMED[0].swap(0, std::sync::atomic::Ordering::Relaxed);
    let b = TRIMMED[1].swap(0, std::sync::atomic::Ordering::Relaxed);
    format!(
        "staging_trim={}/{} freed={}/{}MB",
        u8::from(trim_on()),
        u8::from(host_pressure()),
        n,
        b >> 20
    )
}

/// **Down slabs are small** (12-17, 2.5 h playtest): the down direction
/// (`Direction::Down`: texback readbacks, copy-backs, depth trips) has its
/// own slab size and byte cap, as `Card` has.
///
/// **Why.** A slab is reused only once no piece in it is pending (the bump
/// pointer restarts at `pending == 0`). With the ring's 64 MiB slabs and
/// `VICTORY_VK_STAGING_DOWN_MAX_SLABS=2`, one or two pieces held by a
/// pinned command list locked both slabs with only 2-22 MB in use:
/// 1,257,730 `out of staging slabs` refusals, `vk_texback`
/// `skipped_ring=1,349-4,003` a 10 s window (50-83 % of the water's
/// heightmap, displacement and foam readbacks dropped: the boat sank, the
/// hot tub's foam flickered). Sixteen 16 MiB slabs turn over as each
/// sixteenth of the stream passes, and a pinned piece locks 16 MiB, not
/// half the direction.
///
/// - `VICTORY_VK_STAGING_DOWN_SLAB_MB` (default 16, at least 1): bytes of
///   one down slab, at most the cap and the ring's slab. A piece bigger
///   than this (at most the ring's slab) gets a slab of its own size, so
///   nothing the ring took before is refused for size.
/// - `VICTORY_VK_STAGING_DOWN_CAP_MB` (default 256): bytes the down slabs
///   may hold together. If it is unset and the old
///   `VICTORY_VK_STAGING_DOWN_MAX_SLABS` (1..=16) is set, the cap is that
///   many ring slabs, as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DownSizes {
    /// Bytes of one down slab.
    slab: u64,
    /// Bytes all down slabs may hold.
    cap: u64,
}

/// The most slabs one direction may hold (a bound on the slab scan).
const MAX_DIR_SLABS: usize = 256;

/// [`DownSizes`] from the switches' values (`None`: unset) and the ring's
/// slab bytes.
fn down_sizes_from(
    slab_mb: Option<&str>,
    cap_mb: Option<&str>,
    legacy_slabs: Option<&str>,
    ring_slab: u64,
) -> DownSizes {
    let num = |v: Option<&str>| v.and_then(|v| v.trim().parse::<u64>().ok());
    let cap = match num(cap_mb) {
        Some(mb) => mb.max(1) << 20,
        None => match num(legacy_slabs).filter(|n| (1..=16).contains(n)) {
            Some(n) => n * ring_slab,
            None => 256 << 20,
        },
    };
    let slab = (num(slab_mb).unwrap_or(16).max(1) << 20)
        .min(cap)
        .min(ring_slab)
        .max(1);
    DownSizes { slab, cap }
}

/// The down switches' values (read once).
fn down_env() -> &'static [Option<String>; 3] {
    static ENV: std::sync::OnceLock<[Option<String>; 3]> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        [
            "VICTORY_VK_STAGING_DOWN_SLAB_MB",
            "VICTORY_VK_STAGING_DOWN_CAP_MB",
            "VICTORY_VK_STAGING_DOWN_MAX_SLABS",
        ]
        .map(|k| std::env::var(k).ok())
    })
}

/// How a direction grows: the bytes of a new slab, the bytes all its slabs
/// may hold, and the most slabs.
#[derive(Clone, Copy, Debug)]
struct Grow {
    slab: u64,
    cap: u64,
    max_n: usize,
}

impl Grow {
    /// The bytes of a new slab for a piece of `len` (a piece bigger than
    /// the slab size gets a slab of its own size, rounded up to a MiB), or
    /// `None` when the direction is at its cap.
    fn next(&self, slabs: &[Slab], len: u64) -> Option<u64> {
        let size = if len <= self.slab {
            self.slab
        } else {
            len.next_multiple_of(1 << 20)
        };
        let held: u64 = slabs.iter().map(|s| s.buf.size).sum();
        (slabs.len() < self.max_n && held + size <= self.cap).then_some(size)
    }
}

/// Bumps `len` bytes aligned to `align` into the first slab of `slabs` with
/// room (a slab with no piece pending starts again at its front). Each slab
/// holds `buf.size` bytes.
fn place(
    slabs: &mut [Slab],
    len: u64,
    align: u64,
    now: std::time::Instant,
) -> Option<(usize, u64)> {
    for (i, s) in slabs.iter_mut().enumerate() {
        if s.pending == 0 {
            // Nothing in it is pending: start again at the front.
            s.used = 0;
        }
        let off = s.used.div_ceil(align) * align;
        if off + len <= s.buf.size {
            s.used = off + len;
            s.pending += 1;
            s.last = now;
            return Some((i, off));
        }
    }
    None
}

/// What [`StagingRing::spot`] does, over `slabs` alone: space for a piece of
/// `len` in a slab there, else in a new one from `make` (given its bytes) if
/// `grow` allows. `Ok(None)`: the direction is at its cap.
#[cfg(test)]
fn claim(
    slabs: &mut Vec<Slab>,
    len: u64,
    align: u64,
    grow: Grow,
    make: impl FnOnce(u64) -> Result<Buf>,
) -> Result<Option<(usize, u64)>> {
    let now = std::time::Instant::now();
    if let Some(spot) = place(slabs, len, align, now) {
        return Ok(Some(spot));
    }
    let Some(size) = grow.next(slabs, len) else {
        return Ok(None);
    };
    let buf = make(size)?;
    slabs.push(Slab {
        buf,
        used: len,
        pending: 1,
        last: now,
    });
    Ok(Some((slabs.len() - 1, 0)))
}

/// The trailing slabs of `slabs` with no piece, idle for `idle` at `now`,
/// taken off down to `floor` slabs and `least` bytes free in the others (the
/// caller frees them).
fn trim_idle(
    slabs: &mut Vec<Slab>,
    floor: usize,
    idle: std::time::Duration,
    now: std::time::Instant,
    least: u64,
) -> Vec<Buf> {
    let mut out = Vec::new();
    while slabs.len() > floor {
        let Some((s, others)) = slabs.split_last() else {
            break;
        };
        if s.pending != 0
            || now.saturating_duration_since(s.last) < idle
            || spare::free(others) < least
        {
            break;
        }
        out.extend(slabs.pop().map(|s| s.buf));
    }
    out
}

struct Piece {
    /// Index into `Inner::slabs`.
    dir: usize,
    slab: usize,
    len: u64,
    /// Set by `commit`: the epoch after which the piece is free.
    epoch: Option<victory_mem::GpuEpoch>,
}

/// Ring state. One lock covers both directions: `commit`, `cancel` and
/// `recycle` take tickets that name no direction, and each call is short.
#[derive(Default)]
struct Inner {
    /// Slabs per direction, indexed by [`dir_index`].
    slabs: [Vec<Slab>; 3],
    /// Pieces taken and not yet freed, by ticket.
    pieces: HashMap<u64, Piece>,
    /// The last ticket handed out.
    last: u64,
    /// Bytes of pieces taken and not yet freed, per direction.
    in_use: [u64; 3],
    /// `Exhausted` refusals, per direction.
    refused: [u64; 3],
    /// A `Card` slab could not be made: that direction refuses from then on.
    card_failed: bool,
    /// H35a: the trim's last look.
    trim_looked: Option<std::time::Instant>,
    /// A slab of the direction is being made, without the lock
    /// ([`StagingRing::spot`]).
    making: [bool; 3],
}

pub struct StagingRing {
    /// A handle copy of the device the ring was made on (slabs are made on
    /// demand, and `take` has no device argument). The device must outlive
    /// the ring.
    device: ash::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    slab: u64,
    max_slabs: u32,
    inner: Mutex<Inner>,
    /// A slab being made is there, or failed.
    made: std::sync::Condvar,
    /// Wave 10D: the families slabs are shared over (`CONCURRENT`) when the
    /// copy lane (copy-backs read and write the up and down slabs) is on
    /// another family than graphics (`Queues::share`; with `async_compute`
    /// the compute family too).
    share: Option<crate::device::queues::Families>,
    has_priority: bool,
}

/// `bci` `CONCURRENT` over `share` when given (Wave 10D).
fn shared<'a>(
    bci: vk::BufferCreateInfo<'a>,
    share: &'a Option<crate::device::queues::Families>,
) -> vk::BufferCreateInfo<'a> {
    match share {
        Some(f) => bci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(f.as_slice()),
        None => bci,
    }
}

/// Frees the space of a piece that is no longer pending.
fn release(slabs: &mut [Vec<Slab>; 3], in_use: &mut [u64; 3], p: &Piece) {
    slabs[p.dir][p.slab].pending -= 1;
    in_use[p.dir] -= p.len;
}

fn find_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
) -> Option<u32> {
    // System memory first: the ReBAR types are host-visible too, but they
    // are class C's (bar.rs), and staging must not spend them.
    let fits =
        |i: u32| bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want);
    (0..mem.memory_type_count)
        .find(|&i| {
            fits(i)
                && !mem.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .or_else(|| (0..mem.memory_type_count).find(|&i| fits(i)))
}

impl StagingRing {
    /// `slab` bytes per slab, at most `max_slabs` slabs per direction.
    pub fn new(dev: &Device, slab: u64, max_slabs: u32) -> Result<StagingRing> {
        if slab == 0 {
            return Err(Error::Other("staging slab of 0 bytes".into()));
        }
        Ok(StagingRing {
            device: dev.device.clone(),
            mem: dev.mem,
            slab,
            max_slabs,
            inner: Mutex::new(Inner::default()),
            made: std::sync::Condvar::new(),
            share: dev.queues.share(),
            has_priority: dev.feats.priority.memory_priority != 0,
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One mapped buffer of `size` bytes. Up slabs are write-combined;
    /// down slabs are host-cached (coherent where the memory has it).
    fn make_slab(&self, dir: Direction, size: u64) -> Result<Buf> {
        use vk::MemoryPropertyFlags as M;
        if dir == Direction::Card {
            return self.make_card_slab();
        }
        let wants = match dir {
            Direction::Card => unreachable!(),
            Direction::Up => vec![M::HOST_VISIBLE | M::HOST_COHERENT],
            Direction::Down => vec![
                M::HOST_VISIBLE | M::HOST_CACHED | M::HOST_COHERENT,
                M::HOST_VISIBLE | M::HOST_CACHED,
            ],
        };
        let d = &self.device;
        let bci = shared(
            vk::BufferCreateInfo::default().size(size).usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            ),
            &self.share,
        );
        // SAFETY: valid create info on the device the ring was made on.
        let buffer = unsafe { d.create_buffer(&bci, None) }
            .map_err(|r| Error::vk("create_buffer (staging)", r))?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let Some(ty) = wants
            .iter()
            .find_map(|w| find_type(&self.mem, req.memory_type_bits, *w))
        else {
            // SAFETY: the buffer is ours and unused.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Unsupported("host-visible staging memory"));
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        // SAFETY: valid allocate info.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: the buffer is ours and unused.
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(Error::vk("allocate_memory (staging)", r));
            }
        };
        // SAFETY: fresh buffer and memory of matching requirements; the
        // memory is host-visible, so the mapping is valid.
        let mapped = unsafe { d.bind_buffer_memory(buffer, memory, 0) }.and_then(|()| unsafe {
            d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        });
        let mapped = match mapped {
            Ok(p) => p as *mut u8,
            Err(r) => {
                // SAFETY: the buffer and memory are ours and unused.
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(Error::vk("bind or map (staging)", r));
            }
        };
        // SAFETY: a buffer with device-address usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        // A mapped host buffer made outside `Device::buffer`: counted there
        // too, and `Device::free` (in `destroy`) takes it off again.
        super::hostmem::host_buf(size, true);
        super::hostmem::staging_slab(dir_index(dir), size, true);
        crate::vram::sys_made(
            &self.mem,
            ty,
            memory,
            req.size,
            crate::vram::SysSite::Named(match dir_index(dir) {
                0 => "staging_up",
                _ => "staging_down",
            }),
        );
        Ok(Buf {
            buffer,
            memory,
            mapped,
            address,
            size,
        })
    }

    /// The down direction's slab and cap ([`DownSizes`]).
    fn down_sizes(&self) -> DownSizes {
        let [s, c, l] = down_env();
        down_sizes_from(s.as_deref(), c.as_deref(), l.as_deref(), self.slab)
    }

    /// Bytes of one `Down` slab (`VICTORY_VK_STAGING_DOWN_SLAB_MB`).
    pub fn down_slab(&self) -> u64 {
        self.down_sizes().slab
    }

    /// Bytes the `Down` direction may hold (`VICTORY_VK_STAGING_DOWN_CAP_MB`).
    pub fn down_capacity(&self) -> u64 {
        self.down_sizes().cap
    }

    /// Bytes of one slab of `dir`.
    fn slab_size(&self, dir: Direction) -> u64 {
        match dir {
            Direction::Card => card_slab(),
            Direction::Down => self.down_slab(),
            Direction::Up => self.slab,
        }
    }

    /// How `dir` grows ([`Grow`]).
    fn grow(&self, dir: Direction) -> Grow {
        match dir {
            Direction::Card => Grow {
                slab: card_slab(),
                cap: card_slab() * card_slabs() as u64,
                max_n: card_slabs(),
            },
            Direction::Down => {
                let d = self.down_sizes();
                Grow {
                    slab: d.slab,
                    cap: d.cap,
                    max_n: MAX_DIR_SLABS,
                }
            }
            Direction::Up => Grow {
                slab: self.slab,
                cap: self.capacity_per_direction(),
                max_n: self.max_slabs as usize,
            },
        }
    }

    /// The largest piece `dir` takes: a slab (a down piece bigger than a
    /// down slab gets a slab of its own, up to the ring's slab and the cap).
    fn max_piece(&self, dir: Direction) -> u64 {
        match dir {
            Direction::Down => self.slab.min(self.down_capacity()),
            _ => self.slab_size(dir),
        }
    }

    /// One device-local, unmapped buffer of [`card_slab`] bytes (a `Card`
    /// slab): not host-visible memory, so no ReBAR is spent.
    fn make_card_slab(&self) -> Result<Buf> {
        let d = &self.device;
        let size = card_slab();
        let bci = shared(
            vk::BufferCreateInfo::default().size(size).usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            ),
            &self.share,
        );
        // SAFETY: valid create info on the device the ring was made on.
        let buffer = unsafe { d.create_buffer(&bci, None) }
            .map_err(|r| Error::vk("create_buffer (staging card)", r))?;
        // SAFETY: our buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let m = &self.mem;
        let ty = (0..m.memory_type_count).find(|&i| {
            let f = m.memory_types[i as usize].property_flags;
            req.memory_type_bits & (1 << i) != 0
                && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        });
        let Some(ty) = ty else {
            // SAFETY: the buffer is ours and unused.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Unsupported("device-local staging memory"));
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default()
            .priority(crate::vram::priority(crate::vram::Site::Buffer).unwrap_or(0.5));
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        if self.has_priority && crate::vram::priority(crate::vram::Site::Buffer).is_some() {
            ai = ai.push_next(&mut prio);
        }
        // SAFETY: valid allocate info.
        let memory = match unsafe { d.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: the buffer is ours and unused.
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(Error::vk("allocate_memory (staging card)", r));
            }
        };
        // SAFETY: fresh buffer and memory of matching requirements.
        if let Err(r) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: the buffer and memory are ours and unused.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(Error::vk("bind (staging card)", r));
        }
        // SAFETY: a buffer with device-address usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        // `Device::free` takes an unmapped buffer off `vram::Site::Buffer`
        // (and off the live allocations, through `sys_freed`).
        crate::vram::made(crate::vram::Site::Buffer, size);
        crate::vram::mem_made(
            memory,
            size,
            crate::vram::MemKind::LocalBuffer,
            crate::vram::SysSite::Named("staging_card"),
        );
        Ok(Buf {
            buffer,
            memory,
            mapped: std::ptr::null_mut(),
            address,
            size,
        })
    }

    /// Bytes the ring may hold in the up direction: `slab × max_slabs` (the
    /// down direction has its own, [`StagingRing::down_capacity`]).
    pub fn capacity_per_direction(&self) -> u64 {
        self.slab * u64::from(self.max_slabs)
    }

    /// Publishes the in-use figures to the host-memory counters.
    fn publish(in_use: &[u64; 3]) {
        super::hostmem::staging_in_use([in_use[0], in_use[1]]);
    }

    /// `len` bytes aligned to `align`. `Exhausted` (counted) when every slab
    /// is in flight or uncommitted: the caller splits the upload over
    /// submissions, it never blocks a title thread. Many threads may take
    /// at once.
    pub fn take(&self, dir: Direction, len: u64, align: u64) -> Result<Staged> {
        let card = dir == Direction::Card;
        let most = self.max_piece(dir);
        if card && len > most {
            CARD_BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(Error::Exhausted(
                "staging card piece bigger than a card slab",
            ));
        }
        if len == 0 || len > most {
            return Err(Error::Other(format!(
                "staging piece of {len} bytes, at most {most} in this direction"
            )));
        }
        let d = dir_index(dir);
        let align = align.max(1);
        // Each direction has its own slab size and cap ([`Grow`]).
        let grow = self.grow(dir);
        if card && self.lock().card_failed {
            CARD_DIAG[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(Error::Exhausted("staging card slabs"));
        }
        let (mut guard, spot) = self.spot(dir, len, align, grow);
        let Inner {
            slabs,
            pieces,
            last,
            in_use,
            refused,
            card_failed,
            ..
        } = &mut *guard;
        let spot = match spot {
            Ok(s) => s,
            Err(e) if card => {
                *card_failed = true;
                tracing::warn!(error = %e, "vk staging: no card slab; GPU detile rows stay in system memory");
                CARD_DIAG[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(Error::Exhausted("staging card slabs"));
            }
            Err(e) => return Err(e),
        };
        let (i, offset) = match spot {
            Some(s) => s,
            None => {
                refused[d] += 1;
                if card {
                    CARD_DIAG[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    super::hostmem::staging_refused(d);
                }
                return Err(Error::Exhausted("staging slabs"));
            }
        };
        *last += 1;
        let ticket = *last;
        pieces.insert(
            ticket,
            Piece {
                dir: d,
                slab: i,
                len,
                epoch: None,
            },
        );
        in_use[d] += len;
        Self::publish(in_use);
        if card {
            CARD_DIAG[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            CARD_DIAG[1].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
        }
        let buf = &slabs[d][i].buf;
        Ok(Staged {
            // SAFETY: `offset + len <= buf.size`, and the slab is mapped for
            // its whole size, so the pointer lies inside that mapping (a
            // `Card` slab is unmapped: null).
            ptr: if buf.mapped.is_null() {
                std::ptr::null_mut()
            } else {
                unsafe { buf.mapped.add(offset as usize) }
            },
            buffer: buf.buffer,
            offset,
            len,
            ticket: Ticket(ticket),
        })
    }

    /// The submission carrying `tickets` was released to a queue and ends at
    /// `epoch`. A ticket committed again keeps the later epoch. Unknown
    /// tickets are ignored.
    pub fn commit(&self, tickets: &[Ticket], epoch: victory_mem::GpuEpoch) {
        let mut guard = self.lock();
        for t in tickets {
            if let Some(p) = guard.pieces.get_mut(&t.0) {
                p.epoch = Some(match p.epoch {
                    Some(old) => old.max(&epoch),
                    None => epoch,
                });
            }
        }
    }

    /// `tickets` will never be submitted: their space is free now. A ticket
    /// that was committed is left alone: the card may still use its space.
    pub fn cancel(&self, tickets: &[Ticket]) {
        let mut guard = self.lock();
        let Inner {
            slabs,
            pieces,
            in_use,
            ..
        } = &mut *guard;
        for t in tickets {
            if matches!(pieces.get(&t.0), Some(p) if p.epoch.is_none()) {
                if let Some(p) = pieces.remove(&t.0) {
                    release(slabs, in_use, &p);
                }
            }
        }
        Self::publish(in_use);
    }

    /// Whether any of `tickets` is still taken (not cancelled, nor freed by
    /// [`StagingRing::recycle`] once its epoch passed): what a lease on
    /// memory outside the ring (`crate::produced`) waits on.
    pub fn held(&self, tickets: &[Ticket]) -> bool {
        let guard = self.lock();
        tickets.iter().any(|t| guard.pieces.contains_key(&t.0))
    }

    /// Frees the committed pieces whose epochs `done` has passed; under host
    /// memory pressure, also the idle trailing slabs ([`trim_on`]).
    pub fn recycle(&self, done: victory_mem::GpuEpoch) {
        let trimmed = {
            let mut guard = self.lock();
            let Inner {
                slabs,
                pieces,
                in_use,
                trim_looked,
                ..
            } = &mut *guard;
            pieces.retain(|_, p| {
                let passed = matches!(p.epoch, Some(e) if e.passed(&done));
                if passed {
                    release(slabs, in_use, p);
                }
                !passed
            });
            Self::publish(in_use);
            let now = std::time::Instant::now();
            if trim_on()
                && trim_looked.is_none_or(|t| now.saturating_duration_since(t) >= TRIM_LOOK)
            {
                *trim_looked = Some(now);
                // Up and down only: the card slabs are card memory.
                let mut out: Vec<(usize, Buf)> = Vec::new();
                for d in 0..2 {
                    // (Not the spare: it would be made again.)
                    let (floor, idle_for, least) = if d == 0 {
                        let idle = if phys_pressure() {
                            TRIM_IDLE
                        } else {
                            TRIM_IDLE_ALWAYS
                        };
                        (up_trim_floor(), idle, self.spare_least())
                    } else {
                        let idle = if host_pressure() {
                            TRIM_IDLE
                        } else {
                            TRIM_IDLE_ALWAYS
                        };
                        (TRIM_FLOOR, idle, 0)
                    };
                    out.extend(
                        trim_idle(&mut slabs[d], floor, idle_for, now, least)
                            .into_iter()
                            .map(|b| (d, b)),
                    );
                }
                out
            } else {
                Vec::new()
            }
        };
        // Freed outside the lock (a `vkFreeMemory` of a mapped slab may
        // take a while); no piece is in them.
        for (d, buf) in trimmed {
            TRIMMED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            TRIMMED[1].fetch_add(buf.size, std::sync::atomic::Ordering::Relaxed);
            self.free_slab(d, buf);
        }
    }

    /// Frees slab `buf` of direction `d` (0 up, 1 down), which holds no piece.
    fn free_slab(&self, d: usize, buf: Buf) {
        super::hostmem::staging_slab(d, buf.size, false);
        crate::vram::sys_freed(buf.memory);
        super::hostmem::host_buf(buf.size, false);
        super::hostmem::host_buf_site(buf.buffer, buf.size, None);
        // SAFETY: ours; no piece of it is pending, so nothing the card
        // still runs reads or writes it, and no holder has a pointer
        // into it (`Staged` lives while its piece is pending).
        unsafe {
            self.device.destroy_buffer(buf.buffer, None);
            self.device.free_memory(buf.memory, None);
        }
    }

    /// (bytes taken and not yet free, `Exhausted` refusals), indexed
    /// `[Up, Down]`.
    pub fn counts(&self) -> [(u64, u64); 2] {
        let st = self.lock();
        [(st.in_use[0], st.refused[0]), (st.in_use[1], st.refused[1])]
    }

    /// The epoch of the oldest piece not yet freed (the lowest ticket): `None`
    /// when the ring holds no piece, `Some(None)` when that piece is not
    /// committed yet. A scan of the pieces: for overflow diagnostics only.
    pub(crate) fn oldest_piece_epoch(&self) -> Option<Option<victory_mem::GpuEpoch>> {
        let st = self.lock();
        st.pieces
            .iter()
            .min_by_key(|(t, _)| **t)
            .map(|(_, p)| p.epoch)
    }

    /// Frees every slab. The card must be idle: nothing may still read or
    /// write the ring (the caller waits first).
    pub fn destroy(self, dev: &Device) {
        let inner = self
            .inner
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        for (d, slabs) in inner.slabs.into_iter().enumerate() {
            for slab in slabs {
                if d < 2 {
                    super::hostmem::staging_slab(d, slab.buf.size, false);
                }
                dev.free(&slab.buf);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use victory_mem::GpuEpoch;

    use super::{
        Buf, Direction, DownSizes, Grow, Slab, Staged, StagingRing, claim, down_sizes_from,
        host_pressure, set_host_pressure, take_trim_report, trim_idle,
    };
    use crate::error::Error;
    use crate::testkit::Kit;

    fn e(v: u64) -> GpuEpoch {
        GpuEpoch([v, 0, 0])
    }

    const MIB: u64 = 1 << 20;

    /// A slab buffer with no Vulkan objects behind it (the CPU tests).
    fn fake(size: u64) -> crate::error::Result<Buf> {
        Ok(Buf {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
            address: 0,
            size,
        })
    }

    /// 12-17: the down direction's sizes: 16 MiB slabs and a 256 MiB cap by
    /// default (not the ring's 64 MiB slabs); the old slab-count switch
    /// still sets the cap when the new one is unset; the slab never passes
    /// the cap or the ring's slab.
    #[test]
    fn vk_cpu_down_sizes_default_small_slabs_and_keep_the_old_switch() {
        let ring = 64 * MIB;
        assert_eq!(
            down_sizes_from(None, None, None, ring),
            DownSizes {
                slab: 16 * MIB,
                cap: 256 * MIB
            }
        );
        // `VICTORY_VK_STAGING_DOWN_MAX_SLABS=2` alone: the old 128 MiB cap,
        // now in 16 MiB slabs.
        assert_eq!(
            down_sizes_from(None, None, Some("2"), ring),
            DownSizes {
                slab: 16 * MIB,
                cap: 128 * MIB
            }
        );
        // The new cap wins over the old switch; out-of-range old values are
        // ignored.
        assert_eq!(
            down_sizes_from(None, Some("64"), Some("2"), ring).cap,
            64 * MIB
        );
        assert_eq!(down_sizes_from(None, None, Some("99"), ring).cap, 256 * MIB);
        // Slab: at least 1 MiB, at most the cap and the ring's slab.
        assert_eq!(down_sizes_from(Some("0"), None, None, ring).slab, MIB);
        assert_eq!(
            down_sizes_from(Some("32"), Some("8"), None, ring).slab,
            8 * MIB
        );
        assert_eq!(down_sizes_from(None, None, None, MIB).slab, MIB);
    }

    /// 12-17 (2.5 h playtest): one or two pieces a pinned command list holds
    /// must not lock the down direction. With the down sizes, a stream of
    /// readbacks (~22 MB in flight) cycles across slabs without a refusal
    /// while slab 0 holds a pinned, unretired piece (and slab 1 another);
    /// with the old shape (2 slabs of 64 MiB) the same pins refuse.
    #[test]
    fn vk_cpu_down_slabs_cycle_past_a_pinned_piece() {
        let d = down_sizes_from(None, None, None, 64 * MIB);
        let grow = Grow {
            slab: d.slab,
            cap: d.cap,
            max_n: super::MAX_DIR_SLABS,
        };
        let mut slabs: Vec<Slab> = Vec::new();
        // The pinned pieces: never released in this test.
        let pin0 = claim(&mut slabs, 64 << 10, 256, grow, fake)
            .unwrap()
            .unwrap();
        assert_eq!(pin0, (0, 0));
        assert_eq!(slabs[0].buf.size, 16 * MIB, "down slabs are down_slab()");
        // Fill slab 0 so the next piece goes to slab 1, then pin one there.
        let rest = claim(&mut slabs, 16 * MIB - (64 << 10), 1, grow, fake)
            .unwrap()
            .unwrap();
        assert_eq!(rest.0, 0);
        let pin1 = claim(&mut slabs, 64 << 10, 256, grow, fake)
            .unwrap()
            .unwrap();
        assert_eq!(pin1.0, 1);
        // `rest` retires; slab 0 still has `pin0` pending, so it stays put.
        slabs[rest.0].pending -= 1;
        // Stream: 2 MiB readbacks, 11 in flight (22 MB), oldest retiring
        // first, over ~1.5 GB.
        let mut flight: std::collections::VecDeque<usize> = Default::default();
        let mut used: std::collections::BTreeSet<usize> = Default::default();
        for n in 0..768 {
            let got = claim(&mut slabs, 2 * MIB, 256, grow, fake).unwrap();
            let Some((i, off)) = got else {
                panic!("refused at piece {n} with {} slabs", slabs.len());
            };
            assert!(off + 2 * MIB <= slabs[i].buf.size);
            used.insert(i);
            flight.push_back(i);
            if flight.len() > 11 {
                let old = flight.pop_front().unwrap();
                slabs[old].pending -= 1;
            }
        }
        assert!(used.len() >= 2, "the stream cycles across slabs: {used:?}");
        assert!(
            slabs.iter().map(|s| s.buf.size).sum::<u64>() <= d.cap,
            "within the cap"
        );
        assert!(slabs.iter().all(|s| s.buf.size == d.slab));
        // A piece bigger than a down slab gets a slab of its own size.
        let big = claim(&mut slabs, 20 * MIB, 256, grow, fake)
            .unwrap()
            .unwrap();
        assert_eq!(slabs[big.0].buf.size, 20 * MIB);

        // The old shape: 2 slabs of 64 MiB, one pinned piece in each.
        let old = Grow {
            slab: 64 * MIB,
            cap: 128 * MIB,
            max_n: 2,
        };
        let mut slabs: Vec<Slab> = Vec::new();
        claim(&mut slabs, 64 << 10, 256, old, fake)
            .unwrap()
            .unwrap();
        let fill = claim(&mut slabs, 64 * MIB - (64 << 10), 1, old, fake)
            .unwrap()
            .unwrap();
        claim(&mut slabs, 64 << 10, 256, old, fake)
            .unwrap()
            .unwrap();
        slabs[fill.0].pending -= 1;
        // The same stream (11 in flight, oldest retiring first).
        let mut refused = 0;
        let mut flight: std::collections::VecDeque<usize> = Default::default();
        for _ in 0..128 {
            match claim(&mut slabs, 2 * MIB, 256, old, fake).unwrap() {
                Some((i, _)) => flight.push_back(i),
                None => refused += 1,
            }
            if flight.len() > 11 {
                let o = flight.pop_front().unwrap();
                slabs[o].pending -= 1;
            }
        }
        assert!(refused > 0, "the old shape locks up behind two pins");
    }

    #[test]
    fn vk_gpu_card_pieces_are_device_local_unmapped_and_round_trip() {
        // vk-submit-gpu-bubble (12-10): a Card piece has no CPU pointer and
        // holds what the card copies into it; its cap is its own (here the
        // ring's 2 slabs, VICTORY_VK_DETILE_VRAM_MB permitting).
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let ring = StagingRing::new(d, 1 << 20, 2).unwrap();
        let up = ring.take(Direction::Up, 4096, 256).unwrap();
        let card = ring.take(Direction::Card, 4096, 256).unwrap();
        let down = ring.take(Direction::Down, 4096, 256).unwrap();
        assert!(card.ptr.is_null());
        assert_ne!(card.buffer, up.buffer);
        // SAFETY: ours, 4096 bytes.
        let w = unsafe { std::slice::from_raw_parts_mut(up.ptr, 4096) };
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i * 7) ^ 0x3C) as u8;
        }
        d.once(|cb| {
            let r = [vk::BufferCopy::default()
                .src_offset(up.offset)
                .dst_offset(card.offset)
                .size(4096)];
            // SAFETY: recording; ring buffers live.
            unsafe { d.device.cmd_copy_buffer(cb, up.buffer, card.buffer, &r) };
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            // SAFETY: recording.
            unsafe {
                d.device
                    .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b))
            };
            let r = [vk::BufferCopy::default()
                .src_offset(card.offset)
                .dst_offset(down.offset)
                .size(4096)];
            // SAFETY: as above.
            unsafe { d.device.cmd_copy_buffer(cb, card.buffer, down.buffer, &r) };
            d.host_read_barrier(cb);
        })
        .unwrap();
        // SAFETY: ours, 4096 bytes.
        let r = unsafe { std::slice::from_raw_parts(down.ptr, 4096) };
        assert_eq!(r, &w[..]);
        ring.commit(&[up.ticket, card.ticket, down.ticket], e(1));
        ring.recycle(e(1));
        assert_eq!(ring.counts()[0].0, 0);
        ring.destroy(d);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_card_slabs_have_their_own_size_and_turn_over() {
        // vk-submit-pace-and-detile (12-10): Card slabs are `card_slab()`
        // bytes whatever the ring's slab; a piece bigger than one is refused
        // (counted, `Exhausted`, so the detile falls back to an up piece);
        // a slab whose pieces all passed starts again at its front.
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let ring = StagingRing::new(d, 1 << 20, 2).unwrap();
        let cs = super::card_slab();
        let big0 = super::CARD_BIG.load(std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(
            ring.take(Direction::Card, cs + 1, 256),
            Err(Error::Exhausted(_))
        ));
        assert!(super::CARD_BIG.load(std::sync::atomic::Ordering::Relaxed) > big0);
        let a = ring.take(Direction::Card, cs / 2, 256).unwrap();
        let b = ring.take(Direction::Card, cs / 2, 256).unwrap();
        assert_eq!(a.buffer, b.buffer, "two halves share a card slab");
        assert_eq!((a.offset, b.offset), (0, cs / 2));
        // Full: the next piece needs a second slab (the cap permitting).
        let c = ring.take(Direction::Card, 4096, 256).unwrap();
        assert_ne!(c.buffer, a.buffer);
        ring.commit(&[a.ticket, b.ticket, c.ticket], e(1));
        ring.recycle(e(1));
        let again = ring.take(Direction::Card, 4096, 256).unwrap();
        assert_eq!((again.buffer, again.offset), (a.buffer, 0));
        ring.cancel(&[again.ticket]);
        ring.destroy(d);
        k.vvl_check().unwrap();
    }

    /// H35a: the trim takes only trailing slabs with no piece, idle long
    /// enough, down to the floor; a busy or fresh slab stops it.
    #[test]
    fn vk_cpu_h35a_staging_trim_takes_idle_trailing_slabs_only() {
        let now = std::time::Instant::now() + std::time::Duration::from_secs(100);
        let old = now - std::time::Duration::from_secs(60);
        let slab = |pending: u32, last: std::time::Instant, size: u64| Slab {
            buf: Buf {
                buffer: vk::Buffer::null(),
                memory: vk::DeviceMemory::null(),
                mapped: std::ptr::null_mut(),
                address: 0,
                size,
            },
            used: 0,
            pending,
            last,
        };
        let idle = std::time::Duration::from_secs(10);
        // [busy, idle, idle, fresh, idle, idle]: the last two go, then the
        // fresh one stops the trim.
        let mut v = vec![
            slab(1, old, 1),
            slab(0, old, 2),
            slab(0, old, 3),
            slab(0, now, 4),
            slab(0, old, 5),
            slab(0, old, 6),
        ];
        let out = trim_idle(&mut v, 2, idle, now, 0);
        assert_eq!(out.iter().map(|b| b.size).collect::<Vec<_>>(), vec![6, 5]);
        assert_eq!(v.len(), 4);
        // A pending piece at the end stops it.
        let mut v = vec![
            slab(0, old, 1),
            slab(0, old, 2),
            slab(0, old, 3),
            slab(1, old, 4),
        ];
        assert!(trim_idle(&mut v, 0, idle, now, 0).is_empty());
        // Never under the floor.
        let mut v = vec![slab(0, old, 1), slab(0, old, 2), slab(0, old, 3)];
        // (Slabs of 1, 2 and 3 bytes, all empty.)
        assert!(
            trim_idle(&mut v, 2, idle, now, 4).is_empty(),
            "the spare stays"
        );
        assert_eq!(trim_idle(&mut v, 2, idle, now, 3).len(), 1);
        assert_eq!(v.len(), 2);
        set_host_pressure(true);
        assert!(host_pressure());
        assert!(take_trim_report().starts_with("staging_trim="));
        set_host_pressure(false);
    }

    #[test]
    fn vk_gpu_ring_recycles_by_epoch_and_refuses_when_full() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let ring = StagingRing::new(d, 1 << 20, 2).unwrap();
        // Up → card → Down round trip.
        let up = ring.take(Direction::Up, 4096, 256).unwrap();
        let down = ring.take(Direction::Down, 4096, 256).unwrap();
        for s in [&up, &down] {
            assert_eq!(s.offset % 256, 0);
            assert!(s.len >= 4096);
        }
        // SAFETY: ours, 4096 bytes.
        let w = unsafe { std::slice::from_raw_parts_mut(up.ptr, 4096) };
        for (i, b) in w.iter_mut().enumerate() {
            *b = (i ^ 0x5A) as u8;
        }
        d.once(|cb| {
            let r = [vk::BufferCopy::default()
                .src_offset(up.offset)
                .dst_offset(down.offset)
                .size(4096)];
            // SAFETY: recording; ring buffers live.
            unsafe { d.device.cmd_copy_buffer(cb, up.buffer, down.buffer, &r) };
            d.host_read_barrier(cb);
        })
        .unwrap();
        // SAFETY: ours, 4096 bytes.
        let r = unsafe { std::slice::from_raw_parts(down.ptr, 4096) };
        assert_eq!(r, &w[..]);
        ring.commit(&[up.ticket, down.ticket], e(1));

        // Fill the Up direction (2 slabs of 1 MiB): then it refuses, counted.
        let mut held: Vec<Staged> = Vec::new();
        let err = loop {
            match ring.take(Direction::Up, 256 << 10, 256) {
                Ok(s) => held.push(s),
                Err(e) => break e,
            }
            assert!(held.len() <= 8, "more than 2 MiB handed out");
        };
        assert!(matches!(err, Error::Exhausted(_)), "{err}");
        assert!(
            held.len() >= 6,
            "only {} pieces of 256 KiB from 2 MiB",
            held.len()
        );
        assert!(ring.counts()[0].1 >= 1, "refusal not counted");
        // Pieces in flight never overlap.
        for (i, a) in held.iter().enumerate() {
            for b in &held[i + 1..] {
                if a.buffer == b.buffer {
                    assert!(a.offset + a.len <= b.offset || b.offset + b.len <= a.offset);
                }
            }
        }
        // Uncommitted space is never recycled, however late the epoch.
        ring.recycle(e(1_000));
        assert!(ring.take(Direction::Up, 256 << 10, 256).is_err());
        // Committed at 5: not free at 4, free at 5.
        let tickets: Vec<_> = held.iter().map(|s| s.ticket).collect();
        ring.commit(&tickets, e(5));
        ring.recycle(e(4));
        assert!(ring.take(Direction::Up, 256 << 10, 256).is_err());
        ring.recycle(e(5));
        let again = ring.take(Direction::Up, 256 << 10, 256).unwrap();
        // Cancelled space is free at once.
        let in_use = ring.counts()[0].0;
        ring.cancel(&[again.ticket]);
        assert!(ring.counts()[0].0 < in_use);
        // The Down direction is separate: still has room.
        assert!(ring.take(Direction::Down, 256 << 10, 256).is_ok());

        // The oldest outstanding piece (lowest ticket): none, uncommitted, its epoch.
        let r2 = StagingRing::new(d, 1 << 20, 2).unwrap();
        assert_eq!(r2.oldest_piece_epoch(), None);
        let first = r2.take(Direction::Up, 4096, 256).unwrap();
        let second = r2.take(Direction::Up, 4096, 256).unwrap();
        assert_eq!(r2.oldest_piece_epoch(), Some(None));
        r2.commit(&[second.ticket], e(9));
        assert_eq!(
            r2.oldest_piece_epoch(),
            Some(None),
            "oldest still uncommitted"
        );
        r2.commit(&[first.ticket], e(3));
        assert_eq!(r2.oldest_piece_epoch(), Some(Some(e(3))));
        r2.recycle(e(3));
        assert_eq!(r2.oldest_piece_epoch(), Some(Some(e(9))));
        r2.recycle(e(9));
        assert_eq!(r2.oldest_piece_epoch(), None);
        r2.destroy(d);

        // Many threads taking at once get disjoint space.
        let ring = std::sync::Arc::new(ring);
        let got: Vec<(u64, u64, u64)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8)
                .map(|_| {
                    let ring = &ring;
                    s.spawn(move || {
                        let mut v = Vec::new();
                        for _ in 0..16 {
                            if let Ok(p) = ring.take(Direction::Down, 4096, 64) {
                                v.push((ash::vk::Handle::as_raw(p.buffer), p.offset, p.len));
                            }
                        }
                        v
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        assert!(!got.is_empty());
        for (i, a) in got.iter().enumerate() {
            for b in &got[i + 1..] {
                if a.0 == b.0 {
                    assert!(a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1, "overlap {a:?} {b:?}");
                }
            }
        }
        // SAFETY: no other user is left (threads joined).
        let ring = std::sync::Arc::try_unwrap(ring).ok().unwrap();
        // SAFETY: the card is idle (`once` waits).
        unsafe { d.device.device_wait_idle() }.unwrap();
        ring.destroy(d);
        k.vvl_check().unwrap();
    }
}
