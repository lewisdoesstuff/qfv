//! Slab defragmentation: structures in nearly-empty slabs move into fuller
//! ones, so the empty ones go back to the driver.
//!
//! # Why
//! A 50-minute 4K city session left 97 slabs, 1,112 MB held for 267 MB of
//! live structures: a cutscene's BLASes fill slabs together and leave them in
//! any order, and one survivor keeps its whole 8 or 16 MiB slab. Fullest-fit
//! placement slows that; it never undoes it.
//!
//! # How
//! [`defrag_plan`] names the victims: per class, slabs at most a given
//! part full, **all** of whose structures can move, and whose bytes the
//! class's other slabs have room for. [`clone_blas_batch`] gives each moved
//! structure a slot in a slab that exists already (a move into a new slab
//! frees nothing) and records `vkCmdCopyAccelerationStructureKHR(CLONE)`.
//! [`DefragPace`] says how often and how much: a trickle in normal play, a
//! burst when more than half of a large pool is holes or the card is short.
//!
//! # A move is two steps
//! Lists are recorded in another order than they are submitted, so a copy may
//! neither read a structure whose build is only recorded, nor may its target
//! be named by a list before the card wrote it. So the copy is recorded, and
//! only once its recording has run (the card wrote [`record_ran_mark`]'s
//! word) does the builder point its map at the copy. [`Writes`] says whether
//! the source is written by nothing that has not run, and whether anything
//! was recorded to write it since the copy: then the copy is stale and is
//! dropped. Compaction's copies follow the same two steps.
//!
//! What seldom or never moves (TLASes, BLASes the title refits) has slabs of
//! its own ([`Mobility`]), so that one does not pin a slab of static BLASes.

use std::sync::atomic::AtomicBool;

use super::*;

/// `VICTORY_VK_RT_DEFRAG` (on; `=0` / `off`: slabs are never compacted, and
/// all structures share the slabs of their size class, as before).
pub fn defrag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_DEFRAG").map_or(true, |v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

/// [`AccelSlab::class`] of the structures the defrag seldom moves is their
/// size class plus this.
pub(super) const FIXED_CLASS: u8 = 2;
/// Passes a victim stays closed to new structures.
const DRAIN_PASSES: u8 = 8;
/// Passes a slab whose structure found no room is left alone.
const SKIP_PASSES: u8 = 8;

/// Which slabs a structure goes into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mobility {
    /// A BLAS the title does not refit: the defrag moves it.
    Static,
    /// A TLAS (never moved), or a BLAS the title refits (moved only when it
    /// has been left alone for long).
    Fixed,
}

impl Mobility {
    pub(super) fn of_blas(updatable: bool) -> Mobility {
        if updatable {
            Mobility::Fixed
        } else {
            Mobility::Static
        }
    }

    pub(super) fn class_offset(self) -> u8 {
        match self {
            Mobility::Fixed if defrag_on() => FIXED_CLASS,
            _ => 0,
        }
    }
}

/// The writes of one structure: how many were recorded, and how many of
/// their recordings have run on the card.
///
/// While a copy of it is under way nothing is recorded to write it: a build
/// that would go in place gets a new structure ([`Writes::write_in_place`]).
#[derive(Debug, Default)]
pub struct Writes {
    recorded: AtomicU64,
    ran: AtomicU64,
    /// The frame of the last recorded write.
    at: AtomicU64,
    /// Spoken for: its compacted size is asked, or a copy is under way.
    taken: AtomicBool,
    /// A recorded copy reads it.
    copying: AtomicBool,
}

impl Writes {
    /// The first build of the structure is being recorded in `frame`; before
    /// others can find it.
    pub fn note_recorded(&self, frame: u64) {
        self.at.store(frame, Ordering::Relaxed);
        self.recorded.fetch_add(1, Ordering::SeqCst);
    }

    /// Whether a build may write the structure in place; the write is then
    /// noted. Under the lock its owner is found under. `false`: a copy of it
    /// is under way (or ends just now), build a new one.
    pub fn write_in_place(&self, frame: u64) -> bool {
        // Noted first, `copying` read second; `begin_copy` the other way
        // round: one of the two sees the other.
        self.note_recorded(frame);
        !self.copying.load(Ordering::SeqCst)
    }

    /// A copy of the structure is about to be recorded, by who has
    /// [taken](Writes::take) it: the stamp of what it copies. `None`: it is
    /// being written, there must be no copy.
    pub fn begin_copy(&self) -> Option<u64> {
        self.copying.store(true, Ordering::SeqCst);
        let stamp = self.stamp();
        if stamp.is_none() {
            self.copying.store(false, Ordering::SeqCst);
        }
        stamp
    }

    /// A recording that writes the structure has run on the card. One that
    /// never ran is never noted: the structure then never moves.
    pub fn note_ran(&self) {
        self.ran.fetch_add(1, Ordering::AcqRel);
    }

    /// The stamp of the structure's contents, if every recorded write of it
    /// has run. `None`: not built yet, or being written.
    pub fn stamp(&self) -> Option<u64> {
        // `ran` first: it never passes `recorded`, so equal values were
        // equal at the moment of the first load.
        let ran = self.ran.load(Ordering::Acquire);
        (ran > 0 && self.recorded.load(Ordering::SeqCst) == ran).then_some(ran)
    }

    /// Frames since the last recorded write.
    pub fn idle(&self, now: u64) -> u64 {
        now.saturating_sub(self.at.load(Ordering::Relaxed))
    }

    /// Takes the structure for one copy (or its compacted-size query);
    /// `false`: another has it.
    pub fn take(&self) -> bool {
        !self.taken.swap(true, Ordering::AcqRel)
    }

    /// Ends [`take`](Writes::take), and the copy.
    pub fn release(&self) {
        self.copying.store(false, Ordering::SeqCst);
        self.taken.store(false, Ordering::Release);
    }

    pub fn taken(&self) -> bool {
        self.taken.load(Ordering::Acquire)
    }
}

/// Records a write of a nonzero word into `scratch`'s host-visible memory at
/// the end of `cb`'s work so far, and returns the word's mapping: nonzero
/// once the card has run `cb`, 0 if `cb` was never submitted.
pub fn record_ran_mark(
    dev: &Device,
    cb: vk::CommandBuffer,
    scratch: &mut BuildScratch,
) -> Result<usize> {
    let stock = scratch.stock.as_deref().map(|s| (s, K_INSTANCES));
    let (buf, off, _, mapped) = scratch.instances.alloc_in(dev, 4, 16, stock)?;
    if mapped.is_null() {
        return Err(Error::Other("no host-visible memory for a mark".into()));
    }
    // SAFETY: 4 mapped bytes of `scratch`, 16-aligned.
    unsafe { mapped.cast::<u32>().write(0) };
    // SAFETY: `cb` is recording outside a render pass; `buf` has
    // `TRANSFER_DST` usage and 4 bytes at `off`.
    unsafe { dev.device.cmd_fill_buffer(cb, buf, off, 4, 1) };
    record_dep(
        dev,
        cb,
        (
            vk::PipelineStageFlags2::CLEAR,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        ),
    );
    Ok(mapped as usize)
}

/// One slab as [`defrag_plan`] sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabFill {
    pub id: u64,
    pub class: u8,
    pub cap: u64,
    pub used: u64,
    pub max_free: u64,
    /// An earlier pass is emptying it.
    pub draining: bool,
    /// An earlier pass found no room for one of its structures.
    pub skip: bool,
}

/// How often a defrag pass runs and how much it moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefragPace {
    /// Frames between passes.
    pub every: u64,
    /// Victims at most this full (per mille of the slab).
    pub fill_pm: u64,
    /// Most slabs a pass empties.
    pub victims: usize,
    /// Most bytes and structures a pass moves.
    pub bytes: u64,
    pub moves: usize,
}

/// Holes under this many bytes are left: the pool's normal slack.
const HOLE_MIN: u64 = 48 << 20;
/// Holes over this many bytes, and over half of the pool, call for a burst.
const HOLE_BURST: u64 = 128 << 20;
/// A burst runs this many times as often as the trickle.
pub const BURST: u64 = 12;

/// The pace for a pool of `held` bytes with `used` of them in structures;
/// `base` is the trickle's. `None`: nothing worth moving.
///
/// At four slabs a second a pool of 97 slabs took minutes to empty while the
/// card paged at 6 fps, so a burst runs twelve times as often, over more
/// slabs and fuller ones, and each pass moves no more than the trickle's: a
/// clone runs at ~10 GB/s (RTX 3070 Ti), 1.5 ms of a frame for 16 MiB.
pub fn defrag_pace(
    held: u64,
    used: u64,
    pressure: crate::mem::VramPressure,
    base: DefragPace,
) -> Option<DefragPace> {
    let hole = held.saturating_sub(used);
    if hole < HOLE_MIN {
        return None;
    }
    let short = pressure >= crate::mem::VramPressure::High;
    if short || (hole >= HOLE_BURST && hole > used) {
        Some(DefragPace {
            every: (base.every / BURST).max(1),
            fill_pm: base.fill_pm.max(600),
            victims: base.victims * 2,
            ..base
        })
    } else {
        Some(base)
    }
}

/// The trickle: every `VICTORY_VK_RT_DEFRAG_FRAMES` frames (default 60)
/// slabs at most `VICTORY_VK_RT_DEFRAG_FILL_PM` per mille full (default
/// 350), at most `VICTORY_VK_RT_DEFRAG_MB` (default 16).
pub fn defrag_base() -> DefragPace {
    static P: OnceLock<DefragPace> = OnceLock::new();
    *P.get_or_init(|| {
        let num = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(d)
        };
        DefragPace {
            every: num("VICTORY_VK_RT_DEFRAG_FRAMES", 60).max(1),
            fill_pm: num("VICTORY_VK_RT_DEFRAG_FILL_PM", 350).min(900),
            victims: 4,
            bytes: num("VICTORY_VK_RT_DEFRAG_MB", 16).clamp(1, 1024) << 20,
            moves: 256,
        }
    })
}

/// The victims among `slabs` (ids), emptiest first in each class, at most
/// `max` in all: slabs at most `fill_pm` per mille full, every byte of which
/// is of a structure that can move now (`movable`, bytes by slab id), as long
/// as the class's other live slabs keep free space for the victims' bytes
/// with a 25 % margin (fragmentation).
///
/// A slab with one structure that cannot move is no victim: moving the rest
/// frees nothing, and it would be the emptiest slab, and so named again,
/// for ever.
pub fn defrag_plan(
    slabs: &[SlabFill],
    movable: &HashMap<u64, u64>,
    fill_pm: u64,
    max: usize,
) -> Vec<u64> {
    let mut out = Vec::new();
    for class in 0..2 * FIXED_CLASS {
        let mut in_class: Vec<&SlabFill> = slabs
            .iter()
            .filter(|s| s.class == class && s.used > 0)
            .collect();
        in_class.sort_by_key(|s| (s.used, s.id));
        // Room in live slabs only (a move into the empty spare frees
        // nothing) that no pass is emptying.
        let mut room: u64 = in_class
            .iter()
            .filter(|s| !s.draining)
            .map(|s| s.cap - s.used)
            .sum();
        let mut moving = 0u64;
        for s in in_class {
            if out.len() >= max || s.used * 1000 > s.cap * fill_pm {
                break;
            }
            if s.skip || movable.get(&s.id).copied().unwrap_or(0) < s.used {
                continue;
            }
            let own = if s.draining { 0 } else { s.cap - s.used };
            let need = moving + s.used;
            if need + need / 4 > room - own {
                break;
            }
            room -= own;
            moving = need;
            out.push(s.id);
        }
    }
    out
}

/// The slabs of `dev` now (for [`defrag_plan`] and the 10 s line).
pub fn slab_fills(dev: &Device) -> Vec<SlabFill> {
    let pool = accel_slab_pool().lock().unwrap_or_else(|e| e.into_inner());
    pool.by_dev
        .get(&dev.device.handle().as_raw())
        .map(|v| {
            v.iter()
                .map(|s| SlabFill {
                    id: s.id,
                    class: s.class,
                    cap: s.buf.size,
                    used: s.list.used,
                    max_free: s.list.max_free,
                    draining: s.draining > 0,
                    skip: s.skip > 0,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A pass begins: `victims` are closed to new structures for the next
/// [`DRAIN_PASSES`] passes, older marks age by one. Under memory pressure the
/// one empty slab a class keeps goes back to the driver too.
pub fn slabs_mark(dev: &Device, victims: &[u64], pressure: crate::mem::VramPressure) {
    let mut pool = accel_slab_pool().lock().unwrap_or_else(|e| e.into_inner());
    let Some(slabs) = pool.by_dev.get_mut(&dev.device.handle().as_raw()) else {
        return;
    };
    for s in slabs.iter_mut() {
        s.skip = s.skip.saturating_sub(1);
        s.draining = if victims.contains(&s.id) {
            DRAIN_PASSES
        } else {
            s.draining.saturating_sub(1)
        };
    }
    if pressure >= crate::mem::VramPressure::Over {
        AccelSlabPool::free_empty(dev, slabs, 0);
    }
}

/// Structures moved and bytes moved by defrag passes, and structures left
/// for want of room: the 10 s line's `defrag=`.
pub static DEFRAG_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Accel {
    /// The slab this structure's storage is in (`None`: a dedicated buffer).
    pub fn slab_id(&self) -> Option<u64> {
        match self.store {
            AccelStore::Slab { slab_id, .. } => Some(slab_id),
            AccelStore::Dedicated(_) => None,
        }
    }

    /// The slab and the bytes this structure takes in it, as
    /// [`SlabFill::used`] counts them.
    pub fn slab_use(&self) -> Option<(u64, u64)> {
        match self.store {
            AccelStore::Slab { slab_id, len, .. } => Some((slab_id, len)),
            AccelStore::Dedicated(_) => None,
        }
    }
}

impl AccelSlabPool {
    /// A slot for a copy of the structure `len` bytes long in slab `from`:
    /// in the fullest slab of the same class that has room, is live, is not
    /// in `avoid` and is not being emptied. `None` when there is none (no
    /// slab is made).
    fn alloc_beside(
        &mut self,
        dev_key: u64,
        from: u64,
        len: u64,
        avoid: &[u64],
    ) -> Option<(vk::Buffer, u64, AccelStore)> {
        let slabs = self.by_dev.get_mut(&dev_key)?;
        let class = slabs.iter().find(|s| s.id == from)?.class;
        let s = slabs
            .iter_mut()
            .filter(|s| {
                s.class == class
                    && s.list.live > 0
                    && s.draining == 0
                    && s.list.max_free >= len
                    && !avoid.contains(&s.id)
            })
            .max_by_key(|s| s.list.used)?;
        let offset = s.list.alloc(len)?;
        Some((
            s.buf.buffer,
            offset,
            AccelStore::Slab {
                dev_key,
                slab_id: s.id,
                offset,
                len,
            },
        ))
    }
}

/// A clone of each of `srcs` (BLASes in slabs) in a slab that is not in
/// `avoid` and exists already, recorded as
/// `vkCmdCopyAccelerationStructureKHR(CLONE)` on `cb`, then one barrier that
/// makes the clones visible to later builds and traces. `None` for a source
/// with no room outside `avoid`: it stays, and its slab is no victim for a
/// while. The caller has seen every write of the sources run, and keeps
/// sources and clones alive until `cb` has run.
pub fn clone_blas_batch(
    dev: &Device,
    cb: vk::CommandBuffer,
    srcs: &[&Accel],
    avoid: &[u64],
) -> Result<Vec<Option<Accel>>> {
    let f = accel_fns(dev)?;
    let dev_key = dev.device.handle().as_raw();
    let mut out = Vec::with_capacity(srcs.len());
    let mut any = false;
    for src in srcs {
        let place = src.slab_use().and_then(|(from, len)| {
            let mut pool = accel_slab_pool().lock().unwrap_or_else(|e| e.into_inner());
            let place = pool.alloc_beside(dev_key, from, len, avoid);
            if place.is_none()
                && let Some(s) = pool
                    .by_dev
                    .get_mut(&dev_key)
                    .and_then(|v| v.iter_mut().find(|s| s.id == from))
            {
                s.skip = SKIP_PASSES;
            }
            place
        });
        // A failure gave the slot back (`create_on`): this one stays put.
        let dst = place.and_then(|p| create_on(dev, f, src.ty, src.size, p).ok());
        let Some(dst) = dst else {
            DEFRAG_STATS[2].fetch_add(1, Ordering::Relaxed);
            out.push(None);
            continue;
        };
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src.handle)
            .dst(dst.handle)
            .mode(vk::CopyAccelerationStructureModeKHR::CLONE);
        // SAFETY: `cb` is recording outside a render pass; `src` is built
        // (the caller's contract); `dst` holds `src.size` bytes (CLONE needs
        // the source's size) and is kept alive by the caller.
        unsafe { f.cmd_copy_acceleration_structure(cb, &info) };
        DEFRAG_STATS[0].fetch_add(1, Ordering::Relaxed);
        DEFRAG_STATS[1].fetch_add(src.size, Ordering::Relaxed);
        any = true;
        out.push(Some(dst));
    }
    if any {
        barrier(dev, cb);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
