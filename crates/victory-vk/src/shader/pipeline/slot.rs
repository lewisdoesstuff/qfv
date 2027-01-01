//! A ticket's results, and what [`super::CompilePool::get`] reads of them.
//!
//! A recording asks for each of its pipelines once, so nearly every `get`
//! finds the slot's memory in no near cache: what it takes is the lines it
//! touches. A made pipeline's handle, facts and age are therefore in 128 bytes
//! ([`Made`]) beside the other tickets', and the frame number is written there only
//! every [`FRAMES`] frames (the writes of one thread took the line from the
//! others at each frame's start).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use ash::vk::{self, Handle};

use super::{Pipeline, RecreateSpec, Result, StagePush, WaitOnce};

/// A pipeline in use is noted as used at least this often. (The eviction's
/// ages are hundreds of frames, its sweeps 60 frames apart.)
const FRAMES: u32 = 8;

/// A [`Pipeline`] but for its handle, copied whole. (In 4-byte pieces, so that
/// [`Made`] has room for the rest; made of narrower ones each, the copy of the
/// result waited for their stores.)
#[repr(C)]
#[derive(Clone, Copy)]
struct Facts {
    push: [StagePush; 6],
    /// The `VkPipelineLayout`.
    layout: [u32; 2],
    push_bytes: u16,
    compute: bool,
    /// `OPTIMISED` and on.
    flags: u8,
}

const OPTIMISED: u8 = 1;
const ROBUST: u8 = 2;
const STRIP_CUT: u8 = 4;
const UAV_WRITES: u8 = 8;
const HAS_DYNAMIC_STRIDE: u8 = 16;
const USES_RAY_QUERY: u8 = 32;

impl Facts {
    fn of(p: &Pipeline) -> Facts {
        let raw = p.layout.as_raw();
        let bit = |on: bool, bit: u8| if on { bit } else { 0 };
        debug_assert!(p.push_bytes <= u32::from(u16::MAX));
        Facts {
            push: p.push,
            layout: [raw as u32, (raw >> 32) as u32],
            push_bytes: p.push_bytes as u16,
            compute: p.bind_point == vk::PipelineBindPoint::COMPUTE,
            flags: bit(p.optimised, OPTIMISED)
                | bit(p.robust, ROBUST)
                | bit(p.strip_cut, STRIP_CUT)
                | bit(p.uav_writes, UAV_WRITES)
                | bit(p.has_dynamic_stride, HAS_DYNAMIC_STRIDE)
                | bit(p.uses_ray_query, USES_RAY_QUERY),
        }
    }

    /// The pipeline of `pipeline`.
    #[inline]
    fn with(&self, pipeline: vk::Pipeline) -> Pipeline {
        let [lo, hi] = self.layout;
        Pipeline {
            pipeline,
            layout: vk::PipelineLayout::from_raw(u64::from(lo) | u64::from(hi) << 32),
            bind_point: if self.compute {
                vk::PipelineBindPoint::COMPUTE
            } else {
                vk::PipelineBindPoint::GRAPHICS
            },
            optimised: self.flags & OPTIMISED != 0,
            push: self.push,
            push_bytes: u32::from(self.push_bytes),
            robust: self.flags & ROBUST != 0,
            strip_cut: self.flags & STRIP_CUT != 0,
            uav_writes: self.flags & UAV_WRITES != 0,
            has_dynamic_stride: self.flags & HAS_DYNAMIC_STRIDE != 0,
            uses_ray_query: self.flags & USES_RAY_QUERY != 0,
        }
    }
}

/// The live compute, optimised or monolithic pipeline.
#[repr(C, align(128))]
#[derive(Default)]
pub(super) struct Made {
    /// The raw `VkPipeline`; 0: not made yet, or evicted.
    live: AtomicU64,
    /// Set once, before `live` is: a pipeline made again after an eviction has
    /// the same.
    facts: OnceLock<Facts>,
    /// The frame it was last seen used in, [`FRAMES`] at most behind.
    last_used: AtomicU32,
    /// A recording asked for it at least once
    /// ([`super::evict_unused_frames_of`]).
    asked: AtomicBool,
    /// `live` was taken by the eviction; to be made again when asked for.
    pub(super) evicted: AtomicBool,
}

const _: () = assert!(size_of::<Made>() == 128);

impl Made {
    /// The live pipeline, noted as used in `frame`.
    #[inline]
    pub(super) fn get(&self, frame: u64) -> Option<Pipeline> {
        let raw = self.live.load(Ordering::Acquire);
        if raw == 0 {
            return None;
        }
        let f = frame as u32;
        let asked = self.asked.load(Ordering::Relaxed);
        if !asked || f.wrapping_sub(self.last_used.load(Ordering::Relaxed)) >= FRAMES {
            self.last_used.store(f, Ordering::Relaxed);
            if !asked {
                self.asked.store(true, Ordering::Relaxed);
            }
        }
        Some(self.facts.get()?.with(vk::Pipeline::from_raw(raw)))
    }

    /// Takes `p` as the live pipeline; the one before it, if any.
    pub(super) fn publish(&self, p: &Pipeline, frame: u64) -> Option<vk::Pipeline> {
        let _ = self.facts.set(Facts::of(p));
        self.last_used.store(frame as u32, Ordering::Relaxed);
        let prev = self.live.swap(p.pipeline.as_raw(), Ordering::AcqRel);
        self.evicted.store(false, Ordering::Release);
        (prev != 0).then(|| vk::Pipeline::from_raw(prev))
    }

    /// Takes the live pipeline away.
    pub(super) fn take(&self) -> Option<vk::Pipeline> {
        let raw = self.live.swap(0, Ordering::AcqRel);
        (raw != 0).then(|| vk::Pipeline::from_raw(raw))
    }

    pub(super) fn is_live(&self) -> bool {
        self.live.load(Ordering::Relaxed) != 0
    }

    /// The frame it was last used in, and whether a recording ever asked.
    pub(super) fn used(&self) -> (u64, bool) {
        (
            u64::from(self.last_used.load(Ordering::Relaxed)),
            self.asked.load(Ordering::Relaxed),
        )
    }
}

/// One ticket's results. A graphics pipeline's fast-linked one (or a compile
/// error) goes in `fast`; compute pipelines and optimised/monolithic graphics
/// pipelines go in `made`, which supports lock-free `get` and safe LRU
/// eviction for compute and monolithic graphics pipelines.
///
/// This is the part besides `made`, which [`Chunk`] keeps apart.
#[derive(Default)]
pub(super) struct Rest {
    pub(super) fast: OnceLock<Result<Pipeline>>,
    /// True for compute and monolithic graphics pipelines (no GPL library
    /// dependency, safe to evict and recreate from `VkPipelineCache`).
    pub(super) evictable: AtomicBool,
    /// Prevents duplicate urgent recreate jobs when multiple threads call `get`.
    pub(super) recreating: AtomicBool,
    /// Its programs' words are being read ([`super::words`]).
    pub(super) reading: AtomicBool,
    /// Spec used to recreate an evicted pipeline from `VkPipelineCache`.
    pub(super) recreate: OnceLock<RecreateSpec>,
    /// Set once `fast` was moved into `Shared::retire_fast`, so `teardown`
    /// never destroys it a second time.
    pub(super) fast_retired: AtomicBool,
    /// The draws' one wait for this pipeline ([`super::CompilePool::wait_left`]).
    pub(super) waited: WaitOnce,
}

/// Many tickets' results. (What each `get` reads lies together: 32 to a page.)
pub(super) struct Chunk {
    made: Box<[Made]>,
    rest: Box<[Rest]>,
}

/// One ticket's.
#[derive(Clone, Copy)]
pub(super) struct Slot<'a> {
    pub(super) made: &'a Made,
    rest: &'a Rest,
}

impl std::ops::Deref for Slot<'_> {
    type Target = Rest;
    fn deref(&self) -> &Rest {
        self.rest
    }
}

impl Chunk {
    pub(super) fn new(n: usize) -> Chunk {
        Chunk {
            made: (0..n).map(|_| Made::default()).collect(),
            rest: (0..n).map(|_| Rest::default()).collect(),
        }
    }

    #[inline]
    pub(super) fn made(&self, i: usize) -> Option<&Made> {
        self.made.get(i)
    }

    pub(super) fn slot(&self, i: usize) -> Option<Slot<'_>> {
        Some(Slot {
            made: self.made.get(i)?,
            rest: self.rest.get(i)?,
        })
    }

    pub(super) fn slots(&self) -> impl Iterator<Item = Slot<'_>> {
        let both = self.made.iter().zip(&self.rest);
        both.map(|(made, rest)| Slot { made, rest })
    }
}

/// A value on cache lines of its own.
#[repr(align(128))]
pub(super) struct Apart<T>(pub(super) T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipeline(compute: bool, n: u64) -> Pipeline {
        Pipeline {
            pipeline: vk::Pipeline::from_raw(n),
            layout: vk::PipelineLayout::from_raw(!n),
            bind_point: if compute {
                vk::PipelineBindPoint::COMPUTE
            } else {
                vk::PipelineBindPoint::GRAPHICS
            },
            optimised: n & 1 != 0,
            push: std::array::from_fn(|i| StagePush {
                base: 0xFFF0 - i as u16,
                root_views: 0xE0 + i as u8,
                user_words: 0xD0 + i as u8,
                bounded: 0xC000_0001 + i as u32,
                rooms: 0xB000_0001 + i as u32,
                rooms_at: 0xA000 + i as u16,
            }),
            push_bytes: 0xF010,
            robust: n & 2 != 0,
            strip_cut: n & 4 != 0,
            uav_writes: n & 8 != 0,
            has_dynamic_stride: !compute && (n & 16 != 0),
            uses_ray_query: n & 32 != 0,
        }
    }

    #[test]
    fn vk_cpu_a_slot_gives_the_pipeline_it_was_given() {
        for n in 1..33 {
            for compute in [false, true] {
                let m = Made::default();
                assert!(m.get(1).is_none() && !m.is_live());
                let mut p = pipeline(compute, n);
                assert_eq!(m.publish(&p, n), None);
                assert_eq!(m.get(n), Some(p));
                // Evicted, and made again.
                assert_eq!(m.take(), Some(p.pipeline));
                assert!(m.get(20).is_none() && m.take().is_none());
                p.pipeline = vk::Pipeline::from_raw(99);
                assert_eq!(m.publish(&p, n), None);
                assert_eq!(m.get(n), Some(p));
            }
        }
    }

    #[test]
    fn vk_cpu_a_slot_in_use_is_never_far_behind() {
        let m = Made::default();
        m.publish(&pipeline(false, 1), 100);
        assert_eq!(m.used(), (100, false));
        m.get(100);
        assert_eq!(m.used(), (100, true));
        for f in 101..1000 {
            m.get(f);
            assert!(f - m.used().0 < u64::from(FRAMES), "frame {f}");
        }
        // Made in a frame and first asked for in it, or just after it.
        let m = Made::default();
        m.publish(&pipeline(false, 1), 100);
        m.get(103);
        assert_eq!(m.used(), (103, true));
    }
}
