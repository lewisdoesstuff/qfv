//! Queue families and queues.
//!
//! **Modes** (`VICTORY_VK_QUEUE_MODE`, read once; Wave 10D, 12-10):
//! - `single_gr` (default): the title's graphics and compute queues and the
//!   presents are **one** queue of the graphics family (NVIDIA family 0).
//!   Nsight run 2028 (house-pan, 5070 Ti): our four family-0 queues were
//!   four WDDM contexts on the one GR engine, ~500-600 full GR context
//!   switches a second (graphics <-> compute ~415/s, transfer ~120/s,
//!   present ~65/s); same-family queues on NVIDIA time-slice, they never
//!   overlap, so one queue loses no concurrency. The copy lane
//!   ([`Queues::transfer`]: sparse binds and buffer-copy items such as
//!   copy-backs) goes on a **transfer + sparse family without graphics or
//!   compute** (NVIDIA family 1, the copy engines), off the GR engine; the
//!   buffers it copies are made `CONCURRENT` over [`Queues::share`]. With no
//!   such family the copy lane is the graphics queue too.
//! - `single_all`: as `single_gr`, the copy lane on the graphics queue as
//!   well (one queue for everything; an A/B of the copy family).
//! - `legacy`: three queues of family 0 (graphics, compute, transfer) and a
//!   fourth for presents, as before 10D.
//! - `async_compute` (Wave 17B): as `single_gr`, but the title's compute
//!   timeline runs on queue 0 of the **compute-only family** (NVIDIA family
//!   2, priority 1.0), which the card runs beside the GR engine (async
//!   compute) instead of time-slicing it; the background queue moves to
//!   queue 1 of that family (priority 0.0). What it takes (all of it only in
//!   this mode, so `single_gr` stays the exact baseline):
//!   - compute lists are recorded from command pools of that family
//!     (`list::CmdArenaPool`, `Recorder::begin_on` with the list's queue);
//!     the submitter's preludes and items on that timeline from scratch
//!     pools of it (`submit::Lane::family`);
//!   - every barrier and timestamp recorded on a command buffer of that
//!     family loses its graphics-only stages and accesses ([`super::cq`],
//!     one place for every recorder of such buffers, the frontend's own
//!     RT builds included); graphics-only commands on a compute list fail
//!     that list loudly (`Recorder::gfx_refused`);
//!   - buffers and images are `CONCURRENT` over the families in use
//!     ([`Queues::share_title`], [`Queues::share_images`]).
//!
//!   Without a compute-only family it is `single_gr`.
//!
//! In every mode the three *timelines* stay (graphics, compute, transfer;
//! `submit`): only which `VkQueue` runs each changes. The submitter never
//! hands a wait before the signal it waits for (`submit_core`), so a shared
//! FIFO queue cannot deadlock (`vk_cpu_core_batches_never_wait_ahead_on_one_fifo`).
//!
//! A software device (lavapipe, `T3_GPU=lvp`) has one queue: there every
//! name is the same queue.

use ash::vk;

use crate::error::{Error, Result};

/// How the title's queues map onto Vulkan queues (module notes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Legacy,
    SingleGr,
    SingleAll,
    AsyncCompute,
}

impl Mode {
    /// `VICTORY_VK_QUEUE_MODE` (`legacy`, `single_gr`, `single_all`,
    /// `async_compute`); unset is `async_compute` (Stage 0 cleanup, runs
    /// 2072..2089; falls back to the single modes on a card without the
    /// queue family, see [`Plan::new`]); an unknown value is said once and
    /// gives `single_gr`.
    pub fn from_env() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let v =
                std::env::var("VICTORY_VK_QUEUE_MODE").unwrap_or_else(|_| "async_compute".into());
            Mode::parse(&v).unwrap_or_else(|| {
                eprintln!("victory-vk: VICTORY_VK_QUEUE_MODE={v:?} unknown; single_gr");
                Mode::SingleGr
            })
        })
    }

    /// `None` for an unknown name; empty is the default.
    pub fn parse(v: &str) -> Option<Mode> {
        match v.trim() {
            "" | "single_gr" | "single" => Some(Mode::SingleGr),
            "single_all" => Some(Mode::SingleAll),
            "legacy" | "0" => Some(Mode::Legacy),
            "async_compute" | "async" => Some(Mode::AsyncCompute),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Legacy => "legacy",
            Mode::SingleGr => "single_gr",
            Mode::SingleAll => "single_all",
            Mode::AsyncCompute => "async_compute",
        }
    }
}

/// Up to three distinct queue families a resource is shared over
/// (`CONCURRENT`), in a fixed order (graphics first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Families {
    n: u8,
    f: [u32; 3],
}

impl Families {
    /// `fams` without repeats; `None` when that is one family (`EXCLUSIVE`).
    pub fn of(fams: &[u32]) -> Option<Families> {
        let mut out = Families { n: 0, f: [0; 3] };
        for &x in fams {
            if !out.as_slice().contains(&x) && (out.n as usize) < out.f.len() {
                out.f[out.n as usize] = x;
                out.n += 1;
            }
        }
        (out.n >= 2).then_some(out)
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.f[..self.n as usize]
    }
}

/// The queues.
#[derive(Clone, Copy, Debug)]
pub struct Queues {
    pub mode: Mode,
    /// The graphics family (graphics + compute + transfer + sparse).
    pub family: u32,
    pub graphics: vk::Queue,
    /// The title's compute timeline's queue (= `graphics` in the single
    /// modes; another family-0 queue in `legacy`; queue 0 of the
    /// compute-only family in `async_compute`). Guarded by
    /// `Device::compute_queue` when it is not the graphics queue's family.
    pub compute: vk::Queue,
    /// Family of [`Queues::compute`] (= `family` unless `async_compute`).
    pub compute_family: u32,
    /// The copy lane: sparse binds, and items that only copy buffers
    /// (`SubmitHandle::run_copy_item_ex`). Guarded by `Device::transfer_queue`.
    pub transfer: vk::Queue,
    /// Family of [`Queues::transfer`] (= `family` unless a copy family is used).
    pub transfer_family: u32,
    /// How many distinct title queues there are (3 legacy; 1 on a software
    /// device).
    pub count: u32,
    /// A background compute queue, outside the submitter and the title's
    /// timelines, for background compute that must never wait behind title
    /// work nor hold it up (DirectStorage's GPU BCPack, B2 Phase 2a). Prefers
    /// a dedicated compute-only queue family (NVIDIA family 2 / AMD async
    /// compute) at priority 0.0 so it runs concurrently with graphics instead
    /// of time-slicing on family 0; falls back to another family-0 queue at
    /// priority 0.0 when no compute-only family exists. `None` on devices
    /// without a queue to spare.
    pub background: Option<vk::Queue>,
    /// Queue family index of [`Queues::background`] (equals [`Queues::family`]
    /// when using the family-0 fallback or when `background` is `None`).
    pub background_family: u32,
    /// Optional family-0 queue dedicated to `vkQueuePresentKHR` (legacy, or
    /// `VICTORY_VK_PRESENT_DEDICATED_QUEUE=1`). Lets the `vk-present` thread
    /// present without locking `gfx_queue` against `vkQueueSubmit2`.
    pub present: Option<vk::Queue>,
    /// H33 ([`ring_lane_on`]): a second queue of the copy family for the
    /// VRAM ring's DMA alone (`submit::Shared::ring_dma`), on a timeline of
    /// its own, so the DMA never queues behind the copy lane's sparse binds.
    /// Same family as [`Queues::transfer`]. Guarded by `Device::ring_queue`.
    pub ring: Option<vk::Queue>,
}

/// H33 `VICTORY_VK_RING_LANE` (on by default; `=0` / `off` off; read once,
/// at device creation): the VRAM ring's dirty-page DMA (H18a,
/// `VICTORY_VK_RING_TRANSFER`) gets a copy-family queue and a timeline of
/// its own ([`Queues::ring`]) when the copy family has a second queue
/// (NVIDIA family 1 has two).
///
/// **Why** (run 2420's gap attribution on `8bb075c4d`: 146 all-queue idle
/// gaps, 139 ms in 3 s, ended by `[tx:ring_dma]`, up to 9.7 ms each): on the
/// copy lane every operation waits for the one before it on the transfer
/// timeline (L2), and 423 of 447 bind flushes are remaps that wait for the
/// card's readers and then for the OS's page-table update. A release's ring
/// DMA therefore started only after the last remap bind of *any* queue had
/// landed, and every queue's next batch waits for that DMA: a graphics batch
/// waited for a compute release's remap (its readers and its paging update)
/// through a DMA that has nothing to do with it.
///
/// **What changes.** The DMA waits only for the previous ring DMA (its own
/// timeline; they write the same VRAM ring, so they stay in order), not for
/// binds or copy items. Everything that waited for the DMA's transfer value
/// waits for its ring value instead (every queue's next batch, `ring_tx`).
/// Card items (`run_item`), which used to follow every earlier transfer
/// operation, wait for the last ring value too.
pub fn ring_lane_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_RING_LANE")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// Queues asked of the family when it has them (legacy, when no dedicated
/// compute-only family is present): the three title queues and
/// [`Queues::background`].
pub const WANTED: u32 = 4;

/// What every queue of the family must do.
pub const FLAGS: vk::QueueFlags = vk::QueueFlags::from_raw(
    vk::QueueFlags::GRAPHICS.as_raw()
        | vk::QueueFlags::COMPUTE.as_raw()
        | vk::QueueFlags::TRANSFER.as_raw()
        | vk::QueueFlags::SPARSE_BINDING.as_raw(),
);

/// What the device is made with: per family, the queue priorities; and
/// where each [`Queues`] member comes from (family, index).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub mode: Mode,
    pub family: u32,
    /// (family, priorities), one entry per family, families distinct.
    pub create: Vec<(u32, Vec<f32>)>,
    pub graphics: (u32, u32),
    pub compute: (u32, u32),
    pub transfer: (u32, u32),
    pub background: Option<(u32, u32)>,
    pub present: Option<(u32, u32)>,
    /// H33: the ring DMA's own queue ([`Queues::ring`]), queue 1 of the copy
    /// family, when asked for and the family has it.
    pub ring: Option<(u32, u32)>,
    pub count: u32,
}

impl Plan {
    /// The plan for `mode` over a device's family table. `present_own`: a
    /// dedicated family-0 present queue in the single modes when one is to
    /// spare. Fails like [`Queues::find`]. No ring lane ([`Plan::with_ring`]).
    pub fn new(
        families: &[vk::QueueFamilyProperties],
        cpu: bool,
        mode: Mode,
        present_own: bool,
    ) -> Result<Plan> {
        Self::with_ring(families, cpu, mode, present_own, false)
    }

    /// [`Plan::new`], and with `ring_lane` (H33, [`ring_lane_on`]) a second
    /// queue of the copy family for the ring DMA when the copy lane has a
    /// family of its own with two queues; nothing else changes.
    pub fn with_ring(
        families: &[vk::QueueFamilyProperties],
        cpu: bool,
        mode: Mode,
        present_own: bool,
        ring_lane: bool,
    ) -> Result<Plan> {
        // GRAPHICS or COMPUTE implies TRANSFER (the spec need not list it).
        let has = |f: &vk::QueueFamilyProperties| {
            f.queue_flags.contains(FLAGS & !vk::QueueFlags::TRANSFER)
        };
        let family = families.iter().position(has).ok_or(Error::Unsupported(
            "no graphics+compute+sparse queue family",
        ))? as u32;
        let avail = families[family as usize].queue_count;
        let bg_family = compute_only(families, family);
        if mode == Mode::Legacy {
            let count = avail.min(WANTED);
            if count < 3 && !cpu {
                return Err(Error::Unsupported("fewer than 3 queues in the family"));
            }
            let q = |i: u32| (family, i.min(count.max(1) - 1));
            let prio = if bg_family.is_some() {
                vec![1.0f32; count as usize]
            } else {
                let mut p = vec![1.0f32; count as usize];
                if count >= WANTED {
                    p[3] = 0.0;
                }
                p
            };
            let mut create = vec![(family, prio)];
            let (background, present) = match bg_family {
                Some(bf) => {
                    create.push((bf, vec![0.0]));
                    (Some((bf, 0)), (count >= WANTED).then(|| q(3)))
                }
                None => ((count >= WANTED).then(|| q(3)), None),
            };
            return Ok(Plan {
                mode,
                family,
                create,
                graphics: q(0),
                compute: q(1),
                transfer: q(2),
                background,
                present,
                ring: None,
                count: count.min(3),
            });
        }
        // Wave 17B: the title's compute timeline on queue 0 of the
        // compute-only family; the background on its queue 1 (or, with one
        // queue there, a family-0 queue at priority 0, else none). Without a
        // compute-only family this is `single_gr`.
        let mode = match (mode, bg_family) {
            (Mode::AsyncCompute, None) => {
                eprintln!(
                    "victory-vk: VICTORY_VK_QUEUE_MODE=async_compute but no compute-only queue family; single_gr"
                );
                Mode::SingleGr
            }
            (m, _) => m,
        };
        // The single modes: queue 0 of `family` for graphics, compute and
        // (unless dedicated) presents; then the extras family 0 has room for.
        let mut prio = vec![1.0f32];
        let next = |p: f32, prio: &mut Vec<f32>| -> Option<u32> {
            (prio.len() < avail as usize).then(|| {
                prio.push(p);
                prio.len() as u32 - 1
            })
        };
        let copy = if matches!(mode, Mode::SingleGr | Mode::AsyncCompute) {
            copy_family(families, family)
        } else {
            None
        };
        let mut create = Vec::new();
        let mut ring = None;
        let transfer = match copy {
            Some(cf) => {
                // H33: queue 1 of the copy family for the ring DMA.
                if ring_lane && families[cf as usize].queue_count >= 2 {
                    create.push((cf, vec![1.0f32, 1.0]));
                    ring = Some((cf, 1));
                } else {
                    create.push((cf, vec![1.0f32]));
                }
                (cf, 0)
            }
            None => (family, 0),
        };
        let mut compute = (family, 0);
        let background = match (mode, bg_family) {
            (Mode::AsyncCompute, Some(bf)) => {
                compute = (bf, 0);
                if families[bf as usize].queue_count >= 2 {
                    create.push((bf, vec![1.0f32, 0.0]));
                    Some((bf, 1))
                } else {
                    create.push((bf, vec![1.0f32]));
                    next(0.0, &mut prio).map(|i| (family, i))
                }
            }
            (_, Some(bf)) => {
                create.push((bf, vec![0.0f32]));
                Some((bf, 0))
            }
            (_, None) => next(0.0, &mut prio).map(|i| (family, i)),
        };
        let present = if present_own {
            next(1.0, &mut prio).map(|i| (family, i))
        } else {
            None
        };
        create.insert(0, (family, prio));
        Ok(Plan {
            mode,
            family,
            create,
            graphics: (family, 0),
            compute,
            transfer,
            background,
            present,
            ring,
            count: if compute == (family, 0) { 1 } else { 2 },
        })
    }
}

/// A compute-only family (COMPUTE without GRAPHICS) other than `main`.
fn compute_only(families: &[vk::QueueFamilyProperties], main: u32) -> Option<u32> {
    families.iter().enumerate().find_map(|(i, f)| {
        let idx = i as u32;
        (idx != main
            && f.queue_count >= 1
            && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .then_some(idx)
    })
}

/// A copy family: TRANSFER + SPARSE_BINDING, neither GRAPHICS nor COMPUTE
/// (NVIDIA family 1, the copy engines), other than `main`.
fn copy_family(families: &[vk::QueueFamilyProperties], main: u32) -> Option<u32> {
    let want = vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING;
    families.iter().enumerate().find_map(|(i, f)| {
        let idx = i as u32;
        (idx != main
            && f.queue_count >= 1
            && f.queue_flags.contains(want)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
        .then_some(idx)
    })
}

impl Queues {
    /// The family to ask for (graphics + compute + transfer + sparse binding)
    /// and how many queues (4 when it has them, else 3). `Unsupported` if no
    /// family has all four flags, or if a hardware device has fewer than 3
    /// queues in it. (The legacy plan's family and count.)
    pub fn find(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Result<(u32, u32)> {
        let p = Self::plan(instance, pdev, Mode::Legacy)?;
        Ok((p.family, p.create[0].1.len() as u32))
    }

    /// [`Plan::new`] for the device (`VICTORY_VK_PRESENT_DEDICATED_QUEUE=1`:
    /// a dedicated present queue in the single modes too).
    pub fn plan(instance: &ash::Instance, pdev: vk::PhysicalDevice, mode: Mode) -> Result<Plan> {
        // SAFETY: plain queries.
        let (families, kind) = unsafe {
            (
                instance.get_physical_device_queue_family_properties(pdev),
                instance.get_physical_device_properties(pdev).device_type,
            )
        };
        // The present queue is its own (always, since the Stage 0 cleanup,
        // runs 2072..2089). H33: the ring lane unless switched off.
        Plan::with_ring(
            &families,
            kind == vk::PhysicalDeviceType::CPU,
            mode,
            true,
            ring_lane_on(),
        )
    }

    /// Finds a dedicated compute-only queue family (COMPUTE without GRAPHICS,
    /// e.g. NVIDIA family 2 / AMD async compute) for [`Queues::background`].
    pub fn find_compute_only(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        main_family: u32,
    ) -> Option<u32> {
        // SAFETY: plain query.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        compute_only(&families, main_family)
    }

    /// The queues of a device made with `plan.create`.
    pub fn get(device: &ash::Device, plan: &Plan) -> Queues {
        // SAFETY: queues the device was made with (`plan.create`).
        let q = |(f, i): (u32, u32)| unsafe { device.get_device_queue(f, i) };
        Queues {
            mode: plan.mode,
            family: plan.family,
            graphics: q(plan.graphics),
            compute: q(plan.compute),
            compute_family: plan.compute.0,
            transfer: q(plan.transfer),
            transfer_family: plan.transfer.0,
            count: plan.count,
            background: plan.background.map(q),
            background_family: plan.background.map_or(plan.family, |b| b.0),
            present: plan.present.map(q),
            ring: plan.ring.map(q),
        }
    }

    /// Whether the copy lane is the graphics queue itself (one queue for
    /// both: every use of it takes both queue locks).
    pub fn transfer_is_graphics(&self) -> bool {
        self.transfer == self.graphics
    }

    /// The distinct families resources the copy lane touches are shared
    /// over (`CONCURRENT`), or `None` when that is one family (`EXCLUSIVE`).
    /// With `async_compute` the compute family is among them too (title
    /// compute work reads and writes those buffers).
    pub fn share(&self) -> Option<Families> {
        Families::of(&[self.family, self.transfer_family, self.compute_family])
    }

    /// Wave 17B: whether the title's compute timeline is on a family of its
    /// own (`async_compute`).
    pub fn compute_apart(&self) -> bool {
        self.compute_family != self.family
    }

    /// Wave 17B: the families every other buffer is shared over: `None`
    /// (`EXCLUSIVE`, as before) unless the compute timeline is on a family
    /// of its own; then all the families in use (graphics, compute, copy).
    pub fn share_title(&self) -> Option<Families> {
        if self.compute_apart() {
            self.share()
        } else {
            None
        }
    }

    /// Wave 17B: the families images are shared over: graphics and compute
    /// when compute has a family of its own (the copy lane copies buffers
    /// only), else `None` (`EXCLUSIVE`).
    pub fn share_images(&self) -> Option<Families> {
        Families::of(&[self.family, self.compute_family])
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{FLAGS, Families, Mode, Plan};
    use crate::testkit::Kit;

    fn fam(flags: vk::QueueFlags, n: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: flags,
            queue_count: n,
            ..Default::default()
        }
    }

    /// The 5070 Ti's table (driver 621.40): G+C+T+S x16, T+S x2, C+T+S x8.
    fn nvidia() -> Vec<vk::QueueFamilyProperties> {
        use vk::QueueFlags as F;
        vec![
            fam(
                F::GRAPHICS | F::COMPUTE | F::TRANSFER | F::SPARSE_BINDING,
                16,
            ),
            fam(F::TRANSFER | F::SPARSE_BINDING, 2),
            fam(F::COMPUTE | F::TRANSFER | F::SPARSE_BINDING, 8),
        ]
    }

    #[test]
    fn vk_cpu_queue_mode_names() {
        assert_eq!(Mode::parse(""), Some(Mode::SingleGr));
        assert_eq!(Mode::parse("single_gr"), Some(Mode::SingleGr));
        assert_eq!(Mode::parse("single_all"), Some(Mode::SingleAll));
        assert_eq!(Mode::parse("legacy"), Some(Mode::Legacy));
        assert_eq!(Mode::parse("async_compute"), Some(Mode::AsyncCompute));
        assert_eq!(Mode::parse("async_families"), None);
        for m in [
            Mode::Legacy,
            Mode::SingleGr,
            Mode::SingleAll,
            Mode::AsyncCompute,
        ] {
            assert_eq!(Mode::parse(m.name()), Some(m));
        }
    }

    /// Wave 17B: compute on queue 0 of the compute-only family at full
    /// priority, the background on its queue 1 at priority 0, the copy lane
    /// as `single_gr`; still one family-0 queue (one GR context).
    #[test]
    fn vk_cpu_async_compute_on_nvidia_puts_compute_on_family_2() {
        let p = Plan::new(&nvidia(), false, Mode::AsyncCompute, false).unwrap();
        assert_eq!(p.mode, Mode::AsyncCompute);
        assert_eq!(p.graphics, (0, 0));
        assert_eq!(p.compute, (2, 0));
        assert_eq!(p.transfer, (1, 0));
        assert_eq!(p.background, Some((2, 1)));
        assert_eq!(p.present, None);
        assert_eq!(p.count, 2);
        assert_eq!(
            p.create,
            vec![(0, vec![1.0]), (1, vec![1.0]), (2, vec![1.0, 0.0])]
        );
        let p = Plan::new(&nvidia(), false, Mode::AsyncCompute, true).unwrap();
        assert_eq!(p.present, Some((0, 1)));
        assert_eq!(p.create[0], (0, vec![1.0, 1.0]));
    }

    /// One queue in the compute-only family: the background falls back to a
    /// family-0 queue at priority 0; no compute-only family: `single_gr`.
    #[test]
    fn vk_cpu_async_compute_fallbacks() {
        use vk::QueueFlags as F;
        let one = [
            fam(FLAGS, 16),
            fam(F::TRANSFER | F::SPARSE_BINDING, 2),
            fam(F::COMPUTE | F::TRANSFER, 1),
        ];
        let p = Plan::new(&one, false, Mode::AsyncCompute, false).unwrap();
        assert_eq!(p.compute, (2, 0));
        assert_eq!(p.background, Some((0, 1)));
        assert_eq!(
            p.create,
            vec![(0, vec![1.0, 0.0]), (1, vec![1.0]), (2, vec![1.0])]
        );
        let none = [fam(FLAGS, 16), fam(F::TRANSFER | F::SPARSE_BINDING, 2)];
        let p = Plan::new(&none, false, Mode::AsyncCompute, false).unwrap();
        assert_eq!(p.mode, Mode::SingleGr);
        assert_eq!(
            p,
            Plan::new(&none, false, Mode::SingleGr, false).unwrap(),
            "exactly single_gr"
        );
    }

    #[test]
    fn vk_cpu_families_are_distinct_and_ordered() {
        assert_eq!(Families::of(&[0, 0, 0]), None);
        assert_eq!(Families::of(&[0, 1, 0]).unwrap().as_slice(), &[0, 1]);
        assert_eq!(Families::of(&[0, 1, 2]).unwrap().as_slice(), &[0, 1, 2]);
        assert_eq!(Families::of(&[0, 2, 2]).unwrap().as_slice(), &[0, 2]);
    }

    #[test]
    fn vk_cpu_single_gr_on_nvidia_is_one_gr_queue_and_the_copy_family() {
        let p = Plan::new(&nvidia(), false, Mode::SingleGr, false).unwrap();
        assert_eq!(p.family, 0);
        assert_eq!(p.graphics, (0, 0));
        assert_eq!(p.compute, (0, 0), "compute shares the graphics queue");
        assert_eq!(p.transfer, (1, 0), "the copy lane is on the copy engines");
        assert_eq!(p.background, Some((2, 0)));
        assert_eq!(p.present, None, "presents on the graphics queue");
        // Exactly one family-0 queue: one GR context of ours.
        assert_eq!(
            p.create,
            vec![(0, vec![1.0]), (1, vec![1.0]), (2, vec![0.0])]
        );
    }

    /// H33: with the ring lane, queue 1 of the copy family carries the ring
    /// DMA; every other member of the plan is as without it.
    #[test]
    fn vk_cpu_h33_ring_lane_is_the_copy_familys_second_queue() {
        use vk::QueueFlags as F;
        for mode in [Mode::SingleGr, Mode::AsyncCompute] {
            let off = Plan::new(&nvidia(), false, mode, true).unwrap();
            let on = Plan::with_ring(&nvidia(), false, mode, true, true).unwrap();
            assert_eq!(off.ring, None);
            assert_eq!(on.ring, Some((1, 1)), "{mode:?}");
            assert_eq!(on.transfer, (1, 0), "the copy lane keeps queue 0");
            let copy: Vec<_> = on.create.iter().filter(|(f, _)| *f == 1).collect();
            assert_eq!(copy, vec![&(1, vec![1.0, 1.0])], "{mode:?}");
            // Nothing else moves.
            let strip = |p: &Plan| {
                let mut p = p.clone();
                p.ring = None;
                for (f, prio) in &mut p.create {
                    if *f == 1 {
                        prio.truncate(1);
                    }
                }
                p
            };
            assert_eq!(strip(&on), off, "{mode:?}");
        }
        // One copy queue, no copy family, the one-queue modes: no ring lane.
        let one_copy = [fam(FLAGS, 16), fam(F::TRANSFER | F::SPARSE_BINDING, 1)];
        let p = Plan::with_ring(&one_copy, false, Mode::SingleGr, false, true).unwrap();
        assert_eq!(p.ring, None);
        assert_eq!(p.create, vec![(0, vec![1.0, 0.0]), (1, vec![1.0])]);
        let gfx_only = [fam(FLAGS, 4)];
        let p = Plan::with_ring(&gfx_only, false, Mode::SingleGr, false, true).unwrap();
        assert_eq!(p.ring, None);
        for mode in [Mode::SingleAll, Mode::Legacy] {
            let p = Plan::with_ring(&nvidia(), false, mode, false, true).unwrap();
            assert_eq!(p.ring, None, "{mode:?}");
        }
    }

    /// 12-16 audit: AMD's tables. Adrenalin: one G+C+T+S queue, a C+T+S
    /// family, one or two SDMA (T+S) queues. RADV: the SDMA family without
    /// SPARSE_BINDING and a sparse-only family. The default modes come up on
    /// each (the copy lane on the graphics queue when no copy family has
    /// sparse binding; the ring lane only with a second copy queue); only
    /// `legacy` (three queues of family 0) is refused.
    #[test]
    fn vk_cpu_amd_queue_tables_plan_without_a_second_copy_queue() {
        use vk::QueueFlags as F;
        let adrenalin = |sdma: u32| {
            vec![
                fam(FLAGS, 1),
                fam(F::COMPUTE | F::TRANSFER | F::SPARSE_BINDING, 2),
                fam(F::TRANSFER | F::SPARSE_BINDING, sdma),
            ]
        };
        let p = Plan::with_ring(&adrenalin(1), false, Mode::SingleGr, false, true).unwrap();
        assert_eq!(
            (p.graphics, p.compute, p.transfer),
            ((0, 0), (0, 0), (2, 0))
        );
        assert_eq!(p.ring, None, "one SDMA queue: no ring lane");
        assert_eq!(p.background, Some((1, 0)));
        assert_eq!(p.present, None);
        assert_eq!(
            p.create,
            vec![(0, vec![1.0]), (2, vec![1.0]), (1, vec![0.0])]
        );
        let p = Plan::with_ring(&adrenalin(2), false, Mode::SingleGr, false, true).unwrap();
        assert_eq!(p.ring, Some((2, 1)));
        assert_eq!(p.create[1], (2, vec![1.0, 1.0]));
        // A dedicated present queue asked for: family 0 has no room, none.
        let p = Plan::with_ring(&adrenalin(1), false, Mode::SingleGr, true, true).unwrap();
        assert_eq!(p.present, None);
        assert_eq!(p.create[0], (0, vec![1.0]));
        let p = Plan::with_ring(&adrenalin(1), false, Mode::AsyncCompute, false, true).unwrap();
        assert_eq!(p.compute, (1, 0));
        assert_eq!(p.background, Some((1, 1)));
        assert_eq!(p.count, 2);
        assert!(Plan::new(&adrenalin(1), false, Mode::Legacy, false).is_err());

        let radv = [
            fam(FLAGS, 1),
            fam(F::COMPUTE | F::TRANSFER | F::SPARSE_BINDING, 4),
            fam(F::TRANSFER, 1),
            fam(F::SPARSE_BINDING, 1),
        ];
        let p = Plan::with_ring(&radv, false, Mode::SingleGr, false, true).unwrap();
        assert_eq!(p.transfer, (0, 0), "no T+S copy family: the graphics queue");
        assert_eq!(p.ring, None);
        assert_eq!(p.background, Some((1, 0)));
        assert_eq!(p.create, vec![(0, vec![1.0]), (1, vec![0.0])]);
    }

    #[test]
    fn vk_cpu_single_gr_with_a_dedicated_present_queue() {
        let p = Plan::new(&nvidia(), false, Mode::SingleGr, true).unwrap();
        assert_eq!(p.present, Some((0, 1)));
        assert_eq!(p.create[0], (0, vec![1.0, 1.0]));
    }

    #[test]
    fn vk_cpu_single_all_puts_everything_on_one_queue() {
        let p = Plan::new(&nvidia(), false, Mode::SingleAll, false).unwrap();
        assert_eq!(
            (p.graphics, p.compute, p.transfer),
            ((0, 0), (0, 0), (0, 0))
        );
        assert_eq!(p.create, vec![(0, vec![1.0]), (2, vec![0.0])]);
    }

    #[test]
    fn vk_cpu_legacy_plan_is_the_old_layout() {
        let p = Plan::new(&nvidia(), false, Mode::Legacy, false).unwrap();
        assert_eq!(
            (p.graphics, p.compute, p.transfer),
            ((0, 0), (0, 1), (0, 2))
        );
        assert_eq!(p.present, Some((0, 3)));
        assert_eq!(p.background, Some((2, 0)));
        assert_eq!(p.create, vec![(0, vec![1.0; 4]), (2, vec![0.0])]);
        assert_eq!(p.count, 3);
    }

    #[test]
    fn vk_cpu_one_queue_device_shares_everything() {
        // lavapipe: one family, one queue.
        let one = [fam(FLAGS, 1)];
        for mode in [Mode::SingleGr, Mode::SingleAll, Mode::Legacy] {
            let p = Plan::new(&one, true, mode, true).unwrap();
            assert_eq!(p.create, vec![(0, vec![1.0])], "{mode:?}");
            assert_eq!(p.graphics, (0, 0));
            assert_eq!(p.compute, (0, 0));
            assert_eq!(p.transfer, (0, 0));
            assert_eq!(p.background, None);
            assert_eq!(p.present, None);
        }
        // No copy family: the copy lane is the graphics queue; the
        // background falls back to a family-0 queue at priority 0.
        let gfx_only = [fam(FLAGS, 4)];
        let p = Plan::new(&gfx_only, false, Mode::SingleGr, false).unwrap();
        assert_eq!(p.transfer, (0, 0));
        assert_eq!(p.background, Some((0, 1)));
        assert_eq!(p.create, vec![(0, vec![1.0, 0.0])]);
    }

    #[test]
    fn vk_gpu_one_family_has_all_and_three_queues() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let q = d.queues;
        assert_eq!(q.family, d.family);
        assert_eq!(q.graphics, d.queue);
        // SAFETY: plain queries.
        let (families, kind) = unsafe {
            (
                d.instance
                    .get_physical_device_queue_family_properties(d.pdev),
                d.instance
                    .get_physical_device_properties(d.pdev)
                    .device_type,
            )
        };
        let flags = families[q.family as usize].queue_flags;
        assert!(
            flags.contains(FLAGS & !vk::QueueFlags::TRANSFER),
            "{flags:?}"
        );
        let tflags = families[q.transfer_family as usize].queue_flags;
        assert!(
            tflags.contains(vk::QueueFlags::SPARSE_BINDING),
            "the copy lane binds: {tflags:?}"
        );
        if kind == vk::PhysicalDeviceType::CPU {
            assert!(q.count >= 1);
        } else if q.mode == super::Mode::Legacy {
            assert_eq!(q.count, 3);
            assert!(q.graphics != q.compute && q.compute != q.transfer && q.graphics != q.transfer);
            if let Some(b) = q.background {
                assert!(b != q.graphics && b != q.compute && b != q.transfer);
            }
        } else if q.mode == super::Mode::AsyncCompute {
            let cflags = families[q.compute_family as usize].queue_flags;
            assert!(q.compute_apart() && q.compute != q.graphics);
            assert!(
                cflags.contains(vk::QueueFlags::COMPUTE)
                    && !cflags.contains(vk::QueueFlags::GRAPHICS),
                "{cflags:?}"
            );
            if let Some(b) = q.background {
                assert!(b != q.graphics && b != q.compute && b != q.transfer);
            }
        } else {
            assert_eq!(q.graphics, q.compute, "one GR queue");
            if let Some(b) = q.background {
                assert!(b != q.graphics && b != q.transfer);
            }
            if q.mode == super::Mode::SingleGr && q.transfer_family != q.family {
                assert!(q.transfer != q.graphics);
                assert!(
                    !tflags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
                    "{tflags:?}"
                );
            }
        }
        // H33: the ring lane is another queue of the copy family.
        if let Some(r) = q.ring {
            assert!(r != q.transfer && r != q.graphics && r != q.compute);
            assert!(q.transfer_family != q.family);
            if let Some(b) = q.background {
                assert!(r != b);
            }
        }
        k.vvl_check().unwrap();
    }
}
