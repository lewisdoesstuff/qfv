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
//!
//! Why not compute on the compute-only family (`async_families`): the
//! title's compute lists are recorded from family-0 pools with barriers that
//! name graphics stages (`sync.rs` maps D3D12 states to FRAGMENT_SHADER,
//! DRAW_INDIRECT, ...), invalid on a compute-only queue; every title
//! resource would need `CONCURRENT` too. Not done (10D report).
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
}

impl Mode {
    /// `VICTORY_VK_QUEUE_MODE` (`legacy`, `single_gr`, `single_all`); an
    /// unknown value is said once and gives the default.
    pub fn from_env() -> Mode {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let v = std::env::var("VICTORY_VK_QUEUE_MODE").unwrap_or_default();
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
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Legacy => "legacy",
            Mode::SingleGr => "single_gr",
            Mode::SingleAll => "single_all",
        }
    }
}

/// The queues.
#[derive(Clone, Copy, Debug)]
pub struct Queues {
    pub mode: Mode,
    /// The graphics family (graphics + compute + transfer + sparse).
    pub family: u32,
    pub graphics: vk::Queue,
    /// The title's compute timeline's queue (= `graphics` unless `legacy`).
    pub compute: vk::Queue,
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
    pub count: u32,
}

impl Plan {
    /// The plan for `mode` over a device's family table. `present_own`: a
    /// dedicated family-0 present queue in the single modes when one is to
    /// spare. Fails like [`Queues::find`].
    pub fn new(
        families: &[vk::QueueFamilyProperties],
        cpu: bool,
        mode: Mode,
        present_own: bool,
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
                count: count.min(3),
            });
        }
        // The single modes: queue 0 of `family` for graphics, compute and
        // (unless dedicated) presents; then the extras family 0 has room for.
        let mut prio = vec![1.0f32];
        let next = |p: f32, prio: &mut Vec<f32>| -> Option<u32> {
            (prio.len() < avail as usize).then(|| {
                prio.push(p);
                prio.len() as u32 - 1
            })
        };
        let copy = if mode == Mode::SingleGr {
            copy_family(families, family)
        } else {
            None
        };
        let mut create = Vec::new();
        let transfer = match copy {
            Some(cf) => {
                create.push((cf, vec![1.0f32]));
                (cf, 0)
            }
            None => (family, 0),
        };
        let background = match bg_family {
            Some(bf) => {
                create.push((bf, vec![0.0f32]));
                Some((bf, 0))
            }
            None => next(0.0, &mut prio).map(|i| (family, i)),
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
            compute: (family, 0),
            transfer,
            background,
            present,
            count: 1,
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
        let present_own =
            std::env::var("VICTORY_VK_PRESENT_DEDICATED_QUEUE").is_ok_and(|v| v == "1");
        Plan::new(
            &families,
            kind == vk::PhysicalDeviceType::CPU,
            mode,
            present_own,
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
            transfer: q(plan.transfer),
            transfer_family: plan.transfer.0,
            count: plan.count,
            background: plan.background.map(q),
            background_family: plan.background.map_or(plan.family, |b| b.0),
            present: plan.present.map(q),
        }
    }

    /// Whether the copy lane is the graphics queue itself (one queue for
    /// both: every use of it takes both queue locks).
    pub fn transfer_is_graphics(&self) -> bool {
        self.transfer == self.graphics
    }

    /// The distinct families resources the copy lane touches are shared
    /// over (`CONCURRENT`), or `None` when that is one family (`EXCLUSIVE`).
    pub fn share(&self) -> Option<[u32; 2]> {
        (self.transfer_family != self.family).then_some([self.family, self.transfer_family])
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{FLAGS, Mode, Plan};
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
        assert_eq!(Mode::parse("async_families"), None);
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
        k.vvl_check().unwrap();
    }
}
