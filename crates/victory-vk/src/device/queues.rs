//! Queue family and queues. **One family** with graphics, compute, transfer
//! and sparse binding (NVIDIA family 0), three queues from it: graphics,
//! compute, transfer/sparse. One family means no queue ownership transfers
//! and no concurrent sharing anywhere (review C5b). Done by vk-lead (12-02,
//! before the pilot; was WP-04).
//!
//! A software device (lavapipe, `T3_GPU=lvp`) has one queue: there the three
//! names are the same queue. Validation-only runs work; anything that needs
//! queues to overlap is not tested there.

use ash::vk;

use crate::error::{Error, Result};

/// The queues (all of [`Queues::family`]).
#[derive(Clone, Copy, Debug)]
pub struct Queues {
    pub family: u32,
    pub graphics: vk::Queue,
    pub compute: vk::Queue,
    /// Sparse binds (and nothing else).
    pub transfer: vk::Queue,
    /// How many distinct title queues there are (3; 1 on a software device).
    pub count: u32,
    /// A background compute queue, outside the submitter and the title's
    /// timelines, for background compute that must never wait behind title
    /// work nor hold it up (DirectStorage's GPU BCPack, B2 Phase 2a). Prefers
    /// a dedicated compute-only queue family (NVIDIA family 2 / AMD async
    /// compute) at priority 0.0 so it runs concurrently with graphics instead
    /// of time-slicing on family 0; falls back to family 0's 4th queue at
    /// priority 0.0 when no compute-only family exists. `None` on devices with
    /// fewer than 4 queues and no compute-only family.
    pub background: Option<vk::Queue>,
    /// Queue family index of [`Queues::background`] (equals [`Queues::family`]
    /// when using the 4th-queue fallback or when `background` is `None`).
    pub background_family: u32,
    /// Optional 4th queue of [`Queues::family`] dedicated to `vkQueuePresentKHR`
    /// (available when `background` uses a separate compute-only family and
    /// `family` has at least 4 queues). Lets the `vk-present` thread present
    /// without locking `gfx_queue` against `vkQueueSubmit2`.
    pub present: Option<vk::Queue>,
}

/// Queues asked of the family when it has them (when no dedicated compute-only
/// family is present): the three title queues and [`Queues::background`].
pub const WANTED: u32 = 4;

/// What every queue of the family must do.
pub const FLAGS: vk::QueueFlags = vk::QueueFlags::from_raw(
    vk::QueueFlags::GRAPHICS.as_raw()
        | vk::QueueFlags::COMPUTE.as_raw()
        | vk::QueueFlags::TRANSFER.as_raw()
        | vk::QueueFlags::SPARSE_BINDING.as_raw(),
);

impl Queues {
    /// The family to ask for (graphics + compute + transfer + sparse binding)
    /// and how many queues (4 when it has them, else 3). `Unsupported` if no
    /// family has all four flags, or if a hardware device has fewer than 3
    /// queues in it.
    pub fn find(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Result<(u32, u32)> {
        // SAFETY: plain queries.
        let (families, kind) = unsafe {
            (
                instance.get_physical_device_queue_family_properties(pdev),
                instance.get_physical_device_properties(pdev).device_type,
            )
        };
        // GRAPHICS or COMPUTE implies TRANSFER (the spec need not list it).
        let has = |f: &vk::QueueFamilyProperties| {
            f.queue_flags.contains(FLAGS & !vk::QueueFlags::TRANSFER)
        };
        let family = families.iter().position(has).ok_or(Error::Unsupported(
            "no graphics+compute+sparse queue family",
        ))?;
        let count = families[family].queue_count.min(WANTED);
        if count < 3 && kind != vk::PhysicalDeviceType::CPU {
            return Err(Error::Unsupported("fewer than 3 queues in the family"));
        }
        Ok((family as u32, count))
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
        families.iter().enumerate().find_map(|(i, f)| {
            let idx = i as u32;
            (idx != main_family
                && f.queue_count >= 1
                && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .then_some(idx)
        })
    }

    /// The queues of a device made with `find`'s answer (`count` queues of
    /// `family`, plus an optional dedicated compute-only `bg_family` with 1
    /// queue).
    pub fn get(
        device: &ash::Device,
        family: u32,
        count: u32,
        bg_family: Option<u32>,
    ) -> Queues {
        // SAFETY: queues the device was made with.
        let q = |i: u32| unsafe { device.get_device_queue(family, i.min(count.max(1) - 1)) };
        let (background, background_family, present) = match bg_family {
            Some(bf) => (
                Some(unsafe { device.get_device_queue(bf, 0) }),
                bf,
                (count >= WANTED).then(|| q(3)),
            ),
            None => ((count >= WANTED).then(|| q(3)), family, None),
        };
        Queues {
            family,
            graphics: q(0),
            compute: q(1),
            transfer: q(2),
            count: count.min(3),
            background,
            background_family,
            present,
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::FLAGS;
    use crate::testkit::Kit;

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
        if kind == vk::PhysicalDeviceType::CPU {
            assert!(q.count >= 1);
        } else {
            assert_eq!(q.count, 3);
            assert!(q.graphics != q.compute && q.compute != q.transfer && q.graphics != q.transfer);
            if families[q.family as usize].queue_count >= super::WANTED {
                let b = q.background.expect("a fourth queue");
                assert!(b != q.graphics && b != q.compute && b != q.transfer);
            }
        }
        k.vvl_check().unwrap();
    }
}
