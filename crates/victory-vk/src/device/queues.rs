//! Queue family and queues (WP-04, Haiku). **One family** with graphics,
//! compute, transfer and sparse binding (NVIDIA family 0), three queues
//! from it: graphics, compute, transfer/sparse. One family means no queue
//! ownership transfers and no concurrent sharing anywhere (review C5b).
//! vk-lead wires it into `Device::new` before workers start.

use ash::vk;

use crate::error::Result;

/// The queues (all of [`Queues::family`]).
#[derive(Clone, Copy, Debug)]
pub struct Queues {
    pub family: u32,
    pub graphics: vk::Queue,
    pub compute: vk::Queue,
    /// Sparse binds (and nothing else).
    pub transfer: vk::Queue,
}

impl Queues {
    /// The family to ask for (graphics + compute + transfer + sparse binding,
    /// at least 3 queues) and how many queues. `Unsupported` if none has all.
    pub fn find(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Result<(u32, u32)> {
        todo!("WP-04")
    }

    /// The three queues of a device made with `find`'s answer.
    pub fn get(device: &ash::Device, family: u32) -> Queues {
        todo!("WP-04")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-04: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_one_family_has_all_and_three_queues() {
        todo!("WP-04")
    }
}
