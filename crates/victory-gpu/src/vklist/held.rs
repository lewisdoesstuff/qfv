//! The textures a recording names, each with the image it recorded against:
//! a swap or a release of the texture meanwhile leaves the recording's image
//! alive until its last execution has run.

use super::*;

/// A texture a recording names, with the image it recorded against (WP-20b).
/// A swap (grow or shrink) can replace the texture's image while the list is
/// still to run; the snapshot keeps the image the recording used alive until
/// the list's epoch has passed, whatever was re-pointed meanwhile. The
/// list's `Arc<VkTexture>` stays (the P2b contract: the texture outlives
/// its lists).
pub(crate) struct Held {
    /// Only held: the texture outlives the list.
    pub(super) _tex: Arc<VkTexture>,
    pub(super) snap: Arc<TexImage>,
}

impl Held {
    /// Holds `tex` and the image it has now.
    pub(crate) fn new(tex: &Arc<VkTexture>) -> Held {
        // WP-M17: a list that holds a texture uses it (the pressure
        // eviction's last-use stamp; lock-free, nothing with residency off).
        crate::vk_tex::note_use(tex.texture_id(), crate::frame::current() as u32);
        Held {
            snap: tex.texture(),
            _tex: tex.clone(),
        }
    }

    /// The recording was handed to the submitter and signals `epoch`: the
    /// image is retired at the later of that and the stored `last` when the
    /// last holder lets go (after the epoch has passed).
    pub(crate) fn used_until(&self, epoch: victory_vk::submit::GpuEpoch) {
        self.snap.used_until(epoch);
    }
}
