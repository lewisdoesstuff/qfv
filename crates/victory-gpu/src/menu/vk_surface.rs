//! Vulkan image and staging ring for the alpha-blended in-game menu.
//!
//! When the menu is closed, `Backend::set_menu(None)` is set so flips incur
//! zero CPU or GPU overhead. When open, the CPU rasterizer draws into a
//! 2-slot host-visible staging ring ONLY on dirty frames; steady frames reuse
//! the persistent device-local `R8G8B8A8_UNORM` image with zero PCIe upload.

use std::sync::Arc;

use ash::vk;
use victory_vk::backend::{Backend, FlipMenu, MenuImage, OverlayBuf};

/// Three staging slots: up to two flips can be in flight (`N-2` pacing), so a
/// third slot is always free when dragging sliders or hovering rapidly.
const STAGING_SLOTS: usize = 3;

#[derive(Default)]
pub(crate) struct VkMenuSurface {
    image: Option<Arc<MenuImage>>,
    staging: Vec<Arc<OverlayBuf>>,
    /// Cached-RAM RGBA8 buffer so alpha-blending never reads write-combined memory.
    cpu_rgba: Vec<u8>,
    /// Last rendered UI version + `(width, height)` currently in `image`.
    uploaded_version: u64,
    uploaded_extent: (u32, u32),
    /// Currently attached to `Backend::set_menu`.
    attached: bool,
}

/// Computes the crisp internal render extent for a swapchain of `extent`,
/// preserving the exact aspect ratio while capping height at 1080 px so 4K
/// renders fast (~8 MB staging) and 720p/1080p render 1:1.
pub(crate) fn render_extent(extent: vk::Extent2D) -> (u32, u32) {
    let sw = extent.width.max(320);
    let sh = extent.height.max(200);
    if sh <= 1080 && sw <= 2560 {
        return (sw, sh);
    }
    let scale = (1080.0 / sh as f32).min(2560.0 / sw as f32);
    let rw = ((sw as f32 * scale).round() as u32).clamp(320, 2560) & !1;
    let rh = ((sh as f32 * scale).round() as u32).clamp(200, 1080) & !1;
    (rw.max(320), rh.max(200))
}

impl VkMenuSurface {
    /// Clears the menu plane on `b` (zero cost on subsequent flips).
    pub(crate) fn hide(&mut self, b: &Backend) {
        if self.attached {
            b.set_menu(None);
            self.attached = false;
        }
    }

    /// Ensures `b` has the latest rendered menu image ready for this flip.
    /// Calls `render(w, h, dst_rgba8)` ONLY when `version` or `extent` changed.
    pub(crate) fn sync<F>(&mut self, b: &Backend, extent: vk::Extent2D, version: u64, mut render: F)
    where
        F: FnMut(u32, u32, &mut [u8]),
    {
        let (w, h) = render_extent(extent);
        let need_image = self
            .image
            .as_ref()
            .is_none_or(|im| im.extent.width != w || im.extent.height != h);
        if need_image {
            match b.menu_image(w, h) {
                Ok(img) => {
                    self.image = Some(img);
                    self.uploaded_version = u64::MAX;
                    self.uploaded_extent = (w, h);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "vk menu: could not allocate menu image");
                    self.hide(b);
                    return;
                }
            }
        }

        let Some(img) = self.image.clone() else {
            return;
        };

        let dirty = self.uploaded_version != version || self.uploaded_extent != (w, h);
        if !dirty && self.attached {
            return;
        }

        let pending_upload = if dirty {
            let byte_len = (w as usize) * (h as usize) * 4;
            let idx = match self.acquire_staging_index(b, byte_len as u64) {
                Some(idx) => idx,
                None => return,
            };
            self.cpu_rgba.resize(byte_len, 0);
            render(w, h, &mut self.cpu_rgba);
            let src = &self.cpu_rgba;
            // Write while `self.staging[idx]` is the sole `Arc` (`strong_count == 1`),
            // then clone it to hand ownership to the next flip.
            let wrote = self.staging[idx].with_bytes(|dst| {
                if dst.len() >= byte_len {
                    dst[..byte_len].copy_from_slice(src);
                }
            });
            if wrote.is_none() {
                tracing::warn!("vk menu: staging buffer unexpectedly busy during upload");
                return;
            }
            self.uploaded_version = version;
            self.uploaded_extent = (w, h);
            Some(self.staging[idx].clone())
        } else {
            None
        };

        b.set_menu(Some(FlipMenu {
            image: img,
            dest: None, // full-viewport overlay (drawer on left + prompts bottom-right)
            pending_upload,
        }));
        self.attached = true;
    }

    /// Returns the index of a free staging slot (`Arc::strong_count == 1`) with
    /// at least `need` bytes, allocating a new slot up to `STAGING_SLOTS`.
    fn acquire_staging_index(&mut self, b: &Backend, need: u64) -> Option<usize> {
        if let Some(idx) = self
            .staging
            .iter()
            .position(|s| Arc::strong_count(s) == 1 && s.size() >= need)
        {
            return Some(idx);
        }
        // Evict stale smaller free slots before allocating a larger one.
        self.staging
            .retain(|s| Arc::strong_count(s) > 1 || s.size() >= need);
        if self.staging.len() < STAGING_SLOTS {
            match b.overlay_buffer(need) {
                Ok(buf) => {
                    self.staging.push(buf);
                    return Some(self.staging.len() - 1);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "vk menu: could not allocate staging buffer");
                    return None;
                }
            }
        }
        None
    }
}
