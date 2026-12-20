//! Vulkan image and staging ring for the alpha-blended in-game menu.
//!
//! When the menu is closed, `Backend::set_menu(None)` is set so flips incur
//! zero CPU or GPU overhead. When open, the CPU rasterizer draws into a
//! 2-slot host-visible staging ring ONLY on dirty frames; steady frames reuse
//! the persistent device-local `R8G8B8A8_UNORM` image with zero PCIe upload.

use std::sync::Arc;

use ash::vk;
use victory_vk::backend::{Backend, FlipMenu, MenuImage, OverlayBuf};

/// Two staging slots: one can sit in flight on the graphics queue while the
/// CPU writes the next dirty frame.
const STAGING_SLOTS: usize = 2;

#[derive(Default)]
pub(crate) struct VkMenuSurface {
    image: Option<Arc<MenuImage>>,
    staging: Vec<Arc<OverlayBuf>>,
    /// Cached-RAM RGBA8 buffer so alpha-blending never reads write-combined memory.
    cpu_rgba: Vec<u8>,
    /// True until the first upload transitions `image` from `UNDEFINED`.
    first_use: bool,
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
                    self.first_use = true;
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
            let buf = match self.acquire_staging(b, byte_len as u64) {
                Some(buf) => buf,
                None => return,
            };
            self.cpu_rgba.resize(byte_len, 0);
            render(w, h, &mut self.cpu_rgba);
            let src = &self.cpu_rgba;
            let wrote = buf.with_bytes(|dst| {
                if dst.len() >= byte_len {
                    dst[..byte_len].copy_from_slice(src);
                }
            });
            if wrote.is_none() {
                return;
            }
            let first = self.first_use;
            self.first_use = false;
            self.uploaded_version = version;
            self.uploaded_extent = (w, h);
            Some((buf, first))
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

    fn acquire_staging(&mut self, b: &Backend, need: u64) -> Option<Arc<OverlayBuf>> {
        if let Some(buf) = self
            .staging
            .iter()
            .find(|s| Arc::strong_count(s) == 1 && s.size() >= need)
        {
            return Some(buf.clone());
        }
        // Evict stale smaller free slots before allocating a larger one.
        self.staging
            .retain(|s| Arc::strong_count(s) > 1 || s.size() >= need);
        if self.staging.len() < STAGING_SLOTS {
            match b.overlay_buffer(need) {
                Ok(buf) => {
                    self.staging.push(buf.clone());
                    return Some(buf);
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
