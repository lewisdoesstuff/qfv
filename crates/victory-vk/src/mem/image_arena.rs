//! Image memory: 16–32 MiB blocks sub-allocated per memory type, and an
//! aliasing pool for render targets whose lifetimes don't overlap
//! (`VICTORY_ALIAS_TARGETS` saves ~1 GB on D3D12; built after M2's first
//! picture gate, interface now). Package: WP-14 (needs WP-03).

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result};

/// A place in an image arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlace {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub block: u32,
}

/// One `vkAllocateMemory` block: a standard block of `block_bytes` that is
/// sub-allocated, or a dedicated block for one oversize request.
struct Block {
    memory: vk::DeviceMemory,
    /// Bytes the driver holds for this block.
    bytes: u64,
    /// The memory type index the block was allocated from.
    ty: u32,
    /// An oversize request with its own memory; freed as soon as it is free.
    dedicated: bool,
    /// Free ranges `(offset, len)`, sorted by offset, never touching.
    free: Vec<(u64, u64)>,
    /// Bytes of live places in this block.
    used: u64,
}

pub struct ImageArena {
    block_bytes: u64,
    /// Slots are reused after their block goes back to the driver, so a
    /// `ImagePlace::block` is an index into this list.
    blocks: Vec<Option<Block>>,
    /// Sum of `Block::bytes` over the live blocks.
    driver_bytes: u64,
    /// Sum of the sizes of the live places.
    in_use: u64,
}

impl ImageArena {
    pub fn new(block_bytes: u64) -> ImageArena {
        assert!(block_bytes > 0, "ImageArena: zero-byte blocks");
        ImageArena {
            block_bytes,
            blocks: Vec::new(),
            driver_bytes: 0,
            in_use: 0,
        }
    }

    /// Memory for `req` (from `vkGetImageMemoryRequirements`), zero-filled
    /// before first use by the caller's creation prelude.
    pub fn alloc(&mut self, dev: &Device, req: vk::MemoryRequirements) -> Result<ImagePlace> {
        if req.size == 0 {
            return Err(Error::Other("image arena: zero-byte request".into()));
        }
        // Prefer a device-local type that isn't host-visible: the ReBAR types
        // are DEVICE_LOCAL too, may come first, and are class C's.
        let ty = (0..dev.mem.memory_type_count)
            .find(|&i| {
                let f = dev.mem.memory_types[i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0
                    && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .or_else(|| {
                dev.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or(Error::Unsupported("no device-local memory for this image"))?;
        let size = req.size;
        let align = req.alignment.max(1);
        // A request that cannot fit in a block with its alignment slack gets
        // its own memory.
        if size.saturating_add(align - 1) > self.block_bytes {
            let memory = allocate(dev, ty, size)?;
            let block = self.insert(Block {
                memory,
                bytes: size,
                ty,
                dedicated: true,
                free: Vec::new(),
                used: size,
            });
            self.driver_bytes += size;
            self.in_use += size;
            crate::vram::placed(size as i64);
            return Ok(ImagePlace {
                memory,
                offset: 0,
                size,
                block: block as u32,
            });
        }
        // First fit over the standard blocks of this memory type.
        let mut found = None;
        for (bi, slot) in self.blocks.iter_mut().enumerate() {
            if let Some(b) = slot
                && !b.dedicated
                && b.ty == ty
                && let Some(offset) = take_range(&mut b.free, size, align)
            {
                found = Some((bi, offset));
                break;
            }
        }
        let (bi, offset) = match found {
            Some(hit) => hit,
            None => {
                let memory = allocate(dev, ty, self.block_bytes)?;
                let bi = self.insert(Block {
                    memory,
                    bytes: self.block_bytes,
                    ty,
                    dedicated: false,
                    free: vec![(0, self.block_bytes)],
                    used: 0,
                });
                self.driver_bytes += self.block_bytes;
                let b = self.blocks[bi].as_mut().expect("block just inserted");
                // The block is empty and at least `size + align - 1` bytes,
                // so the first fit always succeeds.
                let offset = take_range(&mut b.free, size, align)
                    .expect("fresh block holds a request that fits a block");
                (bi, offset)
            }
        };
        let b = self.blocks[bi].as_mut().expect("found block is live");
        b.used += size;
        self.in_use += size;
        crate::vram::placed(size as i64);
        Ok(ImagePlace {
            memory: b.memory,
            offset,
            size,
            block: bi as u32,
        })
    }

    /// Returns a place (called by the retire queue, after the image's last use).
    pub fn free(&mut self, dev: &ash::Device, place: ImagePlace) {
        let bi = place.block as usize;
        let b = self
            .blocks
            .get_mut(bi)
            .and_then(Option::as_mut)
            .expect("ImageArena::free: unknown block");
        assert!(b.used >= place.size, "ImageArena::free: place not live");
        self.in_use -= place.size;
        crate::vram::placed(-(place.size as i64));
        if b.dedicated {
            let block = self.blocks[bi].take().expect("checked above");
            self.driver_bytes -= block.bytes;
            release(dev, block.memory, block.bytes);
            return;
        }
        give_back(&mut b.free, place.offset, place.size);
        b.used -= place.size;
        if b.used != 0 {
            return;
        }
        // An empty standard block stays warm as the one spare; any further
        // empty block goes back to the driver.
        let spare_elsewhere = self
            .blocks
            .iter()
            .enumerate()
            .any(|(i, s)| i != bi && s.as_ref().is_some_and(|o| !o.dedicated && o.used == 0));
        if spare_elsewhere {
            let block = self.blocks[bi].take().expect("checked above");
            self.driver_bytes -= block.bytes;
            release(dev, block.memory, block.bytes);
        }
    }

    /// (bytes from the driver, bytes in use).
    pub fn counters(&self) -> (u64, u64) {
        (self.driver_bytes, self.in_use)
    }

    /// Puts `b` in a free slot (or a new one) and returns its index.
    fn insert(&mut self, b: Block) -> usize {
        if let Some(i) = self.blocks.iter().position(Option::is_none) {
            self.blocks[i] = Some(b);
            i
        } else {
            self.blocks.push(Some(b));
            self.blocks.len() - 1
        }
    }
}

/// Allocates `bytes` of memory of type `ty`.
fn allocate(dev: &Device, ty: u32, bytes: u64) -> Result<vk::DeviceMemory> {
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(bytes)
        .memory_type_index(ty);
    // SAFETY: a valid allocate info for a memory type the device reported.
    // The memory is returned through `release`.
    let m = unsafe { dev.device.allocate_memory(&ai, None) }
        .map_err(|r| Error::vk("vkAllocateMemory", r))?;
    crate::vram::made(crate::vram::Site::Images, bytes);
    Ok(m)
}

/// Frees memory that no live place uses (the caller waited for their last use).
fn release(dev: &ash::Device, memory: vk::DeviceMemory, bytes: u64) {
    crate::vram::freed(crate::vram::Site::Images, bytes);
    // SAFETY: `memory` came from `allocate`, its block is empty, and it is
    // released once because the block is removed from the arena here.
    unsafe { dev.free_memory(memory, None) };
}

/// Takes `size` bytes at an `align`-aligned offset out of the first free range
/// that holds them, keeping the bytes before and after the place free.
fn take_range(free: &mut Vec<(u64, u64)>, size: u64, align: u64) -> Option<u64> {
    for i in 0..free.len() {
        let (off, len) = free[i];
        let end_of_range = off + len;
        let at = off.div_ceil(align) * align;
        if at + size > end_of_range {
            continue;
        }
        let mut pieces = Vec::with_capacity(2);
        if at > off {
            pieces.push((off, at - off));
        }
        if at + size < end_of_range {
            pieces.push((at + size, end_of_range - at - size));
        }
        free.splice(i..=i, pieces);
        return Some(at);
    }
    None
}

/// Returns `[off, off + len)` to the free list, merging with its neighbours.
fn give_back(free: &mut Vec<(u64, u64)>, off: u64, len: u64) {
    let i = free.partition_point(|&(o, _)| o < off);
    free.insert(i, (off, len));
    if i + 1 < free.len() && free[i].0 + free[i].1 == free[i + 1].0 {
        free[i].1 += free[i + 1].1;
        free.remove(i + 1);
    }
    if i > 0 && free[i - 1].0 + free[i - 1].1 == free[i].0 {
        free[i - 1].1 += free[i].1;
        free.remove(i);
    }
}

/// Render targets sharing memory when their lifetimes don't overlap.
pub struct AliasPool {
    // (implementation: after M2's first picture gate)
}

impl AliasPool {
    pub fn new() -> AliasPool {
        todo!("WP-14b (after M2 picture gate)")
    }

    /// Memory for a target used in `[first_use, last_use]` (frame-relative
    /// submission order); targets with disjoint spans may share it.
    pub fn place(
        &mut self,
        dev: &Device,
        req: vk::MemoryRequirements,
        first_use: u32,
        last_use: u32,
    ) -> Result<ImagePlace> {
        todo!("WP-14b (after M2 picture gate)")
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{ImageArena, ImagePlace};
    use crate::testkit::Kit;

    /// The memory types a 2D colour image may use on this card.
    fn image_bits(k: &Kit) -> u32 {
        let d = &k.dev;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 256,
                height: 256,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; destroyed below.
        unsafe {
            let img = d.device.create_image(&ci, None).unwrap();
            let r = d.device.get_image_memory_requirements(img);
            d.device.destroy_image(img, None);
            r.memory_type_bits
        }
    }

    #[test]
    fn vk_gpu_alloc_free_churn_never_leaks_a_block() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let bits = image_bits(k);
        let mut arena = ImageArena::new(16 << 20);
        let mut live: Vec<ImagePlace> = Vec::new();
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..2000 {
            if live.len() < 64 && (next() % 3 != 0 || live.is_empty()) {
                let size = 4096 * (1 + next() % 512); // up to 2 MiB
                let alignment = [256u64, 4096, 65536][(next() % 3) as usize];
                let req = vk::MemoryRequirements {
                    size,
                    alignment,
                    memory_type_bits: bits,
                };
                let p = arena.alloc(d, req).unwrap();
                assert_eq!(p.offset % alignment, 0, "round {round}: misaligned");
                assert!(p.size >= size);
                for q in &live {
                    if q.memory == p.memory {
                        assert!(
                            p.offset + p.size <= q.offset || q.offset + q.size <= p.offset,
                            "round {round}: overlap"
                        );
                    }
                }
                live.push(p);
            } else {
                let i = (next() % live.len() as u64) as usize;
                arena.free(&d.device, live.swap_remove(i));
            }
            let (_, used) = arena.counters();
            let want: u64 = live.iter().map(|p| p.size).sum();
            assert_eq!(used, want, "round {round}: bytes in use");
        }
        // A request bigger than a block gets its own memory.
        let big = arena
            .alloc(
                d,
                vk::MemoryRequirements {
                    size: 40 << 20,
                    alignment: 65536,
                    memory_type_bits: bits,
                },
            )
            .unwrap();
        assert!(big.size >= 40 << 20);
        live.push(big);
        for p in live.drain(..) {
            arena.free(&d.device, p);
        }
        let (from_driver, used) = arena.counters();
        assert_eq!(used, 0);
        // Empty blocks go back to the driver (one may be kept warm).
        assert!(from_driver <= 16 << 20, "{from_driver} bytes still held");
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_budget_has_numbers_and_follows_an_allocation() {
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let b0 = crate::mem::budget(d);
        assert!(b0.device_budget > 0 && b0.host_budget > 0, "{b0:?}");
        assert!(b0.device_usage <= b0.device_budget * 2, "{b0:?}");
        let big = d
            .buffer(
                256 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let b1 = crate::mem::budget(d);
        assert!(
            b1.device_usage >= b0.device_usage + (200 << 20),
            "{b0:?} -> {b1:?}"
        );
        d.free(&big);
        #[cfg(windows)]
        {
            // The WDDM figure for this card agrees with Vulkan's within a quarter.
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            // SAFETY: plain query.
            unsafe { d.instance.get_physical_device_properties2(d.pdev, &mut p2) };
            assert_eq!(id.device_luid_valid, vk::TRUE);
            let os = crate::platform::os_budget(id.device_luid).expect("WDDM budget on Windows");
            assert!(os.budget > 0 && os.usage > 0, "{os:?}");
            let (a, b) = (os.budget as f64, b1.device_budget as f64);
            assert!((a - b).abs() <= 0.25 * a.max(b), "WDDM {a} vs Vulkan {b}");
        }
        #[cfg(not(windows))]
        assert!(crate::platform::os_budget([0; 8]).is_none());
        k.vvl_check().unwrap();
    }
}
