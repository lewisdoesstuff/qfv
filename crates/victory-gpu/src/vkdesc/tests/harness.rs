//! The card tests' device, title memory, heaps and the calls a title makes.

use super::*;

// ---- through the vtables, on the card ----

/// Runs the test in a child with the vk backend (it is latched once per
/// process). `true` in the child, where the test does its work. Run
/// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
/// inherits).
pub(super) fn in_vk(name: &str) -> bool {
    if crate::backend::on() {
        return true;
    }
    crate::test_child::run_in_child(
        "vkdesc",
        &["vkdesc::tests::gpu_vk_"],
        &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
        &format!("{name}: the backend is chosen once per process"),
    );
    false
}

/// In the child: the vk backend exists, and the arena glue is attached.
pub(super) fn backend() -> &'static Backend {
    crate::vk_arenas::register();
    crate::backend::vk().expect("the vk backend is made in the child")
}

pub(super) fn vvl_clean() {
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

/// 32 MiB of write-watched title memory, a class A reservation the card
/// imports when it first names an address in it. Never freed.
pub(super) fn title() -> usize {
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
        assert!(mem.write_watch, "the title's memory is write-watched");
        let (at, len) = (mem.ptr as usize, mem.len);
        // Class A: cached private memory, reserved and committed at once.
        crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
        crate::vk_arenas::on_committed(at, len);
        at
    })
}

/// A descriptor heap of the title.
pub(super) struct TitleHeap {
    this: This,
    pub(super) start: u64,
    pub(super) step: u64,
}

impl TitleHeap {
    pub(super) fn handle(&self, i: u32) -> u64 {
        self.start + u64::from(i) * self.step
    }
    pub(super) fn at(&self) -> usize {
        crate::descriptor::heap(self.this) as *const Heap as usize
    }
}

impl Drop for TitleHeap {
    fn drop(&mut self) {
        release(self.this);
    }
}

pub(super) fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

pub(super) fn dev() -> This {
    crate::device::device()
}

/// `CreateDescriptorHeap` through the device's table: `kind` 0 views, 1
/// samplers; shader-visible ones are placed at `at` (title memory).
pub(super) fn make_heap(kind: u32, count: u32, visible: bool, at: Option<usize>) -> TitleHeap {
    #[repr(C)]
    struct Extended {
        kind: u32,
        count: u32,
        flags: u32,
        nodes: u32,
        address: u64,
        size: u64,
    }
    let step = if kind == 0 { 32 } else { 16 };
    let d = Extended {
        kind,
        count,
        flags: u32::from(visible),
        nodes: 0,
        address: at.map_or(0, |a| a as u64),
        size: at.map_or(0, |_| u64::from(count) * step),
    };
    let mut out: This = std::ptr::null();
    let create = slot::<extern "system" fn(This, *const Extended, *const Iid, *mut This) -> HRESULT>(
        dev(),
        0x70,
    );
    assert_eq!(
        create(dev(), &d, &crate::descriptor::HEAP_IIDS[0], &mut out),
        S_OK
    );
    let start = slot::<extern "system" fn(This) -> u64>(out, 0x48)(out);
    TitleHeap {
        this: out,
        start,
        step,
    }
}

pub(super) fn create_cbv(handle: u64, address: u64, size: u32) {
    let desc = [address as u32, (address >> 32) as u32, size, 0];
    slot::<extern "system" fn(This, *const [u32; 4], u64)>(dev(), 0x88)(dev(), &desc, handle);
}

pub(super) fn create_placed(unordered: bool, resource: [u32; 14], view: [u32; 16], handle: u64) {
    let offset = if unordered { 0x238 } else { 0x230 };
    slot::<extern "system" fn(This, *const [u32; 14], *const [u32; 16], u64)>(dev(), offset)(
        dev(),
        &resource,
        &view,
        handle,
    );
}

pub(super) fn create_sampler(w: [u32; 13], handle: u64) {
    slot::<extern "system" fn(This, *const [u32; 13], u64)>(dev(), 0xb0)(dev(), &w, handle);
}

pub(super) fn create_sampler_x(w: [u32; 27], handle: u64) {
    slot::<extern "system" fn(This, *const [u32; 27], u64)>(dev(), 0x1e8)(dev(), &w, handle);
}

pub(super) fn copy_simple(count: u32, dst: u64, src: u64, kind: u32) {
    slot::<extern "system" fn(This, u32, u64, u64, u32)>(dev(), 0xc0)(dev(), count, dst, src, kind);
}

/// `CopyDescriptors`, one range each side.
pub(super) fn copy_ranges(dst: (u64, u32), src: (u64, u32), kind: u32) {
    slot::<extern "system" fn(This, u32, *const u64, *const u32, u32, *const u64, *const u32, u32)>(
        dev(),
        0xb8,
    )(dev(), 1, &dst.0, &dst.1, 1, &src.0, &src.1, kind);
}

/// Bytes of the descriptor at `handle`.
pub(super) fn record_at(handle: u64) -> [u8; 32] {
    // SAFETY: a descriptor slot of ours, 32 bytes in a heap of views.
    unsafe { (handle as *const [u8; 32]).read_unaligned() }
}

/// The title writes a record as bytes (no API call).
pub(super) fn write_raw(handle: u64, record: [u8; 32]) {
    // SAFETY: a descriptor slot in write-watched title memory of ours.
    unsafe { (handle as *mut [u8; 32]).write_unaligned(record) };
}

pub(super) fn range(at: u64, len: u64) -> Option<victory_mem::Range> {
    Some(victory_mem::Range::new(at, len))
}

/// The strides table's (stride, address) of each of `slots`, read back
/// by a copy.
pub(super) fn strides_of(b: &Backend, slots: &[u32]) -> Vec<(u32, u64)> {
    let dev = &b.dev;
    let back = dev
        .buffer(
            STRIDES_BYTES,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("a readback buffer");
    dev.once(|cb| {
        let r = [vk::BufferCopy::default().size(STRIDES_BYTES)];
        // SAFETY: both buffers live until the wait inside `once`.
        unsafe {
            dev.device
                .cmd_copy_buffer(cb, b.strides.buffer, back.buffer, &r)
        };
        dev.host_read_barrier(cb);
    })
    .expect("the copy runs (10 s limit)");
    let w = back.words();
    let out = slots
        .iter()
        .map(|&s| {
            let i = (ADDRESSES_AT / 4) as usize + s as usize * 2;
            (w[s as usize], u64::from(w[i]) | (u64::from(w[i + 1]) << 32))
        })
        .collect();
    dev.free(&back);
    out
}

/// What changed in the counters since `before`.
pub(super) fn since(before: Counts) -> Counts {
    let n = counts();
    Counts {
        written: n.written - before.written,
        nulls: n.nulls - before.nulls,
        textures_pending: n.textures_pending - before.textures_pending,
        resolve_misses: n.resolve_misses - before.resolve_misses,
        sampler_writes: n.sampler_writes - before.sampler_writes,
        raw_slots: n.raw_slots - before.raw_slots,
        copied_slots: n.copied_slots - before.copied_slots,
        extra_heap_writes: n.extra_heap_writes - before.extra_heap_writes,
        extra_heaps: n.extra_heaps - before.extra_heaps,
        untracked_heaps: n.untracked_heaps - before.untracked_heaps,
        refused: n.refused - before.refused,
        unsupported: n.unsupported - before.unsupported,
        gone_entries: n.gone_entries - before.gone_entries,
        unknown_shapes: n.unknown_shapes - before.unknown_shapes,
        other_kinds: n.other_kinds - before.other_kinds,
        not_ours: n.not_ours - before.not_ours,
        texels: n.texels - before.texels,
    }
}

// ---- P3b: textures, on the card ----

/// `CreateCommittedResource` of a 64 x 64 RGBA8 texture of `mips` mips
/// with the resource `flags` (4: unordered access), through the device's
/// table.
pub(super) fn committed_texture(mips: u16, flags: u32) -> This {
    let heap = [1u32, 0, 0, 0, 0];
    let mut desc = [0u32; 14];
    desc[0] = 3;
    desc[4] = 64;
    desc[6] = 64;
    desc[7] = 1 | u32::from(mips) << 16;
    desc[8] = 28;
    desc[9] = 1;
    desc[12] = flags;
    let iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let mut out: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(
            This,
            *const [u32; 5],
            u32,
            *const [u32; 14],
            u32,
            *const std::ffi::c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT,
    >(dev(), 0xd8);
    assert_eq!(
        create(dev(), &heap, 0, &desc, 0, std::ptr::null(), &iid, &mut out),
        S_OK
    );
    out
}

pub(super) fn make_srv(resource: This, words: [u32; 10], handle: u64) {
    slot::<extern "system" fn(This, This, *const [u32; 10], u64)>(dev(), 0x90)(
        dev(),
        resource,
        &words,
        handle,
    );
}

pub(super) fn make_uav(resource: This, words: [u32; 10], handle: u64) {
    slot::<extern "system" fn(This, This, This, *const [u32; 10], u64)>(dev(), 0x98)(
        dev(),
        resource,
        std::ptr::null(),
        &words,
        handle,
    );
}

/// The default shader view of a 2-D texture: format 28, mip 0, one mip.
pub(super) fn srv_2d() -> [u32; 10] {
    srv_look(28, 4, 0x1688, [0, 1, 0, 0, 0, 0])
}

/// The default unordered view of a 2-D texture: format 28, mip 0.
pub(super) fn uav_2d() -> [u32; 10] {
    uav_look(28, 4, [0; 8])
}

/// The image of the texture the table made for `resource`.
pub(super) fn image_of(resource: This) -> vk::Image {
    let key = TexKey::Resource(resource as usize);
    let t = crate::vk_tex::global()
        .lookup(&key)
        .expect("the texture was made for its view");
    t.texture().image
}

/// The prelude (the images' first transition) goes out, and is waited for:
/// a texture is not retired with its creation still queued.
pub(super) fn flush_prelude(b: &'static Backend) {
    use victory_vk::submit::QueueKind;
    let h = b.submit.handle();
    let e = h
        .run_item(
            QueueKind::Graphics,
            victory_mem::GpuEpoch::default(),
            &mut |dev, cb| b.prelude.record(dev, cb),
        )
        .expect("the prelude runs");
    assert!(
        h.wait_epoch(e, 10_000_000_000).expect("the wait"),
        "the prelude finished (10 s)"
    );
}

/// `forget_image` as `tex::retire` calls it, for the slots it names (sorted).
pub(super) fn index_of(b: &Backend, image: vk::Image) -> Vec<(u32, NullKind)> {
    let mut slots = b
        .views
        .forget_image(image, b.submit.retire(), b.submit.handle().submitted());
    slots.sort_by_key(|&(s, _)| s);
    slots
}
