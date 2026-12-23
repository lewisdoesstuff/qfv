//! The title's own functions and records, as these replacements call and
//! read them.

use super::*;

/// The table of the build and where the image is.
pub(super) struct At {
    pub(super) m: &'static game::Mips,
    pub(super) base: usize,
    /// The title's slot of the thread's TLS array ([`title_tls_block`]).
    pub(super) tls_index: u32,
}

pub(super) static AT: OnceLock<At> = OnceLock::new();

pub(super) fn at() -> &'static At {
    AT.get().expect("set before the replacements are placed")
}

/// The job entry's texinfo bits.
const TEXINFO: u64 = 0x1FFF_FFFF_FFFF_FFF8;

/// A value of `T` at `at` (title memory, any alignment).
///
/// # Safety
/// `at` is readable for `T`.
pub(super) unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
pub(super) unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

/// A block handed to title code by address, as the title's own stack
/// blocks: 16-byte aligned, zeroed.
#[repr(C, align(16))]
pub(super) struct Block<const N: usize>(pub(super) [u8; N]);

impl<const N: usize> Block<N> {
    pub(super) fn new() -> Self {
        Self([0; N])
    }
    pub(super) fn at(&self) -> usize {
        self.0.as_ptr() as usize
    }
    /// The address for title code that writes the block.
    pub(super) fn at_mut(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
    pub(super) fn u32(&mut self, offset: usize, value: u32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    pub(super) fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub(super) fn f32(&mut self, offset: usize, value: f32) {
        self.u32(offset, value.to_bits());
    }
    pub(super) fn get32(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.0[offset..offset + 4].try_into().expect("four bytes"))
    }
    pub(super) fn get_u16(&self, offset: usize) -> u16 {
        u16::from_le_bytes(self.0[offset..offset + 2].try_into().expect("two bytes"))
    }
    pub(super) fn u16(&mut self, offset: usize, value: u16) {
        self.0[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    pub(super) fn get64(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.0[offset..offset + 8].try_into().expect("eight bytes"))
    }
    /// 16 bytes from title memory at `from`.
    ///
    /// # Safety
    /// `from` is readable for 16 bytes.
    pub(super) unsafe fn copy16(&mut self, offset: usize, from: usize) {
        // SAFETY: by the caller.
        let bytes: [u8; 16] = unsafe { get(from) };
        self.0[offset..offset + 16].copy_from_slice(&bytes);
    }
}

/// The title's calls. Every argument goes as a full register or stack slot.
impl At {
    pub(super) fn f(&self, rva: usize) -> usize {
        self.base + rva
    }
    pub(super) fn g(&self, rva: usize) -> usize {
        self.base + rva
    }
    /// # Safety
    /// `rva` is a title function of no argument.
    pub(super) unsafe fn call0(&self, rva: usize) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f()
    }
    /// # Safety
    /// `rva` is a title function of these arguments.
    pub(super) unsafe fn call1(&self, rva: usize, a: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a)
    }
    /// # Safety
    /// As [`At::call1`].
    pub(super) unsafe fn call2(&self, rva: usize, a: u64, b: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b)
    }
    /// # Safety
    /// As [`At::call1`].
    pub(super) unsafe fn call3(&self, rva: usize, a: u64, b: u64, c: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn(u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b, c)
    }
    /// # Safety
    /// As [`At::call1`].
    pub(super) unsafe fn call4(&self, rva: usize, a: u64, b: u64, c: u64, d: u64) -> u64 {
        // SAFETY: by the caller.
        let f: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b, c, d)
    }

    pub(super) fn pool_release(&self, bytes: u64) {
        // SAFETY: `xmem_stream_pool_release(bytes)`.
        unsafe { self.call1(self.m.calls.pool_release, bytes) };
    }
    pub(super) fn round_size(&self, bytes: u32) -> u32 {
        // SAFETY: `xmem_mip_round_alloc_size(bytes) -> bytes`.
        unsafe { self.call1(self.m.calls.round_size, u64::from(bytes)) as u32 }
    }
    pub(super) fn name_hash(&self, texinfo: usize) -> u64 {
        // SAFETY: `tex_mip_texinfo_name_hash(texinfo)`.
        unsafe { self.call1(self.m.calls.name_hash, texinfo as u64) }
    }
    /// `xmem_stream_read_to_address_q` of level entry `entry` (from `extra`
    /// bytes into it) of the texinfo's file into `destination`.
    pub(super) fn read(
        &self,
        texinfo: usize,
        entry: u32,
        extra: u32,
        destination: *mut u8,
        size: u32,
    ) {
        let c = &self.m.calls;
        // SAFETY: the title's texinfo; `tex_mip_file_offset_q(texinfo, entry)`,
        // `tex_mip_file_object_q(file index)` (byte +4), then the read of
        // (file, offset, destination, destination offset, size).
        unsafe {
            let offset = self
                .call2(c.file_offset, texinfo as u64, u64::from(entry))
                .wrapping_add(u64::from(extra));
            let file = self.call1(c.file_object, u64::from(get::<u8>(texinfo + 4)));
            let f: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
                std::mem::transmute(self.f(c.read));
            f(file, offset, destination as u64, 0, u64::from(size));
        }
    }
    /// [`At::read`] of level entry `entry` (from `extra` bytes into it) into
    /// `handle`'s open change at `offset` of its range, `size` bytes; when
    /// `wants` is false (the layer answered the change from a texture on the
    /// card, `layer::wants_reads`) no read is made, and that is counted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_for(
        &self,
        handle: u64,
        wants: bool,
        texinfo: usize,
        entry: u32,
        extra: u32,
        offset: u32,
        size: u32,
    ) {
        if wants {
            self.read(
                texinfo,
                entry,
                extra,
                layer::read_into(handle, u64::from(offset), u64::from(size)),
                size,
            );
        } else {
            layer::not_read(u64::from(size));
        }
    }
    pub(super) fn take_storage(&self, texture: u64, from: u64) {
        // SAFETY: `tex_take_storage_or_release_deferred_q(texture, from)`.
        unsafe { self.call2(self.m.calls.take_storage, texture, from) };
    }
    pub(super) fn release_ref(&self, texture: u64) {
        // SAFETY: `tex_release_ref(texture)`.
        unsafe { self.call1(self.m.calls.release_ref, texture) };
    }
    pub(super) fn set_min_mip(&self, texture: u64, first: u32) {
        // SAFETY: `desc_texture_srv_set_min_mip(texture, 2, first)`.
        unsafe { self.call3(self.m.calls.set_min_mip, texture, 2, u64::from(first)) };
    }
    pub(super) fn slot_set_min_mip(&self, texinfo: usize, first: u32) {
        // SAFETY: `tex_mip_slot_srv_set_min_mip(slot index, first)`.
        unsafe {
            self.call2(
                self.m.calls.slot_set_min_mip,
                u64::from(get::<u16>(texinfo + 6)),
                u64::from(first),
            )
        };
    }
    /// `tex_create_thunk(owner, desc, cpu 1, mapping 2, placement, bind 8,
    /// gpu 0, clear, packed 0, existing 0)`, placed at `address` with a view
    /// of `view_size` bytes, as both mip sites build it.
    pub(super) fn create_texture(
        &self,
        owner: u64,
        class: Class,
        address: u64,
        view_size: u64,
    ) -> u64 {
        let mut placement = Block::<48>::new();
        placement.u64(0x10, address);
        placement.u64(0x18, view_size);
        let clear = Block::<16>::new();
        // SAFETY: the title's function of ten arguments; the blocks live
        // through the call.
        unsafe {
            let f: extern "system" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 =
                std::mem::transmute(self.f(self.m.calls.create_texture));
            f(
                owner,
                class.desc() as u64,
                1,
                2,
                placement.at() as u64,
                8,
                0,
                clear.at() as u64,
                0,
                0,
            )
        }
    }
    /// `tex_desc_to_d3d_desc_thunk(out, desc, bind, 1)`.
    pub(super) fn d3d_desc(&self, out: &mut Block<56>, desc: usize, bind: u16) {
        // SAFETY: the title's description at `desc`; `out` 56 bytes.
        unsafe {
            self.call4(
                self.m.calls.d3d_desc,
                out.at_mut() as u64,
                desc as u64,
                u64::from(bind),
                1,
            )
        };
    }
    pub(super) fn tracked(&self, texture: usize) -> bool {
        // SAFETY: the title's texture and its global.
        unsafe {
            get::<u16>(texture + 0x12).wrapping_sub(1) < get::<u16>(self.g(self.m.globals.tracked))
        }
    }
    pub(super) fn class(&self, texinfo: usize) -> Class {
        // SAFETY: the title's texinfo.
        let key = unsafe { get::<u32>(texinfo) };
        Class(self.g(self.m.globals.classes) + 56 * (key as usize & 0xFFF))
    }
    /// What names the texinfo's content but its first level
    /// (`larp_gpu::mips::Content`): the hash of its file's path (the
    /// file record's +36) and its index in the file's texinfos, as
    /// `tex_mip_texinfo_name_hash` 0x1450E2130 computes it. None with no
    /// record, or a texinfo before the record's texinfos.
    pub(super) fn content(&self, texinfo: usize) -> Option<layer::Content> {
        // SAFETY: the title's texinfo and its array of file records.
        unsafe {
            let file = get::<usize>(
                self.g(self.m.globals.files) + 8 * usize::from(get::<u8>(texinfo + 4)),
            );
            if file == 0 {
                return None;
            }
            let first = get::<usize>(file);
            let index = texinfo.checked_sub(first)? & 0x7_FFFF_FFF8;
            Some(layer::Content {
                path: get::<u32>(file + 36),
                index: (index / 8) as u32,
            })
        }
    }
    pub(super) fn slot(&self, texinfo: usize) -> Slot {
        // SAFETY: the title's slot array (a pointer to it) and texinfo.
        unsafe {
            Slot(
                get::<usize>(self.g(self.m.globals.slots))
                    + 16 * usize::from(get::<u16>(texinfo + 6)),
            )
        }
    }
}

/// A class table entry (56 bytes).
#[derive(Clone, Copy)]
pub(super) struct Class(pub(super) usize);

impl Class {
    pub(super) fn word(self, offset: usize) -> u16 {
        // SAFETY: inside the title's class entry.
        unsafe { get(self.0 + offset) }
    }
    pub(super) fn key(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0) }
    }
    fn d1(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 4) }
    }
    pub(super) fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    /// Description flag 0x8000000: the view of a whole swap moves at the
    /// release, not at the swap-in.
    pub(super) fn late_view(self) -> bool {
        self.d1() & 0x800_0000 != 0
    }
    /// `E`: the class's level entries.
    pub(super) fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    /// The entry where a count of `k` levels starts.
    pub(super) fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    /// The level entry's offset and pages in the full layout (4 KiB units).
    pub(super) fn offset(self, entry: u32) -> u16 {
        self.word(24 + 2 * entry as usize)
    }
    pub(super) fn pages(self, entry: u32) -> u16 {
        self.word(32 + 2 * entry as usize)
    }
    pub(super) fn slices(self) -> u16 {
        self.word(40)
    }
    pub(super) fn stride(self) -> u16 {
        self.word(42)
    }
    /// The full texture's bytes (+44) and the in-place base (+48).
    pub(super) fn size(self) -> u32 {
        // SAFETY: inside the class entry.
        unsafe { get(self.0 + 44) }
    }
    pub(super) fn base(self) -> u16 {
        self.word(48)
    }
    pub(super) fn desc(self) -> usize {
        self.0 + 8
    }
}

/// A mip slot (16 bytes): +0 the texture, +8 a dword, +11 the loads
/// pending, +12 the levels requested, +14 the levels resident.
#[derive(Clone, Copy)]
pub(super) struct Slot(pub(super) usize);

impl Slot {
    pub(super) fn texture(self) -> u64 {
        // SAFETY: the title's slot.
        unsafe { get(self.0) }
    }
    pub(super) fn set_texture(self, texture: u64) {
        // SAFETY: as above.
        unsafe { put(self.0, texture) }
    }
    pub(super) fn dword8(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    pub(super) fn pending(self) -> &'static AtomicU8 {
        // SAFETY: the title's byte, which it changes with locked
        // instructions.
        unsafe { &*((self.0 + 11) as *const AtomicU8) }
    }
    pub(super) fn requested(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 12) }
    }
    pub(super) fn set_requested(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 12, levels as u8) }
    }
    pub(super) fn resident(self) -> u8 {
        // SAFETY: as above.
        unsafe { get(self.0 + 14) }
    }
    pub(super) fn set_resident(self, levels: u32) {
        // SAFETY: as above.
        unsafe { put(self.0 + 14, levels as u8) }
    }
    /// The first level the view shows: of min(requested, resident) levels,
    /// 15 (the coarsest only) for none.
    pub(super) fn shown(self, class: Class) -> u32 {
        let levels = self.requested().min(self.resident());
        if levels != 0 {
            class.first(u32::from(levels))
        } else {
            15
        }
    }
}

/// A job entry (16 bytes): the levels and the texinfo, then the memory.
#[derive(Clone, Copy)]
pub(super) struct Entry(pub(super) usize);

impl Entry {
    pub(super) fn levels(self) -> u64 {
        // SAFETY: the title's job entry.
        unsafe { get(self.0) }
    }
    pub(super) fn texinfo(self) -> usize {
        (self.levels() & TEXINFO) as usize
    }
    pub(super) fn cur(self) -> u32 {
        (self.levels() & 7) as u32
    }
    pub(super) fn wanted(self) -> u32 {
        (self.levels() >> 61) as u32
    }
    pub(super) fn memory(self) -> u64 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
    pub(super) fn set_memory(self, memory: u64) {
        // SAFETY: as above.
        unsafe { put(self.0 + 8, memory) }
    }
}

/// A texture's memory field.
pub(super) fn memory(texture: u64) -> u64 {
    // SAFETY: the title's texture.
    unsafe { get(texture as usize + 0x18) }
}

pub(super) fn set_memory(texture: u64, value: u64) {
    // SAFETY: the title's texture.
    unsafe { put(texture as usize + 0x18, value) }
}
