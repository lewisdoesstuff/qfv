//! Stage 4B: detile title textures on the GPU, one compute dispatch per
//! subresource (`gpu/gpu-detile-2026-12-01.md`). The CPU path stays
//! ([`formats::Layout::detile`]); a texture the shader cannot address keeps it
//! ([`can_gpu_detile`]).
//!
//! # What the shader does
//!
//! One invocation writes one `u32` of the linear destination (`pitch_bytes`
//! apart per row). For each element (1, 2, 4, 8 or 16 bytes) in that word it
//! computes the console's tiled byte offset of `(x, y)`:
//!
//! ```text
//! x' = x + tail.x             y' = y + tail.y     (mips in the mip tail)
//! block  = (y' >> bh_log2) * tiled_pitch_blocks + (x' >> bw_log2)
//! inside = spread(x', x bits) | spread(y', y bits)  // the micro-tile pattern
//! offset = (block << block_log2) | (inside ^ xor_mask)
//! ```
//!
//! which is `Layout::row() + Layout::column()` of `victory-formats`
//! (addrlib's `ComputeSurfaceAddrFromCoordMacroTiled`). The pattern (which
//! element coordinate bit sits at each of the block's 16 address bits) is
//! computed on the host from the same 256-byte micro-tile tables
//! (`MICRO` below is a copy of `victory-formats`' private table; the unit
//! test breaks if they drift) and passed as three push-constant words, so
//! one program serves every supported swizzle mode and element size.
//!
//! # Supported modes
//!
//! `SW_256B_S/D`, `SW_4KB_S/D`, `SW_64KB_S/D`: thin, single-sample, 1D/2D
//! and arrays, with or without a mip tail, element sizes 1, 2, 4, 8, 16.
//!
//! **Not** supported: the pipe/bank XOR modes (`SW_*_X`, `SW_*_T`: the
//! render-target and, on the Series X, most of the texture memory), thick 3D
//! blocks and MSAA. `victory-formats` has no address equations for them
//! (`Layout::addressable()` is false, see its `shortcut:`), so there is
//! nothing to match byte for byte and [`can_gpu_detile`] says no. The shader
//! already applies `pipe_bank_xor` the way addrlib does for an XOR mode
//! (`(pipe_bank_xor << 8) & (block - 1)` xor'd into the in-block offset, only
//! when `swizzle_mode >= 16`); what is missing for `_X` is the pattern: the
//! `gfx10SwizzlePattern.h` rows for `SW_*_X` have xor'd coordinate bits at
//! the address bits above 8, which the pattern words (one coordinate bit per
//! address bit) cannot hold yet. Adding `_X` means adding that to
//! `victory-formats` first (with its CPU `detile`), then widening the
//! pattern here.
//!
//! # Buffers
//!
//! Binding 0 (read): the tiled texture as `u32[]` (the title's bytes, uploaded
//! raw); binding 1 (write): linear rows as `u32[]` (a staging ring piece or
//! the image-copy source). Every byte offset in [`GpuDetileParams`] and the
//! row pitch are multiples of 4. A row's trailing partial word is written
//! (zero padded), so rows are padded to whole words.

use ash::vk;
use victory_formats::texture as formats;

use crate::error::{Error, Result};

/// Push-constant bytes of [`GpuDetileParams`].
pub const PUSH_BYTES: u32 = 64;
const PUSH_WORDS: usize = 16;
/// The device-address variant ([`GpuDetiler::new_bda`]) appends two 64-bit
/// buffer addresses (source, destination; low word first) to the block.
pub const PUSH_BYTES_BDA: u32 = 80;
const PUSH_WORDS_BDA: usize = 20;
/// The 5-bit pattern code of an address bit no coordinate uses.
const NONE: u32 = 31;
/// Swizzle modes from here on are the XOR (`_T`, `_X`) ones
/// (`formats::Swizzle::xor`).
const XOR_FROM: u32 = 16;
/// Workgroup edge (`local_size 8x8x1`); one invocation per output word.
const GROUP: u32 = 8;

/// One subresource's detile dispatch: a 2D mip of one array slice
/// (3D thin layouts would dispatch once per depth slice; none are supported
/// yet). `#[repr(C)]`, the push constants as the shader reads them (word
/// order = field order).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetileParams {
    /// Mip size in elements (texels, or 4x4 blocks of a compressed format).
    pub width: u32,
    pub height: u32,
    /// Bytes between destination rows (multiple of 4, `>= width * bpp`).
    pub pitch_bytes: u32,
    /// Bytes per element: 1, 2, 4, 8 or 16.
    pub bpp: u32,
    /// `formats::Swizzle.0`. `>= 16` makes the shader apply `pipe_bank_xor`.
    pub swizzle_mode: u32,
    /// Pipe/bank XOR of an XOR mode, in 256-byte units (0 otherwise).
    pub pipe_bank_xor: u32,
    /// Byte offset of the texture (its slice 0, mip chain start) in the
    /// source buffer.
    pub src_offset_bytes: u32,
    /// Byte offset of row 0 in the destination buffer.
    pub dst_offset_bytes: u32,
    /// The array slice (or depth slice of a thin 3D texture).
    pub array_slice: u32,
    /// Byte offset of the mip inside a slice (`Mip::offset`).
    pub mip_offset: u32,
    /// `Layout::slice_size`: bytes from one slice to the next.
    pub slice_size: u32,
    /// Blocks per row of the mip: `Mip::pitch / block width`.
    pub tiled_pitch_blocks: u32,
    /// `bw_log2 | bh_log2 << 4 | tail_x << 8 | tail_y << 16 |
    /// block_log2 << 24`.
    pub geometry: u32,
    /// Address bit `b` (0..16) -> coordinate bit: 5 bits each, 6 per word:
    /// bit 4 = axis (0 x, 1 y), bits 0..4 = coordinate bit, 31 = none.
    pub pattern: [u32; 3],
}

const _: () = assert!(size_of::<GpuDetileParams>() == PUSH_BYTES as usize);

/// 256-byte micro tile patterns by log2 element size: per address bit the
/// element coordinate bit it takes (`--` inside an element). Thin `S` then
/// thin `D`. Copy of `victory_formats::texture::MICRO[0..2]`.
const MICRO: [[&[u8; 16]; 5]; 2] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
];

/// The pattern words of a thin block: address bits 0..8 from the micro tile,
/// then y, x, y, x... (`victory_formats::texture::pattern`).
fn pattern_words(display: bool, element_log2: u32, block_log2: u32) -> [u32; 3] {
    let mut bits = [NONE; 16];
    let micro = MICRO[usize::from(display)][element_log2 as usize];
    // Coordinate bits used so far, per axis (x, y).
    let mut used = [0u32; 2];
    for bit in 0..8usize {
        let axis = match micro[2 * bit] {
            b'x' => 0usize,
            b'y' => 1,
            _ => continue,
        };
        let index = u32::from(micro[2 * bit + 1] - b'0');
        bits[bit] = ((axis as u32) << 4) | index;
        used[axis] = used[axis].max(index + 1);
    }
    for (bit, &axis) in (8..block_log2 as usize).zip([1usize, 0].iter().cycle()) {
        bits[bit] = ((axis as u32) << 4) | used[axis];
        used[axis] += 1;
    }
    let mut words = [0u32; 3];
    for (i, code) in bits.iter().enumerate() {
        words[i / 6] |= code << (5 * (i % 6));
    }
    words
}

/// Whether [`GpuDetileParams::for_layout`] and the shader can detile this
/// layout; otherwise the caller keeps the CPU [`formats::Layout::detile`].
/// See the module doc for the modes.
pub fn can_gpu_detile(layout: &formats::Layout) -> bool {
    let d = &layout.desc;
    matches!(d.swizzle.0, 1 | 2 | 5 | 6 | 9 | 10)
        && d.samples == 1
        && d.dimension != formats::Dimension::Tex3d
        && !layout.thick
        && layout.addressable()
        && matches!(d.element_bytes, 1 | 2 | 4 | 8 | 16)
        && layout.block[2] == 1
        && layout.block[..2]
            .iter()
            .all(|b| b.is_power_of_two() && *b <= 256)
        && layout.alignment.is_power_of_two()
        && layout.alignment.trailing_zeros() <= 16
        // Every offset is a u32 in the shader.
        && layout.size <= u64::from(u32::MAX)
        && layout.slice_size <= u64::from(u32::MAX)
}

impl GpuDetileParams {
    /// The dispatch for mip `mip` of array slice `array_slice` of `layout`:
    /// the texture's tiled bytes start at `src_offset_bytes` of binding 0;
    /// rows go to binding 1 from `dst_offset_bytes`, `pitch_bytes` apart.
    /// `None` when [`can_gpu_detile`] is false or an offset, the pitch or an
    /// extent does not fit (offsets and pitch must be multiples of 4, the
    /// pitch at least a row, everything within `u32`).
    pub fn for_layout(
        layout: &formats::Layout,
        mip: u32,
        array_slice: u32,
        src_offset_bytes: u32,
        dst_offset_bytes: u32,
        pitch_bytes: u32,
    ) -> Option<Self> {
        if !can_gpu_detile(layout) {
            return None;
        }
        let m = layout.mips.get(mip as usize)?;
        if array_slice >= layout.slices {
            return None;
        }
        let bpp = layout.desc.element_bytes;
        let row = m.width.checked_mul(bpp)?;
        if pitch_bytes < row
            || (pitch_bytes | src_offset_bytes | dst_offset_bytes) % 4 != 0
            || m.width == 0
            || m.height == 0
        {
            return None;
        }
        // The last source byte and the last destination word fit in u32.
        let src_end = u64::from(src_offset_bytes) + layout.size;
        let dst_end = u64::from(dst_offset_bytes)
            + u64::from(m.height - 1) * u64::from(pitch_bytes)
            + u64::from(row.next_multiple_of(4));
        if src_end > u64::from(u32::MAX) || dst_end > u64::from(u32::MAX) {
            return None;
        }
        let [bw, bh, _] = layout.block;
        let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
        if tail_x > 255 || tail_y > 255 {
            return None;
        }
        let block_log2 = layout.alignment.trailing_zeros();
        let element_log2 = bpp.trailing_zeros();
        let display = matches!(layout.desc.swizzle.0, 2 | 6 | 10);
        Some(GpuDetileParams {
            width: m.width,
            height: m.height,
            pitch_bytes,
            bpp,
            swizzle_mode: layout.desc.swizzle.0,
            pipe_bank_xor: 0,
            src_offset_bytes,
            dst_offset_bytes,
            array_slice,
            mip_offset: u32::try_from(m.offset).ok()?,
            slice_size: layout.slice_size as u32,
            tiled_pitch_blocks: m.pitch / bw,
            geometry: bw.trailing_zeros()
                | (bh.trailing_zeros() << 4)
                | (tail_x << 8)
                | (tail_y << 16)
                | (block_log2 << 24),
            pattern: pattern_words(display, element_log2, block_log2),
        })
    }

    /// A dirty rectangle of mip `mip` ([`super::partial::Rect`]) as a
    /// dispatch of its own (vk-dirty-stripe-upload): its blocks are read
    /// from a raw piece holding only them (one block row after another,
    /// `bx1 - bx0` blocks each: [`super::partial::Rect::segments`]), from
    /// byte 0 of the source address, and its rows land tight from byte 0 of
    /// the destination, `r.pitch` apart. The rectangle starts on a block
    /// edge, so an element's place inside its block (the pattern) is the
    /// same as in the whole mip; only the block numbering is the
    /// rectangle's own. `None`: the layout cannot be detiled here, or the
    /// mip is in the tail.
    pub fn for_rect(layout: &formats::Layout, mip: u32, r: &super::partial::Rect) -> Option<Self> {
        let m = layout.mips.get(mip as usize)?;
        if m.tail.is_some() || r.w == 0 || r.h == 0 {
            return None;
        }
        let [bw, bh, _] = layout.block;
        if r.x0 != r.bx0 * bw || r.y0 != r.by0 * bh || r.pitch % 4 != 0 {
            return None;
        }
        let full = (m.width * layout.desc.element_bytes).next_multiple_of(4);
        let mut p = Self::for_layout(layout, mip, 0, 0, 0, full)?;
        let raw = u64::from(r.bx1 - r.bx0) * u64::from(r.by1 - r.by0) * layout.alignment;
        p.width = r.w;
        p.height = r.h;
        p.pitch_bytes = r.pitch;
        p.array_slice = 0;
        p.mip_offset = 0;
        p.slice_size = u32::try_from(raw).ok()?;
        p.tiled_pitch_blocks = r.bx1 - r.bx0;
        (p.read_span() <= raw).then_some(p)
    }

    /// Workgroups of the dispatch: one invocation per destination word.
    pub fn groups(&self) -> [u32; 2] {
        let words = (self.width * self.bpp).div_ceil(4);
        [words.div_ceil(GROUP), self.height.div_ceil(GROUP)]
    }

    /// Upper bound of the source bytes the dispatch reads, counted from
    /// `array_slice * slice_size + mip_offset` of the texture (whole blocks:
    /// the block rows the mip and its tail offset touch, `tiled_pitch_blocks`
    /// blocks each). The shader is not robust: a caller that uploads only part
    /// of the texture keeps at least this much.
    pub fn read_span(&self) -> u64 {
        let bh_log2 = (self.geometry >> 4) & 15;
        let tail_y = (self.geometry >> 16) & 255;
        let block_log2 = (self.geometry >> 24) & 31;
        let rows = u64::from(self.height + tail_y).div_ceil(1 << bh_log2);
        (rows * u64::from(self.tiled_pitch_blocks)) << block_log2
    }

    /// The push-constant words in shader order.
    pub fn words(&self) -> [u32; PUSH_WORDS] {
        [
            self.width,
            self.height,
            self.pitch_bytes,
            self.bpp,
            self.swizzle_mode,
            self.pipe_bank_xor,
            self.src_offset_bytes,
            self.dst_offset_bytes,
            self.array_slice,
            self.mip_offset,
            self.slice_size,
            self.tiled_pitch_blocks,
            self.geometry,
            self.pattern[0],
            self.pattern[1],
            self.pattern[2],
        ]
    }

    /// The push-constant bytes (native endian, as `vkCmdPushConstants` wants).
    pub fn to_bytes(&self) -> [u8; PUSH_BYTES as usize] {
        let mut out = [0u8; PUSH_BYTES as usize];
        for (chunk, w) in out.chunks_exact_mut(4).zip(self.words()) {
            chunk.copy_from_slice(&w.to_ne_bytes());
        }
        out
    }

    /// The push block of the device-address program: [`words`] then the
    /// addresses of byte 0 of the tiled source (texture-relative offsets are
    /// added to it, so it may point before the buffer the bytes sit in, as
    /// long as every byte the shader reads is inside it) and of row 0 of the
    /// destination. Both are 4-byte aligned.
    ///
    /// [`words`]: GpuDetileParams::words
    pub fn to_bytes_bda(
        &self,
        src_address: u64,
        dst_address: u64,
    ) -> [u8; PUSH_BYTES_BDA as usize] {
        let mut out = [0u8; PUSH_BYTES_BDA as usize];
        let tail = [
            src_address as u32,
            (src_address >> 32) as u32,
            dst_address as u32,
            (dst_address >> 32) as u32,
        ];
        for (chunk, w) in out
            .chunks_exact_mut(4)
            .zip(self.words().into_iter().chain(tail))
        {
            chunk.copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// The compute program.
// ---------------------------------------------------------------------------

/// SPIR-V under construction: sections kept apart (annotations, types and
/// constants, code) and joined at the end, plus the ids the code reuses.
struct Spv {
    next: u32,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
    consts: std::collections::BTreeMap<u32, u32>,
    t_u32: u32,
    t_bool: u32,
    p_pc_u32: u32,
    pc_var: u32,
    p_sb_u32: u32,
    /// Device-address variant: the buffers are `PhysicalStorageBuffer`
    /// pointers built from push constants (loads and stores say `Aligned 4`).
    bda: bool,
}

fn op(to: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    to.push(((operands.len() as u32 + 1) << 16) | opcode);
    to.extend_from_slice(operands);
}

// The opcodes used (SPIR-V 1.6 table 3.x).
const OP_EXTRACT: u32 = 81;
const OP_IADD: u32 = 128;
const OP_ISUB: u32 = 130;
const OP_IMUL: u32 = 132;
const OP_UDIV: u32 = 134;
const OP_UMOD: u32 = 137;
const OP_LAND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_IEQ: u32 = 170;
const OP_INE: u32 = 171;
const OP_UGE: u32 = 174;
const OP_ULT: u32 = 176;
const OP_SHR: u32 = 194;
const OP_SHL: u32 = 196;
const OP_OR: u32 = 197;
const OP_XOR: u32 = 198;
const OP_AND: u32 = 199;

impl Spv {
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }

    /// A 32-bit unsigned constant (one id per value).
    fn k(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.consts.get(&v) {
            return id;
        }
        let id = self.id();
        op(&mut self.globals, 43, &[self.t_u32, id, v]);
        self.consts.insert(v, id);
        id
    }

    fn alu(&mut self, opcode: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        op(&mut self.code, opcode, &[self.t_u32, r, a, b]);
        r
    }

    fn cmp(&mut self, opcode: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        op(&mut self.code, opcode, &[self.t_bool, r, a, b]);
        r
    }

    fn add(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_IADD, a, b)
    }
    fn sub(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_ISUB, a, b)
    }
    fn mul(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_IMUL, a, b)
    }
    fn udiv(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_UDIV, a, b)
    }
    fn umod(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_UMOD, a, b)
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_AND, a, b)
    }
    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_OR, a, b)
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_XOR, a, b)
    }
    fn shl(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_SHL, a, b)
    }
    fn shr(&mut self, a: u32, b: u32) -> u32 {
        self.alu(OP_SHR, a, b)
    }
    fn shr_k(&mut self, a: u32, by: u32) -> u32 {
        let by = self.k(by);
        self.shr(a, by)
    }
    fn and_k(&mut self, a: u32, mask: u32) -> u32 {
        let mask = self.k(mask);
        self.and(a, mask)
    }
    fn sel(&mut self, c: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        op(&mut self.code, OP_SELECT, &[self.t_u32, r, c, a, b]);
        r
    }

    fn label(&mut self, id: u32) {
        op(&mut self.code, 248, &[id]);
    }
    fn branch(&mut self, to: u32) {
        op(&mut self.code, 249, &[to]);
    }

    fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        let r = self.id();
        op(&mut self.code, 61, &[ty, r, ptr]);
        r
    }

    /// A word of the source buffer (`Aligned 4` through a device address).
    fn load_buf(&mut self, ptr: u32) -> u32 {
        if !self.bda {
            return self.load(self.t_u32, ptr);
        }
        let r = self.id();
        op(&mut self.code, 61, &[self.t_u32, r, ptr, 2, 4]);
        r
    }

    /// Stores a word to the destination buffer.
    fn store_buf(&mut self, ptr: u32, value: u32) {
        if self.bda {
            op(&mut self.code, 62, &[ptr, value, 2, 4]);
        } else {
            op(&mut self.code, 62, &[ptr, value]);
        }
    }

    /// Push constant word `i`.
    fn push(&mut self, i: u32) -> u32 {
        let k = self.k(i);
        let ptr = self.id();
        op(&mut self.code, 65, &[self.p_pc_u32, ptr, self.pc_var, k]);
        self.load(self.t_u32, ptr)
    }

    /// Word `idx` of a storage buffer's runtime array.
    fn word_ptr(&mut self, var: u32, idx: u32) -> u32 {
        let zero = self.k(0);
        let ptr = self.id();
        op(&mut self.code, 65, &[self.p_sb_u32, ptr, var, zero, idx]);
        ptr
    }

    /// OR of the address bits that take a bit of `coord` on one axis (the
    /// shader side of `spread` in `victory-formats`); 16 address bits, the
    /// pattern words say which are used.
    fn spread(&mut self, pat: &[u32; 3], coord: u32, y_axis: bool) -> u32 {
        let zero = self.k(0);
        let (k15, k16, k31, k1) = (self.k(15), self.k(16), self.k(NONE), self.k(1));
        let mut acc = zero;
        for b in 0..16u32 {
            let word = pat[(b / 6) as usize];
            let code = self.shr_k(word, 5 * (b % 6));
            let code = self.and(code, k31);
            let hit = if y_axis {
                let high = self.cmp(OP_UGE, code, k16);
                let used = self.cmp(OP_INE, code, k31);
                let r = self.id();
                op(&mut self.code, OP_LAND, &[self.t_bool, r, high, used]);
                r
            } else {
                self.cmp(OP_ULT, code, k16)
            };
            let index = self.and(code, k15);
            let bit = self.shr(coord, index);
            let bit = self.and(bit, k1);
            let at = self.k(b);
            let placed = self.shl(bit, at);
            let placed = self.sel(hit, placed, zero);
            acc = if b == 0 { placed } else { self.or(acc, placed) };
        }
        acc
    }
}

/// The detile compute program, SPIR-V 1.6, `main`, `local_size 8x8x1`:
///
/// - set 0 binding 0: `readonly buffer { uint tiled[]; }`
/// - set 0 binding 1: `buffer { uint linear[]; }`
/// - push constants: [`GpuDetileParams`] (64 bytes)
///
/// Invocation `(gx, gy)` writes word `gx` of row `gy`. Capabilities: `Shader`
/// only (no 8/16-bit storage, no int64, no ExtInst).
pub fn build_detile_spirv() -> Vec<u32> {
    build_spirv(false)
}

/// The same program reading and writing through buffer device addresses
/// (`PhysicalStorageBuffer64`, capability `PhysicalStorageBufferAddresses`,
/// core in Vulkan 1.2 with `bufferDeviceAddress`; no `Int64`): no
/// descriptors, and the push block is [`PUSH_BYTES_BDA`] bytes: the 16
/// words of [`GpuDetileParams`], then the source and destination addresses
/// as two words each (see [`GpuDetileParams::to_bytes_bda`]). The pointers
/// are `OpBitcast` from `uvec2`. For staging slabs, which have
/// `SHADER_DEVICE_ADDRESS` but not `STORAGE_BUFFER`.
pub fn build_detile_bda_spirv() -> Vec<u32> {
    build_spirv(true)
}

fn build_spirv(bda: bool) -> Vec<u32> {
    let mut s = Spv {
        next: 1,
        annotations: vec![],
        globals: vec![],
        code: vec![],
        consts: Default::default(),
        t_u32: 0,
        t_bool: 0,
        p_pc_u32: 0,
        pc_var: 0,
        p_sb_u32: 0,
        bda,
    };
    // Storage class of the two buffers: StorageBuffer (12) or
    // PhysicalStorageBuffer (5349).
    let sb_class = if bda { 5349 } else { 12 };
    let push_words = if bda { PUSH_WORDS_BDA } else { PUSH_WORDS };
    // Types and variables.
    let t_void = s.id();
    op(&mut s.globals, 19, &[t_void]);
    s.t_u32 = s.id();
    op(&mut s.globals, 21, &[s.t_u32, 32, 0]);
    s.t_bool = s.id();
    op(&mut s.globals, 20, &[s.t_bool]);
    let t_fn = s.id();
    op(&mut s.globals, 33, &[t_fn, t_void]);
    let t_v3 = s.id();
    op(&mut s.globals, 23, &[t_v3, s.t_u32, 3]);
    let p_in_v3 = s.id();
    op(&mut s.globals, 32, &[p_in_v3, 1, t_v3]);
    let gid_var = s.id();
    op(&mut s.globals, 59, &[p_in_v3, gid_var, 1]);
    let t_rt = s.id();
    op(&mut s.globals, 29, &[t_rt, s.t_u32]);
    let t_src = s.id();
    op(&mut s.globals, 30, &[t_src, t_rt]);
    let t_dst = s.id();
    op(&mut s.globals, 30, &[t_dst, t_rt]);
    let p_src = s.id();
    op(&mut s.globals, 32, &[p_src, sb_class, t_src]);
    let p_dst = s.id();
    op(&mut s.globals, 32, &[p_dst, sb_class, t_dst]);
    // Descriptor program: the two buffers are variables. Address program:
    // `src_var` / `dst_var` are set to the pointer values built in `main`.
    let (mut src_var, mut dst_var) = (0, 0);
    if !bda {
        src_var = s.id();
        op(&mut s.globals, 59, &[p_src, src_var, 12]);
        dst_var = s.id();
        op(&mut s.globals, 59, &[p_dst, dst_var, 12]);
    }
    let t_uv2 = if bda {
        let id = s.id();
        op(&mut s.globals, 23, &[id, s.t_u32, 2]);
        id
    } else {
        0
    };
    s.p_sb_u32 = s.id();
    op(&mut s.globals, 32, &[s.p_sb_u32, sb_class, s.t_u32]);
    let t_pc = s.id();
    let mut members = vec![t_pc];
    members.extend(std::iter::repeat_n(s.t_u32, push_words));
    op(&mut s.globals, 30, &members);
    let p_pc = s.id();
    op(&mut s.globals, 32, &[p_pc, 9, t_pc]);
    s.pc_var = s.id();
    op(&mut s.globals, 59, &[p_pc, s.pc_var, 9]);
    s.p_pc_u32 = s.id();
    op(&mut s.globals, 32, &[s.p_pc_u32, 9, s.t_u32]);
    let p_fn_u32 = s.id();
    op(&mut s.globals, 32, &[p_fn_u32, 7, s.t_u32]);

    // Annotations.
    let a = &mut s.annotations;
    op(a, 71, &[gid_var, 11, 28]); // BuiltIn GlobalInvocationId
    op(a, 71, &[t_rt, 6, 4]); // ArrayStride 4
    op(a, 71, &[t_src, 2]); // Block
    op(a, 72, &[t_src, 0, 35, 0]); // member 0 Offset 0
    op(a, 72, &[t_src, 0, 24]); // member 0 NonWritable
    op(a, 71, &[t_dst, 2]);
    op(a, 72, &[t_dst, 0, 35, 0]);
    if !bda {
        op(a, 71, &[src_var, 34, 0]); // DescriptorSet 0
        op(a, 71, &[src_var, 33, 0]); // Binding 0
        op(a, 71, &[dst_var, 34, 0]);
        op(a, 71, &[dst_var, 33, 1]);
    }
    op(a, 71, &[t_pc, 2]);
    for i in 0..push_words as u32 {
        op(a, 72, &[t_pc, i, 35, 4 * i]);
    }

    // main
    let main = s.id();
    op(&mut s.code, 54, &[t_void, main, 0, t_fn]);
    let entry = s.id();
    s.label(entry);
    let var_i = s.id();
    op(&mut s.code, 59, &[p_fn_u32, var_i, 7]);
    let var_acc = s.id();
    op(&mut s.code, 59, &[p_fn_u32, var_acc, 7]);

    let width = s.push(0);
    let height = s.push(1);
    let pitch = s.push(2);
    let bpp = s.push(3);
    let swizzle = s.push(4);
    let pipe_xor = s.push(5);
    let src_off = s.push(6);
    let dst_off = s.push(7);
    let slice = s.push(8);
    let mip_off = s.push(9);
    let slice_size = s.push(10);
    let pitch_blocks = s.push(11);
    let geometry = s.push(12);
    let pat = [s.push(13), s.push(14), s.push(15)];
    if bda {
        // The two buffer pointers: `OpBitcast` of the address's two words.
        let ptr_of = |s: &mut Spv, lo: u32, ty: u32| {
            let (lo, hi) = (s.push(lo), s.push(lo + 1));
            let pair = s.id();
            op(&mut s.code, 80, &[t_uv2, pair, lo, hi]); // OpCompositeConstruct
            let ptr = s.id();
            op(&mut s.code, 124, &[ty, ptr, pair]); // OpBitcast
            ptr
        };
        src_var = ptr_of(&mut s, 16, p_src);
        dst_var = ptr_of(&mut s, 18, p_dst);
    }

    let v = s.load(t_v3, gid_var);
    let (gx, gy) = (s.id(), s.id());
    op(&mut s.code, OP_EXTRACT, &[s.t_u32, gx, v, 0]);
    op(&mut s.code, OP_EXTRACT, &[s.t_u32, gy, v, 1]);

    // if (gx < words_per_row && gy < height) { ... }
    let row_bytes = s.mul(width, bpp);
    let k3 = s.k(3);
    let rounded = s.add(row_bytes, k3);
    let words_per_row = s.shr_k(rounded, 2);
    let in_x = s.cmp(OP_ULT, gx, words_per_row);
    let in_y = s.cmp(OP_ULT, gy, height);
    let inside = s.id();
    op(&mut s.code, OP_LAND, &[s.t_bool, inside, in_x, in_y]);
    let (work, exit) = (s.id(), s.id());
    op(&mut s.code, 247, &[exit, 0]);
    op(&mut s.code, 250, &[inside, work, exit]);

    s.label(work);
    // Elements per word (bpp < 4) and words per element (bpp >= 4).
    let k4 = s.k(4);
    let k1 = s.k(1);
    let small = s.cmp(OP_ULT, bpp, k4);
    let per_word = s.udiv(k4, bpp);
    let n = s.sel(small, per_word, k1);
    let words_each = s.udiv(bpp, k4);
    let wpe = s.sel(small, k1, words_each);
    let first = s.mul(gx, n);
    let first_e = s.udiv(first, wpe);
    let word_in_element = s.umod(gx, wpe);
    // Where the texture's mip starts in the source.
    let slice_at = s.mul(slice, slice_size);
    let base = s.add(src_off, slice_at);
    let base = s.add(base, mip_off);
    // Geometry.
    let bw_log2 = s.and_k(geometry, 15);
    let g4 = s.shr_k(geometry, 4);
    let bh_log2 = s.and_k(g4, 15);
    let g8 = s.shr_k(geometry, 8);
    let tail_x = s.and_k(g8, 255);
    let g16 = s.shr_k(geometry, 16);
    let tail_y = s.and_k(g16, 255);
    let g24 = s.shr_k(geometry, 24);
    let block_log2 = s.and_k(g24, 31);
    // The row part of the address.
    let yy = s.add(gy, tail_y);
    let block_row = s.shr(yy, bh_log2);
    let row_blocks = s.mul(block_row, pitch_blocks);
    let y_bits = s.spread(&pat, yy, true);
    // XOR modes: (pipe_bank_xor << 8) inside the block, above the micro tile.
    let one = s.k(1);
    let block_bytes = s.shl(one, block_log2);
    let block_mask = s.sub(block_bytes, one);
    let above_micro = s.and_k(block_mask, 0xFFFF_FF00);
    let k8 = s.k(8);
    let shifted = s.shl(pipe_xor, k8);
    let xor_bits = s.and(shifted, above_micro);
    let k_xor_from = s.k(XOR_FROM);
    let is_xor = s.cmp(OP_UGE, swizzle, k_xor_from);
    let zero = s.k(0);
    let xor_mask = s.sel(is_xor, xor_bits, zero);
    // Element mask: a whole word for 4 bytes and up.
    let is1 = s.cmp(OP_IEQ, bpp, k1);
    let k2 = s.k(2);
    let is2 = s.cmp(OP_IEQ, bpp, k2);
    let k_ffff = s.k(0xFFFF);
    let k_ff = s.k(0xFF);
    let k_all = s.k(u32::MAX);
    let m2 = s.sel(is2, k_ffff, k_all);
    let elem_mask = s.sel(is1, k_ff, m2);
    let k_bpp8 = s.mul(bpp, k8);

    // for i in 0..n { word |= element(first_e + i) << (i * 8 * bpp) }
    op(&mut s.code, 62, &[var_i, zero]);
    op(&mut s.code, 62, &[var_acc, zero]);
    let (head, cond, body, cont, merge) = (s.id(), s.id(), s.id(), s.id(), s.id());
    s.branch(head);
    s.label(head);
    op(&mut s.code, 246, &[merge, cont, 0]);
    s.branch(cond);
    s.label(cond);
    let i = s.load(s.t_u32, var_i);
    let more = s.cmp(OP_ULT, i, n);
    op(&mut s.code, 250, &[more, body, merge]);
    s.label(body);
    let i = s.load(s.t_u32, var_i);
    let e = s.add(first_e, i);
    let valid = s.cmp(OP_ULT, e, width);
    let (then, join) = (s.id(), s.id());
    op(&mut s.code, 247, &[join, 0]);
    op(&mut s.code, 250, &[valid, then, join]);
    s.label(then);
    let xx = s.add(e, tail_x);
    let block_col = s.shr(xx, bw_log2);
    let block_index = s.add(row_blocks, block_col);
    let x_bits = s.spread(&pat, xx, false);
    let inside_block = s.or(x_bits, y_bits);
    let inside_block = s.xor(inside_block, xor_mask);
    let block_at = s.shl(block_index, block_log2);
    let addr = s.add(block_at, inside_block);
    let byte = s.add(base, addr);
    let word = s.shr_k(byte, 2);
    let word = s.add(word, word_in_element);
    let ptr = s.word_ptr(src_var, word);
    let w = s.load_buf(ptr);
    let low = s.and_k(byte, 3);
    let shift = s.shl(low, k3);
    let w = s.shr(w, shift);
    let w = s.and(w, elem_mask);
    let at = s.mul(i, k_bpp8);
    let w = s.shl(w, at);
    let acc = s.load(s.t_u32, var_acc);
    let acc = s.or(acc, w);
    op(&mut s.code, 62, &[var_acc, acc]);
    s.branch(join);
    s.label(join);
    s.branch(cont);
    s.label(cont);
    let i = s.load(s.t_u32, var_i);
    let i = s.add(i, one);
    op(&mut s.code, 62, &[var_i, i]);
    s.branch(head);
    s.label(merge);
    let acc = s.load(s.t_u32, var_acc);
    let row_at = s.mul(gy, pitch);
    let row_at = s.add(dst_off, row_at);
    let row_word = s.shr_k(row_at, 2);
    let out = s.add(row_word, gx);
    let ptr = s.word_ptr(dst_var, out);
    s.store_buf(ptr, acc);
    s.branch(exit);
    s.label(exit);
    op(&mut s.code, 253, &[]);
    op(&mut s.code, 56, &[]);

    let mut out = vec![0x0723_0203, 0x0001_0600, 0, s.next, 0];
    op(&mut out, 17, &[1]); // Capability Shader
    if bda {
        op(&mut out, 17, &[5347]); // Capability PhysicalStorageBufferAddresses
        op(&mut out, 14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
    } else {
        op(&mut out, 14, &[0, 1]); // Logical GLSL450
    }
    // EntryPoint GLCompute %main "main" + every global variable it uses
    // (the buffers are variables only in the descriptor program).
    let mut entry = vec![5, main, 0x6e69_616d, 0, gid_var];
    if !bda {
        entry.extend([src_var, dst_var]);
    }
    entry.push(s.pc_var);
    op(&mut out, 15, &entry);
    op(&mut out, 16, &[main, 17, GROUP, GROUP, 1]); // LocalSize
    out.extend_from_slice(&s.annotations);
    out.extend_from_slice(&s.globals);
    out.extend_from_slice(&s.code);
    out
}

// ---------------------------------------------------------------------------
// The pipeline.
// ---------------------------------------------------------------------------

/// The detile pipeline: two storage buffers in set 0 and the 64-byte push
/// block. The caller owns descriptor sets (one per source/destination pair,
/// from [`GpuDetiler::set_layout`]) and the barriers around the dispatch.
pub struct GpuDetiler {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
}

impl GpuDetiler {
    /// The descriptor-set program (two storage buffers in set 0).
    pub fn new(device: &ash::Device) -> Result<GpuDetiler> {
        Self::build(device, false)
    }

    /// The device-address program ([`build_detile_bda_spirv`]): no
    /// descriptors (`set_layout` is null), an [`PUSH_BYTES_BDA`]-byte push
    /// block. Needs `bufferDeviceAddress` (the device always has it); use
    /// [`GpuDetiler::dispatch_bda`].
    pub fn new_bda(device: &ash::Device) -> Result<GpuDetiler> {
        Self::build(device, true)
    }

    fn build(device: &ash::Device, bda: bool) -> Result<GpuDetiler> {
        let binding = |i: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0), binding(1)];
        // SAFETY: valid create infos; every object made here is destroyed on
        // the error paths or by `destroy`.
        let set_layout = if bda {
            Ok(vk::DescriptorSetLayout::null())
        } else {
            unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
        }
        .map_err(|r| Error::vk("vkCreateDescriptorSetLayout", r))?;
        let sets = [set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(if bda { PUSH_BYTES_BDA } else { PUSH_BYTES })];
        let mut lci = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        if !bda {
            lci = lci.set_layouts(&sets);
        }
        // SAFETY: as above.
        let layout = unsafe { device.create_pipeline_layout(&lci, None) };
        let layout = match layout {
            Ok(l) => l,
            Err(r) => {
                // SAFETY: made above, unused.
                unsafe { device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(Error::vk("vkCreatePipelineLayout", r));
            }
        };
        let code = if bda {
            build_detile_bda_spirv()
        } else {
            build_detile_spirv()
        };
        // SAFETY: the words are a complete SPIR-V module (`build_detile_spirv`).
        let module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
        };
        let fail = |what: &'static str, r: vk::Result| {
            // SAFETY: made above, unused.
            unsafe {
                device.destroy_pipeline_layout(layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
            Error::vk(what, r)
        };
        let module = module.map_err(|r| fail("vkCreateShaderModule", r))?;
        // D3: not robust (the crate chains this on every stage). The chain is
        // read only by the create call below, while `rob` is alive.
        let mut rob = crate::shader::pipeline::robustness(false);
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        ci[0].stage.p_next = (&raw mut rob).cast::<std::ffi::c_void>();
        // SAFETY: valid create info; the module is not needed after.
        let pipelines =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: made above; pipeline creation has finished with it.
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = match pipelines {
            Ok(p) => p[0],
            Err((_, r)) => return Err(fail("vkCreateComputePipelines", r)),
        };
        Ok(GpuDetiler {
            pipeline,
            layout,
            set_layout,
        })
    }

    /// The pool size one set needs (2 storage buffers).
    pub const SET_STORAGE_BUFFERS: u32 = 2;

    /// Points `set` (from [`GpuDetiler::set_layout`]) at the tiled source and
    /// the linear destination ranges.
    ///
    /// # Safety
    /// `set` must not be in use by pending work; the buffers must be storage
    /// buffers that outlive its use.
    pub unsafe fn write_set(
        &self,
        device: &ash::Device,
        set: vk::DescriptorSet,
        src: vk::DescriptorBufferInfo,
        dst: vk::DescriptorBufferInfo,
    ) {
        let src = [src];
        let dst = [dst];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&src),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&dst),
        ];
        // SAFETY: per the contract above.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    /// Records one subresource's detile: bind, push, dispatch. The caller
    /// orders the source's availability before and the destination's
    /// visibility after (compute -> transfer or the next reader).
    ///
    /// # Safety
    /// `cb` is recording; `set` holds the buffers (see [`write_set`]) and
    /// stays valid until the work retires; `p` came from
    /// [`GpuDetileParams::for_layout`] for buffers at least as large as its
    /// offsets reach (the shader is not robust).
    ///
    /// [`write_set`]: GpuDetiler::write_set
    pub unsafe fn dispatch(
        &self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        set: vk::DescriptorSet,
        p: &GpuDetileParams,
    ) {
        let [gx, gy] = p.groups();
        // SAFETY: per the contract above.
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &p.to_bytes(),
            );
            device.cmd_dispatch(cb, gx, gy, 1);
        }
    }

    /// [`dispatch`] for a pipeline made by [`GpuDetiler::new_bda`]: bind,
    /// push the params and the two buffer addresses, dispatch. The caller
    /// orders the source's availability before and the destination's
    /// visibility after (compute -> transfer or the next reader).
    ///
    /// # Safety
    /// `cb` is recording; `src_address` (byte 0 of the texture: texture-
    /// relative offsets are added to it) and `dst_address` (row 0) are
    /// 4-byte aligned device addresses of buffers with
    /// `SHADER_DEVICE_ADDRESS` that stay alive until the work retires, and
    /// every byte the shader reads (the texture's bytes of `p`) and writes
    /// (`height` rows of `pitch_bytes`, the last one `width * bpp` rounded up
    /// to 4) is inside them (the shader is not robust).
    ///
    /// [`dispatch`]: GpuDetiler::dispatch
    pub unsafe fn dispatch_bda(
        &self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        p: &GpuDetileParams,
        src_address: u64,
        dst_address: u64,
    ) {
        let [gx, gy] = p.groups();
        // SAFETY: per the contract above.
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &p.to_bytes_bda(src_address, dst_address),
            );
            device.cmd_dispatch(cb, gx, gy, 1);
        }
    }

    /// Binds the detile pipeline on `cb`, for [`Self::dispatch_bda_bound`]
    /// (vk-tex-hook-round2: one bind for a batch's detiles, not one each).
    ///
    /// # Safety
    /// As [`Self::dispatch_bda`].
    pub unsafe fn bind(&self, device: &ash::Device, cb: vk::CommandBuffer) {
        // SAFETY: per the contract above.
        unsafe { device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
    }

    /// [`Self::dispatch_bda`] with the pipeline already bound on `cb`
    /// ([`Self::bind`], nothing else bound since).
    ///
    /// # Safety
    /// As [`Self::dispatch_bda`], and the pipeline is bound on `cb`.
    pub unsafe fn dispatch_bda_bound(
        &self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        p: &GpuDetileParams,
        src_address: u64,
        dst_address: u64,
    ) {
        let [gx, gy] = p.groups();
        // SAFETY: per the contract above.
        unsafe {
            device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &p.to_bytes_bda(src_address, dst_address),
            );
            device.cmd_dispatch(cb, gx, gy, 1);
        }
    }

    /// # Safety
    /// No pending work uses the pipeline.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: per the contract above.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's address of element `(x, y)` (without the buffer's
    /// `src_offset_bytes`), in plain Rust: the same steps, same operand
    /// order, same wrapping.
    fn ref_spread(p: &GpuDetileParams, coord: u32, y_axis: bool) -> u32 {
        let mut r = 0;
        for b in 0..16u32 {
            let code = (p.pattern[(b / 6) as usize] >> (5 * (b % 6))) & 31;
            let hit = if y_axis {
                code >= 16 && code != NONE
            } else {
                code < 16
            };
            if hit {
                r |= ((coord >> (code & 15)) & 1) << b;
            }
        }
        r
    }

    fn ref_address(p: &GpuDetileParams, x: u32, y: u32) -> u32 {
        let (bw, bh) = (p.geometry & 15, (p.geometry >> 4) & 15);
        let (tx, ty) = ((p.geometry >> 8) & 255, (p.geometry >> 16) & 255);
        let bl = (p.geometry >> 24) & 31;
        let (xx, yy) = (x + tx, y + ty);
        let block = (yy >> bh) * p.tiled_pitch_blocks + (xx >> bw);
        let above = ((1u32 << bl) - 1) & 0xFFFF_FF00;
        let xor = if p.swizzle_mode >= XOR_FROM {
            (p.pipe_bank_xor << 8) & above
        } else {
            0
        };
        let inside = (ref_spread(p, xx, false) | ref_spread(p, yy, true)) ^ xor;
        let base = p
            .src_offset_bytes
            .wrapping_add(p.array_slice.wrapping_mul(p.slice_size))
            .wrapping_add(p.mip_offset);
        base.wrapping_add((block << bl).wrapping_add(inside))
    }

    /// One invocation of the shader: word `gx` of row `gy`, or `None`
    /// outside the dispatch.
    fn ref_word(p: &GpuDetileParams, src: &[u32], gx: u32, gy: u32) -> Option<u32> {
        if gx >= (p.width * p.bpp).div_ceil(4) || gy >= p.height {
            return None;
        }
        let (n, wpe) = if p.bpp < 4 {
            (4 / p.bpp, 1)
        } else {
            (1, p.bpp / 4)
        };
        let first = gx * n / wpe;
        let wi = gx % wpe;
        let mask = match p.bpp {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => u32::MAX,
        };
        let mut acc = 0;
        for i in 0..n {
            let e = first + i;
            if e < p.width {
                let byte = ref_address(p, e, gy);
                let w = src[(byte / 4 + wi) as usize] >> ((byte & 3) * 8);
                acc |= (w & mask) << (i * 8 * p.bpp);
            }
        }
        Some(acc)
    }

    /// Runs the emulated dispatch into linear bytes.
    fn ref_detile(p: &GpuDetileParams, src: &[u8]) -> Vec<u8> {
        let src: Vec<u32> = src
            .chunks(4)
            .map(|c| {
                let mut w = [0u8; 4];
                w[..c.len()].copy_from_slice(c);
                u32::from_ne_bytes(w)
            })
            .collect();
        let [gx, gy] = p.groups();
        let mut dst = vec![0u8; (p.dst_offset_bytes + p.height * p.pitch_bytes) as usize + 4];
        for y in 0..gy * GROUP {
            for x in 0..gx * GROUP {
                if let Some(w) = ref_word(p, &src, x, y) {
                    let at = (p.dst_offset_bytes + y * p.pitch_bytes) as usize + 4 * x as usize;
                    dst[at..at + 4].copy_from_slice(&w.to_ne_bytes());
                }
            }
        }
        dst
    }

    struct Rng(u64);
    impl Rng {
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n)
                .map(|_| {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 7;
                    self.0 ^= self.0 << 17;
                    (self.0 >> 24) as u8
                })
                .collect()
        }
    }

    fn make_layout(
        swizzle: formats::Swizzle,
        w: u32,
        h: u32,
        layers: u32,
        mips: u32,
        bpp: u32,
    ) -> formats::Layout {
        formats::Layout::new(&formats::Desc {
            dimension: formats::Dimension::Tex2d,
            width: w,
            height: h,
            depth: layers,
            mips,
            element_bytes: bpp,
            block: 1,
            samples: 1,
            swizzle,
        })
        .unwrap()
    }

    /// Compares the emulated shader with `Layout::detile` on every mip and
    /// slice, with a source offset and a padded destination pitch.
    fn check(layout: &formats::Layout, rng: &mut Rng) {
        assert!(can_gpu_detile(layout), "{:?}", layout.desc);
        let tiled = rng.bytes(layout.size as usize);
        let src_off = 256usize;
        let mut buffer = rng.bytes(src_off);
        buffer.extend_from_slice(&tiled);
        for mip in 0..layout.mips.len() as u32 {
            let m = layout.mips[mip as usize];
            let bpp = layout.desc.element_bytes;
            for slice in 0..layout.slices {
                let pitch = (m.width * bpp).next_multiple_of(4) + 4 * (mip % 2);
                let p = GpuDetileParams::for_layout(layout, mip, slice, src_off as u32, 64, pitch)
                    .unwrap();
                let mut cpu = vec![0u8; (pitch * m.height) as usize];
                layout
                    .detile(&tiled, mip, slice, &mut cpu, pitch as usize, 0)
                    .unwrap();
                let gpu = ref_detile(&p, &buffer);
                for y in 0..m.height as usize {
                    let n = (m.width * bpp) as usize;
                    let row = y * pitch as usize;
                    assert_eq!(
                        &gpu[64 + row..64 + row + n],
                        &cpu[row..row + n],
                        "{:?} mip {mip} slice {slice} row {y}",
                        layout.desc
                    );
                }
            }
        }
    }

    #[test]
    fn detile_address_matches_cpu_layout() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let sizes = [(1, 1), (7, 3), (33, 17), (100, 70), (256, 256), (513, 129)];
        let modes = [
            formats::Swizzle::SW_256B_S,
            formats::Swizzle::SW_256B_D,
            formats::Swizzle::SW_4KB_S,
            formats::Swizzle::SW_4KB_D,
            formats::Swizzle::SW_64KB_S,
            formats::Swizzle::SW_64KB_D,
        ];
        for swizzle in modes {
            for bpp in [1, 2, 4, 8, 16] {
                for (w, h) in sizes {
                    for (layers, mips) in [(1, 1), (2, 6)] {
                        check(&make_layout(swizzle, w, h, layers, mips, bpp), &mut rng);
                    }
                }
            }
        }
        // A larger one, with a full chain into the tail.
        for bpp in [4, 8, 16] {
            check(
                &make_layout(formats::Swizzle::SW_64KB_S, 1000, 300, 1, 10, bpp),
                &mut rng,
            );
        }
    }

    /// vk-dirty-stripe-upload: a dirty rectangle dispatched on its own
    /// (`for_rect`, over a raw piece of only its blocks) detiles the same
    /// bytes as the CPU's rectangle copy and as the rectangle of the whole
    /// mip's detile.
    #[test]
    fn vk_cpu_rect_dispatch_matches_the_mip_detile() {
        use super::super::partial::{Geometry, detile_rect, dirty_rects};
        use super::super::stripe_hash;
        let mut rng = Rng(0x0DD5_EED5_1234_5678);
        let modes = [
            formats::Swizzle::SW_256B_S,
            formats::Swizzle::SW_256B_D,
            formats::Swizzle::SW_4KB_S,
            formats::Swizzle::SW_4KB_D,
            formats::Swizzle::SW_64KB_S,
            formats::Swizzle::SW_64KB_D,
        ];
        let mut rects = 0;
        for swizzle in modes {
            for bpp in [1, 2, 4, 8, 16] {
                for (w, h, layers, mips) in [(700, 300, 2, 3), (2048, 456, 1, 1), (333, 1000, 1, 2)]
                {
                    let layout = make_layout(swizzle, w, h, layers, mips, bpp);
                    let tiled = rng.bytes(layout.size as usize);
                    for mip in 0..mips.min(layout.first_tail_mip) {
                        let m = layout.mips[mip as usize];
                        for slice in 0..layers {
                            let rel = u64::from(slice) * layout.slice_size + m.offset;
                            let len = layout
                                .mips
                                .iter()
                                .map(|o| o.offset)
                                .filter(|&o| o > m.offset)
                                .min()
                                .unwrap_or(layout.slice_size)
                                - m.offset;
                            let g = Geometry::of(&layout, mip, slice, rel, len).unwrap();
                            let range = victory_mem::Range {
                                start: (1 << 30) + rel,
                                end: (1 << 30) + rel + len,
                            };
                            let n = stripe_hash::stripe_count(range);
                            let prev = vec![0u64; n];
                            // Every third stripe, and the last one.
                            let new: Vec<u64> = (0..n)
                                .map(|i| u64::from(i % 3 == 1 || i + 1 == n))
                                .collect();
                            let pitch = (m.width * bpp).next_multiple_of(4) as usize;
                            let mut full = vec![0u8; pitch * m.height as usize];
                            layout
                                .detile(&tiled, mip, slice, &mut full, pitch, 0)
                                .unwrap();
                            let Some(list) = dirty_rects(&g, range, &prev, &new) else {
                                continue;
                            };
                            for r in list {
                                let p = GpuDetileParams::for_rect(&layout, mip, &r).unwrap();
                                let mut raw = Vec::new();
                                for (o, l) in r.segments(&g) {
                                    let at = (rel + o) as usize;
                                    raw.extend_from_slice(&tiled[at..at + l as usize]);
                                }
                                assert_eq!(raw.len() as u64, r.raw_bytes(&g));
                                let gpu = ref_detile(&p, &raw);
                                let mut cpu = vec![0u8; r.staged_bytes() as usize];
                                detile_rect(&layout, &tiled, mip, slice, &r, &mut cpu).unwrap();
                                let n = (r.w * bpp) as usize;
                                for y in 0..r.h as usize {
                                    let at = y * r.pitch as usize;
                                    let whole = (r.y0 as usize + y) * pitch + (r.x0 * bpp) as usize;
                                    assert_eq!(
                                        &gpu[at..at + n],
                                        &cpu[at..at + n],
                                        "{:?} mip {mip} slice {slice} {r:?} row {y}",
                                        layout.desc
                                    );
                                    assert_eq!(&cpu[at..at + n], &full[whole..whole + n]);
                                }
                                rects += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(rects > 500, "{rects} rectangles checked");
    }

    /// An XOR mode stores each block's 256-byte pieces permuted by
    /// `(pipe_bank_xor << 8) & (block - 1)`; the shader undoes that.
    #[test]
    fn pipe_bank_xor_permutes_inside_blocks() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for swizzle in [formats::Swizzle::SW_4KB_S, formats::Swizzle::SW_64KB_D] {
            for bpp in [4, 8, 16] {
                let layout = make_layout(swizzle, 300, 200, 1, 4, bpp);
                let tiled = rng.bytes(layout.size as usize);
                let bl = layout.alignment.trailing_zeros();
                for xor in [0u32, 1, 5, 0x17, 0x2A] {
                    let mask = (xor << 8) & ((1 << bl) - 1) & !255;
                    let mut permuted = vec![0u8; tiled.len()];
                    for (i, &b) in tiled.iter().enumerate() {
                        let (block, inside) = (i >> bl, i & ((1 << bl) - 1));
                        permuted[(block << bl) | (inside ^ mask as usize)] = b;
                    }
                    for mip in 0..layout.mips.len() as u32 {
                        let m = layout.mips[mip as usize];
                        let pitch = (m.width * bpp).next_multiple_of(4);
                        let mut p =
                            GpuDetileParams::for_layout(&layout, mip, 0, 0, 0, pitch).unwrap();
                        p.swizzle_mode = formats::Swizzle::SW_64KB_S_X.0;
                        p.pipe_bank_xor = xor;
                        let gpu = ref_detile(&p, &permuted);
                        let mut cpu = vec![0u8; (pitch * m.height) as usize];
                        layout
                            .detile(&tiled, mip, 0, &mut cpu, pitch as usize, 0)
                            .unwrap();
                        let n = (m.width * bpp) as usize;
                        for y in 0..m.height as usize {
                            let row = y * pitch as usize;
                            assert_eq!(
                                &gpu[row..row + n],
                                &cpu[row..row + n],
                                "xor {xor} mip {mip} row {y}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unsupported_layouts_fall_back() {
        let xor = make_layout(formats::Swizzle::SW_64KB_S_X, 64, 64, 1, 1, 4);
        assert!(!can_gpu_detile(&xor));
        assert!(GpuDetileParams::for_layout(&xor, 0, 0, 0, 0, 256).is_none());
        let linear = make_layout(formats::Swizzle::LINEAR, 64, 64, 1, 1, 4);
        assert!(!can_gpu_detile(&linear));
        let ok = make_layout(formats::Swizzle::SW_64KB_S, 64, 64, 1, 1, 4);
        // Unaligned pitch or offsets, a short pitch, a missing slice.
        assert!(GpuDetileParams::for_layout(&ok, 0, 0, 0, 0, 254).is_none());
        assert!(GpuDetileParams::for_layout(&ok, 0, 0, 2, 0, 256).is_none());
        assert!(GpuDetileParams::for_layout(&ok, 0, 0, 0, 0, 252).is_none());
        assert!(GpuDetileParams::for_layout(&ok, 0, 1, 0, 0, 256).is_none());
        assert!(GpuDetileParams::for_layout(&ok, 0, 0, 0, 0, 256).is_some());
    }

    #[test]
    fn spirv_has_a_valid_header_and_structure() {
        check_spirv(&build_detile_spirv(), 1);
        // The device-address program adds PhysicalStorageBufferAddresses.
        check_spirv(&build_detile_bda_spirv(), 2);
    }

    #[test]
    fn bda_push_block_appends_the_addresses() {
        let layout = make_layout(formats::Swizzle::SW_4KB_D, 40, 9, 1, 1, 8);
        let p = GpuDetileParams::for_layout(&layout, 0, 0, 0, 0, 320).unwrap();
        let b = p.to_bytes_bda(0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(&b[..64], &p.to_bytes()[..]);
        let word = |i: usize| u32::from_ne_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!([word(16), word(17)], [0x5566_7788, 0x1122_3344]);
        assert_eq!([word(18), word(19)], [0xDDEE_FF00, 0x99AA_BBCC]);
    }

    fn check_spirv(w: &[u32], want_caps: usize) {
        assert_eq!(w[0], 0x0723_0203, "magic");
        assert_eq!(w[1], 0x0001_0600, "SPIR-V 1.6");
        assert_eq!(w[4], 0, "schema");
        let bound = w[3];
        let mut at = 5;
        let (mut caps, mut entries, mut local_size, mut last) = (0, 0, false, 0);
        let mut max_result = 0;
        while at < w.len() {
            let (count, opcode) = ((w[at] >> 16) as usize, w[at] & 0xFFFF);
            assert!(
                count >= 1 && at + count <= w.len(),
                "instruction at word {at}"
            );
            match opcode {
                17 => caps += 1,
                15 => entries += 1,
                16 => local_size |= w[at + 2..at + count] == [17, 8, 8, 1],
                // Result ids sit first (types, constants, variables) or
                // second (everything with a result type).
                19..=21 | 23 | 29 | 30 | 32 | 33 => max_result = max_result.max(w[at + 1]),
                43 | 54 | 59 | 61 | 65 | 80 | 81 | 124 | 128..=200 => {
                    max_result = max_result.max(w[at + 2])
                }
                _ => {}
            }
            last = opcode;
            at += count;
        }
        assert_eq!(at, w.len(), "instruction stream ends on a word boundary");
        assert_eq!(last, 56, "ends with OpFunctionEnd");
        assert_eq!((caps, entries, local_size), (want_caps, 1, true));
        assert!(
            max_result < bound,
            "ids {max_result} below the bound {bound}"
        );
    }

    #[test]
    fn params_are_one_push_block() {
        assert_eq!(size_of::<GpuDetileParams>(), 64);
        let layout = make_layout(formats::Swizzle::SW_4KB_D, 40, 9, 1, 1, 8);
        let p = GpuDetileParams::for_layout(&layout, 0, 0, 0, 0, 320).unwrap();
        assert_eq!(p.groups(), [10, 2]);
        assert_eq!(
            u32::from_ne_bytes(p.to_bytes()[12..16].try_into().unwrap()),
            8
        );
    }
}
