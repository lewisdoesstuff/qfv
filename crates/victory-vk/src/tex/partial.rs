//! Dirty-stripe partial re-uploads (vk-dirty-stripe-upload, 12-09).
//!
//! Run 1765's `chg=` counters: the biggest re-uploaded textures change only
//! 0.7-14% of their 64 KiB stripes from one upload to the next (`#62269`,
//! 2048x2048 R9G9B9E5: 0.7%; `#60288`, 2048x456: 8-14%), yet every changed
//! subresource was staged, copied and detiled whole.
//!
//! This module turns "these stripes of a subresource changed" into the
//! rectangles of the image that must be written again, so the upload stages,
//! detiles and copies only those.
//!
//! # From bytes to texels
//!
//! For every layout `victory-formats` can address (linear, and the tiled
//! modes without pipe/bank XOR, thin, single-sampled), a non-tail mip of one
//! slice is a grid of **blocks**: `per_row` blocks in each of `rows` block
//! rows, `block_bytes` each, stored in row-major order from the mip's first
//! byte. Every element of a block lies inside it, and the block holds only
//! elements of its own `bw` x `bh` rectangle (tiled: the swizzle block, whose
//! micro-tile pattern only moves bytes inside it; linear: one padded row,
//! `bw` = the pitch, `bh` = 1). So the elements whose bytes meet a changed
//! byte range `[a, b)` are exactly those of blocks `a / block_bytes ..
//! ceil(b / block_bytes)`: a superset of the changed texels, never fewer.
//! Those blocks become rectangles (runs of whole blocks in one block row,
//! merged down the rows), clipped to the mip's extent.
//!
//! # What is uploaded
//!
//! Each rectangle is detiled into its own tight rows (`pitch` bytes apart)
//! and copied to the image at its offset ([`detile_rect`], on the CPU).
//!
//! # When
//!
//! Only when the image holds the bytes the old stripe hashes describe: the
//! caller's stripe hashes must combine to the image's own digest of the
//! subresource (the digest the re-upload skip already trusts). A tail mip,
//! a thick or MSAA layout, or a subresource whose range is not exactly its
//! mip goes whole; so does one where the rectangles would stage more than
//! half the subresource, or more than [`MAX_RECTS`] of them.

use victory_formats::texture as formats;
use victory_mem::Range;

use super::stripe_hash;

/// Smallest subresource that may upload in part (and whose stripe hashes
/// are worth keeping): 4 stripes.
pub const MIN_BYTES: u64 = 256 << 10;
/// Most rectangles one subresource may stage in part (more: whole).
pub const MAX_RECTS: usize = 256;

/// `VICTORY_VK_PARTIAL_UPLOAD` (default on; `=0` off).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_PARTIAL_UPLOAD").map_or(true, |v| v.trim() != "0"))
}

/// One non-tail mip of one slice as a grid of blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Bytes of one block (tiled: the swizzle block; linear: one padded row).
    pub block_bytes: u64,
    /// Block size in elements.
    pub bw: u32,
    pub bh: u32,
    /// Blocks per block row, and block rows.
    pub per_row: u32,
    pub rows: u32,
    /// The mip's size in elements.
    pub width: u32,
    pub height: u32,
    pub element_bytes: u32,
    /// Texels per element side (4: block compression).
    pub texel_block: u32,
}

impl Geometry {
    /// Mip `mip` of array slice `slice` of `layout`, when the subresource
    /// owning `len` bytes from texture offset `rel_start` is exactly that
    /// mip (its range starts at the mip and holds every block of it).
    /// `None`: not sliceable (see the module doc).
    pub fn of(
        layout: &formats::Layout,
        mip: u32,
        slice: u32,
        rel_start: u64,
        len: u64,
    ) -> Option<Geometry> {
        let d = &layout.desc;
        if !layout.addressable()
            || layout.thick
            || d.dimension == formats::Dimension::Tex3d
            || d.samples != 1
            || slice >= layout.slices
        {
            return None;
        }
        let m = layout.mips.get(mip as usize)?;
        if m.tail.is_some() || m.depth != 1 || m.width == 0 || m.height == 0 {
            return None;
        }
        if rel_start != u64::from(slice) * layout.slice_size + m.offset {
            return None;
        }
        let bpe = u64::from(d.element_bytes);
        let linear = d.swizzle == formats::Swizzle::LINEAR;
        let (block_bytes, bw, bh) = if linear {
            (u64::from(m.pitch) * bpe, m.pitch, 1)
        } else {
            (layout.alignment, layout.block[0], layout.block[1])
        };
        if block_bytes == 0 || bw == 0 || bh == 0 || m.pitch % bw != 0 || m.rows % bh != 0 {
            return None;
        }
        // A tiled block is exactly its elements.
        if !linear && u64::from(bw) * u64::from(bh) * bpe != block_bytes {
            return None;
        }
        let g = Geometry {
            block_bytes,
            bw,
            bh,
            per_row: m.pitch / bw,
            rows: m.rows / bh,
            width: m.width,
            height: m.height,
            element_bytes: d.element_bytes,
            texel_block: d.block.max(1),
        };
        if g.per_row == 0 || g.rows == 0 || g.bytes() > len {
            return None;
        }
        Some(g)
    }

    /// Bytes of the whole grid.
    pub fn bytes(&self) -> u64 {
        u64::from(self.per_row) * u64::from(self.rows) * self.block_bytes
    }

    /// Bytes the full subresource stages (tight rows).
    pub fn linear_bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.element_bytes) * u64::from(self.height)
    }
}

/// A rectangle of whole blocks of one mip (clipped to the mip's extent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Blocks `bx0..bx1` of block rows `by0..by1`.
    pub bx0: u32,
    pub bx1: u32,
    pub by0: u32,
    pub by1: u32,
    /// In elements: the first column and row, and the size.
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    /// Bytes between staged rows (`w * element_bytes`, rounded up to 4).
    pub pitch: u32,
}

impl Rect {
    fn new(g: &Geometry, bx0: u32, bx1: u32, by0: u32, by1: u32) -> Rect {
        let x0 = bx0 * g.bw;
        let y0 = by0 * g.bh;
        let w = (bx1 * g.bw).min(g.width) - x0;
        let h = (by1 * g.bh).min(g.height) - y0;
        Rect {
            bx0,
            bx1,
            by0,
            by1,
            x0,
            y0,
            w,
            h,
            pitch: (w * g.element_bytes).next_multiple_of(4),
        }
    }

    /// Bytes its staged rows take.
    pub fn staged_bytes(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.h)
    }

    /// Bytes of its blocks (the raw piece a GPU detile reads).
    pub fn raw_bytes(&self, g: &Geometry) -> u64 {
        u64::from(self.bx1 - self.bx0) * u64::from(self.by1 - self.by0) * g.block_bytes
    }

    /// Its blocks' bytes in the title, one run per block row: `(offset from
    /// the mip's first byte, length)`, in the order the raw piece holds them.
    pub fn segments(&self, g: &Geometry) -> impl Iterator<Item = (u64, u64)> + '_ {
        let len = u64::from(self.bx1 - self.bx0) * g.block_bytes;
        let (per_row, bb, bx0) = (u64::from(g.per_row), g.block_bytes, u64::from(self.bx0));
        (self.by0..self.by1).map(move |by| ((u64::from(by) * per_row + bx0) * bb, len))
    }
}

/// Rectangles of blocks `k0..k1` (row-major block indices), added to `out`:
/// a run in one block row joins the rectangle right above it when it has
/// the same columns.
fn add_blocks(g: &Geometry, k0: u64, k1: u64, out: &mut Vec<Rect>) {
    if k0 >= k1 {
        return;
    }
    let per_row = u64::from(g.per_row);
    // Blocks wholly outside the extent (pitch or row padding) hold nothing.
    let cols = g.width.div_ceil(g.bw);
    let rows = g.height.div_ceil(g.bh);
    let (first, last) = (k0 / per_row, (k1 - 1) / per_row);
    for by in first..=last {
        let bx0 = if by == first { k0 % per_row } else { 0 } as u32;
        let bx1 = if by == last {
            (k1 - 1) % per_row + 1
        } else {
            per_row
        } as u32;
        let by = by as u32;
        let bx1 = bx1.min(cols);
        if bx0 >= bx1 || by >= rows {
            continue;
        }
        // Down the rows: the same columns, ending at this row.
        if let Some(r) = out
            .iter_mut()
            .rev()
            .find(|r| r.by1 == by && r.bx0 == bx0 && r.bx1 == bx1)
        {
            *r = Rect::new(g, bx0, bx1, r.by0, by + 1);
            continue;
        }
        // Along the row: continuing the last rectangle of this row.
        if let Some(r) = out.last_mut()
            && r.by0 == by
            && r.by1 == by + 1
            && r.bx1 == bx0
        {
            *r = Rect::new(g, r.bx0, bx1, by, by + 1);
            continue;
        }
        out.push(Rect::new(g, bx0, bx1, by, by + 1));
    }
}

/// The rectangles to write again for a subresource over title bytes `range`
/// (its first byte is the mip's first byte) whose stripes
/// ([`stripe_hash::stripes`]) hashed `prev` before and `new` now. `None`:
/// upload it whole (stripe counts differ, more than [`MAX_RECTS`]
/// rectangles, or more than half its staged bytes). An empty list: nothing
/// a texel reads changed (only padding).
pub fn dirty_rects(g: &Geometry, range: Range, prev: &[u64], new: &[u64]) -> Option<Vec<Rect>> {
    let n = stripe_hash::stripe_count(range);
    if prev.len() != n || new.len() != n {
        return None;
    }
    let grid = g.bytes();
    let bb = g.block_bytes;
    let mut out: Vec<Rect> = Vec::new();
    // The first block not yet covered: two changed runs can share a block.
    let mut next_k = 0u64;
    let mut i = 0;
    while i < n {
        if prev[i] == new[i] {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && prev[j] != new[j] {
            j += 1;
        }
        let (a, _) = stripe_hash::stripe_at(range, i);
        let (b, bl) = stripe_hash::stripe_at(range, j - 1);
        let r0 = a - range.start;
        let r1 = (b + bl as u64 - range.start).min(grid);
        if r0 < r1 {
            let k0 = (r0 / bb).max(next_k);
            let k1 = r1.div_ceil(bb);
            add_blocks(g, k0, k1, &mut out);
            next_k = next_k.max(k1);
            if out.len() > MAX_RECTS {
                return None;
            }
        }
        i = j;
    }
    let staged: u64 = out.iter().map(Rect::staged_bytes).sum();
    if staged * 2 > g.linear_bytes() {
        return None;
    }
    Some(out)
}

/// Copies rectangle `r` of mip `mip` of slice `slice` out of `tiled` (the
/// whole texture as the layout reads it, or at least every byte of `r`'s
/// blocks at its texture offset) into `out`: `r.h` rows of `r.w` elements,
/// `r.pitch` bytes apart. The same addresses as [`formats::Layout::detile`]
/// (both are `Layout::offset`'s row and column parts).
pub fn detile_rect(
    layout: &formats::Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    r: &Rect,
    out: &mut [u8],
) -> Result<(), formats::Error> {
    if r.w == 0 || r.h == 0 {
        return Ok(());
    }
    let n = layout.desc.element_bytes as usize;
    let need = (r.h as usize - 1) * r.pitch as usize + r.w as usize * n;
    if out.len() < need || (r.pitch as usize) < r.w as usize * n {
        return Err(formats::Error::TooSmall);
    }
    // An element's address is its row's part plus its column's part; the
    // column parts from the rectangle's first column are the same on every
    // row. Contiguous runs of columns copy as one.
    let at = |x: u32, y: u32| layout.offset(mip, x, y, slice);
    let base = at(r.x0, r.y0)?;
    let mut runs: Vec<(u64, usize, usize)> = Vec::new();
    let (mut run_t, mut run_l) = (0u64, 0usize);
    for x in r.x0 + 1..r.x0 + r.w {
        let t = at(x, r.y0)?
            .checked_sub(base)
            .ok_or(formats::Error::Unsupported)?;
        let l = (x - r.x0) as usize * n;
        if t != run_t + (l - run_l) as u64 {
            runs.push((run_t, run_l, l - run_l));
            run_t = t;
            run_l = l;
        }
    }
    runs.push((run_t, run_l, r.w as usize * n - run_l));
    for y in 0..r.h {
        let row = at(r.x0, r.y0 + y)? as usize;
        let dst = y as usize * r.pitch as usize;
        for &(t, l, len) in &runs {
            let from = row + t as usize;
            let src = tiled
                .get(from..from + len)
                .ok_or(formats::Error::TooSmall)?;
            out[dst + l..dst + l + len].copy_from_slice(src);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_mem::PAGE;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| (self.next() >> 24) as u8).collect()
        }
    }

    fn layout(
        sw: formats::Swizzle,
        w: u32,
        h: u32,
        mips: u32,
        bpe: u32,
        block: u32,
    ) -> formats::Layout {
        formats::Layout::new(&formats::Desc {
            dimension: formats::Dimension::Tex2d,
            width: w,
            height: h,
            depth: 2,
            mips,
            element_bytes: bpe,
            block,
            samples: 1,
            swizzle: sw,
        })
        .unwrap()
    }

    fn stripe_hashes(bytes: &[u8], range: Range, base: u64) -> Vec<u64> {
        stripe_hash::stripes(range)
            .map(|(s, l)| {
                let at = (s - base) as usize;
                stripe_hash::hash(&bytes[at..at + l])
            })
            .collect()
    }

    /// Every way the stripes of a subresource can change: the partial
    /// rectangles detiled from the new bytes over the old full detile give
    /// exactly the new full detile (no texel missed), whatever the layout.
    fn check(
        l: &formats::Layout,
        mip: u32,
        slice: u32,
        title_at: u64,
        rng: &mut Rng,
    ) -> (u32, u32) {
        let m = l.mips[mip as usize];
        let rel = u64::from(slice) * l.slice_size + m.offset;
        let len = l
            .mips
            .iter()
            .map(|o| o.offset)
            .filter(|&o| o > m.offset)
            .min()
            .unwrap_or(l.slice_size)
            - m.offset;
        let Some(g) = Geometry::of(l, mip, slice, rel, len) else {
            panic!("{:?} mip {mip} not sliceable", l.desc);
        };
        let n = l.desc.element_bytes as usize;
        let row = m.width as usize * n;
        let range = Range {
            start: title_at + rel,
            end: title_at + rel + len,
        };
        let stripes = stripe_hash::stripe_count(range);
        let old = rng.bytes(l.size as usize);
        let mut full_old = vec![0u8; row * m.height as usize];
        l.detile(&old, mip, slice, &mut full_old, row, 0).unwrap();
        let prev = stripe_hashes(&old, range, title_at);
        let mut cases: Vec<Vec<usize>> = vec![
            vec![0],
            vec![stripes - 1],
            vec![stripes / 2],
            vec![0, stripes - 1],
        ];
        if stripes >= 6 {
            cases.push(vec![1, 3, stripes - 2]);
            cases.push((0..stripes).step_by(3).collect());
        }
        cases.push((0..stripes).collect());
        cases.push((0..stripes * 2 / 3).collect());
        let (mut partial, mut whole) = (0, 0);
        for case in cases {
            let mut new = old.clone();
            for &s in &case {
                let (a, sl) = stripe_hash::stripe_at(range, s);
                let at = (a - title_at) as usize;
                // A few bytes of the stripe, one of them its first or last.
                let k = rng.next() as usize % sl;
                new[at + k] ^= 0x5A;
                new[at] = new[at].wrapping_add(1);
                new[at + sl - 1] ^= 0xC3;
            }
            let fresh = stripe_hashes(&new, range, title_at);
            let mut full_new = vec![0u8; row * m.height as usize];
            l.detile(&new, mip, slice, &mut full_new, row, 0).unwrap();
            let Some(rects) = dirty_rects(&g, range, &prev, &fresh) else {
                whole += 1;
                continue;
            };
            partial += 1;
            let mut got = full_old.clone();
            let mut seen = vec![false; (m.width * m.height) as usize];
            for r in &rects {
                assert!(r.w > 0 && r.h > 0);
                let mut buf = vec![0xEEu8; r.staged_bytes() as usize];
                detile_rect(l, &new, mip, slice, r, &mut buf).unwrap();
                for y in 0..r.h as usize {
                    let to = (r.y0 as usize + y) * row + r.x0 as usize * n;
                    got[to..to + r.w as usize * n].copy_from_slice(
                        &buf[y * r.pitch as usize..y * r.pitch as usize + r.w as usize * n],
                    );
                    for x in 0..r.w as usize {
                        let k = (r.y0 as usize + y) * m.width as usize + r.x0 as usize + x;
                        assert!(!seen[k], "{:?}: rectangles overlap", l.desc);
                        seen[k] = true;
                    }
                }
                // Its segments are its blocks, inside the mip.
                let mut raw = 0;
                for (o, sl) in r.segments(&g) {
                    assert!(o + sl <= g.bytes());
                    raw += sl;
                }
                assert_eq!(raw, r.raw_bytes(&g));
            }
            let diff = got.iter().zip(&full_new).position(|(a, b)| a != b);
            assert_eq!(
                diff, None,
                "{:?} mip {mip} slice {slice} changed {case:?}: a changed texel outside the rectangles",
                l.desc
            );
        }
        (partial, whole)
    }

    #[test]
    fn vk_cpu_partial_rects_cover_every_changed_texel_in_every_layout() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let s = formats::Swizzle::SW_64KB_S;
        let d = formats::Swizzle::SW_64KB_D;
        // (layout, mips, element bytes, element side), at a 64 KiB aligned
        // title address and at one 4 KiB past it (stripes straddle blocks).
        let cases: &[(formats::Swizzle, u32, u32, u32, u32, u32)] = if cfg!(debug_assertions) {
            &[
                // R9G9B9E5 (f67): scaled to exercise multi-block + partial tail row in debug.
                (s, 512, 456, 1, 4, 1),
                (s, 512, 512, 1, 4, 1),
                (d, 384, 288, 1, 4, 1),
                // BC1 / BC7.
                (s, 1024, 512, 2, 8, 4),
                (d, 512, 256, 1, 16, 4),
                // Smaller blocks: several per stripe, rows of them.
                (formats::Swizzle::SW_4KB_S, 320, 200, 2, 4, 1),
                (formats::Swizzle::SW_4KB_D, 256, 256, 1, 2, 1),
                (formats::Swizzle::SW_256B_S, 240, 120, 1, 4, 1),
                (formats::Swizzle::SW_256B_D, 256, 256, 1, 1, 1),
                (formats::Swizzle::SW_64KB_S, 256, 256, 1, 8, 1),
                // Linear: rows.
                (formats::Swizzle::LINEAR, 512, 200, 1, 4, 1),
                (formats::Swizzle::LINEAR, 256, 111, 2, 2, 1),
                (formats::Swizzle::LINEAR, 512, 64, 1, 16, 1),
            ]
        } else {
            &[
                // R9G9B9E5 (f67): the run-1765 textures.
                (s, 2048, 456, 1, 4, 1),
                (s, 2048, 2048, 1, 4, 1),
                (s, 2560, 1440, 1, 4, 1),
                (d, 1280, 720, 1, 4, 1),
                // BC1 / BC7.
                (s, 1024, 1024, 3, 8, 4),
                (d, 2048, 512, 1, 16, 4),
                // Smaller blocks: several per stripe, rows of them.
                (formats::Swizzle::SW_4KB_S, 1000, 600, 2, 4, 1),
                (formats::Swizzle::SW_4KB_D, 512, 512, 1, 2, 1),
                (formats::Swizzle::SW_256B_S, 700, 300, 1, 4, 1),
                (formats::Swizzle::SW_256B_D, 512, 512, 1, 1, 1),
                (formats::Swizzle::SW_64KB_S, 300, 1000, 1, 8, 1),
                // Linear: rows.
                (formats::Swizzle::LINEAR, 2048, 456, 1, 4, 1),
                (formats::Swizzle::LINEAR, 1000, 333, 2, 2, 1),
                (formats::Swizzle::LINEAR, 4096, 64, 1, 16, 1),
            ]
        };
        let (mut partial, mut whole) = (0, 0);
        for (idx, &(sw, w, h, mips, bpe, block)) in cases.iter().enumerate() {
            let l = layout(sw, w, h, mips, bpe, block);
            let slices = if cfg!(debug_assertions) && idx > 0 {
                1
            } else {
                2
            };
            for title_at in [16 * PAGE, 16 * PAGE + 4096] {
                for mip in 0..mips.min(l.first_tail_mip) {
                    for slice in 0..slices {
                        let (p, wh) = check(&l, mip, slice, title_at, &mut rng);
                        partial += p;
                        whole += wh;
                    }
                }
            }
        }
        let (min_partial, min_whole) = if cfg!(debug_assertions) {
            (30, 10)
        } else {
            (100, 20)
        };
        assert!(partial > min_partial, "partial {partial}");
        assert!(whole > min_whole, "whole {whole}");
    }

    #[test]
    fn vk_cpu_partial_rects_of_64kb_blocks_are_the_changed_blocks() {
        // 2048x2048 R9G9B9E5 in 64 KiB blocks: 128x128 texels a block, 16
        // blocks a row, one block a stripe. One stripe changed: one block.
        let l = layout(formats::Swizzle::SW_64KB_S, 2048, 2048, 1, 4, 1);
        let g = Geometry::of(&l, 0, 0, 0, l.slice_size).unwrap();
        assert_eq!((g.bw, g.bh, g.per_row, g.rows), (128, 128, 16, 16));
        let range = Range {
            start: 32 * PAGE,
            end: 32 * PAGE + l.slice_size,
        };
        let n = stripe_hash::stripe_count(range);
        assert_eq!(n, 256);
        let prev: Vec<u64> = (0..n as u64).collect();
        let mut new = prev.clone();
        new[37] = 999;
        let r = dirty_rects(&g, range, &prev, &new).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(
            (r[0].x0, r[0].y0, r[0].w, r[0].h),
            (5 * 128, 2 * 128, 128, 128)
        );
        assert_eq!(r[0].staged_bytes(), 64 << 10);
        // Stripes 16..48 (two whole block rows): one rectangle.
        let mut new = prev.clone();
        for s in &mut new[16..48] {
            *s += 1000;
        }
        let r = dirty_rects(&g, range, &prev, &new).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].x0, r[0].y0, r[0].w, r[0].h), (0, 128, 2048, 256));
        // Blocks 3 and 4 of rows 2, 3 and 4: one rectangle, three rows.
        let mut new = prev.clone();
        for row in 2..5 {
            new[row * 16 + 3] += 1;
            new[row * 16 + 4] += 1;
        }
        let r = dirty_rects(&g, range, &prev, &new).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].x0, r[0].y0, r[0].w, r[0].h), (384, 256, 256, 384));
        // Over half: whole.
        let mut new = prev.clone();
        for s in &mut new[..129] {
            *s += 1;
        }
        assert_eq!(dirty_rects(&g, range, &prev, &new), None);
        // Unchanged: nothing.
        assert_eq!(dirty_rects(&g, range, &prev, &prev), Some(vec![]));
        // Wrong stripe count: whole.
        assert_eq!(dirty_rects(&g, range, &prev[1..], &new[1..]), None);
    }

    #[test]
    fn vk_cpu_partial_2048x456_pads_its_last_block_row() {
        // `#60288`/`#93582`: 456 rows in 128-row blocks, padded to 512. A
        // change in the last block row covers rows 384..456 only.
        let l = layout(formats::Swizzle::SW_64KB_S, 2048, 456, 1, 4, 1);
        let g = Geometry::of(&l, 0, 0, 0, l.slice_size).unwrap();
        assert_eq!((g.per_row, g.rows), (16, 4));
        let range = Range {
            start: 0,
            end: l.slice_size,
        };
        let prev = vec![0u64; 64];
        let mut new = prev.clone();
        new[63] = 1;
        let r = dirty_rects(&g, range, &prev, &new).unwrap();
        assert_eq!((r[0].x0, r[0].y0, r[0].w, r[0].h), (15 * 128, 384, 128, 72));
    }

    #[test]
    fn vk_cpu_partial_refuses_what_it_cannot_slice() {
        // A tail mip, a range that is not the mip's, XOR modes.
        let l = layout(formats::Swizzle::SW_64KB_S, 256, 256, 9, 4, 1);
        assert!(l.first_tail_mip < 9);
        let tail = l.first_tail_mip;
        let m = l.mips[tail as usize];
        assert_eq!(Geometry::of(&l, tail, 0, m.offset, 1 << 16), None);
        let m0 = l.mips[0];
        assert!(Geometry::of(&l, 0, 0, m0.offset, l.slice_size).is_some());
        assert_eq!(Geometry::of(&l, 0, 0, m0.offset + 256, l.slice_size), None);
        assert_eq!(Geometry::of(&l, 0, 0, m0.offset, 1024), None);
        let x = layout(formats::Swizzle::SW_64KB_R_X, 256, 256, 1, 4, 1);
        assert_eq!(Geometry::of(&x, 0, 0, 0, x.slice_size), None);
    }
}
