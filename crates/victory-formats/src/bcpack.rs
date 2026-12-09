//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]).

use std::fmt;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(test)]
mod reference;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
/// summed per element modulo the element's width.
#[derive(Clone, Copy, Default)]
struct Plain {
    ep: [u8; 8],
    ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
    rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

/// The format's constant tables.
pub struct Tables {
    freq: [[u32; BUCKETS]; MODELS],
    /// Each bucket's first slot; 65536 past the model's last, and one more
    /// 65536 at the end so a bucket always has a next start.
    start: [[u32; BUCKETS + 1]; MODELS],
    /// Per model, the bucket of the first slot of each 256-slot window: the
    /// search for a slot's bucket starts there and seldom moves on.
    bucket: Box<[[u8; 256]; MODELS]>,
    /// ceil(2^32 / freq): exact division for the offsets inside a bucket.
    recip: [[u64; BUCKETS]; MODELS],
    /// The same per model, packed for [`fast_lanes`]: one window lookup and
    /// one 16-byte bucket entry per symbol.
    fast: Box<[FastModel; MODELS]>,
    /// The same for the AVX2 lanes ([`avx2::Columns`]).
    #[cfg(target_arch = "x86_64")]
    columns: Box<[avx2::Columns; MODELS]>,
    rank1: [u8; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Vec<Plain>,
    bc3: Vec<Plain>,
    bc4: Vec<Plain>,
    bc5: Vec<Plain>,
    bc6: Vec<(Bc6Ep, Bc6Ix)>,
    bc7: Vec<(Bc7Ep, Bc7Ix)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

/// The entropy stage's tables ([`Tables::rans`]), as a GPU decoder uploads
/// them: per model, each bucket's symbol frequency, each bucket's first
/// slot (65536 past the last, and once more at the end), the bucket of each
/// 256-slot window's first slot, and ceil(2^32 / frequency).
pub struct RansTables<'a> {
    pub freq: &'a [[u32; BUCKETS]; MODELS],
    pub start: &'a [[u32; BUCKETS + 1]; MODELS],
    pub bucket: &'a [[u8; 256]; MODELS],
    pub recip: &'a [[u64; BUCKETS]; MODELS],
}

/// Models and buckets per model of [`RansTables`].
pub const RANS_MODELS: usize = MODELS;
pub const RANS_BUCKETS: usize = BUCKETS;
/// rANS state bound ([`RansTables`]): decode above it, read below it.
pub const RANS_LOW: u32 = LOW;
/// Input bytes the lanes take between them per schedule round.
pub const RANS_ROUND_BYTES: usize = ROUND_BYTES;

impl Tables {
    /// The entropy stage's tables.
    pub fn rans(&self) -> RansTables<'_> {
        RansTables {
            freq: &self.freq,
            start: &self.start,
            bucket: &self.bucket,
            recip: &self.recip,
        }
    }

    /// The tables VIctory ships with.
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(include_bytes!("bcpack-tables.bin"))
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 2 B,
    /// 16 + 15 i16). Little-endian, no padding. Every model must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut freq = [[0u32; BUCKETS]; MODELS];
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        let mut recip = [[0u64; BUCKETS]; MODELS];
        for m in 0..MODELS {
            for f in &mut freq[m] {
                *f = u32::from(r.u16());
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[m][b] = at;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            start[m][used..].fill(1 << 16);
            for (window, b) in bucket[m].iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let fast = fast_models(&freq, &start, &bucket, &recip);
        #[cfg(target_arch = "x86_64")]
        let columns = avx2::columns(&freq, &start, &recip);
        let rank1 = r.bytes();
        let rank3a = r.bytes();
        let rank3c = r.bytes();
        let rank4 = r.bytes();
        let rank5 = r.bytes();
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ep: usize, ix: usize| {
            (0..DICTIONARY)
                .map(|_| {
                    let mut p = Plain::default();
                    for v in &mut p.ep[..ep] {
                        *v = r.u8();
                    }
                    for v in &mut p.ix[..ix] {
                        *v = r.u8();
                    }
                    p
                })
                .collect::<Vec<_>>()
        };
        let bc1 = plain(6, 16);
        let bc3 = plain(8, 32);
        let bc4 = plain(2, 16);
        let bc5 = plain(4, 32);
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                // The endpoint entry's mode byte plays no part in decoding.
                r.u8();
                let mut ep = Bc6Ep::default();
                for v in ep.e.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc6Ix {
                    mode: r.u8(),
                    ..Default::default()
                };
                for v in &mut ix.ix {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = Bc7Ep {
                    ctrl: r.u16(),
                    ..Default::default()
                };
                for v in ep.rows.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc7Ix {
                    bits: [r.u8(), r.u8()],
                    ..Default::default()
                };
                // Unused: the widths again in all entries but the first.
                r.u16();
                // Only 15 slots for set 1, which no entry uses (0 bits).
                for v in &mut ix.ix.as_flattened_mut()[..31] {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        Ok(Tables {
            freq,
            start,
            bucket,
            recip,
            fast,
            #[cfg(target_arch = "x86_64")]
            columns,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }
}

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    let layout = Layout::of(bc).ok_or(Error("unsupported BC format"))?;
    let blocks = layout.blocks(dst.len())?;
    let mut records = vec![0u8; blocks * layout.stride()];
    decode_lanes(&layout, src, blocks, &mut records, tables)?;
    unpack_records(bc, &records, dst, tables)
}

/// A BC format's lane layout: each lane's symbol width (bits - 1 at the full
/// alphabet), symbols per lane per block, and the block's bytes. The
/// entropy stage ([`decode_lanes`]) needs only this; the rest of a decode
/// ([`unpack_records`]) is per format.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub widths: &'static [u8],
    pub per: usize,
    pub block: usize,
}

impl Layout {
    /// The layout of BC number `bc` (1 and 3-7).
    pub fn of(bc: u8) -> Option<Layout> {
        let (widths, per, block): (&'static [u8], usize, usize) = match bc {
            1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
            3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2, 16),
            4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1, 8),
            5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2, 16),
            6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2, 16),
            7 => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
            _ => return None,
        };
        Some(Layout { widths, per, block })
    }

    /// Symbols (record bytes) per block.
    pub fn stride(&self) -> usize {
        self.widths.len() * self.per
    }

    /// Blocks in a destination of `len` bytes.
    pub fn blocks(&self, len: usize) -> Result<usize, Error> {
        if len == 0 || !len.is_multiple_of(self.block) {
            return Err(Error("destination is not a whole number of blocks"));
        }
        Ok(len / self.block)
    }
}

/// The entropy stage of [`decode`]: `blocks` records of `layout.stride()`
/// symbols each from `src` into `records`. Format-blind, and what a GPU
/// decoder replaces (`victory-vk`'s `bcpack_gpu`), byte for byte.
pub fn decode_lanes(
    layout: &Layout,
    src: &[u8],
    blocks: usize,
    records: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    if records.len() != blocks * layout.stride() {
        return Err(Error("records do not match the block count"));
    }
    if !(1..=LANES).contains(&layout.widths.len()) {
        // No format has such a layout: the reference schedule (which panics
        // past 16 lanes, as before).
        let mut next = src.iter().copied();
        return lanes(
            tables,
            layout.widths,
            layout.per,
            blocks,
            |_| next.next(),
            records,
        );
    }
    fast_lanes(tables, layout.widths, layout.per, blocks, src, records)
}

/// The rest of [`decode`]: records ([`decode_lanes`]) into blocks of BC
/// number `bc`, as many as `dst` holds.
pub fn unpack_records(
    bc: u8,
    records: &[u8],
    dst: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    let layout = Layout::of(bc).ok_or(Error("unsupported BC format"))?;
    let blocks = layout.blocks(dst.len())?;
    let stride = layout.stride();
    if records.len() < blocks * stride {
        return Err(Error("records do not match the block count"));
    }
    let records = records[..blocks * stride].chunks_exact(stride);
    let block = layout.block;
    let out = dst.chunks_exact_mut(block);
    let t = tables;
    match bc {
        1 => plain(records, out, &t.bc1, &BC1, |s| bc1_residual(t, s), bc1_pack),
        3 => plain(records, out, &t.bc3, &BC3, |s| bc3_residual(t, s), bc3_pack),
        4 => plain(records, out, &t.bc4, &BC4, |s| bc4_residual(t, s), bc4_pack),
        5 => plain(records, out, &t.bc5, &BC5, |s| bc5_residual(t, s), bc5_pack),
        6 => bc6(records, out, &t.bc6),
        _ => bc7(records, out, t),
    }
}

// Lanes.

#[derive(Clone, Copy, Default)]
struct Lane {
    /// Symbol bits - 1 at the full alphabet.
    width: u8,
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
}

impl Lane {
    /// One step: take the latched byte (header, length or payload) and
    /// decode at most one symbol.
    fn step(&mut self, t: &Tables) -> Result<(), Error> {
        if self.phase != 3 {
            let Some(b) = self.latch.take() else {
                return Ok(());
            };
            self.need = true;
            match self.phase {
                0 => {
                    // The top two bits shrink the alphabet; width >= 3.
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return Ok(());
        }
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let freq = &t.freq[usize::from(self.model)];
            let start = &t.start[usize::from(self.model)];
            let slot = x & 0xffff;
            // The bucket: starts are ascending, and 65536 past the model's last.
            let b = bucket_of(t, self.model, slot);
            // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1 (slot 0
            // is never used). Bucket b > 0 holds 2^(b-1) symbols of frequency
            // f[b] from start[b] on; offset and frequency are below 2^16, where
            // the reciprocal divides exactly.
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[usize::from(self.model)][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
        } else if self.left != 0 {
            // At exactly 2^24 the lane neither reads nor decodes again; only a
            // lane that has delivered its symbols may end up there.
            self.x = x;
        } else {
            // The fragment ends; a byte read in this step does not reach the carried state.
            self.phase = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
        Ok(())
    }
}

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it. The window table gives the bucket of the window's first slot;
/// later buckets that start inside the window are stepped over.
#[inline]
fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let start = &t.start[usize::from(model)];
    let mut b = usize::from(t.bucket[usize::from(model)][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

/// Decodes `per` symbols per block on every lane into `records` (one record
/// of `widths.len() * per` symbols per block), taking input from `fetch`
/// (given the lane that takes the byte) in the order of the schedule: each
/// round the lanes step in order and take at most 8 bytes between them.
///
/// The reference schedule, one lane step at a time: [`decode_lanes`] runs
/// [`fast_lanes`], which must match it byte for byte (the tests compare
/// them); [`testing::stream`] uses this one to learn which lane takes each
/// byte.
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), Error> {
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle) = (0, 0u32, 0);
    // Where symbol `pos` of lane 0 goes; lane j's is `per * j` further on.
    let mut at = 0;
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t)?;
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES {
                // Past the end nothing arrives; in a valid stream only finished lanes ask there.
                if let Some(b) = fetch(j) {
                    lane.latch = Some(b);
                    taken += 1;
                }
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

/// Lanes a layout may have ([`fast_lanes`]' state arrays).
const LANES: usize = 16;

/// One bucket of a model, for [`fast_lanes`]: its first slot, its symbols'
/// frequency and ceil(2^32 / frequency). Bucket 0 (symbol 0, slots 1 ..
/// f[0] - 1) is stored as starting at slot 1 with frequency f[0] - 1 and
/// reciprocal 0, so the general step gives quotient 0 and offset slot - 1,
/// exactly the reference's special case. Unused buckets start at 65536.
#[derive(Clone, Copy)]
#[repr(C)]
struct FastBucket {
    start: u32,
    freq: u32,
    recip: u64,
}

/// A model for [`fast_lanes`]: the window table ([`Tables::bucket`]) and
/// the bucket entries side by side, 16 entries so an index masked to 4 bits
/// needs no bounds check (entries 9-15 start at 65536, past every slot).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct FastModel {
    window: [u8; 256],
    bucket: [FastBucket; 16],
}

fn fast_models(
    freq: &[[u32; BUCKETS]; MODELS],
    start: &[[u32; BUCKETS + 1]; MODELS],
    window: &[[u8; 256]; MODELS],
    recip: &[[u64; BUCKETS]; MODELS],
) -> Box<[FastModel; MODELS]> {
    let unused = FastBucket {
        start: 1 << 16,
        freq: 0,
        recip: 0,
    };
    let models: Vec<FastModel> = (0..MODELS)
        .map(|m| {
            let mut bucket = [unused; 16];
            for b in 0..BUCKETS {
                if start[m][b] >= 1 << 16 {
                    continue;
                }
                bucket[b] = if b == 0 {
                    FastBucket {
                        start: 1,
                        freq: freq[m][0].wrapping_sub(1),
                        recip: 0,
                    }
                } else {
                    FastBucket {
                        start: start[m][b],
                        freq: freq[m][b],
                        recip: recip[m][b],
                    }
                };
            }
            FastModel {
                window: window[m],
                bucket,
            }
        })
        .collect();
    match models.into_boxed_slice().try_into() {
        Ok(fast) => fast,
        Err(_) => unreachable!("one entry per model"),
    }
}

/// [`lanes`] with the input a slice: the AVX2 schedule ([`avx2`]) where the
/// processor has it, else [`scalar_lanes`]. Both match the reference byte
/// for byte (the tests compare all three).
fn fast_lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if per <= 2 && avx2::available() {
        return avx2::lanes(t, widths, per, blocks, src, records);
    }
    scalar_lanes(t, widths, per, blocks, src, records)
}

/// [`lanes`] with the input a slice, byte for byte the same schedule, its
/// rounds worked on bit masks of the lanes:
///
/// - A lane's step reads only its own state (the byte latched in an earlier
///   round), so the lanes not stalled step first, in any order.
/// - The reference then hands bytes out in lane order to the lanes that need
///   one and are not waiting, at most [`ROUND_BYTES`] a round: the first
///   eight set bits of `need & !waiting` (fewer at the end of the input).
///   A lane that needs a byte after the eighth was handed out is stalled
///   (its `before` count had reached eight), as is a waiting one.
/// - Lanes not stalled deliver their symbol.
///
/// The payload step selects with masks instead of branching on whether the
/// state takes the latched byte (about even odds per step), and the symbol
/// comes from one window lookup and one packed bucket entry
/// ([`FastModel`]).
fn scalar_lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let n = widths.len();
    assert!((1..=LANES).contains(&n), "1 to 16 lanes");
    let stride = n * per;
    if records.len() < blocks * stride {
        return Err(Error("records do not match the block count"));
    }
    let fast = &*t.fast;
    let mut x = [0u32; LANES];
    let mut left = [0u32; LANES];
    let mut latch = [0u8; LANES];
    let mut out_sym = [0u8; LANES];
    let mut phase = [0u8; LANES];
    let mut model = [0u8; LANES];
    let mut width = [0u8; LANES];
    width[..n].copy_from_slice(widths);
    let full: u32 = (1u32 << n) - 1;
    // Lane bit masks: a byte latched, wants a byte, a symbol not yet
    // delivered, did not step last round's end, the fragment's flags.
    let (mut has, mut need, mut out, mut stalled) = (0u32, full, 0u32, 0u32);
    let (mut reset, mut long) = (0u32, 0u32);
    let (mut pos, mut done, mut idle, mut at, mut next) = (0usize, 0u32, 0u32, 0usize, 0usize);
    while pos < blocks * per {
        let mut stepping = full & !stalled;
        while stepping != 0 {
            let j = stepping.trailing_zeros() as usize & (LANES - 1);
            stepping &= stepping - 1;
            let bit = 1u32 << j;
            if phase[j] == 3 {
                let mut xj = x[j];
                // Takes the latched byte while below 2^24 (branch-free).
                let take = u32::from(xj < LOW) & (has >> j);
                let mask = take.wrapping_neg();
                xj = (xj << 8 | u32::from(latch[j])) & mask | xj & !mask;
                let lj = left[j].wrapping_sub(take);
                left[j] = lj;
                has &= !(bit & mask);
                let needs = u32::from(lj != 0) & !(has >> j) & 1;
                need = need & !bit | needs << j;
                if xj > LOW {
                    let fm = &fast[usize::from(model[j]) & (MODELS - 1)];
                    let slot = xj & 0xffff;
                    let mut b = usize::from(fm.window[(slot >> 8) as usize]);
                    while fm.bucket[(b + 1) & 15].start <= slot {
                        b += 1;
                    }
                    let e = fm.bucket[b & 15];
                    let offset = slot.wrapping_sub(e.start);
                    let q = ((u64::from(offset) * e.recip) >> 32) as u32;
                    let sym = ((1u32 << (b & 15)) >> 1).wrapping_add(q);
                    let rem = offset.wrapping_sub(q.wrapping_mul(e.freq));
                    x[j] = (xj >> 16).wrapping_mul(e.freq).wrapping_add(rem);
                    out_sym[j] = sym as u8;
                    out |= bit;
                } else if lj != 0 {
                    x[j] = xj;
                } else {
                    // The fragment ends; a byte read in this step does not
                    // reach the carried state.
                    phase[j] = 0;
                    need = need & !bit | !has & bit;
                    if reset & bit != 0 {
                        x[j] = 0;
                    }
                }
            } else if has & bit != 0 {
                has &= !bit;
                need |= bit;
                let b = latch[j];
                match phase[j] {
                    0 => {
                        let group = width[j].wrapping_sub(b >> 6);
                        model[j] = group.wrapping_mul(16).wrapping_add(b & 15);
                        reset = reset & !bit | u32::from(b & 0x10 != 0) << j;
                        long = long & !bit | u32::from(b & 0x20 != 0) << j;
                        left[j] = 0;
                        phase[j] = 1;
                    }
                    1 if long & bit != 0 => {
                        left[j] = b.into();
                        phase[j] = 2;
                    }
                    1 => {
                        left[j] = u32::from(b) + 1;
                        phase[j] = 3;
                    }
                    _ => {
                        left[j] = (u32::from(b) << 8 | left[j]).wrapping_add(257);
                        phase[j] = 3;
                    }
                }
            }
        }
        let waiting = out & done;
        let mut want = need & !waiting;
        let budget = ROUND_BYTES.min(src.len() - next);
        let mut taken = 0;
        let mut last = 0;
        while want != 0 && taken < budget {
            let j = want.trailing_zeros() as usize & (LANES - 1);
            want &= want - 1;
            latch[j] = src[next];
            next += 1;
            has |= 1 << j;
            taken += 1;
            last = j;
        }
        // Lanes after the eighth byte saw the round's budget spent.
        let starved = if taken == ROUND_BYTES {
            need & !((2u32 << last) - 1)
        } else {
            0
        };
        stalled = waiting | starved;
        let delivering = out & !stalled;
        let mut d = delivering;
        while d != 0 {
            let j = d.trailing_zeros() as usize & (LANES - 1);
            d &= d - 1;
            records[at + j * per] = out_sym[j];
        }
        out &= !delivering;
        done |= delivering;
        let mut moved = delivering != 0;
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

// Blocks.

/// The record's endpoint and index references.
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Two 4-bit symbols, the first on the even bits.
fn interleave(a: u8, b: u8) -> u8 {
    SPREAD4[usize::from(a & 15)] | SPREAD4[usize::from(b & 15)] << 1
}

/// A value's bits k on bits 2k (4-bit values).
const SPREAD4: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut v = 0;
    while v < 16 {
        let mut k = 0;
        while k < 4 {
            t[v] |= ((v >> k & 1) << (2 * k)) as u8;
            k += 1;
        }
        v += 1;
    }
    t
};

/// A byte's bits k on bits 2k.
const SPREAD8: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut v = 0;
    while v < 256 {
        let mut k = 0;
        while k < 8 {
            t[v] |= ((v >> k & 1) << (2 * k)) as u16;
            k += 1;
        }
        v += 1;
    }
    t
};

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
fn pick<'a, T>(i: usize, r: usize, history: &'a [T], dictionary: &'a [T], zero: &'a T) -> &'a T {
    match r {
        0 => zero,
        r if r <= i => &history[(i - r) % HISTORY],
        r => &dictionary[r - i - 1],
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

/// Element widths of the plain formats' endpoints and indices.
struct Widths {
    ep: [u8; 8],
    ix: [u8; 32],
    paired: bool,
}

const fn widths(ep: [u8; 8], ix3: usize, ix2: usize, paired: bool) -> Widths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    Widths { ep, ix, paired }
}

const BC1: Widths = widths([5, 6, 5, 5, 6, 5, 0, 0], 0, 16, false);
const BC3: Widths = widths([5, 6, 5, 5, 6, 5, 8, 8], 16, 16, true);
const BC4: Widths = widths([8, 8, 0, 0, 0, 0, 0, 0], 16, 0, false);
const BC5: Widths = widths([8, 8, 8, 8, 0, 0, 0, 0], 32, 0, true);

fn plain<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[Plain],
    w: &Widths,
    residual: impl Fn(&[u8]) -> Plain,
    pack: fn(&Plain, &mut [u8]),
) -> Result<(), Error> {
    let mut history = vec![Plain::default(); HISTORY];
    let zero = Plain::default();
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, w.paired);
        let ep_ref = &pick(i, ep_ref, &history, dictionary, &zero).ep;
        let ix_ref = &pick(i, ix_ref, &history, dictionary, &zero).ix;
        let mut v = residual(s);
        for ((v, r), bits) in v.ep.iter_mut().zip(ep_ref).zip(w.ep) {
            *v = v.wrapping_add(*r) & ((1u16 << bits) - 1) as u8;
        }
        for ((v, r), bits) in v.ix.iter_mut().zip(ix_ref).zip(w.ix) {
            *v = v.wrapping_add(*r) & ((1u8 << bits) - 1);
        }
        history[i % HISTORY] = v;
        pack(&v, block);
    }
    Ok(())
}

/// 2-bit index residuals: one symbol per 2x2 quad.
fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, p) in [0, 1, 4, 5].into_iter().enumerate() {
            ix[base + p] = v >> (2 * k) & 3;
        }
    }
}

/// 3-bit index residuals: one symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = v >> 4 & 7;
    }
}

fn bc1_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for (k, bits) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
        v.ep[k] = zz(s[2 + k], bits);
    }
    quads(&t.rank1, &s[8..12], &mut v.ix);
    v
}

fn bc3_residual(t: &Tables, s: &[u8]) -> Plain {
    // Colour lanes carry each channel's two endpoints together.
    let mut v = Plain {
        ep: [
            zz(s[14], 5),
            zz(s[16], 6),
            zz(s[18], 5),
            zz(s[15], 5),
            zz(s[17], 6),
            zz(s[19], 5),
            zz(s[4], 8),
            zz(s[5], 8),
        ],
        ..Default::default()
    };
    pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
    quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
    v
}

fn bc4_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    v.ep[..2].copy_from_slice(&[zz(s[2], 8), zz(s[3], 8)]);
    pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
    v
}

fn bc5_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for k in 0..4 {
        v.ep[k] = zz(s[4 + k], 8);
    }
    pairs(&t.rank5, &s[8..24], &mut v.ix);
    v
}

/// Indices along the endpoint line -> BC1 and BC4 codes.
const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let bits = (0..16).fold(0, |acc, p| {
        acc | BC1_CODE[usize::from(ix[p] & 3)] << (2 * p)
    });
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

/// BC4 half: endpoints are kept 128 below their stored value.
fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let bits = (0..16).fold(0u64, |acc, p| {
        acc | BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p)
    });
    let v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

fn bc1_pack(v: &Plain, out: &mut [u8]) {
    bc1_color(&v.ep, &v.ix, out);
}

fn bc3_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut out[..8]);
    bc1_color(&v.ep, &v.ix[16..], &mut out[8..]);
}

fn bc4_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix, out);
}

fn bc5_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut out[..8]);
    bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut out[8..]);
}

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let [even, odd] = NIBBLES[usize::from(b)];
    if odd_first { [odd, even] } else { [even, odd] }
}

/// [`nibbles`] of every byte, even bits first.
const NIBBLES: [[i16; 2]; 256] = {
    const fn half(v: usize) -> usize {
        (v & 1) | (v >> 1 & 2) | (v >> 2 & 4) | (v >> 3 & 8)
    }
    const fn z(u: usize) -> i16 {
        (u >> 1) as i16 ^ -((u & 1) as i16)
    }
    let mut t = [[0i16; 2]; 256];
    let mut b = 0;
    while b < 256 {
        t[b] = [z(half(b)), z(half(b >> 1))];
        b += 1;
    }
    t
};

/// Index residual plus reference, both left-aligned to 16 bits at their own
/// widths, back to `bits` bits (signed): for one set, `bits` 1-16, the
/// shifts worked out once. A reference of 0 or over 16 bits counts 0.
fn index_adder(bits: u8, ref_bits: u8) -> impl Fn(i16, i16) -> i16 {
    debug_assert!((1..=16).contains(&bits));
    let sh = 16 - u32::from(bits);
    let (ref_sh, ref_mask) = if ref_bits == 0 || ref_bits > 16 {
        (0, 0)
    } else {
        (16 - u32::from(ref_bits), 0xffff)
    };
    move |cur, refv| {
        let sum = ((cur as u16) << sh).wrapping_add(((refv as u16) << ref_sh) & ref_mask);
        (sum as i16) >> sh
    }
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            // The low `n` bits (all of them from 64 on), masked in 64 bits.
            let low = if n >= 64 {
                value
            } else {
                value & ((1u64 << n) - 1)
            };
            self.v |= u128::from(low) << self.at;
        }
        self.at += n;
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Whether a rotated block of a mode with p-bits keeps its p-bit
/// (`VICTORY_BC7_PBIT`, on by default; `=0`: as before). Before, such a
/// block's precisions got no p-bit, but the packing still dropped a bit of
/// stored channel 0 for it, so the block was written two bits short (mode 6,
/// rotation 1: 126 bits) and every later field moved: whole 4x4 blocks of
/// wrong colour and alpha (run 351's shirt; fixed in run 357). The p-bit
/// stays with red through the rotation, as in an unrotated block: in the
/// stored channel red moves to (3 for rotation 1, else 0).
/// (In this title's BCPack data the rotation (ctrl bits 4:3) is real in
/// every mode, not only in BC7 modes 4 and 5: reading it only there, as
/// upstream pull request #3111 does, made run 351's shirt worse.)
fn pbit_fix() -> bool {
    #[cfg(test)]
    if PBIT_FIX_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BC7_PBIT").is_none_or(|v| v != "0"))
}

#[cfg(test)]
static PBIT_FIX_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The stored channel whose lowest bit is the p-bit, for the precisions
/// ([`bc7_precision`]): `None` where the block's precisions carry none.
fn pbit_slot(ctrl: u16) -> Option<usize> {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    if !pbits(mode) {
        None
    } else if rot == 0 {
        Some(0)
    } else if pbit_fix() {
        Some(if rot == 1 { 3 } else { 0 })
    } else {
        None
    }
}

/// The stored channel the packing takes the p-bit from ([`bc7_pack`]): as
/// [`pbit_slot`] with the fix, channel 0 for every mode with p-bits before.
fn pbit_slot_packed(ctrl: u16) -> Option<usize> {
    if pbit_fix() {
        pbit_slot(ctrl)
    } else {
        pbits(ctrl & 7).then_some(0)
    }
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    }
    if let Some(slot) = pbit_slot(ctrl) {
        p[slot] += 1;
    }
    p
}

fn bc7<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    t: &Tables,
) -> Result<(), Error> {
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let r = &pick(i, ep_ref, &history, &t.bc7, &zero).0;
        let mut ep = Bc7Ep {
            ctrl,
            ..Default::default()
        };
        // Rows the reference lacks build on its first row.
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 {
                continue;
            }
            let mask = 0xffffu16 << (16 - p);
            for (row, st) in stored.iter().enumerate().take(subsets) {
                let v = st[c];
                let residual =
                    (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(residual);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ix_ref, &history, &t.bc7, &zero).1;
        let mut ix = Bc7Ix {
            bits,
            ..Default::default()
        };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
            let add = index_adder(bits[set], rx.bits[set]);
            for (k, o) in offsets.into_iter().enumerate() {
                for (b, &byte) in s[o..o + 2].iter().enumerate() {
                    let pair = nibbles(byte, k < 3);
                    for (h, &v) in pair.iter().enumerate() {
                        let p = 4 * k + 2 * b + h;
                        ix.ix[set][p] = add(v, rx.ix[set][p]);
                    }
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        bc7_pack(&ep, &ix, prec, block);
    }
    Ok(())
}

fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) -> u32 {
    let ctrl = ep.ctrl;
    let pslot = pbit_slot_packed(ctrl);
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & 63);
    let rot = usize::from(ctrl >> 3 & 3);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(Some(ch) == pslot);
        // A channel's fields: at most 6 of at most 8 bits, written at once.
        let n = u32::from(p) - drop;
        let (mut acc, mut at) = (0u64, 0u32);
        for e in 0..ends {
            acc |= (field(e / 2, 2 * ch + e % 2, p) >> drop & ((1u64 << n) - 1)) << at;
            at += n;
        }
        w.put(acc, at);
    }
    // (Without the p-bit's stored channel, as before the fix: channel 0.)
    let ps = pslot.unwrap_or(0);
    let count = match mode {
        1 => subsets,
        m if pbits(m) => ends,
        _ => 0,
    };
    // Mode 1 shares a p-bit per subset (endpoint 0's); the others have one
    // per endpoint.
    let (mut acc, mut at) = (0u64, 0u32);
    for e in 0..count {
        let (row, col) = if mode == 1 {
            (e, 2 * ps)
        } else {
            (e / 2, 2 * ps + e % 2)
        };
        acc |= (field(row, col, prec[ps]) & 1) << at;
        at += 1;
    }
    w.put(acc, at);
    // Pixel 0 and each further subset's anchor lose their top bit.
    let anchors: u32 = match subsets {
        2 => 1 | 1 << ANCHOR2[part],
        3 => 1 | 1 << ANCHOR3A[part] | 1 << ANCHOR3B[part],
        _ => 1,
    };
    // A set's 16 indices (at most 4 bits, one fewer at the anchors: 63
    // bits) gathered in 64 bits, then written at once.
    let mut indices = |set: usize| {
        let bits = u32::from(ix.bits[set]);
        let (mut acc, mut at) = (0u64, 0u32);
        for (p, &v) in ix.ix[set].iter().enumerate() {
            let n = bits - (anchors >> p & 1);
            acc |= (u64::from(v as u16) & ((1u64 << n) - 1)) << at;
            at += n;
        }
        w.put(acc, at);
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
    w.at
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn bc6<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6Ep, Bc6Ix)],
) -> Result<(), Error> {
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    let zero = (
        Bc6Ep::default(),
        Bc6Ix {
            mode: 11,
            ..Default::default()
        },
    );
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| SPREAD8[usize::from(a)] | SPREAD8[usize::from(b)] << 1;
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r = &pick(i, ep_ref, &history, dictionary, &zero).0;
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let mask = |sh: u32| 0xffffu16 << sh;
        for ((e, &r), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
            *e = r.wrapping_add(res << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                ep.e[k + 1][c] =
                    r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, &history, dictionary, &zero).1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix {
            mode,
            ..Default::default()
        };
        let add = index_adder(bits, bc6_index_bits(rx.mode));
        for k in 0..8 {
            for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                let p = 2 * k + h;
                ix.ix[p] = add(v, rx.ix[p]);
            }
        }
        history[i % HISTORY] = (ep, ix);
        // Fields: the working value has its top bit flipped.
        let field = |k: usize, c: usize| {
            let sh = if k == 0 { shift[0] } else { shift[1 + c] };
            u64::from((ep.e[k][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put(part.into(), 5);
            } else {
                w.put(
                    field(run.ep.into(), run.ch.into()) >> run.first,
                    run.len.into(),
                );
            }
        }
        let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
        // 16 indices of 3 or 4 bits, one fewer at the anchors: at most 63
        // bits, gathered in 64 and written at once.
        let (mut acc, mut at) = (0u64, 0u32);
        for (p, &v) in ix.ix.iter().enumerate() {
            let short = p == 0 || p == usize::from(anchor);
            let v = (v as u16).wrapping_add(1 << (bits - 1));
            let n = u32::from(bits) - u32::from(short);
            acc |= (u64::from(v) & ((1u64 << n) - 1)) << at;
            at += n;
        }
        w.put(acc, at);
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

/// What a GPU unpacker ([`unpack_records`] on the card, `victory-vk`'s
/// `bcpack_gpu`) reads of the tables and the format's constants: views,
/// not copies, so the card cannot drift from this file.
#[doc(hidden)]
pub mod gpu {
    use super::*;

    pub const ANCHOR2: [u8; 64] = super::ANCHOR2;
    pub const ANCHOR3A: [u8; 64] = super::ANCHOR3A;
    pub const ANCHOR3B: [u8; 64] = super::ANCHOR3B;
    pub const BC7_BITS: [[u8; 4]; 8] = super::BC7_BITS;
    pub const BC7_INDEX: [[u8; 2]; 8] = super::BC7_INDEX;
    pub const BC6_BITS: [[u8; 4]; 15] = super::BC6_BITS;
    pub const BC6_CODE: [(u64, u32); 15] = super::BC6_CODE;
    pub const BC1_CODE: [u32; 4] = super::BC1_CODE;
    pub const BC4_CODE: [u64; 8] = super::BC4_CODE;
    /// Blocks of history a reference reaches; dictionary entries.
    pub const HISTORY: usize = super::HISTORY;
    pub const DICTIONARY: usize = super::DICTIONARY;

    /// BC6H mode `mode`'s header runs after the mode bits: (channel, 3 for
    /// the partition; endpoint; first bit; length).
    pub fn bc6_layout(mode: usize) -> impl Iterator<Item = (u8, u8, u8, u8)> {
        BC6_LAYOUT[mode]
            .iter()
            .map(|r| (r.ch, r.ep, r.first, r.len))
    }

    /// Whether rotated BC7 blocks keep their p-bit (`VICTORY_BC7_PBIT`).
    pub fn bc7_pbit_fix() -> bool {
        pbit_fix()
    }

    /// BC1, BC3-alpha, BC3-colour, BC4 and BC5 index ranks.
    pub fn ranks(t: &Tables) -> [&[u8]; 5] {
        [&t.rank1, &t.rank3a, &t.rank3c, &t.rank4, &t.rank5]
    }

    pub fn ctrl7(t: &Tables) -> &[u16; 512] {
        &t.ctrl7
    }

    /// BC1, BC3, BC4 or BC5's dictionary: endpoints and indices per entry.
    pub fn plain_dictionary(t: &Tables, bc: u8) -> impl Iterator<Item = ([u8; 8], [u8; 32])> + '_ {
        let d: &[Plain] = match bc {
            1 => &t.bc1,
            3 => &t.bc3,
            4 => &t.bc4,
            _ => &t.bc5,
        };
        d.iter().map(|p| (p.ep, p.ix))
    }

    /// BC6H's dictionary: endpoints, index mode, indices per entry.
    pub fn bc6_dictionary(t: &Tables) -> impl Iterator<Item = ([[u16; 3]; 4], u8, [i16; 16])> + '_ {
        t.bc6.iter().map(|(e, i)| (e.e, i.mode, i.ix))
    }

    /// BC7's dictionary: control word, endpoint rows, index bits, indices.
    #[allow(clippy::type_complexity)]
    pub fn bc7_dictionary(
        t: &Tables,
    ) -> impl Iterator<Item = (u16, [[u16; 8]; 3], [u8; 2], [[i16; 16]; 2])> + '_ {
        t.bc7.iter().map(|(e, i)| (e.ctrl, e.rows, i.bits, i.ix))
    }
}

/// Synthetic streams for tests here and in other crates (the GPU decoder's
/// byte-for-byte checks): tables with uniform models, and an encoder for
/// them. No game data.
#[doc(hidden)]
pub mod testing {
    use super::*;

    /// Tables we made: uniform models, identity ranks, a BC7 code per mode,
    /// empty dictionaries.
    pub fn tables() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..MODELS {
            let g = m / 16;
            for b in 0..BUCKETS {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0x77)); // rank1 (unused by the tests beyond 2-bit fields)
        t.extend(0..64u8); // rank3a
        t.extend(0..=255u8); // rank3c
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4)); // rank4: low 3 bits, next 3 bits
        t.extend(0..64u8); // rank5
        for code in 0..512u16 {
            // Code c: mode 6 (one subset), the only one the tests use.
            let ctrl: u16 = if code == 0 { 0x46 } else { 0 };
            t.extend_from_slice(&ctrl.to_le_bytes());
        }
        t.resize(TABLES_SIZE, 0);
        t
    }

    /// A lane's symbols as one fragment: uniform model, rANS from 2^24, no
    /// reset, so the lane keeps 2^24 when it ends.
    pub fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (f - 1, 1)
            } else {
                (f, u32::from(s) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![0];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// Interleaves per-lane fragments the way the decoder takes bytes. A lane
    /// that has finished still asks: a filler fragment (two payload bytes)
    /// brings its state to 2^24 with a byte latched, which parks it for good.
    pub fn stream(t: &Tables, widths: &[u8], per: usize, records: &[Vec<u8>]) -> Vec<u8> {
        let lanes: Vec<Vec<u8>> = (0..widths.len())
            .map(|j| {
                let syms: Vec<u8> = records
                    .iter()
                    .flat_map(|r| r[j * per..j * per + per].to_vec())
                    .collect();
                fragment(widths[j], &syms)
            })
            .collect();
        interleave(t, widths, per, records, lanes)
    }

    /// Model `model`'s frequency and first slot of symbol `sym` (frequency
    /// 0: the model cannot code it).
    fn model_symbol(t: &Tables, model: u8, sym: u8) -> (u32, u32) {
        let m = usize::from(model);
        if sym == 0 {
            (t.freq[m][0] - 1, 1)
        } else {
            let k = (8 - sym.leading_zeros()) as usize;
            if k >= BUCKETS || t.start[m][k] >= 1 << 16 {
                return (0, 0);
            }
            let f = t.freq[m][k];
            (f, t.start[m][k] + (u32::from(sym) - (1 << (k - 1))) * f)
        }
    }

    /// The symbol model `model` gives slot `slot` (1 to 65535).
    fn model_slot(t: &Tables, model: u8, slot: u32) -> u8 {
        let m = usize::from(model);
        let b = t.start[m][1..BUCKETS]
            .iter()
            .filter(|&&s| s <= slot)
            .count();
        match b {
            0 => 0,
            _ => ((1u32 << (b - 1)) + (slot - t.start[m][b]) / t.freq[m][b]) as u8,
        }
    }

    /// A lane's symbols as one fragment under any model of `t` (one of the
    /// four groups a lane of `width` reaches): rANS from 2^24, which a
    /// fragment without `reset` keeps when it ends; with `reset` the lane
    /// starts the next fragment from 0.
    pub fn model_fragment(
        t: &Tables,
        width: u8,
        model: u8,
        reset: bool,
        symbols: &[u8],
    ) -> Vec<u8> {
        let group = model / 16;
        assert!(
            group <= width && width - group <= 3,
            "model {model} on a lane of width {width}"
        );
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = model_symbol(t, model, s);
            assert!(freq > 0, "model {model} cannot code {s}");
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![(width - group) << 6 | (model & 15) | if reset { 0x10 } else { 0 }];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            assert!(n <= 0xffff, "a fragment holds at most 65792 bytes");
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// Interleaves each lane's fragments (`lanes`, the last of each without
    /// a reset) as the decoder takes bytes, checking that the reference
    /// schedule decodes `records` from the result.
    pub fn interleave(
        t: &Tables,
        widths: &[u8],
        per: usize,
        records: &[Vec<u8>],
        lanes_bytes: Vec<Vec<u8>>,
    ) -> Vec<u8> {
        let stride = widths.len() * per;
        let mut queues: Vec<std::collections::VecDeque<u8>> = lanes_bytes
            .into_iter()
            .map(|mut bytes| {
                bytes.extend([0, 1, 0, 0]);
                bytes.into()
            })
            .collect();
        let mut out = Vec::new();
        let mut check = vec![0; records.len() * stride];
        let fetch = |j: usize| {
            let b = queues[j]
                .pop_front()
                .expect("a parked lane asked for input");
            out.push(b);
            Some(b)
        };
        lanes(t, widths, per, records.len(), fetch, &mut check).unwrap();
        assert_eq!(check, records.concat());
        out
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A stream of BC number `bc` coded with `t`'s own models (the shipped
    /// tables: what the title's data looks like to the entropy stage), and
    /// its records. Each lane is a run of fragments of 1 to 3000 symbols
    /// under a model picked at random from the four groups its width
    /// reaches; symbols are drawn with the model's own frequencies, so the
    /// stream is about as dense as the title's. The fields the block stage
    /// checks hold valid values (a BC7 control code the tables define, a
    /// BC6H mode 1-14), so [`decode`] succeeds. `seed` nonzero.
    pub fn model_stream(t: &Tables, bc: u8, blocks: usize, seed: u64) -> (Vec<u8>, Vec<Vec<u8>>) {
        let layout = Layout::of(bc).expect("a BCPack format");
        let (widths, per) = (layout.widths, layout.per);
        let n = widths.len();
        let mut rng = Rng(seed);
        // Per lane: fragments of (model, symbol count).
        let plan: Vec<Vec<(u8, usize)>> = widths
            .iter()
            .enumerate()
            .map(|(j, &w)| {
                let mut frags = Vec::new();
                let mut left = blocks * per;
                while left > 0 {
                    let count = (1 + rng.below(3000) as usize).min(left);
                    // The lane BC6H and BC7 keep their mode and control code
                    // on: the full alphabet.
                    let low = if (bc == 6 || bc == 7) && j == n - 1 {
                        0
                    } else {
                        rng.below(4) as u8
                    };
                    let group = w - low.min(w);
                    frags.push((group * 16 + rng.below(16) as u8, count));
                    left -= count;
                }
                frags
            })
            .collect();
        let mut syms: Vec<Vec<u8>> = Vec::new();
        for frags in &plan {
            let mut lane = Vec::with_capacity(blocks * per);
            for &(m, count) in frags {
                for _ in 0..count {
                    lane.push(loop {
                        let s = model_slot(t, m, 1 + rng.below(0xffff) as u32);
                        if model_symbol(t, m, s).0 > 0 {
                            break s;
                        }
                    });
                }
            }
            syms.push(lane);
        }
        // Valid mode fields on the last lane: its symbols 0 and 1 of a block
        // are record bytes 30 and 31.
        let model_at = |frags: &[(u8, usize)], k: usize| {
            let mut k = k;
            frags
                .iter()
                .find(|&&(_, c)| {
                    let here = k < c;
                    if !here {
                        k -= c;
                    }
                    here
                })
                .map_or(0, |&(m, _)| m)
        };
        if bc == 6 || bc == 7 {
            let codes: Vec<u16> = (0..512u16)
                .filter(|&c| bc == 6 || t.ctrl7[usize::from(c)] != 0)
                .collect();
            for i in 0..blocks {
                let (m0, m1) = (
                    model_at(&plan[n - 1], 2 * i),
                    model_at(&plan[n - 1], 2 * i + 1),
                );
                loop {
                    let (a, b) = if bc == 6 {
                        (rng.below(14) as u8, rng.below(32) as u8)
                    } else {
                        let c = codes[rng.below(codes.len() as u64) as usize];
                        ((c & 31) as u8, (c >> 5) as u8)
                    };
                    if model_symbol(t, m0, a).0 > 0 && model_symbol(t, m1, b).0 > 0 {
                        syms[n - 1][2 * i] = a;
                        syms[n - 1][2 * i + 1] = b;
                        break;
                    }
                }
            }
        }
        let lanes_bytes: Vec<Vec<u8>> = (0..n)
            .map(|j| {
                let mut at = 0;
                let last = plan[j].len() - 1;
                plan[j]
                    .iter()
                    .enumerate()
                    .flat_map(|(k, &(m, count))| {
                        let f =
                            model_fragment(t, widths[j], m, k != last, &syms[j][at..at + count]);
                        at += count;
                        f
                    })
                    .collect()
            })
            .collect();
        let records: Vec<Vec<u8>> = (0..blocks)
            .map(|i| {
                (0..n)
                    .flat_map(|j| syms[j][i * per..i * per + per].to_vec())
                    .collect()
            })
            .collect();
        let src = interleave(t, widths, per, &records, lanes_bytes);
        (src, records)
    }

    /// Pseudo-random records that fit each lane's alphabet; BC7 keeps control
    /// code 0 (mode 6), the only one the synthetic tables define. `seed`
    /// nonzero.
    pub fn random_records_seeded(
        widths: &[u8],
        per: usize,
        blocks: usize,
        bc7: bool,
        mut seed: u64,
    ) -> Vec<Vec<u8>> {
        (0..blocks)
            .map(|_| {
                let mut r: Vec<u8> = (0..widths.len() * per)
                    .map(|k| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let alphabet = 1u32 << (widths[k / per] + 1);
                        (seed as u32 % alphabet) as u8
                    })
                    .collect();
                if bc7 {
                    r[30] = 0;
                    r[31] = 0;
                }
                r
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_shipped_tables_parse() {
        assert!(super::Tables::builtin().is_ok());
    }

    use super::testing::*;
    use super::*;

    const BC4_LANES: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];

    fn zigzag(v: i32) -> u8 {
        if v >= 0 {
            (2 * v) as u8
        } else {
            (-2 * v - 1) as u8
        }
    }

    #[test]
    fn bc4_blocks_with_and_without_references() {
        let t = Tables::parse(&tables()).unwrap();
        // Block 0: endpoints 10, -3 (+128 stored), indices p -> p & 7.
        let mut b0 = vec![0, 0, zigzag(10), zigzag(-3)];
        b0.extend((0..8).map(|k| ((2 * k) & 7) | ((2 * k + 1) & 7) << 3));
        // Block 1 refers to block 0 for both: residual endpoints +1, +1; indices +1.
        let mut b1 = vec![0, 1, zigzag(1), zigzag(1)];
        b1.extend((0..8).map(|_| 1 | 1 << 3));
        let src = stream(&t, &BC4_LANES, 1, &[b0, b1]);
        let mut dst = [0u8; 16];
        decode(4, &src, &mut dst, &t).unwrap();
        let block = |e0: u8, e1: u8, ix: &dyn Fn(usize) -> usize| {
            let bits = (0..16).fold(0u64, |a, p| a | BC4_CODE[ix(p)] << (16 + 3 * p));
            (u64::from(e0) | u64::from(e1) << 8 | bits).to_le_bytes()
        };
        assert_eq!(dst[..8], block(138, 125, &|p| p & 7));
        assert_eq!(dst[8..], block(139, 126, &|p| (p + 1) & 7));
    }

    #[test]
    fn lanes_take_bytes_in_schedule_order_and_long_fragments() {
        let t = Tables::parse(&tables()).unwrap();
        // Many blocks: long fragments (over 256 payload bytes) on the wide lanes.
        let records: Vec<Vec<u8>> = (0..400u32)
            .map(|i| {
                let mut r = vec![0, 0, (i * 7) as u8, (i * 13) as u8];
                r.extend((0..8).map(|k| ((i + k) * 5 % 64) as u8));
                r
            })
            .collect();
        let src = stream(&t, &BC4_LANES, 1, &records);
        let mut got = vec![0u8; records.len() * 12];
        let mut next = src.iter().copied();
        lanes(&t, &BC4_LANES, 1, records.len(), |_| next.next(), &mut got).unwrap();
        assert_eq!(got, records.concat());
    }

    #[test]
    fn bc7_mode6_block() {
        let t = Tables::parse(&tables()).unwrap();
        // Control code 0 -> mode 6; endpoints R 8 bits (p-bit low), G B A 7 bits.
        let mut s = vec![0u8; 32];
        s[4] = zigzag(0x55); // R0 = 0x55: field 0x2a, p-bit 1
        s[5] = zigzag(-1); // R1 = 0xff (8 bits)
        s[6] = zigzag(3);
        s[10] = zigzag(0x7f >> 1);
        let src = stream(
            &t,
            &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
            2,
            &[s],
        );
        let mut dst = [0u8; 16];
        decode(7, &src, &mut dst, &t).unwrap();
        let mut w = Bits::default();
        w.put(1 << 6, 7);
        for (v, n) in [
            (0x2a, 7),
            (0x7f, 7),
            (3, 7),
            (0, 7),
            (0, 7),
            (0, 7),
            (0x3f, 7),
            (0, 7),
        ] {
            w.put(v, n);
        }
        w.put(1, 1);
        w.put(1, 1);
        assert_eq!(dst, w.v.to_le_bytes());
    }

    /// Every BC7 block is 128 bits, whatever its mode and rotation: with
    /// `VICTORY_BC7_PBIT` (on), a rotated block of a mode with p-bits keeps
    /// its p-bit; before, mode 6 with a rotation was packed two bits short.
    #[test]
    fn every_bc7_block_packs_to_128_bits() {
        let subsets = [3u16, 2, 3, 2, 1, 1, 1, 2];
        let pack = |ctrl: u16| {
            let mode = usize::from(ctrl & 7);
            let ep = Bc7Ep {
                ctrl,
                ..Default::default()
            };
            let ix = Bc7Ix {
                bits: BC7_INDEX[mode],
                ..Default::default()
            };
            let mut out = [0u8; 16];
            bc7_pack(&ep, &ix, bc7_precision(ctrl), &mut out)
        };
        PBIT_FIX_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        for mode in 0..8u16 {
            for rot in 0..4u16 {
                let ctrl = subsets[usize::from(mode)] << 6 | rot << 3 | mode;
                assert_eq!(pack(ctrl), 128, "mode {mode} rotation {rot}");
            }
        }
    }

    #[test]
    fn malformed_input_is_an_error() {
        let t = Tables::parse(&tables()).unwrap();
        let records: Vec<Vec<u8>> = (0..64u8)
            .map(|i| vec![0, 0, i, i, 1, 2, 3, 4, 5, 6, 7, 8])
            .collect();
        let src = stream(&t, &BC4_LANES, 1, &records);
        let mut dst = vec![0u8; 64 * 8];
        decode(4, &src, &mut dst, &t).unwrap();
        // Truncated.
        assert!(decode(4, &src[..src.len() / 2], &mut dst, &t).is_err());
        // Headers promising more payload than the stream holds. (Other corrupt
        // headers decode to garbage: the format has no redundancy.)
        let headers = [[0x30; 8], [0xff; 8]].concat();
        assert!(decode(4, &headers, &mut dst[..8], &t).is_err());
        assert!(decode(4, &[], &mut dst, &t).is_err());
        // Destination not a whole number of blocks, empty, more blocks than coded.
        assert!(decode(4, &src, &mut dst[..12], &t).is_err());
        assert!(decode(4, &src, &mut [], &t).is_err());
        assert!(decode(4, &src, &mut vec![0u8; 65 * 8], &t).is_err());
        // Unsupported formats, bad tables.
        assert!(decode(2, &src, &mut dst, &t).is_err());
        assert!(Tables::parse(&[0; 16]).is_err());
        let mut no_tiling = tables();
        no_tiling[0] = 1;
        assert!(Tables::parse(&no_tiling).is_err());
    }

    #[test]
    fn noise_never_panics() {
        let t = Tables::parse(&tables()).unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for round in 0..300 {
            let len = round * 7 % 900;
            let src: Vec<u8> = (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            for bc in [1, 3, 4, 5, 6, 7] {
                let mut dst = vec![0u8; 16 * (1 + round % 40)];
                let _ = decode(bc, &src, &mut dst, &t);
            }
        }
    }

    /// The window table finds the bucket a scan of the starts finds, for
    /// every slot of every model, in the shipped tables and in ours (whose
    /// buckets are wide) and in tables whose buckets are one slot wide.
    #[test]
    fn bucket_lookup_matches_a_scan_of_the_starts() {
        let mut narrow = tables();
        for m in 0..MODELS {
            // Buckets 1.. of one slot each where they fit; bucket 0 takes the rest.
            let used = m / 16 + 2;
            let rest = (1u32 << 16) - (1..used).map(|b| 1u32 << (b - 1)).sum::<u32>();
            for b in 0..used {
                let f = if b == 0 { rest } else { 1 };
                narrow[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&(f as u16).to_le_bytes());
            }
        }
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
            Tables::parse(&narrow).unwrap(),
        ] {
            for model in 0..MODELS as u8 {
                let start = &t.start[usize::from(model)];
                for slot in 0..1u32 << 16 {
                    let scan = start[1..].iter().filter(|&&s| s <= slot).count();
                    assert_eq!(
                        bucket_of(&t, model, slot),
                        scan,
                        "model {model} slot {slot}"
                    );
                }
            }
        }
    }

    /// One rANS decode as first written: scan for the bucket, divide for the
    /// symbol, rebuild its frequency and start from the symbol.
    fn reference_decode(t: &Tables, model: u8, x: u32) -> (u8, u32) {
        let (freq, start) = (&t.freq[usize::from(model)], &t.start[usize::from(model)]);
        let slot = x & 0xffff;
        let b = start[1..BUCKETS].iter().filter(|&&s| s <= slot).count();
        let sym = match b {
            0 => 0,
            1 => 1,
            _ => (1u32 << (b - 1)) + (slot - start[b]) / freq[b],
        } as u8;
        let (f, c) = if sym == 0 {
            (freq[0] - 1, 1)
        } else {
            let k = (8 - sym.leading_zeros()) as usize;
            let f = freq[k];
            (
                f,
                ((u32::from(sym) - (1 << (k - 1))) * f + start[k]) & 0xffff,
            )
        };
        (
            sym,
            (x >> 16).wrapping_mul(f).wrapping_sub(c).wrapping_add(slot),
        )
    }

    /// A payload step decodes the symbol and state the first version did, for
    /// every model and slot of the shipped tables and ours, at assorted states.
    #[test]
    fn payload_step_matches_the_reference_decode() {
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
        ] {
            for model in 0..MODELS as u8 {
                for high in [0x100u32, 0x1234, 0xffff] {
                    for slot in 0..1u32 << 16 {
                        let x = high << 16 | slot;
                        if x <= LOW {
                            continue;
                        }
                        let mut lane = Lane {
                            phase: 3,
                            model,
                            x,
                            left: 1,
                            ..Default::default()
                        };
                        lane.step(&t).unwrap();
                        let (sym, next) = reference_decode(&t, model, x);
                        assert_eq!(
                            (lane.out, lane.x),
                            (Some(sym), next),
                            "model {model} x {x:#x}"
                        );
                    }
                }
            }
        }
    }

    /// Pseudo-random records that fit each lane's alphabet; BC7 keeps control
    /// code 0 (mode 6), the only one the synthetic tables define.
    fn random_records(widths: &[u8], per: usize, blocks: usize, bc7: bool) -> Vec<Vec<u8>> {
        random_records_seeded(widths, per, blocks, bc7, 0x9e37_79b9_7f4a_7c15)
    }

    /// The fast paths decode exactly what one lane step at a time does, on
    /// every format's lane layout, with short and long fragments.
    #[test]
    fn every_layout_round_trips_through_the_lanes() {
        let t = Tables::parse(&tables()).unwrap();
        let layouts: [(&[u8], usize); 6] = [
            (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            (&BC4_LANES, 1),
            (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        ];
        for (widths, per) in layouts {
            for blocks in [1, 2, 17, 300, 1000] {
                let records = random_records(widths, per, blocks, false);
                let src = stream(&t, widths, per, &records);
                let mut got = vec![0u8; records.concat().len()];
                let mut next = src.iter().copied();
                lanes(&t, widths, per, blocks, |_| next.next(), &mut got).unwrap();
                assert_eq!(got, records.concat(), "{widths:?} x{per}, {blocks} blocks");
            }
        }
    }

    /// The reference schedule ([`lanes`]) over a slice, as `decode_lanes`
    /// ran before [`fast_lanes`].
    fn reference_lanes(
        t: &Tables,
        layout: &Layout,
        src: &[u8],
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        let mut next = src.iter().copied();
        lanes(
            t,
            layout.widths,
            layout.per,
            blocks,
            |_| next.next(),
            records,
        )
    }

    /// The fast schedules (scalar, and AVX2 where the processor has it), as
    /// [`decode_lanes`] runs them.
    fn fast_variants() -> Vec<(&'static str, FastFn)> {
        let mut v: Vec<(&'static str, FastFn)> = vec![("scalar", scalar_lanes)];
        #[cfg(target_arch = "x86_64")]
        if avx2::available() {
            v.push(("avx2", avx2::lanes));
        }
        v
    }

    type FastFn = fn(&Tables, &[u8], usize, usize, &[u8], &mut [u8]) -> Result<(), Error>;

    /// Every schedule on one input: the same result and every record byte
    /// the same (also what an error leaves behind).
    fn same_lanes(t: &Tables, bc: u8, src: &[u8], blocks: usize) -> Result<(), Error> {
        let layout = Layout::of(bc).unwrap();
        let mut want = vec![0xa5u8; blocks * layout.stride()];
        let r = reference_lanes(t, &layout, src, blocks, &mut want);
        for (name, f) in fast_variants() {
            let mut got = vec![0xa5u8; want.len()];
            let res = f(t, layout.widths, layout.per, blocks, src, &mut got);
            assert_eq!(
                r,
                res,
                "{name}: BC{bc}, {blocks} blocks, {} bytes",
                src.len()
            );
            assert!(
                want == got,
                "{name}: BC{bc}, {blocks} blocks, {} bytes: records differ",
                src.len()
            );
        }
        let mut got = vec![0xa5u8; want.len()];
        assert_eq!(r, decode_lanes(&layout, src, blocks, &mut got, t));
        assert!(want == got);
        r
    }

    /// The fast schedule decodes the title's models' streams (the shipped
    /// tables, every format, short and long fragments, resets between them)
    /// to the coded records, as the reference does; and agrees with it byte
    /// for byte on the same streams cut short or with bytes changed.
    #[test]
    fn fast_lanes_match_the_reference_on_the_title_models() {
        let t = Tables::builtin().unwrap();
        let mut seed = 0x51ed_270b_27b5_a3c1u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for bc in [1, 3, 4, 5, 6, 7] {
            for blocks in [1, 2, 3, 33, 700, 4000] {
                let (src, records) = model_stream(&t, bc, blocks, rand() | 1);
                assert_eq!(same_lanes(&t, bc, &src, blocks), Ok(()));
                let layout = Layout::of(bc).unwrap();
                let mut got = vec![0u8; blocks * layout.stride()];
                decode_lanes(&layout, &src, blocks, &mut got, &t).unwrap();
                assert!(got == records.concat(), "BC{bc}, {blocks} blocks");
                for _ in 0..6 {
                    let cut = rand() as usize % src.len();
                    let _ = same_lanes(&t, bc, &src[..cut], blocks);
                    let mut bad = src.clone();
                    for _ in 0..1 + rand() % 4 {
                        let k = rand() as usize % bad.len();
                        bad[k] ^= 1 << (rand() % 8);
                    }
                    let _ = same_lanes(&t, bc, &bad, blocks);
                }
            }
        }
    }

    /// Layouts no format has (any lane count up to 16, one or two symbols a
    /// block): the fast schedules still match the reference.
    #[test]
    fn other_layouts_match_the_reference() {
        let t = Tables::parse(&tables()).unwrap();
        let layouts: [(&[u8], usize); 6] = [
            (&[7], 1),
            (&[5, 3, 7, 4, 6], 1),
            (&[5, 3, 7, 4, 6], 2),
            (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 2),
            (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 1),
            (&[4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], 2),
        ];
        for (widths, per) in layouts {
            for blocks in [1, 9, 400] {
                let records = random_records(widths, per, blocks, false);
                let src = stream(&t, widths, per, &records);
                let layout = Layout {
                    widths,
                    per,
                    block: 16,
                };
                for cut in [src.len(), src.len() / 2] {
                    let mut want = vec![0xa5u8; records.concat().len()];
                    let r = reference_lanes(&t, &layout, &src[..cut], blocks, &mut want);
                    for (name, f) in fast_variants() {
                        let mut got = vec![0xa5u8; want.len()];
                        let res = f(&t, widths, per, blocks, &src[..cut], &mut got);
                        assert_eq!(
                            r, res,
                            "{name}: {widths:?} x{per}, {blocks} blocks, {cut} bytes"
                        );
                        assert!(
                            want == got,
                            "{name}: {widths:?} x{per}, {blocks} blocks, {cut} bytes"
                        );
                    }
                }
            }
        }
    }

    /// The block stage against its first version ([`reference`]): the same
    /// result and every byte the same, on records the title's models code
    /// (history and dictionary references of every distance) and on noise
    /// (invalid BC6H modes and BC7 codes part way), with the shipped tables
    /// and ours, the BC7 p-bit fix on.
    #[test]
    fn unpack_matches_the_reference() {
        PBIT_FIX_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        let same = |t: &Tables, bc: u8, records: &[u8], blocks: usize| {
            let layout = Layout::of(bc).unwrap();
            let mut want = vec![0x5au8; blocks * layout.block];
            let mut got = want.clone();
            let r = reference::unpack_records(bc, records, &mut want, t);
            let f = unpack_records(bc, records, &mut got, t);
            assert_eq!(r, f, "BC{bc}, {blocks} blocks");
            assert!(want == got, "BC{bc}, {blocks} blocks: blocks differ");
            f
        };
        let shipped = Tables::builtin().unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for bc in [1, 3, 4, 5, 6, 7] {
            for (blocks, s) in [(1, 3), (300, 5), (3000, 7)] {
                let (_, records) = model_stream(&shipped, bc, blocks, s);
                assert_eq!(same(&shipped, bc, &records.concat(), blocks), Ok(()));
            }
            let layout = Layout::of(bc).unwrap();
            for t in [&shipped, &Tables::parse(&tables()).unwrap()] {
                for round in 0..40 {
                    let blocks = 1 + round * 13;
                    let records: Vec<u8> = (0..blocks * layout.stride())
                        .map(|k| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            // Mostly valid modes and codes, so blocks get made.
                            let v = seed as u8;
                            if k % layout.stride() == 30 && round % 2 == 0 {
                                v % 14
                            } else {
                                v
                            }
                        })
                        .collect();
                    let _ = same(t, bc, &records, blocks);
                }
            }
        }
    }

    /// The fast schedule agrees with the reference on noise (headers of every
    /// model, lengths, resets; most of it errors part way), with the shipped
    /// tables and ours.
    #[test]
    fn fast_lanes_match_the_reference_on_noise() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
        ] {
            for round in 0..400 {
                let len = round * 37 % 5000;
                let src: Vec<u8> = (0..len)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed as u8
                    })
                    .collect();
                for bc in [1, 3, 4, 5, 6, 7] {
                    let _ = same_lanes(&t, bc, &src, 1 + round % 97);
                }
            }
        }
    }

    /// Decode throughput on synthetic streams (no game data):
    /// `cargo test --release -p victory-formats bcpack_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bcpack_throughput() {
        let t = Tables::parse(&tables()).unwrap();
        let cases: [(u8, &[u8], usize, usize); 3] = [
            (1, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
            (4, &BC4_LANES, 1, 8),
            (7, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
        ];
        for (bc, widths, per, block) in cases {
            // One fragment per lane holds at most 65792 bytes.
            let blocks = 1 << 14;
            let records = random_records(widths, per, blocks, bc == 7);
            let src = stream(&t, widths, per, &records);
            let mut dst = vec![0u8; blocks * block];
            decode(bc, &src, &mut dst, &t).unwrap();
            let runs = 40;
            let started = std::time::Instant::now();
            for _ in 0..runs {
                decode(bc, std::hint::black_box(&src), &mut dst, &t).unwrap();
            }
            let secs = started.elapsed().as_secs_f64() / f64::from(runs);
            // The entropy stage alone (what a GPU decoder takes over).
            let layout = Layout::of(bc).unwrap();
            let mut records = vec![0u8; blocks * layout.stride()];
            let started = std::time::Instant::now();
            for _ in 0..runs {
                decode_lanes(
                    &layout,
                    std::hint::black_box(&src),
                    blocks,
                    &mut records,
                    &t,
                )
                .unwrap();
            }
            let lane_secs = started.elapsed().as_secs_f64() / f64::from(runs);
            println!(
                "BC{bc}: {blocks} blocks, {:.1} MB out/s, {:.1} ns/block, lanes {:.0}%",
                (blocks * block) as f64 / secs / 1e6,
                secs * 1e9 / blocks as f64,
                100.0 * lane_secs / secs
            );
        }
    }

    /// Before and after on streams coded with the title's models (no game
    /// data, [`model_stream`]): the reference schedule against
    /// [`fast_lanes`], and the block stage.
    /// `cargo test --release -p victory-formats bcpack_speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bcpack_speed() {
        let t = Tables::builtin().unwrap();
        let time = |f: &mut dyn FnMut()| {
            f();
            let mut best = f64::MAX;
            for _ in 0..7 {
                let started = std::time::Instant::now();
                for _ in 0..4 {
                    f();
                }
                best = best.min(started.elapsed().as_secs_f64() / 4.0);
            }
            best
        };
        for bc in [1, 3, 4, 5, 6, 7] {
            let layout = Layout::of(bc).unwrap();
            let blocks = 1 << 15;
            let (src, records) = model_stream(&t, bc, blocks, 0x9e37_79b9_7f4a_7c15);
            let records = records.concat();
            let mut got = vec![0u8; records.len()];
            let mut dst = vec![0u8; blocks * layout.block];
            let old = time(&mut || {
                reference_lanes(&t, &layout, std::hint::black_box(&src), blocks, &mut got).unwrap()
            });
            assert!(got == records);
            let mut fast = Vec::new();
            for (name, f) in fast_variants() {
                let secs = time(&mut || {
                    f(
                        &t,
                        layout.widths,
                        layout.per,
                        blocks,
                        std::hint::black_box(&src),
                        &mut got,
                    )
                    .unwrap()
                });
                assert!(got == records, "{name}");
                fast.push((name, secs));
            }
            let new = fast.last().unwrap().1;
            PBIT_FIX_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
            let unpack_old = time(&mut || {
                reference::unpack_records(bc, std::hint::black_box(&records), &mut dst, &t).unwrap()
            });
            let want = dst.clone();
            let unpack = time(&mut || {
                unpack_records(bc, std::hint::black_box(&records), &mut dst, &t).unwrap()
            });
            assert!(dst == want);
            let mb = (blocks * layout.block) as f64 / 1e6;
            let ns = |s: f64| s * 1e9 / blocks as f64;
            let variants: Vec<String> = fast
                .iter()
                .map(|(name, s)| format!("{name} {:.1} x{:.2}", ns(*s), old / s))
                .collect();
            println!(
                "BC{bc}: {:.2} B in/block; lanes ns/block ref {:.1}, {} ({:.0} -> {:.0} MB/s out, x{:.2}); \
                 unpack {:.1} -> {:.1} ns/block (x{:.2}); whole decode {:.0} -> {:.0} MB/s (x{:.2})",
                src.len() as f64 / blocks as f64,
                ns(old),
                variants.join(", "),
                mb / old,
                mb / new,
                old / new,
                ns(unpack_old),
                ns(unpack),
                unpack_old / unpack,
                mb / (old + unpack_old),
                mb / (new + unpack),
                (old + unpack_old) / (new + unpack),
            );
        }
    }

    /// Compares with reference outputs made outside the repository:
    /// `VICTORY_BCPACK_TABLES` (the table file) and `VICTORY_BCPACK_CASES`, a
    /// directory of `<name>.bc<n>` packed chunks with `<name>.out` beside them.
    #[test]
    #[ignore = "needs the format tables and reference chunks"]
    fn reference_chunks() {
        let tables = std::env::var_os("VICTORY_BCPACK_TABLES").expect("VICTORY_BCPACK_TABLES");
        let cases = std::env::var_os("VICTORY_BCPACK_CASES").expect("VICTORY_BCPACK_CASES");
        let t = Tables::parse(&std::fs::read(tables).unwrap()).unwrap();
        let mut n = 0;
        for entry in std::fs::read_dir(cases).unwrap() {
            let path = entry.unwrap().path();
            let Some(bc) = path
                .extension()
                .and_then(|e| e.to_str()?.strip_prefix("bc")?.parse().ok())
            else {
                continue;
            };
            let want = std::fs::read(path.with_extension("out")).unwrap();
            let mut got = vec![0u8; want.len()];
            decode(bc, &std::fs::read(&path).unwrap(), &mut got, &t).unwrap();
            assert!(got == want, "{}", path.display());
            n += 1;
        }
        assert!(n > 0);
    }

    /// A dictionary entry stands in for a block the decoder made: a set with
    /// 0 index bits holds no indices, and pixel 0 is the anchor (top bit clear).
    #[test]
    fn bc7_dictionary_indices_line_up() {
        let t = Tables::builtin().unwrap();
        for (k, (_, ix)) in t.bc7.iter().enumerate() {
            let anchor = 0..1 << (ix.bits[0] - 1);
            let ok = (ix.bits[1] != 0 || ix.ix[1] == [0; 16]) && anchor.contains(&ix.ix[0][0]);
            assert!(ok, "entry {k}: {:?}", ix.ix);
        }
    }
}
