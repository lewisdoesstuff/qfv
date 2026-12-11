//! Long-lived blocks of build input the host decoded (the title builder's
//! meshlet indices and quantised positions, written as `R16_UINT` and
//! `R32G32B32_SFLOAT`), so a build of the same source bytes takes the
//! decoded copy instead of decoding again (victory-gpu `vkrt::decode`).
//!
//! The memory is what [`BuildScratch::stage`](super::BuildScratch::stage)
//! gives (host-visible, coherent, read by the builder), in chunks of one
//! power-of-two block size each. A [`DecodedBlock`] goes back to its chunk
//! when its last holder lets go: the cache that keeps it and every recording
//! whose builds read it (which let go only after the card has run them), so
//! a block is never rewritten or freed while the card may read it. Chunks
//! with no block in use are freed only when the arena needs room under its
//! cap, so blocks are not allocated and freed with the cache's turnover.

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::device::{Buf, Device};

/// The smallest block: 256 bytes.
const MIN_SHIFT: u32 = 8;
/// The largest pooled block: 2 MiB; larger ones get a chunk of their own.
const MAX_SHIFT: u32 = 21;
const CLASSES: usize = (MAX_SHIFT - MIN_SHIFT + 1) as usize;
/// A pooled class's chunk: 16 blocks, at least 256 KiB, at most 4 MiB.
const CHUNK_MIN: u64 = 256 << 10;
const CHUNK_MAX: u64 = 4 << 20;

/// The class (`0..CLASSES`) of a block of `len` bytes; `None`: too large to
/// pool (a chunk of its own).
fn class_of(len: u64) -> Option<usize> {
    let shift = len
        .max(1)
        .next_power_of_two()
        .trailing_zeros()
        .max(MIN_SHIFT);
    (shift <= MAX_SHIFT).then(|| (shift - MIN_SHIFT) as usize)
}

fn class_bytes(class: usize) -> u64 {
    1u64 << (class as u32 + MIN_SHIFT)
}

/// Bytes of a chunk of `class`.
fn chunk_bytes(class: usize) -> u64 {
    (class_bytes(class) * 16).clamp(CHUNK_MIN, CHUNK_MAX)
}

/// A dedicated chunk's size for `len` bytes (64 KiB steps).
fn dedicated_bytes(len: u64) -> u64 {
    len.max(1).div_ceil(64 << 10) * (64 << 10)
}

struct Chunk<B> {
    buf: B,
    /// `None`: a dedicated chunk (one block).
    class: Option<usize>,
    /// Blocks handed out and not given back.
    used: u32,
}

/// The bookkeeping, apart from the device (`B` is a [`Buf`] in use, a plain
/// record in the tests).
struct State<B> {
    chunks: Vec<Option<Chunk<B>>>,
    /// Free `(chunk, slot)` of each class.
    free: [Vec<(usize, u32)>; CLASSES],
    /// Bytes of every chunk held.
    bytes: u64,
    /// Bytes of the blocks in use (their class sizes).
    used: u64,
}

/// What [`State::alloc`] needs of a chunk's buffer.
trait ChunkBuf {
    fn size(&self) -> u64;
    fn address(&self) -> u64;
    fn mapped(&self) -> *mut u8;
}

impl ChunkBuf for Buf {
    fn size(&self) -> u64 {
        self.size
    }
    fn address(&self) -> u64 {
        self.address
    }
    fn mapped(&self) -> *mut u8 {
        self.mapped
    }
}

/// A block handed out: chunk, slot, offset, bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Taken {
    chunk: usize,
    slot: u32,
    offset: u64,
    len: u64,
}

impl<B: ChunkBuf> State<B> {
    fn new() -> State<B> {
        State {
            chunks: Vec::new(),
            free: std::array::from_fn(|_| Vec::new()),
            bytes: 0,
            used: 0,
        }
    }

    /// A block of at least `len` bytes. A new chunk comes from `make(bytes)`
    /// while the chunks stay within `cap` bytes; empty chunks are freed
    /// (`free`) first to make room. `None`: no room (or `make` failed).
    fn alloc(
        &mut self,
        len: u64,
        cap: u64,
        make: &mut dyn FnMut(u64) -> Option<B>,
        free: &mut dyn FnMut(B),
    ) -> Option<Taken> {
        match class_of(len) {
            Some(class) => {
                if let Some((chunk, slot)) = self.free[class].pop() {
                    return Some(self.hand_out(chunk, slot));
                }
                let bytes = chunk_bytes(class);
                if !self.room(bytes, cap, free) {
                    return None;
                }
                let buf = make(bytes)?;
                let chunk = self.place(Chunk {
                    buf,
                    class: Some(class),
                    used: 0,
                });
                let slots = (bytes / class_bytes(class)) as u32;
                // Popped from the end: slot 0 first.
                self.free[class].extend((0..slots).rev().map(|s| (chunk, s)));
                let (chunk, slot) = self.free[class].pop()?;
                Some(self.hand_out(chunk, slot))
            }
            None => {
                let bytes = dedicated_bytes(len);
                if !self.room(bytes, cap, free) {
                    return None;
                }
                let buf = make(bytes)?;
                let chunk = self.place(Chunk {
                    buf,
                    class: None,
                    used: 0,
                });
                Some(self.hand_out(chunk, 0))
            }
        }
    }

    /// Whether `bytes` more fit under `cap`, after freeing empty chunks.
    fn room(&mut self, bytes: u64, cap: u64, free: &mut dyn FnMut(B)) -> bool {
        if self.bytes + bytes > cap {
            self.trim(free);
        }
        self.bytes + bytes <= cap
    }

    fn place(&mut self, c: Chunk<B>) -> usize {
        self.bytes += c.buf.size();
        match self.chunks.iter().position(Option::is_none) {
            Some(i) => {
                self.chunks[i] = Some(c);
                i
            }
            None => {
                self.chunks.push(Some(c));
                self.chunks.len() - 1
            }
        }
    }

    fn hand_out(&mut self, chunk: usize, slot: u32) -> Taken {
        let c = self.chunks[chunk]
            .as_mut()
            .expect("a free slot names a live chunk");
        c.used += 1;
        let len = match c.class {
            Some(class) => class_bytes(class),
            None => c.buf.size(),
        };
        self.used += len;
        Taken {
            chunk,
            slot,
            offset: u64::from(slot) * len,
            len,
        }
    }

    /// A block back to its chunk.
    fn give(&mut self, chunk: usize, slot: u32) {
        let Some(c) = self.chunks.get_mut(chunk).and_then(Option::as_mut) else {
            return;
        };
        c.used = c.used.saturating_sub(1);
        match c.class {
            Some(class) => {
                self.used = self.used.saturating_sub(class_bytes(class));
                self.free[class].push((chunk, slot));
            }
            None => self.used = self.used.saturating_sub(c.buf.size()),
        }
    }

    /// Frees every chunk with no block in use.
    fn trim(&mut self, free: &mut dyn FnMut(B)) {
        let empty: Vec<usize> = self
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.as_ref().is_some_and(|c| c.used == 0))
            .map(|(i, _)| i)
            .collect();
        if empty.is_empty() {
            return;
        }
        for list in &mut self.free {
            list.retain(|(c, _)| !empty.contains(c));
        }
        for i in empty {
            if let Some(c) = self.chunks[i].take() {
                self.bytes -= c.buf.size();
                free(c.buf);
            }
        }
    }
}

struct Inner {
    st: Mutex<State<Buf>>,
    cap: u64,
    /// The memory its chunks are made of (host-visible: the decoder writes
    /// the blocks).
    want: vk::MemoryPropertyFlags,
}

/// A decoded block: `len` bytes at the card address `address`, mapped at
/// [`ptr`](DecodedBlock::ptr). Back to the arena when dropped.
pub struct DecodedBlock {
    pub address: vk::DeviceAddress,
    ptr: *mut u8,
    pub len: u64,
    chunk: usize,
    slot: u32,
    arena: Arc<Inner>,
}

// SAFETY: the mapping is plain host-visible memory, written once by the
// decoder that took the block before anything else sees it, then only read
// by the card.
unsafe impl Send for DecodedBlock {}
// SAFETY: as above; shared use is the address alone.
unsafe impl Sync for DecodedBlock {}

impl DecodedBlock {
    /// The block's mapping (`len` bytes).
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for DecodedBlock {
    fn drop(&mut self) {
        self.arena
            .st
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give(self.chunk, self.slot);
    }
}

/// Where [`DecodedBlock`]s come from, at most `cap` bytes of chunks.
pub struct DecodeArena {
    inner: Arc<Inner>,
}

impl DecodeArena {
    /// Chunks of host memory (the builder reads them across the bus).
    pub fn new(cap: u64) -> DecodeArena {
        Self::with_memory(
            cap,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    /// Wave 16A: chunks of card memory the host maps
    /// ([`super::BAR_FLAGS`]): the decoder writes each block once, in
    /// order, and never reads it; the builder reads it at the card memory's
    /// speed, not across the bus at every build. Only where
    /// [`super::bar_usable`].
    pub fn in_bar(cap: u64) -> DecodeArena {
        Self::with_memory(cap, super::BAR_FLAGS)
    }

    fn with_memory(cap: u64, want: vk::MemoryPropertyFlags) -> DecodeArena {
        DecodeArena {
            inner: Arc::new(Inner {
                st: Mutex::new(State::new()),
                cap,
                want,
            }),
        }
    }

    /// A block of at least `len` bytes (an address multiple of 256);
    /// `None` when the chunks would pass the cap (the caller lets go of
    /// blocks and asks again, or decodes into its scratch).
    pub fn alloc(&self, dev: &Device, len: u64) -> Option<DecodedBlock> {
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::STORAGE_BUFFER;
        let want = self.inner.want;
        let mut st = self.inner.st.lock().unwrap_or_else(|e| e.into_inner());
        let t = st.alloc(
            len,
            self.inner.cap,
            &mut |bytes| {
                let b = dev.buffer(bytes, usage, want).ok()?;
                if b.mapped.is_null() {
                    dev.free(&b);
                    return None;
                }
                Some(b)
            },
            &mut |b| dev.free(&b),
        )?;
        let c = st.chunks[t.chunk]
            .as_ref()
            .expect("a block's chunk is live");
        let address = c.buf.address() + t.offset;
        // SAFETY: `offset + len <= size` inside the chunk's mapping.
        let ptr = unsafe { c.buf.mapped().add(t.offset as usize) };
        drop(st);
        Some(DecodedBlock {
            address,
            ptr,
            len: t.len,
            chunk: t.chunk,
            slot: t.slot,
            arena: self.inner.clone(),
        })
    }

    /// `(bytes of chunks held, bytes of blocks in use, chunks)`.
    pub fn held(&self) -> (u64, u64, usize) {
        let st = self.inner.st.lock().unwrap_or_else(|e| e.into_inner());
        (st.bytes, st.used, st.chunks.iter().flatten().count())
    }

    pub fn cap(&self) -> u64 {
        self.inner.cap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Fake {
        size: u64,
        address: u64,
    }

    impl ChunkBuf for Fake {
        fn size(&self) -> u64 {
            self.size
        }
        fn address(&self) -> u64 {
            self.address
        }
        fn mapped(&self) -> *mut u8 {
            std::ptr::null_mut()
        }
    }

    fn maker(next: &mut u64) -> impl FnMut(u64) -> Option<Fake> + '_ {
        move |size| {
            *next += 1 << 32;
            Some(Fake {
                size,
                address: *next,
            })
        }
    }

    #[test]
    fn blocks_take_power_of_two_classes_and_large_ones_their_own_chunk() {
        assert_eq!(class_of(1), Some(0));
        assert_eq!(class_of(256), Some(0));
        assert_eq!(class_of(257), Some(1));
        assert_eq!(class_of(2 << 20), Some(CLASSES - 1));
        assert_eq!(class_of((2 << 20) + 1), None);
        assert_eq!(chunk_bytes(0), CHUNK_MIN);
        assert_eq!(chunk_bytes(CLASSES - 1), CHUNK_MAX);
        assert_eq!(dedicated_bytes((2 << 20) + 1), (2 << 20) + (64 << 10));
    }

    #[test]
    fn a_block_given_back_is_taken_again_and_blocks_never_overlap() {
        let mut st: State<Fake> = State::new();
        let mut next = 0;
        let mut make = maker(&mut next);
        let mut freed = Vec::new();
        let mut free = |b: Fake| freed.push(b.address);
        let a = st.alloc(1000, 64 << 20, &mut make, &mut free).unwrap();
        let b = st.alloc(1000, 64 << 20, &mut make, &mut free).unwrap();
        assert_eq!(a.len, 1024);
        assert_eq!((a.chunk, a.slot, a.offset), (0, 0, 0));
        assert_eq!((b.chunk, b.slot, b.offset), (0, 1, 1024));
        assert_eq!(st.used, 2048);
        st.give(a.chunk, a.slot);
        let c = st.alloc(900, 64 << 20, &mut make, &mut free).unwrap();
        assert_eq!((c.chunk, c.slot), (a.chunk, a.slot));
        // One chunk of 256 KiB for the 1 KiB class.
        assert_eq!(st.bytes, CHUNK_MIN);
        assert!(freed.is_empty());
    }

    #[test]
    fn the_cap_frees_empty_chunks_first_and_refuses_when_every_chunk_is_in_use() {
        let mut st: State<Fake> = State::new();
        let mut next = 0;
        let mut make = maker(&mut next);
        let mut freed = Vec::new();
        let cap = 2 * CHUNK_MAX;
        let mut free = |b: Fake| freed.push(b.size);
        // Two 2 MiB-class chunks of 4 MiB (two blocks each) fill the cap.
        let blocks: Vec<Taken> = (0..4)
            .map(|_| st.alloc(2 << 20, cap, &mut make, &mut free).unwrap())
            .collect();
        assert_eq!(st.bytes, cap);
        assert!(st.alloc(300, cap, &mut make, &mut free).is_none());
        // One chunk emptied: it is freed for a chunk of another class.
        st.give(blocks[0].chunk, blocks[0].slot);
        st.give(blocks[1].chunk, blocks[1].slot);
        let small = st.alloc(300, cap, &mut make, &mut free).unwrap();
        drop(free);
        assert_eq!(freed, vec![CHUNK_MAX]);
        assert_eq!(small.len, 512);
        assert_eq!(st.bytes, CHUNK_MAX + CHUNK_MIN);
        // The freed chunk's slots are gone from its class's free list.
        assert!(st.free[CLASSES - 1].is_empty());
    }

    #[test]
    fn a_dedicated_chunk_is_freed_when_room_is_needed_after_its_block_is_back() {
        let mut st: State<Fake> = State::new();
        let mut next = 0;
        let mut make = maker(&mut next);
        let mut freed = Vec::new();
        let mut free = |b: Fake| freed.push(b.size);
        let cap = 8 << 20;
        let big = st.alloc(5 << 20, cap, &mut make, &mut free).unwrap();
        assert_eq!(big.len, 5 << 20);
        assert!(st.alloc(5 << 20, cap, &mut make, &mut free).is_none());
        st.give(big.chunk, big.slot);
        assert_eq!(st.used, 0);
        let again = st.alloc(5 << 20, cap, &mut make, &mut free).unwrap();
        drop(free);
        assert_eq!(freed, vec![5 << 20]);
        assert_eq!(again.chunk, big.chunk);
    }
}
