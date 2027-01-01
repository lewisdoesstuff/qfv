//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

#[cfg(all(windows, feature = "diagnostics"))]
pub mod capture;
pub(crate) mod chain;

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// The APU heap.

struct Block {
    size: usize,
    apu: u32,
    layout: Layout,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize) -> Option<(*mut u8, u32)> {
    let layout = Layout::from_size_align(size.max(1), align.max(16)).ok()?;
    let mut heap = lock(&HEAP);
    let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return None;
    }
    heap.blocks
        .insert(ptr as usize, Block { size, apu, layout });
    heap.by_apu.insert(apu, ptr as usize);
    // The big ones are named in the log: they are the title's audio memory
    // given out of our allocator, which the memory line counts as ours.
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Some((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = lock(&HEAP);
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    heap.give_back(block.apu, block.apu + block.layout.size() as u32);
    drop(heap);
    // SAFETY: allocated by `heap_alloc` with this layout.
    unsafe { std::alloc::dealloc(ptr, block.layout) };
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, _non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

/// `len` bytes of title memory at a device address, if one heap block holds
/// them all.
fn heap_bytes<'a>(apu: u32, len: usize) -> Option<&'a mut [u8]> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let offset = (apu - start) as usize;
    (offset + len <= heap.blocks[&host].size)
        // SAFETY: inside a live heap block, which the title and the audio
        // hardware share like on the console.
        .then(|| unsafe { std::slice::from_raw_parts_mut((host + offset) as *mut u8, len) })
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    let Some((ptr, address)) = heap_alloc(size as usize, align as usize) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let Some((ptr, apu)) = heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256) else {
            arrays.iter().for_each(|&p| heap_free(p.cast()));
            return E_OUTOFMEMORY;
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.voices = (0..counts[4]).map(|_| Mutex::new(None)).collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            lock(&CARRIED).clear();
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// A frame's first half is mixed with the second half of the frame before. The
// hardware keeps that half in the overlap buffer (512 bytes) between frames,
// and a title carries it from wave to wave: a sound queued in pieces has a
// context for each, and when one is played out the title copies its overlap
// buffer into the next one's, disables it and enables the next. A sound that
// starts has a zeroed buffer. Our decoder keeps more than would fit, so the
// buffer holds a name for it ([`name_overlap`]): the voice whose buffer names
// a disabled one goes on with that one's decoder ([`CARRIED`]).

use victory_formats::xma;

/// The XMA decoder's volume, for sizing its cost (reaudit 12-01): since the
/// last line, frames decoded (mono, stereo), samples out per channel, and
/// microseconds decoding. A line about every 5 s: "xma decoder per second".
/// Then CPU cycles, and voices that went on from another ([`CARRIED`]).
static XMA_COUNTS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

const XMA_SAMPLE_MASK: u32 = 63;
const XMA_SAMPLE_STRIDE: u64 = (XMA_SAMPLE_MASK + 1) as u64;

/// `cycles`: the decoder thread's CPU cycles in the decode (Wave 20B).
fn xma_count(channels: usize, samples: usize, took: Option<std::time::Duration>, cycles: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SINCE: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    XMA_COUNTS[if channels > 1 { 1 } else { 0 }].fetch_add(1, Relaxed);
    XMA_COUNTS[2].fetch_add(samples as u64 * channels.max(1) as u64, Relaxed);
    XMA_COUNTS[4].fetch_add(cycles, Relaxed);
    let Some(took) = took else {
        return;
    };
    XMA_COUNTS[3].fetch_add((took.as_micros() as u64) * XMA_SAMPLE_STRIDE, Relaxed);
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let start = *since.get_or_insert_with(std::time::Instant::now);
    let secs = start.elapsed().as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *since = Some(std::time::Instant::now());
    drop(since);
    let c = [0, 1, 2, 3, 4, 5].map(|i| XMA_COUNTS[i].swap(0, Relaxed) as f64 / secs);
    tracing::info!(
        "xma decoder per second (VICTORY_XMA_TABLES={}): {:.0} frames ({:.0} mono, {:.0} stereo), {:.2} s of audio decoded (channel-seconds at 48 kHz), {:.1} ms decoding, {:.1} voices going on from another",
        u8::from(victory_gpu::xma_tables()),
        c[0] + c[1],
        c[0],
        c[1],
        c[2] / 48_000.0,
        c[3] / 1000.0,
        c[5]
    );
    let s = XMA_CACHE.take_stats();
    let all = (s.hits + s.misses).max(1) as f64;
    tracing::info!(
        "xma decoder cache (VICTORY_W20B_BGCPU_OPT={}): {:.0} Mcycles/s decoding, {:.1}% of frames from the cache, {:.0} decoded again to catch up/s, {:.0} chains kept/s, {:.1} MB kept",
        u8::from(chain::opt()),
        c[4] / 1e6,
        100.0 * s.hits as f64 / all,
        s.replayed as f64 / secs,
        s.admitted as f64 / secs,
        s.kept_mb
    );
}

/// Decoded XMA frames by chain (Wave 20B; `VICTORY_XMA_CACHE_MB`, default
/// 128: ~131k mono frames of 512 samples).
static XMA_CACHE: chain::Cache<i16> = chain::Cache::new_ram_scaled("VICTORY_XMA_CACHE_MB", 128);

/// Where a voice's chain starts: a fresh decoder of `channels` at `rate`.
fn xma_seed(channels: usize, rate: u32) -> u128 {
    chain::link(0, b"xma", (channels as u64) << 32 | u64::from(rate))
}

/// The most that is copied to be hashed in one piece: the largest XMA frame (an
/// Opus packet is smaller).
const WHOLE_MOST: usize = 4096;

/// [`chain::Follow::next`], with nothing taken from the heap: the hasher that
/// is fed in pieces has its secret in a block of its own, one or two for every
/// packet and frame, found in the cache or not. The same key (the bytes hashed
/// are the same, in one piece).
pub(super) fn next_key(
    follow: &chain::Follow,
    packet: &[u8],
    extra: u64,
    on: bool,
) -> Option<u128> {
    thread_local! {
        static WHOLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if packet.len() > WHOLE_MOST {
        return follow.next(packet, extra, on);
    }
    let chain = follow.chain.filter(|_| on)?;
    Some(WHOLE.with_borrow_mut(|whole| {
        whole.clear();
        whole.extend_from_slice(&chain.to_le_bytes());
        whole.extend_from_slice(&extra.to_le_bytes());
        whole.extend_from_slice(packet);
        twox_hash::XxHash3_128::oneshot(whole)
    }))
}

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

/// Bytes of a context's overlap buffer.
const OVERLAP_BYTES: usize = 0x200;

/// What a disabled voice leaves for the one that goes on from it.
struct Carried {
    name: u64,
    /// The context's sample rate field.
    rate: u32,
    decoder: xma::Decoder,
    follow: chain::Follow,
}

/// The voices disabled last. The title enables the next wave's context in its
/// next update, so few are ever waited for.
static CARRIED: Mutex<VecDeque<Carried>> = Mutex::new(VecDeque::new());
const CARRIED_MOST: usize = 64;

/// The name in an overlap buffer, if one of ours: a title's buffer holds zeros
/// or a copy of one of these.
fn overlap_name(buffer: &[u8]) -> Option<u64> {
    let word = |i: usize| buffer.get(i * 8..i * 8 + 8)?.try_into().ok();
    let [mark, name, check] = [word(0)?, word(1)?, word(2)?].map(u64::from_le_bytes);
    (mark == OVERLAP_MARK && check == !name).then_some(name)
}

/// Puts `name` into an overlap buffer.
fn name_overlap(buffer: &mut [u8], name: u64) {
    let words = [OVERLAP_MARK, name, !name];
    for (to, w) in buffer.chunks_exact_mut(8).zip(words) {
        to.copy_from_slice(&w.to_le_bytes());
    }
}

/// `VICTORY_XMA_SPLIT_LOCK` (on; `=0` off): a frame is decoded with the
/// voice's lock let go, and a command to a voice runs outside the coprocessor's
/// lock.
///
/// The decoder ran a whole pass over a voice with its lock held, below normal
/// priority. The title's thread that disabled the voice, or moved its read block
/// on, waited for that with the coprocessor's lock in its hand, and every other
/// thread of the title with a command waited behind it: 3.1 ms of a 40 ms frame
/// (5600X, dense city, 12-26). Now the lock is held to read a frame out of the
/// title's memory and to write samples into it.
fn split_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_XMA_SPLIT_LOCK").map_or(true, |v| v.trim() != "0"))
}

/// Keeps a disabled voice's decoder for the voice that goes on from it.
fn carry(voice: Carried) {
    let mut carried = lock(&CARRIED);
    if carried.len() >= CARRIED_MOST {
        carried.pop_front();
    }
    carried.push_back(voice);
}

const OVERLAP_MARK: u64 = u64::from_le_bytes(*b"overlap:");

struct Voice {
    /// In its overlap buffer: what the title copies to the next wave's.
    name: u64,
    /// The voice it goes on from ([`Carried::name`]), while that one's decoder
    /// is not here yet: it was in the middle of a frame when it was disabled.
    before: Option<u64>,
    /// (Also `None` while a frame is decoded outside the lock.)
    decoder: Option<xma::Decoder>,
    /// The decoder's place in the decode cache (Wave 20B, [`chain`]).
    follow: chain::Follow,
    pcm: VecDeque<i16>,
    /// One frame's samples, kept between frames (was a `Vec` a frame).
    frame: Vec<i16>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    trace: Trace,
}

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    /// Blocks the title took (command 18), how often, and how often it
    /// found the ring less than full.
    taken: usize,
    takes: u32,
    partial_takes: u32,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
}

impl Voice {
    /// Goes on from the voice before it, if that one's decoder is here.
    fn go_on(&mut self, context: Context) {
        let Some(name) = self.before else {
            return;
        };
        let mut carried = lock(&CARRIED);
        let Some(c) =
            (carried.iter().rposition(|c| c.name == name)).and_then(|i| carried.remove(i))
        else {
            return;
        };
        drop(carried);
        self.before = None;
        // Another format has nothing to mix with this one's frames.
        if c.rate == context.field(1, 27, 2) && c.decoder.channels() == context.channels() {
            XMA_COUNTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (self.decoder, self.follow) = (Some(c.decoder), c.follow);
        }
    }
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context, `Some` while enabled. Each has its own lock,
    /// so a command for one voice never waits for others to decode (the
    /// title sends them from its time-critical mixer thread).
    voices: Vec<Mutex<Option<Voice>>>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        voices: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.voices.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let mut slot = lock(&self.voices[index as usize]);
        context.set_field(2, 26, 6, 0);
        tracing::debug!(
            index,
            words = ?(0..10).map(|w| format!("{:08x}", context.get(w))).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, context);
        static NAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let name = NAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut before = None;
        if let Some(overlap) = heap_bytes(context.get(8), OVERLAP_BYTES) {
            before = overlap_name(overlap);
            name_overlap(overlap, name);
        }
        let mut voice = Voice {
            name,
            before,
            decoder: None,
            follow: chain::Follow::default(),
            pcm: VecDeque::new(),
            frame: Vec::new(),
            skip: context.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                taken: 0,
                takes: 0,
                partial_takes: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        voice.go_on(context);
        *slot = Some(voice);
        drop(slot);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let Some(mut voice) = lock(&self.voices[index as usize]).take() else {
            return;
        };
        voice.go_on(context);
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = t.taken * SAMPLES_PER_BLOCK / context.channels(),
            takes = t.takes,
            partial_takes = t.partial_takes,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            read_bit = context.field(2, 0, 26),
            input_bits = context.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
        // (One in the middle of a frame is carried once that is decoded.)
        if let Some(decoder) = voice.decoder {
            carry(Carried {
                name: voice.name,
                rate: context.field(1, 27, 2),
                decoder,
                follow: voice.follow,
            });
        }
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // The decoder writes the same words.
        let mut slot = lock(&self.voices[index as usize]);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        if let Some(voice) = &mut *slot {
            let t = &mut voice.trace;
            t.taken += blocks as usize;
            t.takes += 1;
            t.partial_takes += u32::from(blocks < size);
        }
        drop(slot);
        wake_decoder();
    }

    /// Fills every enabled context's output as far as it has room.
    fn pump(&self) {
        self.pump_with(split_lock());
    }

    fn pump_with(&self, split: bool) {
        let _pass = lock(&PASS);
        let start = tracing::enabled!(tracing::Level::DEBUG).then(Instant::now);
        let mut active = 0;
        for index in 0..self.voices.len() as u32 {
            if let Some(context) = self.context(index) {
                active += u32::from(pump(context, &self.voices[index as usize], split));
            }
        }
        if let Some(start) = start {
            let took = start.elapsed();
            if took.as_millis() >= 4 {
                tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
            }
        }
    }
}

/// Held through a pass over the voices: one at a time, so a voice finds the
/// decoder of the one before it, which a pass had. (No thread of the title comes
/// here.)
static PASS: Mutex<()> = Mutex::new(());

/// Fills a voice's ring as far as it has room; whether it is enabled. `split`:
/// the voice's lock is let go while a frame is decoded ([`split_lock`]).
fn pump(context: Context, slot: &Mutex<Option<Voice>>, split: bool) -> bool {
    let mut held = Some(lock(slot));
    let mut enabled = false;
    loop {
        let mut guard = held.take().unwrap_or_else(|| lock(slot));
        let Some(voice) = guard.as_mut() else {
            return enabled;
        };
        enabled = true;
        let Some(mut job) = fill(context, voice) else {
            return true;
        };
        let name = voice.name;
        if !split {
            held = Some(guard);
        } else {
            drop(guard);
        }
        job.run();
        let mut guard = held.take().unwrap_or_else(|| lock(slot));
        let Some(voice) = guard.as_mut().filter(|v| v.name == name) else {
            // Disabled meanwhile: what a later voice may go on from.
            drop(guard);
            job.leave(name);
            return true;
        };
        if !job.finish(context, voice) || !write_block(context, voice) {
            return true;
        }
        held = Some(guard);
    }
}

/// Writes blocks while there is room and samples for them; the frame to decode
/// next, if that is what is missing.
fn fill(context: Context, voice: &mut Voice) -> Option<Job> {
    if context.field(0, 22, 5) == 0 {
        return None;
    }
    while context.field(1, 31, 1) == 1 {
        if voice.pcm.len() < SAMPLES_PER_BLOCK {
            match next_input(context, voice) {
                Next::Nothing => return None,
                Next::Block => {}
                Next::Decode(job) => return Some(job),
            }
        }
        if !write_block(context, voice) {
            return None;
        }
    }
    None
}

/// The next samples into the ring's write block; false if there is no ring.
fn write_block(context: Context, voice: &mut Voice) -> bool {
    let size = context.field(0, 22, 5).max(1);
    let write = context.field(0, 27, 5);
    let address = context.get(7) as usize + write as usize * BLOCK_BYTES;
    let Some(out) = heap_bytes(address as u32, BLOCK_BYTES) else {
        return false;
    };
    let peak = fill_block(&mut voice.pcm, out);
    voice.trace.peak = voice.trace.peak.max(peak);
    voice.trace.produced += SAMPLES_PER_BLOCK / context.channels();
    let write = (write + 1) % size;
    context.set_field(0, 27, 5, write);
    if write == context.field(9, 0, 5) {
        // Full: nothing more until the title advances its read block.
        context.set_field(1, 31, 1, 0);
    }
    true
}

/// Moves the next samples of `pcm` into `out` (little-endian, zeros once
/// `pcm` runs out); the largest magnitude moved. AMD uProf 1960: a
/// `pop_front` a sample was a third of the XMA decoder thread's own time.
fn fill_block(pcm: &mut VecDeque<i16>, out: &mut [u8]) -> i16 {
    let out = out.as_chunks_mut::<2>().0;
    let n = out.len().min(pcm.len());
    let (a, b) = pcm.as_slices();
    let mut peak = 0i16;
    for (pair, &sample) in out.iter_mut().zip(a.iter().chain(b)) {
        peak = peak.max(sample.saturating_abs());
        *pair = sample.to_le_bytes();
    }
    for pair in &mut out[n..] {
        *pair = [0, 0];
    }
    pcm.drain(..n);
    peak
}

/// What a voice that is short of samples does.
#[allow(clippy::large_enum_variant)]
enum Next {
    /// Its input has ended.
    Nothing,
    /// Writes a block of what it has: an input buffer was used up.
    Block,
    Decode(Job),
}

/// A frame, or the tail after the last one, with all that decoding it takes: the
/// title's memory is read before and written after.
struct Job {
    decoder: Option<xma::Decoder>,
    follow: chain::Follow,
    pcm: Vec<i16>,
    channels: usize,
    /// The context's sample rate field.
    rate: u32,
    /// `None`: the tail.
    frame: Option<Input>,
    failed: Option<xma::Error>,
}

/// A frame of the title's, where it was read, and from which input buffer.
struct Input {
    frame: xma::Frame,
    at: usize,
    current: u32,
}

/// The next frame of the current input, taken out of the title's memory.
fn next_input(context: Context, voice: &mut Voice) -> Next {
    if voice.ended {
        return Next::Nothing;
    }
    voice.go_on(context);
    // It is not coming (its decoder was dropped, or never made one).
    voice.before = None;
    let mut current = context.field(4, 31, 1);
    let valid = context.field(0, 20, 2);
    let mut frame = None;
    if valid & (1 << current) != 0 || valid & (1 << (1 - current)) != 0 {
        if valid & (1 << current) == 0 {
            current = 1 - current;
            context.set_field(4, 31, 1, current);
            context.set_field(2, 0, 26, 0);
        }
        let (address, packets) = match current {
            0 => (context.get(5), context.field(0, 0, 12)),
            _ => (context.get(6), context.field(1, 0, 12)),
        };
        let Some(data) = heap_bytes(address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
            context.set_field(0, 20 + current, 1, 0);
            return Next::Block;
        };
        let mut at = context.field(2, 0, 26) as usize;
        if at < 32 {
            at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
        }
        let Some(read) = xma::read_frame(data, at) else {
            // This input is used up.
            context.set_field(0, 20 + current, 1, 0);
            return Next::Block;
        };
        frame = Some(Input {
            frame: read,
            at,
            current,
        });
    }
    let mut pcm = std::mem::take(&mut voice.frame);
    pcm.clear();
    Next::Decode(Job {
        decoder: voice.decoder.take(),
        follow: std::mem::take(&mut voice.follow),
        pcm,
        channels: context.channels(),
        rate: context.field(1, 27, 2),
        frame,
        failed: None,
    })
}

impl Job {
    /// Decodes it into `pcm`, without the voice.
    fn run(&mut self) {
        let Job {
            decoder,
            follow,
            pcm,
            ..
        } = self;
        let Some(Input { frame, .. }) = &self.frame else {
            // Out of input: the overlap tail, then nothing. (The decoder keeps
            // it: the next wave may go on from here.)
            if let Some(decoder) = decoder {
                // The overlap is the decoder's: it catches up on what the
                // cache handed out first.
                follow.catch_up(&XMA_CACHE, |owed, bits| {
                    pcm.clear();
                    let _ = decoder.decode(owed, bits as usize, pcm);
                });
                pcm.clear();
                decoder.tail(pcm);
            }
            return;
        };
        let on = chain::opt();
        let decoder = decoder.get_or_insert_with(|| {
            const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
            let rate = RATES[self.rate as usize];
            let decoder = xma::Decoder::new(self.channels, rate);
            follow.restart(xma_seed(decoder.channels(), rate), on);
            decoder
        });
        pcm.reserve(xma::FRAME_SAMPLES * self.channels);
        decoder.set_tables(victory_gpu::xma_tables());
        thread_local! {
            static XMA_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let decoding = XMA_TICK
            .with(|t| {
                let v = t.get();
                t.set(v.wrapping_add(1));
                v & XMA_SAMPLE_MASK == 0
            })
            .then(std::time::Instant::now);
        let meter = chain::Meter::start();
        // Wave 20B: the frame's samples from the cache when its chain was
        // decoded before; else the decoder catches up, then decodes it.
        let key = next_key(follow, &frame.data, frame.bits as u64, on);
        let decoded = match key.and_then(|k| XMA_CACHE.get(k).map(|hit| (k, hit))) {
            Some((k, hit)) => {
                pcm.extend_from_slice(&hit);
                follow.owe(&frame.data, frame.bits as u64, k);
                Ok(())
            }
            None => {
                follow.catch_up(&XMA_CACHE, |owed, bits| {
                    pcm.clear();
                    let _ = decoder.decode(owed, bits as usize, pcm);
                });
                pcm.clear();
                let decoded = decoder.decode(&frame.data, frame.bits, pcm);
                follow.decoded(key, decoded.is_ok());
                if decoded.is_ok()
                    && let Some(k) = key
                {
                    XMA_CACHE.offer(k, pcm);
                }
                decoded
            }
        };
        xma_count(
            self.channels,
            pcm.len() / self.channels.max(1),
            decoding.map(|t| t.elapsed()),
            meter.cycles(),
        );
        self.failed = decoded.err();
    }

    /// Its voice `name` was disabled meanwhile: the decoder is for the one that
    /// goes on from it.
    fn leave(self, name: u64) {
        if let Some(decoder) = self.decoder {
            carry(Carried {
                name,
                rate: self.rate,
                decoder,
                follow: self.follow,
            });
        }
    }

    /// Gives the voice its decoder and samples, and moves its input on; false
    /// when there is nothing left to write.
    fn finish(self, context: Context, voice: &mut Voice) -> bool {
        voice.decoder = self.decoder;
        voice.follow = self.follow;
        let mut pcm = self.pcm;
        let Some(Input { frame, at, current }) = self.frame else {
            voice.pcm.extend(&pcm);
            voice.frame = pcm;
            voice.ended = true;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        };
        voice.trace.frames += 1;
        if let Some(e) = self.failed {
            voice.trace.bad_frames += 1;
            if voice.trace.bad_frames <= 2 {
                tracing::debug!(
                    at,
                    bits = frame.bits,
                    head = ?&frame.data[..frame.data.len().min(8)],
                    %e,
                    "XMA frame did not decode"
                );
            }
        }
        let channels = self.channels;
        let mut next = frame.next.unwrap_or(0);
        let loops = context.field(0, 12, 8);
        let loop_end = context.field(4, 0, 26) as usize;
        let ends_loop = loop_end != 0
            && (frame.start == loop_end
                || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
        if loops > 0 && ends_loop {
            let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
            pcm.truncate(keep);
            next = context.field(3, 0, 26) as usize;
            voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
            if loops != 255 {
                context.set_field(0, 12, 8, loops - 1);
            }
        }
        let skip = (voice.skip * channels).min(pcm.len());
        voice.skip -= skip / channels;
        voice.pcm.extend(&pcm[skip..]);
        voice.frame = pcm;
        if next == 0 {
            context.set_field(0, 20 + current, 1, 0);
        }
        context.set_field(2, 0, 26, next as u32);
        true
    }
}

/// `VICTORY_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, context: Context) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = std::env::var_os("VICTORY_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| context.get(w).to_le_bytes()).collect();
    let input = heap_bytes(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(
        dir.join(format!("{n:02}-{index}.xma")),
        input.unwrap_or_default(),
    );
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from.
fn wake_decoder() {
    static DECODER: OnceLock<std::thread::Thread> = OnceLock::new();
    DECODER
        .get_or_init(|| {
            std::thread::Builder::new()
                .name("victory XMA decoder".into())
                .spawn(|| {
                    super::apu::audio_thread_below_normal();
                    loop {
                        xma().pump();
                        // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                        std::thread::park_timeout(std::time::Duration::from_millis(2));
                    }
                })
                .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
        })
        .unpark();
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.voices.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if command < 64
        && SEEN.load(Relaxed) & 1 << command == 0
        && SEEN.fetch_or(1 << command, Relaxed) & 1 << command == 0
    {
        tracing::info!(command, "first coprocessor command of this kind");
    }
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    // To a voice: it may wait for the voice, but nobody waits for it.
    let done = split_lock() && xma_command(command, word);
    let mut state = state(this);
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if done || xma_command(command, word) => {}
        // shortcut: context updates and the other SHAPE units' commands are
        // acknowledged but not carried out; add them when a title sends
        // them (each kind is logged once above).
        _ => {}
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    if notification != 0
        && let Some(word) = heap_unmap(notification)
    {
        // SAFETY: a u32 in a heap block, which the title reads as volatile.
        unsafe { word.cast::<u32>().write_volatile(1) };
    }
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fill_block` against the sample-at-a-time loop it replaced: the same
    /// bytes, peak and samples left, for queues shorter and longer than a
    /// block, wrapped or not.
    #[test]
    fn fill_block_matches_the_sample_loop() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..2000 {
            let len = (next() % 400) as usize;
            let mut a: VecDeque<i16> = VecDeque::with_capacity(8);
            // Wrap the ring sometimes: push, pop some, push the rest.
            let pre = (next() % 8) as usize;
            for _ in 0..pre {
                a.push_back(1);
            }
            for _ in 0..len {
                let v = match next() % 10 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => next() as i16,
                };
                a.push_back(v);
            }
            for _ in 0..pre {
                a.pop_front();
            }
            let mut b = a.clone();
            let mut old = [0xaau8; BLOCK_BYTES];
            let mut old_peak = 0i16;
            for pair in old.as_chunks_mut::<2>().0 {
                let sample = a.pop_front().unwrap_or(0);
                old_peak = old_peak.max(sample.saturating_abs());
                pair.copy_from_slice(&sample.to_le_bytes());
            }
            let mut new = [0x55u8; BLOCK_BYTES];
            let new_peak = fill_block(&mut b, &mut new);
            assert_eq!(old, new, "round {round}");
            assert_eq!(old_peak, new_peak, "round {round}");
            assert_eq!(a, b, "round {round}");
        }
    }

    #[test]
    fn heap_maps_every_byte_of_a_block() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
        assert!(apu != 0 && apu.is_multiple_of(128));
        let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
        assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
        assert!(ApuIsVirtualAddressValid(ptr, 128));
        assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
        ApuFree(ptr);
        assert_eq!(ApuMapVirtualAddress(ptr), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
    }

    /// The context arrays and the heap exist once per process: tests that
    /// allocate from them run one at a time (a concurrent allocation could
    /// take a freed range a test expects back).
    static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn heap_reuses_freed_addresses() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut a, mut b, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
        assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
        ApuFree(a);
        assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
        // The freed range is free again, whichever part `c` took.
        assert!(
            lock(&HEAP)
                .free
                .iter()
                .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
                || apu_c == apu_a
        );
        assert_eq!(
            ApuMapApuAddress(apu_b + 8),
            b.cast::<u8>().wrapping_add(8).cast()
        );
        assert!(ApuMapApuAddress(0).is_null());
        assert_eq!(
            ApuCreateHeap(64 << 20, 0),
            0x8ACA_0001_u32 as i32,
            "too late"
        );
        ApuFree(b);
        ApuFree(c);
    }

    /// Two packets of three silent mono frames each: a fixed one-subframe
    /// layout, no transmitted coefficients.
    fn silent_stream() -> Vec<u8> {
        let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
        let mut put = |at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for packet in 0..2 {
            let base = packet * xma::PACKET_BYTES * 8;
            put(base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(at, 31, 15); // length
                put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
                put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
            }
        }
        data
    }

    #[test]
    fn xma_contexts_decode_into_their_output_rings() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As the title sets one up: two packets, input 0 valid, a ring of
        // four blocks, writable, 48 kHz mono, reading from the first frame.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        xma().pump();
        // Full: all four blocks written (silence), the write block wrapped
        // onto the read block, and the ring no longer writable.
        assert_eq!(context.field(0, 27, 5), 0);
        assert_eq!(context.field(1, 31, 1), 0);
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        assert!(ring.iter().all(|&b| b == 0));

        // Read four blocks at a time until the input has run out and the
        // ring keeps room (the decoding thread may fill it too).
        for _ in 0..20 {
            submit(ADVANCE_XMA_READ, &[1, 4]);
            xma().pump();
            if context.field(2, 31, 1) == 1 && context.field(1, 31, 1) == 1 {
                break;
            }
        }
        // Six frames and the tail: 3,328 samples, 26 blocks.
        let produced = |x: &Xma| lock(&x.voices[1]).as_ref().map(|v| v.trace.produced);
        assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
        assert_eq!(context.field(0, 20, 2), 0, "input used up");
        assert_eq!(context.field(2, 26, 5), INPUT_INVALID);

        // A count near `u32::MAX` wraps the read block like any other
        // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
        // used to overflow.
        context.set_field(9, 0, 5, 3);
        submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
        assert_eq!(context.field(9, 0, 5), 2);

        submit(DISABLE_XMA, &[1]);
        assert_eq!(produced(&xma()), None);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// The bits of a mono frame that decodes to something loud up to its very
    /// end, found by trying (the same ones in every run).
    fn loud_frame(seed: &mut u64) -> Vec<u8> {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        const BITS: usize = 1200;
        loop {
            let mut bits: Vec<u8> = (0..BITS).map(|_| (next() >> 40) as u8 & 1).collect();
            for (i, b) in bits[..15].iter_mut().enumerate() {
                *b = (BITS >> (14 - i)) as u8 & 1;
            }
            // Fixed layout, one 512-sample subframe; no trim.
            bits[15..17].copy_from_slice(&[1, 0]);
            bits[25] = 0;
            let mut decoder = xma::Decoder::new(1, 48_000);
            let (mut pcm, mut tail) = (Vec::new(), Vec::new());
            if decoder.decode(&packed(&bits), BITS, &mut pcm).is_err() {
                continue;
            }
            decoder.tail(&mut tail);
            let loud = |s: &[i16]| {
                s.iter().filter(|s| s.unsigned_abs() > 500).count() > 60
                    && s.iter().all(|s| s.unsigned_abs() < 20_000)
            };
            if loud(&pcm) && loud(&tail) {
                return bits;
            }
        }
    }

    fn packed(bits: &[u8]) -> Vec<u8> {
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0, |b, (i, bit)| b | bit << (7 - i))
            })
            .collect()
    }

    /// A sound queued in two pieces, a context each, comes out as it does whole:
    /// the title copies the first one's overlap buffer into the second one's.
    /// Without the copy the second starts from silence.
    #[test]
    fn a_sound_in_pieces_sounds_as_it_does_whole() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut seed = 0x2545_f491_4f6c_dd1d;
        let frames: Vec<Vec<u8>> = (0..4).map(|_| loud_frame(&mut seed)).collect();
        // One packet: its header (frames, the first at bit 0), the frames, ones.
        let packet = |frames: &[Vec<u8>]| {
            let header = (frames.len() as u32) << 26;
            let mut bits: Vec<u8> = (0..32).map(|i| (header >> (31 - i)) as u8 & 1).collect();
            bits.extend(frames.iter().flatten());
            bits.resize(xma::PACKET_BYTES * 8, 1);
            packed(&bits)
        };
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 2, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let contexts = request.arrays[4].cast::<u32>();
        const RING: usize = 23;
        let alloc = |bytes: usize| {
            let (mut p, mut apu) = (std::ptr::null_mut(), 0);
            assert_eq!(ApuAlloc(&mut p, &mut apu, bytes as u32, 0x800, 1), S_OK);
            (p.cast::<u8>(), apu)
        };
        let memory = [0, 1].map(|_| {
            [
                alloc(xma::PACKET_BYTES),
                alloc(RING * BLOCK_BYTES),
                alloc(OVERLAP_BYTES),
            ]
        });
        // A wave as the title sets one up: a cold overlap buffer.
        let set_up = |i: usize, frames: &[Vec<u8>]| {
            let [input, ring, overlap] = memory[i];
            let bytes = packet(frames);
            // SAFETY: as much as was allocated.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), input.0, bytes.len());
                overlap.0.write_bytes(0, OVERLAP_BYTES);
            }
            let context = Context(contexts.wrapping_add(i * 16));
            (0..16).for_each(|w| context.set(w, 0));
            context.set(0, 1 | 1 << 20 | (RING as u32) << 22);
            context.set(1, 1 << 31 | 3 << 27);
            context.set(2, 32);
            context.set(5, input.1);
            context.set(7, ring.1);
            context.set(8, overlap.1);
        };
        // Its samples: `n` whole frames, without the tail after them.
        let play = |i: usize, n: usize| {
            xma().enable(i as u32);
            xma().pump();
            let ring = memory[i][1].0.cast::<i16>();
            // SAFETY: the ring, which has room for all of the wave.
            unsafe { std::slice::from_raw_parts(ring, n * xma::FRAME_SAMPLES) }.to_vec()
        };
        // Three times: decoded, kept, and from the cache of decoded frames.
        for round in 0..3 {
            set_up(0, &frames);
            let whole = play(0, 4);
            xma().disable(0);

            set_up(0, &frames[..2]);
            set_up(1, &frames[2..]);
            let mut joined = play(0, 2);
            // SAFETY: both overlap buffers.
            unsafe { std::ptr::copy_nonoverlapping(memory[0][2].0, memory[1][2].0, OVERLAP_BYTES) };
            xma().disable(0);
            joined.extend(play(1, 2));
            xma().disable(1);
            assert!(whole == joined, "round {round}: not the same samples");

            // A new sound does not go on from the last one.
            set_up(1, &frames[2..]);
            let cold = play(1, 2);
            xma().disable(1);
            let (mut decoder, mut alone) = (xma::Decoder::new(1, 48_000), Vec::new());
            for f in &frames[2..] {
                decoder.decode(&packed(f), f.len(), &mut alone).unwrap();
            }
            assert!(cold == alone, "round {round}: not from silence");
            let join = 2 * xma::FRAME_SAMPLES;
            let heard = (whole[join..].iter().zip(&cold))
                .filter(|(a, b)| a.abs_diff(**b) > 200)
                .count();
            assert!(heard > 60, "round {round}: the join is not heard: {heard}");
        }
        for (p, _) in memory.into_iter().flatten() {
            ApuFree(p.cast());
        }
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// One packet: its header (frames, the first at bit 0), the frames, ones.
    fn packet(frames: &[Vec<u8>]) -> Vec<u8> {
        let header = (frames.len() as u32) << 26;
        let mut bits: Vec<u8> = (0..32).map(|i| (header >> (31 - i)) as u8 & 1).collect();
        bits.extend(frames.iter().flatten());
        bits.resize(xma::PACKET_BYTES * 8, 1);
        packed(&bits)
    }

    /// `n` contexts, each with an input packet, a ring of `RING` blocks and a
    /// zeroed overlap buffer.
    struct Rig {
        contexts: *mut u32,
        memory: Vec<[(*mut u8, u32); 3]>,
    }

    const RING: usize = 23;

    impl Rig {
        fn new(n: usize) -> Rig {
            let mut request = ShapeContexts {
                counts: [0, 0, 0, 0, n as u32, 0],
                arrays: [std::ptr::null_mut(); 6],
                apu: [0; 6],
            };
            assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
            let alloc = |bytes: usize| {
                let (mut p, mut apu) = (std::ptr::null_mut(), 0);
                assert_eq!(ApuAlloc(&mut p, &mut apu, bytes as u32, 0x800, 1), S_OK);
                (p.cast::<u8>(), apu)
            };
            Rig {
                contexts: request.arrays[4].cast(),
                memory: (0..n)
                    .map(|_| {
                        [
                            alloc(xma::PACKET_BYTES),
                            alloc(RING * BLOCK_BYTES),
                            alloc(OVERLAP_BYTES),
                        ]
                    })
                    .collect(),
            }
        }

        fn context(&self, i: usize) -> Context {
            Context(self.contexts.wrapping_add(i * 16))
        }

        fn set_up(&self, i: usize, frames: &[Vec<u8>]) {
            let [input, ring, overlap] = self.memory[i];
            let bytes = packet(frames);
            // SAFETY: as much as was allocated.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), input.0, bytes.len());
                overlap.0.write_bytes(0, OVERLAP_BYTES);
            }
            let context = self.context(i);
            (0..16).for_each(|w| context.set(w, 0));
            context.set(0, 1 | 1 << 20 | (RING as u32) << 22);
            context.set(1, 1 << 31 | 3 << 27);
            context.set(2, 32);
            context.set(5, input.1);
            context.set(7, ring.1);
            context.set(8, overlap.1);
        }

        fn samples(&self, i: usize, n: usize) -> Vec<i16> {
            assert!(n * 2 <= RING * BLOCK_BYTES);
            // SAFETY: the ring.
            unsafe { std::slice::from_raw_parts(self.memory[i][1].0.cast::<i16>(), n) }.to_vec()
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            for (p, _) in self.memory.drain(..).flatten() {
                ApuFree(p.cast());
            }
            assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        }
    }

    /// The title disables a wave while its last frame is decoded, and enables the
    /// next one before that is done: nobody waits, nothing is written for the
    /// disabled one, and the next goes on from it.
    #[test]
    fn a_wave_disabled_in_the_middle_of_a_frame_is_gone_on_from() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut seed = 0x2545_f491_4f6c_dd1d;
        let frames: Vec<Vec<u8>> = (0..4).map(|_| loud_frame(&mut seed)).collect();
        let whole = {
            let (mut decoder, mut pcm) = (xma::Decoder::new(1, 48_000), Vec::new());
            for f in &frames {
                decoder.decode(&packed(f), f.len(), &mut pcm).unwrap();
            }
            pcm
        };
        let rig = Rig::new(2);
        for _ in 0..3 {
            rig.set_up(0, &frames[..2]);
            rig.set_up(1, &frames[2..]);
            // The decoding thread stays out.
            let pass = lock(&PASS);
            xma().enable(0);
            let next = |x: &Xma| {
                let mut slot = lock(&x.voices[0]);
                let voice = slot.as_mut().unwrap();
                (voice.name, fill(rig.context(0), voice).unwrap())
            };
            let (_, mut job) = next(&xma());
            job.run();
            {
                let x = xma();
                let mut slot = lock(&x.voices[0]);
                assert!(job.finish(rig.context(0), slot.as_mut().unwrap()));
            }
            let (name, mut job) = next(&xma());
            // SAFETY: both overlap buffers.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rig.memory[0][2].0,
                    rig.memory[1][2].0,
                    OVERLAP_BYTES,
                );
            }
            xma().disable(0);
            xma().enable(1);
            assert_eq!(
                lock(&xma().voices[1]).as_ref().unwrap().before,
                Some(name),
                "it waits for that decoder"
            );
            job.run();
            job.leave(name);
            drop(pass);
            xma().pump();
            let n = 2 * xma::FRAME_SAMPLES;
            assert!(rig.samples(1, n) == whole[n..], "not the same samples");
            xma().disable(1);
        }
    }

    /// Both ways of locking fill the rings with the same samples.
    #[test]
    fn a_split_pass_writes_what_a_whole_one_does() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let rig = Rig::new(3);
        let frames: Vec<Vec<Vec<u8>>> = (0..3)
            .map(|_| (0..4).map(|_| loud_frame(&mut seed)).collect())
            .collect();
        let play = |split: bool| {
            let pass = lock(&PASS);
            for (i, f) in frames.iter().enumerate() {
                rig.set_up(i, f);
                xma().enable(i as u32);
            }
            for i in 0..3 {
                assert!(pump(rig.context(i), &xma().voices[i], split));
            }
            drop(pass);
            let out: Vec<_> = (0..3)
                .map(|i| {
                    let words: Vec<u32> = [0, 1, 2, 4, 9].map(|w| rig.context(i).get(w)).into();
                    (rig.samples(i, RING * SAMPLES_PER_BLOCK), words)
                })
                .collect();
            (0..3).for_each(|i| xma().disable(i));
            out
        };
        let (whole, split) = (play(false), play(true));
        assert!(whole == split && whole[0].0.iter().any(|&s| s != 0));
    }

    /// Commands to voices that are being decoded. Run alone, once for each
    /// `VICTORY_XMA_SPLIT_LOCK`, with `VICTORY_W20B_BGCPU_OPT=0`:
    /// `--release -- --ignored --nocapture bench_xma_commands`.
    #[test]
    #[ignore = "a benchmark"]
    fn bench_xma_commands() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use std::time::Duration;
        const VOICES: usize = 64;
        let _serial = lock(&CONTEXT_TESTS);
        let mut seed = 0x2545_f491_4f6c_dd1d;
        let rig = Rig::new(VOICES);
        for i in 0..VOICES {
            let frames: Vec<Vec<u8>> = (0..4).map(|_| loud_frame(&mut seed)).collect();
            rig.set_up(i, &frames);
            // Plays its four frames for ever.
            let context = rig.context(i);
            context.set_field(0, 12, 8, 255);
            context.set_field(1, 12, 2, 3);
            context.set(3, 32);
            context.set(4, 32 + 3 * 1200);
        }
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let submit = unsafe { (*acp).vtable.submit };
        let at = acp as usize;
        let send = move |command: u32, words: &[u32]| {
            submit(at as *mut Acp, command, 0, 0, words.as_ptr().cast(), 0);
        };
        (0..VOICES as u32).for_each(|i| send(ENABLE_XMA, &[i]));
        for threads in [1usize, 6, 8] {
            let stop = AtomicBool::new(false);
            let mut took: Vec<u32> = std::thread::scope(|s| {
                let all: Vec<_> = (0..threads)
                    .map(|t| {
                        let stop = &stop;
                        s.spawn(move || {
                            let mut took = Vec::new();
                            let mut i = t;
                            while !stop.load(Relaxed) {
                                i = (i + 7) % VOICES;
                                let from = Instant::now();
                                send(ADVANCE_XMA_READ, &[i as u32, 8]);
                                took.push(from.elapsed().as_nanos() as u32);
                                std::thread::sleep(Duration::from_micros(20));
                            }
                            took
                        })
                    })
                    .collect();
                std::thread::sleep(Duration::from_secs(3));
                stop.store(true, Relaxed);
                all.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            took.sort_unstable();
            let us = |p: usize| f64::from(took[(took.len() - 1) * p / 1000]) / 1000.0;
            let sum: f64 = took.iter().map(|&t| f64::from(t)).sum();
            eprintln!(
                "split={} threads={threads}: {} commands, mean {:.2} us, p50 {:.2}, p99 {:.2}, p99.9 {:.2}, longest {:.2}",
                split_lock(),
                took.len(),
                sum / took.len() as f64 / 1000.0,
                us(500),
                us(990),
                us(999),
                us(1000)
            );
        }
        (0..VOICES as u32).for_each(|i| send(DISABLE_XMA, &[i]));
        // SAFETY: created above.
        unsafe { ((*acp).vtable.release)(acp) };
    }

    /// What a frame takes from the heap, found in the cache.
    #[test]
    #[ignore = "a measurement"]
    fn serial_xma_frame_allocs_bench() {
        let rig = Rig::new(1);
        let mut seed = 77;
        let frames: Vec<_> = (0..2).map(|_| loud_frame(&mut seed)).collect();
        let (mut best, mut n) = (f64::MAX, [0; 2]);
        for _ in 0..200 {
            rig.set_up(0, &frames);
            let pass = lock(&PASS);
            xma().enable(0);
            drop(pass);
            let t = Instant::now();
            n = crate::modules::xmem::heap_count::counted(|| xma().pump());
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
            xma().disable(0);
        }
        eprintln!(
            "bench xma: a pass over a voice of 2 frames: {} blocks, {} bytes, {best:.1} us",
            n[0], n[1]
        );
    }

    /// The cache's keys are those of [`chain::Follow::next`], whatever a packet's
    /// length, and take no memory.
    #[test]
    fn keys_are_the_followers_own() {
        let bytes: Vec<u8> = (0..5000u32).map(|i| ((i * 7919) >> 3) as u8).collect();
        let mut follow = chain::Follow::default();
        assert_eq!(next_key(&follow, &bytes, 1, true), None, "no chain");
        follow.restart(xma_seed(2, 48_000), true);
        for n in (0..700).chain([1023, 1024, 1025, 1275, 4095, 4096, 5000]) {
            let key = next_key(&follow, &bytes[..n], n as u64, true);
            assert!(key.is_some());
            assert_eq!(key, follow.next(&bytes[..n], n as u64, true), "{n} bytes");
            follow.owe(&bytes[..n], n as u64, key.unwrap());
        }
        assert_eq!(next_key(&follow, &bytes, 1, false), None, "off");
        let [n, _] = crate::modules::xmem::heap_count::counted(|| {
            (0..100).for_each(|x| _ = next_key(&follow, &bytes[..WHOLE_MOST], x, true));
        });
        assert_eq!(n, 0);
    }

    #[test]
    fn full_message_queues_count_drops() {
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 16, 2), S_OK);
        let mask = COMMAND_COMPLETED;
        assert_eq!(
            (m.submit)(
                acp,
                REGISTER_MESSAGES,
                0,
                u32::MAX,
                (&raw const mask).cast(),
                0
            ),
            S_OK
        );
        for id in 1..=4 {
            assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
        }
        assert_eq!((m.message_count)(acp), 2);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
        assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
        assert!((m.pop_message)(acp, &mut message));
        let dropped = message.dropped;
        assert_eq!(dropped, 2);
        (m.release)(acp);
    }

    #[test]
    fn startup_as_fmod_does_it() {
        let _serial = lock(&CONTEXT_TESTS);
        // Context arrays: rate conversion, DMA and XMA.
        let mut request = ShapeContexts {
            counts: [0x200, 0, 0, 0x400, 0x200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(size_of::<ShapeContexts>(), 0x60);
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let arrays = request.arrays;
        assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
        assert!(arrays[1].is_null());
        // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
        unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

        // Connect, register every message but frame starts, then wait for
        // the registration to be acknowledged.
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
        let mask = 0xfe_u32;
        let data = (&raw const mask).cast();
        assert_eq!(
            (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
            S_OK
        );
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message));
        let (kind, dropped) = (message.kind, message.dropped);
        assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
        assert_eq!(
            u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
            1
        );
        assert!(!(m.pop_message)(acp, &mut message));
        assert_eq!((m.disconnect)(acp), S_OK);
        assert_eq!((m.message_count)(acp), 1, "disconnected");
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }
}
