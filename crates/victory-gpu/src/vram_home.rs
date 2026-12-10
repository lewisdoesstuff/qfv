//! Step 2 (`inplace/STEP2.md`): class C in the card's memory
//! (`VICTORY_VRAM_HOME=1`; `=verify` too, with the counts below said; off
//! by default).
//!
//! Class C is the title's write-combined private memory of 2 MiB pages
//! (one 2.2 GB reservation in mission 1, reserved and committed at once by
//! our xmem at an address of our choosing). With the switch, xmem asks
//! [`reserve`] first: a GPU_UPLOAD heap of the whole size is made and its
//! buffer mapped, inside the address-space squeeze (`crate::squeeze`), so
//! that the mapping lands at a free address we chose; that address is what
//! the title gets. The title's memory is then the card's memory, seen by
//! the CPU through the BAR: CPU writes at 17-20 GB/s, the card at its own
//! speed, and no copy between (the console's one memory). Host copies of
//! title buffers there are made in place on the arena's buffer
//! (`Shadow::placed`: nothing refreshed, copied back, compared or watched;
//! J4 and gates G1-G7 in STEP2.md).
//!
//! - The first heap made inside a squeeze stalls the driver 11-20 s once
//!   per process: [`warm`] pays it at device creation, before the title
//!   allocates (J4).
//! - Not placed (no free range, `Map()` elsewhere after the tries): xmem
//!   reserves as before and class C is what it was. Nothing is half made.
//! - Zeroed: the heap is made without `CREATE_NOT_ZEROED` (G2).
//! - CPU reads of the mapping are uncached: plain loads 76 MB/s, streaming
//!   loads (MOVNTDQA) 6.5 GB/s a thread (G6). Our reads of title memory
//!   there go through [`copy_from`]; the title's own cannot be seen (the
//!   mapping takes neither no-access nor the guard bit, G3) and J2 found
//!   none (run 697: 0.000 MB a frame of fetches for title reads).
//! - Read-only does take (G3), so the watch's guards still see the title's
//!   writes to textures there (the write watch cannot).
//! - shortcut: the arena lives as long as the process. A title free of the
//!   reservation is not seen (as for any reservation).

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// `VICTORY_VRAM_HOME`: 0 off, 1 on, 2 on with the verify counts.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    // On by default (landed 11-29; runs 708-711: copied bytes -12 MB/f,
    // preparing -3.2 ms, the cinematic -8 ms, the world within noise);
    // `=0` off, `=verify` adds the diagnostics' checks.
    *MODE.get_or_init(|| match std::env::var("VICTORY_VRAM_HOME").as_deref() {
        Ok("0") => 0,
        Ok("verify") | Ok("2") => 2,
        _ => 1,
    })
}

pub(crate) fn on() -> bool {
    mode() != 0
}

/// Whether the title's bits ask for class C: write-combined, 2 MiB pages
/// without the 64 KiB-page bit, committed at once (`watch`'s rule for
/// lazy copy-back of private memory, plus the commit).
pub fn class_c(protect: u32, kind: u32) -> bool {
    const WRITECOMBINE: u32 = 0x400;
    const PAGES_64K: u32 = 0x2040_0000;
    const MEM_COMMIT: u32 = 0x1000;
    protect & WRITECOMBINE != 0 && kind & PAGES_64K == 0x2000_0000 && kind & MEM_COMMIT != 0
}

/// What an arena is the home of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Class C, at an address of our choosing ([`reserve`]).
    ClassC,
    /// Stage 1's P-C (`VICTORY_RING_HOME`): the title's 0x8404 ring, at the
    /// title's own address, carved from its placeholder ([`ring_place`]).
    Ring,
}

/// `VICTORY_RING_HOME` (launch time, on; `=0` off): the 0x8404 ring split
/// off a placeholder, with the rest of its reservation, is an arena in the
/// PC's memory at its own address, shared with the card ([`make_system`];
/// stage 1, P-C; `stage3-section-views-2026-11-30.md` §4). xmem carves the
/// placeholder and asks [`ring_place`]; every reader of home memory covers
/// it as it covers class C. Runs 811-814 (house, release): 3.5 ms a frame
/// less, the card 2.6 ms more.
pub fn ring_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RING_HOME").is_none_or(|v| v != "0"))
}

/// Bumped at every arena placed: what was built over the arenas
/// ([`arenas_for_windows`]) is built again when it moves.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Our streaming reads of the ring's arena ([`copy_from`]), bytes since the
/// last line (U3 is the title's own).
static RING_READ: AtomicU64 = AtomicU64::new(0);

/// Host copies asked over part of the ring's arena, not inside it, since the
/// start ([`placed`]): should stay 0.
static RING_STRADDLED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn arenas_generation() -> u64 {
    GENERATION.load(Relaxed)
}

/// Every arena's buffer, title address, bytes and kind, class C first (for
/// stage 2a's windows: buffer byte = title address - `at`).
pub(crate) fn arenas_for_windows() -> Vec<(ID3D12Resource, usize, usize, Kind)> {
    let arenas = ARENAS.read().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<_> = arenas
        .iter()
        .map(|a| (a.buffer.clone(), a.at, a.len, a.kind))
        .collect();
    out.sort_by_key(|a| (a.3 == Kind::Ring, a.1));
    out
}

struct Arena {
    at: usize,
    len: usize,
    kind: Kind,
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
    gpu: u64,
    /// A second buffer over the same heap (buffers alias freely), only ever
    /// a copy source: it comes to COPY_SOURCE from COMMON in any list,
    /// whatever `buffer` is in there ([`reader`]).
    reader: Option<ID3D12Resource>,
    /// A third, only ever a copy destination (`crate::home_consts`): the
    /// title's buffer copies into class C done on the card. COMMON to
    /// COPY_DEST and back around each copy, whatever the others are in.
    writer: Option<ID3D12Resource>,
}

// SAFETY: D3D12 objects are free-threaded; the rest is plain data.
unsafe impl Send for Arena {}
// SAFETY: as above.
unsafe impl Sync for Arena {}

static ARENAS: RwLock<Vec<Arena>> = RwLock::new(Vec::new());

/// `VICTORY_RECORD_BUFFERS` (`crate::record_windows`): the first class C
/// arena's buffer, title address and bytes, and how many class C arenas
/// there are (the shaders' windows cover one). The ring's arena (S1,
/// system memory) has its own windows ([`arenas_for_windows`]).
pub(crate) fn arena_for_windows() -> Option<(ID3D12Resource, u64, u64, usize)> {
    let arenas = ARENAS.read().unwrap_or_else(|e| e.into_inner());
    let class_c = || arenas.iter().filter(|a| a.kind == Kind::ClassC);
    let a = class_c().min_by_key(|a| a.at)?;
    Some((
        a.buffer.clone(),
        a.at as u64,
        a.len as u64,
        class_c().count(),
    ))
}
/// The lowest start and highest end of the arenas (a quick no).
static LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static HI: AtomicUsize = AtomicUsize::new(0);
/// The same of the class C arenas alone ([`class_c_inside`]).
static CLO: AtomicUsize = AtomicUsize::new(usize::MAX);
static CHI: AtomicUsize = AtomicUsize::new(0);
/// The same of the ring's arena ([`ring_holds`]; arenas are never let go).
static RLO: AtomicUsize = AtomicUsize::new(usize::MAX);
static RHI: AtomicUsize = AtomicUsize::new(0);

/// Counts since the start: arenas placed, refused; their bytes; the warm
/// heap's milliseconds; placement milliseconds; copies made in place;
/// streaming bytes by site ([`Site`]).
/// What we ask Windows about memory (`Ask`), at an address in home memory:
/// each would walk the arena's 2.2 GB run of pages (4.4 ms a VirtualQuery,
/// run 700). Should stay 0 in the world.
pub(crate) enum Ask {
    Query,
    WorkingSet,
    WriteWatch,
    /// VirtualProtect: refused on home memory (its pages are
    /// READWRITE|WRITECOMBINE, and READONLY is error 87), ~3 ms a call.
    Protect,
    /// Anything else over its pages (VirtualAlloc, VirtualUnlock).
    Other,
}

static ASKED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Home textures (`crate::texture`, read by streaming loads and hashed at
/// every refresh, since home memory cannot be watched): refreshes, bytes,
/// microseconds reading and hashing, re-detiles (the hash changed) and
/// microseconds detiling.
static TEXTURES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Plain reads of home memory (a load of the card's memory across the bus
/// at 34-42 MB/s, offline `read_speed_of_home_memory`; streaming loads
/// 450-590 MB/s): calls and bytes, by the read paths that should send it to
/// [`copy_from`] instead (`host::read_into`'s fallbacks, the kernel's copy,
/// `plaincopy`). Should stay 0.
static PLAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Streaming reads of home memory through `host::read_into` and `plaincopy`,
/// by their caller: (file, line) -> (reads, bytes) since the last line.
static CALLERS: std::sync::Mutex<Vec<((&'static str, u32), u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// Notes a streaming read of `len` bytes of home memory for `at`'s caller.
#[cold]
pub(crate) fn read_by(at: &'static std::panic::Location<'static>, len: usize) {
    let key = (at.file(), at.line());
    let mut callers = CALLERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = callers.iter_mut().find(|c| c.0 == key) {
        c.1 += 1;
        c.2 += len as u64;
    } else if callers.len() < 256 {
        callers.push((key, 1, len as u64));
    }
}

/// Counts a plain read of `[at, at + len)` if any of it is home memory.
#[inline]
#[track_caller]
pub(crate) fn plain_read(at: usize, len: usize) {
    if touches(at, len) {
        PLAIN[0].fetch_add(1, Relaxed);
        PLAIN[1].fetch_add(len as u64, Relaxed);
        said_where(std::panic::Location::caller());
    }
}

/// A home texture's refresh: `bytes` read and hashed in `us` µs, and
/// detiled in `detile_us` µs if its hash changed (`detiled`).
pub(crate) fn texture(bytes: usize, us: u64, detiled: bool, detile_us: u64) {
    TEXTURES[0].fetch_add(1, Relaxed);
    TEXTURES[1].fetch_add(bytes as u64, Relaxed);
    TEXTURES[2].fetch_add(us.saturating_sub(detile_us), Relaxed);
    TEXTURES[3].fetch_add(detiled as u64, Relaxed);
    TEXTURES[4].fetch_add(detile_us, Relaxed);
}

/// What VirtualQuery says of the arena's first page, asked once when it is
/// placed: its pages are all alike, so any address in it is answered from
/// this without the 4.4 ms walk (`victory-hle`'s `XMemVirtualQuery`).
/// Fields: allocation base, allocation protect, state, protect, type.
static FIRST_PAGE: RwLock<Vec<(usize, usize, [usize; 5])>> = RwLock::new(Vec::new());

/// VirtualQuery's answer for `at` in home memory, without asking: (base
/// address, allocation base, allocation protect, region size, state,
/// protect, type); `None` outside it.
pub fn query(at: usize) -> Option<[usize; 7]> {
    if at < LO.load(Relaxed) || at >= HI.load(Relaxed) {
        return None;
    }
    let pages = FIRST_PAGE.read().unwrap_or_else(|e| e.into_inner());
    let &(from, to, [base, protect0, state, protect, kind]) =
        pages.iter().find(|&&(from, to, _)| from <= at && at < to)?;
    let page = at & !0xfff;
    let _ = from;
    Some([page, base, protect0, to - page, state, protect, kind])
}

/// Notes the arena `[at, at + len)`'s first page as Windows answers it.
fn note_first_page(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data, a valid out pointer.
    let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { VirtualQuery(at as *const _, &mut i, size_of_val(&i)) } == 0 {
        return;
    }
    if i.RegionSize < len {
        // Not alike all through: leave it to Windows.
        tracing::warn!(
            at,
            len,
            run = i.RegionSize,
            "VRAM home: the arena's pages are not all alike; VirtualQuery is asked"
        );
        return;
    }
    FIRST_PAGE.write().unwrap_or_else(|e| e.into_inner()).push((
        at,
        at + len,
        [
            i.AllocationBase as usize,
            i.AllocationProtect as usize,
            i.State as usize,
            i.Protect as usize,
            i.Type as usize,
        ],
    ));
}

/// An address in our own memory, as the query sites hold it.
pub(crate) trait Addr: Copy {
    fn addr(self) -> usize;
}
impl Addr for usize {
    fn addr(self) -> usize {
        self
    }
}
impl<T> Addr for *const T {
    fn addr(self) -> usize {
        self as usize
    }
}
impl<T> Addr for *mut T {
    fn addr(self) -> usize {
        self as usize
    }
}

/// Counts a question to Windows about the memory at `at` if it is home
/// memory (between the lowest and highest arena; one arena in practice).
#[inline]
#[track_caller]
pub(crate) fn asked(at: impl Addr, how: Ask) {
    let at = at.addr();
    if at >= LO.load(Relaxed) && at < HI.load(Relaxed) {
        ASKED[how as usize].fetch_add(1, Relaxed);
        said_where(std::panic::Location::caller());
    }
}

/// Says once per call site where a question about home memory came from
/// (run 705: 98 VirtualQuery calls from a site not yet known).
#[cold]
fn said_where(at: &'static std::panic::Location<'static>) {
    static SAID: std::sync::Mutex<Vec<(&str, u32)>> = std::sync::Mutex::new(Vec::new());
    let key = (at.file(), at.line());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&key) && said.len() < 64 {
        said.push(key);
        tracing::info!(
            "VRAM home: a question to Windows about home memory from {}:{} (said once)",
            at.file(),
            at.line()
        );
    }
}

/// [`asked`] for a range: counted if any of `[at, at + len)` is home memory.
#[inline]
#[track_caller]
pub(crate) fn asked_range(at: impl Addr, len: usize, how: Ask) {
    let at = at.addr();
    if touches(at, len) {
        ASKED[how as usize].fetch_add(1, Relaxed);
        said_where(std::panic::Location::caller());
    }
}

static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const S_PLACED: usize = 0;
const S_REFUSED: usize = 1;
const S_BYTES: usize = 2;
const S_WARM_MS: usize = 3;
const S_PLACE_MS: usize = 4;
const S_IN_PLACE: usize = 5;
const S_STREAMED: usize = 6;
/// The arena's residency priority: 0 normal (not asked), 1 asked and refused, 2 the maximum.
const S_PRIORITY: usize = 11;

/// Where a streaming read of home memory came from.
#[derive(Clone, Copy)]
pub(crate) enum Site {
    /// `host::copy_mapped`.
    CopyMapped = 0,
    /// A texture's refresh, hash or detile (`crate::texture`).
    Texture = 1,
    /// A draw's CPU read of title memory (`crate::draw`).
    Draw = 2,
    /// Anything else.
    #[cfg_attr(not(test), allow(dead_code))]
    Other = 3,
    /// `host::read_into` and `plaincopy` (texture read-backs' landings,
    /// fills of upload memory).
    ReadInto = 4,
}
const SITE_NAMES: [&str; 5] = [
    "the kernel's copy",
    "textures",
    "draws",
    "other",
    "read_into",
];

/// A GPU_UPLOAD heap of `len` bytes, a buffer over all of it, mapped: the
/// heap, the buffer, and where the mapping is.
fn make(device: &ID3D12Device, len: u64) -> Option<((ID3D12Heap, ID3D12Resource), usize)> {
    make_in(
        device,
        len,
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        },
    )
}

/// [`make`] in the PC's memory, write-back (shaders read and write it, as
/// `Host::shared_buffer`'s): the ring's arena. The title's reads of it run
/// at the speed of cached memory (run 805: in the card's memory, uncached,
/// they doubled the frame), the card reading it across the bus. As the
/// console's one memory, from the other side.
fn make_system(device: &ID3D12Device, len: u64) -> Option<((ID3D12Heap, ID3D12Resource), usize)> {
    make_in(
        device,
        len,
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
    )
}

fn make_in(
    device: &ID3D12Device,
    len: u64,
    properties: D3D12_HEAP_PROPERTIES,
) -> Option<((ID3D12Heap, ID3D12Resource), usize)> {
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation; zeroed (no CREATE_NOT_ZEROED).
    unsafe {
        device
            .CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: len,
                    Properties: properties,
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                },
                &mut heap,
            )
            .ok()?;
    }
    let heap = heap?;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer over all of our heap.
    unsafe {
        device
            .CreatePlacedResource(
                &heap,
                0,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
            .ok()?;
    }
    let buffer = buffer?;
    let mut p = std::ptr::null_mut();
    // SAFETY: mapping a CPU-visible buffer of ours, for good.
    unsafe { buffer.Map(0, None, Some(&mut p)).ok()? };
    Some(((heap, buffer), p as usize))
}

/// A buffer of `len` bytes over all of `heap`, made in the common state.
fn buffer_on(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    len: u64,
    what: &'static str,
) -> Option<ID3D12Resource> {
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer over all of our heap.
    unsafe {
        device
            .CreatePlacedResource(
                heap,
                0,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
            .ok()?;
    }
    if let Some(b) = &buffer {
        crate::host::name(b, || format!("VRAM home: the arena's {what}"));
    }
    buffer
}

/// For a card copy out of home memory `[at, at + len)` (all of it in one
/// arena): the arena's reader buffer and the offset of `at` in it. The
/// card reads its own memory; the CPU never does (`crate::texback`).
pub(crate) fn reader(at: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
    if !inside(at, len) {
        return None;
    }
    let arenas = ARENAS.read().unwrap_or_else(|e| e.into_inner());
    let a = arenas
        .iter()
        .find(|a| a.at <= at && at + len <= a.at + a.len)?;
    Some((a.reader.clone()?, (at - a.at) as u64))
}

/// `crate::home_consts`: for a card copy into class C `[at, at + len)` (all
/// of it in one class C arena): the arena's writer buffer and the offset of
/// `at` in it.
pub(crate) fn class_c_writer(at: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
    if !inside(at, len) {
        return None;
    }
    let arenas = ARENAS.read().unwrap_or_else(|e| e.into_inner());
    let a = arenas
        .iter()
        .find(|a| a.kind == Kind::ClassC && a.at <= at && at + len <= a.at + a.len)?;
    Some((a.writer.clone()?, (at - a.at) as u64))
}

/// Whether all of `[at, at + len)` is class C home memory (one arena; not
/// the ring's).
pub(crate) fn class_c_inside(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if at < LO.load(Relaxed) || end > HI.load(Relaxed) {
        return false;
    }
    // `VICTORY_HOME_LEAN`: the class C arenas' own bounds first, without the
    // lock (the ring's arena lies outside them; most asks are of it).
    if crate::home_consts::lean() && (at < CLO.load(Relaxed) || end > CHI.load(Relaxed)) {
        return false;
    }
    ARENAS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|a| a.kind == Kind::ClassC && a.at <= at && end <= a.at + a.len)
}

/// At the host device's making: the driver's stall at the first heap made
/// inside a squeeze, paid now with a throwaway heap (J4: 11-20 s once per
/// process; every placement after it 0.1-0.4 s).
pub(crate) fn warm(device: &ID3D12Device) {
    if !on() && !ring_on() {
        return;
    }
    let started = std::time::Instant::now();
    const WARM: usize = 64 << 20;
    let Some(at) = crate::squeeze::target(WARM, 4 << 30, 1 << 37) else {
        tracing::warn!("VRAM home: no free range to warm the driver in");
        return;
    };
    let squeezed = crate::squeeze::squeeze(at, WARM, WARM);
    let made = make(device, WARM as u64);
    drop(squeezed);
    drop(made);
    let ms = started.elapsed().as_millis() as u64;
    STATS[S_WARM_MS].store(ms, Relaxed);
    tracing::info!(
        "VRAM home (VICTORY_VRAM_HOME): the driver warmed for placed heaps in {ms} ms (a throwaway 64 MiB heap inside a squeeze)"
    );
}

/// xmem, for a class C reservation ([`class_c`]) of `size` bytes the title
/// lets us place in `[lowest, highest]`: the address of an arena placed
/// for it, or `None` (then reserved as before).
pub fn reserve(size: usize, lowest: usize, highest: usize) -> Option<usize> {
    #[cfg(feature = "vk")]
    if crate::vk_arenas::active() {
        return crate::vk_arenas::place_class_c(size, lowest, highest);
    }
    if !on() || size == 0 {
        return None;
    }
    let device = crate::host::host()?.device.clone();
    place_on(&device, size, lowest, highest)
}

/// Tests: an arena of `len` bytes in the PC's memory, as S1's ring (stage
/// 2a's ring windows, cpath 11-30).
#[cfg(test)]
pub(crate) fn place_ring_for_tests(len: usize) -> Option<usize> {
    // As S1's ring (`ring_place`): system memory at an address the
    // squeeze gives, not the title's placeholder.
    let device = crate::host::host()?.device.clone();
    let len = len.next_multiple_of(2 << 20);
    let at = crate::squeeze::target(len, 4 << 30, 1 << 37)?;
    place_at(&device, at, len, Kind::Ring, std::time::Instant::now()).then_some(at)
}

/// Tests: an arena of `len` bytes on the host device, as [`reserve`]
/// places one for class C (cpath 11-29, the flip harness over home memory).
#[cfg(test)]
pub(crate) fn place_for_tests(len: usize) -> Option<usize> {
    let device = crate::host::host()?.device.clone();
    place_on(&device, len, 4 << 30, (1 << 37) - 1)
}

/// [`reserve`] on `device`, switch or not.
fn place_on(device: &ID3D12Device, size: usize, lowest: usize, highest: usize) -> Option<usize> {
    let len = size.next_multiple_of(2 << 20);
    let from = lowest.max(4 << 30);
    let to = highest.saturating_add(1).min(1 << 37);
    let started = std::time::Instant::now();
    let Some(at) = crate::squeeze::target(len, from, to) else {
        STATS[S_REFUSED].fetch_add(1, Relaxed);
        tracing::warn!(
            size,
            "VRAM home: no free range for class C; reserved as before"
        );
        return None;
    };
    place_at(device, at, len, Kind::ClassC, started).then_some(at)
}

/// stage 1's P-C, for xmem: the title's 0x8404 ring `[at, at + size)`, a hole
/// xmem has just carved out of the title's placeholder, made an arena at
/// exactly that address. False if not placed (xmem then puts the
/// placeholder back).
pub fn ring_place(at: usize, size: usize) -> bool {
    if !ring_on() || size == 0 || at % (64 << 10) != 0 || size % (64 << 10) != 0 {
        return false;
    }
    #[cfg(feature = "vk")]
    if crate::backend::selected() == crate::backend::Backend::Vk {
        static VK_RING_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*VK_RING_ON.get_or_init(|| std::env::var("VICTORY_VK_RING_HOME").as_deref() != Ok("0"))
        {
            return false;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        // SAFETY: `xmem::ring` just released the placeholder at `[at, at + size)`.
        // `MEM_WRITE_WATCH` lets `descriptor.rs` watch the shader-visible
        // descriptor heap inside the ring via hardware PTE dirty bits
        // (`GetWriteWatch`) with zero SEH faults!
        let ptr = unsafe {
            VirtualAlloc(
                at as *mut core::ffi::c_void,
                size,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        if ptr as usize != at {
            if !ptr.is_null() {
                // SAFETY: just allocated above.
                unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
            }
            tracing::warn!(
                at = format_args!("{at:#x}"),
                size,
                got = format_args!("{:#x}", ptr as usize),
                "vk ring home: VirtualAlloc did not land at ring address; as before"
            );
            return false;
        }
        VK_RING[0].store(at, Relaxed);
        VK_RING[1].store(size, Relaxed);
        RLO.fetch_min(at, Relaxed);
        RHI.fetch_max(at + size, Relaxed);
        init_vk_ring_dirty_hub(at, size);
        crate::vk_arenas::global().on_ring_placed(at, size);
        return true;
    }
    let Some(device) = crate::host::host().map(|h| h.device.clone()) else {
        tracing::warn!("ring home: no device yet at the ring's split; as before");
        return false;
    };
    if at + size > 1 << 40 {
        // Stage 2a's records carry 40-bit addresses (cpath).
        tracing::warn!(
            at = format_args!("{at:#x}"),
            size,
            "ring home: the ring lies above 2^40; 2a's windows cannot reach it"
        );
    }
    place_at(&device, at, size, Kind::Ring, std::time::Instant::now())
}

/// Wave 37: Vulkan Class A ring bounds `[at, len]` (zero when not placed).
static VK_RING: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Wave 41: Vulkan Class C `BarArena` ring-tail bounds `[at, len]` (zero when not placed).
static VK_RING_BAR: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Wave 43: Vulkan Class A `InPlace` cached-garlic (`0x2004`) split bounds `[at, len]`.
static VK_RING_CACHED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Wave 43: place the `0x2004` CPU-cached garlic split `[at, at + size)` as a
/// Class A `InPlace` (`VK_EXT_external_memory_host`, cached PC RAM) arena under Vulkan.
/// Opt-in (`VICTORY_VK_RING_CACHED=1`) because the GPU reads `0x2004` heavily enough
/// that PCIe reads stall `pres_khr_ms` (run 1394).
pub fn ring_place_cached(at: usize, size: usize) -> bool {
    #[cfg(feature = "vk")]
    if crate::vk_arenas::active() && std::env::var("VICTORY_VK_RING_CACHED").as_deref() == Ok("1") {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: `xmem::ring::carve_once` just released the placeholder over `[at, at + size)`.
        let got = unsafe {
            VirtualAlloc(
                at as *const std::ffi::c_void,
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if got as usize != at {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                size,
                error = %std::io::Error::last_os_error(),
                "vk ring cached (0x2004): VirtualAlloc at exact address failed"
            );
            return false;
        }
        VK_RING_CACHED[0].store(at, Relaxed);
        VK_RING_CACHED[1].store(size, Relaxed);
        crate::vk_arenas::global().on_ring_placed(at, size);
        return true;
    }
    let _ = (at, size);
    false
}

/// Wave 41: place the `0x8404` ring tail `[at, at + size)` as a Class C `BarArena`
/// (GDDR7 ReBAR VRAM) under Vulkan.
pub fn ring_place_bar(at: usize, size: usize) -> bool {
    #[cfg(feature = "vk")]
    if crate::vk_arenas::active()
        && crate::vk_arenas::class_c_on()
        && std::env::var("VICTORY_VK_RING_BAR").as_deref() != Ok("0")
    {
        if crate::vk_arenas::place_ring_bar(at, size) {
            VK_RING_BAR[0].store(at, Relaxed);
            VK_RING_BAR[1].store(size, Relaxed);
            return true;
        }
    }
    let _ = (at, size);
    false
}

/// Wave 39: `(start, end)` of the Vulkan Class A `MEM_WRITE_WATCH` ring, if placed.
pub(crate) fn vk_ring_bounds() -> Option<(usize, usize)> {
    let len = VK_RING[1].load(Relaxed);
    if len == 0 {
        return None;
    }
    let at = VK_RING[0].load(Relaxed);
    Some((at, at.saturating_add(len)))
}

/// Shared `GetWriteWatch` dirty-page hub for the Vulkan `MEM_WRITE_WATCH` ring.
/// Both `descriptor.rs` (descriptor-heap overlap sync) and `vk_arenas::sync_ring_vram`
/// (contiguous VRAM shadow DMA sync) drain OS dirty bits through this hub so neither
/// consumer ever steals `WRITE_WATCH_FLAG_RESET` dirty bits from the other.
#[cfg(all(windows, feature = "vk"))]
struct RingDirtyHub {
    base: usize,
    len: usize,
    pages: usize,
    desc_dirty: Vec<u64>,
    vram_dirty: Vec<u64>,
    ww_buf: Vec<usize>,
    /// Upper bound `[base, desc_drained_end)` most recently drained by
    /// `query_vk_ring_desc_dirty`, and when it was drained, so an immediately
    /// following `take_vk_ring_vram_dirty_spans` can skip re-scanning `[0..27 MiB)`.
    desc_drained_end: usize,
    desc_drained_at: Option<std::time::Instant>,
    /// The hooks' feed (`VICTORY_VK_HEAP_FEED` / `VICTORY_VK_HEAP_CHECK`;
    /// `crate::heap_feed`), `None` with both off. Its cover (`pool`, `ring`
    /// = this whole ring, or ranges) is what `drain_os_range` need not ask
    /// the kernel about.
    feed: Option<crate::heap_feed::FeedState>,
    /// `VICTORY_VK_DESC_FEED` / `_CHECK` (victory-mem `desc_feed`): inside
    /// the feed's cover the descriptor sync takes exact ranges (`desc_fed`)
    /// and the verifier's rest (`desc_rest`) instead of `desc_dirty` pages.
    desc_fed: Vec<victory_mem::Range>,
    desc_rest: Vec<victory_mem::Range>,
}

/// Ranked `Hub` (T2.3 v2, `victory_vk::lockrank`): its holder's thread id is
/// in the pipe's hang dump. Taken under the submitter's `st` (the release's
/// ring sync); nothing that takes a lower rank is called under it.
#[cfg(all(windows, feature = "vk"))]
static VK_RING_DIRTY_HUB: victory_vk::lockrank::Ranked<Option<RingDirtyHub>> =
    victory_vk::lockrank::Ranked::new(victory_vk::lockrank::Rank::Hub, None);

#[cfg(all(windows, feature = "vk"))]
const RING_OS_PAGE: usize = 4096;

#[cfg(all(windows, feature = "vk"))]
fn init_vk_ring_dirty_hub(at: usize, size: usize) {
    let pages = size.div_ceil(RING_OS_PAGE);
    let words = pages.div_ceil(64);
    let mut g = VK_RING_DIRTY_HUB.lock();
    *g = Some(RingDirtyHub {
        base: at,
        len: size,
        pages,
        desc_dirty: vec![0u64; words],
        vram_dirty: vec![0u64; words],
        ww_buf: vec![0usize; pages.max(1)],
        desc_drained_end: 0,
        desc_drained_at: None,
        feed: crate::heap_feed::FeedState::new(at as u64, size as u64),
        desc_fed: Vec::new(),
        desc_rest: Vec::new(),
    });
}

#[cfg(all(windows, feature = "vk"))]
impl RingDirtyHub {
    fn drain_os_range(&mut self, from: usize, to: usize) {
        let f = (from & !(RING_OS_PAGE - 1)).max(self.base);
        let t = to
            .saturating_add(RING_OS_PAGE - 1)
            .min(self.base.saturating_add(self.len))
            & !(RING_OS_PAGE - 1);
        if f >= t {
            return;
        }
        let Some(mut feed) = self.feed.take() else {
            self.ww_range(f, t, None);
            return;
        };
        // The heap feed (`crate::heap_feed`): the kernel is asked about the
        // parts the plan says (all of it unless the feed covers some), the
        // fed pages are marked, and the check compares.
        let (f, t) = if feed.wants_full() {
            (self.base, self.base + self.len)
        } else {
            (f, t)
        };
        let plan = feed.plan(f as u64, t as u64);
        // The descriptor sync's use of the feed: the page marks this drain
        // makes in the cover are undone below (it takes ranges there).
        let desc_snap = victory_mem::desc_feed::desc_wanted().then(|| self.desc_dirty.clone());
        let mut os = Vec::new();
        for a in &plan.ask {
            let keep = plan.keep_os_pages.then_some(&mut os);
            self.ww_range(a.start as usize, a.end as usize, keep);
        }
        let mut again = Vec::new();
        feed.take(
            &plan,
            (f as u64, t as u64),
            self.pages,
            &mut self.desc_dirty,
            &mut self.vram_dirty,
            |r| again.push(r),
        );
        let lost = !again.is_empty() || feed.last_lost();
        for r in again {
            self.ww_range(r.start as usize, r.end as usize, Some(&mut os));
        }
        if let Some(snap) = desc_snap
            && let Some(split) = feed.desc_split(&plan, &os, lost)
        {
            for c in feed.cover() {
                let p0 = ((c.start - self.base as u64) / RING_OS_PAGE as u64) as usize;
                let p1 =
                    (((c.end - self.base as u64) / RING_OS_PAGE as u64) as usize).min(self.pages);
                victory_mem::desc_feed::restore_bits(&mut self.desc_dirty, &snap, p0, p1);
            }
            self.desc_fed.extend(split.fed);
            self.desc_rest.extend(split.rest);
            for v in [&mut self.desc_fed, &mut self.desc_rest] {
                if v.len() > 4096 {
                    victory_mem::heap_feed::coalesce(v, 0);
                }
            }
        }
        if plan.keep_os_pages {
            feed.note_rest(&os);
            // SAFETY: `[base, base + len)` is the ring's own committed
            // `MEM_WRITE_WATCH` allocation, never let go.
            unsafe { feed.check(&os) };
        }
        feed.report();
        self.feed = Some(feed);
    }

    /// `GetWriteWatch` (with reset) over `[f, t)` (OS-page aligned, inside
    /// the ring): every page written is marked in both bitmaps, and its index
    /// pushed to `os` if given.
    fn ww_range(&mut self, f: usize, t: usize, mut os: Option<&mut Vec<usize>>) {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        if f >= t {
            return;
        }
        let max_pages = (t - f) / RING_OS_PAGE;
        let mut count = max_pages.min(self.ww_buf.len());
        let mut gran = 0u32;
        // SAFETY: `[f, t)` lies inside our `MEM_WRITE_WATCH` ring;
        // `ww_buf` has `pages` slots of `usize` (same layout as `*mut c_void`).
        let rc = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                f as *const core::ffi::c_void,
                t - f,
                self.ww_buf.as_mut_ptr() as *mut *mut core::ffi::c_void,
                &mut count,
                &mut gran,
            )
        };
        if rc != 0 || count == 0 {
            return;
        }
        let step_pages = (gran as usize).max(RING_OS_PAGE) / RING_OS_PAGE;
        for &pa in &self.ww_buf[..count] {
            if pa < self.base {
                continue;
            }
            let p0 = (pa - self.base) / RING_OS_PAGE;
            let p1 = (p0 + step_pages).min(self.pages);
            for p in p0..p1 {
                let w = p >> 6;
                let bit = 1u64 << (p & 63);
                self.desc_dirty[w] |= bit;
                self.vram_dirty[w] |= bit;
            }
            if let Some(os) = os.as_deref_mut() {
                os.extend(p0..p1);
            }
        }
    }

    fn drain_os(&mut self) {
        self.drain_os_range(self.base, self.base.saturating_add(self.len));
    }
}

/// Wave 119: when `VICTORY_VK_RING_SINGLE_WW` is on (default ON),
/// `sync_heaps_vk`'s `GetWriteWatch` drains the entire `[0..174 MiB)` ring once
/// per ECL (populating both `desc_dirty` and `vram_dirty`), so the immediately
/// following `take_vk_ring_vram_dirty_spans` in the same ECL skips its second
/// kernel `GetWriteWatch` syscall completely.
#[cfg(all(windows, feature = "vk"))]
fn ring_single_ww() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_SINGLE_WW").map_or(true, |v| v.trim() != "0"))
}

/// Drains OS write-watch bits and reports dirty ranges overlapping `[o_from, o_to)`
/// to `descriptor.rs`, clearing only `desc_dirty` for those pages (leaving `vram_dirty` intact).
/// When `drain_full` is true (called on ECL entry after the title has closed the
/// command list) and `VICTORY_VK_RING_SINGLE_WW` is enabled, drains the entire
/// ring in one `GetWriteWatch` syscall so `take_vk_ring_vram_dirty_spans` needs
/// no second syscall in the same ECL.
#[cfg(all(windows, feature = "vk"))]
/// The written ranges of `[o_from, o_to)` for the descriptor sync, each
/// with its kind ([`DESC_PAGE`], [`DESC_FED`], [`DESC_REST`]).
///
/// T2.3 v2 (`STRUCTURAL-REWRITES-PLAN-2026-12-08` §3.2 A6): the ranges are
/// collected under the hub lock and `on_range` runs after it is dropped.
/// The sync's callback takes the descriptor locks (`VIEWS`, the reverse
/// map), while a release on `vk-pipe-submit` takes the hub under the
/// submitter's lock (its ring sync): calling back under the hub was the
/// reverse order (candidate cycle C1).
pub(crate) fn query_vk_ring_desc_dirty(
    o_from: usize,
    o_to: usize,
    drain_full: bool,
    mut on_range: impl FnMut(usize, usize, u8),
) {
    thread_local! {
        /// The ranges of the last query (kept for their capacity).
        static RANGES: std::cell::Cell<Vec<(usize, usize, u8)>> =
            const { std::cell::Cell::new(Vec::new()) };
    }
    if o_from >= o_to {
        return;
    }
    // Taken out (not borrowed): a callback that queries again starts empty.
    let mut ranges = RANGES.with(std::cell::Cell::take);
    ranges.clear();
    collect_vk_ring_desc_dirty(o_from, o_to, drain_full, &mut ranges);
    for &(from, to, kind) in &ranges {
        on_range(from, to, kind);
    }
    RANGES.with(|r| r.set(ranges));
}

/// [`query_vk_ring_desc_dirty`]'s part under the hub lock: the ranges, in
/// the order the callback was called before v2.
#[cfg(all(windows, feature = "vk"))]
fn collect_vk_ring_desc_dirty(
    o_from: usize,
    o_to: usize,
    drain_full: bool,
    out: &mut Vec<(usize, usize, u8)>,
) {
    let mut on_range = |from: usize, to: usize, kind: u8| out.push((from, to, kind));
    let t_lock = std::time::Instant::now();
    let mut g = VK_RING_DIRTY_HUB.lock();
    RING_HUB_WAIT_NS.fetch_add(t_lock.elapsed().as_nanos() as u64, Relaxed);
    let Some(hub) = g.as_mut() else {
        return;
    };
    let ring_end = hub.base.saturating_add(hub.len);
    let t_ww = std::time::Instant::now();
    if drain_full && ring_single_ww() {
        hub.drain_os();
        hub.desc_drained_end = ring_end;
        hub.desc_drained_at = Some(std::time::Instant::now());
        RING_WW[RW_DESC_FULL].fetch_add(1, Relaxed);
        RING_WW_NS[RW_DESC_FULL].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    } else {
        hub.drain_os_range(o_from, o_to);
        if o_from <= hub.base && o_to > hub.base {
            hub.desc_drained_end = o_to.min(ring_end) & !(RING_OS_PAGE - 1);
            hub.desc_drained_at = Some(std::time::Instant::now());
        }
        RING_WW[RW_DESC_RANGE].fetch_add(1, Relaxed);
        RING_WW_NS[RW_DESC_RANGE].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    }
    let f = o_from.max(hub.base);
    let t = o_to.min(ring_end);
    if f >= t {
        return;
    }
    let p_start = (f - hub.base) / RING_OS_PAGE;
    let p_end = (t - hub.base).div_ceil(RING_OS_PAGE).min(hub.pages);
    let w_start = p_start >> 6;
    let w_end = p_end.div_ceil(64);
    for w in w_start..w_end {
        let mut mask = !0u64;
        if w == w_start {
            mask &= !0u64 << (p_start & 63);
        }
        if w + 1 == w_end && (p_end & 63) != 0 {
            mask &= (1u64 << (p_end & 63)) - 1;
        }
        let mut bits = hub.desc_dirty[w] & mask;
        if bits == 0 {
            continue;
        }
        hub.desc_dirty[w] &= !bits;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p = (w << 6) + b;
            let pa = hub.base + p * RING_OS_PAGE;
            let pf = pa.max(f);
            let pt = (pa + RING_OS_PAGE).min(t);
            if pf < pt {
                on_range(pf, pt, DESC_PAGE);
            }
        }
    }
    // The feed's exact ranges (and the verifier's rest) inside `[f, t)`;
    // what lies outside waits for a query over it.
    let within = victory_mem::Range {
        start: f as u64,
        end: t as u64,
    };
    for (v, kind) in [
        (&mut hub.desc_fed, DESC_FED),
        (&mut hub.desc_rest, DESC_REST),
    ] {
        if v.is_empty() {
            continue;
        }
        victory_mem::heap_feed::coalesce(v, 0);
        let inside = victory_mem::desc_feed::intersect(v, &[within]);
        *v = victory_mem::heap_feed::subtract(v, &[within]);
        for r in inside {
            on_range(r.start as usize, r.end as usize, kind);
        }
    }
}

/// vk-take-pin-batch: the ring's write-watch drains by who asked and how
/// (counts and ns since the last [`ring_ww_line`]): the descriptor sync's
/// whole-ring drain (`VICTORY_VK_RING_SINGLE_WW` with the take's narrowing
/// off) or range drain, and the VRAM copy's use of the descriptor drain
/// (no syscall), drain of the rest after it, or whole drain.
#[cfg(all(windows, feature = "vk"))]
const RW_DESC_FULL: usize = 0;
#[cfg(all(windows, feature = "vk"))]
const RW_DESC_RANGE: usize = 1;
#[cfg(all(windows, feature = "vk"))]
const RW_VRAM_CACHED: usize = 2;
#[cfg(all(windows, feature = "vk"))]
const RW_VRAM_REST: usize = 3;
#[cfg(all(windows, feature = "vk"))]
const RW_VRAM_FULL: usize = 4;
#[cfg(all(windows, feature = "vk"))]
static RING_WW: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(all(windows, feature = "vk"))]
static RING_WW_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// vk-sync-page-fast: ns the descriptor sync's queries waited for the hub
/// lock (a VRAM copy's whole-ring drain holds it), since the last line.
#[cfg(all(windows, feature = "vk"))]
static RING_HUB_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// The ring drains since the last call, for the descriptor sync's 10 s line:
/// `desc=full/range vram=cached/rest/full`, each `count:ms`.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn ring_ww_line() -> String {
    let c: [u64; 5] = std::array::from_fn(|i| RING_WW[i].swap(0, Relaxed));
    let ms: [f64; 5] = std::array::from_fn(|i| RING_WW_NS[i].swap(0, Relaxed) as f64 / 1e6);
    let hub_wait = RING_HUB_WAIT_NS.swap(0, Relaxed) as f64 / 1e6;
    format!(
        "desc=full {}:{:.0}ms/range {}:{:.0}ms vram=cached {}:{:.0}ms/rest {}:{:.0}ms/full {}:{:.0}ms desc_hub_wait={:.0}ms",
        c[0], ms[0], c[1], ms[1], c[2], ms[2], c[3], ms[3], c[4], ms[4], hub_wait
    )
}

/// A whole written page (the write watch's, or outside the feed's cover).
pub(crate) const DESC_PAGE: u8 = 0;
/// An exact range the heap feed announced (`VICTORY_VK_DESC_FEED`).
pub(crate) const DESC_FED: u8 = 1;
/// The verifier's rest: written bytes no held range covers
/// (`VICTORY_VK_DESC_FEED_CHECK`); a record that changed there is reported.
pub(crate) const DESC_REST: u8 = 2;

/// Clears any cached `RING_SINGLE_WW` drain at the end of an ECL so a held-back
/// graphics ECL can never leave `desc_drained_end` armed for a subsequent ECL
/// on another queue (which would skip `GetWriteWatch` and read stale dynamic
/// ring buffers).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn clear_vk_ring_ww_cache() {
    let mut g = VK_RING_DIRTY_HUB.lock();
    if let Some(hub) = g.as_mut() {
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
    }
}

/// Drains OS write-watch bits and returns coalesced `(offset_from_ring_base, byte_len)`
/// dirty spans for the contiguous VRAM ring shadow, clearing `vram_dirty` (leaving `desc_dirty` intact).
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn take_vk_ring_vram_dirty_spans() -> Vec<(u64, u64)> {
    let mut g = VK_RING_DIRTY_HUB.lock();
    let Some(hub) = g.as_mut() else {
        return Vec::new();
    };
    let skip_desc_ww = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_RING_SKIP_DESC_WW").map_or(true, |v| v != "0"))
    };
    let end = hub.base.saturating_add(hub.len);
    let t_ww = std::time::Instant::now();
    let path = if ring_single_ww()
        && hub.desc_drained_end >= end
        && hub
            .desc_drained_at
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(10))
    {
        // Already drained the entire `[0..174 MiB)` ring on this ECL entry in
        // `query_vk_ring_desc_dirty`; consume `vram_dirty` with zero syscall!
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
        RW_VRAM_CACHED
    } else if skip_desc_ww
        && hub.desc_drained_end > hub.base
        && hub.desc_drained_end < end
        && hub
            .desc_drained_at
            .is_some_and(|t| t.elapsed() < std::time::Duration::from_micros(250))
    {
        let start = hub.desc_drained_end;
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
        hub.drain_os_range(start, end);
        RW_VRAM_REST
    } else {
        hub.desc_drained_end = 0;
        hub.desc_drained_at = None;
        hub.drain_os();
        RW_VRAM_FULL
    };
    RING_WW[path].fetch_add(1, Relaxed);
    RING_WW_NS[path].fetch_add(t_ww.elapsed().as_nanos() as u64, Relaxed);
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;
    for (w, slot) in hub.vram_dirty.iter_mut().enumerate() {
        let mut bits = *slot;
        if bits == 0 {
            if let Some(s) = run_start.take() {
                spans.push((
                    (s * RING_OS_PAGE) as u64,
                    ((run_end - s) * RING_OS_PAGE) as u64,
                ));
            }
            continue;
        }
        *slot = 0;
        // Fast path: all 64 pages in this word are dirty.
        if bits == !0u64 {
            let p0 = w << 6;
            let p1 = (p0 + 64).min(hub.pages);
            match run_start {
                Some(_) if run_end == p0 => run_end = p1,
                Some(s) => {
                    spans.push((
                        (s * RING_OS_PAGE) as u64,
                        ((run_end - s) * RING_OS_PAGE) as u64,
                    ));
                    run_start = Some(p0);
                    run_end = p1;
                }
                None => {
                    run_start = Some(p0);
                    run_end = p1;
                }
            }
            continue;
        }
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p = (w << 6) + b;
            if p >= hub.pages {
                break;
            }
            match run_start {
                Some(_) if run_end == p => run_end = p + 1,
                Some(s) => {
                    spans.push((
                        (s * RING_OS_PAGE) as u64,
                        ((run_end - s) * RING_OS_PAGE) as u64,
                    ));
                    run_start = Some(p);
                    run_end = p + 1;
                }
                None => {
                    run_start = Some(p);
                    run_end = p + 1;
                }
            }
        }
    }
    if let Some(s) = run_start {
        spans.push((
            (s * RING_OS_PAGE) as u64,
            ((run_end - s) * RING_OS_PAGE) as u64,
        ));
    }
    spans
}

/// Tests of the runtime's side (`victory-hle`'s xmem): plain memory
/// `[at, at + len)` stands for the ring's arena ([`ring_inside`] says so);
/// `len` 0 ends it.
#[doc(hidden)]
pub fn ring_home_pretend(at: usize, len: usize) {
    PRETEND[0].store(at, Relaxed);
    PRETEND[1].store(len, Relaxed);
}

static PRETEND: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Whether all of `[at, at + len)` is in the ring's arena, without a lock
/// (one ring arena, never let go: its bounds in two atomics). For
/// `crate::cbv_in_place`, asked per table constant buffer by every
/// recording thread (run 1006: `ring_inside`'s read lock there cost the
/// pool).
pub(crate) fn ring_holds(at: usize, len: usize) -> bool {
    let p = PRETEND[1].load(Relaxed);
    if p != 0 {
        let from = PRETEND[0].load(Relaxed);
        return at >= from && at.saturating_add(len) <= from + p;
    }
    at >= RLO.load(Relaxed) && at.saturating_add(len) <= RHI.load(Relaxed)
}

/// Whether any of `[at, at + len)` is the ring's arena.
pub fn ring_inside(at: usize, len: usize) -> bool {
    let p = PRETEND[1].load(Relaxed);
    if p != 0 {
        let from = PRETEND[0].load(Relaxed);
        if at < from + p && from < at.saturating_add(len) {
            return true;
        }
    }
    let vlen = VK_RING[1].load(Relaxed);
    if vlen != 0 {
        let from = VK_RING[0].load(Relaxed);
        if at < from + vlen && from < at.saturating_add(len) {
            return true;
        }
    }
    let blen = VK_RING_BAR[1].load(Relaxed);
    if blen != 0 {
        let from = VK_RING_BAR[0].load(Relaxed);
        if at < from + blen && from < at.saturating_add(len) {
            return true;
        }
    }
    let clen = VK_RING_CACHED[1].load(Relaxed);
    if clen != 0 {
        let from = VK_RING_CACHED[0].load(Relaxed);
        if at < from + clen && from < at.saturating_add(len) {
            return true;
        }
    }
    if at >= HI.load(Relaxed) || at.saturating_add(len) <= LO.load(Relaxed) {
        return false;
    }
    ARENAS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|a| a.kind == Kind::Ring && at < a.at + a.len && a.at < at.saturating_add(len))
}

/// An arena of `len` bytes made at exactly `at` (inside the squeeze), and
/// registered as home memory of `kind`.
fn place_at(
    device: &ID3D12Device,
    at: usize,
    len: usize,
    kind: Kind,
    started: std::time::Instant,
) -> bool {
    let size = len;
    let (got, tries, reservations) = crate::squeeze::placed(at, len, 4, || match kind {
        Kind::Ring => make_system(device, len as u64),
        Kind::ClassC => make(device, len as u64),
    });
    let ms = started.elapsed().as_millis() as u64;
    STATS[S_PLACE_MS].fetch_add(ms, Relaxed);
    let Some((heap, buffer)) = got else {
        STATS[S_REFUSED].fetch_add(1, Relaxed);
        tracing::warn!(
            size,
            at = format_args!("{at:#x}"),
            tries,
            reservations,
            ms,
            ?kind,
            "VRAM home: the heap not placed; reserved as before"
        );
        return false;
    };
    // Kept in the card's memory first (`VICTORY_VRAM_HOME_PRIORITY=0`: the
    // normal priority, as run 703). Offline, `home_memory_under_card_
    // memory_pressure`: at the normal priority the driver moved the arena
    // out with the card 13.9 of 14.8 GB in use, under its budget, and every
    // submission that read it waited (0.8 -> 10.5 ms, one of 103 ms; 703's
    // long frames waited 87-219 ms for the card); at the maximum it stayed
    // at 0.8 ms even 1.5 GB over the budget.
    let first = std::env::var_os("VICTORY_VRAM_HOME_PRIORITY").is_none_or(|v| v != "0");
    if first {
        use windows::core::Interface;
        let set = device.cast::<ID3D12Device1>().and_then(|d| {
            let pageable: [Option<ID3D12Pageable>; 1] = [Some(heap.cast()?)];
            // SAFETY: our heap, one entry each.
            unsafe {
                d.SetResidencyPriority(
                    1,
                    pageable.as_ptr(),
                    [D3D12_RESIDENCY_PRIORITY_MAXIMUM].as_ptr(),
                )
            }
        });
        STATS[S_PRIORITY].store(set.is_ok() as u64 + 1, Relaxed);
        if let Err(e) = set {
            tracing::warn!(error = %e, "VRAM home: the arena's residency priority not set");
        }
    }
    // SAFETY: a plain query.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let reader = buffer_on(device, &heap, len as u64, "reader");
    let writer = buffer_on(device, &heap, len as u64, "writer");
    ARENAS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arena {
            at,
            len,
            kind,
            heap,
            buffer,
            gpu,
            reader,
            writer,
        });
    // Before LO/HI let anyone take it for home memory: its one question.
    note_first_page(at, len);
    LO.fetch_min(at, Relaxed);
    HI.fetch_max(at + len, Relaxed);
    if kind == Kind::ClassC {
        CLO.fetch_min(at, Relaxed);
        CHI.fetch_max(at + len, Relaxed);
    }
    if kind == Kind::Ring {
        RLO.fetch_min(at, Relaxed);
        RHI.fetch_max(at + len, Relaxed);
    }
    GENERATION.fetch_add(1, Relaxed);
    STATS[S_PLACED].fetch_add(1, Relaxed);
    STATS[S_BYTES].fetch_add(len as u64, Relaxed);
    tracing::info!(
        at = format_args!("{at:#x}"),
        len,
        tries,
        reservations,
        ms,
        ?kind,
        "VRAM home: placed at the title's address (class C: a GPU_UPLOAD heap; the ring: the PC's memory)"
    );
    true
}

/// Whether any of `[at, at + len)` is home memory.
#[inline]
pub(crate) fn touches(at: usize, len: usize) -> bool {
    if at >= HI.load(Relaxed) || at.saturating_add(len) <= LO.load(Relaxed) {
        return false;
    }
    ARENAS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|a| at < a.at + a.len && a.at < at.saturating_add(len))
}

/// Whether all of `[at, at + len)` is home memory (one arena).
#[inline]
/// `VICTORY_HOME_DECLARE` (toggled!, on; `=0` off): shader writes into
/// placed copies (`Shadow::gpu_writes`) go with their submission as
/// flights' writes, as texture readbacks' do. Before, they were not
/// declared at all: the card writes home memory itself, so there is
/// nothing to snapshot, compare or copy back, but a CPU read of those bytes
/// in a later submission (a fill of upload memory, a title buffer copy, a
/// texture upload) did not wait for, nor check against, the flight that
/// writes them, and read the bytes from before. Nothing is snapshotted,
/// compared or copied back with it either.
pub(crate) fn declare() -> bool {
    crate::toggled!("VICTORY_HOME_DECLARE", on)
}

/// [`declare`] since the start: ranges declared, and their bytes.
pub(crate) static DECLARED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn inside(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if at < LO.load(Relaxed) || end > HI.load(Relaxed) {
        return false;
    }
    ARENAS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|a| a.at <= at && end <= a.at + a.len)
}

/// Title buffer `[start, start + len)` in place on its arena, if it lies
/// in one: the buffer is the title's memory (`Shadow::placed`).
pub(crate) fn placed(start: u64, len: u64) -> Option<crate::inplace::Placed> {
    let (s, e) = (start as usize, (start + len.max(1)) as usize);
    if s >= HI.load(Relaxed) || e <= LO.load(Relaxed) {
        return None;
    }
    let arenas = ARENAS.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = arenas.iter().find(|a| a.at <= s && e <= a.at + a.len) else {
        // A copy over part of the ring's arena: it would be refreshed from
        // card memory, across the bus, whole (run 796: 182 MB a frame at
        // 36 MB/s). Should never happen.
        if let Some(r) = arenas
            .iter()
            .find(|a| a.kind == Kind::Ring && s < a.at + a.len && a.at < e)
        {
            let n = RING_STRADDLED.fetch_add(1, Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::error!(
                    start = format_args!("{s:#x}"),
                    len,
                    arena = format_args!("{:#x}+{:#x}", r.at, r.len),
                    n,
                    "ring home: a host copy straddles the ring's arena and is not placed on it (read from card memory every refresh)"
                );
            }
        }
        return None;
    };
    STATS[S_IN_PLACE].fetch_add(1, Relaxed);
    Some(crate::inplace::Placed {
        buffer: a.buffer.clone(),
        heap: a.heap.clone(),
        gpu: a.gpu + (s - a.at) as u64,
        bias: (s - a.at) as u64,
    })
}

/// Copies `len` bytes of title memory at `src` (home memory, or partly) to
/// `dst` with streaming loads: whole 16-byte pieces by MOVNTDQA, the ends
/// plainly. Big ones on four threads (the bus is not the limit, G6).
pub(crate) fn copy_from(dst: *mut u8, src: *const u8, len: usize, site: Site) {
    if len == 0 {
        return;
    }
    STATS[S_STREAMED + site as usize].fetch_add(len as u64, Relaxed);
    if ring_on() && ring_inside(src as usize, len) {
        RING_READ.fetch_add(len as u64, Relaxed);
    }
    let head = ((16 - (src as usize & 15)) & 15).min(len);
    // SAFETY: the caller's: `len` bytes readable at `src`, writable at `dst`.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
    let body = (len - head) & !63;
    // SAFETY: as above, past the head.
    let (s, d) = unsafe { (src.add(head) as usize, dst.add(head) as usize) };
    const SPLIT: usize = 8 << 20;
    if body >= SPLIT {
        let part = (body / 4) & !63;
        std::thread::scope(|scope| {
            for t in 0..4 {
                let n = if t == 3 { body - 3 * part } else { part };
                let (s, d) = (s + t * part, d + t * part);
                // SAFETY: disjoint parts of the caller's ranges.
                scope.spawn(move || unsafe { stream(s, d, n) });
            }
        });
    } else if body > 0 {
        // SAFETY: as above.
        unsafe { stream(s, d, body) };
    }
    let done = head + body;
    // SAFETY: as above: the tail.
    unsafe { std::ptr::copy_nonoverlapping(src.add(done), dst.add(done), len - done) };
}

/// MOVNTDQA from `src` (16-aligned) into `dst`, `n` bytes (a multiple of 64).
///
/// # Safety
/// `n` bytes readable at `src` and writable at `dst`.
unsafe fn stream(src: usize, dst: usize, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        std::arch::asm!(
            "2:",
            "movntdqa xmm0, [{s}]",
            "movntdqa xmm1, [{s} + 16]",
            "movntdqa xmm2, [{s} + 32]",
            "movntdqa xmm3, [{s} + 48]",
            "movdqu [{d}], xmm0",
            "movdqu [{d} + 16], xmm1",
            "movdqu [{d} + 32], xmm2",
            "movdqu [{d} + 48], xmm3",
            "add {s}, 64",
            "add {d}, 64",
            "cmp {s}, {e}",
            "jb 2b",
            s = inout(reg) src => _,
            d = inout(reg) dst => _,
            e = in(reg) src + n,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
            options(nostack),
        );
    }
}

thread_local! {
    static BOUNCE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with the `len` bytes at `src`: in place unless it is all home
/// memory, else copied out with streaming loads into this thread's bounce
/// buffer first.
pub(crate) fn with<R>(src: *const u8, len: usize, site: Site, f: impl FnOnce(&[u8]) -> R) -> R {
    if !inside(src as usize, len) {
        // SAFETY: the caller's: `len` bytes readable at `src`.
        return f(unsafe { std::slice::from_raw_parts(src, len) });
    }
    BOUNCE.with(|b| {
        let mut b = b.borrow_mut();
        if b.len() < len {
            b.resize(len, 0);
        }
        copy_from(b.as_mut_ptr(), src, len, site);
        f(&b[..len])
    })
}

/// The card's use against its budget at the worst seen (most in use, least
/// budget, most of the PC's memory shared in use), and jumps of the shared
/// use of 256 MB or more between lines (the system moving our memory out
/// of the card's).
static WORST: [AtomicU64; 5] = [
    AtomicU64::new(0),
    AtomicU64::new(u64::MAX),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
const W_USED: usize = 0;
const W_BUDGET: usize = 1;
const W_SHARED: usize = 2;
const W_LAST_SHARED: usize = 3;
const W_JUMPS: usize = 4;

/// With the frame lines.
pub(crate) fn line(frames: f64) {
    let ring = RING_READ.swap(0, Relaxed);
    if ring_on() && frames > 0.0 {
        let straddled = RING_STRADDLED.load(Relaxed);
        if ring != 0 || straddled != 0 {
            tracing::info!(
                "ring home: our streaming reads of the ring's arena {:.3} MB a frame; host copies straddling it since the start {} (should be 0)",
                ring as f64 / 1048576.0 / frames,
                straddled
            );
        }
    }
    if !on() {
        return;
    }
    static FRAMES: std::sync::Mutex<(f64, [u64; 12])> = std::sync::Mutex::new((0.0, [0; 12]));
    FRAMES.lock().unwrap_or_else(|e| e.into_inner()).0 += frames;
    let mb = |v: u64| v >> 20;
    let memory = crate::host::host().and_then(|h| h.video_memory());
    if let Some([budget, used, _, shared]) = memory {
        WORST[W_USED].fetch_max(used, Relaxed);
        WORST[W_BUDGET].fetch_min(budget, Relaxed);
        WORST[W_SHARED].fetch_max(shared, Relaxed);
        let last = WORST[W_LAST_SHARED].swap(shared, Relaxed);
        if last != 0 && shared > last + (256 << 20) {
            WORST[W_JUMPS].fetch_add(1, Relaxed);
            tracing::info!(
                "VRAM home: the PC's shared memory in use jumped {} -> {} MB (the card {} MB in use of a budget of {} MB): the system may be moving memory out of the card's",
                mb(last),
                mb(shared),
                mb(used),
                mb(budget)
            );
        }
    }
    static LINES: AtomicU64 = AtomicU64::new(0);
    if !LINES.fetch_add(1, Relaxed).is_multiple_of(5) {
        return;
    }
    let now: [u64; 12] = std::array::from_fn(|i| match i {
        0..5 => ASKED[i].load(Relaxed),
        5..10 => TEXTURES[i - 5].load(Relaxed),
        _ => PLAIN[i - 10].load(Relaxed),
    });
    let (span, since) = {
        let mut g = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        let since: [u64; 12] = std::array::from_fn(|i| now[i] - g.1[i]);
        let span = std::mem::take(&mut g.0);
        g.1 = now;
        (span.max(1.0), since)
    };
    let f = |i: usize| since[i] as f64 / span;
    tracing::info!(
        "VRAM home: questions to Windows about home memory a frame (should be 0): VirtualQuery {:.2}, working set {:.2}, write watch {:.2}, VirtualProtect {:.2}, other {:.2}; since the start {} / {} / {} / {} / {}",
        f(0),
        f(1),
        f(2),
        f(3),
        f(4),
        now[0],
        now[1],
        now[2],
        now[3],
        now[4]
    );
    tracing::info!(
        "VRAM home: home textures a frame (not watched: read by streaming loads and hashed at every refresh): {:.1} refreshes, {:.1} MB read and hashed in {:.2} ms, {:.2} re-detiled (hash changed) in {:.2} ms; since the start {} refreshes, {} MB, {} re-detiled",
        f(5),
        f(6) / (1 << 20) as f64,
        f(7) / 1e3,
        f(8),
        f(9) / 1e3,
        now[5],
        now[6] >> 20,
        now[8]
    );
    {
        let mut callers = std::mem::take(&mut *CALLERS.lock().unwrap_or_else(|e| e.into_inner()));
        callers.sort_by_key(|c| std::cmp::Reverse(c.2));
        let top: Vec<String> = callers
            .iter()
            .take(8)
            .map(|((file, line), n, bytes)| {
                format!(
                    "{file}:{line} {:.1} reads {:.2} MB",
                    *n as f64 / span,
                    *bytes as f64 / span / (1 << 20) as f64
                )
            })
            .collect();
        tracing::info!(
            "VRAM home: streaming reads of home memory through read_into and plaincopy a frame, by caller: {}",
            if top.is_empty() {
                "none".to_string()
            } else {
                top.join("; ")
            }
        );
    }
    tracing::info!(
        "VRAM home: plain reads of home memory a frame (should be 0; a plain load of the card's memory runs at 34-42 MB/s): {:.2} reads, {:.2} MB; since the start {} reads, {} MB",
        f(10),
        f(11) / (1 << 20) as f64,
        now[10],
        now[11] >> 20
    );
    let s: Vec<u64> = STATS.iter().map(|x| x.load(Relaxed)).collect();
    let streamed: Vec<String> = (0..5)
        .map(|i| format!("{} {} MB", SITE_NAMES[i], mb(s[S_STREAMED + i])))
        .collect();
    let (budget, used, shared) = memory.map_or((0, 0, 0), |m| (m[0], m[1], m[3]));
    tracing::info!(
        "VRAM home (VICTORY_VRAM_HOME={}), since the start: {} arenas placed ({} MB, residency priority {}), {} refused; warmed in {} ms, placed in {} ms; {} host copies made in place on them; our reads of home memory by streaming loads: {}; the card now {} MB in use of a budget of {} MB (at the worst {} MB in use, the budget {} MB), the PC's shared in use {} MB (at most {} MB; {} jumps of 256 MB or more)",
        mode(),
        s[S_PLACED],
        mb(s[S_BYTES]),
        ["normal", "refused", "maximum"][s[S_PRIORITY].min(2) as usize],
        s[S_REFUSED],
        s[S_WARM_MS],
        s[S_PLACE_MS],
        s[S_IN_PLACE],
        streamed.join(", "),
        mb(used),
        mb(budget),
        mb(WORST[W_USED].load(Relaxed)),
        mb(WORST[W_BUDGET].load(Relaxed).min(budget.max(1))),
        mb(shared),
        mb(WORST[W_SHARED].load(Relaxed)),
        WORST[W_JUMPS].load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// vk-take-pin-batch: the descriptor sync's range drain (the take
    /// narrowed to the heap's overlap) over a real `MEM_WRITE_WATCH` ring,
    /// then writes after it (the title going on past its ECL), then the VRAM
    /// copy's drain, sometimes at once (its rest-only drain) and sometimes
    /// late (its whole drain). The sync sees exactly the overlap's pages
    /// written since its last drain; the copy sees every page written
    /// before the sync's drain, and any page it skipped (written to the
    /// overlap after that drain) at its next take. Process-global hub:
    /// `serial_`.
    #[cfg(all(windows, feature = "vk"))]
    #[test]
    fn serial_vk_ring_desc_range_drain_misses_no_page() {
        use std::collections::BTreeSet;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 8 << 20;
        const OVERLAP: usize = 1 << 20;
        const P: usize = RING_OS_PAGE;
        // SAFETY: a fresh private allocation, freed at the end.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        init_vk_ring_dirty_hub(base, LEN);
        // Start clean: the commit's own writes, whatever they are, drained.
        let _ = take_vk_ring_vram_dirty_spans();
        let mut desc_seen_total = 0usize;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let write = |p: usize| {
            // SAFETY: page `p` lies inside the allocation.
            unsafe { std::ptr::write_volatile((base + p * P + 8) as *mut u64, p as u64) };
        };
        let pages = LEN / P;
        let overlap_pages = OVERLAP / P;
        // Overlap pages the copy has not seen yet (written after a drain).
        let mut copy_owes: BTreeSet<usize> = BTreeSet::new();
        // Overlap pages the descriptor drain has not seen yet.
        let mut desc_owes: BTreeSet<usize> = BTreeSet::new();
        for round in 0..60 {
            // The title's writes before its ECL.
            let mut before = BTreeSet::new();
            for _ in 0..rnd(120) {
                let p = if rnd(2) == 0 {
                    rnd(overlap_pages as u64) as usize
                } else {
                    rnd(pages as u64) as usize
                };
                write(p);
                before.insert(p);
            }
            // The ECL's sync: the heap's overlap only.
            let mut got: BTreeSet<usize> = BTreeSet::new();
            query_vk_ring_desc_dirty(base, base + OVERLAP, false, |f, t, kind| {
                assert_eq!(kind, DESC_PAGE);
                assert!(f >= base && t <= base + OVERLAP && f < t);
                for p in (f - base) / P..(t - base).div_ceil(P) {
                    got.insert(p);
                }
            });
            let mut want_desc: BTreeSet<usize> = before
                .iter()
                .copied()
                .filter(|&p| p < overlap_pages)
                .collect();
            want_desc.extend(desc_owes.iter().copied());
            desc_owes.clear();
            assert_eq!(got, want_desc, "round {round}: the sync's pages");
            desc_seen_total += got.len();
            // The title goes on past its ECL.
            let mut after = BTreeSet::new();
            for _ in 0..rnd(20) {
                let p = rnd(pages as u64) as usize;
                write(p);
                after.insert(p);
            }
            // The release's copy: at once, or late.
            if rnd(2) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mut copied: BTreeSet<usize> = BTreeSet::new();
            for (off, len) in take_vk_ring_vram_dirty_spans() {
                for p in off as usize / P..(off + len) as usize / P {
                    copied.insert(p);
                }
            }
            for p in before.iter().chain(copy_owes.iter()) {
                assert!(
                    copied.contains(p),
                    "round {round}: page {p} written before the sync was not copied"
                );
            }
            copy_owes.clear();
            for &p in &after {
                if !copied.contains(&p) {
                    // Only an overlap page written after the sync's drain may
                    // wait for the next take (the rest-only drain).
                    assert!(
                        p < overlap_pages,
                        "round {round}: page {p} past the overlap skipped"
                    );
                    copy_owes.insert(p);
                }
                if p < overlap_pages {
                    desc_owes.insert(p);
                }
            }
        }
        assert!(desc_seen_total > 0);
        // Nothing owed is lost: one more of each sees it.
        let mut got = BTreeSet::new();
        query_vk_ring_desc_dirty(base, base + OVERLAP, false, |f, t, _| {
            for p in (f - base) / P..(t - base).div_ceil(P) {
                got.insert(p);
            }
        });
        assert!(desc_owes.is_subset(&got));
        let mut copied = BTreeSet::new();
        for (off, len) in take_vk_ring_vram_dirty_spans() {
            for p in off as usize / P..(off + len) as usize / P {
                copied.insert(p);
            }
        }
        assert!(copy_owes.is_subset(&copied));
        *VK_RING_DIRTY_HUB.lock() = None;
        // SAFETY: the allocation made above; the hub no longer names it.
        unsafe { VirtualFree(base as *mut core::ffi::c_void, 0, MEM_RELEASE) };
    }

    /// The streaming copy gives the bytes a plain copy gives, at every
    /// head and tail alignment, and through four threads.
    #[test]
    fn the_streaming_copy_copies_every_byte() {
        let src: Vec<u8> = (0..(9usize << 20) + 300)
            .map(|i| (i * 131 + i / 977) as u8)
            .collect();
        for (off, len) in [
            (0, 0),
            (0, 1),
            (3, 15),
            (1, 64),
            (7, 200),
            (13, 4096 + 9),
            (5, (9 << 20) + 100),
        ] {
            let mut dst = vec![0u8; len];
            copy_from(dst.as_mut_ptr(), src[off..].as_ptr(), len, Site::Other);
            assert_eq!(dst, src[off..off + len], "off {off} len {len}");
        }
    }

    /// On the card (ignored: the driver's first placed heap stalls for
    /// seconds): an arena placed where asked, zeroed, its in-place
    /// buffer at the right offsets, read back by the streaming copy.
    #[test]
    #[ignore]
    fn gpu_an_arena_is_placed_and_read_in_place() {
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 64usize << 20;
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        assert!(at >= 4 << 30 && at % (2 << 20) == 0);
        assert!(inside(at, len) && touches(at + len - 1, 1) && !inside(at + len - 8, 16));
        // SAFETY: the arena's mapping, ours.
        let head = unsafe { std::slice::from_raw_parts(at as *const u8, 4096) };
        assert!(head.iter().all(|&b| b == 0));
        // SAFETY: as above.
        unsafe {
            for i in 0..65536usize {
                ((at + 4096 + i) as *mut u8).write((i * 7) as u8);
            }
        }
        let p = placed(at as u64 + 4096, 65536).expect("in place");
        assert_eq!(p.bias, 4096);
        // SAFETY: a plain query.
        assert_eq!(p.gpu, unsafe { p.buffer.GetGPUVirtualAddress() } + 4096);
        let got = with((at + 4096 + 3) as *const u8, 60000, Site::Other, |b| {
            b.to_vec()
        });
        let want: Vec<u8> = (3..60003usize).map(|i| (i * 7) as u8).collect();
        assert_eq!(got, want);
    }

    /// On the card (ignored, as above): stage 1's P-C as xmem does it. A
    /// 174 MiB hole is carved out of a 1 GiB placeholder, and the ring's
    /// arena is placed in it exactly; it is home memory of kind Ring, zeroed
    /// and writable, and the pieces either side are still placeholders a
    /// section view can replace.
    #[test]
    #[ignore]
    fn gpu_the_ring_is_placed_in_a_hole_of_its_placeholder() {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
            PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
            VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        const K64: usize = 64 << 10;
        let (whole, len) = (1usize << 30, 174usize << 20);
        // SAFETY (the whole test): the placeholder, hole, section and views
        // made here, and the arena's mapping.
        unsafe {
            let process = GetCurrentProcess();
            let parent = VirtualAlloc2(
                process,
                std::ptr::null(),
                whole,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(parent, 0);
            let at = parent + (256 << 20);
            assert_ne!(
                VirtualFree(at as _, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                0
            );
            assert_ne!(VirtualFree(at as _, 0, MEM_RELEASE), 0);
            let before = arenas_generation();
            assert!(
                place_at(&gpu.device, at, len, Kind::Ring, std::time::Instant::now()),
                "placed at the hole"
            );
            assert!(ring_inside(at, 1) && ring_inside(at + len - 1, 1));
            assert!(!ring_inside(at + len, 1) && !ring_inside(at - 1, 1));
            assert!(inside(at, len) && touches(at, 1));
            assert!(arenas_generation() > before);
            assert!(
                arenas_for_windows()
                    .iter()
                    .any(|a| a.1 == at && a.2 == len && a.3 == Kind::Ring)
            );
            let head = std::slice::from_raw_parts(at as *const u8, 4096);
            assert!(head.iter().all(|&b| b == 0), "zeroed");
            ((at + len - 1) as *mut u8).write_volatile(9);
            let got = with((at + len - 16) as *const u8, 16, Site::Other, |b| b[15]);
            assert_eq!(got, 9);
            // The pieces before and after: still placeholders.
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                0,
                K64 as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            for piece in [parent, at + len] {
                VirtualFree(piece as _, K64, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    process,
                    piece as _,
                    0,
                    K64,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, piece, "a placeholder still");
                (piece as *mut u8).write_volatile(1);
                UnmapViewOfFile2(
                    process,
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: piece as _ },
                    MEM_PRESERVE_PLACEHOLDER,
                );
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
            // shortcut: the arena lives as long as the process.
        }
    }

    /// On the card (ignored, as above): the ring's arena, in the PC's memory
    /// (write-back), placed at a hole carved out of a placeholder; the card
    /// reads what the CPU wrote and the CPU reads what the card wrote.
    #[test]
    #[ignore]
    fn gpu_the_ring_in_system_memory_is_placed_and_shared_with_the_card() {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS, VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let Some(mut gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let (whole, len) = (1usize << 30, 174usize << 20);
        // SAFETY (the whole test): the placeholder and hole made here, and the
        // arena's mapping, ours.
        unsafe {
            let parent = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                whole,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(parent, 0);
            let at = parent + (256 << 20);
            assert_ne!(
                VirtualFree(at as _, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                0
            );
            assert_ne!(VirtualFree(at as _, 0, MEM_RELEASE), 0);
            let device = gpu.device.clone();
            let (got, tries, _) =
                crate::squeeze::placed(at, len, 4, || make_system(&device, len as u64));
            let (_heap, arena) = got.expect("placed at the hole");
            eprintln!("system-memory arena placed at the hole in {tries} tries");
            // The CPU writes, the card copies it out and back in further on.
            let p = at as *mut u8;
            for i in 0..4096usize {
                p.add(i).write((i * 13) as u8);
            }
            let readback = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 4096);
            gpu.run(|list| {
                list.CopyBufferRegion(&readback, 0, &arena, 0, 4096);
                list.CopyBufferRegion(&arena, (len - 4096) as u64, &arena, 0, 4096);
            });
            let mut r = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut r)).unwrap();
            let got = std::slice::from_raw_parts(r as *const u8, 4096);
            assert!(
                got.iter().enumerate().all(|(i, &b)| b == (i * 13) as u8),
                "the card read the CPU's bytes"
            );
            let tail = std::slice::from_raw_parts(p.add(len - 4096), 4096);
            assert!(
                tail.iter().enumerate().all(|(i, &b)| b == (i * 13) as u8),
                "the CPU reads the card's write"
            );
            // shortcut: the arena lives as long as the process.
        }
    }

    /// What asking Windows about home memory costs (ignored, as above):
    /// `VirtualQuery`, the working-set query and a failed write-watch asking
    /// at spread places of a 2.2 GB arena.
    #[test]
    #[ignore]
    fn gpu_asking_windows_about_home_memory() {
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        use windows_sys::Win32::System::ProcessStatus::{
            K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 2304usize << 20;
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        let n = 200;
        let spots: Vec<usize> = (0..n)
            .map(|i| at + (i * 7919 % (len >> 16)) * 65536)
            .collect();
        let t = std::time::Instant::now();
        let mut ws_valid = 0;
        for &p in &spots {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        }
        let vq = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t = std::time::Instant::now();
        for &p in &spots {
            // SAFETY: plain data.
            let mut e: [PSAPI_WORKING_SET_EX_INFORMATION; 16] = unsafe { std::mem::zeroed() };
            for (i, x) in e.iter_mut().enumerate() {
                x.VirtualAddress = (p + i * 4096) as *mut _;
            }
            // SAFETY: our entries, our process.
            unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    e.as_mut_ptr().cast(),
                    size_of_val(&e) as u32,
                )
            };
            // SAFETY: the union's flags.
            ws_valid += e
                .iter()
                .filter(|x| unsafe { x.VirtualAttributes.Flags } & 1 != 0)
                .count();
        }
        let ws = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t = std::time::Instant::now();
        let mut ok = 0;
        for &p in &spots {
            let mut found = vec![std::ptr::null_mut(); 16];
            let mut count = 16usize;
            let mut gran = 0u32;
            // SAFETY: our arrays.
            ok += unsafe {
                GetWriteWatch(
                    0,
                    p as *const _,
                    65536,
                    found.as_mut_ptr(),
                    &mut count,
                    &mut gran,
                ) == 0
            } as usize;
        }
        let ww = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!(
            "home asking: VirtualQuery {vq:.0} us, working-set query of 16 pages {ws:.0} us ({ws_valid} of {} valid), GetWriteWatch {ww:.0} us ({ok} of {n} answered)",
            n * 16
        );
    }

    /// The watch on home memory (ignored, as above): not watched at all.
    /// The watch answers "not watched" (`None`) at once, guarded or not,
    /// and puts no question to Windows and makes no protection change
    /// there; `query` answers as VirtualQuery does.
    #[test]
    #[ignore]
    fn gpu_the_watch_leaves_home_memory_alone() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let _turn = crate::watch::journal_turn();
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 2304usize << 20;
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        let (from, to) = (at + (64 << 20), at + (64 << 20) + (256 << 10));
        let before: [u64; 5] = std::array::from_fn(|i| ASKED[i].load(Relaxed));
        let t = std::time::Instant::now();
        assert!(crate::watch::writes(from, to, false).is_none());
        assert!(crate::watch::writes(from, to, true).is_none());
        assert!(
            crate::watch::writes(at + len - 4096, at + len + 4096, true).is_none(),
            "an end"
        );
        crate::watch::ask_ahead(&[
            (from, to),
            (from + (1 << 20), to + (1 << 20)),
            (0x1000, 0x2000),
        ]);
        crate::watch::ask_ahead_done();
        let asked = t.elapsed().as_secs_f64() * 1e3;
        let questions: [u64; 5] = std::array::from_fn(|i| ASKED[i].load(Relaxed) - before[i]);
        // SAFETY: inside the arena, plain read-write memory.
        unsafe { ((from + 70_000) as *mut u32).write_volatile(0x5a5a_5a5a) };
        let p = from + 70_000;
        let ours = query(p).expect("home");
        // SAFETY: plain data, a valid out pointer.
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        assert!(unsafe { VirtualQuery(p as *const _, &mut i, size_of_val(&i)) } != 0);
        let windows = [
            i.BaseAddress as usize,
            i.AllocationBase as usize,
            i.AllocationProtect as usize,
            i.RegionSize,
            i.State as usize,
            i.Protect as usize,
            i.Type as usize,
        ];
        println!(
            "home watch: askings in {asked:.2} ms; questions to Windows about home memory {questions:?}; query {ours:x?}, Windows {windows:x?}"
        );
        assert_eq!(
            questions, [0; 5],
            "VirtualQuery, working set, write watch, VirtualProtect, other"
        );
        assert_eq!(ours, windows);
        assert!(query(at - 1).is_none() && query(at + len).is_none());
        assert!(asked < 5.0, "{asked} ms");
    }

    /// Run 701's suspect: the card reading home memory while the CPU guards
    /// it (VirtualProtect read-only and back, on the driver's mapping) and
    /// the title writes through the guards' faults. The device must stay.
    #[test]
    #[ignore]
    fn gpu_the_card_reads_home_memory_while_it_is_guarded() {
        use std::sync::atomic::AtomicBool;
        let _turn = crate::watch::journal_turn();
        let Some(mut gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 2304usize << 20;
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        const SPAN: usize = 64 << 20;
        let from = at + (128 << 20);
        let placed = placed(from as u64, SPAN as u64).expect("in place");
        let dst = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, SPAN as u64);
        {
            use windows_sys::Win32::System::Memory::{
                MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE,
                VirtualProtect, VirtualQuery,
            };
            let p = (from + 3 * SPAN) as *const core::ffi::c_void;
            let protect = || {
                // SAFETY: plain data, a valid out pointer.
                let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                unsafe { VirtualQuery(p, &mut i, size_of_val(&i)) };
                i.Protect
            };
            let mut tried = vec![format!("first {:#x}", protect())];
            for how in [
                PAGE_READONLY,
                PAGE_READWRITE,
                PAGE_READWRITE | PAGE_WRITECOMBINE,
                PAGE_READONLY | PAGE_WRITECOMBINE,
                PAGE_READWRITE | PAGE_WRITECOMBINE,
            ] {
                let mut old = 0;
                // SAFETY: committed arena pages of ours.
                let ok = unsafe { VirtualProtect(p, 64 << 10, how, &mut old) } != 0;
                let e = unsafe { windows_sys::Win32::Foundation::GetLastError() };
                tried.push(format!(
                    "{how:#x}: {} (old {old:#x}, now {:#x})",
                    if ok {
                        "ok".to_string()
                    } else {
                        format!("refused {e}")
                    },
                    protect()
                ));
            }
            println!("arena protections: {}", tried.join("; "));
        }
        let stop = AtomicBool::new(false);
        let (copies, cycles, raw) = std::thread::scope(|s| {
            // The watch's guards over the span, and writes through them.
            let guarded = s.spawn(|| {
                let mut n = 0u64;
                let mut ms = [0f64; 2];
                let mut x = 0x9e37_79b9u64;
                while !stop.load(Relaxed) {
                    let t = std::time::Instant::now();
                    let _ = crate::watch::writes(from, from + SPAN, true);
                    ms[0] += t.elapsed().as_secs_f64() * 1e3;
                    let t = std::time::Instant::now();
                    for _ in 0..64 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let o = (x as usize % (SPAN / 4)) * 4;
                        // SAFETY: inside the arena; a write the guard lets through.
                        unsafe { ((from + o) as *mut u32).write_volatile(x as u32) };
                    }
                    ms[1] += t.elapsed().as_secs_f64() * 1e3;
                    n += 1;
                }
                (n, ms)
            });
            // Plain protection changes, read-only and back, over the next span.
            let raw = s.spawn(|| {
                use windows_sys::Win32::System::Memory::{
                    PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
                };
                let (mut n, mut refused, mut code) = (0u64, 0u64, 0u32);
                let base = from + SPAN;
                while !stop.load(Relaxed) {
                    let mut old = 0;
                    for i in 0..256usize {
                        let p = base + i * (64 << 10);
                        // SAFETY: committed arena pages of ours.
                        unsafe {
                            for how in [PAGE_READONLY, PAGE_READWRITE] {
                                if VirtualProtect(p as *const _, 64 << 10, how, &mut old) == 0 {
                                    refused += 1;
                                    code = windows_sys::Win32::Foundation::GetLastError();
                                }
                            }
                        }
                    }
                    n += 1;
                }
                (n, refused, code)
            });
            let t = std::time::Instant::now();
            let mut copies = 0u64;
            while t.elapsed().as_secs_f64() < 15.0 {
                gpu.run(|list| {
                    // SAFETY: both buffers are ours and alive.
                    unsafe {
                        for k in 0..2u64 {
                            list.CopyBufferRegion(
                                &dst,
                                0,
                                &placed.buffer,
                                placed.bias + k * SPAN as u64,
                                SPAN as u64,
                            );
                        }
                    }
                });
                copies += 2;
            }
            stop.store(true, Relaxed);
            (copies, guarded.join().unwrap(), raw.join().unwrap())
        });
        // SAFETY: a plain question.
        let removed = unsafe { gpu.device.GetDeviceRemovedReason() };
        println!(
            "card reads under guards: {copies} copies of 64 MB, {cycles:?} guard-and-write rounds (ms asking, ms writing), {raw:?} (rounds of 512 VirtualProtects, refused, last error); device: {removed:?}"
        );
        assert!(removed.is_ok(), "{removed:?}");
    }

    /// Run 703's lead (ignored, as above; under gpu-test.sh): is home memory
    /// paged? The arena (one 2.2 GB GPU_UPLOAD heap, or four of 576 MB),
    /// the card filled with default buffers to a headroom under its budget,
    /// and submissions that read the arena at spread places and touch every
    /// fill buffer, with CPU writes into the arena between them (as the
    /// title's). Each submission's time to its fence and the PC's shared
    /// memory in use say whether anything is moved; with the arena at the
    /// normal residency priority and at the maximum.
    #[test]
    #[ignore]
    fn gpu_home_memory_under_card_memory_pressure() {
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;
        let Some(mut gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        // SAFETY: plain creation and queries.
        let adapter: IDXGIAdapter3 = unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            factory
                .EnumAdapterByLuid(gpu.device.GetAdapterLuid())
                .unwrap()
        };
        let memory = || {
            let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: plain queries into our structures.
            unsafe {
                adapter
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                    .unwrap();
                adapter
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                    .unwrap();
            }
            (
                own.CurrentUsage as i64 >> 20,
                own.Budget as i64 >> 20,
                shared.CurrentUsage as i64 >> 20,
            )
        };
        let device1: ID3D12Device1 = gpu.device.cast().unwrap();
        const TOTAL: u64 = 2304 << 20;
        const PIECE: u64 = 32 << 20;
        let dst = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, PIECE);
        let small = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 64 << 10);
        let mut lines = Vec::new();
        for heaps in [1u64, 4] {
            for maximum in [false, true] {
                let arena: Vec<((ID3D12Heap, ID3D12Resource), usize)> = (0..heaps)
                    .map(|_| make(&gpu.device, TOTAL / heaps).expect("arena"))
                    .collect();
                if maximum {
                    let pageable: Vec<Option<ID3D12Pageable>> = arena
                        .iter()
                        .map(|((h, _), _)| Some(h.cast().unwrap()))
                        .collect();
                    let priorities = vec![D3D12_RESIDENCY_PRIORITY_MAXIMUM; pageable.len()];
                    // SAFETY: our heaps.
                    unsafe {
                        device1.SetResidencyPriority(
                            pageable.len() as u32,
                            pageable.as_ptr(),
                            priorities.as_ptr(),
                        )
                    }
                    .unwrap();
                }
                let mut fill: Vec<ID3D12Resource> = Vec::new();
                let source = vec![0x3cu8; 4 << 20];
                for headroom in [2600i64, 1000, 0, -1500] {
                    let (mut used, budget, _) = memory();
                    while used < budget - headroom {
                        fill.push(gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 256 << 20));
                        used = memory().0;
                    }
                    let (_, _, shared0) = memory();
                    let mut ms = Vec::new();
                    let mut shared_max = shared0;
                    for i in 0..24u64 {
                        // The title's CPU writes: 8 spread 4 MB pieces.
                        for k in 0..8u64 {
                            let at = (k * 7 + i) % 64 * (TOTAL / 64);
                            let (h, o) = ((at / (TOTAL / heaps)) as usize, at % (TOTAL / heaps));
                            // SAFETY: inside that heap's mapping.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    source.as_ptr(),
                                    (arena[h].1 + o as usize) as *mut u8,
                                    source.len(),
                                )
                            };
                        }
                        let t = std::time::Instant::now();
                        gpu.run(|list| {
                            // SAFETY: our buffers, alive through the run.
                            unsafe {
                                for k in 0..8u64 {
                                    let at = (k * 13 + i * 5) % 64 * (TOTAL / 64);
                                    let (h, o) =
                                        ((at / (TOTAL / heaps)) as usize, at % (TOTAL / heaps));
                                    list.CopyBufferRegion(&dst, 0, &arena[h].0.1, o, PIECE);
                                }
                                for f in &fill {
                                    list.CopyBufferRegion(
                                        &small,
                                        0,
                                        f,
                                        (i % 4) * (64 << 20),
                                        64 << 10,
                                    );
                                }
                            }
                        });
                        ms.push(t.elapsed().as_secs_f64() * 1e3);
                        shared_max = shared_max.max(memory().2);
                    }
                    let (used, budget, shared) = memory();
                    ms.sort_by(f64::total_cmp);
                    let line = format!(
                        "{heaps} heap(s), priority {}, headroom {headroom:>5} MB: in use {used} of {budget} MB ({} fill buffers), shared {shared0} -> {shared} MB (at most {shared_max}); submission ms median {:.1}, p90 {:.1}, max {:.1}",
                        if maximum { "MAXIMUM" } else { "normal " },
                        fill.len(),
                        ms[ms.len() / 2],
                        ms[ms.len() * 9 / 10],
                        ms[ms.len() - 1]
                    );
                    println!("{line}");
                    lines.push(line);
                }
                drop(fill);
                drop(arena);
            }
        }
        // SAFETY: a plain question.
        let removed = unsafe { gpu.device.GetDeviceRemovedReason() };
        assert!(removed.is_ok(), "{removed:?}");
    }

    /// Run 705/706's matrix (ignored; under gpu-test.sh): what stalls the
    /// card with home memory on. The arena at the maximum priority, the card
    /// filled to 703's level, and per "frame" one submission that reads the
    /// arena (8 x 32 MB at spread places) and touches the fill, in cases:
    /// 0 alone; (a) title CPU writes at game scale (6 threads, scattered
    /// 64 KiB pieces) all the while; (b) the card writes 4 x 4 MB into the
    /// arena, read back after the fence by streaming loads (copy-back);
    /// (c) both, and the heap made resident before every submission. Each
    /// submission: the card's own time (timestamps) and the fence wait.
    #[test]
    #[ignore]
    fn gpu_what_stalls_the_card_with_home_memory() {
        use std::sync::atomic::AtomicBool;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;
        let Some(mut gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        // SAFETY: plain creation and queries.
        let adapter: IDXGIAdapter3 = unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            factory
                .EnumAdapterByLuid(gpu.device.GetAdapterLuid())
                .unwrap()
        };
        let used = || {
            let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: a plain query into our structure.
            unsafe {
                adapter
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                    .unwrap()
            };
            (own.CurrentUsage as i64 >> 20, own.Budget as i64 >> 20)
        };
        const TOTAL: u64 = 2304 << 20;
        const PIECE: u64 = 32 << 20;
        let ((heap, arena), mapped) = make(&gpu.device, TOTAL).expect("arena");
        let device1: ID3D12Device1 = gpu.device.cast().unwrap();
        let pageable: [Option<ID3D12Pageable>; 1] = [Some(heap.cast().unwrap())];
        // SAFETY: our heap.
        unsafe {
            device1.SetResidencyPriority(
                1,
                pageable.as_ptr(),
                [D3D12_RESIDENCY_PRIORITY_MAXIMUM].as_ptr(),
            )
        }
        .unwrap();
        let dst = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, PIECE);
        let src = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 16 << 20);
        let small = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 64 << 10);
        let mut fill = Vec::new();
        let (mut u, budget) = used();
        while u < budget - 2400 {
            fill.push(gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 256 << 20));
            u = used().0;
        }
        let mut queries: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain creation.
        unsafe {
            gpu.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 2,
                        NodeMask: 0,
                    },
                    &mut queries,
                )
                .unwrap()
        };
        let queries = queries.unwrap();
        let stamps = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 16);
        // SAFETY: a plain query.
        let hz = unsafe { gpu.queue().GetTimestampFrequency() }.unwrap() as f64;
        let mut back = vec![0u8; 16 << 20];
        for case in [
            "0 reads alone",
            "a CPU writes",
            "b card writes + read-back",
            "c both + resident",
        ] {
            let (writes, card_writes, resident) = match case.as_bytes()[0] {
                b'0' => (false, false, false),
                b'a' => (true, false, false),
                b'b' => (false, true, false),
                _ => (true, true, true),
            };
            let stop = AtomicBool::new(false);
            let written = AtomicU64::new(0);
            let mut fence_ms = Vec::new();
            let mut card_ms = Vec::new();
            let started = std::time::Instant::now();
            std::thread::scope(|s| {
                if writes {
                    for t in 0..6u64 {
                        let (stop, written) = (&stop, &written);
                        s.spawn(move || {
                            let piece = vec![t as u8; 64 << 10];
                            let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ t;
                            while !stop.load(Relaxed) {
                                x ^= x << 13;
                                x ^= x >> 7;
                                x ^= x << 17;
                                let o = (x % (TOTAL / (64 << 10))) as usize * (64 << 10);
                                // SAFETY: inside the arena's mapping.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        piece.as_ptr(),
                                        (mapped + o) as *mut u8,
                                        piece.len(),
                                    )
                                };
                                written.fetch_add(64 << 10, Relaxed);
                            }
                        });
                    }
                }
                for i in 0..40u64 {
                    if resident {
                        // SAFETY: our heap.
                        unsafe { gpu.device.MakeResident(&pageable) }.unwrap();
                    }
                    let t = std::time::Instant::now();
                    gpu.run(|list| {
                        // SAFETY: our resources, alive through the run.
                        unsafe {
                            list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                            for k in 0..8u64 {
                                let at = (k * 13 + i * 5) % 64 * (TOTAL / 64);
                                list.CopyBufferRegion(&dst, 0, &arena, at, PIECE);
                            }
                            if card_writes {
                                for k in 0..4u64 {
                                    let at = (k * 17 + i * 3) % 64 * (TOTAL / 64);
                                    list.CopyBufferRegion(&arena, at, &src, 0, 4 << 20);
                                }
                            }
                            for f in &fill {
                                list.CopyBufferRegion(&small, 0, f, (i % 4) * (64 << 20), 64 << 10);
                            }
                            list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                            list.ResolveQueryData(
                                &queries,
                                D3D12_QUERY_TYPE_TIMESTAMP,
                                0,
                                2,
                                &stamps,
                                0,
                            );
                        }
                    });
                    fence_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let mut p = std::ptr::null_mut();
                    // SAFETY: our read-back buffer of 2 stamps.
                    unsafe {
                        stamps.Map(0, None, Some(&mut p)).unwrap();
                        let st = std::slice::from_raw_parts(p as *const u64, 2);
                        card_ms.push(st[1].wrapping_sub(st[0]) as f64 / hz * 1e3);
                        stamps.Unmap(0, None);
                    }
                    if card_writes {
                        for k in 0..4u64 {
                            let at = (k * 17 + i * 3) % 64 * (TOTAL / 64);
                            // SAFETY: inside `back` and the arena's mapping.
                            let to = unsafe { back.as_mut_ptr().add(k as usize * (4 << 20)) };
                            copy_from(
                                to,
                                (mapped + at as usize) as *const u8,
                                4 << 20,
                                Site::Other,
                            );
                        }
                    }
                }
                stop.store(true, Relaxed);
            });
            let secs = started.elapsed().as_secs_f64();
            let seq: Vec<String> = fence_ms.iter().map(|m| format!("{m:.0}")).collect();
            let q = |v: &[f64], f: f64| {
                let mut v = v.to_vec();
                v.sort_by(f64::total_cmp);
                v[((v.len() - 1) as f64 * f) as usize]
            };
            let long = fence_ms.iter().filter(|&&m| m > 50.0).count();
            println!(
                "{case}: fence ms median {:.1} p90 {:.1} max {:.1} ({long} over 50 ms); card's own ms median {:.1} max {:.1}; CPU writes {:.0} MB/s; fence ms in order: {}",
                q(&fence_ms, 0.5),
                q(&fence_ms, 0.9),
                q(&fence_ms, 1.0),
                q(&card_ms, 0.5),
                q(&card_ms, 1.0),
                written.load(Relaxed) as f64 / secs / (1 << 20) as f64,
                seq.join(" ")
            );
        }
        println!(
            "card filled: {} fill buffers, in use {} of {} MB",
            fill.len(),
            used().0,
            used().1
        );
        // SAFETY: a plain question.
        let removed = unsafe { gpu.device.GetDeviceRemovedReason() };
        assert!(removed.is_ok(), "{removed:?}");
    }

    /// Mythos's suspect for 705 (ignored; under gpu-test.sh): the texture
    /// read-backs' `host::read_into` of title memory in the arena, 256-512
    /// KiB at a time, idle and while the card writes the arena; against
    /// streaming loads.
    #[test]
    #[ignore]
    fn gpu_read_into_home_memory() {
        use std::sync::atomic::AtomicBool;
        let Some(mut gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 2304usize << 20;
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        let placed = placed(at as u64, len as u64).expect("in place");
        let src = gpu.buffer(D3D12_HEAP_TYPE_DEFAULT, 64 << 20);
        let measure = |label: &str| {
            let mut out = vec![0u8; 512 << 10];
            let mut ms = [0f64; 2];
            let mut bytes = 0usize;
            for i in 0..34usize {
                let n = if i % 2 == 0 { 256 << 10 } else { 512 << 10 };
                let from = at + (i * 7919 % 4000) * (512 << 10);
                let t = std::time::Instant::now();
                assert!(crate::host::read_into(from as *const u8, &mut out[..n]));
                ms[0] += t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                copy_from(out.as_mut_ptr(), from as *const u8, n, Site::Other);
                ms[1] += t.elapsed().as_secs_f64() * 1e3;
                bytes += n;
            }
            let mb = bytes as f64 / (1 << 20) as f64;
            let line = format!(
                "{label}: {mb:.1} MB in 34 reads (as 17 a frame, two frames): read_into {:.1} ms ({:.0} MB/s), streaming loads {:.1} ms ({:.0} MB/s)",
                ms[0],
                mb / ms[0] * 1e3,
                ms[1],
                mb / ms[1] * 1e3
            );
            println!("{line}");
            ms[0]
        };
        let idle = measure("idle");
        let stop = AtomicBool::new(false);
        let busy = std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let r = measure("the card writing the arena");
                stop.store(true, Relaxed);
                r
            });
            let mut i = 0u64;
            while !stop.load(Relaxed) {
                gpu.run(|list| {
                    // SAFETY: our resources, alive through the run.
                    unsafe {
                        for k in 0..4u64 {
                            let o = placed.bias + ((k * 5 + i) % 32) * (64 << 20);
                            list.CopyBufferRegion(&placed.buffer, o, &src, 0, 64 << 20);
                        }
                    }
                });
                i += 1;
            }
            reader.join().unwrap()
        });
        println!(
            "read_into of home memory: idle {idle:.1} ms, card writing {busy:.1} ms for 34 reads"
        );
    }

    /// Why streaming loads read the placed arena at ~150 MB/s in
    /// `read_into_home_memory` (G6: 6.5 GB/s a thread): the same reads of a
    /// heap made and mapped where the driver chose (`make`), and of the
    /// placed arena, by size, three times each.
    #[test]
    #[ignore]
    fn gpu_read_speed_of_home_memory() {
        let Some(gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 2304usize << 20;
        let ((_h, _b), plain) = make(&gpu.device, 256 << 20).expect("made");
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        let mut out = vec![0u8; 64 << 20];
        for (name, base) in [
            ("made, driver's address", plain),
            ("placed arena", at + (256 << 20)),
        ] {
            for n in [512usize << 10, 8 << 20, 64 << 20] {
                let mut line = format!("{name}, {} KiB:", n >> 10);
                for round in 0..3 {
                    let t = std::time::Instant::now();
                    copy_from(out.as_mut_ptr(), base as *const u8, n, Site::Other);
                    let s1 = t.elapsed().as_secs_f64();
                    let t = std::time::Instant::now();
                    // SAFETY: inside the mapping.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            base as *const u8,
                            out.as_mut_ptr(),
                            n.min(8 << 20),
                        )
                    };
                    let s2 = t.elapsed().as_secs_f64();
                    line += &format!(
                        " [{round}] streaming {:.0} MB/s, plain {:.0} MB/s;",
                        n as f64 / s1 / 1048576.0,
                        n.min(8 << 20) as f64 / s2 / 1048576.0
                    );
                }
                println!("{line}");
            }
        }
    }

    /// The texture read-backs' landing by the card (`crate::texback`,
    /// `VICTORY_TEXBACK_CARD`; ignored, under gpu-test.sh): in one list the
    /// card writes the arena through its buffer, then (a UAV barrier on all)
    /// copies it out through the arena's reader into a read-back buffer; the
    /// bytes are the card's, and bytes the CPU wrote are seen too. And what
    /// 17 landings of 256-512 KiB cost so, against streaming loads.
    #[test]
    #[ignore]
    fn gpu_the_card_copies_home_memory_out_for_a_landing() {
        let Some(mut gpu) = crate::card_compare_tests::Gpu::new() else {
            return;
        };
        let len = 2304usize << 20;
        let at = place_on(&gpu.device, len, 4 << 30, (1 << 37) - 1).expect("placed");
        let placed = placed(at as u64, len as u64).expect("in place");
        let (reader, base) = reader(at, len).expect("a reader");
        assert_eq!(base, 0);
        const N: u64 = 512 << 10;
        let upload = gpu.buffer(D3D12_HEAP_TYPE_UPLOAD, N);
        let back = gpu.buffer(D3D12_HEAP_TYPE_READBACK, 3 * N);
        let pattern: Vec<u8> = (0..N as usize).map(|i| (i * 31 + 7) as u8).collect();
        // SAFETY: our upload buffer, N bytes.
        unsafe {
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), p.cast::<u8>(), N as usize);
            upload.Unmap(0, None);
        }
        // The CPU's bytes at another place of the arena.
        let cpu_at = 300u64 << 20;
        let cpu: Vec<u8> = (0..N as usize).map(|i| (i * 13 + 1) as u8).collect();
        // SAFETY: inside the arena.
        unsafe {
            std::ptr::copy_nonoverlapping(
                cpu.as_ptr(),
                (at + cpu_at as usize) as *mut u8,
                N as usize,
            )
        };
        let card_at = 100u64 << 20;
        let all = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        gpu.run(|list| {
            // SAFETY: our resources.
            unsafe {
                list.CopyBufferRegion(&placed.buffer, placed.bias + card_at, &upload, 0, N);
                list.ResourceBarrier(std::slice::from_ref(&all));
                list.CopyBufferRegion(&back, 0, &reader, base + card_at, N);
                list.CopyBufferRegion(&back, N, &reader, base + cpu_at, N);
            }
        });
        let mut got = vec![0u8; 2 * N as usize];
        // SAFETY: our read-back buffer.
        unsafe {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(p.cast::<u8>(), got.as_mut_ptr(), got.len());
            back.Unmap(0, None);
        }
        assert!(
            got[..N as usize] == pattern[..],
            "the card's bytes through the reader"
        );
        assert!(
            got[N as usize..] == cpu[..],
            "the CPU's bytes through the reader"
        );
        // 17 landings: one list of 17 copies and the read of RAM, against
        // streaming loads of the same.
        let t = std::time::Instant::now();
        let rounds = 20;
        for r in 0..rounds {
            gpu.run(|list| {
                // SAFETY: our resources.
                unsafe {
                    list.ResourceBarrier(std::slice::from_ref(&all));
                    for k in 0..17u64 {
                        let n = if k % 2 == 0 { 256 << 10 } else { N };
                        list.CopyBufferRegion(
                            &back,
                            (k % 3) * N,
                            &reader,
                            ((k * 37 + r) % 2000) * N,
                            n,
                        );
                    }
                }
            });
        }
        let card = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        let mut out = vec![0u8; N as usize];
        let t = std::time::Instant::now();
        for r in 0..rounds {
            for k in 0..17u64 {
                let n = if k % 2 == 0 { 256 << 10 } else { N as usize };
                copy_from(
                    out.as_mut_ptr(),
                    (at + (((k * 37 + r) % 2000) * N) as usize) as *const u8,
                    n,
                    Site::Other,
                );
            }
        }
        let streamed = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        println!(
            "landing from home memory, 17 of 256-512 KiB (6.4 MB) a frame: by the card {card:.2} ms (one list, waited for), by streaming loads {streamed:.2} ms"
        );
    }

    #[test]
    fn class_c_is_the_watchs_class_c_committed() {
        assert!(class_c(0x2404, 0x2000_3000));
        assert!(!class_c(0x2404, 0x2040_2000));
        assert!(!class_c(0x2004, 0x2000_3000));
        assert!(!class_c(0x2404, 0x2000_2000));
    }
}
