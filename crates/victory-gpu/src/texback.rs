//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; `1` or unset (the default since base30) for
//! the four water formats found by the upstream trace; `0` for none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let kinds = parse_kinds(std::env::var("VICTORY_TEXTURE_BACK").ok().as_deref(), !cfg!(test));
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// `VICTORY_TEXTURE_BACK`'s value (`None`: unset) as kinds: `1`, or unset
/// when `default_on`, the water's four; `0` none; else the list
/// (`<width>x<height>f<format>`, comma-separated; malformed entries dropped).
fn parse_kinds(spec: Option<&str>, default_on: bool) -> Vec<(u64, u32, u32)> {
    const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
    let list = match spec {
        Some("1") => DEFAULT,
        None if default_on => DEFAULT,
        Some("0") | None => "",
        Some(spec) => spec,
    };
    list.split(',')
        .filter_map(|k| {
            let (size, format) = k.trim().split_once('f')?;
            let (w, h) = size.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// Tests: the kinds this thread sees in place of [`kinds`] (`None`: those).
    static TEST_KINDS: std::cell::RefCell<Option<Vec<(u64, u32, u32)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Tests: this thread sees `kinds` as the kinds copied back (`None`: the
/// process's again).
#[cfg(test)]
pub(crate) fn set_test_kinds(kinds: Option<Vec<(u64, u32, u32)>>) {
    TEST_KINDS.with(|k| *k.borrow_mut() = kinds);
}

/// [`kinds`], or this test thread's.
fn with_kinds<R>(f: impl FnOnce(&[(u64, u32, u32)]) -> R) -> R {
    #[cfg(test)]
    {
        let mine = TEST_KINDS.with(|k| k.borrow().clone());
        if let Some(k) = mine {
            return f(&k);
        }
    }
    f(kinds())
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    any() && crate::resource::texture_kind(resource).is_some_and(kind_wanted)
}

/// Whether any kind is copied back (`VICTORY_TEXTURE_BACK` not `0`). The
/// first call logs the kinds. No D3D12 types: the Vulkan path
/// (`crate::vk_texback`) asks it too.
pub(crate) fn any() -> bool {
    with_kinds(|k| !k.is_empty())
}

/// Whether a 2-D single-sample title texture of `(width, height, format)`
/// (the title's own description, as `resource::texture_kind` gives it) is of
/// a kind copied back.
pub(crate) fn kind_wanted(kind: (u64, u32, u32)) -> bool {
    with_kinds(|k| k.contains(&kind))
}

/// [`kind_wanted`] from a title description's fields: only a 2-D (dimension
/// 3) texture of one sample is copied back.
pub(crate) fn desc_wanted(
    dimension: u32,
    samples: u32,
    width: u64,
    height: u32,
    format: u32,
) -> bool {
    const TEXTURE_2D: u32 = 3;
    dimension == TEXTURE_2D && samples <= 1 && kind_wanted((width, height, format))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
pub(crate) struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket {
        owner,
        at,
        end,
        valid: AtomicBool::new(true),
    });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|weak| {
            let Some(ticket) = weak.upgrade() else {
                return false;
            };
            if matches(&ticket) {
                ticket.valid.store(false, Ordering::Release);
            }
            true
        });
}

/// A ticket for a write of ours into title memory `[at, end)` of the
/// texture whose resource object is `owner` (0: none known; then only a
/// replace or remap of the memory ends it). [`released`], [`replaced`] and
/// [`remapped`] invalidate it.
pub(crate) fn ticket(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    track(owner, at, end)
}

#[cfg(test)]
impl Ticket {
    /// Whether the allocation is still the one the ticket was made for.
    pub(crate) fn valid(&self) -> bool {
        self.valid.load(Ordering::Acquire)
    }
}

/// Runs `write` (a write of ours into the ticket's title memory) only if the
/// ticket is still valid, holding what [`land`] holds: no mapping changes
/// meanwhile, and a release, replace or remap of the memory waits until
/// `write` returns (they take the ticket table to invalidate). `None`: the
/// allocation changed, nothing was written. (Tests: the vk landings use
/// [`while_valid_each`].)
#[cfg(test)]
pub(crate) fn while_valid<R>(ticket: &Ticket, write: impl FnOnce() -> R) -> Option<R> {
    while_valid_each([ticket], |valid| valid[0].then(write))
}

/// [`while_valid`] over several tickets at once (a list's landings under
/// vk): `write` runs with both locks held once and is told which tickets
/// are still valid (it writes only for those).
pub(crate) fn while_valid_each<'a, R>(
    tickets: impl IntoIterator<Item = &'a Ticket>,
    write: impl FnOnce(&[bool]) -> R,
) -> R {
    let _mapping = crate::watch::title_memory_reading();
    let _tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    let valid: Vec<bool> = tickets
        .into_iter()
        .map(|t| t.valid.load(Ordering::Acquire))
        .collect();
    write(&valid)
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self {
            copy,
            layout,
            ticket,
        })
    }

    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    /// Where in `buffer` the card copied the title's bytes of the range
    /// (home memory, [`card_landing`]); none: read at the landing.
    title: Option<u64>,
    /// `buffer`'s bytes, its size in [`POOL`].
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// A `Back` goes when its list is reset, after the list has run and its
/// texels have landed: its buffer goes back to [`POOL`] ([`pool_on`]).
impl Drop for Back {
    fn drop(&mut self) {
        give(self.size, self.buffer.clone());
    }
}

/// Whether read-back buffers are kept for the next records of the same size
/// instead of made and let go for every list (on by default since bundle2, `VICTORY_TEXBACK_POOL=0` turns
/// it off; in-run A/B). Run 568: making them was 7.4 ms a frame of the
/// recording threads (`CreateCommittedResource`), letting them go 4.0 ms of
/// the thread that resets lists (the kernel freeing their memory and
/// addresses). They come in a few sizes (the water's maps, 256 KiB).
fn pool_on() -> bool {
    #[cfg(test)]
    if let Some(on) = POOL_TEST.with(std::cell::Cell::get) {
        return on;
    }
    crate::toggled!("VICTORY_TEXBACK_POOL", on)
}

#[cfg(test)]
thread_local! {
    static POOL_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Read-back buffers no list holds, by size.
static POOL: Mutex<Vec<(u64, ID3D12Resource)>> = Mutex::new(Vec::new());
/// The most buffers [`POOL`] keeps, and the most bytes.
const POOL_MOST: usize = 64;
const POOL_MOST_BYTES: u64 = 64 << 20;
/// Since the last frame line: buffers taken from [`POOL`], made, given
/// back, let go (the pool full or off).
static POOLED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A read-back buffer of `size` bytes no list holds, from [`POOL`].
fn take(size: u64) -> Option<ID3D12Resource> {
    if !pool_on() {
        return None;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let at = pool.iter().rposition(|&(s, _)| s == size)?;
    POOLED[0].fetch_add(1, Ordering::Relaxed);
    Some(pool.swap_remove(at).1)
}

/// `buffer` (`size` bytes) is held by no list any more: kept for a later
/// record, within the pool's bounds, or let go.
fn give(size: u64, buffer: ID3D12Resource) {
    if pool_on() {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes: u64 = pool.iter().map(|&(s, _)| s).sum();
        if pool.len() < POOL_MOST && bytes + size <= POOL_MOST_BYTES {
            pool.push((size, buffer));
            POOLED[2].fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    POOLED[3].fetch_add(1, Ordering::Relaxed);
    drop(buffer);
}

/// The frame line of [`pool_on`].
pub(crate) fn pool_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let [taken, made, given, gone] = POOLED
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let kept = POOL.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        "texture read-back buffers per frame (VICTORY_TEXBACK_POOL={}): {taken:.1} taken from the pool, {made:.1} made, \
         {given:.1} given back, {gone:.1} let go; {kept} in the pool",
        u8::from(pool_on())
    );
    let [card, home, other] = LANDED
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "texture read-backs landed per frame (VICTORY_TEXBACK_CARD={}): {card:.1} with the title's bytes copied by the card (home memory), {home:.1} reading home memory on the CPU (streaming loads), {other:.1} reading other title memory",
        u8::from(card_landing())
    );
}

/// Whether a landing's title bytes in home memory (`crate::vram_home`) are
/// copied by the card into the read-back buffer with the texels, so that the
/// CPU never reads the card's memory (`VICTORY_TEXBACK_CARD`, on; `=0`:
/// streaming loads at the landing; in-run A/B). Offline, a CPU read of the
/// arena runs at 34-42 MB/s plain, 450-590 MB/s streaming; run 705's ~17
/// landings a frame of 256-512 KiB stalled the submit chain 100+ ms.
fn card_landing() -> bool {
    crate::toggled!("VICTORY_TEXBACK_CARD", on)
}

/// Landings since the last line: title bytes copied by the card, read by
/// the CPU from home memory, read by the CPU from other memory.
static LANDED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    // Home memory: the title's bytes of the range too, after the texels.
    let (at, end) = (target.ticket.at, target.ticket.end);
    #[cfg(windows)]
    let reader = if card_landing() {
        crate::vram_home::reader(at, end - at)
    } else {
        None
    };
    #[cfg(not(windows))]
    let reader: Option<(ID3D12Resource, u64)> = None;
    let title = reader.as_ref().map(|_| total.next_multiple_of(512));
    if let Some(t) = title {
        total = t + (end - at) as u64;
    }
    let buffer = match take(total) {
        Some(buffer) => buffer,
        None => {
            let buffer = host.read_back_buffer(total)?;
            POOLED[1].fetch_add(1, Ordering::Relaxed);
            // With device-removed data on: a page fault in it, alive or
            // freed, is reported under this name (it was "unnamed").
            crate::host::name_frame(&buffer, || {
                format!("texback read-back buffer of {total} bytes")
            });
            buffer
        }
    };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    if let (Some((reader, offset)), Some(t)) = (&reader, title) {
        // After every write of the list so far (a UAV barrier on all), the
        // title's bytes from the arena's reader, which only ever is a copy
        // source.
        let all = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        // SAFETY: an open list; our read-back buffer, the arena's reader.
        unsafe {
            list.ResourceBarrier(&[all]);
            list.CopyBufferRegion(&buffer, t, reader, *offset, (end - at) as u64);
        }
    }
    Some(Back {
        title,
        buffer,
        size: total,
        footprints,
        rows,
        mips,
        layout: target.layout,
        ticket: target.ticket,
    })
}

/// Once the list has run, tile its texels back into the same title allocation.
pub(crate) fn land(back: &Back) {
    static STALE: AtomicU64 = AtomicU64::new(0);
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(
                skipped,
                "skipping texture readbacks whose title allocation changed"
            );
        }
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    // `VICTORY_ALLOC_FREE` (A4): in the thread's kept buffer.
    crate::alloc_free::with_bytes(size, |tiled| land_into(back, at, size, tiled));
}

/// [`land`] with the `size` bytes at title address `at` in `tiled`.
fn land_into(back: &Back, at: usize, size: usize, tiled: &mut [u8]) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    // Keep title bytes the subresources do not cover: copied by the card
    // into the read-back buffer (home memory, [`card_landing`]), or read.
    if let Some(t) = back.title {
        let mut data = std::ptr::null_mut();
        // SAFETY: our read-back buffer, written by the list that has run;
        // the title's bytes at `t`, `size` of them.
        unsafe {
            if back.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                return;
            }
            std::ptr::copy_nonoverlapping(
                data.cast::<u8>().add(t as usize),
                tiled.as_mut_ptr(),
                size,
            );
            back.buffer.Unmap(0, None);
        }
        LANDED[0].fetch_add(1, Ordering::Relaxed);
    } else {
        #[cfg(windows)]
        let home = crate::vram_home::inside(at, size);
        #[cfg(not(windows))]
        let home = false;
        LANDED[if home { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        if !crate::host::read_into(at as *const u8, tiled) {
            return;
        }
    }
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if back.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return;
        }
    }
    for (i, (footprint, &rows)) in back.footprints.iter().zip(&back.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: the subresource's part of the mapped buffer.
        let linear = unsafe {
            std::slice::from_raw_parts(data.cast::<u8>().add(footprint.Offset as usize), len)
        };
        if let Err(e) = back
            .layout
            .tile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled")
            });
            // SAFETY: mapped above.
            unsafe { back.buffer.Unmap(0, None) };
            return;
        }
    }
    // SAFETY: mapped above.
    unsafe { back.buffer.Unmap(0, None) };
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer given back is taken again for its size only; the pool keeps
    /// at most its bound; off, nothing is kept or taken.
    #[test]
    fn gpu_read_back_buffers_are_kept_by_size_within_bounds() {
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        POOL_TEST.with(|t| t.set(Some(true)));
        POOL.lock().unwrap().clear();
        // Sizes no record uses.
        let (a, b) = (4096 * 3 + 7, 4096 * 5 + 11);
        let first = host.read_back_buffer(a).unwrap();
        let raw = first.as_raw();
        give(a, first);
        assert!(take(b).is_none(), "another size");
        let again = take(a).expect("kept");
        assert_eq!(again.as_raw(), raw, "the same buffer");
        assert!(take(a).is_none(), "taken once");
        drop(again);
        for _ in 0..POOL_MOST + 5 {
            give(a, host.read_back_buffer(a).unwrap());
        }
        assert_eq!(POOL.lock().unwrap().len(), POOL_MOST, "bounded");
        POOL.lock().unwrap().clear();
        POOL_TEST.with(|t| t.set(Some(false)));
        give(a, host.read_back_buffer(a).unwrap());
        assert!(POOL.lock().unwrap().is_empty(), "off: let go");
        POOL_TEST.with(|t| t.set(Some(true)));
        give(a, host.read_back_buffer(a).unwrap());
        POOL_TEST.with(|t| t.set(Some(false)));
        assert!(take(a).is_none(), "off: not taken");
        POOL.lock().unwrap().clear();
        POOL_TEST.with(|t| t.set(None));
    }

    /// `VICTORY_TEXTURE_BACK`: unset is the water's four outside tests, `1`
    /// the same, `0` none, a list its kinds (malformed entries dropped).
    #[test]
    fn texture_back_kinds_parse_as_documented() {
        let water = vec![(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];
        assert_eq!(parse_kinds(None, true), water);
        assert_eq!(parse_kinds(None, false), vec![]);
        assert_eq!(parse_kinds(Some("1"), false), water);
        assert_eq!(parse_kinds(Some("0"), true), vec![]);
        assert_eq!(
            parse_kinds(Some("256x256f41, 32x8f28,bad,9xf1"), true),
            vec![(256, 256, 41), (32, 8, 28)]
        );
    }

    /// The filter the vk path asks (no D3D12 types): 2-D, one sample, a kind
    /// of the list.
    #[test]
    fn the_filter_takes_two_d_single_sample_textures_of_the_kinds() {
        set_test_kinds(Some(vec![(256, 256, 41), (256, 256, 16)]));
        assert!(any());
        assert!(desc_wanted(3, 1, 256, 256, 41));
        assert!(desc_wanted(3, 0, 256, 256, 16), "0 samples counts as 1");
        assert!(!desc_wanted(3, 1, 256, 256, 2), "another format");
        assert!(!desc_wanted(3, 1, 128, 256, 41), "another size");
        assert!(!desc_wanted(3, 4, 256, 256, 41), "multisampled");
        assert!(!desc_wanted(4, 1, 256, 256, 41), "3-D");
        set_test_kinds(Some(Vec::new()));
        assert!(!any());
        assert!(!desc_wanted(3, 1, 256, 256, 41), "VICTORY_TEXTURE_BACK=0");
        set_test_kinds(None);
    }

    /// A landing of the vk path ([`while_valid`]) runs only while the
    /// allocation is the ticket's: not after the texture's release, a new
    /// texture over its memory or a remap of it.
    #[test]
    fn writes_while_valid_stop_at_release_replace_and_remap() {
        let released_one = ticket(0x7_1000, 0x91_0000, 0x92_0000);
        let replaced_one = ticket(0x7_2000, 0x93_0000, 0x94_0000);
        let remapped_one = ticket(0x7_3000, 0x95_0000, 0x96_0000);
        let kept = ticket(0x7_4000, 0x97_0000, 0x98_0000);
        let placed = ticket(0, 0x99_0000, 0x9a_0000);
        for t in [&released_one, &replaced_one, &remapped_one, &kept, &placed] {
            assert_eq!(while_valid(t, || 1), Some(1));
        }
        released(0x7_1000);
        replaced(0x93_0000);
        remapped(0x95_8000, 0x1000);
        released(0);
        assert_eq!(while_valid(&released_one, || 1), None, "released");
        assert_eq!(while_valid(&replaced_one, || 1), None, "replaced");
        assert_eq!(while_valid(&remapped_one, || 1), None, "remapped");
        assert_eq!(while_valid(&kept, || 1), Some(1), "another allocation");
        assert!(kept.valid());
        // A placed texture's ticket (no owner) ends only with its memory.
        assert_eq!(while_valid(&placed, || 1), None, "owner 0 released");
    }

    /// A release waits for a landing under way, so the title never frees the
    /// memory while it is written.
    #[test]
    fn serial_a_release_waits_for_a_landing_under_way() {
        let t = ticket(0x7_5000, 0x9b_0000, 0x9c_0000);
        let (inside, go) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
        let landing = {
            let t = t.clone();
            let (inside, go) = (inside.0, go.1);
            std::thread::spawn(move || {
                while_valid(&t, || {
                    inside.send(()).unwrap();
                    go.recv().unwrap();
                })
            })
        };
        inside.1.recv().unwrap();
        let released_at = std::sync::Arc::new(std::sync::Mutex::new(None));
        let releaser = {
            let at = released_at.clone();
            std::thread::spawn(move || {
                released(0x7_5000);
                *at.lock().unwrap() = Some(std::time::Instant::now());
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(released_at.lock().unwrap().is_none(), "the release waits");
        go.0.send(()).unwrap();
        assert_eq!(landing.join().unwrap(), Some(()));
        releaser.join().unwrap();
        assert!(released_at.lock().unwrap().is_some());
        assert!(!t.valid());
    }

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }
}
