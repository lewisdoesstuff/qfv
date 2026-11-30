//! T1, fill by index (`VICTORY_FILL_INDEX`; review-progress-2026-11-30
//! §7.2). Stage 2b-1's entries (`crate::record_textures`) are made into
//! one processor-only heap, not into runs of the shader-visible heaps: no
//! 1M cap, nothing taken from the dynamic slots, and no shader change. A
//! table made afresh copies a texture view's descriptor from its entry, by
//! the index the record carries in dword 3, in the table's one
//! `CopyDescriptors` (`table_views`' batch), instead of making the view at
//! every fill.
//!
//! - Named at launch (`VICTORY_FILL_INDEX` set, or in `VICTORY_AB`): the
//!   entries are made, in the title's create call. On (`toggled!`, flips
//!   in-run): fills copy from them; off, fills make every view as before.
//! - An entry has two slots: a descriptor made again (a remap, a host copy
//!   made, a first level moved) goes into the other one, so a fill that
//!   read the entry a moment before copies whole bytes, never half-written
//!   ones. Its state is one word, read without a lock: made, which slot,
//!   the host texture the descriptor shows and the first level it shows
//!   from.
//! - A fill copies only if the entry still holds what the record names
//!   (its view's index and generation, words 1-2) and still shows the host
//!   copy the texture has now, from the same first level. Anything else
//!   goes the old way, counted: a host copy not made yet (the old way makes
//!   it), swept and made again, levels moved, an entry another view took.
//! - The list keeps the host texture once, as `table_views` keeps its
//!   buffers' resources.
//! - Buffer views (`VICTORY_FILL_BUFFERS`, on with the entries; `=0` off)
//!   are entries too: shader views of buffers, the title's and placed ones
//!   (not unordered views: tables holding a write stay as they were). An
//!   entry is made on the host copy the view's memory finds then; when the
//!   copies' tables change (`shadow::tables_count`), the first fill after
//!   asks again which copy the view would be made on, once per entry, and
//!   the entry is made again only if it is another. A fill copies it before
//!   `table_views`' per-thread views, which stay for the rest. Constant
//!   views stay the fill's own.
//! - Each slot keeps the resource its descriptor shows ([`KEPT`]), so the
//!   list keeps it without a look-up.
//!
//! shortcut: what the fill asks of each record besides its descriptor
//! (the view looked up, its currency and state) stays per record; the
//! per-entry currency bit is the next step.

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed,
    Ordering::Release,
};

use windows::Win32::Graphics::Direct3D12::*;

use super::HostHeap;
use super::table_views::TableBatch;
use crate::descriptor::View;

/// Entries the processor-only heap holds (two slots each).
pub(crate) const CAP: u32 = 1 << 18;

/// Whether the entries are made (`VICTORY_FILL_INDEX` set and not `0`, or
/// named in `VICTORY_AB`; read once).
pub(crate) fn launch_on() -> bool {
    if forced() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FILL_INDEX").is_some_and(|v| v != "0")
            || crate::ab::bit("VICTORY_FILL_INDEX").is_some();
        if on && victory_shader::emit::slot_view_on() {
            tracing::warn!("VICTORY_FILL_INDEX needs no VICTORY_SLOT_VIEW: off");
            return false;
        }
        on
    })
}

/// Whether fills copy from the entries now (flips in-run).
pub(crate) fn on() -> bool {
    forced() || (launch_on() && crate::toggled!("VICTORY_FILL_INDEX"))
}

/// Tests: the switch as if named and on (the switches are read once a
/// process).
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn forced() -> bool {
    #[cfg(test)]
    {
        FORCE.load(Relaxed)
    }
    #[cfg(not(test))]
    {
        false
    }
}

struct Cpu {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

// SAFETY: the heap is only kept alive here; its slots are written under
// `record_textures`' lock (each slot by one writer, see the two slots) and
// read by `CopyDescriptors`, which any thread may call.
unsafe impl Send for Cpu {}
// SAFETY: as above.
unsafe impl Sync for Cpu {}

impl Cpu {
    fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        }
    }
}

fn cpu() -> Option<&'static Cpu> {
    static CPU: OnceLock<Option<Cpu>> = OnceLock::new();
    CPU.get_or_init(|| {
        let host = crate::host::host()?;
        // SAFETY: plain heap creation and queries on a live heap.
        let made = unsafe {
            host.device
                .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: CAP * 2,
                    ..Default::default()
                })
        };
        let heap = match made {
            Ok(heap) => heap,
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_FILL_INDEX: no processor-only heap for the entries");
                return None;
            }
        };
        // SAFETY: as above.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
            )
        };
        tracing::info!(entries = CAP, "VICTORY_FILL_INDEX: the entries' processor-only heap made");
        Some(Cpu {
            _heap: heap,
            start,
            step,
        })
    })
    .as_ref()
}

/// Per entry: bit 0 made, bit 1 the slot (of two) its descriptor is in,
/// bits 2-9 the first level it shows from ([`NONE_SHOWN`]: the texture's
/// own), bits 10 up the host texture's address.
static STATE: [AtomicU64; CAP as usize] = [const { AtomicU64::new(0) }; CAP as usize];
/// Per entry: the view its records name (generation << 32 | index).
static OWNER: [AtomicU64; CAP as usize] = [const { AtomicU64::new(0) }; CAP as usize];
/// Per buffer entry: `shadow::tables_count` when the host copy it shows
/// was last found to be the one its view is made on.
static STAMP: [AtomicU64; CAP as usize] = [const { AtomicU64::new(0) }; CAP as usize];
/// Per slot (two an entry): the resource its descriptor shows, a raw COM
/// pointer this module holds a reference on until the slot is made again.
///
/// shortcut: a fill that read an entry's state reads its slot's resource a
/// moment later; were the entry made again twice in between, the resource
/// could be released under it (as with the slot's bytes, see the two
/// slots).
static KEPT: [AtomicUsize; CAP as usize * 2] = [const { AtomicUsize::new(0) }; CAP as usize * 2];

/// The state's mark of a buffer entry (bits 10-61: the host buffer then).
const BUFFER: u64 = 1 << 63;

/// Whether buffer views are entries (`VICTORY_FILL_BUFFERS`, `=0` off; with
/// [`launch_on`], read once).
pub(crate) fn buffers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    launch_on()
        && *ON.get_or_init(|| {
            crate::switches::on_unless_0(std::env::var_os("VICTORY_FILL_BUFFERS").as_deref())
        })
}

/// Slot `at` keeps `resource` (a reference taken); the one it kept before
/// is let go.
fn keep(at: usize, resource: &ID3D12Resource) {
    let raw = windows::core::Interface::into_raw(resource.clone()) as usize;
    let old = KEPT[at].swap(raw, AcqRel);
    if old != 0 {
        // SAFETY: a reference this module took (`into_raw` above).
        drop(unsafe {
            <ID3D12Resource as windows::core::Interface>::from_raw(old as *mut std::ffi::c_void)
        });
    }
}

/// The resource slot `at` keeps, if any (a reference of the caller's).
fn kept(at: usize) -> Option<ID3D12Resource> {
    let raw = KEPT[at].load(Acquire) as *mut std::ffi::c_void;
    // SAFETY: null, or a live reference this module holds (see [`KEPT`]).
    unsafe { <ID3D12Resource as windows::core::Interface>::from_raw_borrowed(&raw) }.cloned()
}

const MADE: u64 = 1;
const NONE_SHOWN: u64 = 0xFF;

fn pack(texture: usize, shown: u64, slot: u64) -> u64 {
    (texture as u64) << 10 | shown << 2 | slot << 1 | MADE
}

/// The first level a view of `host` shows from, as [`STATE`] keeps it.
fn shown(host: &crate::resource::HostTexture) -> u64 {
    host.tiled
        .as_ref()
        .and_then(crate::tiles::Tiled::first_shown)
        .map_or(NONE_SHOWN, |s| u64::from(s).min(NONE_SHOWN - 1))
}

/// The title texture `view` shows (a placed one's found, not made).
fn title_texture(view: &View) -> Option<usize> {
    match view {
        View::Shader(r, _) => Some(*r),
        View::Placed(false, ..) => match super::placed_texture(view)? {
            View::Shader(r, _) => Some(r),
            _ => None,
        },
        _ => None,
    }
}

/// Since the last line: fills copied from an entry; made as before because
/// the record names no entry, the entry is not made, it holds another view,
/// the texture's host copy is not the entry's (or not made), or not a
/// texture; entries made, made again, refused.
/// From 9: buffer views copied from their entry; buffer entries asked
/// again after the copies' tables changed and still on theirs, made again
/// on another copy; buffer entries made.
static COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

fn count(i: usize) {
    crate::hot_count::add(&COUNTS[i], 1);
}

/// Makes entry `index`'s descriptor of `view` (under `record_textures`'
/// lock): into the slot not in use, then the state. False if the view
/// cannot be made now (no host copy: the caller leaves it null).
pub(crate) fn put(index: u32, view: &View) -> bool {
    let Some(cpu) = cpu() else {
        return false;
    };
    let Some(state) = STATE.get(index as usize) else {
        return false;
    };
    let old = state.load(Relaxed);
    let slot = ((old >> 1) & 1) ^ u64::from(old & MADE != 0);
    let refused = |old: u64| {
        state.store(old & !MADE, Release);
        count(8);
        false
    };
    if buffers_on() && is_buffer_entry(view) {
        let stamp = crate::shadow::tables_count();
        let at = index * 2 + slot as u32;
        let Some(Some(made)) = super::make(view, cpu.at(at)) else {
            // Tried at this count of the copies' tables: a fill tries again
            // only after it changes ([`source`]).
            STAMP[index as usize].store(stamp, Relaxed);
            return refused(old);
        };
        keep(at as usize, &made);
        STAMP[index as usize].store(stamp, Relaxed);
        let raw = windows::core::Interface::as_raw(&made) as u64;
        state.store(BUFFER | raw << 10 | slot << 1 | MADE, Release);
        count(if old & MADE != 0 { 7 } else { 12 });
        return true;
    }
    let Some(texture) = title_texture(view) else {
        return refused(old);
    };
    // (Made first: making the view makes the host copy where the walk's
    // making would; `record_textures` keeps views of copies made on use
    // null until they are.)
    let Some(kept) = super::make(view, cpu.at(index * 2 + slot as u32)) else {
        return refused(old);
    };
    let Some(host) = crate::resource::host_copy_made(texture as crate::object::This) else {
        return refused(old);
    };
    let raw = windows::core::Interface::as_raw(&host.texture) as usize;
    if kept
        .as_ref()
        .map(|k| windows::core::Interface::as_raw(k) as usize)
        != Some(raw)
    {
        return refused(old);
    }
    keep(index as usize * 2 + slot as usize, &host.texture);
    state.store(pack(raw, shown(&host), slot), Release);
    count(if old & MADE != 0 { 7 } else { 6 });
    true
}

/// Whether `view` is a buffer view made as an entry: a shader view (not
/// unordered) of a title buffer or of placed buffer memory.
pub(crate) fn is_buffer_entry(view: &View) -> bool {
    const BUFFER_DIMENSION: u32 = 1;
    match view {
        View::Shader(r, Some(_)) => {
            let r = *r as crate::object::This;
            crate::resource::host_described(r).is_none()
                && crate::resource::buffer_bytes(r).is_some()
        }
        View::Placed(false, resource, _) => resource[0] == BUFFER_DIMENSION,
        _ => false,
    }
}

/// Entry `index` holds nothing (retired, or waiting for its host copy).
pub(crate) fn null(index: u32) {
    if let Some(state) = STATE.get(index as usize) {
        state.fetch_and(!MADE, Release);
    }
}

/// Records of view `i`, `generation` name entry `index` (the create call).
pub(crate) fn owned(index: u32, i: u32, generation: u32) {
    if let Some(owner) = OWNER.get(index as usize) {
        owner.store(u64::from(generation) << 32 | u64::from(i), Relaxed);
    }
}

impl HostHeap {
    /// The table's dynamic slot `index` shows `view`, the title record at
    /// `handle`: copied with the batch from the record's entry, if it holds
    /// that view as the texture's host copy stands now. False: the caller
    /// makes the slot as before.
    pub(crate) fn index_copy(
        &self,
        batch: &mut TableBatch,
        list: &crate::host::HostList,
        index: u32,
        view: &View,
        handle: u64,
    ) -> bool {
        if !on() {
            return false;
        }
        let Some((src, resource)) = source(view, handle) else {
            return false;
        };
        list.keep_once(&resource);
        batch.push(self.cpu(index), src);
        true
    }
}

/// The entry slot to copy for `view`, the record at `handle`, and the host
/// copy it shows, if the entry holds that view as the copy stands now
/// (each other case counted).
pub(crate) fn source(
    view: &View,
    handle: u64,
) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource)> {
    {
        let cpu = cpu()?;
        // SAFETY: the handle is a descriptor slot in title memory, as the
        // caller read the view from it (32 bytes).
        let words = unsafe { (handle as *const [u32; 4]).read_unaligned() };
        let e = words[3];
        if words[0] != crate::descriptor::VIEW_TAG
            || !(victory_shader::emit::RECORD_TEXTURE_NULLS..CAP).contains(&e)
        {
            count(1);
            return None;
        }
        let mut state = STATE[e as usize].load(Acquire);
        let owned =
            OWNER[e as usize].load(Relaxed) == u64::from(words[2]) << 32 | u64::from(words[1]);
        // A buffer entry not made when its view was (no host copy found
        // then): made here, once per change of the copies' tables.
        if state & MADE == 0
            && owned
            && buffers_on()
            && STAMP[e as usize].load(Relaxed) != crate::shadow::tables_count()
            && is_buffer_entry(view)
        {
            count(11);
            if crate::record_textures::remake(e) {
                state = STATE[e as usize].load(Acquire);
            }
        }
        if state & MADE == 0 {
            count(2);
            return None;
        }
        if !owned {
            count(3);
            return None;
        }
        if state & BUFFER != 0 {
            return buffer_source(cpu, e, state, view);
        }
        let Some(texture) = title_texture(view) else {
            count(5);
            return None;
        };
        let Some(host) = crate::resource::host_copy_made(texture as crate::object::This) else {
            count(4);
            return None;
        };
        let raw = windows::core::Interface::as_raw(&host.texture) as usize;
        if state >> 10 != raw as u64 || (state >> 2) & 0xFF != shown(&host) {
            count(4);
            return None;
        }
        count(0);
        Some((
            cpu.at(e * 2 + ((state >> 1) & 1) as u32),
            host.texture.clone(),
        ))
    }
}

/// [`source`] for buffer entry `e` (`state` read): copied if the host copy
/// it shows is the one its view is made on now (asked again once the
/// copies' tables changed since; made again if another).
fn buffer_source(
    cpu: &Cpu,
    e: u32,
    state: u64,
    view: &View,
) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource)> {
    let now = crate::shadow::tables_count();
    let mut state = state;
    if STAMP[e as usize].load(Relaxed) != now {
        let home =
            super::srv_buffer_home(view).map(|b| windows::core::Interface::as_raw(&b) as u64);
        if home.is_some_and(|raw| (state & !BUFFER) >> 10 == raw) {
            STAMP[e as usize].store(now, Relaxed);
            count(10);
        } else {
            // Another copy now (or none): made again, under the entries'
            // lock, into the entry's other slot.
            count(11);
            if !crate::record_textures::remake(e) {
                return None;
            }
            state = STATE[e as usize].load(Acquire);
            if state & MADE == 0 || state & BUFFER == 0 || STAMP[e as usize].load(Relaxed) != now {
                return None;
            }
        }
    }
    let slot = e * 2 + ((state >> 1) & 1) as u32;
    let resource = kept(slot as usize)?;
    count(9);
    Some((cpu.at(slot), resource))
}

/// With the frame lines.
pub(crate) fn line(frames: f64) {
    if !launch_on() || frames <= 0.0 {
        return;
    }
    let c = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "fill by index per frame (VICTORY_FILL_INDEX={}): {:.0} texture views copied from their entry; made as before: {:.0} no entry in the record, {:.0} entry not made, {:.0} entry holds another view, {:.0} host copy not the entry's, {:.0} not a texture; entries {:.1} made, {:.1} made again, {:.1} refused; {:.0} buffer views copied from their entry, {:.1} buffer entries asked again after the copies' tables changed, {:.1} made again on another copy, {:.1} buffer entries made (VICTORY_FILL_BUFFERS={})",
        u8::from(on()),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        c[9],
        c[10],
        c[11],
        c[12],
        u8::from(buffers_on()),
    );
}
