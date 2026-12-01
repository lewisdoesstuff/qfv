//! What the layer asks Direct3D about its resources and views, asked less.
//!
//! Run 156's capture (an Nsight replay of a world frame) counted, per frame,
//! 281,159 `ID3D12Resource::GetDesc` and 87,397 `CreateShaderResourceView`
//! calls of ours. Measured here (`tests::view_call_bench`): a `GetDesc` is
//! 24 ns, a shader view 142-165 ns, a copy of one descriptor 8.5 ns; some
//! 6.7 and 13-14 ms of processor time a frame, over the threads that make
//! them. (`CreateConstantBufferView`, 12 ns, and `GetGPUVirtualAddress`,
//! 1.4 ns, 21,000 a frame each, are not worth keeping.)
//!
//! - Descriptions (`VICTORY_DESC_CACHE=0` asks every time, as before): a
//!   resource's description never changes, so the records that hold our
//!   resources keep it from their making (`Shadow::desc`,
//!   `HostTexture::desc`), and the places that ask take it from there
//!   ([`resource_desc!`]). Each place is counted by its file and line
//!   (diagnostics), so the log says which ones still ask.
//! - Shader views (`VICTORY_SRV_CACHE=1`; off by default): the host heap
//!   makes a slot again whenever the title writes a view there, and the
//!   title writes the same views again into other slots frame after frame.
//!   A view made once is kept in a heap the processor alone sees, by its
//!   resource and description, and copied from there ([`srv`]). An entry
//!   holds its resource (a pointer let go and taken again by another
//!   resource would otherwise name the wrong one), so it lets the resource
//!   go only when it is dropped: when not used for two turns of a second
//!   ([`TURN`]), or never kept past [`CAP`] entries. What only the cache
//!   still holds is counted (diagnostics).

// The counters are read and written in diagnostics builds only.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Whether kept descriptions are used (`VICTORY_DESC_CACHE=0`: not).
pub(crate) fn desc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESC_CACHE").is_none_or(|v| v != "0"))
}

/// Whether shader views are kept and copied (`VICTORY_SRV_CACHE=1`).
pub(crate) fn srv_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SRV_CACHE").is_some_and(|v| v == "1"))
}

/// A place that asks for a resource's description ([`resource_desc!`]).
pub(crate) struct Site {
    name: &'static str,
    asked: AtomicU64,
    kept: AtomicU64,
    listed: AtomicBool,
}

impl Site {
    pub(crate) const fn new(name: &'static str) -> Site {
        Site {
            name,
            asked: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            listed: AtomicBool::new(false),
        }
    }
}

/// The places counted so far (diagnostics).
static SITES: Mutex<Vec<&'static Site>> = Mutex::new(Vec::new());

/// `r`'s description: `stored` (the one its record keeps) if there is one
/// and [`desc_on`], else Direct3D's answer.
#[inline]
pub(crate) fn get(
    site: &'static Site,
    r: &ID3D12Resource,
    stored: Option<&D3D12_RESOURCE_DESC>,
) -> D3D12_RESOURCE_DESC {
    let kept = stored.filter(|_| desc_on());
    #[cfg(feature = "diagnostics")]
    {
        if !site.listed.swap(true, Relaxed) {
            SITES.lock().unwrap_or_else(|e| e.into_inner()).push(site);
        }
        if kept.is_some() {
            site.kept.fetch_add(1, Relaxed);
        } else {
            site.asked.fetch_add(1, Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = site;
    match kept {
        Some(d) => *d,
        // SAFETY: a live resource.
        None => unsafe { r.GetDesc() },
    }
}

/// `resource_desc!(r)` or `resource_desc!(r, stored)`: [`get`], counted
/// at this place.
macro_rules! resource_desc {
    ($r:expr) => {
        $crate::desc_cache::resource_desc!($r, None)
    };
    ($r:expr, $stored:expr) => {{
        static SITE: $crate::desc_cache::Site =
            $crate::desc_cache::Site::new(concat!(file!(), ":", line!()));
        $crate::desc_cache::get(&SITE, $r, $stored)
    }};
}
pub(crate) use resource_desc;

/// Shader views: made directly (texture, buffer), and with the cache:
/// copied from it, made into it, made directly because it was full.
static VIEWS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The most views kept.
const CAP: u32 = 65_536;
/// How long a turn is: an entry not used in this turn or the last is
/// dropped.
const TURN: std::time::Duration = std::time::Duration::from_secs(1);

/// A view by its resource and description (the description's fields that
/// its dimension uses, padding left out; `none`: the resource's own view).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    resource: usize,
    none: bool,
    head: [u32; 3],
    union: [u32; 6],
}

fn key(resource: usize, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Key {
    let mut k = Key {
        resource,
        none: desc.is_none(),
        head: [0; 3],
        union: [0; 6],
    };
    if let Some(d) = desc {
        k.head = [
            d.Format.0 as u32,
            d.ViewDimension.0 as u32,
            d.Shader4ComponentMapping,
        ];
        // The bytes of the union's member for this dimension (u32s and
        // f32s, a buffer's leading u64): read as u32s, the rest zero.
        let words = match d.ViewDimension.0 {
            1 => 5,     // buffer: u64, 3 x u32
            2 => 3,     // 1D
            3 => 5,     // 1D array
            4 => 4,     // 2D
            5 => 6,     // 2D array
            6 => 0,     // 2D multisample
            7 => 2,     // 2D multisample array
            8 | 9 => 3, // 3D, cube
            10 => 5,    // cube array
            11 => 2,    // acceleration structure: a u64
            _ => 6,
        };
        let at = std::ptr::from_ref(&d.Anonymous).cast::<u32>();
        for (i, w) in k.union.iter_mut().take(words).enumerate() {
            // SAFETY: inside the union member the dimension names, which
            // the description's maker set.
            *w = unsafe { at.add(i).read() };
        }
    }
    k
}

struct Entry {
    resource: ID3D12Resource,
    slot: u32,
    used: u64,
}

/// The views kept, in a heap of `cap` descriptors the processor alone sees.
struct Cache {
    /// Held: the kept views live in it.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    cap: u32,
    map: HashMap<Key, Entry>,
    free: Vec<u32>,
    next: u32,
    turn: u64,
    turned: std::time::Instant,
    /// Diagnostics, at the last turn: entries whose resource only the
    /// cache holds, and their bytes on the card.
    alone: (u64, u64),
}

/// What [`Cache::view`] did.
#[derive(Debug, PartialEq, Eq)]
enum Done {
    /// Copied from a view kept before.
    Copied,
    /// Made into the cache, and copied.
    Made,
    /// Not done: the cache is full (the caller makes the view itself).
    Full,
}

static CACHE: Mutex<Option<Option<Cache>>> = Mutex::new(None);

impl Cache {
    fn new(device: &ID3D12Device, cap: u32) -> Option<Cache> {
        // SAFETY: a plain creation on our device.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: cap,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .ok()?;
        // SAFETY: plain queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
            )
        };
        Some(Cache {
            _heap: heap,
            start,
            step,
            cap,
            map: HashMap::new(),
            free: Vec::new(),
            next: 0,
            turn: 2,
            turned: std::time::Instant::now(),
            alone: (0, 0),
        })
    }

    fn cpu(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        }
    }

    /// Once a [`TURN`]: [`Cache::turn_now`].
    fn maybe_turn(&mut self, device: &ID3D12Device) {
        if self.turned.elapsed() >= TURN {
            self.turned = std::time::Instant::now();
            self.turn_now(device);
        }
    }

    /// Drops the entries not used in this turn or the one before, letting
    /// their resources go, and starts a turn.
    fn turn_now(&mut self, device: &ID3D12Device) {
        self.turn += 1;
        let turn = self.turn;
        let free = &mut self.free;
        self.map.retain(|_, e| {
            let keep = e.used + 1 >= turn;
            if !keep {
                free.push(e.slot);
            }
            keep
        });
        #[cfg(feature = "diagnostics")]
        {
            self.alone = (0, 0);
            for e in self.map.values() {
                if alone(&e.resource) {
                    self.alone.0 += 1;
                    // SAFETY: plain queries on live objects.
                    self.alone.1 += unsafe {
                        device
                            .GetResourceAllocationInfo(0, &[e.resource.GetDesc()])
                            .SizeInBytes
                    };
                }
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = device;
    }

    /// Makes the view `(resource, desc)` at `at` from the one kept, or
    /// keeps it first.
    fn view(
        &mut self,
        device: &ID3D12Device,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Done {
        let k = key(resource.as_raw() as usize, desc);
        let turn = self.turn;
        let (slot, done) = match self.map.get_mut(&k) {
            Some(e) => {
                e.used = turn;
                (e.slot, Done::Copied)
            }
            None => {
                let slot = match self.free.pop() {
                    Some(slot) => slot,
                    None if self.next < self.cap => {
                        self.next += 1;
                        self.next - 1
                    }
                    None => return Done::Full,
                };
                // SAFETY: a live resource and a slot of the cache's heap.
                unsafe {
                    device.CreateShaderResourceView(
                        resource,
                        desc.map(std::ptr::from_ref),
                        self.cpu(slot),
                    )
                };
                self.map.insert(
                    k,
                    Entry {
                        resource: resource.clone(),
                        slot,
                        used: turn,
                    },
                );
                (slot, Done::Made)
            }
        };
        // The caller holds the cache: the slot is not given to another
        // view meanwhile.
        // SAFETY: a slot of the cache's heap, and one of the caller's.
        unsafe {
            device.CopyDescriptorsSimple(
                1,
                at,
                self.cpu(slot),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        };
        done
    }
}

/// Whether the cache's reference (`r`, an entry's) is the only one.
#[cfg(feature = "diagnostics")]
fn alone(r: &ID3D12Resource) -> bool {
    references(r) == 0
}

/// How many references `r` has, not counting the caller's `r` itself.
#[cfg(any(test, feature = "diagnostics"))]
fn references(r: &ID3D12Resource) -> u32 {
    // SAFETY: a reference taken and given back; the count it reports
    // counts it and the caller's.
    unsafe {
        let raw = r.as_raw();
        // Every COM object starts with its vtable, which starts with
        // IUnknown's.
        let vtable = &**raw.cast::<*const windows::core::IUnknown_Vtbl>();
        let n = (vtable.AddRef)(raw);
        (vtable.Release)(raw);
        n - 2
    }
}

/// Makes a shader view of `resource` (`desc`: none for its own) at `at`:
/// with [`srv_on`] a copy of the same view kept from before, or made into
/// the cache and copied. `buffer`: the resource is a buffer (counted apart).
pub(crate) fn srv(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    buffer: bool,
) {
    if srv_on() {
        let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cache) = guard.get_or_insert_with(|| Cache::new(device, CAP)) {
            cache.maybe_turn(device);
            let done = cache.view(device, resource, desc, at);
            #[cfg(feature = "diagnostics")]
            VIEWS[match done {
                Done::Copied => 2,
                Done::Made => 3,
                Done::Full => 4,
            }]
            .fetch_add(1, Relaxed);
            if done != Done::Full {
                return;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    VIEWS[usize::from(buffer)].fetch_add(1, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = buffer;
    // SAFETY: a live resource and a slot of the caller's heap.
    unsafe { device.CreateShaderResourceView(resource, desc.map(std::ptr::from_ref), at) };
}

/// How many of the cache's views hold `resource` (by its raw pointer):
/// references to it that no slot the card reads holds. `None` if the cache
/// is busy (not waited for). For the hang ring (`crate::hang_ring`).
pub(crate) fn holds(resource: usize) -> Option<u32> {
    let guard = CACHE.try_lock().ok()?;
    let Some(Some(cache)) = guard.as_ref() else {
        return Some(0);
    };
    Some(
        cache
            .map
            .values()
            .filter(|e| windows::core::Interface::as_raw(&e.resource) as usize == resource)
            .count() as u32,
    )
}

/// The report's lines (diagnostics).
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let [texture, buffer, hit, made, full] =
            [0, 1, 2, 3, 4].map(|i| VIEWS[i].swap(0, Relaxed) as f64 / frames);
        let (entries, alone) = CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(Option::as_ref)
            .map_or((0, (0, 0)), |c| (c.map.len(), c.alone));
        tracing::info!(
            "shader views per frame (VICTORY_SRV_CACHE: {}): made directly {texture:.0} of textures, {buffer:.0} of buffers; \
             cache: {hit:.0} copied, {made:.0} made into it, {full:.0} made directly when full; {entries} kept, \
             {} of them held by the cache alone ({:.1} MB)",
            if srv_on() { "on" } else { "off" },
            alone.0,
            alone.1 as f64 / 1e6,
        );
        let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let mut counts: Vec<(&str, f64, f64)> = sites
            .iter()
            .map(|s| {
                (
                    s.name,
                    s.asked.swap(0, Relaxed) as f64 / frames,
                    s.kept.swap(0, Relaxed) as f64 / frames,
                )
            })
            .filter(|c| c.1 + c.2 >= 1.0)
            .collect();
        counts.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));
        let (asked, kept) = counts
            .iter()
            .fold((0.0, 0.0), |s, c| (s.0 + c.1, s.1 + c.2));
        let top: Vec<String> = counts
            .iter()
            .take(16)
            .map(|c| {
                format!(
                    "{} {:.0}/{:.0}",
                    c.0.rsplit(['\\', '/']).next().unwrap_or(c.0),
                    c.1,
                    c.2
                )
            })
            .collect();
        tracing::info!(
            "resource descriptions per frame (VICTORY_DESC_CACHE: {}): {asked:.0} asked of Direct3D, {kept:.0} kept; \
             by place (asked/kept): {}",
            if desc_on() { "on" } else { "off" },
            top.join(", "),
        );
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    /// A 2D view of `levels` levels, its padding and unused union bytes
    /// filled with `junk`.
    fn view_2d(levels: u32, junk: u8) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        let mut d = std::mem::MaybeUninit::<D3D12_SHADER_RESOURCE_VIEW_DESC>::uninit();
        // SAFETY: every byte written, then the fields set.
        unsafe {
            d.as_mut_ptr()
                .cast::<u8>()
                .write_bytes(junk, size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>());
            let v = d.assume_init_mut();
            v.Format = DXGI_FORMAT_BC1_UNORM;
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            v.Shader4ComponentMapping = 5768;
            v.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: levels,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            };
            d.assume_init()
        }
    }

    /// Views are told apart by what they say, not by the bytes they leave
    /// unset.
    #[test]
    fn keys_ignore_unset_bytes_and_tell_fields_apart() {
        let (a, b) = (view_2d(9, 0x00), view_2d(9, 0xab));
        assert!(
            key(1, Some(&a)) == key(1, Some(&b)),
            "padding and the union's rest"
        );
        assert!(key(1, Some(&a)) != key(1, Some(&view_2d(8, 0))), "levels");
        assert!(key(1, Some(&a)) != key(2, Some(&a)), "resource");
        assert!(key(1, Some(&a)) != key(1, None), "the resource's own view");
        let buffer = |first: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: 16,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        assert!(
            key(1, Some(&buffer(1 << 33))) != key(1, Some(&buffer(0))),
            "a buffer's high offset bits"
        );
        assert!(key(1, Some(&buffer(7))) == key(1, Some(&buffer(7))));
    }

    /// Made once, copied after; full past its size; an entry not used for
    /// two turns is dropped with its reference, and its slot used again. A
    /// copied view holds the same bytes as one made directly.
    #[test]
    fn gpu_views_are_kept_copied_and_let_go() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let device = &host.device;
        let buffer = host.uav_buffer(1 << 16).unwrap();
        let Some(mut cache) = Cache::new(device, 2) else {
            return;
        };
        // SAFETY: a plain creation and queries.
        let (out, step) = unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .unwrap();
            let start = heap.GetCPUDescriptorHandleForHeapStart();
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            ((heap, start), step as usize)
        };
        let slot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: out.1.ptr + i * step,
        };
        let raw = |first: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: 64,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let held = references(&buffer);
        assert_eq!(
            cache.view(device, &buffer, Some(&raw(0)), slot(0)),
            Done::Made
        );
        assert_eq!(references(&buffer), held + 1, "the entry holds the buffer");
        assert_eq!(
            cache.view(device, &buffer, Some(&raw(0)), slot(1)),
            Done::Copied
        );
        // SAFETY: a plain creation into our heap.
        unsafe { device.CreateShaderResourceView(&buffer, Some(&raw(0)), slot(2)) };
        // SAFETY: descriptors of a heap the processor sees are its memory.
        let bytes = |i: usize| unsafe {
            std::slice::from_raw_parts(slot(i).ptr as *const u8, step).to_vec()
        };
        assert_eq!(bytes(1), bytes(2), "a copied view is the view");
        assert_eq!(
            cache.view(device, &buffer, Some(&raw(64)), slot(3)),
            Done::Made
        );
        assert_eq!(
            cache.view(device, &buffer, Some(&raw(128)), slot(3)),
            Done::Full
        );
        // The first used again in this turn: kept; the second not: kept for
        // one more turn, then dropped.
        cache.turn_now(device);
        assert_eq!(
            cache.view(device, &buffer, Some(&raw(0)), slot(1)),
            Done::Copied
        );
        cache.turn_now(device);
        assert_eq!(cache.map.len(), 1, "the unused entry dropped");
        assert_eq!(references(&buffer), held + 1);
        assert_eq!(
            cache.view(device, &buffer, Some(&raw(128)), slot(3)),
            Done::Made,
            "its slot used again"
        );
        cache.turn_now(device);
        cache.turn_now(device);
        cache.turn_now(device);
        assert!(cache.map.is_empty());
        assert_eq!(references(&buffer), held, "every reference let go");
    }

    /// What the calls our layer makes per view cost, per call: `GetDesc`,
    /// `GetGPUVirtualAddress`, `CreateShaderResourceView` (a texture's and
    /// a raw buffer's), `CreateConstantBufferView`, against
    /// `CopyDescriptorsSimple` of one descriptor from a heap the CPU only
    /// sees and a locked map lookup (`cargo test --release -p victory-gpu
    /// -- --ignored --nocapture view_call_bench`).
    #[test]
    #[ignore]
    fn gpu_view_call_bench() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let device = &host.device;
        let buffer = host.uav_buffer(1 << 20).unwrap();
        // SAFETY: plain creations on our device.
        let (texture, visible, cpu) = unsafe {
            let mut texture: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 256,
                        Height: 256,
                        DepthOrArraySize: 1,
                        MipLevels: 9,
                        Format: DXGI_FORMAT_BC1_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut texture,
                )
                .unwrap();
            let heap = |flags| -> ID3D12DescriptorHeap {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 4096,
                        Flags: flags,
                        NodeMask: 0,
                    })
                    .unwrap()
            };
            (
                texture.unwrap(),
                heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE),
                heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE),
            )
        };
        // SAFETY: plain queries.
        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;
        let (vis, cpu0) = unsafe {
            (
                visible.GetCPUDescriptorHandleForHeapStart(),
                cpu.GetCPUDescriptorHandleForHeapStart(),
            )
        };
        let slot = |base: D3D12_CPU_DESCRIPTOR_HANDLE, i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base.ptr + (i & 4095) * step,
        };
        let tex_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC1_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 64,
                    NumElements: 1024,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        const N: usize = 400_000;
        let time = |what: &str, f: &mut dyn FnMut(usize)| {
            for i in 0..1000 {
                f(i);
            }
            let started = std::time::Instant::now();
            for i in 0..N {
                f(i);
            }
            let ns = started.elapsed().as_secs_f64() * 1e9 / N as f64;
            println!("{what:<44} {ns:>7.1} ns/call");
            ns
        };
        let mut sum = 0u64;
        // SAFETY (all below): live objects of our device, slots inside
        // our heaps.
        time("GetDesc", &mut |_| {
            sum = sum.wrapping_add(unsafe { texture.GetDesc() }.Width);
        });
        time("GetGPUVirtualAddress", &mut |_| {
            sum = sum.wrapping_add(unsafe { buffer.GetGPUVirtualAddress() });
        });
        time("CreateShaderResourceView (texture)", &mut |i| unsafe {
            device.CreateShaderResourceView(&texture, Some(&tex_srv), slot(vis, i));
        });
        time("CreateShaderResourceView (raw buffer)", &mut |i| unsafe {
            device.CreateShaderResourceView(&buffer, Some(&raw_srv), slot(vis, i));
        });
        time("CreateConstantBufferView", &mut |i| unsafe {
            device.CreateConstantBufferView(
                Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: gpu + ((i & 63) * 256) as u64,
                    SizeInBytes: 256,
                }),
                slot(vis, i),
            );
        });
        unsafe {
            device.CreateShaderResourceView(&texture, Some(&tex_srv), cpu0);
        }
        time(
            "CopyDescriptorsSimple (1, from CPU heap)",
            &mut |i| unsafe {
                device.CopyDescriptorsSimple(
                    1,
                    slot(vis, i),
                    cpu0,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            },
        );
        let map: std::sync::Mutex<std::collections::HashMap<usize, u64>> =
            std::sync::Mutex::new((0..4096usize).map(|i| (i * 64, i as u64)).collect());
        time("locked HashMap lookup (4096 entries)", &mut |i| {
            sum = sum.wrapping_add(*map.lock().unwrap().get(&((i & 4095) * 64)).unwrap());
        });
        println!("({sum})");
    }
}
