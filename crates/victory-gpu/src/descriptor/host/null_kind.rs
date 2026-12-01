//! A view-heap slot whose view went is made null of the kind it held
//! (`VICTORY_NULL_KIND`; on, `=0` as before: a null 2D texture view), and
//! what each path that leaves a slot null wrote, counted and logged.
//!
//! Run 384's dump (GPU agent, `gpu-passes/fault384/`): a compute shader
//! read view-heap slot `(table + 64) / 32` as a raw buffer UAV (the
//! title's used-resource entry says UAV) and the descriptor there decoded
//! to a base of 0: the load at 0x1080 faulted. The host slots of title
//! views that went (a stale generation, a released resource) were made
//! [`super::null_view`], a null *2D texture SRV*, whatever they held; read
//! as a buffer UAV, that is a texture descriptor's words taken as a
//! buffer's base and size. The console reads such a slot as a zero
//! descriptor (no records: zeros). Each title slot now keeps the kind of
//! the view it was last made from ([`kind_of`]), and a slot whose view
//! went gets a null of that kind.
//!
//! The log is shared with the picture agent's (`make` refusals): one line
//! per event, `null-view path=<..> wrote=<kind|null2d|left> was=<kind|?>
//! slot=<index> view=<..>`, at most 16 a second, and the counts by path in
//! the frame-rate lines. shortcut: slots never written stay the null 2D
//! view (nothing says what a shader reads them as); their reads are not
//! counted.

use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};

use super::super::View;
use super::{HostHeap, null_buffer_view, null_like, null_uav_desc, null_view};
use crate::host::host;

/// Whether a slot whose view went gets a null of the kind it held.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NULL_KIND").is_none_or(|v| v != "0"))
}

/// Kinds (the high byte; the low one is the title's view dimension).
const UNKNOWN: u16 = 0;
const BUFFER_SRV: u16 = 1 << 8;
const BUFFER_UAV: u16 = 2 << 8;
const TEXTURE_SRV: u16 = 3 << 8;
const TEXTURE_UAV: u16 = 4 << 8;
const CONSTANT: u16 = 5 << 8;
const KINDS: usize = 6;
/// A buffer UAV's low byte: 1 if the host view is typed, 0 raw. The host
/// makes raw and structured views raw (`raw_window`), and translated
/// shaders read those as raw buffers (run 384: props 0x100B); a typed null
/// there is a view of the wrong type.
const TYPED: u16 = 1;

/// Whether a title buffer UAV (D3D12's words: format, dimension, first
/// element, elements, stride, counter offset, flags) is made typed on the
/// host: a format, no stride, not raw.
fn uav_typed(desc: Option<[u32; 10]>) -> u16 {
    const R32_TYPELESS: u32 = 39;
    desc.map_or(0, |d| {
        u16::from(d[0] != 0 && d[0] != R32_TYPELESS && d[5] == 0 && d[8] & 1 == 0)
    })
}
const KIND_NAMES: [&str; KINDS] = [
    "?",
    "buffer-srv",
    "buffer-uav",
    "texture-srv",
    "texture-uav",
    "cbv",
];

/// The kind of the null [`super::null_for`] makes for `view`: the same
/// questions in the same order (a buffer by its resource, or by the title's
/// view dimension 1).
pub(crate) fn kind_of(view: &View) -> u16 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    let dim = |d: u32| (d & 0xff) as u16;
    match view {
        View::Unordered(r, _, desc) => {
            if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) {
                BUFFER_UAV | uav_typed(*desc)
            } else {
                TEXTURE_UAV | desc.map_or(0, |d| dim(d[1]))
            }
        }
        View::Placed(true, resource, desc) => {
            if resource[0] == 1 {
                BUFFER_UAV
            } else {
                TEXTURE_UAV | dim(desc[1])
            }
        }
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => BUFFER_SRV,
        View::Placed(false, resource, _) if resource[0] == 1 => BUFFER_SRV,
        View::Shader(_, Some(desc)) => TEXTURE_SRV | dim(desc[1]),
        View::Placed(false, _, desc) => TEXTURE_SRV | dim(desc[1]),
        View::Constant(..) => CONSTANT,
        _ => UNKNOWN,
    }
}

/// Whether `view` is a buffer UAV the host makes typed ([`TYPED`]).
pub(super) fn typed_uav(view: &View) -> bool {
    matches!(view, View::Unordered(_, _, desc) if uav_typed(*desc) == TYPED)
}

/// A null buffer UAV: typed (`R32_UINT`), or raw (`R32_TYPELESS`, the raw
/// flag), as translated shaders read the raw and structured ones; with
/// `VICTORY_NULL_KIND=0` typed always, as before.
pub(super) fn null_buffer_uav(typed: bool, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let typed = typed || !on();
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: if typed {
            DXGI_FORMAT_R32_UINT
        } else {
            DXGI_FORMAT_R32_TYPELESS
        },
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                NumElements: 1,
                Flags: if typed {
                    D3D12_BUFFER_UAV_FLAG_NONE
                } else {
                    D3D12_BUFFER_UAV_FLAG_RAW
                },
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null of kind `kind` at `at`.
fn null_of(kind: u16, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let dimension = u32::from(kind & 0xff);
    match kind & 0xff00 {
        BUFFER_SRV => null_buffer_view(at),
        BUFFER_UAV => null_buffer_uav(kind & 0xff == TYPED, at),
        TEXTURE_UAV => {
            let desc = null_uav_desc((dimension != 0).then_some(dimension));
            // SAFETY: as above.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    at,
                )
            };
        }
        TEXTURE_SRV => {
            let mut words = [0u32; 10];
            words[1] = dimension;
            null_like(&words, at);
        }
        CONSTANT => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => null_view(at),
    }
}

/// Paths that leave a title slot null.
#[derive(Clone, Copy)]
pub(crate) enum Path {
    /// `mirror`/`mirror_locked`: the record names no view (now).
    Mirror = 0,
    /// `unmake`: a view of other memory made the slot stale.
    Unmake = 1,
}

const PATHS: usize = 2;
const PATH_NAMES: [&str; PATHS] = ["mirror", "unmake"];

/// Since the last frame-rate line, by path and the kind the slot held:
/// slots made null (of their kind, or 2D with the switch off), and slots
/// left as they were (no view, and none made there since).
static WROTE: [[AtomicU64; KINDS]; PATHS] = [const { [const { AtomicU64::new(0) }; KINDS] }; PATHS];
static LEFT: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Events logged in this frame-rate line's time (at most 16).
static LOGGED: AtomicU32 = AtomicU32::new(0);

fn class(kind: u16) -> usize {
    usize::from(kind >> 8).min(KINDS - 1)
}

fn log(path: &str, wrote: &str, was: u16, slot: u32) {
    // (Read first: once 16 are said, the line stays shared, not taken by
    // every null written; lock audit.)
    if LOGGED.load(Relaxed) < 16 && LOGGED.fetch_add(1, Relaxed) < 16 {
        tracing::info!(
            "null-view path={path} wrote={wrote} was={}{} slot={slot} view=-",
            KIND_NAMES[class(was)],
            if was & 0xff != 0 {
                format!("/{}", was & 0xff)
            } else {
                String::new()
            },
        );
    }
}

impl HostHeap {
    /// Notes that title slot `index` was just made (or made null) from
    /// `view`: the kind a null there takes if the view goes.
    pub(crate) fn note_kind(&self, index: u32, view: &View) {
        if let Some(k) = self.kinds.get(index as usize) {
            k.store(kind_of(view), Relaxed);
        }
    }

    /// Whether title slot `index`, at key 0, holds the null `null_for(view)`
    /// would make there: its noted kind is `view`'s (known), with the
    /// switch on. Every path that leaves a slot at key 0 writes the null of
    /// the kind it notes and keeps nothing (`mirror_locked`'s later and
    /// retry ways, `unmake`, [`HostHeap::null_gone`]); with the switch off
    /// `null_gone` writes a 2D null, so not then.
    pub(crate) fn null_already(&self, index: u32, view: &View) -> bool {
        if self.sampler || !on() {
            return false;
        }
        let k = kind_of(view);
        k != UNKNOWN
            && self
                .kinds
                .get(index as usize)
                .is_some_and(|s| s.load(Relaxed) == k)
    }

    /// Title slot `index`'s view went (`path`): made null of the kind it
    /// held ([`on`]; else the null 2D view, as before), and let go of what
    /// it held.
    pub(crate) fn null_gone(&self, index: u32, path: Path) {
        if self.sampler {
            self.make_null(index);
            return;
        }
        let was = self
            .kinds
            .get(index as usize)
            .map_or(UNKNOWN, |k| k.load(Relaxed));
        WROTE[path as usize][class(was)].fetch_add(1, Relaxed);
        if on() {
            null_of(was, self.cpu(index));
            log(
                PATH_NAMES[path as usize],
                if was == UNKNOWN { "null2d" } else { "kind" },
                was,
                index,
            );
        } else {
            null_view(self.cpu(index));
            log(PATH_NAMES[path as usize], "null2d", was, index);
        }
        self.keep(index, None);
    }

    /// Title slot `index`'s record names no view and nothing was made there
    /// since: it is left as it was (the null its last view's going made, or
    /// the null 2D view every slot starts with).
    pub(crate) fn null_left(&self, index: u32) {
        if self.sampler {
            return;
        }
        let was = self
            .kinds
            .get(index as usize)
            .map_or(UNKNOWN, |k| k.load(Relaxed));
        LEFT[class(was)].fetch_add(1, Relaxed);
        log("mirror", "left", was, index);
    }
}

/// A new heap's per-slot kinds (`count` title slots, all unknown).
pub(crate) fn kinds(count: u32) -> Box<[AtomicU16]> {
    (0..count).map(|_| AtomicU16::new(UNKNOWN)).collect()
}

/// The frame-rate line: per path, the slots made null, by the kind they
/// held, and the slots left as they were.
pub(crate) fn line(frames: f64) {
    LOGGED.store(0, Relaxed);
    let take = |c: &AtomicU64| c.swap(0, Relaxed) as f64 / frames;
    let by_kind = |row: &[AtomicU64; KINDS]| {
        let v: Vec<f64> = row.iter().map(take).collect();
        let all: f64 = v.iter().sum();
        let parts: Vec<String> = KIND_NAMES
            .iter()
            .zip(&v)
            .filter(|(_, n)| **n > 0.0)
            .map(|(k, n)| format!("{k} {n:.1}"))
            .collect();
        (all, parts.join(", "))
    };
    let (mirror, mk) = by_kind(&WROTE[Path::Mirror as usize]);
    let (unmake, uk) = by_kind(&WROTE[Path::Unmake as usize]);
    let (left, lk) = by_kind(&LEFT);
    if mirror + unmake + left == 0.0 {
        return;
    }
    tracing::info!(
        "view-heap slots left null per frame (VICTORY_NULL_KIND: {}): views gone {mirror:.1} [{mk}], made stale {unmake:.1} [{uk}], records with no view left as they were {left:.1} [{lk}] (by the kind each slot last held)",
        if on() {
            "on, a null of that kind"
        } else {
            "off, a null 2D view"
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Views are classed as `null_for` makes their nulls: by the title's
    /// view dimension when the resource says nothing.
    #[test]
    fn views_are_classed_by_the_null_they_get() {
        let srv_buffer = View::Shader(0, Some([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
        let uav_buffer = View::Unordered(0, 0, Some([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
        let uav_3d = View::Unordered(0, 0, Some([0, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        let srv_cube = View::Shader(0, Some([0, 9, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(kind_of(&srv_buffer), BUFFER_SRV);
        assert_eq!(kind_of(&uav_buffer), BUFFER_UAV);
        // Typed (R32_UINT, no stride, not raw) against raw and structured.
        let typed = View::Unordered(0, 0, Some([42, 1, 0, 0, 16, 0, 0, 0, 0, 0]));
        let raw = View::Unordered(0, 0, Some([39, 1, 0, 0, 16, 0, 0, 0, 1, 0]));
        let structured = View::Unordered(0, 0, Some([0, 1, 0, 0, 16, 32, 0, 0, 0, 0]));
        assert_eq!(kind_of(&typed), BUFFER_UAV | TYPED);
        assert_eq!(kind_of(&raw), BUFFER_UAV);
        assert_eq!(kind_of(&structured), BUFFER_UAV);
        assert_eq!(kind_of(&uav_3d), TEXTURE_UAV | 8);
        assert_eq!(kind_of(&srv_cube), TEXTURE_SRV | 9);
        assert_eq!(kind_of(&View::Constant(0x1000, 256)), CONSTANT);
        assert_eq!(class(TEXTURE_UAV | 8), 4);
    }

    /// A slot made from a buffer UAV whose view goes is made a null of that
    /// kind, counted under it; a slot never made is counted as unknown.
    #[test]
    fn gpu_a_gone_view_is_made_null_of_the_kind_it_held() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.note_kind(
            1,
            &View::Unordered(0, 0, Some([0, 1, 0, 0, 0, 0, 0, 0, 0, 0])),
        );
        let before = WROTE[Path::Mirror as usize][class(BUFFER_UAV)].load(Relaxed);
        heap.null_gone(1, Path::Mirror);
        assert!(WROTE[Path::Mirror as usize][class(BUFFER_UAV)].load(Relaxed) > before);
        let unknown = WROTE[Path::Unmake as usize][class(UNKNOWN)].load(Relaxed);
        heap.null_gone(2, Path::Unmake);
        assert!(WROTE[Path::Unmake as usize][class(UNKNOWN)].load(Relaxed) > unknown);
        // The kind stays until the slot is made from another view.
        assert_eq!(heap.kinds[1].load(Relaxed), BUFFER_UAV);
    }
}
