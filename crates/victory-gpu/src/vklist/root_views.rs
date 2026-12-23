//! How a root view's address becomes a card range: alignment, the most it may
//! name, and which of its bytes count as used or written.

use super::*;

/// Root CBVs bound off 16 bytes (all time; runs 2404/2405: none in 3 laps).
pub(crate) static ROOT_CBV_OFF16: AtomicU64 = AtomicU64::new(0);

/// H19 (`VICTORY_VK_ROOT_CBV_A16`, ported from H17b-1): the address a root
/// CBV at `at` is bound at. With `a16` (the shader's one `Aligned 16` load a
/// row, no branch) a CBV off 16 bytes is bound at `at & !15`, so the load's
/// promise holds and never faults (on NVIDIA a misaligned `LDG.E.128` loses
/// the device): its rows then read from up to 12 bytes early (wrong
/// constants, counted and warned; D3D12 puts root CBVs on 256 bytes). Without
/// `a16`, as given (`Aligned 4`).
pub(super) fn root_cbv_at(at: u64, a16: bool) -> u64 {
    if at & 15 == 0 {
        return at;
    }
    let n = ROOT_CBV_OFF16.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            count = n,
            address = format_args!("{at:#x}"),
            a16,
            "vk: a root CBV below 16-byte alignment (H19: bound at address & !15, its rows read early; VICTORY_VK_ROOT_CBV_A16=0 reads it Aligned 4)"
        );
    }
    if a16 { at & !15 } else { at }
}

/// `VICTORY_VK_ROOT_VIEW_MB=n`: the most a root SRV or UAV names (and so
/// backs on the card); unset, no cap.
pub(super) fn root_view_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    })
}

/// A root SRV in no known title buffer, named to its home's end (`named`),
/// split into what is named as before (`strong`: up to the end of its 4 MiB
/// cell, what the D3D12 host gives such a view: "a root view reads from its
/// address to its window's end", `shadow::WINDOW`) and the rest, named
/// weakly (`Engine::name_weak`: every page but those live texture sources
/// cover whole).
///
/// vk-cut-sparse-dup (12-08). Run 1712's census (`VICTORY_VK_SPARSE_DUP`):
/// of the sparse pool's 1,916 MB of backed pages lying wholly under live
/// texture sources (bytes on the card twice: the texture's own image, and the
/// raw page as a buffer), 1,539 MB were named by `root-srv-unknown` alone
/// (8,613 addresses, 308 shaders), each view named to its home's end, GiBs
/// over the textures placed after it. Cutting those views short at the first
/// texture past the cell (run 1715) took the sparse pool from ~3.9 to 1.85 GB
/// but turned the house dark (the 12-03 16 MiB cap did too): some shaders do
/// read buffer pages far past their address, between textures. A weak name
/// still backs every one of those pages; it leaves out only the texture
/// pages, which the title reads through the textures' images.
///
/// `VICTORY_VK_ROOT_SRV_WEAK=0` names it all strongly, as before.
pub(super) fn unknown_srv_split(named: Range) -> (Range, Option<Range>) {
    const CELL: u64 = 4 << 20;
    let cell_end = (named.start | (CELL - 1)).saturating_add(1);
    if named.end <= cell_end {
        return (named, None);
    }
    (
        Range {
            start: named.start,
            end: cell_end,
        },
        Some(Range {
            start: cell_end,
            end: named.end,
        }),
    )
}

/// `VICTORY_VK_ROOT_SRV_WEAK` (on; `=0` off): [`unknown_srv_split`].
pub(super) fn root_srv_weak() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROOT_SRV_WEAK").as_deref() != Ok("0"))
}

/// `VICTORY_VK_ROOT_BY_BUFFER` (on; `=0` off): a root view is named and
/// claimed up to its title buffer's end.
pub(super) fn root_by_buffer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROOT_BY_BUFFER").as_deref() != Ok("0"))
}

/// `VICTORY_VK_ROOT_UAV_UNKNOWN`: 0 `claim` (default), 1 `noclaim`, 2 `null`.
pub(super) fn root_uav_unknown() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("VICTORY_VK_ROOT_UAV_UNKNOWN").as_deref() {
            Ok("noclaim") => 1,
            Ok("null") => 2,
            _ => 0,
        },
    )
}

/// `VICTORY_VK_ROOT_UAV_MB`: the most of a root UAV claimed as written
/// (unlimited when unset).
pub(super) fn root_uav_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_ROOT_UAV_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    })
}
