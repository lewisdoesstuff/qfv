//! Title addresses to card addresses for the descriptor writes, through a
//! small per-thread cache keyed by the address table's sequence number.

use super::*;

/// Wave 32: 4-entry thread-local cache of `(seq, lo, hi, base_card, class)`
/// so consecutive buffer/CBV descriptor resolves in `sync_page_fast` hit in L1
/// registers instead of binary-searching `AddrTable` 12M+ times / 10 s.
///
/// Entries are keyed by the table's sequence number ([`AddrTable::seq`]:
/// never reused, new for every change of the mapping), not by the
/// snapshot's pointer. Run 1648 (`VICTORY_VK_XLAT2=1`, device lost on an
/// invalid card read): nothing held the snapshots any more (the per-thread
/// `XLAT` did, by owning the last one it filled under), so a freed table's
/// allocation came back as a newer table and its stale entries passed for
/// it: card addresses of arenas already gone, written into descriptors and
/// kept by XLAT-2.
///
/// [`AddrTable::seq`]: victory_vk::addr::AddrTable::seq
#[derive(Clone, Copy)]
pub(super) struct AddrCacheEntry {
    /// The table's sequence number; 0 (no table has it): empty.
    pub(super) seq: u64,
    pub(super) lo: u64,
    pub(super) hi: u64,
    pub(super) base_card: u64,
    pub(super) class: victory_mem::Class,
}

impl AddrCacheEntry {
    pub(super) const EMPTY: Self = Self {
        seq: 0,
        lo: 0,
        hi: 0,
        base_card: 0,
        class: victory_mem::Class::InPlace,
    };
}

std::thread_local! {
    static ADDR_CACHE: std::cell::Cell<([AddrCacheEntry; 4], usize)> =
        const { std::cell::Cell::new(([AddrCacheEntry::EMPTY; 4], 0)) };
}

/// `[address, address + len)` in `s` through [`ADDR_CACHE`]: a hit, or the
/// table's own lookup (kept for the next); `None` if the table can't
/// translate it as it is (the resolver's hook may still bind its arena).
pub(super) fn resolve_cached(
    s: &victory_vk::addr::AddrTable,
    address: u64,
    len: u64,
) -> Option<(u64, victory_mem::Class)> {
    let end = address.saturating_add(len);
    let seq = s.seq();
    if let Ok(Some(hit)) = ADDR_CACHE.try_with(|c| {
        let (entries, _) = c.get();
        entries
            .iter()
            .find(|e| e.seq == seq && address >= e.lo && end <= e.hi)
            .map(|e| (e.base_card + (address - e.lo), e.class))
    }) {
        return Some(hit);
    }
    let (r, lo, hi, base_card) = s.resolve_with_bounds(address, len).ok()?;
    let _ = ADDR_CACHE.try_with(|c| {
        let (mut entries, next) = c.get();
        entries[next & 3] = AddrCacheEntry {
            seq,
            lo,
            hi,
            base_card,
            class: r.class,
        };
        c.set((entries, next.wrapping_add(1)));
    });
    Some((r.address, r.class))
}

/// The card address range `[address, address + len)` in `snap` (or a fresh
/// snapshot if `None`); a miss is counted (here and by the resolver).
pub(super) fn resolve_with(
    b: &Backend,
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    address: u64,
    len: u64,
) -> Option<(u64, victory_mem::Class)> {
    if let Some(s) = snap {
        if let Some(hit) = resolve_cached(s, address, len) {
            return Some(hit);
        }
        match b.resolve(s, address, Some(len)) {
            Ok(r) => Some((r.address, r.class)),
            Err(_) => {
                count(RESOLVE_MISSES, 1);
                None
            }
        }
    } else {
        let mut s = b.addr();
        match b.resolve(&mut s, address, Some(len)) {
            Ok(r) => Some((r.address, r.class)),
            Err(_) => {
                count(RESOLVE_MISSES, 1);
                None
            }
        }
    }
}
