//! Page-count map decoding for class-A chunks cut between 60 and 64 KiB.
//!
//! Reference: `SavageCore/EngineHook` commit `a0f91fcef` (GPL-3.0-or-later),
//! `crates/enginehook-adapter/src/streamed_chunks/page_count.rs`.

pub const MAX_ENTRIES: usize = 4;
const HEADER: usize = 0x10;
const ENTRY: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Entry {
    pub base: usize,
    pub size: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Map {
    pub count_a: u8,
    pub count_b: u8,
    pub pages: u16,
    pub entries: [Entry; MAX_ENTRIES],
}

impl Map {
    pub(super) fn total(&self) -> usize {
        usize::from(self.count_a) + usize::from(self.count_b)
    }

    pub(super) fn listed(&self) -> usize {
        self.total().min(MAX_ENTRIES)
    }

    pub(super) fn read(bytes: &[u8]) -> Self {
        let word = |at: usize| {
            bytes
                .get(at..at + 8)
                .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
        };
        let mut map = Self {
            count_a: bytes.first().copied().unwrap_or(0),
            count_b: bytes.get(1).copied().unwrap_or(0),
            pages: bytes
                .get(2..4)
                .map_or(0, |b| u16::from_le_bytes([b[0], b[1]])),
            entries: [Entry::default(); MAX_ENTRIES],
        };
        for i in 0..map.listed() {
            let at = HEADER + i * ENTRY;
            map.entries[i] = Entry {
                base: word(at + 8),
                size: word(at + 0x10),
            };
        }
        map
    }

    /// Reads a live map from engine memory.
    ///
    /// # Safety
    /// `map` must point to a live engine map header and up to 4 entries.
    #[cfg(windows)]
    pub(super) unsafe fn at(map: *const u8) -> Self {
        // SAFETY: caller's contract.
        unsafe {
            let header = [*map, *map.add(1), *map.add(2), *map.add(3)];
            let listed = (usize::from(header[0]) + usize::from(header[1])).min(MAX_ENTRIES);
            let extent = HEADER + listed * ENTRY;
            Self::read(std::slice::from_raw_parts(map, extent))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Plan {
    pub whole: [Entry; MAX_ENTRIES - 1],
    pub whole_count: usize,
    pub cut: Entry,
    pub keep: usize,
}

/// Decodes a page-count cut map into whole class-A releases plus the tail cut.
pub(super) fn decode(map: &Map) -> Option<Plan> {
    if map.count_b != 0 || !(1..=2).contains(&map.count_a) || !(1..=15).contains(&map.pages) {
        return None;
    }
    let last = usize::from(map.count_a) - 1;
    let cut = map.entries[last];
    let keep = usize::from(map.pages) * 0x1000;
    if cut.base == 0 || cut.size > 0x1_0000 || cut.size + 0xFFF <= 0xFFFF {
        return None;
    }
    let mut whole = [Entry::default(); MAX_ENTRIES - 1];
    for (i, entry) in map.entries[..last].iter().enumerate() {
        if entry.base == 0 || entry.size == 0 || entry.base == cut.base {
            return None;
        }
        whole[i] = *entry;
    }
    Some(Plan {
        whole,
        whole_count: last,
        cut,
        keep,
    })
}

/// Decoded release plan for a pure Class-B (`hybrid_geom`) page-count map.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct GeomPlan {
    pub whole: [Entry; MAX_ENTRIES],
    pub whole_count: usize,
    pub cut: Option<(Entry, usize)>,
}

/// Decodes a pure Class-B (`hybrid_geom`) map if and only if:
/// - there are no Class-A entries (`count_a == 0`),
/// - all entries fit within `MAX_ENTRIES` (`1 <= count_b <= MAX_ENTRIES`),
/// - every entry is non-empty, has a distinct base, and is owned by `is_geom`,
/// - if `pages != 0`, `keep = pages * 4 KiB` strictly trims the last entry
///   (`keep < last.size`) and `last.size` is a sane chunk size (`<= 0x0FFF_FFFF`).
///
/// Rejects mixed maps (Class-A + Class-B or `hybrid_geom` + xmem), overflow
/// maps (`total > MAX_ENTRIES`), and invalid tail cuts so callers never drop
/// foreign entries or prematurely trim live Class-B chunks.
pub(super) fn decode_geom(map: &Map, is_geom: impl Fn(usize) -> bool) -> Option<GeomPlan> {
    if map.count_a != 0 || map.count_b == 0 || map.total() > MAX_ENTRIES {
        return None;
    }
    let n = usize::from(map.count_b);
    let entries = &map.entries[..n];
    for (i, e) in entries.iter().enumerate() {
        if e.base == 0 || e.size == 0 || !is_geom(e.base) {
            return None;
        }
        if entries[..i].iter().any(|prev| prev.base == e.base) {
            return None;
        }
    }
    let mut whole = [Entry::default(); MAX_ENTRIES];
    if map.pages == 0 {
        whole[..n].copy_from_slice(entries);
        return Some(GeomPlan {
            whole,
            whole_count: n,
            cut: None,
        });
    }
    let last = entries[n - 1];
    let keep = usize::from(map.pages) * 0x1000;
    if keep == 0 || keep >= last.size || last.size > 0x0FFF_FFFF {
        return None;
    }
    whole[..n - 1].copy_from_slice(&entries[..n - 1]);
    Some(GeomPlan {
        whole,
        whole_count: n - 1,
        cut: Some((last, keep)),
    })
}
