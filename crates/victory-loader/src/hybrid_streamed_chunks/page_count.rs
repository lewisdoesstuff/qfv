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
    pub(super) fn listed(&self) -> usize {
        (usize::from(self.count_a) + usize::from(self.count_b)).min(MAX_ENTRIES)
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
