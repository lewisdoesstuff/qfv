//! The record map (`VICTORY_RECORD_VIEWS`, R2 option (d), cpath/R2-OPTION-D.md): the card
//! resolves a view record to the host descriptor made for it.
//!
//! A view record's dwords 1-2 (`i`, `g`: the view list index and its generation, or an inline
//! constant or placed view's payload) are its key. The host keeps a map of keys to host
//! descriptor indices (entries) in an upload buffer, bound as the root SRV `t<SLOT_RECORD_MAP>`
//! in `ROOT_CBV_SPACE`: [`RECORD_MAP_GROUPS`] groups of [`RECORD_MAP_WAYS`] buckets, one
//! 64-byte line a group, laid out `[i0 g0 i1 g1 | i2 g2 i3 g3 | e0 e1 e2 e3 | 0 0 0 0]`
//! ([`record_map_word`]): a shader reads a group's keys in two 16-byte loads and its entries in
//! a third. A key lives in its group ([`record_map_group`]) or not at all; the entry of the
//! bucket whose `i` and `g` match is the host index, else the lookup missed.
//!
//! - `g == 0`: an empty bucket (no record's generation is 0);
//! - `g == RECORD_MAP_TOMB`: a bucket let go of (kind 3, which no record carries).
//!
//! The host writes a bucket's entry, then its `i`, then its `g`, each store ordered before the
//! next, so a reader that sees the key sees its entry.

/// The root SRV `t<SLOT_RECORD_MAP>` in `ROOT_CBV_SPACE`: the record map.
pub const SLOT_RECORD_MAP: u8 = 250;
/// Groups of the record map, as a power of two.
pub const RECORD_MAP_GROUPS_LOG2: u32 = 18;
/// Groups of the record map.
pub const RECORD_MAP_GROUPS: u32 = 1 << RECORD_MAP_GROUPS_LOG2;
/// Buckets of a group: the most a lookup reads.
pub const RECORD_MAP_WAYS: u32 = 4;
/// Bytes of a bucket.
pub const RECORD_MAP_BUCKET: u32 = 16;
/// Bytes of the record map (16 MiB).
pub const RECORD_MAP_BYTES: u32 = RECORD_MAP_GROUPS * RECORD_MAP_WAYS * RECORD_MAP_BUCKET;
/// The `g` of a bucket let go of.
pub const RECORD_MAP_TOMB: u32 = u32::MAX;
/// Byte offset in the record map's buffer of a table of two dwords per host index: the key
/// (`i`, `g`) of the record the entry there was made for (0, 0: none). Verify mode
/// (`VICTORY_RECORD_VIEWS_VERIFY`) reads it to tell a wrong entry from a stale fallback.
pub const RECORD_MAP_KEYS_AT: u32 = RECORD_MAP_BYTES;
/// Bytes of the record map's buffer: the map, then the keys of 2^21 host indices.
pub const RECORD_MAP_BUFFER_BYTES: u32 = RECORD_MAP_KEYS_AT + (1 << 21) * 8;
/// Dword 0 of a view record of ours (`vVIE`).
pub const RECORD_VIEW_TAG: u32 = 0x4549_5676;
/// The root UAV `u<SLOT_RECORD_VERIFY>` in `ROOT_CBV_SPACE` (`VICTORY_RECORD_VIEWS_VERIFY`):
/// [`RECORD_VERIFY_DWORDS`] counters the shaders add to: title-slot reads, map hits, hits whose
/// entry was made for another key (wrong: blocks a pair), hits where the fallback's entry was
/// made for another key (stale: what the map fixes), live records the map missed.
pub const SLOT_RECORD_VERIFY: u8 = 249;
/// Dwords of the [`SLOT_RECORD_VERIFY`] buffer (device memory; the host reads a copy of it
/// after each submission).
pub const RECORD_VERIFY_DWORDS: u32 = 2048;
/// `VICTORY_RECORD_BUFFERS_VERIFY` (main, after run 841): from this dword of the
/// [`SLOT_RECORD_VERIFY`] buffer, [`RECORD_BUFFERS_DUMPS`] entries of 32 dwords, each one read
/// where the host routed the record through a window and the card did not (`raw_cbv::Split`'s
/// dump: the record's dwords 0-7, its check, its mark, its title slot, the eight window dwords
/// of the strides, the bitmap's slot and words, the pages, the window, its base and room, the
/// fallback, the window slot, the rules' bits, a tag, the null slot); dword 83 counts them.
pub const RECORD_BUFFERS_DUMP_AT: u32 = 640;
/// See [`RECORD_BUFFERS_DUMP_AT`].
pub const RECORD_BUFFERS_DUMPS: u32 = 16;
/// `VICTORY_RECORD_BUFFERS_VERIFY`: the root UAV of the marks, a buffer in system memory the host
/// writes and shaders only read: per title slot (2^21, `SLOT_STRIDES_COUNT`), the record check
/// (dword 7) of the record the host last made the slot's view for at a draw (else its
/// complement); the shaders read the slot beside a window only where it is the record's (main,
/// after run 831). Dword 70 of [`SLOT_RECORD_VERIFY`] counts reads through windows whose slot was
/// not.
pub const SLOT_RECORD_MARKS: u8 = 247;
/// See [`SLOT_RECORD_MARKS`]: its dwords.
pub const RECORD_MARKS_DWORDS: u32 = 1 << 21;
/// `VICTORY_RECORD_BUFFERS_VERIFY` (stage 2a): its dwords in the [`SLOT_RECORD_VERIFY`] buffer:
/// reads compared, differing through a table window, differing through an arena window, records
/// logged; from dword [`RECORD_BUFFERS_LOG_AT`] a ring of [`RECORD_BUFFERS_LOG`] differing
/// records' addresses (bits 0-31, bits 32-39 with 1 << 8 for an arena window), the host reading
/// behind.
pub const RECORD_BUFFERS_VERIFY_AT: u32 = 64;
/// See [`RECORD_BUFFERS_VERIFY_AT`].
pub const RECORD_BUFFERS_LOG_AT: u32 = 128;
/// See [`RECORD_BUFFERS_VERIFY_AT`].
pub const RECORD_BUFFERS_LOG: u32 = 256;
/// A table slot at or past this is a host slot as it is (`slot - RECORD_DYNAMIC_BASE`): the
/// dynamic slots a table falls back to when one of its records has no bucket.
pub const RECORD_DYNAMIC_BASE: u32 = 1 << 21;

/// The group of key (`i`, `g`) in a map of `2^log2` groups (`log2` 1..=32): two multiplies, a
/// xor and a shift (of the mission1 heap's 102,495 keys, 27 find their group full).
pub const fn record_map_group_in(i: u32, g: u32, log2: u32) -> u32 {
    (i ^ g.wrapping_mul(0x9E37_79B1)).wrapping_mul(0x85EB_CA6B) >> (32 - log2)
}

/// The dword of bucket `bucket` (group `bucket / 4`, way `bucket % 4`) that holds `field`
/// (0: `i`, 1: `g`, 2: the entry), from the map's start.
pub const fn record_map_word(bucket: u32, field: u32) -> u32 {
    let (group, way) = (bucket / RECORD_MAP_WAYS, bucket % RECORD_MAP_WAYS);
    group * 16
        + match field {
            0 => 2 * way,
            1 => 2 * way + 1,
            _ => 8 + way,
        }
}

/// The group of key (`i`, `g`) in the record map.
pub const fn record_map_group(i: u32, g: u32) -> u32 {
    record_map_group_in(i, g, RECORD_MAP_GROUPS_LOG2)
}

/// [`record_map_group_in`] as HLSL, for tests that read the map on the card
/// (`uint record_map_group(uint i, uint g, uint log2)`).
pub const RECORD_MAP_GROUP_HLSL: &str = "uint record_map_group(uint i, uint g, uint log2) {\n\
    return ((i ^ (g * 0x9E3779B1u)) * 0x85EBCA6Bu) >> (32u - log2);\n\
}\n";

#[cfg(test)]
mod tests {
    use super::*;

    /// Keys spread over the groups: with 2.5 times the distinct view
    /// records of a mission1 heap (102,495 of 668,517 records in the dump
    /// of run 683's frame 3000), under 1% find their group full.
    #[test]
    fn keys_spread_over_the_groups() {
        let mut counts = vec![0u32; RECORD_MAP_GROUPS as usize];
        let keys = 256_000u32;
        for k in 0..keys {
            // View list indices with small generations, and inline
            // payloads (kinds 1 and 2) with the kind in g's top bits.
            let (i, g) = match k % 3 {
                0 => (k / 3, 1 + k % 5),
                1 => (k.wrapping_mul(0x1000), 1 << 30 | (k >> 12)),
                _ => (k.wrapping_mul(256) | 0x40, 2 << 30 | 0x1234),
            };
            counts[record_map_group(i, g) as usize] += 1;
        }
        let over: u32 = counts
            .iter()
            .map(|&c| c.saturating_sub(RECORD_MAP_WAYS))
            .sum();
        let most = *counts.iter().max().unwrap();
        assert!(most <= 12, "{most}");
        assert!(over < keys / 100, "{over}");
        assert!(record_map_group(5, 1) < RECORD_MAP_GROUPS);
    }

    /// The bytes fit the map's place, and the tomb is no record's.
    #[test]
    fn the_map_is_sized_as_said() {
        assert_eq!(RECORD_MAP_BYTES, 16 << 20);
        assert_eq!(RECORD_MAP_TOMB >> 30, 3);
        assert_eq!(RECORD_MAP_BUFFER_BYTES, 32 << 20);
        assert_eq!(&RECORD_VIEW_TAG.to_le_bytes(), b"vVIE");
    }
}
