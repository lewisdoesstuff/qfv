//! A slot's kind byte: the null kind its descriptor has, and in the upper bits
//! what else the slot holds that a later write must let go of.

use super::*;

// ---- slot kinds -------------------------------------------------------

/// Bit 6 of `Table::kinds[slot]`: `heap.titles[slot]` holds a pinned Class B
/// title range (Wave 9: skip touching the 16 MiB `titles` array for Class A/C
/// buffers that neither pin nor replace a Class B range).
pub(super) const HAS_TITLE: u8 = 0x40;

/// Bit 7 of `Table::kinds[slot]`: binding 1 (the texel array) holds a non-null
/// texel descriptor for this slot (Wave 8: skip touching `texel_shadow` for
/// the ~95% of changed slots that are not texel buffers).
pub(super) const HAS_TEXEL: u8 = 0x80;

/// Bit 5 of `Table::kinds[slot]`: the slot's record in the BDA mirror is not
/// zero (Stage 4A Phase 2: slots that never had one skip the mirror's compare).
pub(super) const HAS_REC: u8 = 0x20;

/// Bit 4 of `Table::kinds[slot]`: `b.strides` holds a non-zero stride/address
/// entry for this slot (skips WC `b.strides.clear` writes on BDA-skipped slots).
pub(super) const HAS_STRIDE: u8 = 0x10;

/// Bit 3 of `Table::kinds[slot]`: the slot is registered in `vkrt`'s TLAS
/// slot-refresh table (`Plan::Accel`), so overwriting it calls `vkrt::forget_slot`.
pub(super) const HAS_ACCEL: u8 = 0x08;

pub(super) fn code(k: NullKind) -> u8 {
    match k {
        NullKind::SampledImage => 1,
        NullKind::StorageImage => 2,
        NullKind::UniformTexel => 3,
        NullKind::StorageTexel => 4,
        NullKind::Uniform => 5,
        NullKind::Storage => 6,
    }
}

pub(super) fn kind_from(code: u8) -> Option<NullKind> {
    Some(
        match code & !(HAS_TEXEL | HAS_TITLE | HAS_REC | HAS_STRIDE | HAS_ACCEL) {
            1 => NullKind::SampledImage,
            2 => NullKind::StorageImage,
            3 => NullKind::UniformTexel,
            4 => NullKind::StorageTexel,
            5 => NullKind::Uniform,
            6 => NullKind::Storage,
            _ => return None,
        },
    )
}

/// Whether a slot of this kind has an entry in the strides table.
pub(super) fn is_buffer_view(k: NullKind) -> bool {
    matches!(
        k,
        NullKind::UniformTexel | NullKind::StorageTexel | NullKind::Storage
    )
}

/// The null kind slot `index` of the view heap holds (tests, the r1l log).
pub(crate) fn kind_at(index: u32) -> Option<NullKind> {
    kind_from(table(false).slots.get(index as usize)?.kind.load(Relaxed))
}
