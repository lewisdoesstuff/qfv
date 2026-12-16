//! Wave H19 (Astra #2): constant buffer rows as one 16-byte load each, no branch.
//!
//! - **Root CBVs** ([`root_cbv_a16`], `VICTORY_VK_ROOT_CBV_A16`, on unless `=0`/`off`): the
//!   translated shader reads a root CBV row as one `uvec4` through its device address,
//!   `Aligned 16` (an `LDG.E.128`). The host binds every root CBV on 16 bytes
//!   (`victory-gpu` `vklist::root_cbv_at`), so the promise always holds.
//! - **Heap CBVs** ([`heap_cbv_vec4`], `VICTORY_VK_HEAP_CBV_VEC4`, on unless `=0`/`off`): a
//!   heap CBV (a storage-buffer descriptor at set 0 binding 0, `cbv_ssbo`) is read through a
//!   second variable on that same binding, `Block { uvec4[] }` (stride 16, `NonWritable`): one
//!   access chain and one 16-byte load a row instead of four `u32` ones. No other binding, no
//!   other descriptor: the slot's one storage descriptor serves both views. The card reads
//!   row `r` at `base + 16 r` with a 16-byte load, so [`cbv_range`] puts every heap CBV
//!   descriptor's base on 16 bytes and its range on whole rows.
//!
//! Both switches change the translated SPIR-V: `SpirvLayout::{root_cbv_a16, cbv_vec4}` from
//! here, keyed in `RootLayout::key_bytes` (and, being in victory-shader's
//! `TRANSLATION_SWITCHES`, in the warm stamp).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// On unless the variable is `0` or `off` (any case).
fn on_unless_off(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        let v = v.trim();
        !(v == "0" || v.eq_ignore_ascii_case("off"))
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: this thread's choice of `(root_cbv_a16, heap_cbv_vec4)`.
    pub(crate) static TEST_SWITCHES: std::cell::Cell<Option<(bool, bool)>> =
        const { std::cell::Cell::new(None) };
}

/// `VICTORY_VK_ROOT_CBV_A16` (on unless `=0`/`off`): root CBV rows are read `Aligned 16`.
pub fn root_cbv_a16() -> bool {
    #[cfg(test)]
    if let Some((a16, _)) = TEST_SWITCHES.get() {
        return a16;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off("VICTORY_VK_ROOT_CBV_A16"))
}

/// `VICTORY_VK_HEAP_CBV_VEC4` (on unless `=0`/`off`): heap CBV rows are read as one `uvec4`
/// from the `uvec4[]` view of set 0 binding 0. Only with `cbv_ssbo` (always on).
pub fn heap_cbv_vec4() -> bool {
    #[cfg(test)]
    if let Some((_, vec4)) = TEST_SWITCHES.get() {
        return vec4;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off("VICTORY_VK_HEAP_CBV_VEC4") && crate::desc::cbv_ssbo())
}

/// Heap CBVs whose base was off 16 bytes (bound at `address & !15` with
/// [`heap_cbv_vec4`]; their rows then read up to 12 bytes early).
pub static HEAP_CBV_OFF16: AtomicU64 = AtomicU64::new(0);
/// Heap CBVs whose length was not whole 16-byte rows (rounded up with [`heap_cbv_vec4`]).
pub static HEAP_CBV_LEN16: AtomicU64 = AtomicU64::new(0);

/// The `(address, range)` a heap CBV's storage descriptor is made with.
///
/// With [`heap_cbv_vec4`], the shader's row load is 16 bytes at `base + 16 r`, so:
/// - a base off 16 bytes would be a misaligned 128-bit load (on NVIDIA a misaligned-address
///   exception, the device lost). It is bound at `address & !15` instead, the range grown by
///   what it moved: the rows then read up to 12 bytes early (wrong constants for that draw,
///   counted and warned; run 2405 saw 76 of 119.65M heap CBVs off 16 bytes or whole rows),
///   but never fault;
/// - a range that ends inside a row is rounded up to the row's end, so a stage with
///   robustness reads the row's words that are inside the title's buffer as they are, not
///   zeros for the whole row (the bytes past the end are in the same 16-byte row, so on the
///   same page as the row's first byte).
///
/// Without the switch, as given. `len == 0` (a null) is never changed.
#[inline]
pub fn cbv_range(address: u64, len: u64) -> (u64, u64) {
    if len == 0 || (address | len) & 15 == 0 || !heap_cbv_vec4() {
        return (address, len);
    }
    on_rows(address, len)
}

/// [`cbv_range`] with the switch on, whatever it is (counted; tests).
#[cold]
#[inline(never)]
pub fn on_rows(address: u64, len: u64) -> (u64, u64) {
    if len == 0 || (address | len) & 15 == 0 {
        return (address, len);
    }
    let off = address & 15;
    if off != 0 {
        let n = HEAP_CBV_OFF16.fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                count = n,
                address = format_args!("{address:#x}"),
                len,
                "vk heap: a constant buffer off 16 bytes (H19: bound at address & !15 for the \
                 16-byte row loads, its rows read early; VICTORY_VK_HEAP_CBV_VEC4=0 reads it \
                 a word at a time)"
            );
        }
    } else {
        HEAP_CBV_LEN16.fetch_add(1, Relaxed);
    }
    let at = address - off;
    let range = (len + off).next_multiple_of(16);
    (at, range)
}

/// `(off16, len16)`: the counts of [`HEAP_CBV_OFF16`] and [`HEAP_CBV_LEN16`].
pub fn counts() -> (u64, u64) {
    (HEAP_CBV_OFF16.load(Relaxed), HEAP_CBV_LEN16.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Set;
    impl Set {
        fn to(a16: bool, vec4: bool) -> Set {
            TEST_SWITCHES.set(Some((a16, vec4)));
            Set
        }
    }
    impl Drop for Set {
        fn drop(&mut self) {
            TEST_SWITCHES.set(None);
        }
    }

    #[test]
    fn vk_cpu_heap_cbvs_are_bound_on_whole_16_byte_rows_for_the_row_loads() {
        let _s = Set::to(true, true);
        // On 16 bytes and whole rows: as given; a null stays a null.
        for (a, l) in [
            (0x10_0000_0000u64, 256u64),
            (0x1_2345_6780, 16),
            (0x40, 0x1_0000),
        ] {
            assert_eq!(cbv_range(a, l), (a, l));
        }
        assert_eq!(cbv_range(0x1_0000_0004, 0), (0x1_0000_0004, 0));
        let (off0, len0) = counts();
        // A length inside a row: up to the row's end, the base kept.
        assert_eq!(cbv_range(0x1_0000_0100, 20), (0x1_0000_0100, 32));
        assert_eq!(cbv_range(0x1_0000_0100, 4), (0x1_0000_0100, 16));
        // A base off 16 bytes: down to them, the range grown by as much (and to whole rows).
        assert_eq!(cbv_range(0x1_0000_0104, 256), (0x1_0000_0100, 272));
        assert_eq!(cbv_range(0x1_0000_010C, 4), (0x1_0000_0100, 16));
        assert_eq!(cbv_range(0x1_0000_0108, 8), (0x1_0000_0100, 16));
        // Every row the title's bytes are in is inside the new range.
        for off in [4u64, 8, 12] {
            for len in [4u64, 12, 16, 20, 252, 256] {
                let (a, l) = cbv_range(0x2000 + off, len);
                assert_eq!((a % 16, l % 16), (0, 0));
                assert!(a <= 0x2000 + off && a + l >= 0x2000 + off + len);
                assert!(l - len - off < 16, "no more than the rows it needs");
            }
        }
        let (off1, len1) = counts();
        assert!(off1 >= off0 + 3 + 18, "the base off 16 bytes counted");
        assert!(len1 >= len0 + 2);
    }

    #[test]
    fn vk_cpu_heap_cbvs_are_bound_as_given_without_the_switch() {
        let _s = Set::to(true, false);
        for (a, l) in [(0x1_0000_0104u64, 256u64), (0x1_0000_0100, 20), (0x40, 0)] {
            assert_eq!(cbv_range(a, l), (a, l));
        }
    }

    #[test]
    fn vk_cpu_the_h19_switches_read_off_only_for_0_and_off() {
        // (the process's own values: on unless set off)
        for (v, on) in [
            ("0", false),
            ("off", false),
            ("OFF", false),
            ("1", true),
            ("", true),
        ] {
            // SAFETY: tests of this module only; the name is read nowhere else.
            unsafe { std::env::set_var("VICTORY_VK_H19_SWITCH_TEST", v) };
            assert_eq!(on_unless_off("VICTORY_VK_H19_SWITCH_TEST"), on, "{v:?}");
        }
        // SAFETY: as above.
        unsafe { std::env::remove_var("VICTORY_VK_H19_SWITCH_TEST") };
        assert!(on_unless_off("VICTORY_VK_H19_SWITCH_TEST"));
    }
}
