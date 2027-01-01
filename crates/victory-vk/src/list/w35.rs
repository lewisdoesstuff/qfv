//! Wave 35 (`VICTORY_VK_W35_OPT`, default on; `=0`: 0825c37e5's behaviour;
//! victory-gpu sets it per lap with `VICTORY_BENCH_AB=VICTORY_VK_W35_OPT`
//! through [`set_on`]): the recorder's push block is not pushed again when
//! the command buffer already holds the same bytes under the same layout.
//!
//! `Recorder::push_block` pushed the whole block whenever its bind point's
//! arguments were marked dirty: every pipeline change marks them (another
//! pipeline's layout and part offsets may differ), and so does every root
//! view or user-data word that changed. A pipeline change between two
//! pipelines of one root signature (one layout) with the same arguments
//! pushed the same bytes again (city-chaos-fly, run 2273: ~12k draws a
//! frame; the `vk w35` line says how many pushes this leaves out).
//!
//! Soundness: the push block is skipped only when
//! - the command buffer's push constants are this bind point's block
//!   (`push_owner` is this bind point: a new command buffer, `external`, a
//!   helper program or anything else that pushes its own block clears it,
//!   as the old skip already relies on), and
//! - the last block this recorder pushed (or found held) on it was pushed
//!   with the same `VkPipelineLayout` (identical push constant ranges: the
//!   values hold for any pipeline of that layout, whatever was bound since),
//!   of the same size and the same bytes ([`PushMemo`]).
//!
//! A push made with the switch off forgets the memo (a lap that turns it on
//! never trusts bytes held from before). Counted for the `vk w35` line
//! ([`take_counts`]).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use ash::vk;

/// Unread, on, off.
const UNREAD: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNREAD);

fn env_on() -> bool {
    std::env::var("VICTORY_VK_W35_OPT").map_or(true, |v| v.trim() != "0")
}

/// Whether Wave 35 is on now (read per push block).
#[inline]
pub fn on() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let s = if env_on() { ON } else { OFF };
            let _ = STATE.compare_exchange(UNREAD, s, Ordering::Relaxed, Ordering::Relaxed);
            STATE.load(Ordering::Relaxed) == ON
        }
    }
}

/// The bench A/B sets it for the next lap (victory-gpu's `ab::sync_switches`).
pub fn set_on(on: bool) {
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// The most push block bytes the memo holds (the recorder's `PUSH_BLOCK`).
pub const MEMO_BYTES: usize = 256;

/// The last push block this recorder put on its command buffer: its layout
/// and bytes. `None`: nothing trusted (a new command buffer, or a push made
/// with the switch off).
#[derive(Clone)]
pub struct PushMemo {
    pub(super) layout: Option<vk::PipelineLayout>,
    /// How many prefix bytes of `self.bytes` are known to match what is
    /// currently on the command buffer for `self.layout`.
    pub(super) valid_len: u16,
    pub(super) bytes: [u8; MEMO_BYTES],
}

impl Default for PushMemo {
    fn default() -> Self {
        Self {
            layout: None,
            valid_len: 0,
            bytes: [0; MEMO_BYTES],
        }
    }
}

impl PushMemo {
    /// Nothing is trusted any more.
    #[inline]
    pub fn forget(&mut self) {
        self.layout = None;
        self.valid_len = 0;
    }

    /// The block `bytes` was just pushed with `layout`.
    #[inline]
    pub fn hold(&mut self, layout: vk::PipelineLayout, bytes: &[u8]) {
        if bytes.len() > MEMO_BYTES {
            self.forget();
            return;
        }
        self.bytes[..bytes.len()].copy_from_slice(bytes);
        self.valid_len = bytes.len() as u16;
        self.layout = Some(layout);
    }

    /// Whether the memo holds `bytes` pushed with `layout`.
    #[inline]
    pub fn holds(&self, layout: vk::PipelineLayout, bytes: &[u8]) -> bool {
        self.layout == Some(layout)
            && usize::from(self.valid_len) == bytes.len()
            && self.bytes[..bytes.len()] == *bytes
    }

    /// Wave H2d + Wave H14d + valid-length prefix tracking: when the memo
    /// holds a valid prefix under the same `layout` (and `bytes` is 4-byte
    /// aligned within `MEMO_BYTES`), returns `Some((lo, hi))` covering all
    /// 4-byte-aligned differing words in `[0..min(valid_len, bytes.len())]`
    /// plus any newly valid suffix `[valid_len..bytes.len()]` (`lo == hi`
    /// means identical: skip the push). Scans 8 bytes (`u64`) at a time before
    /// narrowing to 4-byte boundaries. Returns `None` when a full push is
    /// required.
    #[inline]
    pub fn diff(&self, layout: vk::PipelineLayout, bytes: &[u8]) -> Option<(usize, usize)> {
        let valid = usize::from(self.valid_len);
        let n = bytes.len();
        if self.layout != Some(layout) || valid == 0 || n > MEMO_BYTES || !n.is_multiple_of(4) {
            return None;
        }
        if n == 0 {
            return Some((0, 0));
        }
        let known = (valid & !3).min(n);
        if known == 0 {
            return None;
        }
        let prev = &self.bytes[..known];
        let mut first = 0usize;
        while first + 8 <= known {
            // SAFETY: `first + 8 <= known <= n` and `known <= valid <= MEMO_BYTES`.
            let a = unsafe { prev.as_ptr().add(first).cast::<u64>().read_unaligned() };
            let b = unsafe { bytes.as_ptr().add(first).cast::<u64>().read_unaligned() };
            if a != b {
                if (a as u32) == (b as u32) {
                    first += 4;
                }
                break;
            }
            first += 8;
        }
        if first == (known & !7) && first + 4 <= known {
            // SAFETY: `first + 4 <= known <= n` and `known <= valid <= MEMO_BYTES`.
            let a = unsafe { prev.as_ptr().add(first).cast::<u32>().read_unaligned() };
            let b = unsafe { bytes.as_ptr().add(first).cast::<u32>().read_unaligned() };
            if a == b {
                first += 4;
            }
        }
        // If `bytes` extends past `known`, the newly valid tail `[known..n]`
        // must be pushed regardless of whether `[0..known]` matched.
        if n > known {
            return Some((first, n));
        }
        if first >= n {
            return Some((0, 0));
        }
        let mut hi = n;
        while hi >= first + 8 {
            let off = hi - 8;
            // SAFETY: `off + 8 <= n == known <= MEMO_BYTES`.
            let a = unsafe { prev.as_ptr().add(off).cast::<u64>().read_unaligned() };
            let b = unsafe { bytes.as_ptr().add(off).cast::<u64>().read_unaligned() };
            if a != b {
                if (a >> 32) == (b >> 32) {
                    hi -= 4;
                }
                break;
            }
            hi -= 8;
        }
        if hi == first + 4 {
            // Already know `first..first+4` differs.
            return Some((first, hi));
        }
        Some((first, hi))
    }

    /// The held prefix `[..len]`, to change as it is pushed, if at least `len`
    /// bytes are known to match the command buffer under `layout`.
    #[inline]
    pub(super) fn held(&mut self, layout: vk::PipelineLayout, len: usize) -> Option<&mut [u8]> {
        let ok = self.layout == Some(layout) && len <= usize::from(self.valid_len);
        ok.then(|| &mut self.bytes[..len])
    }

    /// Updates the memo slice `[offset..offset + bytes.len()]` after a partial
    /// push under the same layout, extending `valid_len` when contiguous.
    #[inline]
    pub fn patch(&mut self, offset: usize, bytes: &[u8]) {
        let end = offset + bytes.len();
        self.bytes[offset..end].copy_from_slice(bytes);
        if offset <= usize::from(self.valid_len) {
            self.valid_len = self.valid_len.max(end as u16);
        }
    }
}

/// Whether `Recorder::push_block` may leave out a push of bind point
/// `bind`'s `bytes` with `layout`: the switch is on, the command buffer's
/// push constants are that bind point's block (`owner`), and they are these
/// bytes under this layout.
#[inline]
pub fn push_skip(
    on: bool,
    owner: Option<usize>,
    bind: usize,
    memo: &PushMemo,
    layout: vk::PipelineLayout,
    bytes: &[u8],
) -> bool {
    on && owner == Some(bind) && memo.holds(layout, bytes)
}

/// After a push of `bytes` with `layout` (not skipped): what the memo
/// trusts from now on.
#[inline]
pub fn pushed(on: bool, memo: &mut PushMemo, layout: vk::PipelineLayout, bytes: &[u8]) {
    if on {
        memo.hold(layout, bytes);
    } else {
        memo.forget();
    }
}

/// `[push blocks pushed, push blocks left out]` since the last
/// [`take_counts`] (each recording adds its own at its end).
pub const PUSHED: usize = 0;
pub const PUSH_SKIPPED: usize = 1;
pub const N: usize = 2;
pub const NAMES: [&str; N] = ["pushed", "push_skipped"];
pub static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// The counters since the last call.
pub fn take_counts() -> [u64; N] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn layout(n: u64) -> vk::PipelineLayout {
        vk::PipelineLayout::from_raw(n)
    }

    #[test]
    fn vk_cpu_w35_push_memo_holds_layout_and_bytes() {
        let mut m = PushMemo::default();
        assert!(!m.holds(layout(1), &[]), "nothing held at first");
        m.hold(layout(1), &[1, 2, 3, 4]);
        assert!(m.holds(layout(1), &[1, 2, 3, 4]));
        assert!(!m.holds(layout(2), &[1, 2, 3, 4]), "another layout");
        assert!(!m.holds(layout(1), &[1, 2, 3, 5]), "another byte");
        assert!(!m.holds(layout(1), &[1, 2, 3]), "a shorter block");
        assert!(!m.holds(layout(1), &[1, 2, 3, 4, 0]), "a longer block");
        m.forget();
        assert!(!m.holds(layout(1), &[1, 2, 3, 4]), "forgotten");
        m.hold(layout(3), &[0; MEMO_BYTES + 1]);
        assert!(
            !m.holds(layout(3), &[0; MEMO_BYTES + 1]),
            "too long: not held"
        );
    }

    #[test]
    fn vk_cpu_w35_push_memo_partial_diff_and_patch() {
        let mut m = PushMemo::default();
        assert_eq!(m.diff(layout(1), &[0; 16]), None);
        let a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        m.hold(layout(1), &a);
        assert_eq!(m.diff(layout(1), &a), Some((0, 0)));
        assert_eq!(m.diff(layout(2), &a), None);
        let mut b = a;
        b[4] = 99;
        assert_eq!(m.diff(layout(1), &b), Some((4, 8)));
        m.patch(4, &b[4..8]);
        assert!(m.holds(layout(1), &b));
        let mut c = b;
        c[0] = 77;
        c[15] = 88;
        assert_eq!(m.diff(layout(1), &c), Some((0, 16)));
    }

    /// What the command buffer holds, as Vulkan defines it for these
    /// recorders: the bytes and the layout of the last push, by anyone.
    #[derive(Clone, PartialEq, Debug)]
    struct Cb {
        held: Option<(vk::PipelineLayout, Vec<u8>)>,
    }

    /// The recorder's push state as `Recorder` keeps it.
    struct Rec {
        owner: Option<usize>,
        dirty: [bool; 2],
        memo: PushMemo,
    }

    /// xorshift64*: the test's own numbers.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    // Random recordings: pipelines (a few layouts and argument blocks) on
    // both bind points, a switch that flips between lap halves, helper
    // programs and `external` (their own push; owner cleared), new command
    // buffers (`reemit_all`). Whenever the recorder leaves a push out, the
    // command buffer holds exactly that block under that layout; with the
    // switch off no push is ever left out beyond the old rule.
    #[test]
    fn vk_cpu_w35_a_skipped_push_finds_its_block_held() {
        let mut r = Rng(0x5EED_0035_0BEE_F001);
        let mut skipped = 0u64;
        for _round in 0..200 {
            let mut cb = Cb { held: None };
            let mut rec = Rec {
                owner: None,
                dirty: [true; 2],
                memo: PushMemo::default(),
            };
            let mut on = r.below(2) == 0;
            for _ in 0..2000 {
                match r.below(16) {
                    // A new command buffer: nothing held (`reemit_all`).
                    0 => {
                        cb.held = None;
                        rec.owner = None;
                        rec.dirty = [true; 2];
                        rec.memo.forget();
                    }
                    // A helper program or `external` pushes its own block.
                    1 => {
                        cb.held = Some((layout(99), vec![0xEE; 24]));
                        rec.owner = None;
                    }
                    // The lap A/B flips the switch.
                    2 => on = !on,
                    // A draw or dispatch: maybe another pipeline (dirty), its
                    // block from a small alphabet.
                    _ => {
                        // Mostly draws (graphics), some dispatches.
                        let b = usize::from(r.below(8) == 0);
                        if r.below(3) == 0 {
                            rec.dirty[b] = true;
                        }
                        let l = layout(1 + r.below(3));
                        let len = [16usize, 24, 40][r.below(3) as usize];
                        let fill = r.below(2) as u8;
                        let bytes = vec![fill; len];
                        // `push_block`'s old early out.
                        if !rec.dirty[b] && rec.owner == Some(b) {
                            continue;
                        }
                        if push_skip(on, rec.owner, b, &rec.memo, l, &bytes) {
                            assert_eq!(rec.owner, Some(b), "only over this bind point's block");
                            assert_eq!(
                                cb.held,
                                Some((l, bytes.clone())),
                                "a push left out over other bytes"
                            );
                            skipped += 1;
                        } else {
                            cb.held = Some((l, bytes.clone()));
                            pushed(on, &mut rec.memo, l, &bytes);
                        }
                        rec.dirty[b] = false;
                        rec.owner = Some(b);
                    }
                }
            }
        }
        assert!(skipped > 1_000, "only {skipped} pushes left out");
    }

    #[test]
    fn vk_cpu_w35_off_never_skips_and_forgets() {
        let mut m = PushMemo::default();
        pushed(true, &mut m, layout(1), &[7; 8]);
        assert!(push_skip(true, Some(0), 0, &m, layout(1), &[7; 8]));
        assert!(!push_skip(false, Some(0), 0, &m, layout(1), &[7; 8]), "off");
        assert!(
            !push_skip(true, None, 0, &m, layout(1), &[7; 8]),
            "not ours"
        );
        assert!(
            !push_skip(true, Some(1), 0, &m, layout(1), &[7; 8]),
            "the other bind point's block"
        );
        // A push made while off: the memo trusts nothing after.
        pushed(false, &mut m, layout(1), &[7; 8]);
        assert!(!push_skip(true, Some(0), 0, &m, layout(1), &[7; 8]));
    }

    #[test]
    fn vk_cpu_w35_switch_defaults_on() {
        if std::env::var_os("VICTORY_VK_W35_OPT").is_none() {
            assert!(env_on());
        }
    }

    #[test]
    fn vk_cpu_w35_push_memo_valid_len_shrink_and_grow() {
        let mut m = PushMemo::default();
        let l1 = layout(1);
        let l2 = layout(2);

        // Hold 128B under l1; a shorter 96B block with matching prefix skips completely,
        // preserves valid_len == 128, and allows `held(l1, 96)`.
        let mut big = [0u8; 128];
        for (i, b) in big.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(1);
        }
        m.hold(l1, &big);
        assert_eq!(m.valid_len, 128);
        assert_eq!(m.diff(l1, &big[..96]), Some((0, 0)));
        assert_eq!(m.valid_len, 128);
        assert!(m.held(l1, 96).is_some());
        assert!(m.held(l1, 128).is_some());
        assert!(m.held(l1, 132).is_none());
        assert!(m.held(l2, 96).is_none());

        // Patching inside 96B keeps bytes 96..128 valid.
        let mut short = [0u8; 96];
        short.copy_from_slice(&big[..96]);
        short[32] ^= 0x55;
        assert_eq!(m.diff(l1, &short), Some((32, 36)));
        m.patch(32, &short[32..36]);
        assert_eq!(m.valid_len, 128);
        big[32] = short[32];
        assert_eq!(m.diff(l1, &big), Some((0, 0)));

        // Growing from 96B to 128B with matching prefix pushes only [96..128]
        // and extends valid_len to 128.
        m.hold(l1, &short);
        assert_eq!(m.valid_len, 96);
        assert!(m.held(l1, 128).is_none());
        assert_eq!(m.diff(l1, &big), Some((96, 128)));
        m.patch(96, &big[96..128]);
        assert_eq!(m.valid_len, 128);
        assert_eq!(m.diff(l1, &big), Some((0, 0)));
        assert!(m.held(l1, 128).is_some());

        // Growing from 96B to 128B when a byte at 48 also differs pushes [48..128].
        m.hold(l1, &short);
        let mut big2 = big;
        big2[48] ^= 0xAA;
        assert_eq!(m.diff(l1, &big2), Some((48, 128)));
        m.patch(48, &big2[48..128]);
        assert_eq!(m.valid_len, 128);
        assert_eq!(m.diff(l1, &big2), Some((0, 0)));

        // Odd 4-byte multiples (12B -> 20B -> 12B) exercise the 4-byte tail path.
        let a12 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        m.hold(l2, &a12);
        let mut b20 = [0u8; 20];
        b20[..12].copy_from_slice(&a12);
        b20[12..20].copy_from_slice(&[21, 22, 23, 24, 25, 26, 27, 28]);
        assert_eq!(m.diff(l2, &b20), Some((12, 20)));
        m.patch(12, &b20[12..20]);
        assert_eq!(m.valid_len, 20);
        assert_eq!(m.diff(l2, &b20), Some((0, 0)));
        let mut c12 = a12;
        c12[8] = 99;
        assert_eq!(m.diff(l2, &c12), Some((8, 12)));
        m.patch(8, &c12[8..12]);
        assert_eq!(m.valid_len, 20);
        assert_eq!(m.diff(l2, &c12), Some((0, 0)));
    }

    #[test]
    fn vk_cpu_w35_valid_len_diff_and_patch_matches_cb() {
        let mut r = Rng(0xC0DE_0035_A1B2_C3D4);
        let sizes = [4usize, 12, 16, 20, 32, 64, 96, 128, 256];
        let mut cb = [0u8; MEMO_BYTES];
        let mut cb_layout: Option<vk::PipelineLayout> = None;
        let mut memo = PushMemo::default();
        let mut partial_hits = 0u64;
        let mut skips = 0u64;
        for _ in 0..2000 {
            if r.below(32) == 0 {
                memo.forget();
                cb.fill(0xEE);
                cb_layout = None;
                continue;
            }
            let l = layout(1 + r.below(2));
            let size = sizes[r.below(sizes.len() as u64) as usize];
            let mut block = vec![0u8; size];
            // Mutate only a few words from the current cb so partial diffs trigger often.
            if cb_layout == Some(l) {
                block.copy_from_slice(&cb[..size]);
            }
            for _ in 0..r.below(3) {
                let word = (r.below((size / 4) as u64) as usize) * 4;
                let val = (r.below(8) as u32).to_le_bytes();
                block[word..word + 4].copy_from_slice(&val);
            }
            if let Some((lo, hi)) = memo.diff(l, &block) {
                assert_eq!(cb_layout, Some(l));
                assert!(lo % 4 == 0 && hi % 4 == 0 && lo <= hi && hi <= size);
                if lo == hi {
                    skips += 1;
                } else {
                    cb[lo..hi].copy_from_slice(&block[lo..hi]);
                    memo.patch(lo, &block[lo..hi]);
                    partial_hits += 1;
                }
            } else {
                cb[..size].copy_from_slice(&block);
                cb_layout = Some(l);
                memo.hold(l, &block);
            }
            assert_eq!(&cb[..size], &block[..]);
            assert_eq!(memo.held(l, size).as_deref(), Some(&block[..]));
        }
        assert!(skips > 50, "skips={skips}");
        assert!(partial_hits > 200, "partial_hits={partial_hits}");
    }
}
