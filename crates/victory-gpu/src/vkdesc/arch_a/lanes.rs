//! `VICTORY_VK_ARCH_A_AVX2`: a group's records copied and sorted in one pass, and
//! those of the card's own slots that name something it has already done in a
//! loop of their own.

use super::*;
use std::sync::atomic::Ordering::Acquire;

/// `VICTORY_VK_ARCH_A_AVX2` (on; `=0`: as before, [`plain_run`] and then
/// `stage`'s loop for every record it leaves).
///
/// Why (run 2990: `dirty_pages=413481 prefilter_ms=829.1`, 99.7 % of the slots
/// the card's): what a page takes is, besides its copy, the look at each
/// record's kind and then the table entries of its texture views. The sort reads
/// the lines that the copy has in hand; the entries' loop has their tables at
/// hand (each was a look at a `OnceLock`), makes no fingerprint, which only a
/// CPU slot's record needs, and sets the slots' image bits a word at a time.
/// What it cannot tell goes to `stage`'s loop as before. Without AVX2 the sort
/// is a record at a time, the rest the same.
#[inline]
pub(super) fn avx2_on() -> bool {
    #[cfg(test)]
    if let Some(old) = super::tests::OLD_WAY.get() {
        return !old;
    }
    crate::toggled!("VICTORY_VK_ARCH_A_AVX2", on)
}

/// Records by their words alone, a bit each by their place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Sorted {
    /// Not ours, or a constant buffer view.
    pub(super) plain: u128,
    /// Placed buffer views.
    pub(super) placed: u128,
    /// Of the view table.
    pub(super) entries: u128,
    /// Placed texture views.
    pub(super) textures: u128,
}

/// Copies `src` (whole records, at most a group's) to `dst` and sorts them.
pub(super) fn copy_sorted(dst: &mut [u8], src: &[u8]) -> Sorted {
    assert_eq!(dst.len(), src.len());
    let (from, _) = src.as_chunks::<32>();
    let (to, _) = dst.as_chunks_mut::<32>();
    assert!(from.len() <= GROUP_SLOTS as usize);
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: OnceLock<bool> = OnceLock::new();
        if *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2")) {
            // SAFETY: the processor has AVX2.
            return unsafe { sorted_avx2(to, from) };
        }
    }
    sorted_scalar(to, from)
}

pub(super) fn sorted_scalar(to: &mut [[u8; 32]], from: &[[u8; 32]]) -> Sorted {
    let mut out = Sorted::default();
    for (k, (to, r)) in to.iter_mut().zip(from).enumerate() {
        *to = *r;
        one(&mut out, k, words32(r));
    }
    out
}

/// Record `k`'s bit.
#[inline(always)]
fn one(out: &mut Sorted, k: usize, w: [u32; 3]) {
    let bit = 1u128 << k;
    if w[0] != crate::descriptor::VIEW_TAG {
        // (All ones: a record past the page's end.)
        if w != [u32::MAX; 3] {
            out.plain |= bit;
        }
        return;
    }
    match w[2] >> 30 {
        0 => out.entries |= bit,
        1 => out.plain |= bit,
        2 => out.placed |= bit,
        _ => out.textures |= bit,
    }
}

/// [`sorted_scalar`], eight at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) fn sorted_avx2(to: &mut [[u8; 32]], from: &[[u8; 32]]) -> Sorted {
    use std::arch::x86_64::*;
    let mut out = Sorted::default();
    let tag = _mm256_set1_epi32(crate::descriptor::VIEW_TAG as i32);
    let ones = _mm256_set1_epi32(-1);
    let bits = |m: __m256i| u128::from(_mm256_movemask_ps(_mm256_castsi256_ps(m)) as u8);
    let (eights, rest) = from.as_chunks::<8>();
    let (to_eights, to_rest) = to.as_chunks_mut::<8>();
    for (i, (r, t)) in eights.iter().zip(to_eights).enumerate() {
        // One record to the other place, and its first half. (Written out: a
        // `map` over the eight was a call each where it was not inlined.)
        macro_rules! copy {
            ($k:literal) => {{
                // SAFETY: 32 bytes to read and to write.
                let v = unsafe { _mm256_loadu_si256(r[$k].as_ptr().cast()) };
                // SAFETY: as above.
                unsafe { _mm256_storeu_si256(t[$k].as_mut_ptr().cast(), v) };
                v
            }};
        }
        let (r0, r1, r2, r3) = (copy!(0), copy!(1), copy!(2), copy!(3));
        let (r4, r5, r6, r7) = (copy!(4), copy!(5), copy!(6), copy!(7));
        // The first halves of records k and k + 4.
        let a = _mm256_permute2x128_si256::<0x20>(r0, r4);
        let b = _mm256_permute2x128_si256::<0x20>(r1, r5);
        let c = _mm256_permute2x128_si256::<0x20>(r2, r6);
        let d = _mm256_permute2x128_si256::<0x20>(r3, r7);
        let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
        let w0 = _mm256_unpacklo_epi64(ab, cd);
        let w1 = _mm256_unpackhi_epi64(ab, cd);
        let w2 = _mm256_unpacklo_epi64(_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
        let ours = bits(_mm256_cmpeq_epi32(w0, tag));
        let all = _mm256_and_si256(_mm256_and_si256(w0, w1), w2);
        let past = bits(_mm256_cmpeq_epi32(all, ones));
        // The kind's two bits.
        let (hi, lo) = (bits(w2), bits(_mm256_slli_epi32::<1>(w2)));
        let at = i * 8;
        out.plain |= ((!ours & !past & 0xff) | (ours & !hi & lo)) << at;
        out.entries |= (ours & !hi & !lo) << at;
        out.placed |= (ours & hi & !lo) << at;
        out.textures |= (ours & hi & lo) << at;
    }
    let done = eights.len() * 8;
    for (k, (to, r)) in to_rest.iter_mut().zip(rest).enumerate() {
        *to = *r;
        one(&mut out, done + k, words32(r));
    }
    out
}

/// The two words after a record's tag.
#[inline(always)]
fn key_at(r: &[u8; 32]) -> u64 {
    u64::from_le_bytes([r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11]])
}

/// A mask by place as one by lane, for records from `lane0` on.
#[inline(always)]
pub(super) fn by_lane(m: u128, lane0: u32) -> [u64; 2] {
    let m = if lane0 == 0 { m } else { m << lane0 };
    [m as u64, (m >> 64) as u64]
}

impl Sorted {
    /// The lanes [`plain_run`] tells: the plain ones, and the placed buffer
    /// views of a shape that the card has.
    pub(super) fn plain_lanes(&self, x: &XCore, src: &[u8], lane0: u32) -> [u64; 2] {
        let (recs, _) = src.as_chunks::<32>();
        let mut plain = [self.plain as u64, (self.plain >> 64) as u64];
        let placed = [self.placed as u64, (self.placed >> 64) as u64];
        for (half, (plain, mut left)) in plain.iter_mut().zip(placed).enumerate() {
            while left != 0 {
                let bit = left.trailing_zeros();
                left &= left - 1;
                #[cfg(target_arch = "x86_64")]
                if left != 0 {
                    let next_bit = left.trailing_zeros();
                    let next_payload =
                        key_at(&recs[half * 64 + next_bit as usize]) & ((1 << 62) - 1);
                    let next_shape = next_payload >> 40;
                    if let Some(st) = x.shape_state.get(next_shape as usize) {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        // SAFETY: non-faulting prefetch hint for valid slice element.
                        unsafe { _mm_prefetch::<{ _MM_HINT_T0 }>(std::ptr::from_ref(st).cast()) };
                    }
                }
                let payload = key_at(&recs[half * 64 + bit as usize]) & ((1 << 62) - 1);
                let (base, shape) = (payload & ((1 << 40) - 1), payload >> 40);
                let known = base != 0
                    && (x.shape_state.get(shape as usize)).is_some_and(|s| s.load(Acquire) == 1);
                *plain |= u64::from(known) << bit;
            }
        }
        by_lane(u128::from(plain[1]) << 64 | u128::from(plain[0]), lane0)
    }
}

/// What the card has, as [`Known::owned`] looks it up.
pub(super) struct Known<'a> {
    x: &'a XCore,
    marks: img::Marks,
    keys: img::placed::Keys,
    serial: u64,
    v5: bool,
    /// The ring's slots.
    ring: (u32, u32),
    prefetch: bool,
    stamp_dedupe: bool,
    stamp_fast: bool,
}

/// `VICTORY_VK_ARCH_A_STAMP_FAST` (on; `=0` off): borrow the thread-local
/// `STAMP_CACHE` once per [`Known::owned`] word loop and hoist the
/// `prefetch_on`/`stamp_dedupe_on` toggle reads into [`Known::new`] instead of
/// repeating them on every descriptor entry hit.
#[inline]
pub(super) fn stamp_fast_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_STAMP_FAST", on)
}

/// `VICTORY_VK_ARCH_A_PREFETCH` (on; `=0` off): look ahead in [`Known::owned`]
/// and prefetch the next non-texture entry lane's `dict_state` and `dict_use`
/// lines while validating the current entry.
#[inline]
pub(super) fn prefetch_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_PREFETCH", on)
}

/// `VICTORY_VK_ARCH_A_STAMP_DEDUPE` (on; `=0` off): skip redundant `dict_use`
/// and `hot()` atomic loads/stores on repeat hits to the same descriptor/image
/// index within the same batch `serial` and `frame` using a 256-entry
/// direct-mapped thread-local stamp cache (4 KiB, stays hot in L1D).
#[inline]
pub(super) fn stamp_dedupe_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_STAMP_DEDUPE", on)
}

const STAMP_CACHE_LEN: usize = 256;

struct StampCache {
    serial: u64,
    frame: u32,
    slots: [u64; STAMP_CACHE_LEN],
}

impl StampCache {
    const fn new() -> Self {
        Self {
            serial: u64::MAX,
            frame: u32::MAX,
            slots: [0; STAMP_CACHE_LEN],
        }
    }

    #[inline(always)]
    fn already_stamped(
        &mut self,
        serial: u64,
        frame: u32,
        i: u32,
        generation: u32,
        image: bool,
    ) -> bool {
        if self.serial != serial || self.frame != frame {
            self.serial = serial;
            self.frame = frame;
            self.slots.fill(0);
        }
        let tag = (1u64 << 63)
            | (u64::from(i) << 2)
            | (u64::from(generation & 1) << 1)
            | u64::from(image);
        let idx = (i as usize) & (STAMP_CACHE_LEN - 1);
        if self.slots[idx] == tag {
            return true;
        }
        self.slots[idx] = tag;
        false
    }
}

std::thread_local! {
    static STAMP_CACHE: std::cell::RefCell<StampCache> = const { std::cell::RefCell::new(StampCache::new()) };
}

impl<'a> Known<'a> {
    pub(super) fn new(cx: Cx<'_>, w: &Writer<'_>, x: &'a XCore, ring: (u32, u32)) -> Self {
        Known {
            x,
            marks: img::Marks::new(cx.frame),
            keys: img::placed::Keys::new(),
            serial: w.serial(),
            v5: cx.v5,
            ring,
            prefetch: prefetch_on(),
            stamp_dedupe: stamp_dedupe_on(),
            stamp_fast: stamp_fast_on(),
        }
    }

    /// Prefetch `dict_state` and `dict_use` for the next non-texture entry
    /// lane still set in `left` (hides L3/DRAM latency across dense descriptor
    /// pages without changing ownership or lock ordering).
    #[inline(always)]
    fn prefetch_next(&self, recs: &[[u8; 32]], lane0: u32, half: u32, left: u64, textures: u64) {
        #[cfg(target_arch = "x86_64")]
        if left != 0 {
            let next_bit = left.trailing_zeros();
            if textures >> next_bit & 1 == 0 {
                let next_lane = half * 64 + next_bit;
                let key = key_at(&recs[(next_lane - lane0) as usize]);
                let i = key as u32 as usize;
                let generation = (key >> 32) as u32;
                if i < img::placed::OWN_BASE {
                    // Prefetch the descriptor LIVE generation and frame-stamp
                    // lines too (missing before: cold misses across 50M slots/10s).
                    crate::descriptor::prefetch_live(i as u32);
                    self.marks.prefetch(i as u32);
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    // SAFETY: `i < OWN_BASE` guarantees valid bounds for `dict_state`
                    // and `dict_use`, and `_mm_prefetch` is a non-faulting hint.
                    unsafe {
                        if let Some(st) = self.x.dict_state.get(i) {
                            _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(st).cast());
                        }
                        if let Some(du) = self.x.dict_use.get(i * 2 + (generation & 1) as usize) {
                            _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(du).cast());
                        }
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (recs, lane0, half, left, textures);
    }

    /// Of `lanes` (a word of the group whose first slot is `slot`: the card's
    /// slots, `recs` their records from lane `lane0` on), those whose record
    /// names an entry the card has: stamped as [`classify()`] does, staged
    /// under a placed texture's entry, their image bits set. The others are
    /// left to it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn owned(
        &self,
        w: &Writer<'_>,
        run: &mut xl::Run<'_>,
        recs: &[[u8; 32]],
        lane0: u32,
        slot: u32,
        half: u32,
        lanes: u64,
        textures: u64,
        tally: &mut Tally,
    ) -> u64 {
        let first = slot + half * 64;
        let prefetch = self.prefetch;
        let (mut done, mut images) = (0u64, 0u64);
        let mut run_loop = |mut cache: Option<&mut StampCache>| {
            let mut left = lanes;
            while left != 0 {
                let bit = left.trailing_zeros();
                left &= left - 1;
                if prefetch {
                    self.prefetch_next(recs, lane0, half, left, textures);
                }
                let lane = half * 64 + bit;
                let key = key_at(&recs[(lane - lane0) as usize]);
                let s = first + bit;
                let ring = s >= self.ring.0 && s < self.ring.1;
                let image = if textures >> bit & 1 != 0 {
                    if !(ring && self.v5) {
                        continue;
                    }
                    let Some((i, generation)) = self.keys.find(key) else {
                        continue;
                    };
                    let st = self.x.dict_state[i as usize].load(Acquire);
                    if st >> 8 != u64::from(generation) || st & 3 != D_CARD {
                        continue;
                    }
                    self.stamp_with(i, generation, true, cache.as_deref_mut());
                    stage_under(run, lane, Some([i, generation]));
                    true
                } else {
                    let Some(image) =
                        self.entry(key as u32, (key >> 32) as u32, ring, cache.as_deref_mut())
                    else {
                        continue;
                    };
                    image
                };
                done |= 1 << bit;
                images |= u64::from(image) << bit;
            }
        };
        if self.stamp_fast && self.stamp_dedupe {
            STAMP_CACHE.with(|c| run_loop(Some(&mut c.borrow_mut())));
        } else {
            run_loop(None);
        }
        // The card writes binding 2 from here (a texture view).
        let mut fresh = images & !self.x.img.word(first);
        while fresh != 0 {
            w.give_img(first + fresh.trailing_zeros());
            fresh &= fresh - 1;
        }
        tally.gpu += u64::from(done.count_ones());
        tally.img += u64::from(images.count_ones());
        done
    }

    /// [`known`], but for how it answers: whether the entry is a texture view.
    #[inline(always)]
    fn entry(
        &self,
        i: u32,
        generation: u32,
        ring: bool,
        cache: Option<&mut StampCache>,
    ) -> Option<bool> {
        if i as usize >= img::placed::OWN_BASE
            || !crate::descriptor::live_entry_matches(i, generation)
        {
            return None;
        }
        let st = self.x.dict_state[i as usize].load(Acquire);
        if st >> 8 != u64::from(generation) || st & 3 != D_CARD {
            return None;
        }
        let image = match (st >> 2 & 0x3f) as u8 {
            WC_PLAIN | WC_NULL | WC_NULL_IMG => false,
            img::WC_IMG if ring => true,
            img::WC_IMG_U if ring && self.v5 => true,
            _ => return None,
        };
        self.stamp_with(i, generation, image, cache);
        Some(image)
    }

    /// The entry is met, and its way named by the open batch.
    #[inline(always)]
    fn stamp_with(&self, i: u32, generation: u32, image: bool, cache: Option<&mut StampCache>) {
        if let Some(cache) = cache {
            if cache.already_stamped(self.serial, self.marks.frame(), i, generation, image) {
                return;
            }
        } else if self.stamp_dedupe {
            let skip = STAMP_CACHE.with(|c| {
                c.borrow_mut().already_stamped(
                    self.serial,
                    self.marks.frame(),
                    i,
                    generation,
                    image,
                )
            });
            if skip {
                return;
            }
        }
        if image {
            self.marks.met(i);
        }
        let use_ = &self.x.dict_use[i as usize * 2 + (generation & 1) as usize];
        if use_.load(Relaxed) != self.serial {
            use_.store(self.serial, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_cache_dedupes_within_epoch_and_invalidates_on_change() {
        let mut c = StampCache::new();
        // First hit for (serial=1, frame=10, i=42, gen=0, image=false) misses.
        assert!(!c.already_stamped(1, 10, 42, 0, false));
        // Repeat hit is deduped.
        assert!(c.already_stamped(1, 10, 42, 0, false));
        // Same index as image is NOT deduped (different tag bit).
        assert!(!c.already_stamped(1, 10, 42, 0, true));
        assert!(c.already_stamped(1, 10, 42, 0, true));
        // Same index with flipped generation parity is NOT deduped.
        assert!(!c.already_stamped(1, 10, 42, 1, true));
        // Index 0 works (high bit distinguishes from empty 0).
        assert!(!c.already_stamped(1, 10, 0, 0, false));
        assert!(c.already_stamped(1, 10, 0, 0, false));
        // New serial invalidates cache.
        assert!(!c.already_stamped(2, 10, 0, 0, false));
        // New frame invalidates cache.
        assert!(!c.already_stamped(2, 11, 0, 0, false));
    }
}
