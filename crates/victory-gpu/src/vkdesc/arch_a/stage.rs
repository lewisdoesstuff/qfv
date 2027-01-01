//! A page's records staged for the card, and the CPU's slots left over.
//!
//! Invariant: a slot is the card's from the staging that claims it until the
//! CPU takes it back; the CPU path never writes a slot it does not own.

use super::*;

/// Whether a CPU slot of kind byte `k` holds a plain image (sampled or
/// storage; no texel or structure): a buffer view over it is
/// handed to the card once the image is let go of ([`let_images_go`]).
#[inline]
pub(super) fn image_plain(k: u8) -> bool {
    is_plain_image_kind(k)
}

/// [`stage()`]'s pre-pass (`hand`): of slots `first..first + n` (`rec(k)`:
/// slot `first + k`'s record), the CPU slots holding a plain image whose
/// record is a buffer view the card takes (changed, with `top`) are let go
/// of as the CPU path does before it writes a buffer over an image, but the
/// write: the reverse map and the view index let go of the slot (its texture
/// id with them), binding 2 gets the image null, a pinned title range is
/// forgotten (create-time pins: the view's, not the slot's). Outside the
/// batch's and the groups' locks; V3: the reverse map's shard lock (and the
/// view index's) taken once for the page's slots ([`leave_images`]), not once
/// a slot. Listed in slot order with the words they had, for `stage` to hand
/// to the card.
#[allow(clippy::too_many_arguments)]
fn let_images_go(
    cx: Cx<'_>,
    g: &GpuDesc,
    xg: &XlatGpu,
    x: &XCore,
    first: u32,
    n: u32,
    rec: &dyn Fn(u32) -> Option<[u8; 32]>,
    bulk: Option<&[u8]>,
    top: Option<Top>,
) -> Vec<(u32, [u32; 3])> {
    if n == 0 {
        return Vec::new();
    }
    let b = cx.b;
    let t = table(false);
    let mut cand: Vec<(u32, [u32; 3])> = Vec::new();
    let end = (n as usize).min(t.slots.len().saturating_sub(first as usize));
    // One pass over the kind bytes (consecutive), the records read only for
    // the rare plain image slots. V4 part 3: the card's slots skipped a
    // 64-slot word of the ownership bits at a time; iterate only the CPU-owned
    // bits via trailing_zeros() instead of shifting bit by bit.
    let mut k = 0usize;
    while k < end {
        let s = first + k as u32;
        let lo_bit = s & 63;
        let in_word = (64 - lo_bit as usize).min(end - k);
        let mask = if in_word == 64 {
            u64::MAX
        } else {
            ((1u64 << in_word) - 1) << lo_bit
        };
        let plain_word = t.plain_img_word(s);
        let mut cpu_bits = plain_word & mask;
        if cpu_bits == 0 {
            k += in_word;
            continue;
        }
        let word = x.gpu.word(s);
        cpu_bits &= !word;
        while cpu_bits != 0 {
            let bit = cpu_bits.trailing_zeros();
            cpu_bits &= cpu_bits - 1;
            let j = (bit - lo_bit) as usize;
            let (kk, slot) = ((k + j) as u32, s + j as u32);
            let meta = &t.slots[slot as usize];
            if !image_plain(meta.kind.load(Relaxed)) {
                continue;
            }
            let wd = if let Some(bytes) = bulk {
                let off = kk as usize * 32;
                let Some(slice) = bytes.get(off..off + 12) else {
                    continue;
                };
                [
                    u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
                    u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]),
                    u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]),
                ]
            } else {
                let Some(r) = rec(kk) else { continue };
                words32(&r)
            };
            if wd[0] != crate::descriptor::VIEW_TAG
                || (top.is_some() && meta.seen.load(Relaxed) == fingerprint(wd))
            {
                continue;
            }
            cand.push((slot, wd));
        }
        k += in_word;
    }
    if cand.is_empty() {
        return cand;
    }
    {
        // Classified under the batch's read lock (dictionary ways are
        // stamped again by `stage` for the batch its runs go into).
        let w = g.core.writer();
        let (rlo, rhi) = xg.sweep_range();
        cand.retain(|&(s, wd)| classify(cx, &w, xg, x, wd, s >= rlo && s < rhi).card());
    }
    // Read again: another writer of the slot may have been first.
    let mut kinds: Vec<u8> = Vec::with_capacity(cand.len());
    cand.retain(|&(s, _)| {
        let k8 = t.slots[s as usize]
            .kind
            .load(std::sync::atomic::Ordering::Acquire);
        let keep = image_plain(k8);
        if keep {
            kinds.push(k8);
        }
        keep
    });
    if cand.is_empty() {
        return cand;
    }
    let slots: Vec<u32> = cand.iter().map(|&(s, _)| s).collect();
    leave_images(b, &slots);
    add(C_LEAVE_BATCHES, 1);
    for (&s, &k8) in slots.iter().zip(&kinds) {
        b.heap.clear_image_slot(s);
        if k8 & HAS_TITLE != 0 {
            b.heap.clear_title(s);
        }
    }
    cand
}

/// The CPU's state of a card slot taken back: no record seen, a storage
/// buffer with a strides entry (so the CPU path rewrites binding 0 and the
/// entry, and lets nothing it never held go), and (V3) a texel descriptor
/// when the card may have written binding 1 (so the CPU path writes binding
/// 1 too, behind the card's write).
#[inline]
fn take_back(t: &Table, x: &XCore, slot: u32) {
    if let Some(m) = t.slots.get(slot as usize) {
        m.seen.store(0, Relaxed);
        let texel = if x.tx.get(slot) { HAS_TEXEL } else { 0 };
        t.set_kind(
            slot,
            code(NullKind::Storage) | HAS_STRIDE | texel,
            std::sync::atomic::Ordering::Release,
        );
    }
}

/// A record's first three words.
#[inline(always)]
pub(super) fn words32(r: &[u8; 32]) -> [u32; 3] {
    [
        u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
        u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
        u32::from_le_bytes([r[8], r[9], r[10], r[11]]),
    ]
}

/// The CPU's slots of a staging, in slot order: each with its words and
/// fingerprint when the pre-filter decoded them (else zeros: read again;
/// only past the card's slots, outside [`Listed`]'s decoded range).
///
/// A page makes one, so its memory goes back to the thread for the next.
pub(super) struct Cpu {
    pub(super) items: Vec<w31::W31Item>,
}

/// The longest list whose memory a thread keeps: a run of pages' (only the
/// copy of a whole table is longer).
const CPU_KEEP: usize = w31::LIST;

std::thread_local! {
    static CPU_SPARE: Cell<Vec<w31::W31Item>> = const { Cell::new(Vec::new()) };
}

impl Drop for Cpu {
    fn drop(&mut self) {
        let mut items = std::mem::take(&mut self.items);
        if items.capacity() <= CPU_KEEP {
            items.clear();
            let _ = CPU_SPARE.try_with(|s| s.set(items));
        }
    }
}

impl Cpu {
    /// An empty list.
    pub(super) fn new() -> Self {
        Cpu {
            items: CPU_SPARE.try_with(Cell::take).unwrap_or_default(),
        }
    }

    #[inline]
    pub(super) fn push(&mut self, slot: u32, decoded: Option<([u32; 3], u64)>) {
        let (words, fp) = decoded.unwrap_or(([0; 3], 0));
        self.items.push(w31::W31Item { slot, words, fp });
    }
}

/// Per-staging tallies.
#[derive(Default)]
pub(super) struct Tally {
    pub(super) gpu: u64,
    pub(super) tex: u64,
    pub(super) dict: [u64; 5],
    /// V4: the card's texture views; ones not handed over (busy).
    pub(super) img: u64,
    pub(super) img_busy: u64,
    pub(super) state: u64,
    pub(super) other: u64,
    pub(super) claims: u64,
    pub(super) img_claims: u64,
    pub(super) releases: u64,
    pub(super) unch: u64,
    pub(super) lazy: u64,
    /// V3: the card's typed views; slots handed over with a texel
    /// descriptor; `exc_dict_texel` by `W_*` reason.
    pub(super) texel: u64,
    pub(super) tx_seeds: u64,
    pub(super) dx: [u64; 8],
}

impl Tally {
    #[inline]
    pub(super) fn dict(&mut self, why: DictWhy) {
        self.dict[why.idx()] += 1;
        if let DictWhy::Texel(r) = why {
            self.dx[(r as usize).min(7)] += 1;
        }
    }
}

/// The CPU path's top, as the pre-filter does it for a page's CPU slots.
#[derive(Clone, Copy)]
pub(super) struct Top {
    pub(super) lazy: bool,
    resid: bool,
    pub(super) frame: u32,
}

impl Top {
    pub(super) fn now() -> Top {
        let resid = crate::vk_tex::residency_on();
        Top {
            lazy: desc_lazy_not_ours_on() && ab_off() & AB_LAZY == 0,
            resid,
            frame: if resid {
                crate::frame::current() as u32
            } else {
                0
            },
        }
    }
}

/// One staging in this many is timed (the 10 s line's split, scaled up): the
/// ten clock reads a page took as long as its copy.
const TIMED_EVERY: u32 = 16;

/// Whether a staging is timed ([`TIMED_EVERY`]).
#[derive(Clone, Copy)]
struct Timed(bool);

impl Timed {
    fn next() -> Timed {
        std::thread_local! {
            static N: Cell<u32> = const { Cell::new(0) };
        }
        let n = N.try_with(|n| n.replace(n.get().wrapping_add(1)));
        Timed(n.is_ok_and(|n| n % TIMED_EVERY == 0))
    }

    #[inline]
    pub(super) fn now(self) -> Option<std::time::Instant> {
        self.0.then(std::time::Instant::now)
    }

    /// The time since `t`, for the stagings this one stands for (ns).
    #[inline]
    fn since(self, t: Option<std::time::Instant>) -> u64 {
        t.map_or(0, |t| t.elapsed().as_nanos() as u64) * u64::from(TIMED_EVERY)
    }
}

/// Lanes `lane0..lane0 + take` of a group, a bit each.
#[inline]
pub(super) fn lane_mask(lane0: u32, take: u32) -> [u64; 2] {
    let below = |n: u32| match n {
        0 => 0u64,
        1..64 => (1 << n) - 1,
        _ => u64::MAX,
    };
    let (a, b) = (lane0, lane0 + take);
    [
        below(b) & !below(a),
        below(b.saturating_sub(64)) & !below(a.saturating_sub(64)),
    ]
}

/// The first lane of `lanes`, taken out.
#[inline]
fn next_lane(lanes: &mut [u64; 2]) -> Option<u32> {
    let half = usize::from(lanes[0] == 0);
    let bits = lanes[half];
    lanes[half] = bits & bits.wrapping_sub(1);
    (bits != 0).then(|| half as u32 * 64 + bits.trailing_zeros())
}

/// The lanes whose record the card takes whatever its slot held before and
/// with nothing to note here ([`classify()`]'s [`Class::PLAIN`] without the
/// dictionary): one that is not ours, a constant buffer view, a placed buffer
/// view of a shape the card has.
#[inline]
pub(super) fn plain_lanes(
    x: &XCore,
    words: &[[u32; 3]; GROUP_SLOTS as usize],
    lane0: u32,
    take: u32,
) -> [u64; 2] {
    let mut out = [0u64; 2];
    for lane in lane0..lane0 + take {
        let w = words[lane as usize];
        let ours = w[0] == crate::descriptor::VIEW_TAG;
        let kind = w[2] >> 30;
        let (base, n) = crate::descriptor::placed_parts(w);
        // (The table is read for a placed buffer view only: no branch to
        // guess, the records of a page are of every kind.)
        let placed = ours & (kind == 2) & (base != 0) & ((n as usize) < xl::SHAPE_CAP);
        let at = if placed { n as usize } else { 0 };
        let known = x.shape_state[at].load(std::sync::atomic::Ordering::Acquire) == 1;
        // (All ones: a record past the page's end.)
        let plain = (!ours & (w != [u32::MAX; 3])) | (ours & (kind == 1)) | (placed & known);
        out[lane as usize >> 6] |= u64::from(plain) << (lane & 63);
    }
    out
}

/// `VICTORY_VK_ARCH_A_LEAN` (on; `=0`: as before): a page's records are sorted
/// four at a time where they lie ([`plain_run`]), only those with something to do
/// are decoded, and the class of one that the card has already is told in place
/// ([`known`]).
///
/// Why (run 2922: `pf=[... loop=688.1]` of 940 ms, 1.7 us a page): most of a
/// page is the card's with nothing to do, and finding that out took each record
/// a decode, a store and some twenty instructions. A page of constant views
/// takes 0.9 us for 1.8, one of texture views 5.0 for 6.7 (one thread on t3,
/// under wine). Fetching ahead what [`classify()`] reads made it 1.4 to 2 us more.
#[inline]
pub(super) fn lean_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_LEAN", on)
}

/// Cached runtime AVX2 detection for [`sort_eight`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// [`plain_lanes`] of `src`, the bytes of whole records for the lanes from
/// `lane0` on.
pub(super) fn plain_run(x: &XCore, src: &[u8], lane0: u32) -> [u64; 2] {
    let (recs, _) = src.as_chunks::<32>();
    // By place in `recs`: plain by its words alone, placed buffer views.
    let (mut plain, mut placed) = ([0u64; 2], [0u64; 2]);
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        let (eights, _) = recs.as_chunks::<8>();
        for (i, eight) in eights.iter().enumerate() {
            // SAFETY: runtime-checked `has_avx2()` above.
            let (p, b) = unsafe { sort_eight(eight) };
            plain[i >> 3] |= u64::from(p) << ((i * 8) & 63);
            placed[i >> 3] |= u64::from(b) << ((i * 8) & 63);
        }
        done = eights.len() * 8;
    }
    let (fours, rest) = recs[done..].as_chunks::<4>();
    for (i, four) in fours.iter().enumerate() {
        let k = done + i * 4;
        let (p, b) = sort_four(four);
        plain[k >> 6] |= u64::from(p) << (k & 63);
        placed[k >> 6] |= u64::from(b) << (k & 63);
    }
    for (k, r) in (done + fours.len() * 4..).zip(rest) {
        let (p, b) = sort_one(words32(r));
        plain[k >> 6] |= u64::from(p) << (k & 63);
        placed[k >> 6] |= u64::from(b) << (k & 63);
    }
    while let Some(k) = next_lane(&mut placed) {
        let (base, n) = crate::descriptor::placed_parts(words32(&recs[k as usize]));
        let known = base != 0
            && (x.shape_state.get(n as usize))
                .is_some_and(|s| s.load(std::sync::atomic::Ordering::Acquire) == 1);
        plain[k as usize >> 6] |= u64::from(known) << (k & 63);
    }
    let all = (u128::from(plain[1]) << 64 | u128::from(plain[0])) << lane0;
    [all as u64, (all >> 64) as u64]
}

/// [`sort_one`] of eight records, a bit each (AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sort_eight(r: &[[u8; 32]; 8]) -> (u8, u8) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 enabled by caller; each load reads the first 16 bytes of a
    // 32-byte record.
    unsafe {
        let load = |i: usize| _mm_loadu_si128(r[i].as_ptr().cast());
        let pair = |lo: usize, hi: usize| _mm256_set_m128i(load(hi), load(lo));
        let a = pair(0, 4);
        let b = pair(1, 5);
        let c = pair(2, 6);
        let d = pair(3, 7);
        let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
        let w0 = _mm256_unpacklo_epi64(ab, cd);
        let w1 = _mm256_unpackhi_epi64(ab, cd);
        let w2 = _mm256_unpacklo_epi64(_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
        let ours = _mm256_cmpeq_epi32(w0, _mm256_set1_epi32(crate::descriptor::VIEW_TAG as i32));
        let kind = _mm256_srli_epi32::<30>(w2);
        let ones = _mm256_set1_epi32(-1);
        let past = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_and_si256(w0, w1), w2), ones);
        let constant = _mm256_and_si256(ours, _mm256_cmpeq_epi32(kind, _mm256_set1_epi32(1)));
        let placed = _mm256_and_si256(ours, _mm256_cmpeq_epi32(kind, _mm256_set1_epi32(2)));
        let plain = _mm256_or_si256(
            constant,
            _mm256_andnot_si256(_mm256_or_si256(ours, past), ones),
        );
        let bits = |m: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(m)) as u8;
        (bits(plain), bits(placed))
    }
}

/// Whether a record is plain by its words alone (not ours, or a constant
/// buffer view), and whether it is a placed buffer view.
#[inline]
fn sort_one(w: [u32; 3]) -> (bool, bool) {
    let ours = w[0] == crate::descriptor::VIEW_TAG;
    let kind = w[2] >> 30;
    // (All ones: a record past the page's end.)
    let plain = (!ours && w != [u32::MAX; 3]) || (ours && kind == 1);
    (plain, ours && kind == 2)
}

/// [`sort_one`] of four records, a bit each.
#[cfg(target_arch = "x86_64")]
#[inline]
fn sort_four(r: &[[u8; 32]; 4]) -> (u8, u8) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64; each load reads the first 16 of a
    // record's 32 bytes.
    unsafe {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i: usize| _mm_loadu_si128(r[i].as_ptr().cast()));
        let (ab, cd) = (_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d));
        let w0 = _mm_unpacklo_epi64(ab, cd);
        let w1 = _mm_unpackhi_epi64(ab, cd);
        let w2 = _mm_unpacklo_epi64(_mm_unpackhi_epi32(a, b), _mm_unpackhi_epi32(c, d));
        let ours = _mm_cmpeq_epi32(w0, _mm_set1_epi32(crate::descriptor::VIEW_TAG as i32));
        let kind = _mm_srli_epi32::<30>(w2);
        let ones = _mm_set1_epi32(-1);
        let past = _mm_cmpeq_epi32(_mm_and_si128(_mm_and_si128(w0, w1), w2), ones);
        let constant = _mm_and_si128(ours, _mm_cmpeq_epi32(kind, _mm_set1_epi32(1)));
        let placed = _mm_and_si128(ours, _mm_cmpeq_epi32(kind, _mm_set1_epi32(2)));
        let plain = _mm_or_si128(constant, _mm_andnot_si128(_mm_or_si128(ours, past), ones));
        let bits = |m| _mm_movemask_ps(_mm_castsi128_ps(m)) as u8;
        (bits(plain), bits(placed))
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn sort_four(r: &[[u8; 32]; 4]) -> (u8, u8) {
    let mut out = (0, 0);
    for (i, r) in r.iter().enumerate() {
        let (p, b) = sort_one(words32(r));
        out.0 |= u8::from(p) << i;
        out.1 |= u8::from(b) << i;
    }
    out
}

/// The first three words of a group's records, by lane.
enum Words<'a> {
    /// Decoded, all of them.
    All(&'a [[u32; 3]; GROUP_SLOTS as usize]),
    /// Read when asked for, of the lanes from the second on.
    Run(&'a [[u8; 32]], u32),
}

impl Words<'_> {
    #[inline(always)]
    fn at(&self, lane: u32) -> [u32; 3] {
        match self {
            Words::All(w) => w[lane as usize],
            Words::Run(r, lane0) => words32(&r[(lane - lane0) as usize]),
        }
    }
}

/// `VICTORY_VK_ARCH_A_IMG_FASTSKIP` (on; `=0` off): check the plain-image
/// bitmap inline before entering [`let_images_go`] (97.6% of dirty pages have
/// no CPU-owned plain-image slots).
#[inline]
pub(super) fn img_fastskip_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_IMG_FASTSKIP", on)
}

#[inline(always)]
fn has_cpu_plain_img(t: &Table, x: &XCore, first: u32, m: u32) -> bool {
    let mut k = 0u32;
    while k < m {
        let s = first + k;
        let lo = s & 63;
        let take = (64 - lo).min(m - k);
        let mask = if take == 64 {
            u64::MAX
        } else {
            ((1u64 << take) - 1) << lo
        };
        if (t.plain_img_word(s) & mask) & !x.gpu.word(s) != 0 {
            return true;
        }
        k += take;
    }
    false
}

/// `VICTORY_VK_ARCH_A_LOCK_BATCH` (on; `=0` off): hold `g.core.writer()`
/// across up to `LOCK_BATCH_PAGES` (`VICTORY_VK_ARCH_A_LOCK_BATCH_PAGES`,
/// default `32`, clamped `1..=256`; old default `8`) consecutive dirty pages
/// inside a single `sync_pages_from` run instead of acquiring/releasing per page.
pub(super) fn lock_batch_pages() -> u32 {
    static PAGES: OnceLock<u32> = OnceLock::new();
    *PAGES.get_or_init(|| {
        std::env::var("VICTORY_VK_ARCH_A_LOCK_BATCH_PAGES")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(32, |n| n.clamp(1, 256))
    })
}

#[inline]
pub(super) fn lock_batch_on() -> bool {
    crate::toggled!("VICTORY_VK_ARCH_A_LOCK_BATCH", on)
}

struct HeldWriter {
    ptr: usize,
    writer: Writer<'static>,
    uses: u32,
    seq: u64,
}

std::thread_local! {
    static LOCK_BATCH_DEPTH: Cell<u32> = const { Cell::new(0) };
    static HELD_WRITER: std::cell::RefCell<Option<HeldWriter>> = const { std::cell::RefCell::new(None) };
}

/// Scoped guard allowing `arch_a::stage` to reuse `g.core.writer()` across up
/// to [`LOCK_BATCH_PAGES`] consecutive dirty pages. Drops any held guard on
/// exit (including unwind).
pub(crate) struct LockBatchScope;

impl LockBatchScope {
    pub(crate) fn enter() -> Self {
        if lock_batch_on() {
            LOCK_BATCH_DEPTH.with(|d| d.set(d.get() + 1));
        }
        LockBatchScope
    }
}

impl Drop for LockBatchScope {
    fn drop(&mut self) {
        LOCK_BATCH_DEPTH.with(|d| {
            let v = d.get();
            if v > 0 {
                d.set(v - 1);
                if v == 1 {
                    release_held_writer();
                }
            }
        });
    }
}

#[inline(always)]
pub(super) fn release_held_writer() {
    HELD_WRITER.with(|h| {
        drop(h.borrow_mut().take());
    });
}

/// Stages slots `first..first + n` (`rec(i)`: slot `first + i`'s 32 record
/// bytes), group by group; `hand`: CPU slots may be handed to the card;
/// `top`: the CPU path's top is done here for CPU slots (a page's sync: the
/// unchanged, empty and lazy records). The CPU's slots go into `cpu`. The
/// batch serial the runs went into; `None`: the arena table could not be
/// made current (nothing staged).
#[allow(clippy::too_many_arguments)]
pub(super) fn stage(
    b: &Backend,
    g: &GpuDesc,
    static_g: Option<&'static GpuDesc>,
    xg: &XlatGpu,
    x: &XCore,
    snap: &victory_vk::addr::AddrTable,
    first: u32,
    n: u32,
    rec: &dyn Fn(u32) -> Option<[u8; 32]>,
    bulk: Option<&[u8]>,
    hand: bool,
    top: Option<Top>,
    cpu: &mut Cpu,
    tally: &mut Tally,
) -> Option<u64> {
    let t = table(false);
    let slots = x.slots.min(t.slots.len() as u32);
    let tag = crate::descriptor::VIEW_TAG;
    let lean = lean_on();
    let lanes_on = avx2_on();
    let cx = Cx {
        b,
        snap,
        v5: img::v5_on(xg),
        frame: crate::frame::current() as u32,
        lean,
    };
    let texel_ok = xg.has_texel();
    let mut i = 0u32;
    let timed = Timed::next();
    let t_copy = timed.now();
    let mut copy_ns = 0u64;
    let mut last_use = 0u32;
    // Buffer views over CPU slots holding plain images: the images let go of
    // first, outside the batch's and the groups' locks (an image writer
    // takes the reverse map's lock, then those: `leave_image` here would
    // invert the order).
    let torn = if hand {
        let m = n.min(slots.saturating_sub(first));
        if img_fastskip_on() && !has_cpu_plain_img(t, x, first, m) {
            Vec::new()
        } else {
            // `let_images_go` takes the reverse map's lock before `g.core.writer()`.
            release_held_writer();
            let_images_go(cx, g, xg, x, first, m, rec, bulk, top)
        }
    } else {
        Vec::new()
    };
    let t_lock = timed.now();
    add(C_PF_IMG_NS, timed.since(t_copy));
    let mut stage_ns = 0u64;
    // V4: the ring's slots (a texture view is the card's only there).
    let (rlo, rhi) = xg.sweep_range();
    let mut torn_at = 0usize;
    let serial;
    {
        let batch_active =
            torn.is_empty() && static_g.is_some() && LOCK_BATCH_DEPTH.with(|d| d.get() > 0);
        let mut stage_loop = |w: &Writer<'_>| {
            let mut known = None;
            while i < n {
                let slot = first + i;
                let grp = slot / GROUP_SLOTS;
                let lane0 = slot % GROUP_SLOTS;
                let take = (GROUP_SLOTS - lane0).min(n - i);
                if slot >= slots {
                    for k in 0..take {
                        cpu.push(slot + k, None);
                    }
                    i += take;
                    continue;
                }
                let take = take.min(slots - slot);
                let t_st = timed.now();
                let staged = w.stage(grp, lane0, lane0 + take);
                stage_ns += timed.since(t_st);
                let Some(mut run) = staged else {
                    // No room: the CPU path, the card's slots taken back.
                    for k in 0..take {
                        let s = slot + k;
                        if w.release(s) {
                            x.take_slot(s, w.serial(), |ser| w.done(ser));
                            take_back(t, x, s);
                            tally.releases += 1;
                        }
                        // One let go of already: the CPU path writes it whole.
                        while let Some(&(ts, _)) = torn.get(torn_at)
                            && ts <= s
                        {
                            torn_at += 1;
                            t.slots[ts as usize].seen.store(0, Relaxed);
                        }
                        // Decoded here (the list's slots below `slots` are); a
                        // record past the page the CPU path skips too.
                        if let Some(r) = rec(i + k) {
                            let wd = words32(&r);
                            cpu.push(s, Some((wd, fingerprint(wd))));
                        }
                    }
                    add(C_FALLBACK, u64::from(take));
                    i += take;
                    continue;
                };
                let tc = timed.now();
                let mut decoded;
                // Lanes carrying the CPU's writes from an earlier run of the
                // batch: their bytes stay unless the slot is handed over.
                let lit: [u32; 4] = std::array::from_fn(|w| run.lit_word(w));
                let is_lit = |lane: u32| lit[(lane >> 5) as usize] >> (lane & 31) & 1 != 0;
                // V4 part 3: no lane carries the CPU's writes and the records are
                // one run of bytes: one copy (a page: 4 KiB).
                let src = bulk
                    .filter(|_| lit == [0; 4])
                    .and_then(|b| b.get(i as usize * 32..(i + take) as usize * 32));
                let mut sorted = None;
                let words = if let Some(src) = src.filter(|_| lean) {
                    let r = &mut run.records()[lane0 as usize * 32..(lane0 + take) as usize * 32];
                    if lanes_on {
                        sorted = Some(copy_sorted(r, src));
                    } else {
                        r.copy_from_slice(src);
                    }
                    Words::Run(src.as_chunks().0, lane0)
                } else if let Some(src) = src {
                    decoded = [[0u32; 3]; GROUP_SLOTS as usize];
                    let r = run.records();
                    r[lane0 as usize * 32..(lane0 + take) as usize * 32].copy_from_slice(src);
                    for k in 0..take as usize {
                        let at = k * 32;
                        decoded[lane0 as usize + k] = [
                            u32::from_le_bytes(src[at..at + 4].try_into().unwrap()),
                            u32::from_le_bytes(src[at + 4..at + 8].try_into().unwrap()),
                            u32::from_le_bytes(src[at + 8..at + 12].try_into().unwrap()),
                        ];
                    }
                    Words::All(&decoded)
                } else {
                    decoded = [[0u32; 3]; GROUP_SLOTS as usize];
                    let r = run.records();
                    for k in 0..take {
                        let lane = lane0 + k;
                        let at = lane as usize * 32;
                        match rec(i + k) {
                            Some(bytes) => {
                                if !is_lit(lane) {
                                    r[at..at + 32].copy_from_slice(&bytes);
                                }
                                decoded[lane as usize] = [
                                    u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                                    u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                                    u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                                ];
                            }
                            None => {
                                if !is_lit(lane) {
                                    r[at..at + 32].fill(0);
                                }
                                decoded[lane as usize] = [u32::MAX; 3];
                            }
                        }
                    }
                    Words::All(&decoded)
                };
                copy_ns += timed.since(tc);
                let mut gpu_word = 0u64;
                let mut gpu_word_at = u32::MAX;
                // Hands `lane`'s slot to the card (its CPU state plain now):
                // `kind` whether binding 0 holds a buffer descriptor, `texel`
                // whether binding 1 may hold a texel descriptor (V3: and the
                // record's a typed view: the card writes binding 1 from here).
                let give = |run: &mut xl::Run<'_>,
                            lane: u32,
                            s: u32,
                            kind: bool,
                            texel: bool,
                            texel_rec: bool,
                            k: u32| {
                    if is_lit(lane) {
                        // The CPU's writes the lane carried are older than this
                        // record: the card translates it instead.
                        run.unlit(lane);
                        if let Some(bytes) = rec(i + k) {
                            let at = lane as usize * 32;
                            run.records()[at..at + 32].copy_from_slice(&bytes);
                        }
                    }
                    // A CPU write of binding 1 this batch cancelled: binding 1
                    // may hold anything the card must null.
                    let texel = w.claim(s) || texel;
                    run.seed(lane, kind, texel);
                    if texel || texel_rec {
                        x.tx.set(s);
                    }
                    // Forgotten while the card has the slot: whatever takes it
                    // back syncs its record again.
                    t.slots[s as usize].seen.store(0, Relaxed);
                };
                // The card's slots whose record it takes as it is: nothing to do
                // (about five in six of a page).
                let group = grp * GROUP_SLOTS;
                let plain = match (&words, &sorted) {
                    (Words::All(w), _) => plain_lanes(x, w, lane0, take),
                    (_, Some(m)) => m.plain_lanes(x, src.unwrap_or_default(), lane0),
                    _ => plain_run(x, src.unwrap_or_default(), lane0),
                };
                let owned_words = [x.gpu.word(group), x.gpu.word(group + 64)];
                let mut todo = lane_mask(lane0, take);
                for (half, todo) in todo.iter_mut().enumerate() {
                    let done = *todo & plain[half] & owned_words[half];
                    tally.gpu += u64::from(done.count_ones());
                    *todo &= !done;
                }
                // Its slots with entries that it has: as good as nothing. (Not while
                // the pre-pass's slots wait to be met in their order.)
                if let (Some(m), Words::Run(recs, _), true) = (&sorted, &words, torn.is_empty()) {
                    let textures = by_lane(m.textures, lane0);
                    let named = by_lane(m.textures | m.entries, lane0);
                    for half in 0..2 {
                        let lanes = todo[half] & named[half] & owned_words[half];
                        if lanes != 0 {
                            let known =
                                known.get_or_insert_with(|| Known::new(cx, w, x, (rlo, rhi)));
                            todo[half] &= !known.owned(
                                w,
                                &mut run,
                                recs,
                                lane0,
                                group,
                                half as u32,
                                lanes,
                                textures[half],
                                tally,
                            );
                        }
                    }
                }
                while let Some(lane) = next_lane(&mut todo) {
                    let k = lane - lane0;
                    let s = slot + k;
                    let wd = words.at(lane);
                    // The pre-pass's slot here, if any (one it listed but that is
                    // not met here is the CPU path's, written whole).
                    let mut torn_words = None;
                    while let Some(&(ts, tw)) = torn.get(torn_at)
                        && ts <= s
                    {
                        torn_at += 1;
                        if ts == s {
                            torn_words = Some(tw);
                        } else {
                            t.slots[ts as usize].seen.store(0, Relaxed);
                        }
                    }
                    if wd == [u32::MAX; 3] {
                        // A record past the page: the CPU path skips it too.
                        if torn_words.is_some() {
                            t.slots[s as usize].seen.store(0, Relaxed);
                        }
                        run.mask(lane);
                        if w.release(s) {
                            take_back(t, x, s);
                            tally.releases += 1;
                        }
                        continue;
                    }
                    if s >> 6 != gpu_word_at {
                        gpu_word_at = s >> 6;
                        gpu_word = x.gpu.word(s);
                    }
                    let owned = gpu_word >> (s & 63) & 1 != 0;
                    let fp = fingerprint(wd);
                    if let Some(tw) = torn_words {
                        // Classified again for this batch (a dictionary way is
                        // stamped with the serial its run goes into).
                        if tw == wd
                            && let Some((texel, ci, under)) =
                                classify(cx, w, xg, x, wd, s >= rlo && s < rhi).taken()
                            && !(ci && x.img_busy(s, |ser| w.done(ser)))
                        {
                            // A buffer view (V4: or a texture view) over the
                            // image let go of: the card's (binding 0 holds the
                            // image's descriptor until then: seeded as holding
                            // one).
                            give(&mut run, lane, s, true, false, texel, k);
                            stage_under(&mut run, lane, under);
                            if ci {
                                w.give_img(s);
                                tally.img += 1;
                            }
                            gpu_word |= 1 << (s & 63);
                            tally.img_claims += 1;
                            tally.gpu += 1;
                            tally.texel += u64::from(texel);
                            continue;
                        }
                        // The record changed since (a copy's live bytes): the CPU
                        // path writes it whole.
                        t.slots[s as usize].seen.store(0, Relaxed);
                        run.mask(lane);
                        cpu.push(s, Some((wd, fp)));
                        tally.state += 1;
                        continue;
                    }
                    if !owned && let Some(top) = top {
                        // The CPU path's top: nothing to write for these.
                        let meta = &t.slots[s as usize];
                        if meta.seen.load(Relaxed) == fp {
                            // A slot left lazily under words not of ours stamps
                            // nothing.
                            if top.resid && wd[0] == tag {
                                let id = meta.tex.load(Relaxed);
                                if id != 0 && id != last_use {
                                    crate::vk_tex::note_use(victory_mem::TextureId(id), top.frame);
                                    last_use = id;
                                }
                            }
                            run.mask(lane);
                            tally.unch += 1;
                            continue;
                        }
                        if wd[0] != tag
                            && (meta.kind.load(Relaxed) == 0 || (top.lazy && wd != [0; 3]))
                        {
                            meta.seen.store(fp, Relaxed);
                            run.mask(lane);
                            tally.lazy += 1;
                            continue;
                        }
                    }
                    let class = classify(cx, w, xg, x, wd, s >= rlo && s < rhi);
                    if let Some((texel, ci, under)) = class.taken() {
                        if owned {
                            stage_under(&mut run, lane, under);
                            // The card writes binding 1 from here (a typed view).
                            if texel && !x.tx.get(s) {
                                x.tx.set(s);
                            }
                            // V4: and binding 2 (a texture view).
                            if ci && !x.img.get(s) {
                                w.give_img(s);
                            }
                            tally.gpu += 1;
                            tally.texel += u64::from(texel);
                            tally.img += u64::from(ci);
                            continue;
                        }
                        let meta = &t.slots[s as usize];
                        let k8 = meta.kind.load(std::sync::atomic::Ordering::Acquire);
                        // V4: a texture view is not handed over while a write of
                        // the slot's binding 2 (an IMG op, run after the batch's
                        // translate) or its drop is pending.
                        let busy = ci && x.img_busy(s, |ser| w.done(ser));
                        tally.img_busy += u64::from(busy);
                        if hand && !busy && handable(k8, meta.tex.load(Relaxed), texel_ok) {
                            if k8 & HAS_TITLE != 0 {
                                b.heap.clear_title(s);
                            }
                            let had_texel = k8 & HAS_TEXEL != 0;
                            give(
                                &mut run,
                                lane,
                                s,
                                kind_from(k8).is_some(),
                                had_texel,
                                texel,
                                k,
                            );
                            stage_under(&mut run, lane, under);
                            if ci {
                                w.give_img(s);
                                tally.img += 1;
                            }
                            gpu_word |= 1 << (s & 63);
                            tally.claims += 1;
                            tally.gpu += 1;
                            tally.texel += u64::from(texel);
                            tally.tx_seeds += u64::from(had_texel);
                            continue;
                        }
                        tally.state += 1;
                    } else {
                        match class {
                            Class::Tex => tally.tex += 1,
                            Class::Dict(why) => tally.dict(why),
                            _ => tally.other += 1,
                        }
                        if owned && w.release(s) {
                            take_back(t, x, s);
                            gpu_word &= !(1 << (s & 63));
                            tally.releases += 1;
                        }
                    }
                    run.mask(lane);
                    cpu.push(s, Some((wd, fp)));
                }
                drop(run);
                add(C_STAGE_BYTES, u64::from(take) * 32 + xl::RUN_HDR as u64);
                i += take;
            }
        };
        if let (true, Some(gs)) = (batch_active, static_g) {
            let gs_ptr = std::ptr::from_ref(gs) as usize;
            let snap_seq = snap.seq();
            let (ser, arenas_ok) = HELD_WRITER.with(|h| {
                let mut slot = h.borrow_mut();
                let reuse = slot
                    .as_ref()
                    .is_some_and(|hw| hw.ptr == gs_ptr && hw.uses < lock_batch_pages());
                let (ser, ok) = if !reuse {
                    drop(slot.take());
                    let w = gs.core.writer();
                    let ok = xg.set_arenas(snap_seq, snap, &|s| w.done(s));
                    let ser = w.serial();
                    *slot = Some(HeldWriter {
                        ptr: gs_ptr,
                        writer: w,
                        uses: 1,
                        seq: if ok { snap_seq } else { u64::MAX },
                    });
                    (ser, ok)
                } else {
                    let hw = slot.as_mut().unwrap();
                    hw.uses += 1;
                    let ok = if hw.seq == snap_seq {
                        true
                    } else {
                        let ok = xg.set_arenas(snap_seq, snap, &|s| hw.writer.done(s));
                        if ok {
                            hw.seq = snap_seq;
                        }
                        ok
                    };
                    (hw.writer.serial(), ok)
                };
                add(C_PF_LOCK_NS, timed.since(t_lock));
                if ok {
                    stage_loop(&slot.as_ref().unwrap().writer);
                }
                (ser, ok)
            });
            serial = ser;
            if !arenas_ok {
                release_held_writer();
                for &(ts, _) in &torn {
                    t.slots[ts as usize].seen.store(0, Relaxed);
                }
                return None;
            }
        } else {
            release_held_writer();
            let w = g.core.writer();
            serial = w.serial();
            let ok = xg.set_arenas(snap.seq(), snap, &|s| w.done(s));
            add(C_PF_LOCK_NS, timed.since(t_lock));
            if !ok {
                // The CPU path takes the page whole (those let go of too).
                for &(ts, _) in &torn {
                    t.slots[ts as usize].seen.store(0, Relaxed);
                }
                return None;
            }
            stage_loop(&w);
        }
    }
    // V4: the `on_named` calls the batch's lock held back.
    if img::has_named() {
        release_held_writer();
        img::flush_named();
    }
    // Any the pre-pass let go of but no lane met: the CPU path's, whole.
    for &(ts, _) in torn.get(torn_at..).unwrap_or_default() {
        t.slots[ts as usize].seen.store(0, Relaxed);
    }
    add(C_PF_STAGE_NS, stage_ns);
    add(C_COPY_NS, copy_ns);
    add(C_PREFILTER_NS, timed.since(t_copy).saturating_sub(copy_ns));
    Some(serial)
}

/// V5: `lane`'s staged record becomes that of the image table entry the slot
/// is staged `under` (none: the title's own stays).
#[inline]
pub(super) fn stage_under(run: &mut xl::Run<'_>, lane: u32, under: Option<[u32; 2]>) {
    if let Some([i, generation]) = under {
        let at = lane as usize * 32;
        let r = &mut run.records()[at + 4..at + 12];
        r[..4].copy_from_slice(&i.to_le_bytes());
        r[4..].copy_from_slice(&generation.to_le_bytes());
    }
}

/// Card slots in `slots` go back to the CPU (a page the card cannot take).
pub(super) fn release_all(g: &GpuDesc, x: &XCore, slots: impl Iterator<Item = u32>) {
    release_held_writer();
    let t = table(false);
    let w = g.core.writer();
    for s in slots {
        if w.release(s) {
            x.take_slot(s, w.serial(), |ser| w.done(ser));
            take_back(t, x, s);
            add(C_RELEASES, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec_with(w0: u32, w1: u32, w2: u32) -> [u8; 32] {
        let mut r = [0u8; 32];
        r[0..4].copy_from_slice(&w0.to_le_bytes());
        r[4..8].copy_from_slice(&w1.to_le_bytes());
        r[8..12].copy_from_slice(&w2.to_le_bytes());
        r
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sort_eight_matches_sort_one_across_all_kinds() {
        if !has_avx2() {
            return;
        }
        let tag = crate::descriptor::VIEW_TAG;
        let samples = [
            rec_with(0, 0, 0),                           // foreign (plain)
            rec_with(u32::MAX, u32::MAX, u32::MAX),      // past-end sentinel (not plain)
            rec_with(tag, 1, 0u32 << 30),                // table entry (neither)
            rec_with(tag, 2, 1u32 << 30),                // constant buffer (plain)
            rec_with(tag, 3, 2u32 << 30),                // placed buffer (placed)
            rec_with(tag, 4, 3u32 << 30),                // placed texture (neither)
            rec_with(tag + 1, u32::MAX, u32::MAX),       // foreign with ones (plain)
            rec_with(tag, u32::MAX, (2u32 << 30) | 777), // placed buffer with payload
        ];
        // SAFETY: checked `has_avx2()` above.
        let (p8, b8) = unsafe { sort_eight(&samples) };
        let mut p_ref = 0u8;
        let mut b_ref = 0u8;
        for (i, r) in samples.iter().enumerate() {
            let (p, b) = sort_one(words32(r));
            p_ref |= u8::from(p) << i;
            b_ref |= u8::from(b) << i;
        }
        assert_eq!(p8, p_ref);
        assert_eq!(b8, b_ref);
    }

    #[test]
    fn table_plain_img_bitmap_tracks_set_kind() {
        let t = Table {
            slots: (0..128)
                .map(|_| SlotMeta {
                    seen: AtomicU64::new(0),
                    tex: AtomicU32::new(0),
                    kind: AtomicU8::new(0),
                })
                .collect(),
            plain_img: (0..2).map(|_| AtomicU64::new(0)).collect(),
        };
        assert_eq!(t.plain_img_word(0), 0);
        assert_eq!(t.plain_img_word(64), 0);

        // Plain image kinds: sampled (1) and storage (2) without texel/accel.
        t.set_kind(3, code(NullKind::SampledImage), Relaxed);
        t.set_kind(65, code(NullKind::StorageImage), Relaxed);
        assert_eq!(t.plain_img_word(0), 1u64 << 3);
        assert_eq!(t.plain_img_word(64), 1u64 << 1);

        // Image with HAS_TEXEL or HAS_ACCEL is NOT a plain image.
        t.set_kind(10, code(NullKind::SampledImage) | HAS_TEXEL, Relaxed);
        t.set_kind(70, code(NullKind::StorageImage) | HAS_ACCEL, Relaxed);
        assert_eq!(t.plain_img_word(0), 1u64 << 3);
        assert_eq!(t.plain_img_word(64), 1u64 << 1);

        // Overwriting a plain image slot with a non-image kind clears its bit.
        t.set_kind(3, code(NullKind::Storage) | HAS_STRIDE, Relaxed);
        assert_eq!(t.plain_img_word(0), 0);
        t.set_kind(65, 0, Relaxed);
        assert_eq!(t.plain_img_word(64), 0);
    }
}
