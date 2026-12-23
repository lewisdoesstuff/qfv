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
    k & (HAS_TEXEL | HAS_ACCEL) == 0 && matches!(k & 0x07, 1 | 2)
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
    top: Option<Top>,
) -> Vec<(u32, [u32; 3])> {
    let b = cx.b;
    let t = table(false);
    let mut cand: Vec<(u32, [u32; 3])> = Vec::new();
    let end = (n as usize).min(t.slots.len().saturating_sub(first as usize));
    // One pass over the kind bytes (consecutive), the records read only for
    // the rare plain image slots. V4 part 3: the card's slots skipped a
    // 64-slot word of the ownership bits at a time (a page of card slots
    // reads no kind byte).
    let mut k = 0usize;
    while k < end {
        let s = first + k as u32;
        let word = x.gpu.word(s);
        let in_word = (64 - (s & 63) as usize).min(end - k);
        let mask = if in_word == 64 {
            u64::MAX
        } else {
            ((1u64 << in_word) - 1) << (s & 63)
        };
        if word & mask == mask {
            k += in_word;
            continue;
        }
        for j in 0..in_word {
            let (kk, s) = ((k + j) as u32, s + j as u32);
            if word >> (s & 63) & 1 != 0 {
                continue;
            }
            let meta = &t.slots[s as usize];
            if !image_plain(meta.kind.load(Relaxed)) {
                continue;
            }
            let Some(r) = rec(kk) else { continue };
            let wd = words32(&r);
            if wd[0] != crate::descriptor::VIEW_TAG
                || x.gpu.get(s)
                || (top.is_some() && meta.seen.load(Relaxed) == fingerprint(wd))
            {
                continue;
            }
            cand.push((s, wd));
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
        m.kind.store(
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
    let cx = Cx {
        b,
        snap,
        v5: img::v5_on(xg),
        frame: crate::frame::current() as u32,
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
        let_images_go(
            cx,
            g,
            xg,
            x,
            first,
            n.min(slots.saturating_sub(first)),
            rec,
            top,
        )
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
            let mut words = [[0u32; 3]; GROUP_SLOTS as usize];
            // Lanes carrying the CPU's writes from an earlier run of the
            // batch: their bytes stay unless the slot is handed over.
            let lit: [u32; 4] = std::array::from_fn(|w| run.lit_word(w));
            let is_lit = |lane: u32| lit[(lane >> 5) as usize] >> (lane & 31) & 1 != 0;
            // V4 part 3: no lane carries the CPU's writes and the records are
            // one run of bytes: one copy (a page: 4 KiB).
            let src = bulk
                .filter(|_| lit == [0; 4])
                .and_then(|b| b.get(i as usize * 32..(i + take) as usize * 32));
            if let Some(src) = src {
                let r = run.records();
                r[lane0 as usize * 32..(lane0 + take) as usize * 32].copy_from_slice(src);
                for k in 0..take as usize {
                    let at = k * 32;
                    words[lane0 as usize + k] = [
                        u32::from_le_bytes(src[at..at + 4].try_into().unwrap()),
                        u32::from_le_bytes(src[at + 4..at + 8].try_into().unwrap()),
                        u32::from_le_bytes(src[at + 8..at + 12].try_into().unwrap()),
                    ];
                }
            } else {
                let r = run.records();
                for k in 0..take {
                    let lane = lane0 + k;
                    let at = lane as usize * 32;
                    match rec(i + k) {
                        Some(bytes) => {
                            if !is_lit(lane) {
                                r[at..at + 32].copy_from_slice(&bytes);
                            }
                            words[lane as usize] = [
                                u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                                u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                                u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                            ];
                        }
                        None => {
                            if !is_lit(lane) {
                                r[at..at + 32].fill(0);
                            }
                            words[lane as usize] = [u32::MAX; 3];
                        }
                    }
                }
            }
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
            let plain = plain_lanes(x, &words, lane0, take);
            let mut todo = lane_mask(lane0, take);
            for (half, todo) in todo.iter_mut().enumerate() {
                let done = *todo & plain[half] & x.gpu.word(group + half as u32 * 64);
                tally.gpu += u64::from(done.count_ones());
                *todo &= !done;
            }
            while todo != [0, 0] {
                let half = usize::from(todo[0] == 0);
                let lane = half as u32 * 64 + todo[half].trailing_zeros();
                todo[half] &= todo[half] - 1;
                let k = lane - lane0;
                let s = slot + k;
                let wd = words[lane as usize];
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
                            classify(cx, &w, xg, x, wd, s >= rlo && s < rhi).taken()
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
                    if wd[0] != tag && (meta.kind.load(Relaxed) == 0 || (top.lazy && wd != [0; 3]))
                    {
                        meta.seen.store(fp, Relaxed);
                        run.mask(lane);
                        tally.lazy += 1;
                        continue;
                    }
                }
                let class = classify(cx, &w, xg, x, wd, s >= rlo && s < rhi);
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
    }
    // V4: the `on_named` calls the batch's lock held back.
    img::flush_named();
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
fn stage_under(run: &mut xl::Run<'_>, lane: u32, under: Option<[u32; 2]>) {
    if let Some([i, generation]) = under {
        let at = lane as usize * 32;
        let r = &mut run.records()[at + 4..at + 12];
        r[..4].copy_from_slice(&i.to_le_bytes());
        r[4..].copy_from_slice(&generation.to_le_bytes());
    }
}

/// Card slots in `slots` go back to the CPU (a page the card cannot take).
pub(super) fn release_all(g: &GpuDesc, x: &XCore, slots: impl Iterator<Item = u32>) {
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
