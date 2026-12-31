//! Sampled class C textures refreshed from the card once a frame while in use
//! (`VICTORY_VK_CLASS_C_REFRESH`, on; `=0` off).
//!
//! Run 1824 (diag, `uiglyph`): Scaleform's raster glyph cache (FText's SRV,
//! A8 2048x2048, LINEAR) is a texture in the title's class C memory. The
//! title's CPU rasterizes glyphs into it as text first appears, but a class C
//! source is never re-uploaded on vk: it cannot be guarded (`VirtualProtect`
//! is refused on the BAR mapping) nor write-watched, and the engine's T3.2
//! marks (`VICTORY_VK_CLASS_C_TEX=copy`) follow the title ranges a
//! submission names, which do not include textures read through descriptor
//! heaps. So the image kept the cache as it was at its first upload (frame
//! 3, empty): every glyph drawn from the cache was missing ("Whil  l  di g"),
//! while glyphs taller than the cache's slots (Scaleform draws those as
//! vector shapes) showed. D3D12 reads and hashes a home texture at every
//! refresh (`vram_home::texture`); vk had no equivalent.
//!
//! Here a class C texture that is sampled only (no render, depth or storage
//! use) is registered when it is made. Once a frame, the release hook marks
//! the registered textures in use dirty in full, so the upload re-reads them.
//! In use: a heap slot names it, or a slot write or a list named it in the
//! last [`WINDOW`] frames (the residency policy's lock-free use stamps; all
//! of them when residency is off).
//!
//! **A stamp says "just named", not "in use"** (vk-shadow-angle, 12-24). A
//! texture in a permanent bindless slot is named once, when the slot is
//! written, and sampled from then on. Until
//! `VICTORY_VK_DESC_CPU_WATCH_OPT` the descriptor sync walked the heap pages
//! our own stores had dirtied and stamped every texture named there, so the
//! stamps alone kept such textures fresh by accident; with those walks gone
//! they were never refreshed again and kept what their first upload held.
//! Three of them are depth pyramids (128x72, 7 mips, R32_FLOAT) the title's
//! CPU writes in rotation, one a frame, in the heap's first page (runs 2637:
//! slots 104-119, 2653: 16,000 frames of changes under one stamp). With those
//! stale the title's GPU culling gave most trees' sun shadow draws no groups,
//! at some camera angles and not at others, until something happened to stamp
//! that page. So the audit thread asks the reverse map which
//! registered textures a slot names ([`Textures::class_c_refresh_ask`]), and
//! those stay fresh whatever their stamps say
//! (`VICTORY_VK_CLASS_C_REFRESH_NAMED`, on; `=0`: by the stamps alone).
//!
//! All of them every frame cost 0.7 ms a frame at the House (run 2649, 4K: 49
//! textures, 5 MB), and nearly none ever change (run 2653: 7 of 87 in 20,000
//! frames). So the audit thread also looks at a few lines of each one's bytes
//! ([`Refresh::look`]): one seen to change is refreshed every frame from then
//! on, as is one not looked at yet; the others take turns, each once in
//! [`SLOT_INTERVAL`] frames ([`turns`]). A big one (the glyph cache) is not
//! looked at and always takes turns: drawing text from it stamps it.
//!
//! **The title says when it has written one**: it maps a texture for the CPU
//! and unmaps it again (`ID3D12Resource::Unmap`, [`title_wrote`]). A texture
//! whose bytes it unmapped is refreshed at the next release that uses it,
//! whatever its turn, its [`interval`] or what the looks say. The looks and
//! the turns stay for writes nobody announces.
//!
//! How the upload re-reads one decides how often: a LINEAR texture (the
//! glyph cache) whose bytes lie in a placed BAR arena is copied on the card
//! (`victory_vk::tex`'s class C branch: a `vkCmdCopyBuffer` out of the
//! arena's buffer, `vram::class_c_card_read`), with no CPU read of the BAR,
//! so it is refreshed every [`CARD_INTERVAL`] frame. A tiled one is detiled
//! on the card too now (`VICTORY_VK_CLASS_C_GPU_DETILE`), but a layout the
//! shader does not know is still read from the BAR on the CPU, so a tiled one
//! runs at most once every [`CPU_INTERVAL`] frames per texture
//! (`VICTORY_VK_CLASS_C_REFRESH_INTERVAL=<frames>` overrides that, at least
//! 1). Until 12-13 every texture waited [`CPU_INTERVAL`], the glyph cache
//! too.
//!
//! Run 1831 (`uiglyph-alias47`): the cache's BAR bytes went from all zero
//! (loading screen) to 22k non-zero bytes as world text appeared, and the
//! tooltip drew every glyph.
//!
//! A texture the card writes (a copy into it) holds bytes the BAR does not:
//! it leaves the set for good ([`Refresh::exclude`]).

use std::collections::BTreeMap;
use std::hash::Hasher as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use victory_mem::{Range, TextureId};

use super::{TexCard, TexKey, Textures};

/// A texture named within this many frames is refreshed (the use stamps are
/// stored once per 8-frame epoch: `vk_tex::USE_EPOCH_SHIFT`).
pub(crate) const WINDOW: u32 = 24;

/// Frames between refreshes of one texture when they read the BAR on the CPU.
pub(crate) const CPU_INTERVAL: u32 = 120;

/// Frames between refreshes of one texture the card copies out of the BAR.
pub(crate) const CARD_INTERVAL: u32 = 1;

/// Frames within which a texture in use only because a heap slot names it (its
/// stamp is older than [`WINDOW`]) is refreshed, when its bytes were not seen
/// to change. One read on the CPU: its [`interval`].
pub(crate) const SLOT_INTERVAL: u32 = 120;

/// Textures over this many bytes are not looked at ([`Refresh::look`]).
const LOOK_MAX: u64 = 256 << 10;

/// The most places [`look_at`] reads of one texture, and the bytes of each.
const LOOK_LINES: u64 = 16;
const LOOK_BYTES: u64 = 64;

/// How many of `n` textures have their turn in `frame`: `n` in any `every`
/// frames, spread evenly over them.
fn turns(n: usize, every: u32, frame: u32) -> usize {
    let (n, every) = (n as u64, u64::from(every.max(1)));
    let f = u64::from(frame) % every;
    (n * (f + 1) / every - n * f / every) as usize
}

/// A hash of up to [`LOOK_LINES`] lines spread evenly over `hull`, by `read`
/// (false: not readable now, no answer). A few lines, not all of it: a read
/// of the BAR costs about 1 us a line.
fn look_at(hull: Range, read: &dyn Fn(u64, &mut [u8]) -> bool) -> Option<u64> {
    let len = hull.end - hull.start;
    let lines = (len / LOOK_BYTES).clamp(1, LOOK_LINES);
    let step = (len / lines) & !(LOOK_BYTES - 1);
    let mut hash = std::hash::DefaultHasher::new();
    for i in 0..lines {
        let mut line = [0u8; LOOK_BYTES as usize];
        let line = &mut line[..len.min(LOOK_BYTES) as usize];
        if !read(hull.start + i * step, line) {
            return None;
        }
        hash.write(line);
    }
    Some(hash.finish())
}

/// `VICTORY_VK_CLASS_C_REFRESH` (on; `=0` off). Read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CLASS_C_REFRESH").as_deref() != Ok("0"))
}

/// `VICTORY_VK_CLASS_C_REFRESH_NAMED` (on; `=0` off; flips with
/// `VICTORY_BENCH_AB`): a texture a heap slot names is in use, however old
/// its use stamp. Off: by the stamps alone.
fn named_on() -> bool {
    crate::toggled!("VICTORY_VK_CLASS_C_REFRESH_NAMED", on)
}

/// `VICTORY_VK_CLASS_C_REFRESH_INTERVAL=<frames>` (default [`CPU_INTERVAL`],
/// at least 1): frames between refreshes of a texture read on the CPU. Read
/// once.
pub(crate) fn cpu_interval() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        parse_interval(
            std::env::var("VICTORY_VK_CLASS_C_REFRESH_INTERVAL")
                .ok()
                .as_deref(),
        )
    })
}

/// [`cpu_interval`] of the variable's value.
fn parse_interval(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(CPU_INTERVAL, |n| n.max(1))
}

/// Whether the upload re-reads a texture of `source` on the card: LINEAR
/// (tiling 0) with every non-empty subresource in a placed BAR arena
/// (`in_arena`), when the class C card read is on (`card_read`). The upload
/// then copies it out of the arena's buffer (`victory_vk::tex::bar_copy`);
/// otherwise it reads the BAR on the CPU.
pub(crate) fn on_card(
    source: &victory_vk::tex::Source,
    card_read: bool,
    in_arena: impl Fn(u64, u64) -> bool,
) -> bool {
    card_read
        && source.tiling == 0
        && source
            .subresources
            .iter()
            .filter(|&&(_, len)| len > 0)
            .all(|&(o, len)| in_arena(source.address + o, source.address + o + len))
}

/// Frames between refreshes of a texture read on the card (`card`) or on the
/// CPU (every `cpu_interval` frames).
pub(crate) fn interval(card: bool, cpu_interval: u32) -> u32 {
    if card {
        CARD_INTERVAL
    } else {
        cpu_interval.max(1)
    }
}

/// The title unmapped a texture resource over `at`, having written it
/// (`ID3D12Resource::Unmap`, on the title's thread): the textures made from
/// those bytes are stale. By address, since the title's views go through
/// other resource objects over the same memory.
pub(crate) fn title_wrote(at: Range) {
    super::global().class_c_refresh.wrote(at);
}

/// What the audit thread's looks say of a texture's title bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bytes {
    /// Not looked at yet.
    Unknown,
    /// The same at every look so far (their hash, [`look_at`]).
    Still(u64),
    /// Seen to change: the title keeps writing them.
    Written,
}

/// A registered texture.
struct Entry {
    /// Its source's hull.
    hull: Range,
    /// Frame of its last refresh, + 1 (0: never).
    last: u32,
    /// Read on the card ([`on_card`]).
    card: bool,
    /// A heap slot names it, as far as is known: so until the reverse map
    /// says no ([`Refresh::set_named`]), and again from its next use stamp (a
    /// slot written since that answer).
    named: bool,
    bytes: Bytes,
    /// The title unmapped its bytes since its last refresh ([`title_wrote`]).
    wrote: bool,
}

/// The registered textures and the counters (a field of `Textures`).
#[derive(Default)]
pub(crate) struct Refresh {
    live: Mutex<BTreeMap<TextureId, Entry>>,
    /// Registered textures read on the card.
    card: AtomicUsize,
    /// `live`'s size, read without the lock.
    n: AtomicUsize,
    /// The frame [`Refresh::due`] last ran for, + 1 (0: never).
    ran: AtomicU32,
    /// An entry was marked ([`Refresh::wrote`]) since [`Refresh::due`] last
    /// looked.
    told: AtomicBool,
    /// Entries [`Refresh::wrote`] marked (all time).
    pub(crate) told_marks: AtomicU64,
    pub(crate) marks: AtomicU64,
    pub(crate) bytes: AtomicU64,
    pub(crate) excluded: AtomicU64,
}

/// The hull of a source's non-empty subresources, as a title range.
pub(crate) fn hull(source: &victory_vk::tex::Source) -> Option<Range> {
    let live = || source.subresources.iter().filter(|&&(_, len)| len > 0);
    let start = live().map(|&(o, _)| o).min()?;
    let end = live().map(|&(o, l)| o + l).max()?;
    Some(Range::new(source.address + start, end - start))
}

impl Refresh {
    /// A sampled-only class C texture with its source's hull, read on the
    /// card (`card`, [`on_card`]) or on the CPU.
    pub(crate) fn register(&self, id: TextureId, hull: Range, card: bool) {
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        let entry = Entry {
            hull,
            last: 0,
            card,
            named: true,
            bytes: Bytes::Unknown,
            wrote: false,
        };
        match g.insert(id, entry) {
            Some(old) if old.card => {
                self.card.fetch_sub(1, Relaxed);
            }
            _ => {}
        }
        if card {
            self.card.fetch_add(1, Relaxed);
        }
        self.n.store(g.len(), Relaxed);
    }

    /// Takes `id` out of the set; whether it was in it.
    fn remove(&self, g: &mut BTreeMap<TextureId, Entry>, id: TextureId) -> bool {
        let Some(old) = g.remove(&id) else {
            return false;
        };
        if old.card {
            self.card.fetch_sub(1, Relaxed);
        }
        self.n.store(g.len(), Relaxed);
        true
    }

    /// Out of the set (released, or gone from the table).
    pub(crate) fn forget(&self, id: TextureId) {
        if self.n.load(Relaxed) == 0 {
            return;
        }
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        self.remove(&mut g, id);
    }

    /// The card wrote `id` (a copy into it): its BAR bytes are older than
    /// its image, so it is never refreshed from them again.
    pub(crate) fn exclude(&self, id: TextureId) {
        if self.n.load(Relaxed) == 0 {
            return;
        }
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        if self.remove(&mut g, id) {
            self.excluded.fetch_add(1, Relaxed);
        }
    }

    /// The title wrote its memory `at` and unmapped it: every registered
    /// texture with bytes there is refreshed when next used.
    pub(crate) fn wrote(&self, at: Range) {
        if self.n.load(Relaxed) == 0 {
            return;
        }
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        let mut marked = 0;
        for e in g.values_mut() {
            if e.hull.intersect(&at).is_some() {
                e.wrote = true;
                marked += 1;
            }
        }
        if marked > 0 {
            self.told_marks.fetch_add(marked, Relaxed);
            self.told.store(true, Relaxed);
        }
    }

    /// Whether `id` waits for a refresh the title's Unmap asked for.
    #[cfg(test)]
    pub(crate) fn is_told(&self, id: TextureId) -> bool {
        let g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        g.get(&id).is_some_and(|e| e.wrote)
    }

    /// The registered textures.
    fn ids(&self) -> Vec<TextureId> {
        if self.n.load(Relaxed) == 0 {
            return Vec::new();
        }
        let g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        g.keys().copied().collect()
    }

    /// Whether a heap slot names each of these textures now.
    fn set_named(&self, answers: impl IntoIterator<Item = (TextureId, bool)>) {
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        for (id, named) in answers {
            if let Some(e) = g.get_mut(&id) {
                e.named = named;
            }
        }
    }

    /// Looks at the bytes of the slot-named textures the card reads, those not
    /// known to be written yet, through `read` (title address, destination;
    /// false: not readable now). Not under the lock: the release hook takes it.
    fn look(&self, read: &dyn Fn(u64, &mut [u8]) -> bool) {
        let ask: Vec<(TextureId, Range)> = {
            let g = self.live.lock().unwrap_or_else(|e| e.into_inner());
            g.iter()
                .filter(|(_, e)| e.card && e.named && e.bytes != Bytes::Written)
                .map(|(id, e)| (*id, e.hull))
                .collect()
        };
        for (id, hull) in ask {
            let big = hull.end - hull.start > LOOK_MAX;
            let Some(now) = (if big { Some(0) } else { look_at(hull, read) }) else {
                continue;
            };
            let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
            // Not one registered again under the same id since.
            if let Some(e) = g.get_mut(&id).filter(|e| e.hull == hull) {
                e.bytes = match e.bytes {
                    Bytes::Unknown => Bytes::Still(now),
                    Bytes::Still(was) if was == now => Bytes::Still(now),
                    _ => Bytes::Written,
                };
            }
        }
    }

    /// Once per `frame` (the first call in it): the registered textures to
    /// re-upload in full. Later calls return only those in use that the title
    /// has said it wrote since ([`Refresh::wrote`]). `last_uses` gives each
    /// id's last use frame (`None` for the whole answer: residency off, all
    /// count as used). Those used lately, and those a heap slot names
    /// (`Entry::named`) that the title keeps writing (or may: not looked at
    /// yet), unless refreshed less than their [`interval`] ago (one read on
    /// the CPU: `cpu_interval` frames); then the [`turns`] of the others a
    /// slot names, the longest waiting first. One the title said it wrote is
    /// due as soon as it is in use, and keeps its mark until then.
    pub(crate) fn due(
        &self,
        frame: u32,
        cpu_interval: u32,
        last_uses: impl FnOnce(&[TextureId]) -> Option<Vec<Option<u32>>>,
    ) -> Vec<(TextureId, Range)> {
        if self.n.load(Relaxed) == 0 {
            return Vec::new();
        }
        let tag = frame.wrapping_add(1);
        let first = self.ran.swap(tag, Relaxed) != tag;
        let told = self.told.swap(false, Relaxed);
        if !first && !told {
            return Vec::new();
        }
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        let ids: Vec<TextureId> = g
            .iter()
            .filter(|(_, e)| first || e.wrote)
            .map(|(&id, _)| id)
            .collect();
        let uses = last_uses(&ids);
        let by_slot = named_on();
        let mut out = Vec::new();
        // Those that take turns, `(frames since the last refresh, id)`: read
        // on the CPU, on the card.
        let mut waiting: [Vec<(u32, TextureId)>; 2] = Default::default();
        for (k, id) in ids.iter().enumerate() {
            let stamped = match &uses {
                None => true,
                Some(u) => u
                    .get(k)
                    .copied()
                    .flatten()
                    .is_some_and(|l| frame.wrapping_sub(l) <= WINDOW),
            };
            let Some(e) = g.get_mut(id) else { continue };
            // A slot may have been written since the last answer.
            e.named |= stamped;
            if !stamped && !(by_slot && e.named) {
                continue;
            }
            let age = match e.last {
                0 => u32::MAX,
                l => frame.wrapping_sub(l - 1),
            };
            if std::mem::take(&mut e.wrote) {
                e.last = tag;
                out.push((*id, e.hull));
            } else if !stamped && (!e.card || matches!(e.bytes, Bytes::Still(_))) {
                waiting[usize::from(e.card)].push((age, *id));
            } else if age >= interval(e.card, cpu_interval) {
                e.last = tag;
                out.push((*id, e.hull));
            }
        }
        for (every, mut w) in [cpu_interval, SLOT_INTERVAL].into_iter().zip(waiting) {
            let take = turns(w.len(), every, frame);
            w.sort_unstable_by_key(|&(age, id)| (std::cmp::Reverse(age), id));
            for (_, id) in w.into_iter().take(take) {
                if let Some(e) = g.get_mut(&id) {
                    e.last = tag;
                    out.push((id, e.hull));
                }
            }
        }
        let bytes: u64 = out.iter().map(|(_, h)| h.end - h.start).sum();
        self.bytes.fetch_add(bytes, Relaxed);
        self.marks.fetch_add(out.len() as u64, Relaxed);
        out
    }

    /// `(registered now, refreshes, bytes, excluded)`.
    pub(crate) fn counts(&self) -> (usize, u64, u64, u64) {
        (
            self.n.load(Relaxed),
            self.marks.load(Relaxed),
            self.bytes.load(Relaxed),
            self.excluded.load(Relaxed),
        )
    }

    /// Registered textures seen to be written by the title.
    pub(crate) fn written_now(&self) -> usize {
        let g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        g.values().filter(|e| e.bytes == Bytes::Written).count()
    }

    /// Registered textures read on the card now.
    pub(crate) fn on_card_now(&self) -> usize {
        self.card.load(Relaxed)
    }
}

impl Textures {
    /// Asks the card which registered textures a heap slot names, and looks at
    /// their bytes, for the release hook's [`Refresh::due`]. On the audit
    /// thread, between passes (every 50-250 ms): the hook runs under the
    /// submitter's lock, takes no lock of the reverse map for this and reads
    /// no BAR. A card that does not know leaves the entries as they were, and
    /// a thread that never asks leaves them named and not looked at:
    /// refreshed every frame, never stale.
    pub(super) fn class_c_refresh_ask(&self, card: &dyn TexCard) {
        let (ids, keys): (Vec<TextureId>, Vec<(TexKey, u64)>) = self
            .class_c_refresh
            .ids()
            .into_iter()
            .filter_map(|id| self.by_id(id).map(|t| (id, (t.key(), t.id()))))
            .unzip();
        if ids.is_empty() {
            return;
        }
        let slots = card.slots_naming(&keys);
        if slots.len() == ids.len() {
            self.class_c_refresh
                .set_named(ids.into_iter().zip(slots.into_iter().map(|n| n != 0)));
        }
        self.class_c_refresh
            .look(&|at, line| card.read_title(at, line));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(start: u64, len: u64) -> Range {
        Range::new(start, len)
    }

    #[test]
    fn class_c_refresh_marks_used_textures_once_a_frame() {
        let f = Refresh::default();
        assert!(f.due(10, 1, |_| None).is_empty(), "nothing registered");
        f.register(TextureId(5), r(0x1000, 0x400), false);
        f.register(TextureId(7), r(0x8000, 0x100), false);
        let unnamed = || f.set_named([(TextureId(5), false), (TextureId(7), false)]);
        // Residency off: all of them, once in frame 10.
        assert_eq!(
            f.due(10, 1, |_| None),
            vec![
                (TextureId(5), r(0x1000, 0x400)),
                (TextureId(7), r(0x8000, 0x100))
            ]
        );
        assert!(f.due(10, 1, |_| None).is_empty(), "once a frame");
        // Frame 11, no slot naming either: only the one used within the window.
        unnamed();
        let got = f.due(11, 1, |ids| {
            assert_eq!(ids, &[TextureId(5), TextureId(7)]);
            Some(vec![
                Some(11u32.wrapping_sub(WINDOW + 1)),
                Some(11u32.wrapping_sub(WINDOW + 2)),
            ])
        });
        assert!(got.is_empty(), "both used too long ago");
        let got = f.due(12, 1, |_| Some(vec![None, Some(8)]));
        assert_eq!(got, vec![(TextureId(7), r(0x8000, 0x100))]);
        let (n, marks, bytes, _) = f.counts();
        assert_eq!((n, marks, bytes), (2, 3, 0x400 + 0x100 + 0x100));
    }

    /// vk-shadow-angle: a texture in a permanent bindless slot is named once
    /// and sampled from then on. Its stamp ages out; it is refreshed for as
    /// long as a slot names it (every frame: no look at its bytes yet).
    #[test]
    fn class_c_refresh_keeps_a_slot_named_texture_whatever_its_stamp() {
        let f = Refresh::default();
        let (bindless, gone) = (TextureId(5), TextureId(7));
        f.register(bindless, r(0x1000, 0x400), true);
        f.register(gone, r(0x8000, 0x100), true);
        let ids =
            |v: Vec<(TextureId, Range)>| v.into_iter().map(|(id, _)| id.0).collect::<Vec<_>>();
        let old = |_: &[TextureId]| Some(vec![Some(1), None]);
        // Not asked yet: both count as named (fresh rather than stale).
        assert_eq!(ids(f.due(1000, 1, old)), [5, 7]);
        // The reverse map answers: a slot names one of them.
        f.set_named([(bindless, true), (gone, false), (TextureId(9), true)]);
        for frame in 1001..1100 {
            assert_eq!(ids(f.due(frame, 1, old)), [5], "frame {frame}");
        }
        // The other one's slot is written (a stamp): refreshed at once, and
        // past the stamp's window until the next answer.
        let frame = 1100 + WINDOW;
        assert_eq!(
            ids(f.due(frame, 1, |_| Some(vec![Some(1), Some(1100)]))),
            [5, 7]
        );
        assert_eq!(
            ids(f.due(frame + 1, 1, |_| Some(vec![Some(1), Some(1100)]))),
            [5, 7]
        );
        f.set_named([(bindless, false), (gone, true)]);
        assert_eq!(ids(f.due(frame + 2, 1, old)), [7]);
    }

    /// The title's bytes as the looks read them: `f` of the address.
    fn title(f: impl Fn(u64) -> u8) -> impl Fn(u64, &mut [u8]) -> bool {
        move |at, line| {
            for (i, b) in line.iter_mut().enumerate() {
                *b = f(at + i as u64);
            }
            true
        }
    }

    /// Run 2653: of the slot-named textures with an old stamp, the ones the
    /// title keeps writing are refreshed every frame, the others in turns.
    #[test]
    fn class_c_refresh_written_every_frame_still_in_turns() {
        let f = Refresh::default();
        let (depth, table, glyphs, tiled) =
            (TextureId(1), TextureId(2), TextureId(3), TextureId(4));
        f.register(depth, r(0x1_0000, 55_552), true);
        f.register(table, r(0x3_0000, 256), true);
        f.register(glyphs, r(0x10_0000, 4 << 20), true);
        f.register(tiled, r(0x90_0000, 4096), false);
        let old = |ids: &[TextureId]| Some(vec![Some(1); ids.len()]);
        let count = |from: u32, id: TextureId| {
            (from..from + SLOT_INTERVAL)
                .flat_map(|frame| f.due(frame, CPU_INTERVAL, old))
                .filter(|&(got, _)| got == id)
                .count() as u32
        };
        let first = f.due(1000, CPU_INTERVAL, old);
        assert!(first.len() >= 3, "not looked at: fresh rather than stale");
        // Not readable: still not known (the big one is never read: turns).
        f.look(&|_, _| false);
        let got: Vec<TextureId> = (f.due(1001, CPU_INTERVAL, old).into_iter())
            .map(|(id, _)| id)
            .collect();
        assert_eq!(got, [depth, table]);
        // The first look: nothing seen to change yet. The big one is not read.
        let within = |at: u64| assert!(at < 0x4_0000, "{at:#x} read");
        f.look(&title(|at| {
            within(at);
            7
        }));
        for (id, from) in [(depth, 1200), (table, 1320), (glyphs, 1440), (tiled, 1560)] {
            assert_eq!(count(from, id), 1, "{id:?}: once a round");
        }
        assert_eq!(f.written_now(), 0);
        // The next: one of them changed, in one of its lines.
        f.look(&title(|at| {
            within(at);
            if (0x1_8000..0x1_9000).contains(&at) {
                8
            } else {
                7
            }
        }));
        assert_eq!(f.written_now(), 1);
        assert_eq!(count(1680, depth), SLOT_INTERVAL, "every frame");
        assert_eq!(count(1800, table), 1);
        // No change since, and no longer looked at: it stays written.
        f.look(&title(|at| {
            assert!(at >= 0x3_0000, "{at:#x} read");
            7
        }));
        assert_eq!(count(1920, depth), SLOT_INTERVAL);
        // Until no slot names it.
        f.set_named([(depth, false)]);
        assert_eq!(count(2040, depth), 0);
    }

    /// What the title unmapped is due at the next release that uses it: also
    /// in a frame whose turns were given out, for one that takes turns, for one
    /// too big to be looked at and for one read on the CPU. Once.
    #[test]
    fn class_c_refresh_takes_what_the_title_unmapped_at_once() {
        let f = Refresh::default();
        let (still, big, tiled, other) = (TextureId(1), TextureId(2), TextureId(3), TextureId(4));
        f.register(still, r(0x1_0000, 0x1000), true);
        f.register(big, r(0x10_0000, 4 << 20), true);
        f.register(tiled, r(0x90_0000, 0x1000), false);
        f.register(other, r(0xa0_0000, 0x1000), true);
        f.look(&title(|_| 7));
        let old = |ids: &[TextureId]| Some(vec![Some(1); ids.len()]);
        let ids = |v: Vec<(TextureId, Range)>| v.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
        // Everything has had a refresh, so a turn now is one of the round's.
        for frame in 1000..1000 + SLOT_INTERVAL {
            f.due(frame, CPU_INTERVAL, old);
        }
        let mut taken = [0; 5];
        for frame in 1120..1120 + SLOT_INTERVAL {
            assert!(f.due(frame, CPU_INTERVAL, old).len() <= 2);
            // The title writes after the frame's first release: the first
            // byte, the last one, all of it and past both ends.
            f.wrote(r(0x1_0000, 1));
            f.wrote(r(0x10_0000 + (4 << 20) - 1, 64));
            f.wrote(r(0x8f_0000, 0x2_0000));
            // Memory beside them.
            f.wrote(r(0x1_1000, 0x1000));
            for id in ids(f.due(frame, CPU_INTERVAL, old)) {
                taken[id.0 as usize] += 1;
            }
            assert!(f.due(frame, CPU_INTERVAL, old).is_empty(), "taken once");
        }
        assert_eq!(taken, [0, SLOT_INTERVAL, SLOT_INTERVAL, SLOT_INTERVAL, 0]);

        // Written while no slot names it: due once one does.
        f.set_named([(still, false)]);
        f.wrote(r(0x1_0000, 0x1000));
        assert!(!ids(f.due(2000, CPU_INTERVAL, old)).contains(&still));
        assert!(f.is_told(still));
        f.set_named([(still, true)]);
        assert!(ids(f.due(2001, CPU_INTERVAL, old)).contains(&still));
        assert!(!f.is_told(still));
        // One the card wrote is out of the set: its bytes are not title bytes.
        f.exclude(still);
        f.wrote(r(0x1_0000, 0x1000));
        assert!(!ids(f.due(2002, CPU_INTERVAL, old)).contains(&still));
    }

    /// A look reads lines over the whole texture and no byte past it.
    #[test]
    fn class_c_refresh_looks_stay_inside_the_texture() {
        for len in [1u64, 64, 100, 256, 512, 1024, 4096, 55_552, LOOK_MAX] {
            let seen = std::cell::RefCell::new(Vec::new());
            let hash = look_at(r(0x1000, len), &|at, line| {
                seen.borrow_mut().push((at, at + line.len() as u64));
                true
            });
            assert!(hash.is_some());
            let seen = seen.into_inner();
            assert!(seen.iter().all(|&(a, b)| a >= 0x1000 && b <= 0x1000 + len));
            assert!(seen.windows(2).all(|w| w[0].1 <= w[1].0), "{len}: apart");
            assert_eq!(seen.len() as u64, (len / 64).clamp(1, LOOK_LINES));
        }
        assert_eq!(look_at(r(0, 64), &|_, _| false), None);
    }

    /// Every one has its turn once a round, no more than its share in one
    /// frame; those read on the CPU over `cpu_interval` frames.
    #[test]
    fn class_c_refresh_turns_are_even() {
        for (n, every) in [(0, 120), (1, 120), (49, 120), (300, 120), (5, 1), (7, 0)] {
            let took: Vec<usize> = (960..960 + every.max(1))
                .map(|f| turns(n, every, f))
                .collect();
            assert_eq!(took.iter().sum::<usize>(), n, "{n} over {every}");
            let most = n.div_ceil(every.max(1) as usize);
            assert!(took.iter().all(|&k| k <= most), "{n} over {every}");
        }
        let f = Refresh::default();
        for id in 0..81 {
            f.register(TextureId(id), r(u64::from(id) * 64, 64), id < 49);
        }
        f.look(&title(|_| 0));
        let old = |ids: &[TextureId]| Some(vec![None; ids.len()]);
        let mut last: BTreeMap<TextureId, u32> = BTreeMap::new();
        for frame in 960..960 + 4 * SLOT_INTERVAL {
            let got = f.due(frame, 40, old);
            assert!(got.len() <= 2, "frame {frame}: {}", got.len());
            for (id, _) in got {
                let every = if id.0 < 49 { SLOT_INTERVAL } else { 40 };
                if let Some(l) = last.insert(id, frame) {
                    assert!((every - 1..=every + 1).contains(&(frame - l)), "{id:?}");
                }
            }
        }
        assert_eq!(last.len(), 81, "every one had its turn");
    }

    #[test]
    fn class_c_refresh_waits_its_interval_and_wraps() {
        let f = Refresh::default();
        f.register(TextureId(1), r(0, 64), false);
        assert_eq!(f.due(u32::MAX - 1, 4, |_| None).len(), 1);
        assert!(f.due(u32::MAX, 4, |_| None).is_empty());
        assert!(
            f.due(1, 4, |_| None).is_empty(),
            "3 frames on, across the wrap"
        );
        assert_eq!(f.due(2, 4, |_| None).len(), 1, "4 frames on");
        // Used across the wrap, within the window.
        assert_eq!(f.due(9, 1, |_| Some(vec![Some(u32::MAX - 2)])).len(), 1);
    }

    #[test]
    fn class_c_refresh_drops_excluded_and_forgotten_textures() {
        let f = Refresh::default();
        f.register(TextureId(1), r(0, 64), false);
        f.register(TextureId(2), r(64, 64), false);
        f.register(TextureId(3), r(128, 64), false);
        f.exclude(TextureId(2));
        f.exclude(TextureId(9));
        f.forget(TextureId(3));
        assert_eq!(f.due(1, 1, |_| None), vec![(TextureId(1), r(0, 64))]);
        let (n, _, _, excluded) = f.counts();
        assert_eq!((n, excluded), (1, 1));
    }

    #[test]
    fn class_c_refresh_hull_skips_empty_subresources() {
        let s = victory_vk::tex::Source {
            address: 0x10_0000,
            tiling: 0,
            subresources: vec![(0x100, 0x200), (0, 0), (0x400, 0x40)],
            source_bda: None,
        };
        assert_eq!(hull(&s), Some(r(0x10_0100, 0x340)));
        let empty = victory_vk::tex::Source {
            address: 0,
            tiling: 0,
            subresources: vec![(0, 0)],
            source_bda: None,
        };
        assert_eq!(hull(&empty), None);
    }

    // 12-13: a texture the card copies out of the BAR (LINEAR, in a placed arena) is refreshed
    // every frame it is used; one read on the CPU (tiled) every `CPU_INTERVAL` frames (or the
    // `VICTORY_VK_CLASS_C_REFRESH_INTERVAL` override, at least 1).
    #[test]
    fn class_c_refresh_card_reads_every_frame_cpu_reads_every_cpu_interval() {
        assert_eq!(interval(true, CPU_INTERVAL), 1);
        assert_eq!(interval(true, 7), CARD_INTERVAL);
        assert_eq!(interval(false, CPU_INTERVAL), 120);
        assert_eq!(interval(false, 0), 1, "at least 1");
        let f = Refresh::default();
        f.register(TextureId(1), r(0, 64), true);
        f.register(TextureId(2), r(64, 64), false);
        assert_eq!(f.on_card_now(), 1);
        let ids =
            |v: Vec<(TextureId, Range)>| v.into_iter().map(|(id, _)| id.0).collect::<Vec<_>>();
        assert_eq!(
            ids(f.due(100, CPU_INTERVAL, |_| None)),
            [1, 2],
            "both at first"
        );
        for frame in 101..220 {
            assert_eq!(
                ids(f.due(frame, CPU_INTERVAL, |_| None)),
                [1],
                "frame {frame}: the card one only"
            );
        }
        assert_eq!(
            ids(f.due(220, CPU_INTERVAL, |_| None)),
            [1, 2],
            "the CPU one again 120 frames on"
        );
        // Re-registered as a CPU one; then gone.
        f.register(TextureId(1), r(0, 64), false);
        assert_eq!(f.on_card_now(), 0);
        f.register(TextureId(1), r(0, 64), true);
        f.exclude(TextureId(1));
        assert_eq!(f.on_card_now(), 0);
        assert_eq!(f.counts().0, 1);
    }

    #[test]
    fn class_c_refresh_interval_override_parses_and_clamps() {
        assert_eq!(parse_interval(None), CPU_INTERVAL);
        assert_eq!(parse_interval(Some("1")), 1);
        assert_eq!(parse_interval(Some(" 30 ")), 30);
        assert_eq!(parse_interval(Some("0")), 1, "at least 1");
        assert_eq!(parse_interval(Some("x")), CPU_INTERVAL);
        if std::env::var_os("VICTORY_VK_CLASS_C_REFRESH_INTERVAL").is_none() {
            assert_eq!(cpu_interval(), CPU_INTERVAL);
        }
    }

    #[test]
    fn class_c_refresh_on_card_is_linear_in_an_arena_with_the_card_read() {
        let s = |tiling| victory_vk::tex::Source {
            address: 0x10_0000,
            tiling,
            subresources: vec![(0x100, 0x200), (0, 0), (0x400, 0x40)],
            source_bda: None,
        };
        let arena = |start: u64, end: u64| start >= 0x10_0000 && end <= 0x10_0440;
        assert!(on_card(&s(0), true, arena));
        assert!(!on_card(&s(0), false, arena), "card read off");
        assert!(!on_card(&s(14), true, arena), "tiled: detiled on the CPU");
        let small = |start: u64, end: u64| start >= 0x10_0000 && end <= 0x10_0400;
        assert!(
            !on_card(&s(0), true, small),
            "a subresource out of the arena"
        );
    }
}
