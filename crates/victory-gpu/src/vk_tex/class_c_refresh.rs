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
//! The title's GPU culling of trees depends on some in the heap's first page
//! (run 2637: slots 104-119): it gave most trees' sun shadow draws no groups,
//! at some camera angles and not at others, until something happened to stamp
//! that page. So the audit thread asks the reverse map which
//! registered textures a slot names ([`Textures::class_c_refresh_ask`]), and
//! those are refreshed whatever their stamps say
//! (`VICTORY_VK_CLASS_C_REFRESH_NAMED`, on; `=0`: by the stamps alone).
//!
//! How the upload re-reads one decides how often: a LINEAR texture (the
//! glyph cache) whose bytes lie in a placed BAR arena is copied on the card
//! (`victory_vk::tex`'s class C branch: a `vkCmdCopyBuffer` out of the
//! arena's buffer, `vram::class_c_card_read`), with no CPU read of the BAR,
//! so it is refreshed every [`CARD_INTERVAL`] frame. A tiled one is read
//! from the BAR on the CPU and detiled there (the GPU detile,
//! `VICTORY_VK_GPU_DETILE`, is gone since 5568bde78), so it runs at most once
//! every [`CPU_INTERVAL`] frames per texture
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
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use victory_mem::{Range, TextureId};

use super::{TexCard, TexKey, Textures};

/// A texture named within this many frames is refreshed (the use stamps are
/// stored once per 8-frame epoch: `vk_tex::USE_EPOCH_SHIFT`).
pub(crate) const WINDOW: u32 = 24;

/// Frames between refreshes of one texture when they read the BAR on the CPU.
pub(crate) const CPU_INTERVAL: u32 = 120;

/// Frames between refreshes of one texture the card copies out of the BAR.
pub(crate) const CARD_INTERVAL: u32 = 1;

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
    pub(crate) marks: AtomicU64,
    pub(crate) bytes: AtomicU64,
    pub(crate) excluded: AtomicU64,
    pub(crate) registered: AtomicU64,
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
        };
        match g.insert(id, entry) {
            None => {
                self.registered.fetch_add(1, Relaxed);
            }
            Some(old) if old.card => {
                self.card.fetch_sub(1, Relaxed);
            }
            Some(_) => {}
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

    /// Once per `frame` (the first call in it; later calls return nothing):
    /// the registered textures to re-upload in full: those a heap slot names
    /// (`Entry::named`) and those used lately. `last_uses` gives each id's
    /// last use frame (`None` for the whole answer: residency off, all count
    /// as used); a texture refreshed less than its [`interval`] ago (one read
    /// on the CPU: `cpu_interval` frames) waits.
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
        if self.ran.swap(tag, Relaxed) == tag {
            return Vec::new();
        }
        let mut g = self.live.lock().unwrap_or_else(|e| e.into_inner());
        let ids: Vec<TextureId> = g.keys().copied().collect();
        let uses = last_uses(&ids);
        let by_slot = named_on();
        let mut out = Vec::new();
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
            if e.last != 0 && frame.wrapping_sub(e.last - 1) < interval(e.card, cpu_interval) {
                continue;
            }
            e.last = tag;
            self.bytes.fetch_add(e.hull.end - e.hull.start, Relaxed);
            out.push((*id, e.hull));
        }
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

    /// Registered textures read on the card now.
    pub(crate) fn on_card_now(&self) -> usize {
        self.card.load(Relaxed)
    }
}

impl Textures {
    /// Asks the card which registered textures a heap slot names, for the
    /// release hook's [`Refresh::due`]. On the audit thread, between passes
    /// (every 50-250 ms): the hook runs under the submitter's lock and takes
    /// no lock of the reverse map for this. A card that does not know leaves
    /// the entries as they were, and a thread that never asks leaves them
    /// named: refreshed, never stale.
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
    /// long as a slot names it.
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
        };
        assert_eq!(hull(&s), Some(r(0x10_0100, 0x340)));
        let empty = victory_vk::tex::Source {
            address: 0,
            tiling: 0,
            subresources: vec![(0, 0)],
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
