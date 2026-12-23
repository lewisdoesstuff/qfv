//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; `1` or unset (the default since base30) for
//! the four water formats found by the upstream trace; `0` for none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Told of each texture that has landed whole, before anybody reads it: its
/// title address and its bytes in the title's layout.
static ON_LANDED: OnceLock<fn(usize, &[u8])> = OnceLock::new();

/// Sets the one listener of landings (victory-loader's wave heights). Before
/// the title runs.
pub fn on_landed(listener: fn(usize, &[u8])) {
    let _ = ON_LANDED.set(listener);
}

/// The texture at `at`, `len` bytes, landed from `tiled` in these `runs`.
#[cfg_attr(not(feature = "vk"), allow(dead_code))]
pub(crate) fn landed(at: u64, len: u64, tiled: &[u8], runs: &[(usize, usize)]) {
    if let Some(listener) = ON_LANDED.get()
        && let Some(bytes) = tiled.get(..len as usize)
        && runs == [(0, bytes.len())]
    {
        listener(at as usize, bytes);
    }
}

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let kinds = parse_kinds(std::env::var("VICTORY_TEXTURE_BACK").ok().as_deref(), !cfg!(test));
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// `VICTORY_TEXTURE_BACK`'s value (`None`: unset) as kinds: `1`, or unset
/// when `default_on`, the water's four; `0` none; else the list
/// (`<width>x<height>f<format>`, comma-separated; malformed entries dropped).
fn parse_kinds(spec: Option<&str>, default_on: bool) -> Vec<(u64, u32, u32)> {
    const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
    let list = match spec {
        Some("1") => DEFAULT,
        None if default_on => DEFAULT,
        Some("0") | None => "",
        Some(spec) => spec,
    };
    list.split(',')
        .filter_map(|k| {
            let (size, format) = k.trim().split_once('f')?;
            let (w, h) = size.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// Tests: the kinds this thread sees in place of [`kinds`] (`None`: those).
    static TEST_KINDS: std::cell::RefCell<Option<Vec<(u64, u32, u32)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Tests: this thread sees `kinds` as the kinds copied back (`None`: the
/// process's again).
#[cfg(test)]
pub(crate) fn set_test_kinds(kinds: Option<Vec<(u64, u32, u32)>>) {
    TEST_KINDS.with(|k| *k.borrow_mut() = kinds);
}

/// [`kinds`], or this test thread's.
fn with_kinds<R>(f: impl FnOnce(&[(u64, u32, u32)]) -> R) -> R {
    #[cfg(test)]
    {
        let mine = TEST_KINDS.with(|k| k.borrow().clone());
        if let Some(k) = mine {
            return f(&k);
        }
    }
    f(kinds())
}

/// Whether any kind is copied back (`VICTORY_TEXTURE_BACK` not `0`). The
/// first call logs the kinds. No D3D12 types: the Vulkan path
/// (`crate::vk_texback`) asks it too.
pub(crate) fn any() -> bool {
    with_kinds(|k| !k.is_empty())
}

/// Whether a 2-D single-sample title texture of `(width, height, format)`
/// (the title's own description, as `resource::texture_kind` gives it) is of
/// a kind copied back.
pub(crate) fn kind_wanted(kind: (u64, u32, u32)) -> bool {
    with_kinds(|k| k.contains(&kind))
}

/// [`kind_wanted`] from a title description's fields: only a 2-D (dimension
/// 3) texture of one sample is copied back.
pub(crate) fn desc_wanted(
    dimension: u32,
    samples: u32,
    width: u64,
    height: u32,
    format: u32,
) -> bool {
    const TEXTURE_2D: u32 = 3;
    dimension == TEXTURE_2D && samples <= 1 && kind_wanted((width, height, format))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
pub(crate) struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

/// The tickets not landed yet. Held for a look only: a recording's close makes
/// tickets on the title's recording threads, which waited here 2 ms at a time
/// for the landing under way while a landing held it (12-23, a kernel trace of
/// the house: 0.5 ms a frame over the recorders).
static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
/// Held while landings write title memory ([`while_valid_each`]), and taken by
/// an [`invalidate`] that found tickets of its memory, after it marked them.
static LANDING: Mutex<()> = Mutex::new(());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket {
        owner,
        at,
        end,
        valid: AtomicBool::new(true),
    });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    let mut found = false;
    TICKETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|weak| {
            let Some(ticket) = weak.upgrade() else {
                return false;
            };
            if matches(&ticket) {
                ticket.valid.store(false, Ordering::Release);
                found = true;
            }
            true
        });
    // A landing reads the marks under this lock: one that read a ticket as
    // valid before the mark is over once it is taken here, and a later one
    // sees the mark. (Also for a ticket somebody else marked: their wait is
    // not this caller's.)
    if found {
        drop(LANDING.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

/// A ticket for a write of ours into title memory `[at, end)` of the
/// texture whose resource object is `owner` (0: none known; then only a
/// replace or remap of the memory ends it). [`released`], [`replaced`] and
/// [`remapped`] invalidate it.
pub(crate) fn ticket(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    track(owner, at, end)
}

#[cfg(test)]
impl Ticket {
    /// Whether the allocation is still the one the ticket was made for.
    pub(crate) fn valid(&self) -> bool {
        self.valid.load(Ordering::Acquire)
    }
}

/// Runs `write` (a write of ours into the ticket's title memory) only if the
/// ticket is still valid, holding what [`land`] holds: no mapping changes
/// meanwhile, and a release, replace or remap of the memory waits until
/// `write` returns ([`LANDING`]). `None`: the
/// allocation changed, nothing was written. (Tests: the vk landings use
/// [`while_valid_each`].)
#[cfg(test)]
pub(crate) fn while_valid<R>(ticket: &Ticket, write: impl FnOnce() -> R) -> Option<R> {
    while_valid_each([ticket], |valid| valid[0].then(write))
}

/// [`while_valid`] over several tickets at once (a list's landings under
/// vk): `write` runs with both locks held once and is told which tickets
/// are still valid (it writes only for those).
pub(crate) fn while_valid_each<'a, R>(
    tickets: impl IntoIterator<Item = &'a Ticket>,
    write: impl FnOnce(&[bool]) -> R,
) -> R {
    let _up = victory_mem::ceiling::raise();
    let _mapping = crate::watch::title_memory_reading();
    let _landing = LANDING.lock().unwrap_or_else(|e| e.into_inner());
    let valid: Vec<bool> = tickets
        .into_iter()
        .map(|t| t.valid.load(Ordering::Acquire))
        .collect();
    write(&valid)
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The listener hears of a texture that landed whole, and of no other.
    #[test]
    fn a_landing_is_told_only_when_it_is_whole() {
        static HEARD: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        // An address no other test lands at.
        const AT: usize = 0x7E57_0000;
        on_landed(|at, bytes| {
            if at == AT {
                HEARD.lock().unwrap().push((at, bytes.len()));
            }
        });
        // The buffer is longer than the texture: it is used again and again.
        let tiled = [0u8; 100];
        landed(AT as u64, 64, &tiled, &[(0, 64)]);
        landed(AT as u64, 64, &tiled, &[(0, 32), (48, 16)]);
        landed(AT as u64, 64, &tiled, &[(0, 32)]);
        landed(AT as u64, 128, &tiled, &[(0, 128)]);
        assert_eq!(*HEARD.lock().unwrap(), [(AT, 64)]);
    }

    /// `VICTORY_TEXTURE_BACK`: unset is the water's four outside tests, `1`
    /// the same, `0` none, a list its kinds (malformed entries dropped).
    #[test]
    fn texture_back_kinds_parse_as_documented() {
        let water = vec![(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];
        assert_eq!(parse_kinds(None, true), water);
        assert_eq!(parse_kinds(None, false), vec![]);
        assert_eq!(parse_kinds(Some("1"), false), water);
        assert_eq!(parse_kinds(Some("0"), true), vec![]);
        assert_eq!(
            parse_kinds(Some("256x256f41, 32x8f28,bad,9xf1"), true),
            vec![(256, 256, 41), (32, 8, 28)]
        );
    }

    /// The filter the vk path asks (no D3D12 types): 2-D, one sample, a kind
    /// of the list.
    #[test]
    fn the_filter_takes_two_d_single_sample_textures_of_the_kinds() {
        set_test_kinds(Some(vec![(256, 256, 41), (256, 256, 16)]));
        assert!(any());
        assert!(desc_wanted(3, 1, 256, 256, 41));
        assert!(desc_wanted(3, 0, 256, 256, 16), "0 samples counts as 1");
        assert!(!desc_wanted(3, 1, 256, 256, 2), "another format");
        assert!(!desc_wanted(3, 1, 128, 256, 41), "another size");
        assert!(!desc_wanted(3, 4, 256, 256, 41), "multisampled");
        assert!(!desc_wanted(4, 1, 256, 256, 41), "3-D");
        set_test_kinds(Some(Vec::new()));
        assert!(!any());
        assert!(!desc_wanted(3, 1, 256, 256, 41), "VICTORY_TEXTURE_BACK=0");
        set_test_kinds(None);
    }

    /// A landing of the vk path ([`while_valid`]) runs only while the
    /// allocation is the ticket's: not after the texture's release, a new
    /// texture over its memory or a remap of it.
    #[test]
    fn writes_while_valid_stop_at_release_replace_and_remap() {
        let released_one = ticket(0x7_1000, 0x91_0000, 0x92_0000);
        let replaced_one = ticket(0x7_2000, 0x93_0000, 0x94_0000);
        let remapped_one = ticket(0x7_3000, 0x95_0000, 0x96_0000);
        let kept = ticket(0x7_4000, 0x97_0000, 0x98_0000);
        let placed = ticket(0, 0x99_0000, 0x9a_0000);
        for t in [&released_one, &replaced_one, &remapped_one, &kept, &placed] {
            assert_eq!(while_valid(t, || 1), Some(1));
        }
        released(0x7_1000);
        replaced(0x93_0000);
        remapped(0x95_8000, 0x1000);
        released(0);
        assert_eq!(while_valid(&released_one, || 1), None, "released");
        assert_eq!(while_valid(&replaced_one, || 1), None, "replaced");
        assert_eq!(while_valid(&remapped_one, || 1), None, "remapped");
        assert_eq!(while_valid(&kept, || 1), Some(1), "another allocation");
        assert!(kept.valid());
        // A placed texture's ticket (no owner) ends only with its memory.
        assert_eq!(while_valid(&placed, || 1), None, "owner 0 released");
    }

    /// A release waits for a landing under way, so the title never frees the
    /// memory while it is written.
    #[test]
    fn serial_a_release_waits_for_a_landing_under_way() {
        let t = ticket(0x7_5000, 0x9b_0000, 0x9c_0000);
        let (inside, go) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
        let landing = {
            let t = t.clone();
            let (inside, go) = (inside.0, go.1);
            std::thread::spawn(move || {
                while_valid(&t, || {
                    inside.send(()).unwrap();
                    go.recv().unwrap();
                })
            })
        };
        inside.1.recv().unwrap();
        let released_at = std::sync::Arc::new(std::sync::Mutex::new(None));
        let releaser = {
            let at = released_at.clone();
            std::thread::spawn(move || {
                released(0x7_5000);
                *at.lock().unwrap() = Some(std::time::Instant::now());
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(released_at.lock().unwrap().is_none(), "the release waits");
        go.0.send(()).unwrap();
        assert_eq!(landing.join().unwrap(), Some(()));
        releaser.join().unwrap();
        assert!(released_at.lock().unwrap().is_some());
        assert!(!t.valid());
    }

    /// A landing under way holds up neither a recording's new ticket nor a
    /// change of memory without one (both waited for it before 12-23).
    #[test]
    fn serial_tickets_are_made_while_a_landing_is_under_way() {
        let t = ticket(0x7_6000, 0x9d_0000, 0x9e_0000);
        let made = while_valid(&t, || {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let other = ticket(0x7_7000, 0x9f_0000, 0xa0_0000);
                released(0x7_8000);
                remapped(0xa1_0000, 0x1_0000);
                let _ = tx.send(other.valid());
            });
            rx.recv_timeout(std::time::Duration::from_secs(20)).ok()
        });
        assert_eq!(made, Some(Some(true)));
        assert!(t.valid());
    }

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }
}
