//! Buffer views a list has already made readable (on by default since
//! base30k; `VICTORY_READABLE_ONCE=0`: each binding does it all again, as
//! before): the same view bound again in the same list is passed over while
//! nothing it found could have changed.
//!
//! What a buffer view needs before a draw or dispatch reads it
//! (`crate::draw::readable`): the host copy of the title memory it reads,
//! found through the copy tables ([`crate::descriptor::host::buffer_copy`],
//! `crate::shadow::lookup`), that range noted for a refresh at submission
//! (`HostList::defer_refresh`), and, for unordered access a shader stores
//! through, the range noted written (`HostList::defer_gpu_write`). A list
//! binds the same views draw after draw (run 283's profile: `readable`
//! 7.5 ms a frame per recording thread, more than half of it this buffer
//! part, 42 % of it the tables' lookup).
//!
//! When it is passed over, nothing changes:
//! - the copy found depends only on the view and the copy tables, and the
//!   tables count every change that could change an answer
//!   (`crate::shadow::tables_count`; a buffer registered or released is one);
//! - the refresh is noted once per range until a title copy or a step of
//!   ours intervenes (`Deferred::refreshed`), and the write once likewise
//!   (`Deferred::gpu_written`, with `VICTORY_GPU_WRITE_ONCE`, on by
//!   default): a second call notes nothing. This memo is emptied where
//!   those are, and when the tables' count moves;
//! - an unordered view is kept only once its write was noted, so a shader
//!   that stores through it after one that did not still notes it.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, BuildHasherDefault, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::descriptor::View;

/// Unless `VICTORY_READABLE_ONCE=0`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READABLE_ONCE").is_none_or(|v| v != "0"))
}

/// Unless `VICTORY_READABLE_QUICK=0` (on by default since base30k; run
/// 301 with READABLE_ONCE: frame 98 -> 91 ms against 289): the rest of what a bind
/// asks of a view, made cheaper with nothing recorded changed.
/// - A list's sets and maps of copies, ranges and textures it has noted
///   (`Deferred::refreshed`, `gpu_written`, `filled`, `bound`, `textures`,
///   `texture_aliases`, `HostList::states`) hash their keys (pointers and
///   addresses) with [`Quick`], not SipHash ([`Hashing`]).
/// - A texture the title placed in its memory is found from the asking
///   thread's memory of earlier answers (`crate::resource::texture_at`):
///   the table's entries are made once and kept for the run, so an answer
///   once given stays the answer. That skips the table's lock and the
///   log count's set, which the earlier asking already filled.
/// - A texture's state move asks for its host copy once, not twice
///   (`HostList::transition`).
///
/// Run 283's profile (`readable`'s shares): `defer_refresh` 13 %,
/// `transition` 12 %, `texture_at` 10 %.
pub(crate) fn quick() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READABLE_QUICK").is_none_or(|v| v != "0"))
}

/// The hashing of a list's sets and maps: [`Quick`] with [`quick`], else
/// SipHash as the standard library's sets have it (with fixed keys: the
/// keys are ours, not the title's).
#[derive(Clone, Copy, Default)]
pub(crate) struct Hashing;

impl BuildHasher for Hashing {
    type Hasher = Hashed;
    fn build_hasher(&self) -> Hashed {
        if quick() {
            Hashed::Quick(Quick::default())
        } else {
            Hashed::Sip(std::hash::DefaultHasher::new())
        }
    }
}

/// [`Hashing`]'s hasher.
pub(crate) enum Hashed {
    Sip(std::hash::DefaultHasher),
    Quick(Quick),
}

impl Hasher for Hashed {
    fn write(&mut self, bytes: &[u8]) {
        match self {
            Hashed::Sip(h) => h.write(bytes),
            Hashed::Quick(h) => h.write(bytes),
        }
    }
    fn write_u8(&mut self, i: u8) {
        match self {
            Hashed::Sip(h) => h.write_u8(i),
            Hashed::Quick(h) => h.write_u8(i),
        }
    }
    fn write_u32(&mut self, i: u32) {
        match self {
            Hashed::Sip(h) => h.write_u32(i),
            Hashed::Quick(h) => h.write_u32(i),
        }
    }
    fn write_u64(&mut self, i: u64) {
        match self {
            Hashed::Sip(h) => h.write_u64(i),
            Hashed::Quick(h) => h.write_u64(i),
        }
    }
    fn write_usize(&mut self, i: usize) {
        match self {
            Hashed::Sip(h) => h.write_usize(i),
            Hashed::Quick(h) => h.write_usize(i),
        }
    }
    fn finish(&self) -> u64 {
        match self {
            Hashed::Sip(h) => h.finish(),
            Hashed::Quick(h) => h.finish(),
        }
    }
}

/// A set hashed by [`Hashing`].
pub(crate) type Set<T> = HashSet<T, Hashing>;
/// A map hashed by [`Hashing`].
pub(crate) type Map<K, V> = HashMap<K, V, Hashing>;

/// A hasher for views (words and pointers): a multiply and a rotate per
/// word. The default one costs as much as the lookup saved.
#[derive(Default)]
pub(crate) struct Quick(u64);

impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            let mut w = [0u8; 8];
            w.copy_from_slice(word);
            self.write_u64(u64::from_le_bytes(w));
        }
        for &b in words.remainder() {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// The views (whether unordered, the view) a list made readable since its
/// refreshes were last forgotten, under one count of the copy tables.
#[derive(Default)]
pub(crate) struct Seen {
    /// Shader views, then unordered access views.
    views: [HashSet<View, BuildHasherDefault<Quick>>; 2],
    /// The same by 128-bit fingerprint ([`compact`]).
    ids: [HashSet<u128, BuildHasherDefault<Low>>; 2],
    /// The same by the view's record words ([`seen_words`]).
    words: [HashSet<u64, BuildHasherDefault<Quick>>; 2],
    tables: u64,
}

/// `VICTORY_SEEN_WORDS` (toggled!, off; Neon's layout audit #1, 12-01;
/// in-run A/B): [`Seen`] keeps a buffer view by the two record words that
/// name it (`descriptor::view`'s entry or address word and generation word,
/// 8 bytes: they name one view, `descriptor::view_at` decodes them) where
/// the caller read them, instead of the whole `View` (128 bytes a key,
/// hashed word by word, compared whole). And a list's memo keeps its room
/// across resets like the list's other containers (`Recycle`), not let go
/// and grown again at every reset.
pub(crate) fn seen_words() -> bool {
    crate::toggled!("VICTORY_SEEN_WORDS")
}

/// The key of record words `[tag, i, generation]` ([`seen_words`]).
pub(crate) fn words_key(words: [u32; 3]) -> u64 {
    u64::from(words[2]) << 32 | u64::from(words[1])
}

/// Whether [`Seen`] keeps a view by a 128-bit fingerprint of its words
/// instead of the view itself (`VICTORY_READABLE_COMPACT=1`; off by
/// default; in-run A/B): one pass over the words, a 16-byte key to find
/// and compare, no copy of the view kept. Run 568: 3.9 ms a frame of the
/// recording threads in [`Seen::seen`]. Two views alike in all 128 bits
/// and different (a wrong pass-over) are as likely as a random 128-bit
/// match among the few thousand views of a list.
pub(crate) fn compact() -> bool {
    crate::toggled!("VICTORY_READABLE_COMPACT")
}

/// Two lanes over the view's words, each mixed at the end.
struct Wide(u64, u64);

impl Hasher for Wide {
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            let mut w = [0u8; 8];
            w.copy_from_slice(word);
            self.write_u64(u64::from_le_bytes(w));
        }
        for &b in words.remainder() {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
        self.1 = (self.1.rotate_left(23) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// SplitMix64's finisher.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `view`'s 128-bit fingerprint ([`compact`]).
pub(crate) fn fingerprint(view: &View) -> u128 {
    use std::hash::Hash;
    let mut w = Wide(0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344);
    view.hash(&mut w);
    u128::from(mix(w.0)) | u128::from(mix(w.1 ^ 0xa409_3822_299f_31d0)) << 64
}

/// A hasher for keys already mixed: their low 64 bits.
#[derive(Default)]
pub(crate) struct Low(u64);

impl Hasher for Low {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u128(&mut self, i: u128) {
        self.0 = i as u64;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Whether `view` is of a buffer by its own words (what the memo is for):
/// anything else goes the whole way at every bind.
pub(crate) fn buffer_view(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) => desc[1] == BUFFER,
        View::Placed(_, resource, _) => resource[0] == BUFFER,
        _ => false,
    }
}

impl Seen {
    /// [`Self::seen`] by the view's record words ([`seen_words`]).
    pub(crate) fn seen_key(&mut self, unordered: bool, key: u64, tables: u64) -> bool {
        if self.tables != tables {
            self.forget();
            self.tables = tables;
            return false;
        }
        let found = self.words[usize::from(unordered)].contains(&key);
        if found {
            crate::hot_count::add(&COUNTS[0], 1);
        }
        found
    }

    /// [`Self::note`] by the view's record words ([`seen_words`]).
    pub(crate) fn note_key(&mut self, unordered: bool, key: u64, tables: u64) {
        if self.tables != tables {
            self.forget();
            self.tables = tables;
        }
        if self.words[usize::from(unordered)].insert(key) {
            crate::hot_count::add(&COUNTS[1], 1);
        }
    }

    /// Emptied, its room kept (a list's reset, [`seen_words`]).
    pub(crate) fn clear(&mut self) {
        self.forget();
        self.tables = 0;
    }

    /// The most room any of its sets holds.
    pub(crate) fn capacity(&self) -> usize {
        self.views
            .iter()
            .map(HashSet::capacity)
            .chain(self.ids.iter().map(HashSet::capacity))
            .chain(self.words.iter().map(HashSet::capacity))
            .max()
            .unwrap_or(0)
    }

    /// Whether `view` was made readable as `unordered` under `tables` (the
    /// tables' count now). A count that moved forgets everything.
    pub(crate) fn seen(&mut self, unordered: bool, view: &View, tables: u64) -> bool {
        if self.tables != tables {
            if self.views.iter().any(|v| !v.is_empty())
                || self.ids.iter().any(|v| !v.is_empty())
                || self.words.iter().any(|v| !v.is_empty())
            {
                crate::hot_count::add(&COUNTS[2], 1);
            }
            self.forget();
            self.tables = tables;
            return false;
        }
        let found = if compact() {
            self.ids[usize::from(unordered)].contains(&fingerprint(view))
        } else {
            self.views[usize::from(unordered)].contains(view)
        };
        if found {
            crate::hot_count::add(&COUNTS[0], 1);
        }
        found
    }

    /// `view` was made readable as `unordered`, its copy found under
    /// `tables` (the count before the asking).
    pub(crate) fn note(&mut self, unordered: bool, view: &View, tables: u64) {
        if self.tables != tables {
            self.forget();
            self.tables = tables;
        }
        let new = if compact() {
            self.ids[usize::from(unordered)].insert(fingerprint(view))
        } else {
            self.views[usize::from(unordered)].insert(view.clone())
        };
        if new {
            crate::hot_count::add(&COUNTS[1], 1);
        }
    }

    /// The list's refreshes and writes were forgotten (a title copy, a
    /// step of ours): so is this.
    pub(crate) fn forget(&mut self) {
        for views in &mut self.views {
            views.clear();
        }
        for ids in &mut self.ids {
            ids.clear();
        }
        for words in &mut self.words {
            words.clear();
        }
    }
}

/// Since the last line: views passed over, views noted, memos forgotten
/// because the tables' count moved.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The line, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [passed, noted, moved] = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "buffer views made readable once a list (VICTORY_READABLE_ONCE, on by default), per frame: {passed:.0} passed over as done already in their list, {noted:.0} done and noted; \
         {moved:.1} lists' notes forgotten as the copy tables changed"
    );
}

/// Whether a texture a list already made readable in a state is passed
/// over at its next reads in that list (on by default since bundle2, `VICTORY_TEXTURE_READ_ONCE=0` turns
/// it off; in-run A/B): the texture side of [`on`]. A texture view's
/// read asks whether it aliases another texture, for its host copy,
/// uploads it once a list (`crate::texture::upload`, already once), asks
/// for a colour twin and moves it to the read state: run 568, 28.9 ms a
/// frame of the recording threads in all of `draw::readable`. Noted only
/// for a texture with a host copy and neither an alias nor a twin; passed
/// over only while none of the list's textures changed state since
/// ([`crate::host::HostList::state_moves`]). The list holds the copy from
/// the first read, so it is not let go meanwhile, and the key is the
/// resource's serial (an address released and used again is another).
/// `VICTORY_TEXTURE_READ_ONCE_VERIFY=1`: goes the whole way anyway and
/// counts the reads that moved a state or found an alias (missed).
pub(crate) fn texture_on() -> bool {
    crate::toggled!("VICTORY_TEXTURE_READ_ONCE", on)
}

pub(crate) fn texture_verify() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_TEXTURE_READ_ONCE_VERIFY").is_some_and(|v| v == "1")
    })
}

/// Since the last frame line: texture reads passed over, noted, and (with
/// verify) gone the whole way after a pass-over and found doing something.
pub(crate) static TEXTURE_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The frame line of [`texture_on`].
pub(crate) fn texture_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let [passed, noted, missed] = TEXTURE_COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "texture views made readable once a list (VICTORY_TEXTURE_READ_ONCE={}{}), per frame: {passed:.0} passed over, {noted:.0} noted, \
         {missed:.2} passed over that moved a state or found an alias (missed)",
        u8::from(texture_on()),
        if texture_verify() { ", verify" } else { "" }
    );
    #[cfg(feature = "diagnostics")]
    site_line(frames);
}

/// `VICTORY_READABLE_TL` (toggled!, off; cpath 11-29; in-run A/B): the
/// list's memos of the views it made readable ([`Seen`], and its textures'
/// `HostList::texture_read_seen`), asked first of the recording thread's own
/// copy of them, without the list's lock.
///
/// The house (run 726's counters, 721's profile): about 190k calls of
/// `draw::readable` a frame, 87 % of them passed over as done already in
/// their list; deciding that (the list's lock twice, the view's hash, the
/// sets' probes) is about 17 of its 30 ms a frame on the defer threads.
///
/// The thread's copy holds only what the list's memo holds, under the same
/// forgetting: views by the list's memo generation
/// (`HostList::readable_gen`, a new one, unique among lists, at each reset,
/// forgetting and hand-over of the memo) and the copy tables' count;
/// textures by the list's epoch (unique likewise; their memo is emptied at
/// reset only) and the list's state moves as the memo compares them. What the
/// copy has not, the list is asked as before (and the copy learns it).
pub(crate) fn thread_local_on() -> bool {
    crate::toggled!("VICTORY_READABLE_TL")
}

#[derive(Default)]
struct Local {
    /// The list memo generation and tables' count `views` are for.
    views_for: (u64, u64),
    views: [HashSet<View, BuildHasherDefault<Quick>>; 2],
    /// The list epoch `textures` is for.
    textures_for: u64,
    textures: HashMap<(u64, u32), u64, BuildHasherDefault<Quick>>,
}

impl Local {
    fn views_of(&mut self, key: (u64, u64)) -> &mut [HashSet<View, BuildHasherDefault<Quick>>; 2] {
        if self.views_for != key {
            self.views_for = key;
            for v in &mut self.views {
                v.clear();
            }
        }
        &mut self.views
    }

    fn textures_of(
        &mut self,
        epoch: u64,
    ) -> &mut HashMap<(u64, u32), u64, BuildHasherDefault<Quick>> {
        if self.textures_for != epoch {
            self.textures_for = epoch;
            self.textures.clear();
        }
        &mut self.textures
    }
}

thread_local! {
    static LOCAL: std::cell::RefCell<Local> = std::cell::RefCell::new(Local::default());
}

/// `HostList::readable_seen`, through the thread's copy ([`thread_local_on`]).
pub(crate) fn buffer_seen(
    list: &crate::host::HostList,
    unordered: bool,
    view: &View,
    tables: u64,
) -> bool {
    if !thread_local_on() {
        return list.readable_seen(unordered, view, tables);
    }
    let key = (list.readable_gen(), tables);
    let u = usize::from(unordered);
    if LOCAL.with_borrow_mut(|l| l.views_of(key)[u].contains(view)) {
        crate::hot_count::add(&COUNTS[0], 1);
        return true;
    }
    let seen = list.readable_seen(unordered, view, tables);
    if seen {
        LOCAL.with_borrow_mut(|l| l.views_of(key)[u].insert(view.clone()));
    }
    seen
}

/// `HostList::readable_note`, the thread's copy told too.
pub(crate) fn buffer_note(list: &crate::host::HostList, unordered: bool, view: &View, tables: u64) {
    list.readable_note(unordered, view, tables);
    if thread_local_on() {
        let key = (list.readable_gen(), tables);
        LOCAL.with_borrow_mut(|l| l.views_of(key)[usize::from(unordered)].insert(view.clone()));
    }
}

/// `HostList::texture_read_seen`, through the thread's copy.
pub(crate) fn texture_seen(list: &crate::host::HostList, serial: u64, state: u32) -> bool {
    if !thread_local_on() {
        return list.texture_read_seen(serial, state);
    }
    let (epoch, moves) = (list.epoch(), list.state_moves());
    if LOCAL.with_borrow_mut(|l| l.textures_of(epoch).get(&(serial, state)) == Some(&moves)) {
        return true;
    }
    let seen = list.texture_read_seen(serial, state);
    if seen {
        LOCAL.with_borrow_mut(|l| l.textures_of(epoch).insert((serial, state), moves));
    }
    seen
}

/// `HostList::texture_read_note`, the thread's copy told too.
pub(crate) fn texture_note(list: &crate::host::HostList, serial: u64, state: u32) {
    list.texture_read_note(serial, state);
    if thread_local_on() {
        let (epoch, moves) = (list.epoch(), list.state_moves());
        LOCAL.with_borrow_mut(|l| l.textures_of(epoch).insert((serial, state), moves));
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    static SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Diagnostics: `draw::readable`'s calls by where they come from, while the
/// guard lives (0 elsewhere, 1 heap textures, 2 a table filled, 3 a
/// list-cache hit's tail, 4 a title slot, 5 R2.4's record table).
#[cfg(feature = "diagnostics")]
pub(crate) struct AtSite(u8);

#[cfg(feature = "diagnostics")]
pub(crate) fn at_site(site: u8) -> AtSite {
    AtSite(SITE.replace(site))
}

#[cfg(feature = "diagnostics")]
impl Drop for AtSite {
    fn drop(&mut self) {
        SITE.set(self.0);
    }
}

/// Per site: calls, buffer views passed over, textures passed over.
#[cfg(feature = "diagnostics")]
static SITES: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

/// A call of `draw::readable` at the thread's site; `passed`: its buffer
/// view was done already in the list.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_site(passed: bool) {
    let at = usize::from(SITE.get().min(5)) * 3;
    crate::hot_count::add(&SITES[at], 1);
    if passed {
        crate::hot_count::add(&SITES[at + 1], 1);
    }
}

/// Its texture view was passed over as done already in the list.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_texture_pass(passed: bool) {
    if passed {
        crate::hot_count::add(&SITES[usize::from(SITE.get().min(5)) * 3 + 2], 1);
    }
}

#[cfg(feature = "diagnostics")]
fn site_line(frames: f64) {
    let c: [f64; 18] = std::array::from_fn(|i| SITES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "draw::readable per frame by site (calls / buffers passed over / textures passed over; VICTORY_READABLE_TL={}): \
         other {:.0}/{:.0}/{:.0}, heap textures {:.0}/{:.0}/{:.0}, table filled {:.0}/{:.0}/{:.0}, \
         list-cache hit {:.0}/{:.0}/{:.0}, title slot {:.0}/{:.0}/{:.0}, record table {:.0}/{:.0}/{:.0}",
        u8::from(thread_local_on()),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        c[9],
        c[10],
        c[11],
        c[12],
        c[13],
        c[14],
        c[15],
        c[16],
        c[17],
    );
}

/// `VICTORY_READABLE_STAMP` (toggled!, off; readable-2026-12-01.md): a
/// buffer view's answers kept by the recording thread at the view's title
/// slot, asked before the list's memo. Run 996 (plain build): of
/// `draw::readable`'s 32.7 thread-ms a frame, ~9.9 decided "made readable
/// already in this list" (the list's lock and the view's hash, ~120k times
/// a frame, 104k of them passed over) and ~6.3 looked for the view's copy
/// (`buffer_copy`, ~320 ns each).
///
/// An entry, at the slot's place in a direct-mapped table per thread,
/// holds the view it is for and answers only for that view, compared
/// whole (the slot only picks the entry; a wrong or another slot's number
/// costs a miss, not an answer):
/// - "seen": the list's memo said so (passed over or noted) under the
///   list's memo generation (`HostList::readable_gen`: new at the list's
///   reset, its memo's forgetting and hand-over) and the copy tables'
///   count. That is the memo's own key ([`Seen`]): a "seen" here is one the
///   memo would give.
/// - the view's copy (`buffer_copy`'s answer) under the tables' count: the
///   copy found depends only on the view and the tables, which count every
///   change that could change it; held weakly (a copy let go is looked up
///   again).
pub(crate) fn stamp_on() -> bool {
    crate::toggled!("VICTORY_READABLE_STAMP")
}

/// Entries in a thread's table.
const STAMPS: usize = 4096;

/// A view's copy: the copy, the view's address and bytes in it.
pub(crate) type ViewCopy = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);

struct Stamp {
    at: u32,
    view: View,
    /// The memo generation and tables' count `seen` holds for.
    seen_for: (u64, u64),
    /// Seen as a shader read, as unordered access.
    seen: [bool; 2],
    /// The tables' count `copy` holds for.
    copy_tables: u64,
    copy: Option<(std::sync::Weak<crate::shadow::Shadow>, u64, u64)>,
}

thread_local! {
    static STAMP_TABLE: std::cell::RefCell<Vec<Option<Stamp>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Since the last line: views passed over by the stamp, copies taken from
/// it, asks it could not answer (the memo asked).
static STAMP_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f` on the thread's entry for `view` at slot `at`, if it holds it.
fn stamp_with<R>(at: u32, view: &View, f: impl FnOnce(&mut Stamp) -> R) -> Option<R> {
    STAMP_TABLE.with_borrow_mut(|t| {
        let e = t.get_mut(at as usize % STAMPS)?.as_mut()?;
        (e.at == at && e.view == *view).then(|| f(e))
    })
}

/// The thread's entry for `view` at slot `at`, made (over another) if it
/// does not hold it.
fn stamp_entry(at: u32, view: &View, f: impl FnOnce(&mut Stamp)) {
    STAMP_TABLE.with_borrow_mut(|t| {
        if t.is_empty() {
            t.resize_with(STAMPS, || None);
        }
        let slot = &mut t[at as usize % STAMPS];
        if !slot.as_ref().is_some_and(|e| e.at == at && e.view == *view) {
            *slot = Some(Stamp {
                at,
                view: view.clone(),
                seen_for: (0, u64::MAX),
                seen: [false; 2],
                copy_tables: u64::MAX,
                copy: None,
            });
        }
        if let Some(e) = slot {
            f(e);
        }
    });
}

/// Whether buffer view `view` at title slot `at` was made readable as
/// `unordered` in `list` under `tables`, by the thread's stamp; false if it
/// does not know (the memo is asked).
pub(crate) fn stamp_seen(
    list: &crate::host::HostList,
    at: Option<u32>,
    unordered: bool,
    view: &View,
    tables: u64,
) -> bool {
    let Some(at) = at.filter(|_| stamp_on()) else {
        return false;
    };
    let key = (list.readable_gen(), tables);
    let seen = stamp_with(at, view, |e| {
        e.seen_for == key && e.seen[usize::from(unordered)]
    })
    .unwrap_or(false);
    crate::hot_count::add(&STAMP_COUNTS[if seen { 0 } else { 2 }], 1);
    seen
}

/// The list's memo said buffer view `view` at `at` is made readable as
/// `unordered` under `tables` (passed over or noted): the stamp learns it.
pub(crate) fn stamp_learn(
    list: &crate::host::HostList,
    at: Option<u32>,
    unordered: bool,
    view: &View,
    tables: u64,
) {
    let Some(at) = at.filter(|_| stamp_on()) else {
        return;
    };
    let key = (list.readable_gen(), tables);
    stamp_entry(at, view, |e| {
        if e.seen_for != key {
            e.seen_for = key;
            e.seen = [false; 2];
        }
        e.seen[usize::from(unordered)] = true;
    });
}

/// `buffer_copy(view)`, from the stamp when it holds the answer under
/// `tables`, else asked (and learnt).
pub(crate) fn stamp_copy(at: Option<u32>, view: &View, tables: Option<u64>) -> Option<ViewCopy> {
    let (Some(at), Some(tables)) = (at.filter(|_| stamp_on()), tables) else {
        return crate::descriptor::host::buffer_copy(view);
    };
    let kept = stamp_with(at, view, |e| {
        (e.copy_tables == tables)
            .then(|| {
                e.copy
                    .as_ref()
                    .and_then(|(w, a, n)| Some((w.upgrade()?, *a, *n)))
            })
            .flatten()
    })
    .flatten();
    if kept.is_some() {
        crate::hot_count::add(&STAMP_COUNTS[1], 1);
        return kept;
    }
    let copy = crate::descriptor::host::buffer_copy(view);
    if let Some((shadow, a, n)) = &copy {
        stamp_entry(at, view, |e| {
            e.copy_tables = tables;
            e.copy = Some((std::sync::Arc::downgrade(shadow), *a, *n));
        });
    }
    copy
}

/// The stamp's line, per frame.
pub(crate) fn stamp_line(frames: f64) {
    let [passed, copies, asked] = STAMP_COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if passed + copies + asked == 0.0 {
        return;
    }
    tracing::info!(
        "buffer views by the thread's stamp (VICTORY_READABLE_STAMP={}), per frame: {passed:.0} passed over, {copies:.0} copies taken from it, {asked:.0} not known (the list's memo asked)",
        u8::from(stamp_on())
    );
}

#[cfg(test)]
mod tests {
    use super::{Seen, buffer_view};
    use crate::descriptor::View;

    /// Views differing in any one word (or variant) have different
    /// fingerprints; equal views the same.
    #[test]
    fn fingerprints_tell_views_apart() {
        let mut seen = std::collections::HashSet::new();
        let base = [0u32; 10];
        for r in 0..64usize {
            for w in 0..10 {
                for v in [1u32, 2, 1 << 31] {
                    let mut d = base;
                    d[w] = v;
                    assert!(seen.insert(super::fingerprint(&View::Shader(r, Some(d)))));
                    assert!(seen.insert(super::fingerprint(&View::Unordered(r, 0, Some(d)))));
                }
            }
            assert!(seen.insert(super::fingerprint(&View::Shader(r, None))));
        }
        assert_eq!(
            super::fingerprint(&View::Placed(true, [3; 14], [4; 16])),
            super::fingerprint(&View::Placed(true, [3; 14], [4; 16]))
        );
        assert_ne!(
            super::fingerprint(&View::Placed(true, [3; 14], [4; 16])),
            super::fingerprint(&View::Placed(false, [3; 14], [4; 16]))
        );
    }

    /// Both hashings put equal keys together and tell different ones apart.
    #[test]
    fn both_hashings_keep_a_set() {
        let mut set: super::Set<(usize, usize, usize)> = super::Set::default();
        for i in 0..1000usize {
            assert!(set.insert((0x1_0000 + i * 64, i << 16, 4096)));
        }
        assert!(!set.insert((0x1_0000, 0, 4096)), "the same key");
        assert_eq!(set.len(), 1000);
        let mut quick = super::Quick::default();
        std::hash::Hasher::write_usize(&mut quick, 7);
        let mut again = super::Quick::default();
        std::hash::Hasher::write_usize(&mut again, 7);
        assert_eq!(
            std::hash::Hasher::finish(&quick),
            std::hash::Hasher::finish(&again)
        );
    }

    /// Buffer views by their own words; textures and the rest are not.
    #[test]
    fn buffer_views_by_their_words() {
        let mut desc = [0u32; 10];
        desc[1] = 1;
        assert!(buffer_view(&View::Shader(1, Some(desc))));
        assert!(buffer_view(&View::Unordered(1, 0, Some(desc))));
        let mut placed = [0u32; 14];
        placed[0] = 1;
        assert!(buffer_view(&View::Placed(false, placed, [0; 16])));
        desc[1] = 4;
        assert!(!buffer_view(&View::Shader(1, Some(desc))), "a 2D texture");
        assert!(!buffer_view(&View::Shader(1, None)), "no description");
        placed[0] = 3;
        assert!(!buffer_view(&View::Placed(false, placed, [0; 16])));
        assert!(!buffer_view(&View::Constant(0x1000, 256)));
    }

    /// A view is passed over only in the same kind, under the same count
    /// of the tables, and until the list forgets.
    #[test]
    fn a_view_is_passed_over_until_the_tables_or_the_list_forget() {
        let mut seen = Seen::default();
        let view = View::Shader(0x1000, Some([28, 1, 3, 4, 5, 6, 7, 8, 9, 10]));
        let other = View::Shader(0x1000, Some([28, 1, 3, 4, 5, 6, 7, 8, 9, 11]));
        assert!(!seen.seen(false, &view, 7), "never noted");
        seen.note(false, &view, 7);
        assert!(seen.seen(false, &view, 7));
        assert!(!seen.seen(true, &view, 7), "as unordered access: not noted");
        assert!(!seen.seen(false, &other, 7), "another view");
        assert!(!seen.seen(false, &view, 8), "the tables changed");
        assert!(!seen.seen(false, &view, 8), "and the note is gone");
        seen.note(false, &view, 7);
        assert!(
            !seen.seen(false, &view, 8),
            "noted under a count that has moved since"
        );
        seen.note(false, &view, 8);
        seen.forget();
        assert!(!seen.seen(false, &view, 8), "the list forgot");
    }

    /// The stamp's entry answers only for its own view at its own slot: a
    /// slot whose view changed, or another slot at the same place in the
    /// table, finds nothing.
    #[test]
    fn a_stamp_answers_only_for_its_view_at_its_slot() {
        use super::{STAMPS, stamp_entry, stamp_with};
        let a = View::Constant(0x1000, 256);
        let b = View::Constant(0x2000, 256);
        stamp_entry(7, &a, |e| {
            e.seen_for = (1, 2);
            e.seen[0] = true;
        });
        assert_eq!(
            stamp_with(7, &a, |e| e.seen_for == (1, 2) && e.seen[0]),
            Some(true)
        );
        assert_eq!(stamp_with(7, &b, |_| ()), None, "the slot's view changed");
        assert_eq!(
            stamp_with(7 + STAMPS as u32, &a, |_| ()),
            None,
            "another slot, same place"
        );
        // A new view at the slot starts knowing nothing.
        stamp_entry(7, &b, |_| {});
        assert_eq!(
            stamp_with(7, &b, |e| e.seen[0] || e.copy.is_some()),
            Some(false)
        );
        assert_eq!(stamp_with(7, &a, |_| ()), None, "made over");
    }
}
