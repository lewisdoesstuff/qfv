//! A lock per slot for making host slots (on by default since base30,
//! after run 256: recording threads 68-89 ms a frame in list calls against
//! 92-105, frame 133 ms against 148; `VICTORY_SLOT_LOCKS=0` as before).
//!
//! [`HostHeap::mirror`] held the heap's one `made` lock while it made a
//! slot: the view's look-up, [`HostHeap::note_buffer`] (four locks of its
//! own), the host copy's look-up (the shadows' lock) and the descriptor
//! itself. Every recording thread making a slot for a draw, the pass over
//! buffer views, the heap sync and the title's `Create*View` calls went
//! through it one at a time. Profile base30-prof (run 249, the five
//! recording threads and the submit thread): 41.8 ms a frame of the
//! recording threads stood waiting for locks, 40 % of all the process's
//! contended lock time was `mirror` waiting for `made`, and 80 % of
//! `mirror`'s time under `State::bind` was that wait.
//!
//! With the switch, a slot is made under a lock of its own (one of
//! [`STRIPES`], by its index), and `made` is held only to read or write a
//! slot's key. Everything that writes a title slot's host descriptor or its
//! key takes the slot's lock first, so the two always agree, and two
//! threads never make the same slot at once. Slots another slot's view
//! makes stale are made null after its lock is let go (a thread holds one
//! slot lock at a time, so none waits for another in a circle), and only if
//! they still hold the key they had when found stale.

use super::{
    HostHeap, KEPT_VIEWS, VIEW_TAG, View, is_texture_view, keep_views, make, null_for,
    placed_texture, same_placed_texture, view_at,
};
use std::sync::{Mutex, MutexGuard};

/// A "sync mirror:" span (`budget`) while this thread mirrors the heap
/// sync's records (`super::IN_SYNC`); nothing for other callers.
macro_rules! sync_budget {
    ($k:ident) => {
        #[cfg(feature = "diagnostics")]
        let _sync_budget = super::IN_SYNC
            .get()
            .then(|| crate::budget::span(crate::budget::K::$k));
    };
}

/// Diagnostics: counts a path of the heap sync's mirroring
/// (`super::MIRROR_PATHS`).
macro_rules! sync_path {
    ($i:expr) => {
        #[cfg(feature = "diagnostics")]
        super::sync_path($i);
    };
}

/// Whether a record left to draws in a slot that already holds the null
/// of its kind (key 0) skips writing it again (`VICTORY_NULL_SAME`; on by
/// default since run 666, `=0` off; flips with the in-run A/B). Run 666:
/// the heap sync's mirror -1.05 ms a frame over threads, its catch-up on
/// the submitting thread -0.47, submit busy -0.57, ~1.5k skips a frame;
/// wall within noise (clean -0.2 +-0.8). Run 640: ~6.9k of the ~10.3k
/// records a frame the heap sync mirrors are buffer views left to draws,
/// each writing the same null, kind, kept resource and key again
/// (`null_for`, `note_kind`, `keep`, `set_key`: some 1.5-2.5 ms a frame
/// over threads). `note_buffer` runs as before: the record changed.
/// cpath/DESIGN-3-MIRROR.md.
fn null_same() -> bool {
    crate::toggled!("VICTORY_NULL_SAME", on)
}

/// Slot locks per heap: slot `i` takes lock `i % STRIPES`.
pub(super) const STRIPES: usize = 4096;

/// Whether slots are made under locks of their own (`VICTORY_SLOT_LOCKS=0`:
/// not).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLOT_LOCKS").is_none_or(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have run
/// (`VICTORY_SHOW_NEW_LATER=1`; off by default; with slot locks only).
///
/// `mirror` writes a title slot's host descriptor at once, in the heap the
/// card reads, and lists sent before read it by index. A texture made a
/// moment ago has its contents uploaded by a list not sent yet: those lists
/// would read memory nothing has filled (on NVIDIA, noise; on AMD a page
/// fault: AvatarManz 4cd2d133 and 91018a5d, every device loss of theirs
/// with the texture pool, re-made here). Meanwhile the slot shows what it
/// showed if that was the same texture, else nothing.
pub(crate) fn show_new_later() -> bool {
    #[cfg(test)]
    if FORCE_LATER.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_some_and(|v| v == "1"))
}

/// Whether `mirror` (not for a draw) leaves slot view `view` to the draws
/// that read it: buffer views, and (with `VICTORY_PLACED_NOW=0`) views of
/// textures the title placed in memory itself, which `View::is_buffer`
/// counts as buffers. A slot left so is null until a draw mirrors it for
/// itself, and one a shader picks by index that no draw names never is
/// (run 396: most of MISSING_MARK's "refused" slots, the child's black face).
/// With the switch, placed texture views are made at once, as other texture
/// views are; placed buffers and unordered views are left as before.
fn left_to_draws(view: &View) -> bool {
    left_to_draws_when(view, placed_now())
}

/// [`left_to_draws`], with the switch as `now`.
fn left_to_draws_when(view: &View, now: bool) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Placed(false, resource, _) if now => resource[0] == BUFFER,
        other => crate::descriptor::is_buffer(other),
    }
}

/// Whether `view` is a placed texture shader view the switch makes at once.
fn placed_texture_now(view: &View) -> bool {
    placed_now() && !left_to_draws_when(view, true) && matches!(view, View::Placed(..))
}

/// `VICTORY_PLACED_NOW` (on by default, `=0` off; run 403: "refused" marks
/// 760k -> 0, the child's face and the police windows right): see
/// [`left_to_draws`].
fn placed_now() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_PLACED_NOW").as_deref())
    })
}

/// Tests: [`show_new_later`] as if set.
#[cfg(test)]
pub(crate) static FORCE_LATER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Since the start: slots held back, and flipped when their time came.
pub(crate) static NEW_LATER: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The submission count the texture `view` shows was made at, if one begun
/// before that has not finished (its host copy made now if it is not yet,
/// as `make` would).
fn too_new(view: &View) -> Option<u64> {
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let at = crate::resource::host_made_at(resource as crate::object::This)?;
    (crate::host::finished() < at).then_some(at)
}

/// Whether views `a` and `b` show the same texture (another view of it).
fn same_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Shader(x, _), View::Shader(y, _)) => x == y,
        _ => same_placed_texture(a, b),
    }
}

/// The locks of a new heap.
pub(super) fn stripes() -> Box<[Mutex<()>]> {
    (0..STRIPES).map(|_| Mutex::new(())).collect()
}

/// Lock audit (`VICTORY_SLOT_WORDS`, on by default since run 707, `=0` off;
/// flips with the in-run A/B):
/// slot keys and the resources slots keep are read and written as atomic
/// words, without the heap-wide `made` lock and `kept`'s stripe locks
/// (the slot locks still order every writer), and `mirror_locked` answers a
/// slot already made from its record without taking the slot's lock.
/// Off, the same words under the old locks. Run 688's trace: `keep` 3.7 ms
/// a frame of the recording threads right after its stripe lock's `lock
/// cmpxchg`, `mirror_locked` 1.9 ms a frame blocked on `made`, and the
/// recorders, the heap sync and the title's view writes all take `made`
/// for every key. Run 707 (in-run A/B, the three lock-audit switches as
/// one bit, 8 clean cycles): wait for recordings -1.23 +-0.88 ms, recording
/// thread-ms -4.3, process -9.6 thread-ms, wall -1.0 +-1.6 (7/8 cycles).
pub(crate) fn words() -> bool {
    crate::toggled!("VICTORY_SLOT_WORDS", on)
}

impl HostHeap {
    /// Slot `index`'s lock.
    pub(super) fn slot_lock(&self, index: u32) -> MutexGuard<'_, ()> {
        self.stripes[index as usize % STRIPES]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn key_of(&self, index: u32) -> u64 {
        self.keys().get(index as usize).unwrap_or(0)
    }

    fn set_key(&self, index: u32, key: u64) {
        self.keys().set(index as usize, key);
    }

    /// [`HostHeap::mirror`] with the slot's own lock (`index` is in the
    /// heap): the same steps in the same order, but for the slots made
    /// stale, made null afterwards.
    pub(crate) fn mirror_locked(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        // `VICTORY_SLOT_WORDS`: a slot made from this record already is
        // read without its lock. Its key is written last, after the slot is
        // made (Release; read here with Acquire), so a reader that finds it
        // finds the slot made from it. A writer making the slot from
        // another record meanwhile is the title rewriting a slot a list in
        // recording reads: the reader is then ordered before it, as when it
        // takes the lock first.
        if words()
            && tag == VIEW_TAG
            && !show_new_later()
            && self.key_of(index) == key
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        let mut stale_keys: Vec<(u32, u64)> = Vec::new();
        let shown = {
            let _slot = {
                sync_budget!(MirSlotLock);
                self.slot_lock(index)
            };
            let (current, found) = {
                sync_budget!(MirViewAt);
                (
                    self.key_of(index),
                    (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten(),
                )
            };
            match found {
                None => {
                    sync_budget!(MirNull);
                    sync_path!(0);
                    // Not a view of ours: nothing to read; a null of the
                    // kind the slot held (`null_kind`).
                    if current != 0 {
                        self.set_key(index, 0);
                        self.null_gone(index, super::null_kind::Path::Mirror);
                        let _ = self.note_buffer(index, None, false);
                    } else {
                        self.null_left(index);
                        if for_draw {
                            let _ = self.note_buffer(index, None, false);
                        }
                    }
                    None
                }
                Some(view) if current == key => {
                    sync_path!(1);
                    Some(view)
                }
                Some(view) => {
                    {
                        sync_budget!(MirNoteBuffer);
                        let stale = self.note_buffer(index, Some(&view), for_draw);
                        if !stale.is_empty() {
                            let made = self.keys();
                            stale_keys = stale
                                .into_iter()
                                .filter(|&s| s != index)
                                .filter_map(|s| Some((s, made.get(s as usize)?)))
                                .filter(|&(_, k)| k != 0)
                                .collect();
                        }
                    }
                    let waiting = {
                        sync_budget!(MirWaiting);
                        let waiting = if for_draw {
                            None
                        } else {
                            crate::descriptor::waiting_texture(&view)
                        };
                        if let Some(texture) = waiting {
                            sync_path!(2);
                            super::super::wait_for(texture, handle);
                        }
                        waiting
                    };
                    let later = !for_draw && (left_to_draws(&view) || waiting.is_some());
                    if !later
                        && !self.sampler
                        && show_new_later()
                        && is_texture_view(&view)
                        && let Some(after) = too_new(&view)
                    {
                        let mut flips = self.flips.lock().unwrap_or_else(|e| e.into_inner());
                        // Asked again while it waits (each draw that reads it): nothing more.
                        let first = flips.insert(index, (handle, key, after)).is_none();
                        drop(flips);
                        if first {
                            sync_path!(7);
                            NEW_LATER[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let old = view_at(current as u32, (current >> 32) as u32);
                        if first && !old.is_some_and(|old| same_texture(&old, &view)) {
                            // Nothing, of the new view's kind, meanwhile.
                            null_for(&view, self.cpu(index));
                            self.note_kind(index, &view);
                            self.keep(index, None);
                            self.set_key(index, 0);
                        }
                    } else if later
                        && keep_views()
                        && view_at(current as u32, (current >> 32) as u32)
                            .is_some_and(|old| same_placed_texture(&old, &view))
                    {
                        sync_path!(4);
                        KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else if later && current == 0 && self.null_already(index, &view) && {
                        // Counted in both phases: what the switch would skip.
                        sync_path!(9);
                        null_same()
                    } {
                        // `VICTORY_NULL_SAME`: the null of this view's kind
                        // is there already, kept nothing, key 0: writing it
                        // again changes nothing.
                    } else {
                        let kept = {
                            sync_budget!(MirMake);
                            let kept = if later {
                                sync_path!(3);
                                None
                            } else {
                                make(&view, self.cpu(index))
                            };
                            if !later {
                                if kept.is_some() {
                                    sync_path!(5);
                                } else {
                                    sync_path!(6);
                                }
                            }
                            if kept.is_none() && !self.sampler {
                                null_for(&view, self.cpu(index));
                            }
                            kept
                        };
                        sync_budget!(MirKeep);
                        self.note_kind(index, &view);
                        // With `VICTORY_PLACED_NOW`, a placed texture made
                        // too early (its memory not mapped yet: run 403's cyan
                        // mangroves) is left to the draws that read it, as
                        // before the switch, rather than kept failed.
                        let retry =
                            later || kept.is_none() && !for_draw && placed_texture_now(&view);
                        self.keep(index, kept.flatten());
                        // The key last: one who reads it finds the slot made.
                        self.set_key(index, if retry { 0 } else { key });
                    }
                    Some(view)
                }
            }
        };
        if show_new_later() {
            // Written again since it was held: the hold is for a record gone.
            let mut flips = self.flips.lock().unwrap_or_else(|e| e.into_inner());
            if flips.get(&index).is_some_and(|f| f.1 != key) {
                flips.remove(&index);
            }
        }
        sync_budget!(MirUnmake);
        for (slot, key) in stale_keys {
            sync_path!(8);
            let _slot = self.slot_lock(slot);
            let made = self.keys();
            if made.get(slot as usize) == Some(key) {
                self.unmake(&made, slot);
            }
        }
        shown
    }
}

impl HostHeap {
    /// Shows the slots `VICTORY_SHOW_NEW_LATER` held whose time has come
    /// (every submission begun before their texture was made has run) and
    /// whose title record is still the one held.
    pub(crate) fn show_ready(&self) {
        let done = crate::host::finished();
        let ready: Vec<(u32, u64, u64)> = {
            let mut flips = self.flips.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return;
            }
            let ready: Vec<(u32, u64, u64)> = flips
                .iter()
                .filter(|(_, f)| f.2 <= done)
                .map(|(&i, f)| (i, f.0, f.1))
                .collect();
            for (i, ..) in &ready {
                flips.remove(i);
            }
            ready
        };
        for (index, handle, key) in ready {
            // SAFETY: the handle is a descriptor slot in title memory.
            let [_, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            if u64::from(generation) << 32 | u64::from(i) == key {
                self.mirror_locked(index, handle, true);
                NEW_LATER[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod placed_now_tests {
    use super::{View, left_to_draws_when};

    fn placed(unordered: bool, dimension: u32) -> View {
        let mut resource = [0u32; 14];
        resource[0] = dimension;
        View::Placed(unordered, resource, [0; 16])
    }

    #[test]
    fn placed_textures_are_left_to_draws_only_without_the_switch() {
        const BUFFER: u32 = 1;
        const TEXTURE_2D: u32 = 3;
        // Off: as before, every placed view waits for a draw.
        assert!(left_to_draws_when(&placed(false, TEXTURE_2D), false));
        assert!(left_to_draws_when(&placed(false, BUFFER), false));
        // On: placed texture shader views are made at once; placed
        // buffers and unordered views still wait.
        assert!(!left_to_draws_when(&placed(false, TEXTURE_2D), true));
        assert!(left_to_draws_when(&placed(false, BUFFER), true));
        assert!(left_to_draws_when(&placed(true, TEXTURE_2D), true));
        assert!(!left_to_draws_when(
            &View::Sampler(Default::default()),
            true
        ));
    }
}
