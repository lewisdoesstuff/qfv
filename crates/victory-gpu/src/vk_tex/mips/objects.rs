//! The title's views and resource objects at a handle, and the handles'
//! textures in the table.

use super::*;

// ---- views and objects --------------------------------------------------------

/// `VICTORY_VK_MIPS_BATCH_VIEWS` (on; `=0`: as before): the image views the
/// title's next view writes will need are made by the worker with the image
/// ([`warm_views`]), and a view written again as it stands is left alone
/// ([`stands`]).
pub(super) fn batch_views() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_BATCH_VIEWS", on)
}

/// Views left alone because their slot held them already.
pub(super) static VIEWS_STOOD: AtomicU64 = AtomicU64::new(0);

/// A view [`view()`] wrote: the slot, the title's two descriptions, and the
/// record they made there.
struct Written {
    slot: u64,
    resource: [u32; 14],
    desc: [u32; 16],
    record: [u32; 3],
}

/// The views written last, by slot (direct mapped).
static WRITTEN: std::sync::LazyLock<Box<[Mutex<Option<Written>>]>> =
    std::sync::LazyLock::new(|| (0..WRITTEN_PLACES).map(|_| Mutex::new(None)).collect());
const WRITTEN_PLACES: usize = 2048;

fn written(slot: u64) -> MutexGuard<'static, Option<Written>> {
    WRITTEN[(slot / 32) as usize % WRITTEN_PLACES]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Whether `slot` holds the view of these descriptions already: this module
/// wrote it there last, the slot's bytes are that record still (the title
/// also writes slots itself), and the record still names its entry (an
/// entry's generation moves on when its handle's views go, and a handle is
/// given out once). The card's side of the slot follows the record without
/// another write: the texture's key is in the reverse map since that write,
/// and a new image, or a view left for a gate, is re-pointed by the key.
///
/// The title writes a view at the swap-in of a job and again at its release,
/// the same one whenever the job brought no finer level.
fn stands(slot: u64, resource: &[u32; 14], desc: &[u32; 16]) -> bool {
    written(slot).as_ref().is_some_and(|w| {
        w.slot == slot
            && w.desc == *desc
            && w.resource == *resource
            && crate::descriptor::record_words(slot) == w.record
            && crate::descriptor::record_still_names(w.record)
    })
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of device method 0x230 as the title's view writer built them
/// (the handle where the address was: words 10 and 11), and the slot. Waits
/// a little for the handle's image if a complete change of it is with the
/// worker, then records the view as the device would.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
///
/// `rewrite`: the title moves the first level of a view it made before (what
/// [`warm_views`] goes by).
pub unsafe fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64, rewrite: bool) {
    let _t = timed(Spot::view);
    if resource.is_null() || desc.is_null() {
        premise(Premise::Unknown, || {
            "a view of a handle with no description".into()
        });
        return;
    }
    VIEWS.fetch_add(1, Relaxed);
    // SAFETY: the caller's descriptions.
    let (words, view_words) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    let handle = u64::from(view_words[10]) | u64::from(view_words[11]) << 32;
    let _known = with_mips_ref(|m| match record_ref(m, handle) {
        Err(kind) => {
            premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}"));
            false
        }
        Ok(r) => {
            if desc_key(&words) != r.key {
                let (texinfo, key) = (r.range.texinfo, r.key);
                premise(Premise::OtherDesc, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}) with description {words:x?}, not the \
                         handle's {key:x?}"
                    )
                });
            }
            if rewrite
                && let Some(s) = &r.shape
                && s.view.get().is_none()
            {
                let _ = s.view.set(view_words);
            }
            true
        }
    });
    if slot == 0 {
        return;
    }
    let keep = batch_views();
    if keep && stands(slot, &words, &view_words) {
        VIEWS_STOOD.fetch_add(1, Relaxed);
        return;
    }
    // SAFETY: the caller's slot.
    unsafe { crate::descriptor::create_placed_srv_late(&words, &view_words, slot) };
    if keep {
        *written(slot) = Some(Written {
            slot,
            resource: words,
            desc: view_words,
            record: crate::descriptor::record_words(slot),
        });
    }
}

/// The texture of `handle`; none for a handle with no image yet, whose
/// slots are null until it gets one (the worker's `finish` re-points the
/// handle's key, which fills the slots that waited). Never waits, as LARP's
/// layer never does at a use: run 1997 waited 4-50 ms per use of a handle
/// the worker had not shown yet and drew at 0 fps (118 s of waits in 3
/// minutes).
pub(crate) fn texture(handle: u64) -> Option<Arc<VkTexture>> {
    let _t = timed(Spot::texture);
    if let Some(t) = super::super::global().lookup(&TexKey::Handle(handle)) {
        return Some(t);
    }
    let vk = with_mips_ref(|m| record_ref(m, handle).ok().and_then(|r| r.vk.clone()));
    if vk.is_none() {
        NULLS.fetch_add(1, Relaxed);
    }
    vk
}

/// The answer to a resource object asked for at a handle (device 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object.
    Mip,
    /// A loaded handle: an object that names it until its last Release
    /// ([`object_gone`]).
    Loaded,
}

/// An object of description `words` asked for at `handle`.
pub(crate) fn object_asked(handle: u64, words: &[u32; 14]) -> AtHandle {
    with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || {
                    format!("a resource object asked for at {handle:#x}")
                });
                return AtHandle::Mip;
            }
        };
        let key = r.key;
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_mut() else {
            return AtHandle::Mip;
        };
        let mut asked = desc_key(words);
        if asked[11] == 0 {
            asked[11] = key[11];
        }
        if asked != key {
            premise(Premise::OtherDesc, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {key:x?}"
                )
            });
        }
        l.objects += 1;
        OBJECTS.fetch_add(1, Relaxed);
        AtHandle::Loaded
    })
}

/// The object at loaded handle `handle` is gone: it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    let freed = with_mips(|m| {
        let r = record(m, handle).ok()?;
        let l = r.loaded.as_mut()?;
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return None;
        }
        RELEASED.fetch_add(1, Relaxed);
        let r = free(m, handle)?;
        unlist(handle, &r);
        Some(r)
    });
    if let Some(r) = freed {
        let_go(handle, r);
    }
}

// ---- the handles' textures in vk_tex ------------------------------------------

/// A `VkTexture` of a handle: no guard, watch, policy, audit, staleness or
/// re-upload hashing (`VkTexture::handle`).
pub(super) fn handle_texture(key: TexKey, image: Arc<TexImage>) -> Arc<VkTexture> {
    use std::sync::atomic::AtomicU8;
    let t = super::super::global();
    // Its own id (an image found in the store has another handle's).
    let id = u64::from(next_id());
    let first = image.first_level;
    let raw = vk::Handle::as_raw(image.image);
    let aliased = image.alias().is_some();
    Arc::new(VkTexture {
        id,
        key,
        first: AtomicU32::new(first),
        cur_image: AtomicU64::new(raw),
        cur_aliased: AtomicBool::new(aliased),
        swaps: AtomicU32::new(0),
        queued: AtomicBool::new(false),
        cur: RwLock::new(image),
        last: OnceLock::new(),
        dead: t.dead.clone(),
        class: crate::vk_heap::SourceClass::NoSource,
        uploaded: Mutex::new(Default::default()),
        reup_count: AtomicU32::new(0),
        last_upload_frame: AtomicU32::new(u32::MAX),
        needs_rearm: AtomicBool::new(false),
        hash_misses: AtomicU32::new(0),
        stream_write: AtomicU32::new(0),
        partial_dense: AtomicU32::new(0),
        superseded: AtomicBool::new(false),
        superseded_unslotted: AtomicBool::new(false),
        eager_gen: AtomicU32::new(0),
        eager_queued: AtomicBool::new(false),
        eager_asked: AtomicU32::new(0),
        covered_whole: AtomicBool::new(false),
        born: crate::frame::current() as u32,
        sup_same: AtomicBool::new(false),
        swap_maybe: AtomicBool::new(false),
        held_small: AtomicBool::new(false),
        sampled_only: true,
        copy_src: AtomicBool::new(false),
        stale: Mutex::new(false),
        twin: None,
        back_kind: false,
        back: AtomicU8::new(0),
        back_seq: AtomicU64::new(0),
        handle: true,
        host_decommitted: AtomicBool::new(false),
    })
}

impl VkTexture {
    /// The worker's swap: `image` becomes the image lists name; the one it
    /// replaces is returned (it retires when its last holder drops it: it is
    /// a replaced image, so the drain reads `submitted()` then).
    pub(super) fn show(&self, image: Arc<TexImage>) -> Arc<TexImage> {
        let first = image.first_level;
        let raw = vk::Handle::as_raw(image.image);
        self.swaps.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let old = std::mem::replace(
            &mut *self.cur.write().unwrap_or_else(|e| e.into_inner()),
            image,
        );
        self.cur_image
            .store(raw, std::sync::atomic::Ordering::SeqCst);
        self.first.store(first, Relaxed);
        old
    }
}

impl Textures {
    /// A handle's texture enters the lookups (under the handles' lock).
    pub(super) fn handle_insert(&self, key: TexKey, t: &Arc<VkTexture>) {
        let mut table = super::super::lock(&self.table);
        table
            .slots
            .insert(key, super::super::Slot::Ready(t.clone()));
        self.ids.insert(t.texture_id(), Arc::downgrade(t));
        drop(table);
        self.fast_shard(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, t.clone());
    }

    /// A handle's texture leaves the lookups (under the handles' lock).
    pub(super) fn handle_remove(&self, key: TexKey) -> Option<Arc<VkTexture>> {
        let mut table = super::super::lock(&self.table);
        let slot = table.slots.remove(&key);
        self.fast_shard(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        match slot {
            Some(super::super::Slot::Ready(a)) => {
                let id = a.texture_id();
                self.ids.remove(&id);
                table.pending.remove(&id);
                table.held.remove(&id);
                Some(a)
            }
            _ => None,
        }
    }
}
