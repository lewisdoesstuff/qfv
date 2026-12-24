//! Host structures and what the map keeps of each console address.
//!
//! Invariant: a structure lives until its last holder drops it; a recording
//! that names one holds it ([`RtKeep`]).

use super::*;

/// What a console structure address names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vkrt) enum AsKind {
    Blas,
    Tlas,
}

/// A host structure that lives until its last holder lets go (the map,
/// the lists that build into it or name it); then it is retired after
/// everything submitted so far.
pub(in crate::vkrt) struct Owned {
    pub(super) accel: Option<Accel>,
    /// For a TLAS: every BLAS whose device address was in the remap table
    /// when this TLAS was built. Kept alive until this TLAS itself is
    /// retired so an infrequently-rebuilt TLAS can never trace into a freed
    /// BLAS buffer (runs 1567/1569 `CS_RaytracingResolve` UAF). Shared by
    /// every TLAS built over the same BLAS set (`RemapCache`). A TLAS
    /// rebuilt in place (`tlas_inplace_on`) swaps in the set of its
    /// newest build ([`Owned::swap_refs`]).
    pub(super) refs: Mutex<Option<Arc<RefSnap>>>,
    /// The recorded writes of its storage, and those that have run.
    pub(super) writes: rt::Writes,
    pub(super) b: &'static Backend,
}

impl Owned {
    pub(super) fn new(b: &'static Backend, accel: Accel) -> Arc<Owned> {
        Self::with_refs(b, accel, None)
    }

    pub(super) fn with_refs(
        b: &'static Backend,
        accel: Accel,
        refs: Option<Arc<RefSnap>>,
    ) -> Arc<Owned> {
        rt10(R_AS_MADE, 1);
        Arc::new(Owned {
            accel: Some(accel),
            refs: Mutex::new(refs),
            writes: rt::Writes::default(),
            b,
        })
    }

    /// A TLAS rebuilt in place: `refs` (the BLASes its new build names)
    /// replaces what the last build named, which is returned (the
    /// building list holds it until it has run: traces of the old
    /// contents are before the rebuild on the card).
    pub(super) fn swap_refs(&self, refs: Arc<RefSnap>) -> Option<Arc<RefSnap>> {
        self.refs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(refs)
    }

    pub(super) fn accel(&self) -> Option<&Accel> {
        self.accel.as_ref()
    }

    pub(in crate::vkrt) fn address(&self) -> vk::DeviceAddress {
        self.accel.as_ref().map_or(0, |a| a.address)
    }

    pub(in crate::vkrt) fn size(&self) -> u64 {
        self.accel.as_ref().map_or(0, |a| a.size)
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        let Some(accel) = self.accel.take() else {
            return;
        };
        rt10(R_AS_FREED, 1);
        let dev = self.b.dev.clone();
        // Everything that can name the structure is already submitted
        // (a list that builds into it or reads it holds it until it
        // has run).
        let at = self.b.submit.handle().submitted();
        self.b
            .submit
            .retire()
            .after(at, Box::new(move || rt::destroy(&dev, accel)));
    }
}

pub(in crate::vkrt) struct Entry {
    pub(super) kind: AsKind,
    pub(super) accel: Arc<Owned>,
    /// Last frame this structure was built/copied or stamped as hit by
    /// `RemapPass` during a TLAS build (updated under shared read lock).
    pub(super) last_used: AtomicU64,
    /// A BLAS's build shape (`shape_key`; 0 unknown: a copy, a TLAS).
    pub(super) shape: u64,
    /// Built updatable (`VICTORY_VK_RT_REFIT=1`): a refit source.
    pub(super) updatable: bool,
    /// The structure is also another address's (a copy, a compaction):
    /// never written in place.
    pub(super) aliased: bool,
    /// The title's descriptors of the last build here (`desc_key`).
    pub(super) desc: AtomicU64,
    /// The content of the last build here (`content_key`: every source
    /// decoded and hashed); 0 unknown.
    pub(super) content: AtomicU64,
    /// The title's arena range this BLAS's build owned
    /// (`OwnedBuild::span`); 0 unknown (never range-evicted).
    pub(super) span: u64,
    /// What a BLAS is built again from after an LRU eviction
    /// (`recipes::recipe_of`, the title's last request here); `None`:
    /// a TLAS, or a BLAS with nothing to build it from (never evicted).
    pub(super) recipe: Mutex<Option<Arc<OwnedBuild>>>,
}

impl Entry {
    pub(super) fn new(
        kind: AsKind,
        accel: Arc<Owned>,
        shape: u64,
        updatable: bool,
        desc: u64,
    ) -> Entry {
        Entry {
            kind,
            accel,
            last_used: AtomicU64::new(crate::frame::current()),
            shape,
            updatable,
            aliased: false,
            desc: AtomicU64::new(desc),
            content: AtomicU64::new(0),
            span: 0,
            recipe: Mutex::new(None),
        }
    }

    pub(super) fn with_recipe(self, recipe: Option<Arc<OwnedBuild>>) -> Entry {
        *self.recipe.lock().unwrap_or_else(|e| e.into_inner()) = recipe;
        self
    }

    /// The recipe now (`Entry::recipe`).
    pub(super) fn recipe_now(&self) -> Option<Arc<OwnedBuild>> {
        self.recipe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(super) fn with_content(self, content: u64) -> Entry {
        self.content.store(content, Ordering::Relaxed);
        self
    }

    pub(super) fn with_span(mut self, span: u64) -> Entry {
        self.span = span;
        self
    }

    /// The arena span [`super::stale_overlaps`] reads: a BLAS's known one.
    pub(super) fn known_span(&self) -> Option<u64> {
        (self.kind == AsKind::Blas && self.span > 0).then_some(self.span)
    }
}

/// Where a TLAS build goes (`VkRtManager::tlas_storage`).
pub(super) enum TlasStorage {
    /// A new structure (not in the map until it is built).
    Fresh(Accel),
    /// The structure already at the console address, rebuilt in place.
    InPlace(Arc<Owned>),
}

impl TlasStorage {
    pub(super) fn accel(&self) -> &Accel {
        match self {
            TlasStorage::Fresh(a) => a,
            // `inplace_tlas` takes only a structure that has one.
            TlasStorage::InPlace(o) => o.accel().expect("an in-place TLAS has storage"),
        }
    }

    /// A build that was not recorded: a new structure is destroyed, an
    /// old one stays as it is.
    pub(super) fn discard(self, dev: &victory_vk::device::Device) {
        if let TlasStorage::Fresh(a) = self {
            rt::destroy(dev, a);
        }
    }
}
