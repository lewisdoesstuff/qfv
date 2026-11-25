//! A value made once on first use: a shader's translation, a pipeline's
//! host pipeline. In diagnostics builds a slot can also be emptied, to make
//! its value again after the translator is reloaded (`crate::reload`); what
//! it held is leaked, not dropped, since draws being recorded on other
//! threads may still hold references to it. Otherwise it is a [`OnceLock`].

use std::sync::OnceLock;

#[cfg(not(feature = "diagnostics"))]
pub(crate) struct Slot<T>(OnceLock<T>);

#[cfg(not(feature = "diagnostics"))]
impl<T> Slot<T> {
    pub(crate) const fn new() -> Self {
        Slot(OnceLock::new())
    }

    #[inline]
    pub(crate) fn get(&self) -> Option<&T> {
        self.0.get()
    }

    #[inline]
    pub(crate) fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        self.0.get_or_init(make)
    }
}

/// The current cell, never null: allocated by [`Slot::new`] or
/// [`Slot::reset`], freed only by [`Drop`] (cells replaced by a reset are
/// leaked).
#[cfg(feature = "diagnostics")]
pub(crate) struct Slot<T> {
    cell: std::sync::atomic::AtomicPtr<OnceLock<T>>,
    /// Sends and shares as the cell does, and owns a `T`.
    _owns: std::marker::PhantomData<OnceLock<T>>,
}

#[cfg(feature = "diagnostics")]
impl<T> Slot<T> {
    pub(crate) fn new() -> Self {
        Slot {
            cell: std::sync::atomic::AtomicPtr::new(Box::into_raw(Box::new(OnceLock::new()))),
            _owns: std::marker::PhantomData,
        }
    }

    fn cell(&self) -> &OnceLock<T> {
        // SAFETY: never null, and a cell is only freed when the slot is
        // dropped (which `&self` rules out) or never.
        unsafe { &*self.cell.load(std::sync::atomic::Ordering::Acquire) }
    }

    #[inline]
    pub(crate) fn get(&self) -> Option<&T> {
        self.cell().get()
    }

    #[inline]
    pub(crate) fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        self.cell().get_or_init(make)
    }

    /// Empties the slot; whether it held a value. The old value stays
    /// alive for the rest of the process (references to it stay valid),
    /// and a `make` still running for it fills the old cell, not the new.
    pub(crate) fn reset(&self) -> bool {
        let fresh = Box::into_raw(Box::new(OnceLock::new()));
        let old = self.cell.swap(fresh, std::sync::atomic::Ordering::AcqRel);
        // SAFETY: the old cell is leaked: never freed.
        unsafe { &*old }.get().is_some()
    }
}

#[cfg(feature = "diagnostics")]
impl<T> Drop for Slot<T> {
    fn drop(&mut self) {
        // SAFETY: the current cell, which only this slot frees; references
        // into it borrowed the slot, so none is left.
        drop(unsafe { Box::from_raw(*self.cell.get_mut()) });
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;

    #[test]
    fn a_reset_slot_is_made_again_and_old_values_stay_valid() {
        let slot = Slot::new();
        assert!(!slot.reset(), "nothing to empty yet");
        let first: &String = slot.get_or_init(|| "first".to_owned());
        assert!(slot.reset());
        assert_eq!(slot.get(), None);
        assert_eq!(slot.get_or_init(|| "second".to_owned()), "second");
        assert_eq!(first, "first", "the old value is still there");
        assert_eq!(
            slot.get_or_init(|| "third".to_owned()),
            "second",
            "made once"
        );
    }

    #[test]
    fn a_dropped_slot_drops_its_current_value() {
        let value = std::sync::Arc::new(());
        let slot = Slot::new();
        slot.get_or_init(|| value.clone());
        assert_eq!(std::sync::Arc::strong_count(&value), 2);
        drop(slot);
        assert_eq!(std::sync::Arc::strong_count(&value), 1);
    }
}
