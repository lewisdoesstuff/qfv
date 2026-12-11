//! A value made once on first use: a shader's translation, a pipeline's
//! host pipeline.

use std::sync::OnceLock;

pub(crate) struct Slot<T>(OnceLock<T>);

impl<T> Slot<T> {
    pub(crate) const fn new() -> Self {
        Slot(OnceLock::new())
    }

    #[inline]
    pub(crate) fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        self.0.get_or_init(make)
    }
}
