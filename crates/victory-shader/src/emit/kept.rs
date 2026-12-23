//! The program this thread translated last, kept as its lowered module for
//! the SPIR-V emitter ([`crate::emit_spirv::translate_spirv`]).
//!
//! A Vulkan host needs a program twice: first what it binds
//! ([`super::HostShader`]: root views, user data, samplers), from which it
//! makes the push block's layout, then the SPIR-V over that layout. Both come
//! from the same lowering, so with [`super::set_spirv_host`] on
//! [`super::translate`] keeps the module it lowered, and the SPIR-V of the
//! same container is written from it on the same thread instead of lowering
//! the program again. One program a thread, taken by its first use: another
//! layout of the same program (a pixel stage behind another vertex stage), or
//! a host shader that came from the cache on disk, lowers it as before.

use std::cell::RefCell;

use super::shader::Shader;

/// Which container a kept module is of: the length and the BLAKE3.
type Name = (usize, [u8; 32]);

fn name(container: &[u8]) -> Name {
    (container.len(), *blake3::hash(container).as_bytes())
}

struct Kept {
    /// Set once the whole translation succeeded ([`finish`]): a program is
    /// lowered in several forms before one is chosen.
    name: Option<Name>,
    module: Shader,
}

thread_local! {
    static KEPT: RefCell<Option<Kept>> = const { RefCell::new(None) };
}

/// Drops what this thread keeps (a translation begins).
pub(super) fn forget() {
    KEPT.take();
}

/// Keeps a lowered program (cleaned up, not yet written as DXIL) in place of
/// the one before it.
pub(super) fn keep(module: &Shader) {
    KEPT.set(Some(Kept {
        name: None,
        module: module.clone(),
    }));
}

/// The translation of `container` ended well: the last form kept is its.
pub(super) fn finish(container: &[u8]) {
    KEPT.with_borrow_mut(|k| {
        if let Some(k) = k {
            k.name = Some(name(container));
        }
    });
}

/// `container`'s module, if this thread translated it last.
pub(crate) fn take(container: &[u8]) -> Option<Shader> {
    let is_it = KEPT.with_borrow(|k| {
        k.as_ref()
            .and_then(|k| k.name)
            .is_some_and(|n| n.0 == container.len() && n == name(container))
    });
    if !is_it {
        return None;
    }
    KEPT.take().map(|k| k.module)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lowers a program in the form `wave`.
    fn lower(wave: u32) {
        let mut m = Shader::new(false);
        m.wave_size = Some(wave);
        keep(&m);
    }

    #[test]
    fn the_last_form_is_taken_once_by_its_container_alone() {
        lower(64);
        lower(32);
        // (still being translated)
        assert!(take(b"this").is_none());
        finish(b"this");
        assert!(take(b"that").is_none() && take(b"another").is_none());
        assert_eq!(take(b"this").and_then(|m| m.wave_size), Some(32));
        assert!(take(b"this").is_none());
        // Dropped by the next translation, whether that ends well or not.
        lower(32);
        finish(b"this");
        forget();
        assert!(take(b"this").is_none());
        // One that lowered nothing leaves nothing.
        finish(b"this");
        assert!(take(b"this").is_none());
    }
}
