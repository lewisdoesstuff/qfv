//! Where a list's recording is, and what a closed one keeps until its last
//! execution has run.
//!
//! The states are `Closed -> Open -> Closed` by `Reset` and `Close`; an Execute
//! takes a closed recording and leaves the list closed.

use super::*;

// ---- the list's side --------------------------------------------------

/// Where a list's recording is.
pub(super) enum Phase {
    /// Recording (boxed by `Recorder::begin`: a recorder is ~14 KB, and a
    /// phase is moved at each reset, close and discard; WPR `1684` had those
    /// copies in `list::reset`/`list::close`).
    Open(Box<Recorder>),
    /// Closed: executed any number of times until Reset or Release. The
    /// `Executable` holds the recording's textures (`keep`) until the list
    /// lets go of it and every execution has passed.
    Closed(Executable),
    /// Failed (the reason): skipped at Execute.
    Failed(String),
    /// Between recordings (only inside `discard` and `begin`).
    Submitted,
}

/// What an Execute finds on a list: one execution of its recording, and
/// whether an earlier Execute already ran it.
pub(crate) enum Take {
    /// One execution, whether an earlier Execute already ran it, and the
    /// holds of the closed recording (for `used_until` at each Execute).
    Ready(Executable, bool, Arc<ListKeep>),
    NotClosed,
    Failed(String),
    /// No recording (only between `discard` and `begin`).
    Gone,
}

/// What a closed recording keeps until its last execution has run: the
/// textures it names (P2b) and its uses of alias-pool images, claimed at
/// each execution (`vk_alias_own`, main 12-07).
pub(crate) struct ListKeep {
    pub(crate) held: Box<[Held]>,
    pub(crate) alias: crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    /// The recording's texture readbacks (`crate::vk_texback`): landed
    /// after each execution, ended when the keep goes.
    pub(crate) backs: Option<Arc<crate::vk_texback::Backs>>,
}

/// A keep with nothing in it.
pub(super) fn empty_keep() -> Arc<ListKeep> {
    Arc::new(ListKeep {
        held: Box::new([]),
        alias: Default::default(),
        backs: None,
    })
}
