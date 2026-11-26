//! The copies in the card's memory that have something to send up
//! (`VICTORY_SEND_LIST`; on by default since base30, `=0` off).
//!
//! Before every submission `crate::shadow::card_dirty` takes what changed
//! on the CPU side of the copies in the card's memory. It went through all
//! of them: 4,178 copies in run 284, about 10 submissions a frame, so
//! ~42,000 visits a frame, each an upgrade of a weak reference and two or
//! three locks on memory no other part of the submission touched (run 283's
//! profile: `card_dirty` 5.8 ms of the submit worker's 9.4 ms in
//! `card_before`, 2.8 ms of it the upgrades and the reads of each copy's
//! card side alone), to find the ~100 copies a submission that had any
//! (1,000 ranges a frame were sent).
//!
//! With the switch a copy goes on a list when its CPU side changes first
//! since it was last taken ([`Listed::changed`], under the copy's `dirty`
//! lock, which `card_dirty` takes it under too), and `card_dirty` goes
//! through the list alone, and through the copies that hold notes of sends
//! (with the relay, `crate::sent_notes`): those are pruned at every
//! submission as before, until they have none.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, Weak};

use crate::shadow::Shadow;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On by default since base30, but not in tests; `=0` off.
        let on = match std::env::var("VICTORY_SEND_LIST").as_deref() {
            Ok("0") => false,
            Ok(_) => true,
            Err(_) => !cfg!(test),
        };
        tracing::info!(
            "copies in the card's memory to send up: {} (VICTORY_SEND_LIST={})",
            if on {
                "those whose CPU side changed, from a list"
            } else {
                "all of them looked at, at every submission"
            },
            u8::from(on)
        );
        on
    })
}

/// A copy in the card's memory: itself, and whether it is on the list.
#[derive(Default)]
pub(crate) struct Listed {
    me: OnceLock<Weak<Shadow>>,
    listed: AtomicBool,
}

/// Copies whose CPU side changed since they were last taken.
static CHANGED: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// Copies that held notes of sends after the last submission's taking:
/// looked at by the next one too. Only `card_dirty` uses it.
pub(crate) static NOTED: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

impl Listed {
    /// The copy is in its `Arc` now (once, when it is made).
    pub(crate) fn made(&self, me: Weak<Shadow>) {
        let _ = self.me.set(me);
    }

    /// Its CPU side changed. Under the copy's `dirty` lock.
    pub(crate) fn changed(&self) {
        if !on() || self.listed.swap(true, Ordering::Relaxed) {
            return;
        }
        if let Some(me) = self.me.get() {
            CHANGED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(me.clone());
        }
    }

    /// Taken by `card_dirty`, under the copy's `dirty` lock: a change after
    /// this lists it again.
    pub(crate) fn taken(&self) {
        self.listed.store(false, Ordering::Relaxed);
    }
}

/// The copies listed since the last call (some may be gone), the list
/// emptied.
pub(crate) fn take() -> Vec<Weak<Shadow>> {
    std::mem::take(&mut *CHANGED.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last frame line: takings, and copies looked at.
pub(crate) static LOOKED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The line per frame, with the late-wait lines.
pub(crate) fn line(frames: f64) {
    let [takings, looked] = LOOKED
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "copies in the card's memory looked at for changes to send up, per frame (VICTORY_SEND_LIST={}): {looked:.0} in {takings:.1} takings",
        u8::from(on())
    );
}

/// The copies to look at: those listed (each once: a copy is listed again
/// only after it was taken), then those of `noted` not listed too.
pub(crate) fn to_visit<T>(listed: Vec<Weak<T>>, noted: &[Weak<T>]) -> Vec<Weak<T>> {
    let mut seen: std::collections::HashSet<*const T> = listed.iter().map(Weak::as_ptr).collect();
    let mut out = listed;
    for w in noted {
        if seen.insert(w.as_ptr()) {
            out.push(w.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::to_visit;
    use std::sync::Arc;

    /// Listed copies come first, then the noted ones not listed, each once.
    #[test]
    fn listed_then_noted_each_once() {
        let (a, b, c) = (Arc::new(1u8), Arc::new(2u8), Arc::new(3u8));
        let [wa, wb, wc] = [&a, &b, &c].map(Arc::downgrade);
        let got = to_visit(vec![wa.clone(), wb.clone()], &[wb.clone(), wc.clone()]);
        let got: Vec<u8> = got.iter().map(|w| *w.upgrade().unwrap()).collect();
        assert_eq!(got, [1, 2, 3]);
        assert!(to_visit::<u8>(vec![], &[]).is_empty());
    }
}
