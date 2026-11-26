//! Releases what a reset list kept (the staging of textures the title has
//! released, upload buffers, host objects) on a thread of its own,
//! `victory-release`, instead of on the thread that resets the list
//! (`VICTORY_STAGING_RELEASE=1`; off by default).
//!
//! Nsight run 383, frame 37: 117 ms in `Arc<texture::Staging>::drop_slow`
//! on victory-submit, which resets the lists that ran: a staging buffer of
//! its own is a committed resource, and its last release frees it there.
//! Nothing waits on those releases: once every submission of the list has
//! run, nothing reads what it kept.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use std::time::Instant;

/// Whether reset lists' kept things go to `victory-release`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGING_RELEASE").is_some_and(|v| v == "1"))
}

/// Something only dropped, by whichever thread gets it.
struct Gone(#[allow(dead_code)] Box<dyn std::any::Any>);

// SAFETY: what is handed over is no longer reachable from where it was
// (the list has taken a fresh one), and is only dropped; the D3D12 objects
// in it may be released on any thread.
unsafe impl Send for Gone {}

/// Lists' kept things handed over and released, and the nanoseconds the
/// releases took on `victory-release`; and those released where the list
/// was reset, and the nanoseconds there (since the last frame line).
static HANDED: AtomicU64 = AtomicU64::new(0);
static SPENT: AtomicU64 = AtomicU64::new(0);
static INLINE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Handed over and released, ever (the difference: waiting).
static TOTAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn sender() -> Option<&'static mpsc::Sender<Gone>> {
    static SEND: OnceLock<Option<mpsc::Sender<Gone>>> = OnceLock::new();
    SEND.get_or_init(|| {
        let (send, take) = mpsc::channel::<Gone>();
        std::thread::Builder::new()
            .name("victory-release".into())
            .spawn(move || {
                for gone in take {
                    let started = Instant::now();
                    drop(gone);
                    SPENT.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
                    TOTAL[1].fetch_add(1, Relaxed);
                }
            })
            .ok()
            .map(|_| send)
    })
    .as_ref()
}

/// Releases `what`: on `victory-release` with the switch, else here.
pub(crate) fn release<T: 'static>(what: T) {
    if on() {
        hand(what);
    } else {
        let started = Instant::now();
        drop(what);
        INLINE[0].fetch_add(1, Relaxed);
        INLINE[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Releases `what` on `victory-release` (here if it could not start).
fn hand<T: 'static>(what: T) {
    let Some(send) = sender() else {
        drop(what);
        return;
    };
    HANDED.fetch_add(1, Relaxed);
    TOTAL[0].fetch_add(1, Relaxed);
    if let Err(mpsc::SendError(gone)) = send.send(Gone(Box::new(what))) {
        TOTAL[1].fetch_add(1, Relaxed);
        drop(gone);
    }
}

/// The frame line: where reset lists' kept things were released, and what
/// that took.
pub(crate) fn line(frames: f64) {
    let handed = HANDED.swap(0, Relaxed) as f64 / frames;
    let spent = SPENT.swap(0, Relaxed) as f64 / 1e6 / frames;
    let inline = INLINE[0].swap(0, Relaxed) as f64 / frames;
    let inline_ms = INLINE[1].swap(0, Relaxed) as f64 / 1e6 / frames;
    if handed + inline == 0.0 {
        return;
    }
    let waiting = TOTAL[0]
        .load(Relaxed)
        .saturating_sub(TOTAL[1].load(Relaxed));
    tracing::info!(
        "reset lists' kept things released per frame (VICTORY_STAGING_RELEASE: {}): {inline:.0} where reset, {inline_ms:.2} ms; {handed:.0} on victory-release, {spent:.2} ms; {waiting} waiting",
        if on() { "on" } else { "off" },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tell(mpsc::Sender<Option<String>>);

    impl Drop for Tell {
        fn drop(&mut self) {
            let _ = self
                .0
                .send(std::thread::current().name().map(str::to_owned));
        }
    }

    #[test]
    fn what_is_handed_over_is_dropped_on_the_release_thread() {
        let (send, take) = mpsc::channel();
        hand(Tell(send));
        let name = take
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("dropped");
        assert_eq!(name.as_deref(), Some("victory-release"));
    }
}
