//! Which test touches what (the GPU suite split, 11-30).
//!
//! Tests of this crate come in kinds, told apart by the name of the test
//! function:
//!
//! - no prefix: CPU only. Never opens the card, shares no global state with
//!   another test: run anywhere, in parallel (`--test-threads=N`), no lock.
//!   Also the kind a new test is, by default.
//! - `serial_`: CPU only, but shares process-global state or times threads.
//! - `gpu_` / `vk_gpu_`: opens the card (`crate::backend::vk()`). Only through
//!   `tools/runq/gpu-test.sh`, which sets `VICTORY_GPU_LOCK=1`.
//!
//! The one site that opens the card calls [`card`] first. In a test build it
//! panics unless the lock's variable is set, so a test of the wrong kind (a
//! new one that opens the card, or one run by hand without the lock) fails at
//! once instead of sharing the card with a game run. In a non-test build it
//! is empty.

/// Whether the local `runq` GPU lock is satisfied (or not required because
/// this machine does not have `tools/runq`).
#[cfg(test)]
fn gpu_lock_ok() -> bool {
    match std::env::var_os("VICTORY_GPU_LOCK") {
        Some(v) => v != "0",
        None => !std::path::Path::new(r"D:\src\victory-notes\tools\runq").exists(),
    }
}

/// A site that opens the card (the default adapter): `what` names it.
#[cfg(test)]
pub(crate) fn card(what: &str) {
    static LOCKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    log_to_stderr();
    if !*LOCKED.get_or_init(gpu_lock_ok) {
        // The line first, so a caught panic (a pipeline build runs under
        // `catch_unwind`) still shows in a test's output.
        eprintln!("GATE:card:{what}");
        panic!(
            "{what} opens the card: a `gpu_` test runs only through \
             tools/runq/gpu-test.sh (it sets VICTORY_GPU_LOCK=1)"
        );
    }
}

/// `VICTORY_TEST_LOG=1`: what the runtime logs (INFO and worse) goes to the
/// test's stderr. A card test that fails usually fails because something was
/// refused, and the reason is only in the log.
#[cfg(test)]
fn log_to_stderr() {
    use std::fmt::Write as _;
    use tracing::field::{Field, Visit};

    struct Line(String);
    impl Visit for Line {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            let _ = match field.name() {
                "message" => write!(self.0, " {value:?}"),
                name => write!(self.0, " {name}={value:?}"),
            };
        }
    }
    struct Stderr;
    impl tracing::Subscriber for Stderr {
        fn enabled(&self, m: &tracing::Metadata<'_>) -> bool {
            *m.level() <= tracing::Level::INFO
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, e: &tracing::Event<'_>) {
            let mut line = Line(format!("LOG {}", e.metadata().level()));
            e.record(&mut line);
            eprintln!("{}", line.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var("VICTORY_TEST_LOG").is_ok_and(|v| v == "1") {
            let _ = tracing::subscriber::set_global_default(Stderr);
        }
    });
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn card(_what: &str) {}
