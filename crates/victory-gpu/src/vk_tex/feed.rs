//! The budget feed of the residency step (WP-M17, design §2): the
//! device-local heap's `VK_EXT_memory_budget` figures, read at most every
//! [`MIN_INTERVAL_MS`] (the query is not free: two Vulkan calls), turned into
//! the step's two numbers by victory-mem's watermarks
//! ([`victory_mem::Budget::headroom`]): `pressure` (bytes to free, above the
//! high line) and `room` (bytes a grow may add, below the low line).
//!
//! The clock is a parameter ([`BudgetFeed::poll`]), so the sawtooth tests
//! drive it by hand; the real card passes [`now_ms`].

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use victory_mem::{Budget, Headroom, Watermarks};

/// The shortest time between two reads of the budget: about 4 a second.
pub(crate) const MIN_INTERVAL_MS: u64 = 250;

/// Milliseconds since the first call in this process (a monotonic clock).
pub(crate) fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// What the last read said.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reading {
    pub budget: Budget,
    pub headroom: Headroom,
}

struct State {
    /// When the figures were read (`None`: never).
    at_ms: Option<u64>,
    last: Reading,
}

/// A rate-limited reader of the budget.
pub(crate) struct BudgetFeed {
    read: Box<dyn Fn() -> Budget + Send + Sync>,
    marks: Watermarks,
    state: Mutex<State>,
}

impl BudgetFeed {
    pub(crate) fn new(read: Box<dyn Fn() -> Budget + Send + Sync>, marks: Watermarks) -> Self {
        BudgetFeed {
            read,
            marks,
            state: Mutex::new(State {
                at_ms: None,
                last: Reading::default(),
            }),
        }
    }

    /// The lines this feed judges by (Wave D's grow line sits between them).
    pub(crate) fn marks(&self) -> Watermarks {
        self.marks
    }

    /// The watermarks from `VICTORY_VK_RES_HIGH` and `VICTORY_VK_RES_LOW`
    /// (percent of the budget; a bad pair is the defaults, 90 and 84).
    pub(crate) fn marks_from_env() -> Watermarks {
        let get = |k: &str| std::env::var(k).ok();
        let (high, low) = (get("VICTORY_VK_RES_HIGH"), get("VICTORY_VK_RES_LOW"));
        match Watermarks::try_from_percent(high.as_deref(), low.as_deref()) {
            Some(marks) => marks,
            None => {
                tracing::warn!(
                    ?high,
                    ?low,
                    "vk texture residency: VICTORY_VK_RES_HIGH/LOW ignored (need 0 < low <= high <= 100)"
                );
                Watermarks::DEFAULT
            }
        }
    }

    /// The figures as of `now_ms`: the cached reading unless it is older than
    /// [`MIN_INTERVAL_MS`] (or there is none), then a fresh read. Takes only
    /// its own lock, and calls the reader under it (one reader at a time is
    /// the point: a second thread asking in the same instant gets the figures
    /// the first one just read).
    pub(crate) fn poll(&self, now_ms: u64) -> Reading {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.at_ms
            .is_none_or(|t| now_ms.wrapping_sub(t) >= MIN_INTERVAL_MS)
        {
            let budget = (self.read)();
            s.last = Reading {
                headroom: budget.headroom(&self.marks),
                budget,
            };
            s.at_ms = Some(now_ms);
        }
        s.last
    }
}
