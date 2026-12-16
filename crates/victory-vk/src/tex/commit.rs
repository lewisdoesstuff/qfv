//! Whether a class A texture's bytes are all committed before the CPU
//! reads them (main 12-12, runs 2182/2183: a detile read past a small class
//! A block at 0x100000000 into reserved or unmapped memory).
//!
//! W43 (`VICTORY_VK_CLASS_A_FAST_COMMIT`, on; `=0` off): the question was one
//! `VirtualQuery` per region the texture spans, on every class A upload.
//! Windows answers it by walking the page tables from the address to the
//! end of the run of pages in the same state, which inside the title's
//! multi-GB committed pools took 20-27 ms a call (run 2348, F0 `prep_split`:
//! `A[d]` 5.5 s over 276 uploads of one 2560x1440 texture, while hashing all
//! its bytes took 0.46 s). Now, in order:
//! 1. **read whole**: this same call has just read every byte of the
//!    texture (its pre-hash or fused hash of whole subresources), so they
//!    are committed ([`read_covers`]);
//! 2. **table**: one span of [`victory_mem::committed`] (the commits the
//!    runtime saw, less every decommit, release or protection it saw) holds
//!    them all;
//! 3. **OS**: else Windows is asked, as before (memory committed some way
//!    the table never saw, or run 2182's texture past its block).
//!
//! Off, every check asks Windows.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_mem::Range;

/// How a check was answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// Nothing to check.
    Empty,
    /// The call read every byte already.
    ReadWhole,
    /// [`victory_mem::committed`] holds it.
    Table,
    /// `VirtualQuery` (or the platform's answer).
    Os,
}

/// Checks answered `[read whole, table, OS]` since the last [`take_ways`].
static WAYS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `[read whole, table, OS]` answers since the last call.
pub(crate) fn take_ways() -> [u64; 3] {
    std::array::from_fn(|i| WAYS[i].swap(0, Ordering::Relaxed))
}

/// Whether `[address, address + len)` is committed memory all through, by
/// asking the OS (one `VirtualQuery` per region it spans; Linux has no such
/// question: true). Not cached here (H32: [`os_committed_cached`], which the
/// check uses, caches what it may; this one is the tests').
#[cfg(test)]
pub(crate) fn os_committed(address: u64, len: u64) -> bool {
    os_query(address, len).0
}

/// The OS's answer for `[address, address + len)`: committed all through,
/// and (H32) all of it private and readable (the verified cache's admission
/// asks it), plus the first region's allocation base and size (diagnostics).
fn os_query(address: u64, len: u64) -> (bool, bool, u64, u64) {
    if len == 0 {
        return (true, false, 0, 0);
    }
    let end = address.saturating_add(len);
    let mut at = address;
    let (mut private, mut first) = (true, None);
    while at < end {
        let Some(r) = victory_mem::platform::region_of(at) else {
            // No answer (Linux): the module's contract stands.
            return (cfg!(not(windows)), false, 0, 0);
        };
        if !r.committed || r.size == 0 {
            return (false, false, r.alloc_base, r.size);
        }
        private &= r.private && r.readable;
        first.get_or_insert((r.alloc_base, r.size));
        at = r.base.saturating_add(r.size);
    }
    let (base, region_size) = first.unwrap_or((0, 0));
    (true, private, base, region_size)
}

/// H32 (`VICTORY_VK_COMMIT_CACHE`, on; `=0` off): [`os_committed`], and a
/// yes is cached in [`victory_mem::committed`]'s verified cache when its
/// generation rule allows (no decommit, release, unmap or unreadable
/// protection the runtime sees started or ended while the OS was asked, and
/// the bytes are private memory inside one of the title's own
/// reservations). A yes inside memory the runtime cannot see go is never
/// cached; the first such allocations are named once (`untracked`).
pub(crate) fn os_committed_cached(address: u64, len: u64) -> bool {
    let mut base = 0;
    let mut region_size = 0;
    let mut priv_read = false;
    let (ok, why) = victory_mem::committed::verify_with(address, len, |a, l| {
        let (ok, private, b, rsz) = os_query(a, l);
        base = b;
        region_size = rsz;
        priv_read = private;
        (ok, private)
    });
    if why == Some(victory_mem::committed::Refused::Untracked) {
        note_untracked(address, len, base, region_size, priv_read);
    }
    ok
}

/// The first few allocations the cache refused as untracked, named once
/// each (H32: where class A sources live that no tracked region holds).
fn note_untracked(address: u64, len: u64, alloc_base: u64, region_size: u64, priv_read: bool) {
    static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    const MOST: usize = 16;
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= MOST || seen.contains(&alloc_base) {
        return;
    }
    seen.push(alloc_base);
    tracing::info!(
        address = format_args!("{address:#x}"),
        len,
        alloc_base = format_args!("{alloc_base:#x}"),
        region_size,
        priv_read,
        n = seen.len(),
        "vk h32 commit cache: a class A source the OS says is committed, outside the title's tracked reservations (or not private and readable): not cached"
    );
}

/// Whether the ranges `read` (title bytes this call read in full) together
/// hold every byte of `[base, base + size)` (empty: true).
pub(crate) fn read_covers(base: u64, size: u64, read: &[Range]) -> bool {
    if size == 0 {
        return true;
    }
    let Some(end) = base.checked_add(size) else {
        return false;
    };
    let mut rs: Vec<(u64, u64)> = read
        .iter()
        .filter(|r| r.end > r.start)
        .map(|r| (r.start, r.end))
        .collect();
    rs.sort_unstable();
    let mut at = base;
    for (s, e) in rs {
        if s > at {
            break;
        }
        at = at.max(e);
        if at >= end {
            return true;
        }
    }
    at >= end
}

/// The check's order (module docs), with its sources given: `fast` the
/// switch, `read_whole` whether this call read every byte, `table` and `os`
/// the two questions. The OS is asked only when nothing before answered
/// yes; off, only the OS is asked.
pub(crate) fn decide(
    fast: bool,
    read_whole: impl FnOnce() -> bool,
    address: u64,
    len: u64,
    table: impl FnOnce(u64, u64) -> bool,
    os: impl FnOnce(u64, u64) -> bool,
) -> (bool, Way) {
    if len == 0 {
        return (true, Way::Empty);
    }
    if fast {
        if read_whole() {
            return (true, Way::ReadWhole);
        }
        if table(address, len) {
            return (true, Way::Table);
        }
    }
    (os(address, len), Way::Os)
}

/// Whether a class A texture's `[address, address + len)` is all committed,
/// `read` being the ranges this call read in full so far ([`decide`];
/// counted in [`take_ways`]). H32: the table's question is also put to the
/// verified cache (its hits count as table answers in `qk`, and apart in
/// `qc`), and the OS's yes is cached when it may be
/// ([`os_committed_cached`]).
pub(crate) fn class_a_committed(address: u64, len: u64, read: &[Range]) -> bool {
    let (ok, way) = decide(
        victory_mem::committed::enabled(),
        || read_covers(address, len, read),
        address,
        len,
        |a, l| {
            victory_mem::committed::known_committed(a, l)
                || victory_mem::committed::verified_committed(a, l)
        },
        os_committed_cached,
    );
    let slot = match way {
        Way::Empty => None,
        Way::ReadWhole => Some(0),
        Way::Table => Some(1),
        Way::Os => Some(2),
    };
    if let Some(i) = slot {
        WAYS[i].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn r(start: u64, end: u64) -> Range {
        Range { start, end }
    }

    #[test]
    fn read_covers_only_every_byte_of_the_texture() {
        let base = 0x10_0000u64;
        let size = 0x3_0000u64;
        // One subresource read whole: the whole texture (m1).
        assert!(read_covers(base, size, &[r(base, base + size)]));
        // Longer than the texture is fine.
        assert!(read_covers(
            base,
            size,
            &[r(base - 0x10, base + size + 0x10)]
        ));
        // Several, out of order, touching or overlapping.
        assert!(read_covers(
            base,
            size,
            &[
                r(base + 0x2_0000, base + size),
                r(base, base + 0x1_0000),
                r(base + 0x8000, base + 0x2_0000),
            ]
        ));
        // Mip 0 of a texture with more mips: not every byte.
        assert!(!read_covers(base, size, &[r(base, base + 0x2_0000)]));
        // A gap in the middle (a mip not read).
        assert!(!read_covers(
            base,
            size,
            &[r(base, base + 0x1_0000), r(base + 0x1_1000, base + size)]
        ));
        // Starting after the base.
        assert!(!read_covers(base, size, &[r(base + 1, base + size)]));
        // Nothing read; empty ranges count for nothing.
        assert!(!read_covers(base, size, &[]));
        assert!(!read_covers(base, size, &[r(base, base)]));
        // An empty texture needs nothing; one past the address space fails.
        assert!(read_covers(base, 0, &[]));
        assert!(!read_covers(u64::MAX - 4, 16, &[r(0, u64::MAX)]));
    }

    #[test]
    fn decide_asks_the_os_only_when_nothing_before_says_yes() {
        fn os_says(asked: &Cell<u32>, ok: bool) -> impl FnOnce(u64, u64) -> bool + '_ {
            move |_, _| {
                asked.set(asked.get() + 1);
                ok
            }
        }
        let asked = Cell::new(0u32);
        let os = |ok: bool| os_says(&asked, ok);
        // Read whole: neither the table nor the OS is asked.
        let tabled = Cell::new(false);
        let d = decide(
            true,
            || true,
            0x1000,
            0x1000,
            |_, _| {
                tabled.set(true);
                true
            },
            os(false),
        );
        assert_eq!(d, (true, Way::ReadWhole));
        assert!(!tabled.get());
        assert_eq!(asked.get(), 0);
        // In the table.
        let d = decide(true, || false, 0x1000, 0x1000, |_, _| true, os(false));
        assert_eq!(d, (true, Way::Table));
        assert_eq!(asked.get(), 0);
        // Not known: the OS says, yes or no (run 2182's texture: no).
        let d = decide(true, || false, 0x1000, 0x1000, |_, _| false, os(true));
        assert_eq!(d, (true, Way::Os));
        let d = decide(true, || false, 0x1000, 0x1000, |_, _| false, os(false));
        assert_eq!(d, (false, Way::Os));
        assert_eq!(asked.get(), 2);
        // Off (`VICTORY_VK_CLASS_A_FAST_COMMIT=0`): only the OS, even when
        // the call read everything and the table holds it.
        let d = decide(false, || true, 0x1000, 0x1000, |_, _| true, os(false));
        assert_eq!(d, (false, Way::Os));
        assert_eq!(asked.get(), 3);
        // Nothing to check.
        let d = decide(true, || false, 0x1000, 0, |_, _| false, os(false));
        assert_eq!(d, (true, Way::Empty));
        assert_eq!(asked.get(), 3);
    }

    /// The table path end to end with the real table and OS question: a
    /// span noted (the address is mapped by no one), a texture inside it is
    /// answered by the table; one running past it (run 2182) goes to the
    /// OS, which on Windows says no; once the span is gone, the OS answers.
    #[test]
    fn a_noted_span_answers_and_a_texture_past_it_goes_to_the_os() {
        if !victory_mem::committed::enabled() {
            return;
        }
        let at = 0x7d00_0000_0000u64;
        let ask = |a: u64, l: u64| {
            decide(
                true,
                || false,
                a,
                l,
                victory_mem::committed::known_committed,
                os_committed,
            )
        };
        victory_mem::committed::note_committed(at, 0x2_0000, 0x04);
        assert_eq!(ask(at + 0x100, 0x1_0000), (true, Way::Table));
        assert_eq!(ask(at, 0x40_0000), (cfg!(not(windows)), Way::Os));
        drop(victory_mem::committed::going(at + 0x1_0000, 0x10));
        assert_eq!(ask(at + 0x100, 0x1_0000), (cfg!(not(windows)), Way::Os));
        assert_eq!(ask(at, 0x1_0000), (true, Way::Table));
        drop(victory_mem::committed::going(at, 0x2_0000));
        assert_eq!(ask(at, 0x1_0000), (cfg!(not(windows)), Way::Os));
    }

    /// H32: the OS's yes for memory no tracked title region holds (this
    /// test's own heap buffer) is never cached; the answer is the OS's.
    #[test]
    fn heap_memory_is_answered_but_never_cached() {
        let v = vec![1u8; 0x2_0000];
        let at = v.as_ptr() as u64;
        assert!(os_committed_cached(at, v.len() as u64));
        assert!(!victory_mem::committed::verified_committed(
            at,
            v.len() as u64
        ));
    }

    /// A buffer of our own, unknown to the table, is answered by the OS.
    #[test]
    fn heap_memory_unknown_to_the_table_is_asked_of_the_os() {
        let v = vec![1u8; 0x2_0000];
        let at = v.as_ptr() as u64;
        assert!(os_committed(at, v.len() as u64));
        assert!(class_a_committed(at, v.len() as u64, &[]));
        // Read whole by the call: answered without either question.
        assert!(class_a_committed(
            at,
            v.len() as u64,
            &[Range {
                start: at,
                end: at + v.len() as u64
            }]
        ));
    }
}
