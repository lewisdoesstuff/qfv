//! How much of the title's block arena is in use: a figure for the log, no
//! change to the title.
//!
//! At start the title takes one arena of write-combined memory, committed
//! whole, for blocks that its CPU writes and its card reads. QFV gives it card
//! memory of the same size (`victory-gpu`'s class C, about 2.2 GiB), used or
//! not. If much of it is never used, that memory could be bound as the
//! title's allocator hands it out.
//!
//! `VICTORY_LOG_BLOCK_ARENA=1` answers that: a line every 10 s with
//! `used_mb / size_mb` and the peak, from the allocator's own counters. A
//! thread looks at them ten times a second for the peak. Nothing of this
//! exists without the switch.
//!
//! What it cannot say is how the free bytes lie: they are the most that could
//! be won, since blocks that are spread out keep whole pages.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "block-arena",
    switch: "VICTORY_LOG_BLOCK_ARENA",
    class: Class::Probe,
    what: "how much of the title's 2.2 GB block arena is in use",
    plan,
    live: None,
    report: Some(report),
};

/// The arena's allocator: its table of functions first.
const ARENA: usize = 0x71C_2808;
const TABLE: usize = 0x618_83A0;
/// The arena's bytes, as the constructor was given them; the allocator's
/// used bytes and size.
const WHOLE: usize = 0x30;
const USED: usize = 0x58;
const SIZE: usize = 0x60;

/// The code that says where those are: the start-up that names the object,
/// its constructor (table, bytes), the lower constructor (used = 0, size), and
/// the title's own "used" and "left".
const SAYS: [(&str, usize, &[u8]); 6] = [
    (
        "block arena made", // lea r12, [rip+arena]
        0x1E1_D522,
        &[0x4C, 0x8D, 0x25, 0xDF, 0x52, 0x3A, 0x05],
    ),
    (
        "block arena table", // lea rax, [rip+table] ; mov [rsi], rax
        0x5B1_A7F1,
        &[0x48, 0x8D, 0x05, 0xA8, 0xDB, 0x66, 0x00, 0x48, 0x89, 0x06],
    ),
    (
        "block arena bytes", // mov [rsi+30h], rdi
        0x5B1_A824,
        &[0x48, 0x89, 0x7E, 0x30],
    ),
    (
        "block arena counters", // mov [rsi+20h], rax ; mov [rsi+28h], rbx
        0x554_F721,
        &[0x48, 0x89, 0x46, 0x20, 0x48, 0x89, 0x5E, 0x28],
    ),
    (
        "allocator: used", // mov rax, [rcx+58h] ; ret
        0x50E_4F70,
        &[0x48, 0x8B, 0x41, 0x58, 0xC3],
    ),
    (
        "allocator: left", // mov rax, [rcx+60h] ; sub rax, [rcx+58h] ; ret
        0x78_AFF0,
        &[0x48, 0x8B, 0x41, 0x60, 0x48, 0x2B, 0x41, 0x58, 0xC3],
    ),
];

const MB: u64 = 1 << 20;

static PEAK: AtomicU64 = AtomicU64::new(0);

/// Checks that the counters are where they are read, and changes nothing.
fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    for (what, at, code) in SAYS {
        d.relies_on(what, at, code)?;
    }
    Ok("a line every 10 s, nothing changed".into())
}

/// The arena's used bytes and size, once it is there.
fn counters() -> Option<(u64, u64)> {
    let read = |at| {
        // SAFETY: aligned words of the title's data, which stays mapped.
        unsafe { (*(title(at) as *const AtomicU64)).load(Relaxed) }
    };
    let made = read(ARENA) == title(TABLE) as u64;
    let (used, size) = (read(ARENA + USED), read(ARENA + SIZE));
    sane(made, used, size, read(ARENA + WHOLE)).then_some((used, size))
}

/// Whether the figures can be what they are taken for.
fn sane(made: bool, used: u64, size: u64, whole: u64) -> bool {
    made && size != 0 && size == whole && used <= size
}

fn look() -> Option<(u64, u64)> {
    let (used, size) = counters()?;
    PEAK.fetch_max(used, Relaxed);
    Some((used, size))
}

fn report() -> String {
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("block-arena".into())
            .spawn(|| {
                loop {
                    look();
                    std::thread::sleep(Duration::from_millis(100));
                }
            });
    });
    look().map_or("not made yet".into(), |(used, size)| {
        line(used, size, PEAK.load(Relaxed))
    })
}

fn line(used: u64, size: u64, peak: u64) -> String {
    format!(
        "used_mb={} size_mb={} peak_mb={} never_used_mb={}",
        used / MB,
        size / MB,
        peak / MB,
        size.saturating_sub(peak) / MB
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_what_was_never_used() {
        assert_eq!(
            line(1_000 * MB, 2_199 * MB, 1_500 * MB),
            "used_mb=1000 size_mb=2199 peak_mb=1500 never_used_mb=699"
        );
    }

    #[test]
    fn other_figures_are_not_believed() {
        assert!(sane(true, 5, 10, 10) && sane(true, 10, 10, 10));
        assert!(!sane(false, 5, 10, 10), "not made");
        assert!(!sane(true, 0, 0, 0), "not made whole");
        assert!(!sane(true, 11, 10, 10) && !sane(true, 5, 10, 12));
    }
}
