//! Root CBV binds by address alignment and size, for Fix 2 (Scarlett lab
//! REPORT item 2: root CBVs bound as real uniform buffers, which need their
//! offset on `minUniformBufferOffsetAlignment`, 64 on NVIDIA, where the
//! console's rows are only 16-byte aligned). Counts only; nothing changes.
//!
//! Each render thread counts in a thread-local array and folds it into the
//! shared totals every [`FOLD`] binds (no shared cache line per bind);
//! `descriptor`'s 10 s block takes them ([`take_line`]) for
//! `vk root_cbv alignment (10 s): ...`, `binds=0` included (the title's hot
//! programs have no root CBVs). A thread's last unfolded binds land in a
//! later window.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Binds a thread counts before it folds them in.
const FOLD: u64 = 256;

/// The counters: binds; title VA aligned to 256, 64, 32, 16 bytes (each
/// includes the coarser ones), off 16; host address on 64; shader adds the
/// view's bias; size known and in <= 256 B, <= 4 KiB, <= 16 KiB, < 64 KiB,
/// 64 KiB (the D3D12 cap, or more left in the buffer); size unknown; summed
/// known size in bytes.
const NAMES: [&str; 15] = [
    "binds",
    "va_a256",
    "va_a64",
    "va_a32",
    "va_a16",
    "va_off16",
    "host_a64",
    "biased",
    "le256",
    "le4k",
    "le16k",
    "lt64k",
    "full64k",
    "size_unknown",
    "size_sum",
];
const N: usize = NAMES.len();

static TOTALS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// Title root-parameter slots seen (bit per slot below 64) in the window.
static SLOTS: AtomicU64 = AtomicU64::new(0);

std::thread_local! {
    static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
    static LOCAL_SLOTS: Cell<u64> = const { Cell::new(0) };
}

/// One root CBV bind: the title's address, the host address it is bound at
/// (before `root_cbv_at`), the title's root slot, the bytes it names when its
/// buffer is known (at most 64 KiB), and whether the shader adds the bias.
pub(crate) fn note(address: u64, host: u64, slot: u8, size: Option<u64>, biased: bool) {
    let mut fold = false;
    LOCAL.with(|c| {
        let add = |k: usize, v: u64| c[k].set(c[k].get() + v);
        add(0, 1);
        add(1, u64::from(address & 255 == 0));
        add(2, u64::from(address & 63 == 0));
        add(3, u64::from(address & 31 == 0));
        add(4, u64::from(address & 15 == 0));
        add(5, u64::from(address & 15 != 0));
        add(6, u64::from(host & 63 == 0));
        add(7, u64::from(biased));
        match size {
            Some(s) => {
                let k = match s {
                    0..=256 => 8,
                    257..=4096 => 9,
                    4097..=16384 => 10,
                    16385..=65535 => 11,
                    _ => 12,
                };
                add(k, 1);
                add(14, s);
            }
            None => add(13, 1),
        }
        fold = c[0].get() >= FOLD;
    });
    if slot < 64 {
        LOCAL_SLOTS.with(|s| s.set(s.get() | 1 << slot));
    }
    if fold {
        fold_in();
    }
}

/// This thread's counts into the totals.
fn fold_in() {
    LOCAL.with(|c| {
        for (k, cell) in c.iter().enumerate() {
            let v = cell.replace(0);
            if v != 0 {
                TOTALS[k].fetch_add(v, Relaxed);
            }
        }
    });
    SLOTS.fetch_or(LOCAL_SLOTS.with(|s| s.replace(0)), Relaxed);
}

/// The window's text (its counts start again): `vk root_cbv alignment
/// (10 s): {this}`.
pub(crate) fn take_line() -> String {
    let t: Vec<u64> = TOTALS.iter().map(|a| a.swap(0, Relaxed)).collect();
    line(&t, SLOTS.swap(0, Relaxed))
}

/// The line's text for one window's counts.
fn line(t: &[u64], slots: u64) -> String {
    let binds = t[0];
    if binds == 0 {
        return "binds=0".into();
    }
    let pct = |v: u64| v as f64 * 100.0 / binds as f64;
    let mut parts: Vec<String> = Vec::new();
    for (k, name) in NAMES.iter().enumerate() {
        match k {
            0 | 14 => {}
            _ => parts.push(format!("{name}={} ({:.1}%)", t[k], pct(t[k]))),
        }
    }
    let known = binds - t[13];
    let avg = t[14].checked_div(known).unwrap_or(0);
    let list: Vec<String> = (0..64)
        .filter(|s| slots >> s & 1 != 0)
        .map(|s| s.to_string())
        .collect();
    format!(
        "binds={binds} {} avg_size={avg}B slots={} [{}]",
        parts.join(" "),
        slots.count_ones(),
        list.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_each_bucket() {
        let mut t = vec![0u64; N];
        assert_eq!(line(&t, 0), "binds=0");
        t[0] = 4;
        t[2] = 1;
        t[4] = 3;
        t[5] = 1;
        t[8] = 2;
        t[13] = 2;
        t[14] = 300;
        let l = line(&t, 0b1010);
        assert!(l.starts_with("binds=4 "), "{l}");
        assert!(l.contains("va_a64=1 (25.0%)"), "{l}");
        assert!(l.contains("va_off16=1 (25.0%)"), "{l}");
        assert!(l.contains("size_unknown=2 (50.0%)"), "{l}");
        assert!(l.contains("avg_size=150B"), "{l}");
        assert!(l.ends_with("slots=2 [1,3]"), "{l}");
    }
}
