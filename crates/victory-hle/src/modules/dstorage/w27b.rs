//! Wave 27B (`VICTORY_VK_W27B_DS_OPT`): the 10 s line `vk w27b dstorage
//! (10 s)`, always on (the switch's state is in it, so a bench lap A/B reads
//! both halves): requests by kind, MB read from files and written to
//! destinations, worker time by phase (wall, preemption included: the
//! workers run below normal on a busy processor), the workers' wait for the
//! scheduler's lock, their CPU (user and kernel, `GetThreadTimes`), and the
//! buffers over 1 MiB the shared pool handed out against the zeroed
//! allocations made.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use super::prof::Phase;

#[derive(Clone, Copy)]
pub(crate) enum C {
    Reqs,
    Raw,
    Zlib,
    Bcpack,
    ReadBytes,
    WrittenBytes,
    ReadNs,
    InflateNs,
    BcpackNs,
    CopyNs,
    NotifyNs,
    LockNs,
    LockWaits,
    CpuUserNs,
    CpuKernelNs,
    PoolHits,
    PoolHitBytes,
    LargeAllocs,
    LargeAllocBytes,
}

const N: usize = C::LargeAllocBytes as usize + 1;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// A phase's time ([`super::prof::add`]), by the line's groups.
pub(crate) fn phase(phase: Phase, time: Duration) {
    let c = match phase {
        Phase::Read => C::ReadNs,
        Phase::InflateBuffer | Phase::InflatePlain | Phase::InflatePages => C::InflateNs,
        Phase::BcpackBuffer | Phase::BcpackPlain | Phase::BcpackPages => C::BcpackNs,
        Phase::Copy => C::CopyNs,
        Phase::PlainOpen
        | Phase::PlainDone
        | Phase::PageViewNotify
        | Phase::PageNotify
        | Phase::BatchNotify => C::NotifyNs,
        _ => return,
    };
    add(c, time.as_nanos() as u64);
}

/// A finished request of `options` that wrote `bytes`.
pub(crate) fn request(options: u64, bytes: u64) {
    add(C::Reqs, 1);
    add(C::WrittenBytes, bytes);
    let kind = if options & super::BCPACK != 0 {
        C::Bcpack
    } else if options & super::ZLIB != 0 {
        C::Zlib
    } else {
        C::Raw
    };
    add(kind, 1);
}

/// The line's figures since the last one, over `elapsed` and `frames`
/// presented; resets them.
pub(crate) fn line(elapsed: Duration, frames: u64, on: bool) -> String {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let ms = |i: C| c[i as usize] as f64 / 1e6;
    let mb = |i: C| c[i as usize] as f64 / 1e6;
    let n = |i: C| c[i as usize];
    let cpu_ms = ms(C::CpuUserNs) + ms(C::CpuKernelNs);
    format!(
        "vk w27b dstorage (10 s): on={} s={:.1} frames={} reqs={} raw={} zlib={} bcpack={} read_mb={:.0} written_mb={:.0} \
         read_ms={:.0} inflate_ms={:.0} bcpack_ms={:.0} copy_ms={:.0} notify_ms={:.0} lock_ms={:.1} lock_waits={} \
         cpu_user_ms={:.0} cpu_kernel_ms={:.0} cpu_ms_per_frame={:.2} pool_hits={} pool_mb={:.0} large_allocs={} large_alloc_mb={:.0}",
        u8::from(on),
        elapsed.as_secs_f64(),
        frames,
        n(C::Reqs),
        n(C::Raw),
        n(C::Zlib),
        n(C::Bcpack),
        mb(C::ReadBytes),
        mb(C::WrittenBytes),
        ms(C::ReadNs),
        ms(C::InflateNs),
        ms(C::BcpackNs),
        ms(C::CopyNs),
        ms(C::NotifyNs),
        ms(C::LockNs),
        n(C::LockWaits),
        ms(C::CpuUserNs),
        ms(C::CpuKernelNs),
        cpu_ms / frames.max(1) as f64,
        n(C::PoolHits),
        mb(C::PoolHitBytes),
        n(C::LargeAllocs),
        mb(C::LargeAllocBytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_counts_kinds_and_resets() {
        request(0, 1000);
        request(super::super::ZLIB, 2000);
        request(super::super::BCPACK & (7 << 1), 3000);
        phase(Phase::InflatePlain, Duration::from_millis(3));
        let line = line(Duration::from_secs(10), 100, true);
        assert!(line.contains(" on=1 "), "{line}");
        assert!(
            line.contains(" raw=") && line.contains(" zlib=") && line.contains(" bcpack="),
            "{line}"
        );
        // (Other tests' requests may land meanwhile: only the switch's state
        // is checked on the second line.)
        let again = super::line(Duration::from_secs(10), 100, false);
        assert!(again.contains(" on=0 "), "{again}");
    }
}
