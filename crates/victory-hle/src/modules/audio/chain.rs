//! Wave 20B (`VICTORY_W20B_BGCPU_OPT`, on): decoded audio kept by chain and
//! handed out again, bit for bit, for the Opus decoder (`apu.rs`) and the
//! XMA decoder (`audio.rs`).
//!
//! A stream's decoder state is a function of what it decoded since it
//! started (an Opus activation or reset; an XMA voice's first frame). So a
//! packet's samples depend only on its chain: the hash of the stream's start
//! and of every packet since, this one included. When a chain was decoded
//! before, its samples come out of the cache instead (runs 760 and 1027: in
//! steady play 82-89% of the title's Opus packets repeat a chain; it plays
//! ~160 streams at once, sound effects restarted 90-255 times a second).
//!
//! The stream's decoder is then behind: it has not decoded the packets the
//! cache handed out. [`Follow`] keeps them, and they are decoded (samples
//! thrown away) before the stream's next packet that is not in the cache, so
//! that packet decodes from the same state as without the cache. A sound
//! that repeats to its end never decodes again; one that diverges pays what
//! it would have paid, later.
//!
//! What it keeps: a chain is admitted on its second sighting (a set of the
//! chains seen once, two generations of [`SEEN_GENERATION`] each), so
//! one-off streams (speech, music) never push repeating sounds out; and the
//! oldest entry not used since its last pass goes first (a clock) once the
//! samples kept pass the cap. Run 764's plain FIFO at 64 MB held ~3 s of
//! audio and hit 23-34% against 88-94% possible; run 1027's LRU bound was
//! 46-56% at 256 MB.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Whether the cache is used now (the wave's switch; it flips by lap).
pub(crate) fn opt() -> bool {
    victory_gpu::w20b_bgcpu_opt()
}

/// The chain after `chain` with `bytes` (and `extra`, such as a bit count).
pub(crate) fn link(chain: u128, bytes: &[u8], extra: u64) -> u128 {
    let mut h = twox_hash::XxHash3_128::new();
    h.write(&chain.to_le_bytes());
    h.write(&extra.to_le_bytes());
    h.write(bytes);
    h.finish_128()
}

/// The CPU cycles this thread has run (`QueryThreadCycleTime`): not the
/// wall clock, which counts the time a below-normal thread was preempted.
fn thread_cycles() -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::GetCurrentThread;
        use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
        let mut cycles = 0u64;
        // SAFETY: our own thread's pseudo-handle and a local out value.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
        cycles
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// A decoder thread's packets for each one whose cycles are read. A reading
/// is two system calls, more than a packet out of the cache costs (12-23, a
/// kernel trace of the house: 0.37 ms of thread time a frame for the
/// readings, 3.3 ms for the decoders they measure).
const METERED_EVERY: u32 = 16;

/// The cycles of a packet, read for one in [`METERED_EVERY`] and counted for
/// all of them.
pub(crate) struct Meter(Option<u64>);

impl Meter {
    pub(crate) fn start() -> Meter {
        thread_local!(static PACKETS: Cell<u32> = const { Cell::new(0) });
        let n = PACKETS.get();
        PACKETS.set(n.wrapping_add(1));
        Meter(n.is_multiple_of(METERED_EVERY).then(thread_cycles))
    }

    /// The cycles since [`Self::start`] of all the packets this one stands
    /// for; 0 if it stands for none.
    pub(crate) fn cycles(self) -> u64 {
        self.0.map_or(0, |began| {
            thread_cycles().saturating_sub(began) * u64::from(METERED_EVERY)
        })
    }
}

/// Keys are hashes already: their low bits are the bucket.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
    fn write_u128(&mut self, v: u128) {
        self.0 = v as u64;
    }
}

type Keyed = BuildHasherDefault<KeyHasher>;

/// Chains seen once, per generation; ~5 MB a generation, about a minute
/// of the title's Opus packets.
const SEEN_GENERATION: usize = 1 << 19;

struct Entry<T> {
    data: Arc<[T]>,
    /// Handed out since the clock last passed it.
    used: bool,
}

const GIB: u64 = 1 << 30;
const MIB: usize = 1 << 20;
const LOW_FREE_BYTES: u64 = 4 * GIB;
const RECOVER_FREE_BYTES: u64 = 5 * GIB;
/// Critical low-RAM hysteresis for 16 GB PCs: trim APU/XMA caches down to a
/// quarter of their baseline (64 MiB / 32 MiB) below 1.5 GiB available RAM,
/// and recover above 2.5 GiB.
const CRITICAL_LOW_FREE_BYTES: u64 = 1536 * (MIB as u64);
const CRITICAL_RECOVER_FREE_BYTES: u64 = 2560 * (MIB as u64);
const TRIM_STEP_BYTES: usize = 64 * MIB;
const MEM_CHECK_INTERVAL_OFFERS: u64 = 256;
const MEM_CHECK_MIN_INTERVAL: Duration = Duration::from_secs(2);

fn scaled_default_mb(base_mb: usize, total_phys_bytes: u64) -> usize {
    if total_phys_bytes >= 60 * GIB {
        base_mb.saturating_mul(3)
    } else if total_phys_bytes >= 30 * GIB {
        base_mb.saturating_mul(2)
    } else if total_phys_bytes >= 22 * GIB {
        base_mb.saturating_mul(3) / 2
    } else {
        base_mb
    }
}

/// Floor cap (in MiB) under critical low-RAM pressure (< 1.5 GiB free):
/// a quarter of the baseline (64 MiB for APU 256 MiB, 32 MiB for XMA 128 MiB).
fn critical_floor_mb(base_mb: usize, max_mb: usize) -> usize {
    if max_mb == 0 {
        0
    } else {
        (base_mb / 4).max(1).min(max_mb)
    }
}

/// Next cache cap (bytes) given current cap, high-RAM ceiling `max_cap`,
/// normal baseline `base_cap`, critical low-RAM floor `critical_cap`, and
/// live available physical RAM `avail_bytes`.
fn target_cap_for_memory(
    cur_cap: usize,
    max_cap: usize,
    base_cap: usize,
    critical_cap: usize,
    avail_bytes: u64,
) -> usize {
    if max_cap <= critical_cap {
        return cur_cap;
    }
    if avail_bytes < CRITICAL_LOW_FREE_BYTES {
        critical_cap
    } else if avail_bytes < CRITICAL_RECOVER_FREE_BYTES {
        // Hysteresis between 1.5 and 2.5 GiB: never grow back from critical,
        // while still stepping down above `base_cap` on 24/32 GB+ systems.
        if cur_cap > base_cap {
            cur_cap.saturating_sub(TRIM_STEP_BYTES).max(base_cap)
        } else {
            cur_cap
        }
    } else if avail_bytes < LOW_FREE_BYTES {
        // Between 2.5 and 4 GiB: recover from critical up to `base_cap`, or
        // step down from `max_cap` toward `base_cap`.
        if cur_cap < base_cap {
            cur_cap.saturating_add(TRIM_STEP_BYTES).min(base_cap)
        } else if cur_cap > base_cap {
            cur_cap.saturating_sub(TRIM_STEP_BYTES).max(base_cap)
        } else {
            cur_cap
        }
    } else if avail_bytes < RECOVER_FREE_BYTES {
        // Hysteresis between 4 and 5 GiB: recover up to `base_cap` if below it,
        // otherwise stay put.
        if cur_cap < base_cap {
            cur_cap.saturating_add(TRIM_STEP_BYTES).min(base_cap)
        } else {
            cur_cap
        }
    } else {
        // >= 5 GiB free: recover smoothly up to `max_cap`.
        cur_cap.saturating_add(TRIM_STEP_BYTES).min(max_cap)
    }
}

#[cfg(windows)]
fn phys_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `m` is properly sized and writable.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ullAvailPhys, m.ullTotalPhys))
}

#[cfg(not(windows))]
fn phys_memory() -> Option<(u64, u64)> {
    None
}

struct Inner<T> {
    cap: usize,
    max_cap: usize,
    base_cap: usize,
    critical_cap: usize,
    offers_since_check: u64,
    last_mem_check: Option<Instant>,
    map: HashMap<u128, Entry<T>, Keyed>,
    clock: VecDeque<u128>,
    bytes: usize,
    seen: HashSet<u64, Keyed>,
    seen_old: HashSet<u64, Keyed>,
}

impl<T: Copy> Inner<T> {
    fn evict_to_cap(&mut self, retired: &mut Vec<Arc<[T]>>) -> usize {
        let before = self.bytes;
        while self.bytes > self.cap {
            let Some(old) = self.clock.pop_front() else {
                break;
            };
            match self.map.get_mut(&old) {
                Some(e) if e.used => {
                    e.used = false;
                    self.clock.push_back(old);
                }
                Some(_) => {
                    if let Some(e) = self.map.remove(&old) {
                        self.bytes -= size_of_val(&*e.data);
                        retired.push(e.data);
                    }
                }
                None => {}
            }
        }
        before.saturating_sub(self.bytes)
    }

    fn adjust_for_memory(
        &mut self,
        cap_env: &'static str,
        avail_bytes: u64,
        retired: &mut Vec<Arc<[T]>>,
    ) {
        let next = target_cap_for_memory(
            self.cap,
            self.max_cap,
            self.base_cap,
            self.critical_cap,
            avail_bytes,
        );
        if next == self.cap {
            return;
        }
        let shrinking = next < self.cap;
        self.cap = next;
        if shrinking {
            let freed = self.evict_to_cap(retired);
            if freed > 0 {
                tracing::info!(
                    cache = cap_env,
                    avail_mb = avail_bytes / (MIB as u64),
                    new_cap_mb = self.cap / MIB,
                    freed_mb = freed / MIB,
                    "audio decode cache trimmed for low free physical RAM"
                );
            }
        }
    }

    fn maybe_adjust_for_memory(&mut self, cap_env: &'static str, retired: &mut Vec<Arc<[T]>>) {
        if self.max_cap <= self.critical_cap {
            return;
        }
        let now = Instant::now();
        if self
            .last_mem_check
            .is_some_and(|t| now.saturating_duration_since(t) < MEM_CHECK_MIN_INTERVAL)
        {
            return;
        }
        self.last_mem_check = Some(now);
        if let Some((avail, _)) = phys_memory() {
            self.adjust_for_memory(cap_env, avail, retired);
        }
    }
}

/// One decoder kind's cache (see the module's notes).
pub(crate) struct Cache<T: Copy + 'static> {
    cap_env: &'static str,
    default_mb: usize,
    ram_scaled: bool,
    inner: Mutex<Option<Inner<T>>>,
    hits: AtomicU64,
    misses: AtomicU64,
    admitted: AtomicU64,
    replayed: AtomicU64,
}

/// Since the last [`Cache::take_stats`]: packets from the cache, packets
/// decoded, chains admitted, packets decoded again to catch up; and the
/// MB kept now.
pub(crate) struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub admitted: u64,
    pub replayed: u64,
    pub kept_mb: f64,
}

impl<T: Copy + 'static> Cache<T> {
    /// `cap_env`: the variable that sets the cap in MB (`0`: nothing kept).
    #[cfg(test)]
    pub(crate) const fn new(cap_env: &'static str, default_mb: usize) -> Self {
        Cache {
            cap_env,
            default_mb,
            ram_scaled: false,
            inner: Mutex::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            admitted: AtomicU64::new(0),
            replayed: AtomicU64::new(0),
        }
    }

    /// Like [`Self::new`], but scales `default_mb` (the <=16 GiB baseline)
    /// upward on 24/32/64 GiB+ machines and trims dynamically back toward
    /// `default_mb` if free physical RAM drops below 4 GiB.
    pub(crate) const fn new_ram_scaled(cap_env: &'static str, default_mb: usize) -> Self {
        Cache {
            cap_env,
            default_mb,
            ram_scaled: true,
            inner: Mutex::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            admitted: AtomicU64::new(0),
            replayed: AtomicU64::new(0),
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner<T>) -> R) -> R {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = guard.get_or_insert_with(|| {
            let total_phys = phys_memory().map_or(0, |(_, total)| total);
            let auto_mb = if self.ram_scaled {
                scaled_default_mb(self.default_mb, total_phys)
            } else {
                self.default_mb
            };
            let env_set = std::env::var(self.cap_env)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok());
            let mb = env_set.unwrap_or(auto_mb);
            let base_mb = if self.ram_scaled && env_set.is_none() {
                self.default_mb.min(mb)
            } else {
                mb
            };
            let critical_mb = if self.ram_scaled && env_set.is_none() {
                critical_floor_mb(self.default_mb, mb)
            } else {
                mb
            };
            tracing::info!(
                cap_mb = mb,
                base_mb,
                critical_mb,
                total_phys_gb = total_phys / GIB,
                "audio decode cache ({}; VICTORY_W20B_BGCPU_OPT)",
                self.cap_env
            );
            Inner {
                cap: mb << 20,
                max_cap: mb << 20,
                base_cap: base_mb << 20,
                critical_cap: critical_mb << 20,
                offers_since_check: 0,
                last_mem_check: None,
                map: HashMap::default(),
                clock: VecDeque::new(),
                bytes: 0,
                seen: HashSet::with_capacity_and_hasher(SEEN_GENERATION, Keyed::default()),
                seen_old: HashSet::default(),
            }
        });
        f(inner)
    }

    /// The samples of `key`'s chain, if kept.
    pub(crate) fn get(&self, key: u128) -> Option<Arc<[T]>> {
        let hit = self.with(|c| {
            c.map.get_mut(&key).map(|e| {
                e.used = true;
                Arc::clone(&e.data)
            })
        });
        if hit.is_some() {
            self.hits.fetch_add(1, Relaxed);
        }
        hit
    }

    /// `data` was just decoded for `key`'s chain: kept if the chain was seen
    /// before.
    pub(crate) fn offer(&self, key: u128, data: &[T]) {
        self.misses.fetch_add(1, Relaxed);
        let size = size_of_val(data);
        let mut retired = Vec::new();
        let admitted = self.with(|c| {
            if c.max_cap > c.critical_cap {
                c.offers_since_check = c.offers_since_check.wrapping_add(1);
                if c.offers_since_check
                    .is_multiple_of(MEM_CHECK_INTERVAL_OFFERS)
                {
                    c.maybe_adjust_for_memory(self.cap_env, &mut retired);
                }
            }
            if size == 0 || size > c.cap {
                return false;
            }
            let short = key as u64 ^ (key >> 64) as u64;
            if !c.seen.contains(&short) && !c.seen_old.contains(&short) {
                if c.seen.len() >= SEEN_GENERATION {
                    c.seen_old = std::mem::replace(
                        &mut c.seen,
                        HashSet::with_capacity_and_hasher(SEEN_GENERATION, Keyed::default()),
                    );
                }
                c.seen.insert(short);
                return false;
            }
            if c.map.contains_key(&key) {
                return false;
            }
            c.map.insert(
                key,
                Entry {
                    data: data.into(),
                    used: false,
                },
            );
            c.clock.push_back(key);
            c.bytes += size;
            c.evict_to_cap(&mut retired);
            true
        });
        drop(retired);
        if admitted {
            self.admitted.fetch_add(1, Relaxed);
        }
    }

    fn replayed(&self, n: usize) {
        self.replayed.fetch_add(n as u64, Relaxed);
    }

    pub(crate) fn take_stats(&self) -> Stats {
        let mut retired = Vec::new();
        let kept_mb = self.with(|c| {
            c.maybe_adjust_for_memory(self.cap_env, &mut retired);
            c.bytes as f64 / (1 << 20) as f64
        });
        drop(retired);
        Stats {
            hits: self.hits.swap(0, Relaxed),
            misses: self.misses.swap(0, Relaxed),
            admitted: self.admitted.swap(0, Relaxed),
            replayed: self.replayed.swap(0, Relaxed),
            kept_mb,
        }
    }
}

/// One stream's place in its chain: the chain so far (`None`: not followed
/// until the stream starts again) and the packets the cache handed out that
/// its decoder has not decoded.
#[derive(Default)]
pub(crate) struct Follow {
    pub chain: Option<u128>,
    behind: Vec<u8>,
    /// Per packet behind: its length in `behind` and its extra word.
    behind_at: Vec<(u32, u64)>,
}

impl Follow {
    /// The stream starts again from a fresh decoder state: followed from
    /// `seed` while the cache is `on`, else not.
    pub(crate) fn restart(&mut self, seed: u128, on: bool) {
        self.chain = on.then_some(seed);
        self.behind.clear();
        self.behind_at.clear();
    }

    /// The cache handed out `packet`'s samples: the decoder owes it.
    pub(crate) fn owe(&mut self, packet: &[u8], extra: u64, key: u128) {
        self.behind.extend_from_slice(packet);
        self.behind_at.push((packet.len() as u32, extra));
        self.chain = Some(key);
    }

    /// Feeds the decoder what it owes, through `decode`, before a decode of
    /// its own (or a flush); counted on `cache`.
    pub(crate) fn catch_up<T: Copy>(
        &mut self,
        cache: &Cache<T>,
        mut decode: impl FnMut(&[u8], u64),
    ) {
        if self.behind_at.is_empty() {
            return;
        }
        let mut at = 0;
        for &(len, extra) in &self.behind_at {
            let end = at + len as usize;
            decode(&self.behind[at..end], extra);
            at = end;
        }
        cache.replayed(self.behind_at.len());
        self.behind.clear();
        self.behind_at.clear();
    }

    /// The chain after `packet`, if followed and the cache is `on`.
    pub(crate) fn next(&self, packet: &[u8], extra: u64, on: bool) -> Option<u128> {
        self.chain.filter(|_| on).map(|c| link(c, packet, extra))
    }

    /// After the stream's own decode: the chain moves on to `key` (from
    /// [`Follow::next`]) when the decode succeeded, and is lost otherwise (a
    /// failed decode, or `key` is `None`: a lap with the cache off) until
    /// the stream starts again.
    pub(crate) fn decoded(&mut self, key: Option<u128>, ok: bool) {
        self.chain = key.filter(|_| ok);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decoder whose output depends on everything it decoded since its
    /// start, as Opus's and XMA's do.
    struct Fake(u64);

    impl Fake {
        fn decode(&mut self, packet: &[u8], extra: u64) -> Vec<i16> {
            for &b in packet {
                self.0 = self.0.wrapping_mul(0x100_0000_01b3) ^ u64::from(b);
            }
            self.0 = self.0.rotate_left(7) ^ extra;
            (0..8).map(|i| (self.0 >> (i * 8)) as i16).collect()
        }
    }

    /// Plays `script` (a restart before each sound) through `cache` with the
    /// switch at `on(step)`, as `apu.rs` and `audio.rs` drive [`Follow`].
    fn play(cache: &Cache<i16>, script: &[Vec<u8>], on: &dyn Fn(usize) -> bool) -> Vec<Vec<i16>> {
        let (mut follow, mut out) = (Follow::default(), Vec::new());
        for (step, sound) in script.chunks(6).enumerate() {
            let mut decoder = Fake(0);
            follow.restart(link(0, b"fake", 0), on(step));
            for (i, packet) in sound.iter().enumerate() {
                let on = on(step * 6 + i);
                let extra = packet.len() as u64;
                let key = follow.next(packet, extra, on);
                match key.and_then(|k| cache.get(k).map(|hit| (k, hit))) {
                    Some((k, hit)) => {
                        out.push(hit.to_vec());
                        follow.owe(packet, extra, k);
                    }
                    None => {
                        follow.catch_up(cache, |owed, extra| {
                            decoder.decode(owed, extra);
                        });
                        let pcm = decoder.decode(packet, extra);
                        follow.decoded(key, true);
                        if let Some(k) = key {
                            cache.offer(k, &pcm);
                        }
                        out.push(pcm);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn follow_catches_up_bit_for_bit() {
        // Sounds of 6 packets: some repeat whole, some share a start.
        let p = |n: u8| vec![n; 3 + n as usize % 5];
        let mut script = Vec::new();
        for round in 0..6u8 {
            for (start, split) in [(1u8, 6u8), (1, 3), (20, 6), (1, 4)] {
                for i in 0..6u8 {
                    let n = if i < split {
                        start + i
                    } else {
                        100 + round + i
                    };
                    script.push(p(n));
                }
            }
        }
        let reference = play(
            &Cache::new("VICTORY_TEST_CHAIN_CACHE_MB_UNSET", 0),
            &script,
            &|_| false,
        );
        for on in [
            &(|_| true) as &dyn Fn(usize) -> bool,
            &|s| s % 5 != 0,
            &|s| (s / 9) % 2 == 0,
        ] {
            let cache = Cache::new("VICTORY_TEST_CHAIN_CACHE_MB_UNSET", 1);
            assert_eq!(play(&cache, &script, on), reference);
            assert!(cache.take_stats().hits > 0);
        }
    }

    #[test]
    fn second_sighting_admits_and_the_clock_keeps_used_entries() {
        let cache = Cache::<f32>::new("VICTORY_TEST_CHAIN_CACHE_MB_UNSET", 1);
        let data = vec![0.5f32; 1 << 16]; // 256 KB: four fit in 1 MB
        cache.offer(1, &data);
        assert!(cache.get(1).is_none(), "first sighting is not kept");
        cache.offer(1, &data);
        assert!(cache.get(1).is_some(), "second sighting is kept");
        for k in 2..=4u128 {
            cache.offer(k, &data);
            cache.offer(k, &data);
        }
        // 1 used since; 2..4 not. Adding a fifth evicts 2, the oldest unused.
        let _ = cache.get(1);
        cache.offer(5, &data);
        cache.offer(5, &data);
        assert!(cache.get(1).is_some());
        assert!(cache.get(2).is_none());
        assert!(cache.get(5).is_some());
        let s = cache.take_stats();
        assert!(s.kept_mb <= 1.0);
    }

    #[test]
    fn scaled_default_mb_scales_with_physical_ram() {
        assert_eq!(scaled_default_mb(256, 0), 256);
        assert_eq!(scaled_default_mb(256, 16 * GIB), 256);
        assert_eq!(scaled_default_mb(256, 24 * GIB), 384);
        assert_eq!(scaled_default_mb(256, 32 * GIB), 512);
        assert_eq!(scaled_default_mb(256, 64 * GIB), 768);
        assert_eq!(scaled_default_mb(128, 32 * GIB), 256);
        assert_eq!(critical_floor_mb(256, 256), 64);
        assert_eq!(critical_floor_mb(128, 128), 32);
        assert_eq!(critical_floor_mb(256, 0), 0);
        assert_eq!(critical_floor_mb(1, 1), 1);
    }

    #[test]
    fn low_ram_trim_hysteresis_16gb_and_32gb_and_env_override() {
        let mb = |n: usize| n * MIB;
        let gb_m = |mib: u64| mib * (MIB as u64);

        // 16 GB PC APU cache: 256 MiB baseline, 64 MiB critical floor.
        assert_eq!(
            target_cap_for_memory(mb(256), mb(256), mb(256), mb(64), gb_m(2048)),
            mb(256),
            "above 1.5 GiB stays at 256 MiB"
        );
        assert_eq!(
            target_cap_for_memory(mb(256), mb(256), mb(256), mb(64), gb_m(1400)),
            mb(64),
            "below 1.5 GiB drops straight to 64 MiB"
        );
        assert_eq!(
            target_cap_for_memory(mb(64), mb(256), mb(256), mb(64), gb_m(2000)),
            mb(64),
            "hysteresis holds 64 MiB between 1.5 and 2.5 GiB"
        );
        assert_eq!(
            target_cap_for_memory(mb(64), mb(256), mb(256), mb(64), gb_m(2600)),
            mb(128),
            "above 2.5 GiB steps back up toward 256 MiB"
        );

        // 16 GB PC XMA cache: 128 MiB -> 32 MiB -> recovers above 2.5 GiB.
        assert_eq!(
            target_cap_for_memory(mb(128), mb(128), mb(128), mb(32), gb_m(1000)),
            mb(32)
        );
        assert_eq!(
            target_cap_for_memory(mb(32), mb(128), mb(128), mb(32), gb_m(2400)),
            mb(32)
        );
        assert_eq!(
            target_cap_for_memory(mb(32), mb(128), mb(128), mb(32), gb_m(2600)),
            mb(96)
        );

        // 32 GB PC APU cache: 512 MiB max, 256 MiB base, 64 MiB critical.
        assert_eq!(
            target_cap_for_memory(mb(512), mb(512), mb(256), mb(64), gb_m(3500)),
            mb(448),
            "< 4 GiB steps down toward 256 MiB"
        );
        assert_eq!(
            target_cap_for_memory(mb(512), mb(512), mb(256), mb(64), gb_m(1200)),
            mb(64),
            "< 1.5 GiB drops to critical floor"
        );
        assert_eq!(
            target_cap_for_memory(mb(64), mb(512), mb(256), mb(64), gb_m(3000)),
            mb(128),
            "2.5..4 GiB recovers toward base 256 MiB"
        );
        assert_eq!(
            target_cap_for_memory(mb(256), mb(512), mb(256), mb(64), gb_m(4500)),
            mb(256),
            "4..5 GiB holds at base 256 MiB"
        );
        assert_eq!(
            target_cap_for_memory(mb(256), mb(512), mb(256), mb(64), gb_m(5500)),
            mb(320),
            ">= 5 GiB recovers toward 512 MiB"
        );

        // Env override (max == base == critical): never trimmed even at 100 MiB free.
        assert_eq!(
            target_cap_for_memory(mb(100), mb(100), mb(100), mb(100), gb_m(100)),
            mb(100)
        );
    }

    #[test]
    fn adjust_for_memory_evicts_cached_entries_immediately() {
        let mut inner = Inner::<u8> {
            cap: 4 * MIB,
            max_cap: 4 * MIB,
            base_cap: 4 * MIB,
            critical_cap: MIB,
            offers_since_check: 0,
            last_mem_check: None,
            map: HashMap::default(),
            clock: VecDeque::new(),
            bytes: 0,
            seen: HashSet::default(),
            seen_old: HashSet::default(),
        };
        for k in 1..=4u128 {
            inner.map.insert(
                k,
                Entry {
                    data: vec![k as u8; MIB].into(),
                    used: false,
                },
            );
            inner.clock.push_back(k);
            inner.bytes += MIB;
        }
        let mut retired = Vec::new();
        inner.adjust_for_memory("VICTORY_TEST", 512 * (MIB as u64), &mut retired);
        assert_eq!(inner.cap, MIB);
        assert_eq!(inner.bytes, MIB);
        assert_eq!(retired.len(), 3);
    }
}
