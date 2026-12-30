//! SPIR-V kept for later pipelines without holding its words in memory
//! (`VICTORY_VK_SPIRV_DROP`, on by default; `=0` keeps every stage's words
//! for the life of its pipelines, as before).
//!
//! **Why.** A heap profile of a 4K city drive (12-19, `vice-city-drive`,
//! af4e4cabf) had 1.8 GB of live SPIR-V from `vkpipe::convert` and 0.18 GB
//! from its guard-simplified variants, for ~7,300 pipelines, on a PC with
//! 0.4-0.7 GB of RAM free for the whole drive. A graphics PSO holds its
//! stages' words for state variants it may still be drawn with, and the
//! compile pool holds a compute or monolithic graphics job's for the day its
//! evicted pipeline is made again. Both are rare after the pipelines exist,
//! and every one of those stages is an entry of the translation cache
//! ([`super::cache`]) on disk already.
//!
//! **How.** A stage whose words can be read again has an [`Origin`]: the
//! cache and the key its final words are stored under ([`set_origin`], by
//! the converter, once the entry is known to be there). A [`Kept`] of such a
//! stage holds the words strongly while it is in use and for
//! [`COOL_FRAMES`] frames after ([`cool`], from the compile pool's frame
//! tick); after that only weakly, and [`Kept::get`] reads the entry again
//! (checksummed, as any cache read) if no one else still has them. Stages
//! with no origin (tests, a failed cache write) are held as before. All the
//! handles of one cache key share one holder.
//!
//! **Who reads** (`VICTORY_VK_PIPE_ASYNC_READ`, [`async_read`]). A first
//! bind long after the pipeline's creation finds its words let go. Run 3031:
//! the recording thread read them itself, and Windows Defender's scan of each
//! file as it was opened took 8.9 ms on average, vertex and pixel one after
//! the other. The compile pool's readers do it now
//! (`super::pipeline`'s `words`), and a recording asks with [`Kept::ready`],
//! which neither reads nor waits for a read.
//!
//! A read that fails (the entry was deleted while the game ran) is an error
//! to the caller: the pipeline is not made, said once per key.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, TryLockError, Weak};
use std::time::Duration;

use super::cache::{Cache, Key};
use super::layout::Spirv;
use crate::error::{Error, Result};

/// Frames a stage's words stay held after their last use (about ten to
/// twenty seconds of play: a PSO's first draws and its state variants come
/// in a burst after it is made).
pub const COOL_FRAMES: u64 = 600;

/// Compressed in-RAM SPIR-V cache budget in bytes (`VICTORY_VK_SPIRV_MEM_MB`,
/// default `640` MiB; `0` / `off`: drop cold stages to disk as before).
///
/// Cold stages are LZ4-compressed in RAM instead of dropped to disk (~2.5x
/// ratio, so 640 MiB holds ~1.6 GiB of raw SPIR-V — every shader in a full
/// city drive). Re-using a cooled stage decompresses in ~20 us in RAM
/// instead of triggering a disk `fs::read` + Windows Defender `WdFilter`
/// scan (5-15 ms per shader, 2.3-5.3 s of `word_waits` per 2-minute drive).
pub fn mem_budget_bytes() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        let mb = match std::env::var("VICTORY_VK_SPIRV_MEM_MB")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("off") => 0u64,
            Some(v) => v.parse::<u64>().unwrap_or(640),
            None => 640,
        };
        mb.min(4096) << 20
    })
}

enum ZipJob {
    Stage(Arc<Inner>, Arc<Spirv>),
    Flush(std::sync::mpsc::SyncSender<()>),
}

static ZIP_TX: OnceLock<Option<std::sync::mpsc::SyncSender<ZipJob>>> = OnceLock::new();

/// Dedicated low-priority background thread (`vk-spirv-zip`) that compresses
/// cooled SPIR-V stages off the frame thread (`vk-pipe-submit`), so `cool()`
/// takes <0.1 ms instead of 30-35 ms bursts during gameplay.
fn zip_sender() -> Option<&'static std::sync::mpsc::SyncSender<ZipJob>> {
    ZIP_TX
        .get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<ZipJob>(2048);
            std::thread::Builder::new()
                .name("vk-spirv-zip".into())
                .spawn(move || {
                    crate::background_thread();
                    while let Ok(job) = rx.recv() {
                        let (inner, s) = match job {
                            ZipJob::Stage(inner, s) => (inner, s),
                            ZipJob::Flush(done) => {
                                let _ = done.send(());
                                continue;
                            }
                        };
                        let budget = mem_budget_bytes();
                        if budget == 0
                            || COMPRESSED_BYTES.load(Relaxed) >= budget
                            || s.words.is_empty()
                        {
                            drop(s);
                            continue;
                        }
                        let words = s.words.len() as u64;
                        let data = lz4::compress_words(&s.words);
                        let zlen = data.len() as u64;
                        if zlen * 100 < words * 4 * 85 {
                            let mut hot = lock(&inner.hot);
                            if hot.strong.is_none()
                                && hot.compressed.is_none()
                                && COMPRESSED_BYTES.load(Relaxed) < budget
                            {
                                COMPRESSED_BYTES.fetch_add(zlen, Relaxed);
                                hot.compressed = Some(Compressed {
                                    wave_size: s.wave_size,
                                    word_count: s.words.len(),
                                    data,
                                });
                            }
                        }
                        drop(s);
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

/// Tests: waits for any stages queued on `vk-spirv-zip` by [`cool`] to finish
/// compressing and drop their uncompressed `Arc<Spirv>`.
#[doc(hidden)]
pub fn flush_zip() {
    if let Some(Some(tx)) = ZIP_TX.get() {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        if tx.send(ZipJob::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv();
        }
    }
}

/// Pure-Rust LZ4 block compressor/decompressor for SPIR-V words (no external
/// dependencies). Format: standard LZ4 raw block stream.
mod lz4 {
    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const MIN_MATCH: usize = 4;
    const MFLIMIT: usize = 12;
    const LAST_LITERALS: usize = 5;
    const MAX_DIST: usize = 65535;

    #[inline]
    fn read_u32(b: &[u8], i: usize) -> u32 {
        u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
    }

    #[inline]
    fn hash4(v: u32) -> usize {
        (v.wrapping_mul(2654435761) >> (32 - HASH_BITS)) as usize
    }

    fn write_len(out: &mut Vec<u8>, mut n: usize) {
        while n >= 255 {
            out.push(255);
            n -= 255;
        }
        out.push(n as u8);
    }

    pub(super) fn compress(src: &[u8]) -> Vec<u8> {
        let len = src.len();
        let mut out = Vec::with_capacity(len / 2 + 16);
        if len == 0 {
            return out;
        }
        let mut table = [u32::MAX; HASH_SIZE];
        let mut ip = 0usize;
        let mut anchor = 0usize;
        let limit = len.saturating_sub(MFLIMIT);
        let match_limit = len.saturating_sub(LAST_LITERALS);

        while ip < limit {
            let v = read_u32(src, ip);
            let h = hash4(v);
            let ref_pos = table[h];
            table[h] = ip as u32;
            if ref_pos == u32::MAX {
                ip += 1;
                continue;
            }
            let r = ref_pos as usize;
            let dist = ip - r;
            if dist == 0 || dist > MAX_DIST || read_u32(src, r) != v {
                ip += 1;
                continue;
            }
            let lit_len = ip - anchor;
            let mut ml = MIN_MATCH;
            while ip + ml < match_limit && src[ip + ml] == src[r + ml] {
                ml += 1;
            }
            let ml_extra = ml - MIN_MATCH;
            let token = ((lit_len.min(15) as u8) << 4) | (ml_extra.min(15) as u8);
            out.push(token);
            if lit_len >= 15 {
                write_len(&mut out, lit_len - 15);
            }
            out.extend_from_slice(&src[anchor..ip]);
            out.push(dist as u8);
            out.push((dist >> 8) as u8);
            if ml_extra >= 15 {
                write_len(&mut out, ml_extra - 15);
            }
            ip += ml;
            anchor = ip;
        }

        let last_lit = len - anchor;
        let token = (last_lit.min(15) as u8) << 4;
        out.push(token);
        if last_lit >= 15 {
            write_len(&mut out, last_lit - 15);
        }
        out.extend_from_slice(&src[anchor..len]);
        out
    }

    pub(super) fn decompress(src: &[u8], out_len: usize) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(out_len);
        let mut ip = 0usize;
        while ip < src.len() {
            let token = src[ip];
            ip += 1;
            let mut lit_len = (token >> 4) as usize;
            if lit_len == 15 {
                loop {
                    let b = *src.get(ip)? as usize;
                    ip += 1;
                    lit_len += b;
                    if b != 255 {
                        break;
                    }
                }
            }
            if ip + lit_len > src.len() || out.len() + lit_len > out_len {
                return None;
            }
            out.extend_from_slice(&src[ip..ip + lit_len]);
            ip += lit_len;
            if ip == src.len() {
                break;
            }
            if ip + 2 > src.len() {
                return None;
            }
            let dist = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
            ip += 2;
            if dist == 0 || dist > out.len() {
                return None;
            }
            let mut ml = (token & 0x0f) as usize + MIN_MATCH;
            if (token & 0x0f) == 15 {
                loop {
                    let b = *src.get(ip)? as usize;
                    ip += 1;
                    ml += b;
                    if b != 255 {
                        break;
                    }
                }
            }
            if out.len() + ml > out_len {
                return None;
            }
            let start = out.len() - dist;
            if dist >= ml {
                out.extend_from_within(start..start + ml);
            } else {
                for k in 0..ml {
                    let b = out[start + k];
                    out.push(b);
                }
            }
        }
        (out.len() == out_len).then_some(out)
    }

    pub(super) fn compress_words(words: &[u32]) -> Box<[u8]> {
        let mut raw = Vec::with_capacity(words.len() * 4);
        for &w in words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        compress(&raw).into_boxed_slice()
    }

    pub(super) fn decompress_words(data: &[u8], word_count: usize) -> Option<Vec<u32>> {
        let raw = decompress(data, word_count * 4)?;
        let mut words = Vec::with_capacity(word_count);
        for c in raw.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Some(words)
    }
}

/// `VICTORY_VK_SPIRV_DROP` (module docs).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SPIRV_DROP").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_PIPE_ASYNC_READ` (on unless `0`; read once): the words a
/// recording's pipeline lacks are read by the compile pool's readers.
pub fn async_read() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_PIPE_ASYNC_READ").map_or(true, |v| v.trim() != "0")
    })
}

/// Where a stage's words can be read again.
#[derive(Clone)]
pub struct Origin {
    pub cache: Arc<Cache>,
    pub key: Key,
}

struct Compressed {
    wave_size: u32,
    word_count: usize,
    data: Box<[u8]>,
}

struct Hot {
    strong: Option<Arc<Spirv>>,
    weak: Weak<Spirv>,
    compressed: Option<Compressed>,
}

impl Drop for Hot {
    fn drop(&mut self) {
        if let Some(c) = self.compressed.take() {
            COMPRESSED_BYTES.fetch_sub(c.data.len() as u64, Relaxed);
        }
    }
}

struct Inner {
    /// `None`: never dropped (`strong` stays).
    origin: Option<Origin>,
    hot: Mutex<Hot>,
    last: AtomicU64,
    failed: std::sync::atomic::AtomicBool,
}

/// A stage's SPIR-V, held for later pipelines (module docs).
#[derive(Clone)]
pub struct Kept(Arc<Inner>);

#[derive(Default)]
struct Reg {
    /// By the address of a live `Arc<Spirv>`: its origin.
    origins: HashMap<usize, (Weak<Spirv>, Origin)>,
    /// By cache key: the one holder of that stage.
    kept: HashMap<[u8; 32], Weak<Inner>>,
}

static REG: LazyLock<Mutex<Reg>> = LazyLock::new(|| Mutex::new(Reg::default()));
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Reads from the cache, their words, and reads that failed.
/// Stages held for good, as their words have no origin, and their words (0
/// but for failed cache writes and replaced stages).
static FOR_GOOD: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static RELOADS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// Compressed bytes held in RAM, and RAM decompression hits.
static COMPRESSED_BYTES: AtomicU64 = AtomicU64::new(0);
static MEM_HITS: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `None` while another thread has it.
fn try_lock<T>(m: &Mutex<T>) -> Option<std::sync::MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(g) => Some(g),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Says `spirv`'s words are the entry `key` of `cache` (the caller knows the
/// entry is there). No-op with the switch off.
pub fn set_origin(spirv: &Arc<Spirv>, cache: &Arc<Cache>, key: Key) {
    if !on() {
        return;
    }
    let origin = Origin {
        cache: cache.clone(),
        key,
    };
    lock(&REG)
        .origins
        .insert(Arc::as_ptr(spirv) as usize, (Arc::downgrade(spirv), origin));
}

fn origin_of(reg: &Reg, spirv: &Arc<Spirv>) -> Option<Origin> {
    let (weak, origin) = reg.origins.get(&(Arc::as_ptr(spirv) as usize))?;
    // The address may be a dead stage's, reused.
    weak.upgrade()
        .is_some_and(|live| Arc::ptr_eq(&live, spirv))
        .then(|| origin.clone())
}

impl Kept {
    /// A holder of `spirv`: the shared one of its cache entry when it has an
    /// [`Origin`], else one that keeps it for good.
    pub fn new(spirv: Arc<Spirv>) -> Kept {
        let now = FRAME.load(Relaxed);
        let mut reg = lock(&REG);
        let origin = origin_of(&reg, &spirv);
        if let Some(o) = &origin
            && let Some(inner) = reg.kept.get(&o.key.0).and_then(Weak::upgrade)
        {
            inner.last.store(now, Relaxed);
            return Kept(inner);
        }
        if origin.is_none() {
            FOR_GOOD[0].fetch_add(1, Relaxed);
            FOR_GOOD[1].fetch_add(spirv.words.len() as u64, Relaxed);
        }
        let inner = Arc::new(Inner {
            hot: Mutex::new(Hot {
                weak: Arc::downgrade(&spirv),
                strong: Some(spirv),
                compressed: None,
            }),
            last: AtomicU64::new(now),
            failed: std::sync::atomic::AtomicBool::new(false),
            origin,
        });
        if let Some(o) = &inner.origin {
            reg.kept.insert(o.key.0, Arc::downgrade(&inner));
        }
        Kept(inner)
    }

    /// The words: held ones, else read from the cache again.
    pub fn get(&self) -> Result<Arc<Spirv>> {
        self.get_within(&[])
    }

    /// [`Self::get`], and where the entry does not open, again after each of
    /// `pauses` (a scanner or a rename can hold a file for a moment). Never
    /// with pauses on a thread that may not sleep.
    pub(super) fn get_within(&self, pauses: &[Duration]) -> Result<Arc<Spirv>> {
        let inner = &self.0;
        inner.last.store(FRAME.load(Relaxed), Relaxed);
        let mut hot = lock(&inner.hot);
        if let Some(s) = &hot.strong {
            return Ok(s.clone());
        }
        if let Some(s) = hot.weak.upgrade() {
            hot.strong = Some(s.clone());
            return Ok(s);
        }
        if let Some(c) = hot.compressed.take() {
            COMPRESSED_BYTES.fetch_sub(c.data.len() as u64, Relaxed);
            if let Some(words) = lz4::decompress_words(&c.data, c.word_count) {
                MEM_HITS.fetch_add(1, Relaxed);
                let s = Arc::new(Spirv {
                    words,
                    wave_size: c.wave_size,
                });
                if let Some(origin) = &inner.origin {
                    lock(&REG).origins.insert(
                        Arc::as_ptr(&s) as usize,
                        (Arc::downgrade(&s), origin.clone()),
                    );
                }
                hot.weak = Arc::downgrade(&s);
                hot.strong = Some(s.clone());
                return Ok(s);
            }
        }
        let Some(origin) = &inner.origin else {
            return Err(Error::Unsupported("a kept SPIR-V stage with no words"));
        };
        let again = || {
            pauses.iter().find_map(|&d| {
                std::thread::sleep(d);
                origin.cache.get(&origin.key)
            })
        };
        let Some(read) = origin.cache.get(&origin.key).or_else(again) else {
            RELOADS[2].fetch_add(1, Relaxed);
            if !inner.failed.swap(true, Relaxed) {
                tracing::error!(
                    key = %hex8(&origin.key.0),
                    "vk: a stage's SPIR-V is gone from the translation cache: its pipelines cannot be made again (VICTORY_VK_SPIRV_DROP=0 keeps the words in memory)"
                );
            }
            return Err(Error::Unsupported(
                "a stage's SPIR-V is gone from the translation cache",
            ));
        };
        RELOADS[0].fetch_add(1, Relaxed);
        RELOADS[1].fetch_add(read.words.len() as u64, Relaxed);
        let s = Arc::new(read);
        // Before anyone else can have them: a [`Kept`] made of words with no
        // origin holds them for good.
        lock(&REG).origins.insert(
            Arc::as_ptr(&s) as usize,
            (Arc::downgrade(&s), origin.clone()),
        );
        hot.weak = Arc::downgrade(&s);
        hot.strong = Some(s.clone());
        Ok(s)
    }

    /// The words if they are held now (or compressed in RAM, decompressed
    /// without disk I/O), as [`Self::get`] gives them; never reads disk, and
    /// never waits for a thread that does.
    pub fn ready(&self) -> Option<Arc<Spirv>> {
        let mut hot = try_lock(&self.0.hot)?;
        if let Some(s) = hot.strong.clone().or_else(|| hot.weak.upgrade()) {
            self.0.last.store(FRAME.load(Relaxed), Relaxed);
            hot.strong = Some(s.clone());
            return Some(s);
        }
        let c = hot.compressed.take()?;
        COMPRESSED_BYTES.fetch_sub(c.data.len() as u64, Relaxed);
        let words = lz4::decompress_words(&c.data, c.word_count)?;
        MEM_HITS.fetch_add(1, Relaxed);
        let s = Arc::new(Spirv {
            words,
            wave_size: c.wave_size,
        });
        if let Some(origin) = &self.0.origin {
            lock(&REG).origins.insert(
                Arc::as_ptr(&s) as usize,
                (Arc::downgrade(&s), origin.clone()),
            );
        }
        self.0.last.store(FRAME.load(Relaxed), Relaxed);
        hot.weak = Arc::downgrade(&s);
        hot.strong = Some(s.clone());
        Some(s)
    }

    /// Tests: lets the words go now (both raw and compressed), as [`cool`]
    /// does when over the in-RAM budget. Whether they can be read again (else
    /// they stay).
    #[doc(hidden)]
    pub fn let_go(&self) -> bool {
        if self.0.origin.is_some() {
            let mut hot = lock(&self.0.hot);
            hot.strong = None;
            if let Some(c) = hot.compressed.take() {
                COMPRESSED_BYTES.fetch_sub(c.data.len() as u64, Relaxed);
            }
        }
        self.0.origin.is_some()
    }

    /// The words if they are held now (no read).
    pub fn held(&self) -> Option<Arc<Spirv>> {
        let hot = lock(&self.0.hot);
        hot.strong.clone().or_else(|| hot.weak.upgrade())
    }
}

fn hex8(key: &[u8; 32]) -> String {
    key[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// What [`cool`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cooled {
    /// Stages with an origin.
    pub stages: u64,
    /// Of them, held now, and their words.
    pub held: u64,
    pub held_words: u64,
    /// Let go by this call, and their words.
    pub dropped: u64,
    pub dropped_words: u64,
}

/// The frame is `frame`: lets go of the words of every stage not used for
/// [`COOL_FRAMES`] frames, and forgets stages no one holds. Cheap (one pass
/// over the stages, no reads); the compile pool calls it every 60 frames.
pub fn cool(frame: u64) -> Cooled {
    FRAME.store(frame, Relaxed);
    let mut out = Cooled::default();
    if !on() {
        return out;
    }
    let holders: Vec<Arc<Inner>> = {
        let mut reg = lock(&REG);
        reg.origins.retain(|_, (weak, _)| weak.strong_count() > 0);
        reg.kept.retain(|_, weak| weak.strong_count() > 0);
        reg.kept.values().filter_map(Weak::upgrade).collect()
    };
    // The words are freed outside the registry's lock.
    let budget = mem_budget_bytes();
    let mut freed = Vec::new();
    let tx = if cfg!(test) || budget == 0 {
        None
    } else {
        zip_sender()
    };
    for inner in &holders {
        out.stages += 1;
        // Being read (a file's open can take milliseconds, and this is the
        // frame's thread): in use, so not cold.
        let Some(mut hot) = try_lock(&inner.hot) else {
            continue;
        };
        let Some(s) = &hot.strong else { continue };
        let words = s.words.len() as u64;
        if frame.saturating_sub(inner.last.load(Relaxed)) >= COOL_FRAMES {
            if budget > 0
                && hot.compressed.is_none()
                && COMPRESSED_BYTES.load(Relaxed) < budget
                && !s.words.is_empty()
            {
                if let Some(tx) = tx {
                    let taken = hot.strong.take().unwrap();
                    drop(hot);
                    match tx.try_send(ZipJob::Stage(Arc::clone(inner), taken)) {
                        Ok(()) => {
                            out.dropped += 1;
                            out.dropped_words += words;
                        }
                        Err(
                            std::sync::mpsc::TrySendError::Full(ZipJob::Stage(_, back))
                            | std::sync::mpsc::TrySendError::Disconnected(ZipJob::Stage(_, back)),
                        ) => {
                            // Queue full: leave strong for the next 60-frame tick.
                            let mut h2 = lock(&inner.hot);
                            if h2.strong.is_none() {
                                h2.strong = Some(back);
                            }
                            out.held += 1;
                            out.held_words += words;
                        }
                        Err(_) => unreachable!(),
                    }
                    continue;
                }
                // Test / no background thread fallback: compress inline.
                let data = lz4::compress_words(&s.words);
                let zlen = data.len() as u64;
                if zlen * 100 < words * 4 * 85 {
                    COMPRESSED_BYTES.fetch_add(zlen, Relaxed);
                    hot.compressed = Some(Compressed {
                        wave_size: s.wave_size,
                        word_count: s.words.len(),
                        data,
                    });
                }
            }
            out.dropped += 1;
            out.dropped_words += words;
            freed.extend(hot.strong.take());
        } else {
            out.held += 1;
            out.held_words += words;
        }
    }
    drop(freed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    static TOTAL: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let dropped = TOTAL[0].fetch_add(out.dropped, Relaxed) + out.dropped;
    let dropped_words = TOTAL[1].fetch_add(out.dropped_words, Relaxed) + out.dropped_words;
    // About every 30 s at 60 fps, and only when something was let go.
    let turn = frame / 1800;
    if out.dropped > 0 && SAID.swap(turn, Relaxed) != turn {
        tracing::info!(
            stages = out.stages,
            held = out.held,
            held_mb = (out.held_words * 4) >> 20,
            for_good_total = FOR_GOOD[0].load(Relaxed),
            for_good_total_mb = (FOR_GOOD[1].load(Relaxed) * 4) >> 20,
            dropped_total = dropped,
            dropped_total_mb = (dropped_words * 4) >> 20,
            reloads = RELOADS[0].load(Relaxed),
            reloaded_mb = (RELOADS[1].load(Relaxed) * 4) >> 20,
            reload_failed = RELOADS[2].load(Relaxed),
            mem_compressed_mb = COMPRESSED_BYTES.load(Relaxed) >> 20,
            mem_hits = MEM_HITS.load(Relaxed),
            recorder_fs_reads = super::cache::recorder_fs_reads(),
            word_waits = super::pipeline::WORD_WAITS[0].load(Relaxed),
            word_waits_ms = super::pipeline::WORD_WAITS[1].load(Relaxed) / 1_000_000,
            "vk kept SPIR-V (VICTORY_VK_SPIRV_DROP=0 keeps it all): words held only while in use, read from the translation cache again when needed"
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(n: u32) -> Spirv {
        Spirv {
            words: (0..256 + n)
                .map(|i| 0x0723_0203 ^ i.wrapping_mul(n + 3))
                .collect(),
            wave_size: 0,
        }
    }

    fn cache_with(n: u32, name: &str) -> (Arc<Cache>, Key, std::path::PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("victory-vk-keep-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = Arc::new(Cache::open(&dir).unwrap());
        let key = Key([n as u8; 32]);
        cache.put(&key, &stage(n)).unwrap();
        (cache, key, dir)
    }

    // One test: the frame counter and the registry are process-wide.
    #[test]
    fn vk_cpu_kept_spirv_is_dropped_when_cold_and_read_again() {
        if !on() {
            return;
        }
        let (cache, key, dir) = cache_with(7, "cold");
        let base = FRAME.load(Relaxed) + 10_000;
        cool(base);

        // A stage with an origin: held while warm.
        let s = Arc::new(stage(7));
        set_origin(&s, &cache, key);
        let kept = Kept::new(s.clone());
        let again = Kept::new(s.clone());
        assert!(Arc::ptr_eq(&kept.0, &again.0), "one holder per cache key");
        drop(again);
        let weak = Arc::downgrade(&s);
        drop(s);
        cool(base + COOL_FRAMES - 1);
        assert!(weak.upgrade().is_some(), "still warm");
        // Cold: let go, and no one else holds it.
        let c = cool(base + COOL_FRAMES);
        assert!(c.dropped >= 1);
        assert!(weak.upgrade().is_none(), "the words are freed");
        assert!(kept.held().is_none());
        // Read again: the same words, and warm again.
        let back = kept.get().unwrap();
        assert_eq!(back.words, stage(7).words);
        assert!(
            Arc::ptr_eq(&back, &kept.get().unwrap()),
            "held after the read"
        );
        // A holder made of the words read back is the same holder.
        assert!(Arc::ptr_eq(&Kept::new(back.clone()).0, &kept.0));

        // Someone else still holding cold words: no read is needed.
        cool(base + 3 * COOL_FRAMES);
        assert!(Arc::ptr_eq(&kept.get().unwrap(), &back));

        // No origin: never dropped.
        let plain = Arc::new(stage(9));
        let keep_plain = Kept::new(plain.clone());
        let weak_plain = Arc::downgrade(&plain);
        drop(plain);
        cool(base + 10 * COOL_FRAMES);
        assert!(weak_plain.upgrade().is_some());
        assert_eq!(keep_plain.get().unwrap().words, stage(9).words);

        // The entry deleted under a cold stage (forced off RAM): an error, not a panic.
        let (cache2, key2, dir2) = cache_with(11, "gone");
        let s2 = Arc::new(stage(11));
        set_origin(&s2, &cache2, key2);
        let kept2 = Kept::new(s2);
        cool(base + 20 * COOL_FRAMES);
        cool(base + 21 * COOL_FRAMES);
        assert!(kept2.let_go());
        let _ = std::fs::remove_dir_all(&dir2);
        assert!(kept2.get().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vk_cpu_lz4_roundtrip_spirv_words() {
        let mut words = Vec::with_capacity(4096);
        words.push(0x0723_0203);
        for i in 0..4095u32 {
            // Repetitive instruction-like words mixed with literals.
            words.push(if i % 5 == 0 {
                0x0004_003d
            } else if i % 3 == 0 {
                0x0005_0041 ^ (i & 7)
            } else {
                i.wrapping_mul(2654435761)
            });
        }
        let z = lz4::compress_words(&words);
        assert!(
            z.len() < words.len() * 4,
            "compressed {} < {}",
            z.len(),
            words.len() * 4
        );
        let back = lz4::decompress_words(&z, words.len()).expect("decompress");
        assert_eq!(back, words);
        // Edge cases: tiny and incompressible.
        let tiny = vec![0xdead_beefu32];
        assert_eq!(
            lz4::decompress_words(&lz4::compress_words(&tiny), tiny.len()).unwrap(),
            tiny
        );
    }

    // Two threads that make pipelines of one stage at once: whoever has words
    // whose origin was said first can let them go; the same words held before
    // it was said stay for good (so `convert` says it first).
    #[test]
    fn vk_cpu_words_held_before_their_origin_is_said_never_go() {
        if !on() {
            return;
        }
        let (cache, key, dir) = cache_with(21, "order");
        let early = Arc::new(stage(21));
        let pinned = Kept::new(early.clone());
        assert!(pinned.0.origin.is_none());
        set_origin(&early, &cache, key);
        let fine = Kept::new(early);
        assert!(fine.0.origin.is_some());
        assert!(!Arc::ptr_eq(&pinned.0, &fine.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Thousands of cold stages read again by many threads at once, each making
    // a new holder of what it read (as a pipeline made again does): every
    // holder is the stage's one, so all the words go again.
    #[test]
    fn vk_cpu_words_read_again_by_many_threads_at_once_go_again() {
        if !on() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("victory-vk-keep-many-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = Arc::new(Cache::open(&dir).unwrap());
        let kept: Vec<Kept> = (0..64u32)
            .map(|n| {
                let mut k = [0xa5u8; 32];
                k[..4].copy_from_slice(&n.to_le_bytes());
                cache.put(&Key(k), &stage(n)).unwrap();
                let s = Arc::new(stage(n));
                set_origin(&s, &cache, Key(k));
                Kept::new(s)
            })
            .collect();
        for _ in 0..20 {
            for k in &kept {
                lock(&k.0.hot).strong = None;
            }
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        for (n, k) in kept.iter().enumerate() {
                            let words = k.get().unwrap();
                            assert_eq!(words.words, stage(n as u32).words);
                            assert!(Arc::ptr_eq(&Kept::new(words).0, &k.0), "held apart");
                        }
                    });
                }
            });
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
