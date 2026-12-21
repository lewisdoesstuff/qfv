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
//! A read that fails (the entry was deleted while the game ran) is an error
//! to the caller: the pipeline is not made, said once per key.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};

use super::cache::{Cache, Key};
use super::layout::Spirv;
use crate::error::{Error, Result};

/// Frames a stage's words stay held after their last use (about ten to
/// twenty seconds of play: a PSO's first draws and its state variants come
/// in a burst after it is made).
pub const COOL_FRAMES: u64 = 600;

/// `VICTORY_VK_SPIRV_DROP` (module docs).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SPIRV_DROP").map_or(true, |v| v.trim() != "0"))
}

/// Where a stage's words can be read again.
#[derive(Clone)]
pub struct Origin {
    pub cache: Arc<Cache>,
    pub key: Key,
}

struct Hot {
    strong: Option<Arc<Spirv>>,
    weak: Weak<Spirv>,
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
static RELOADS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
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
        let inner = Arc::new(Inner {
            hot: Mutex::new(Hot {
                weak: Arc::downgrade(&spirv),
                strong: Some(spirv),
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
        let Some(origin) = &inner.origin else {
            return Err(Error::Unsupported("a kept SPIR-V stage with no words"));
        };
        let Some(read) = origin.cache.get(&origin.key) else {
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
        hot.weak = Arc::downgrade(&s);
        hot.strong = Some(s.clone());
        drop(hot);
        lock(&REG).origins.insert(
            Arc::as_ptr(&s) as usize,
            (Arc::downgrade(&s), origin.clone()),
        );
        Ok(s)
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
    let mut freed = Vec::new();
    for inner in &holders {
        out.stages += 1;
        let mut hot = lock(&inner.hot);
        let Some(s) = &hot.strong else { continue };
        let words = s.words.len() as u64;
        if frame.saturating_sub(inner.last.load(Relaxed)) >= COOL_FRAMES {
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
            dropped_total = dropped,
            dropped_total_mb = (dropped_words * 4) >> 20,
            reloads = RELOADS[0].load(Relaxed),
            reloaded_mb = (RELOADS[1].load(Relaxed) * 4) >> 20,
            reload_failed = RELOADS[2].load(Relaxed),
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

        // The entry deleted under a cold stage: an error, not a panic.
        let (cache2, key2, dir2) = cache_with(11, "gone");
        let s2 = Arc::new(stage(11));
        set_origin(&s2, &cache2, key2);
        let kept2 = Kept::new(s2);
        cool(base + 20 * COOL_FRAMES);
        cool(base + 21 * COOL_FRAMES);
        let _ = std::fs::remove_dir_all(&dir2);
        assert!(kept2.get().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
