//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! that translated it ([`build`]: its fingerprint and the settings it ran
//! with), so a rebuilt translator never serves an old translation and a
//! rebuild of anything else serves the same ones. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]
//! ([`victory_shader_abi::codec`]).
//!
//! Diagnostics: with `VICTORY_SHADER_DLL`, the translator is that DLL
//! (`crate::reload`), and the key is made from the DLL's fingerprint and
//! settings. A DLL built from the same translator sources as this build
//! shares its entries; one built from changed sources has its own, written
//! into the same cache folder (so work on the translator with a scratch
//! `VICTORY_CACHE_DIR`).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::HostShader;
use victory_shader_abi::codec::{MAGIC, decode, encode};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            tracing::info!(
                fingerprint = victory_shader::TRANSLATOR_FINGERPRINT,
                "shader cache: translations keyed by the translator's fingerprint"
            );
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// vk Bug 2: logs the pixel programs translated so far whose console code tests depth before
/// them, by what they got (`victory_shader::emit::early_depth_counts`), when the counts
/// changed since the last line. The SPIR-V route's counts (`given` = modules declaring
/// `EarlyFragmentTests`) where it translated any, else the DXIL route's.
pub(crate) fn early_depth_line() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let spirv = victory_shader::emit::early_depth_counts_spirv();
    let dxil = victory_shader::emit::early_depth_counts();
    let (route, counts) = if spirv.iter().sum::<u64>() > 0 {
        ("spirv", spirv)
    } else {
        ("dxil", dxil)
    };
    let [given, off, exports, coverage, discards] = counts;
    let total = spirv.iter().sum::<u64>() + dxil.iter().sum::<u64>();
    if total > 0 && LAST.swap(total, Ordering::Relaxed) != total {
        tracing::info!(
            route,
            rule = victory_shader::emit::early_depth_rule(),
            given,
            off,
            exports,
            coverage,
            discards,
            "pixel programs translated so far whose console code tests depth before them: given the host's early test (VICTORY_EARLY_DEPTH, on by default; SPIR-V EarlyFragmentTests), left with the late test (switch =0), left with it as they write depth or stencil, as they write their coverage (VICTORY_EARLY_DEPTH_COVERAGE_LATE), as they may discard and write no unordered views (VICTORY_EARLY_DEPTH_KILL_LATE)"
        );
    }
}

/// What a translation is keyed by besides its container: the translator's
/// fingerprint (`victory_shader::TRANSLATOR_FINGERPRINT`: its sources, the
/// locked versions of its dependencies, the compiler and the target, made
/// when it is built), this file's encoding of entries ([`MAGIC`], the
/// converter's version), and the settings this process translates with
/// (`victory_shader::emit::translation_settings`: the loop limit, the group
/// barrier mode, the host's wave width and view-heap cap, the translation
/// switches). A rebuild that leaves the translator alone (GPU, memory or
/// front-end code) keeps it, so it reuses every translation: the same DXIL,
/// so the same pipeline-library names. Before, it was the BLAKE3 of our
/// executable, which every rebuild changed.
///
/// Asked per translation (two of the settings can be set after the first).
fn build() -> [u8; 32] {
    key(
        victory_shader::TRANSLATOR_FINGERPRINT,
        &victory_shader::emit::translation_settings(),
    )
}

fn key(fingerprint: &str, settings: &str) -> [u8; 32] {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        if victory_shader::emit::loop_limit() != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit = victory_shader::emit::loop_limit(),
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        tracing::info!(settings, "shader cache: translation settings");
    });
    let mut h = blake3::Hasher::new();
    for part in [
        fingerprint.as_bytes(),
        MAGIC,
        &CONVERTER_VERSION.to_le_bytes(),
        settings.as_bytes(),
    ] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    *h.finalize().as_bytes()
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    #[cfg(feature = "diagnostics")]
    if let Some(dll) = crate::reload::translator() {
        let host = crate::reload::host_values();
        let translate = |c: &[u8]| dll.library.translate(c, host);
        return match CACHE.get() {
            Some(cache) => {
                let settings = dll.library.settings(host)?;
                cached(
                    cache,
                    &key(dll.library.fingerprint(), &settings),
                    container,
                    translate,
                )
            }
            None => translate(container),
        };
    }
    if record_buffers_skipped(container) {
        let translate = |c: &[u8]| {
            victory_shader::emit::translate_without_record_buffers(c).map_err(|e| e.to_string())
        };
        return match CACHE.get() {
            Some(cache) => cached(cache, &build_skipped(), container, translate),
            None => translate(container),
        };
    }
    let translate = |c: &[u8]| victory_shader::emit::translate(c).map_err(|e| e.to_string());
    match CACHE.get() {
        Some(cache) => cached(cache, &build(), container, translate),
        None => translate(container),
    }
}

/// `VICTORY_RECORD_BUFFERS_SKIP=<hash>,<hash>,...` (with
/// `VICTORY_RECORD_BUFFERS=1`; main, after runs 798/803): the containers
/// named (by `container_hash`, as the logs name them) are translated
/// without stage 2a, under a cache key of their own, so the rest keep
/// their cached translations: a culprit is confirmed by leaving it out.
fn record_buffers_skipped(container: &[u8]) -> bool {
    static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let skip = SKIP.get_or_init(|| {
        let list: Vec<String> = std::env::var("VICTORY_RECORD_BUFFERS_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !list.is_empty() {
            tracing::info!(
                ?list,
                "VICTORY_RECORD_BUFFERS_SKIP: these programs are translated without stage 2a"
            );
        }
        list
    });
    victory_shader::emit::record_buffers_on()
        && !skip.is_empty()
        && skip.contains(&crate::pipeline::cache_dir::container_hash(container))
}

/// [`build`] for a container translated without stage 2a.
fn build_skipped() -> [u8; 32] {
    key(
        victory_shader::TRANSLATOR_FINGERPRINT,
        &format!(
            "{} VICTORY_RECORD_BUFFERS_SKIP",
            victory_shader::emit::translation_settings()
        ),
    )
}

/// The offline warm-up (`victory translate --warm`, from the fork's
/// 8dd30ab): `container` is translated into the cache unless it is there
/// already. `Ok(true)`: it was translated now. Needs [`use_shader_cache`]
/// and the settings the run will have (the key is [`build`]'s).
pub fn warm(container: &[u8]) -> Result<bool, String> {
    let cache = CACHE.get().ok_or("no shader cache")?;
    let ran = AtomicBool::new(false);
    let skipped = record_buffers_skipped(container);
    let translate = |c: &[u8]| {
        ran.store(true, Ordering::Relaxed);
        if skipped {
            victory_shader::emit::translate_without_record_buffers(c)
        } else {
            victory_shader::emit::translate(c)
        }
        .map_err(|e| e.to_string())
    };
    let build = if skipped { build_skipped() } else { build() };
    cached(cache, &build, container, translate).map(|_| ran.load(Ordering::Relaxed))
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The key in the input does the versioning.
        CONVERTER_VERSION
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

/// The converter's version: part of every key, so a change to how entries
/// are made can retire the old ones.
const CONVERTER_VERSION: u32 = 1;
#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::emit::{StaticSampler, UserData};
    use victory_shader::resource::RootIndexedView;
    use victory_shader::{HwStage, RootType};

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            record_srvs: vec![1],
            half_views: Vec::new(),
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    /// The key is the translator's: the same fingerprint and settings give
    /// the same key (whatever else the build changed), a new fingerprint
    /// or another setting a new one.
    #[test]
    fn keys_follow_the_translator_and_its_settings() {
        let a = key(
            &"a".repeat(64),
            "loop-limit=1048576 group-sync=2 host-wave=32 view-limit=0",
        );
        assert_eq!(
            a,
            key(
                &"a".repeat(64),
                "loop-limit=1048576 group-sync=2 host-wave=32 view-limit=0"
            )
        );
        assert_ne!(
            a,
            key(
                &"b".repeat(64),
                "loop-limit=1048576 group-sync=2 host-wave=32 view-limit=0"
            )
        );
        assert_ne!(
            a,
            key(
                &"a".repeat(64),
                "loop-limit=4096 group-sync=2 host-wave=32 view-limit=0"
            )
        );
        assert_ne!(
            a,
            key(
                &"a".repeat(64),
                "loop-limit=1048576 group-sync=2 host-wave=32 view-limit=999999"
            )
        );
        // This build's own key is stable within the process.
        assert_eq!(build(), build());
    }

    /// A translator DLL's key (`crate::reload`) is made the same way from
    /// its own fingerprint and settings: one built from this build's
    /// translator sources reads this build's entries, one built from
    /// changed sources never does (its translations are new).
    #[test]
    fn a_dll_of_the_same_translator_shares_entries_and_a_changed_one_does_not() {
        let settings = victory_shader::emit::translation_settings();
        assert_eq!(
            key(victory_shader::TRANSLATOR_FINGERPRINT, &settings),
            build()
        );
        assert_ne!(key(&"f".repeat(64), &settings), build());
    }
}
