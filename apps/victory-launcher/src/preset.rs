//! The pipeline lists "Warm Shaders" can compile, and the cache's state.
//!
//! A list names pipelines by the hashes of their shaders and the title's
//! pipeline state; it holds no shader code. `victory warm --vk --list`
//! takes any shader it names that the cache lacks from the user's own
//! `shaders.rpf`.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::config::{Preset, Settings};

/// The recommended area preset, in `presets/shaders/` beside the launcher:
/// the prologue and the early open world, its pipelines in the order that
/// matters ([`merge_prioritized`]).
pub const PROLOGUE_OPEN_WORLD: &str = "prologue-early-openworld-vk.txt.gz";
/// The older recommended preset ("Intro & Canal"), used when it is the only
/// one beside the launcher.
pub const INTRO_CANAL: &str = "intro-canal-vk.txt.gz";
/// The shipped graphics PSO book in `presets/shaders/` beside the launcher /
/// runtime, used when the cache does not have a recorded `vk-created.txt` yet.
pub const PSO_BOOK: &str = "pso-book-vk.txt.gz";
/// The runs' own record, in `<cache>/pipelines/vk/`.
pub const RECORD_FILE: &str = "vk-warm.txt";
/// Every graphics PSO the game has created (the PSO book), in `<cache>/pipelines/vk/`.
pub const CREATED_FILE: &str = "vk-created.txt";

/// Where the presets shipped with the launcher are.
pub fn presets_dir(launcher_dir: &Path) -> PathBuf {
    launcher_dir.join("presets").join("shaders")
}

/// Whether a shipped area preset (`PROLOGUE_OPEN_WORLD` or `INTRO_CANAL`,
/// packed or unpacked) exists beside the launcher.
pub fn has_shipped_preset(launcher_dir: &Path) -> bool {
    let dir = presets_dir(launcher_dir);
    [PROLOGUE_OPEN_WORLD, INTRO_CANAL]
        .into_iter()
        .flat_map(|name| [dir.join(name), dir.join(name.trim_end_matches(".gz"))])
        .any(|p| p.is_file())
}

/// Whether a shipped graphics PSO book (`PSO_BOOK`, packed or unpacked)
/// exists and is non-empty beside `dir`.
pub fn has_shipped_pso_book(dir: &Path) -> bool {
    let dir = presets_dir(dir);
    [PSO_BOOK, PSO_BOOK.trim_end_matches(".gz")]
        .into_iter()
        .map(|name| dir.join(name))
        .any(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// Whether a graphics PSO book is available: either the game's recorded
/// `vk-created.txt` in `cache`, or the shipped book beside `exe_dir`.
pub fn has_pso_book(exe_dir: &Path, cache: Option<&Path>) -> bool {
    let recorded = cache.is_some_and(|c| {
        let book = c.join("pipelines").join("vk").join(CREATED_FILE);
        std::fs::metadata(book).is_ok_and(|m| m.is_file() && m.len() > 0)
    });
    recorded || has_shipped_pso_book(exe_dir)
}

/// Presets shown in the Shader list menu: omits `Prologue + Early Open World`
/// when no shipped preset file is present beside the launcher.
pub fn available_presets(has_shipped: bool) -> &'static [Preset] {
    const WITHOUT_SHIPPED: [Preset; 2] = [Preset::Recorded, Preset::Custom];
    if has_shipped {
        &Preset::ALL
    } else {
        &WITHOUT_SHIPPED
    }
}

/// Maps `PrologueEarlyOpenWorld` to `Recorded` when no shipped preset file
/// exists beside the launcher.
pub fn effective_preset(preset: Preset, has_shipped: bool) -> Preset {
    if !has_shipped && preset == Preset::PrologueEarlyOpenWorld {
        Preset::Recorded
    } else {
        preset
    }
}

/// The first of the preset's files that exists: the packed list, or the
/// same list unpacked, newest preset first; else the name it should have.
fn recommended(dir: &Path) -> PathBuf {
    let candidates = [PROLOGUE_OPEN_WORLD, INTRO_CANAL]
        .into_iter()
        .flat_map(|name| [dir.join(name), dir.join(name.trim_end_matches(".gz"))]);
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| dir.join(PROLOGUE_OPEN_WORLD))
}

/// The list file the chosen preset is, if it can be named.
pub fn list_path(s: &Settings, launcher_dir: &Path, cache: Option<&Path>) -> Option<PathBuf> {
    match s.preset {
        Preset::PrologueEarlyOpenWorld => Some(recommended(&presets_dir(launcher_dir))),
        Preset::Recorded => Some(cache?.join("pipelines").join("vk").join(RECORD_FILE)),
        Preset::Custom => {
            let p = s.custom_list.trim();
            (!p.is_empty()).then(|| PathBuf::from(p))
        }
    }
}

/// The pipeline lists that decide what `victory translate` does first
/// (`--priority-list`): the chosen list, when it is a file.
pub fn priority_lists(list: Option<&Path>) -> Vec<PathBuf> {
    list.filter(|p| p.is_file())
        .map(Path::to_path_buf)
        .into_iter()
        .collect()
}

/// Unpacks one gzip member.
pub fn gunzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let tail = bytes
        .len()
        .checked_sub(4)
        .and_then(|at| bytes.get(at..))
        .ok_or("gzip: too short")?;
    let size = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as usize;
    if size > 512 << 20 {
        return Err("gzip: unpacks past 512 MB".into());
    }
    let mut out = vec![0u8; size + 1];
    let (got, code) =
        zlib_rs::decompress_slice(&mut out, bytes, zlib_rs::InflateConfig { window_bits: 31 });
    if code != zlib_rs::ReturnCode::Ok || got.len() != size {
        return Err(format!("gzip: corrupt ({code:?})"));
    }
    out.truncate(size);
    Ok(out)
}

/// What a list says of itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListInfo {
    /// Its pipelines (records).
    pub records: usize,
    /// How many of its first records are the core, from the list's
    /// `# core <n>` header; `None` for a list without one.
    pub core: Option<usize>,
}

impl ListInfo {
    /// The records after which "Launch Now" is offered: the header's, else
    /// half the list (a recorded list is in the order the game asked).
    pub fn core_records(&self) -> usize {
        self.core.unwrap_or(self.records / 2).min(self.records)
    }
}

/// The `# core <n>` of a list's header (comment lines before its records).
pub fn core_marker(text: &[u8]) -> Option<usize> {
    text.split(|&b| b == b'\n')
        .map(|l| l.trim_ascii())
        .take_while(|l| l.is_empty() || l.first() == Some(&b'#'))
        .find_map(|l| {
            let rest = std::str::from_utf8(l.get(1..)?).ok()?.trim();
            rest.strip_prefix("core ")?.trim().parse().ok()
        })
}

/// A list's records and core, reading `.gz` too.
pub fn read_info(path: &Path) -> Result<ListInfo, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
        gunzip(&bytes)?
    } else {
        bytes
    };
    Ok(ListInfo {
        records: bytes
            .split(|&b| b == b'\n')
            .filter(|l| {
                l.first().is_some_and(|&c| c == b'c' || c == b'g') && l.get(1) == Some(&b'\t')
            })
            .count(),
        core: core_marker(&bytes),
    })
}

/// How many pipelines a list holds (its records), reading `.gz` too.
#[cfg(test)]
pub fn count_records(path: &Path) -> Result<usize, String> {
    read_info(path).map(|i| i.records)
}

/// A list's count, kept until the file changes (the window asks each frame).
#[derive(Default)]
pub struct Counter {
    key: Option<(PathBuf, Option<SystemTime>, u64)>,
    value: Option<Result<ListInfo, String>>,
}

impl Counter {
    pub fn get(&mut self, path: &Path) -> Result<ListInfo, String> {
        let meta = std::fs::metadata(path).ok();
        let key = (
            path.to_path_buf(),
            meta.as_ref().and_then(|m| m.modified().ok()),
            meta.as_ref().map_or(0, |m| m.len()),
        );
        if self.key.as_ref() != Some(&key) || self.value.is_none() {
            self.value = Some(if meta.is_some() {
                read_info(path)
            } else {
                Err("not found".into())
            });
            self.key = Some(key);
        }
        self.value.clone().unwrap_or_else(|| Err("?".into()))
    }
}

/// The driver's pipeline blob a warm writes and a run loads (a driver that
/// keeps no cache of its own).
pub fn blob_path(cache: &Path) -> PathBuf {
    cache.join("pipelines").join("vk").join("pipeline.blob")
}

/// The files the made pipelines are in: the blob, and those of a driver that
/// keeps them itself (NVIDIA's: `vk/driver/GLCache/*/*/*.bin`).
fn pipeline_files(cache: &Path) -> Vec<std::fs::Metadata> {
    let mut dirs = vec![(cache.join("pipelines").join("vk").join("driver"), 3)];
    let mut files = vec![blob_path(cache)];
    while let Some((dir, below)) = dirs.pop() {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = e.path();
            if path.is_dir() {
                dirs.extend((below > 0).then(|| (path, below - 1)));
            } else if path.extension().is_some_and(|x| x == "bin") {
                files.push(path);
            }
        }
    }
    let read = files.into_iter().filter_map(|f| std::fs::metadata(f).ok());
    read.filter(|m| m.len() > 0).collect()
}

/// The made pipelines' size and age, or that there are none yet.
pub fn cache_status(cache: Option<&Path>, now: SystemTime) -> String {
    let Some(cache) = cache else {
        return "Cache folder unknown".into();
    };
    let files = pipeline_files(cache);
    if files.is_empty() {
        return "Not warmed yet".into();
    }
    let last = files.iter().filter_map(|m| m.modified().ok()).max();
    let age = last
        .and_then(|t| now.duration_since(t).ok())
        .map(|d| ago(d.as_secs()))
        .unwrap_or_else(|| "at an unknown time".into());
    let bytes = files.iter().map(std::fs::Metadata::len).sum();
    format!("Pipeline cache: {} (updated {age})", size(bytes))
}

pub fn size(bytes: u64) -> String {
    match bytes {
        0..1024 => format!("{bytes} B"),
        1024..1_048_576 => format!("{:.0} KB", bytes as f64 / 1024.0),
        1_048_576..1_073_741_824 => format!("{:.0} MB", bytes as f64 / 1_048_576.0),
        _ => format!("{:.2} GB", bytes as f64 / 1_073_741_824.0),
    }
}

fn ago(s: u64) -> String {
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", s / 60),
        3600..86_400 => format!("{} h ago", s / 3600),
        _ => format!("{} days ago", s / 86_400),
    }
}

// The merge below is the reference for the script that makes the shipped preset
// (kept with the preset, outside the repository); it is built for the tests only.

/// Where the core ends in a merged list: the compute pipelines (the ones
/// the driver takes 2-3.5 s each over, which the title's watchdog cannot
/// wait for) and then enough graphics ones to make half the list.
#[cfg(test)]
pub const CORE_SHARE: f64 = 0.5;

/// Two pipeline lists merged, ordered by what stutters most when it is
/// missing.
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Merged {
    /// The records, in order: compute in both lists, the other compute,
    /// graphics in both, the other graphics.
    pub records: Vec<String>,
    pub compute_shared: usize,
    pub compute_rest: usize,
    pub graphics_shared: usize,
    pub graphics_rest: usize,
    /// How many of the first records are the core ([`CORE_SHARE`]).
    pub core: usize,
}

#[cfg(test)]
fn records_of(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .map(str::trim_end)
        .filter(|l| matches!(l.as_bytes(), [b'c' | b'g', b'\t', ..]))
}

/// Merges two lists' records (no duplicates; each list's own order is kept
/// inside a tier) into the priority order:
///
/// 1. compute pipelines both lists have (the universal ones: GI, probes,
///    lighting, post effects, upscaler, culling), then the other compute;
/// 2. graphics pipelines both have (characters, terrain, sky, UI, ...);
/// 3. the graphics pipelines only one has (an area's own).
///
/// `core` is the first half of the list, or all the compute if that is more.
#[cfg(test)]
pub fn merge_prioritized(a: &str, b: &str) -> Merged {
    use std::collections::HashSet;
    let (ra, rb): (Vec<&str>, Vec<&str>) = (records_of(a).collect(), records_of(b).collect());
    let (sa, sb): (HashSet<&str>, HashSet<&str>) =
        (ra.iter().copied().collect(), rb.iter().copied().collect());
    let mut seen = HashSet::new();
    let union: Vec<&str> = ra
        .iter()
        .chain(&rb)
        .copied()
        .filter(|l| seen.insert(*l))
        .collect();
    let tier = |compute: bool, shared: bool| {
        union
            .iter()
            .copied()
            .filter(|l| {
                l.starts_with('c') == compute && (sa.contains(l) && sb.contains(l)) == shared
            })
            .map(str::to_owned)
            .collect::<Vec<String>>()
    };
    let (cs, cr, gs, gr) = (
        tier(true, true),
        tier(true, false),
        tier(false, true),
        tier(false, false),
    );
    let mut m = Merged {
        compute_shared: cs.len(),
        compute_rest: cr.len(),
        graphics_shared: gs.len(),
        graphics_rest: gr.len(),
        ..Merged::default()
    };
    m.records = [cs, cr, gs, gr].concat();
    let half = (m.records.len() as f64 * CORE_SHARE).ceil() as usize;
    m.core = half
        .max(m.compute_shared + m.compute_rest)
        .min(m.records.len());
    m
}

/// A merged list as the text of a preset file: a header (comments, with the
/// `# core <n>` line) and the records.
#[cfg(test)]
pub fn render(m: &Merged, title: &str) -> String {
    let mut out = format!(
        "# {title}\n\
         # Pipeline hashes and state only; no shader code. Order: compute in every area ({}), \
         other compute ({}), graphics in every area ({}), area-specific graphics ({}).\n\
         # core {}\n",
        m.compute_shared, m.compute_rest, m.graphics_shared, m.graphics_rest, m.core
    );
    for r in &m.records {
        out.push_str(r);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A small list as one gzip member, built by hand: a stored
    /// (uncompressed) deflate block is valid gzip, and needs no compressor.
    fn packed_list() -> Vec<u8> {
        let text = b"c\tcompute:0123456789abcdef\ng\tx\n\nnoise\n";
        let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
        out.push(1); // final stored block
        let n = text.len() as u16;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(!n).to_le_bytes());
        out.extend_from_slice(text);
        out.extend_from_slice(&crc32(text).to_le_bytes());
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
        }
        !c
    }

    #[test]
    fn counts_plain_and_packed_lists() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("a.txt");
        std::fs::write(&plain, "c\tcompute:0123456789abcdef\ng\tx\n\nnoise\n").unwrap();
        assert_eq!(count_records(&plain), Ok(2));
        let packed = dir.path().join("a.txt.gz");
        std::fs::write(&packed, packed_list()).unwrap();
        assert_eq!(count_records(&packed), Ok(2));
        let mut bad = packed_list();
        let at = bad.len() - 6;
        bad[at] ^= 0xff; // the CRC
        std::fs::write(&packed, &bad).unwrap();
        assert!(count_records(&packed).is_err());
        let mut c = Counter::default();
        assert_eq!(c.get(&plain).map(|i| i.records), Ok(2));
        assert!(c.get(&dir.path().join("none.txt")).is_err());
    }

    #[test]
    fn names_each_presets_file() {
        let launcher = Path::new(r"C:\vl");
        let cache = Path::new(r"D:\cache");
        let mut s = Settings::default();
        assert_eq!(
            list_path(&s, launcher, Some(cache)),
            Some(presets_dir(launcher).join(PROLOGUE_OPEN_WORLD))
        );
        assert!(!has_shipped_preset(launcher));
        assert_eq!(
            available_presets(false),
            &[Preset::Recorded, Preset::Custom]
        );
        assert_eq!(available_presets(true), &Preset::ALL);
        assert_eq!(
            effective_preset(Preset::PrologueEarlyOpenWorld, false),
            Preset::Recorded
        );
        assert_eq!(
            effective_preset(Preset::PrologueEarlyOpenWorld, true),
            Preset::PrologueEarlyOpenWorld
        );
        assert_eq!(effective_preset(Preset::Custom, false), Preset::Custom);
        s.preset = Preset::Recorded;
        assert_eq!(
            list_path(&s, launcher, Some(cache)),
            Some(cache.join("pipelines").join("vk").join(RECORD_FILE))
        );
        assert_eq!(list_path(&s, launcher, None), None);
        s.preset = Preset::Custom;
        assert_eq!(list_path(&s, launcher, Some(cache)), None);
        s.custom_list = r"E:\mine.txt".into();
        assert_eq!(
            list_path(&s, launcher, Some(cache)),
            Some(PathBuf::from(r"E:\mine.txt"))
        );
    }

    #[test]
    fn cache_status_reads_the_blob() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            cache_status(Some(dir.path()), SystemTime::now()),
            "Not warmed yet"
        );
        let blob = blob_path(dir.path());
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, vec![0u8; 3 << 20]).unwrap();
        let later = SystemTime::now() + Duration::from_secs(7200);
        let s = cache_status(Some(dir.path()), later);
        assert!(s.contains("3 MB") && s.contains("2 h ago"), "{s}");
        // A driver that keeps them itself: its files, not their indexes.
        std::fs::remove_file(&blob).unwrap();
        let kept = blob.with_file_name("driver").join("GLCache/a/b");
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(kept.join("c.toc"), vec![0u8; 3 << 20]).unwrap();
        assert_eq!(cache_status(Some(dir.path()), later), "Not warmed yet");
        std::fs::write(kept.join("c.bin"), vec![0u8; 5 << 20]).unwrap();
        let later = SystemTime::now() + Duration::from_secs(7200);
        let s = cache_status(Some(dir.path()), later);
        assert!(s.contains("5 MB") && s.contains("2 h ago"), "{s}");
    }

    #[test]
    fn the_old_preset_file_is_the_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let presets = presets_dir(dir.path());
        std::fs::create_dir_all(&presets).unwrap();
        let s = Settings::default();
        // Nothing there: the name the new preset should have.
        assert_eq!(
            list_path(&s, dir.path(), None),
            Some(presets.join(PROLOGUE_OPEN_WORLD))
        );
        // Only the old file (packed, then unpacked): that one.
        std::fs::write(
            presets.join("intro-canal-vk.txt"),
            "c\tcompute:0123456789abcdef\n",
        )
        .unwrap();
        assert_eq!(
            list_path(&s, dir.path(), None),
            Some(presets.join("intro-canal-vk.txt"))
        );
        std::fs::write(presets.join(INTRO_CANAL), packed_list()).unwrap();
        assert_eq!(
            list_path(&s, dir.path(), None),
            Some(presets.join(INTRO_CANAL))
        );
        // The new one wins as soon as it is there.
        std::fs::write(presets.join(PROLOGUE_OPEN_WORLD), packed_list()).unwrap();
        assert_eq!(
            list_path(&s, dir.path(), None),
            Some(presets.join(PROLOGUE_OPEN_WORLD))
        );
    }

    #[test]
    fn has_pso_book_recognizes_cache_and_shipped_book() {
        let exe = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        assert!(!has_pso_book(exe.path(), Some(cache.path())));

        let presets = presets_dir(exe.path());
        std::fs::create_dir_all(&presets).unwrap();
        let shipped = presets.join(PSO_BOOK);
        std::fs::write(&shipped, b"").unwrap();
        assert!(!has_pso_book(exe.path(), Some(cache.path())));
        std::fs::write(&shipped, b"p\tvertex:0123456789abcdef\n").unwrap();
        assert!(has_pso_book(exe.path(), Some(cache.path())));
        assert!(has_pso_book(exe.path(), None));

        std::fs::remove_file(&shipped).unwrap();
        let vk = cache.path().join("pipelines").join("vk");
        std::fs::create_dir_all(&vk).unwrap();
        std::fs::write(vk.join(CREATED_FILE), b"p\tvertex:0123456789abcdef\n").unwrap();
        assert!(has_pso_book(exe.path(), Some(cache.path())));
    }

    #[test]
    fn a_header_names_the_core() {
        let text = b"# a preset\n# core 3\nc\tcompute:0123456789abcdef\nc\tcompute:0123456789abcdee\nc\tcompute:0123456789abcded\nc\tcompute:0123456789abcdec\n";
        assert_eq!(core_marker(text), Some(3));
        assert_eq!(
            core_marker(b"c\tcompute:0123456789abcdef\n# core 3\n"),
            None
        );
        assert_eq!(core_marker(b"# core x\n"), None);
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("a.txt");
        std::fs::write(&f, text).unwrap();
        let info = read_info(&f).unwrap();
        // The header is no record.
        assert_eq!(
            info,
            ListInfo {
                records: 4,
                core: Some(3)
            }
        );
        assert_eq!(info.core_records(), 3);
        // No header: half. A header past the list: the list.
        assert_eq!(
            ListInfo {
                records: 9,
                core: None
            }
            .core_records(),
            4
        );
        assert_eq!(
            ListInfo {
                records: 2,
                core: Some(5)
            }
            .core_records(),
            2
        );
    }

    fn compute(n: u32) -> String {
        format!("c\tcompute:{n:016x}")
    }
    fn graphics(n: u32) -> String {
        format!("g\tvertex:{n:016x},pixel:{:016x}\t00\t28\t45\t1\t0", n + 1)
    }

    #[test]
    fn merging_orders_compute_shared_compute_rest_graphics_shared_graphics_rest() {
        // a: g1 c1 g2 c2 g3; b: c2 g3 c3 g4 c1 (c1, c2, g3 are in both).
        let a = [
            graphics(1),
            compute(1),
            graphics(2),
            compute(2),
            graphics(3),
        ]
        .join("\n");
        let b = [compute(2), graphics(3), compute(3), graphics(4), compute(1)].join("\n");
        let m = merge_prioritized(&a, &b);
        assert_eq!(
            m.records,
            vec![
                compute(1), // both, in a's order
                compute(2),
                compute(3),  // only b's compute
                graphics(3), // both
                graphics(1), // the rest: a's, then b's
                graphics(2),
                graphics(4),
            ]
        );
        assert_eq!(
            (
                m.compute_shared,
                m.compute_rest,
                m.graphics_shared,
                m.graphics_rest
            ),
            (2, 1, 1, 3)
        );
        // Half of 7 rounds up to 4, which is past the 3 compute.
        assert_eq!(m.core, 4);
    }

    #[test]
    fn merging_keeps_each_record_once_and_drops_noise() {
        let a = format!(
            "# header\n{}\n\nnoise\n{}\n{}\n",
            compute(1),
            compute(1),
            graphics(1)
        );
        let m = merge_prioritized(&a, &a);
        assert_eq!(m.records, vec![compute(1), graphics(1)]);
        assert_eq!((m.compute_shared, m.graphics_shared), (1, 1));
        assert_eq!(merge_prioritized("", ""), Merged::default());
    }

    #[test]
    fn the_core_covers_all_the_compute() {
        // Mostly compute: the core is every compute pipeline, not half.
        let a: Vec<String> = (0..9).map(compute).chain([graphics(100)]).collect();
        let m = merge_prioritized(&a.join("\n"), "");
        assert_eq!(m.core, 9);
        assert_eq!(m.records.len(), 10);
    }

    #[test]
    fn a_rendered_preset_reads_back() {
        let a = [compute(1), graphics(1), graphics(2)].join("\n");
        let m = merge_prioritized(&a, &compute(1));
        let text = render(&m, "Prologue + Early Open World");
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("p.txt");
        std::fs::write(&f, &text).unwrap();
        let info = read_info(&f).unwrap();
        assert_eq!(info.records, 3);
        assert_eq!(info.core, Some(m.core));
        assert!(text.starts_with("# Prologue + Early Open World\n"));
        // Merging the rendered text again changes nothing.
        assert_eq!(merge_prioritized(&text, &text).records, m.records);
    }

    /// The preset made for a release (it holds hashes derived from the
    /// game, so it is not in the repository: asset policy) is in the
    /// priority order: every compute pipeline before every graphics one, no
    /// repeats, a core header that covers the compute. Set
    /// `VICTORY_TEST_PRESET` to the file to run it; skipped when unset.
    #[test]
    fn the_shipped_preset_is_in_priority_order() {
        let Some(path) = std::env::var_os("VICTORY_TEST_PRESET") else {
            return;
        };
        let packed = std::fs::read(Path::new(&path)).unwrap();
        let text = String::from_utf8(gunzip(&packed).unwrap()).unwrap();
        let records: Vec<&str> = records_of(&text).collect();
        assert!(records.len() > 5000, "{}", records.len());
        let first_graphics = records.iter().position(|l| l.starts_with('g')).unwrap();
        assert!(records[..first_graphics].iter().all(|l| l.starts_with('c')));
        assert!(records[first_graphics..].iter().all(|l| l.starts_with('g')));
        let unique: std::collections::HashSet<&&str> = records.iter().collect();
        assert_eq!(unique.len(), records.len());
        let core = core_marker(text.as_bytes()).unwrap();
        assert!(core >= first_graphics && core <= records.len());
        // Re-merging the file with itself reproduces it: it is already in order.
        let again = merge_prioritized(&text, &text);
        assert_eq!(
            again.records.iter().map(String::as_str).collect::<Vec<_>>(),
            records
        );
        for line in text.lines().filter(|l| l.starts_with('#')) {
            assert!(!line.contains("DXBC"), "{line}");
        }
    }
}
