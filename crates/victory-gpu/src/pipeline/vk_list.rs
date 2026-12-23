//! The pipeline lists `victory warm --vk` reads: the one vk runs record
//! (`vk/vk-warm.txt` beside the library, [`super::vk_warm`]) or a preset
//! shipped with the launcher (`presets/shaders/*.txt.gz`).
//!
//! A list holds only names: each line is one pipeline, its stages named by
//! the hash of their shader container (`compute:<hash>`, `vertex:<hash>`,
//! ...), and for graphics the title's state and the bound formats. The
//! containers themselves live in the library's `containers/` folder, which
//! runs fill as they record; on a PC that never ran the title they come from
//! the user's own `shaders.rpf` (`victory warm --vk` looks there for any a
//! list names and `containers/` lacks). So a preset carries no game data.
//!
//! Line formats (tab separated):
//! - `c <tab> <stages>`
//! - `g <tab> <stages> <tab> <state hex> <tab> <colors> <tab> <depth> <tab> <samples> <tab> <ia rects>`
//! - `p <tab> <stages> <tab> <state hex>`: a graphics PSO the title created (the PSO
//!   book, `vk/vk-created.txt`, [`CREATED_FILE`]), drawn or not: `victory
//!   warm --all-graphics` primes its format-free shader libraries.
//!
//! A list may be gzip-compressed (`.gz`): a preset of ~5k pipelines is
//! ~2.6 MB as text and a few hundred KB packed.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use victory_decode::pso::PsoState;

/// The record file vk runs write, in the library's `vk` folder.
pub const RECORD_FILE: &str = "vk-warm.txt";
/// The PSO book vk runs write beside it: every graphics PSO the title
/// creates (`p` records).
pub const CREATED_FILE: &str = "vk-created.txt";
/// The compute pipelines the title has dispatched, one `c` record each. The
/// record names every compute shader there is: the title creates them all at
/// its start and dispatches those its settings and place need.
pub const USED_FILE: &str = "vk-used.txt";
/// The line that says a [`USED_FILE`] list has seen the game played, not only
/// its menus ([`proves_use`]).
pub const PLAYED: &str = "# played";
/// The containers' folder, in the library's folder.
pub const CONTAINERS: &str = "containers";

/// The largest list read (unpacked): a full game is ~90k pipelines, ~50 MB.
const MAX_TEXT: usize = 512 << 20;

/// Reads a list, unpacking it if it is gzip (by its magic, whatever the
/// name says).
pub fn read(path: &Path) -> io::Result<String> {
    let bytes = std::fs::read(path)?;
    let bytes = if is_gzip(&bytes) {
        gunzip(&bytes)?
    } else {
        bytes
    };
    String::from_utf8(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "the list is not UTF-8 text"))
}

/// Whether `bytes` start with gzip's magic.
pub fn is_gzip(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x1f, 0x8b])
}

/// Unpacks one gzip member (as `gzip` writes it).
pub fn gunzip(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("gzip: {what}"));
    // ISIZE: the unpacked size mod 2^32, the member's last four bytes.
    let tail = bytes
        .len()
        .checked_sub(4)
        .and_then(|at| bytes.get(at..))
        .ok_or_else(|| bad("too short"))?;
    let size = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as usize;
    if size > MAX_TEXT {
        return Err(bad("unpacks past 512 MB"));
    }
    // One spare byte: a stream that would fill it is longer than it says.
    let mut out = vec![0u8; size + 1];
    let config = zlib_rs::InflateConfig { window_bits: 31 };
    let (got, code) = zlib_rs::decompress_slice(&mut out, bytes, config);
    if code != zlib_rs::ReturnCode::Ok {
        return Err(bad(&format!("corrupt ({code:?})")));
    }
    let n = got.len();
    if n != size {
        return Err(bad("size differs from its trailer"));
    }
    out.truncate(n);
    Ok(out)
}

/// Packs `bytes` as one gzip member (level 9).
pub fn gzip(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = vec![0u8; zlib_rs::compress_bound(bytes.len()) + 32];
    let config = zlib_rs::DeflateConfig {
        window_bits: 31,
        ..zlib_rs::DeflateConfig::new(9)
    };
    let (got, code) = zlib_rs::compress_slice(&mut out, bytes, config);
    if code != zlib_rs::ReturnCode::Ok {
        return Err(io::Error::other(format!("gzip: {code:?}")));
    }
    let n = got.len();
    out.truncate(n);
    Ok(out)
}

/// One line read back, before its containers are.
#[derive(Clone, Debug, PartialEq)]
pub enum Line<'a> {
    Compute(Vec<(&'static str, &'a str)>),
    Graphics {
        stages: Vec<(&'static str, &'a str)>,
        state: PsoState,
        colors: Vec<u32>,
        depth: u32,
        samples: u32,
        ia_rects: bool,
    },
    /// A PSO-book record: the PSO as created, no draw.
    Created {
        stages: Vec<(&'static str, &'a str)>,
        state: PsoState,
    },
}

impl<'a> Line<'a> {
    /// Its stages: (stage name, container hash).
    pub fn stages(&self) -> &[(&'static str, &'a str)] {
        match self {
            Line::Compute(s)
            | Line::Graphics { stages: s, .. }
            | Line::Created { stages: s, .. } => s,
        }
    }
}

/// Whether `record` is a PSO-book record (`p`).
pub fn is_created(record: &str) -> bool {
    record.starts_with("p\t")
}

/// The state words of a record's hex field.
fn state_words(state: &str) -> Option<PsoState> {
    if state.len() % 8 != 0 {
        return None;
    }
    let words: Option<Vec<u32>> = (0..state.len())
        .step_by(8)
        .map(|i| u32::from_str_radix(state.get(i..i + 8)?, 16).ok())
        .collect();
    PsoState::decode(&words?)
}

/// The stage names records use (`Shader::stage`).
pub fn stage_name(name: &str) -> Option<&'static str> {
    [
        "compute",
        "vertex",
        "pixel",
        "geometry",
        "mesh",
        "hull",
        "domain",
        "amplification",
    ]
    .into_iter()
    .find(|s| *s == name)
}

/// A container hash as records write it: 16 lowercase hex digits.
pub fn is_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse_stages(list: &str) -> Option<Vec<(&'static str, &str)>> {
    list.split(',')
        .map(|part| {
            let (name, hash) = part.split_once(':')?;
            is_hash(hash).then_some((stage_name(name)?, hash))
        })
        .collect()
}

/// Parses one line; `None` if it is not a record this build reads.
pub fn parse(line: &str) -> Option<Line<'_>> {
    let f: Vec<&str> = line.split('\t').collect();
    match f.as_slice() {
        ["c", list] => Some(Line::Compute(parse_stages(list)?)),
        ["p", list, state] => Some(Line::Created {
            stages: parse_stages(list)?,
            state: state_words(state)?,
        }),
        ["g", list, state, colors, depth, samples, rects] => {
            let colors: Option<Vec<u32>> = if colors.is_empty() {
                Some(Vec::new())
            } else {
                colors.split(',').map(|c| c.parse().ok()).collect()
            };
            Some(Line::Graphics {
                stages: parse_stages(list)?,
                state: state_words(state)?,
                colors: colors?,
                depth: depth.parse().ok()?,
                samples: samples.parse().ok()?,
                ia_rects: match *rects {
                    "1" => true,
                    "0" => false,
                    _ => return None,
                },
            })
        }
        _ => None,
    }
}

/// The bytes of container `hash` in folder `containers` (0: it is not there).
pub fn container_bytes(containers: &Path, hash: &str) -> u64 {
    std::fs::metadata(containers.join(format!("{hash}.cdxil"))).map_or(0, |m| m.len())
}

/// The list's records: its non-empty lines, but for `#` comments (a
/// preset's header, [`core_marker`]).
pub fn records(text: &str) -> impl Iterator<Item = &str> + Clone {
    text.lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
}

/// A preset's `# core <n>` header line: its first `n` records (in list
/// order) are the ones worth playing on, so a warm says when they are made
/// (`victory warm --vk`'s `vk core` lines; the launcher's "Launch Now").
/// `None` if there is none (a recorded list, an older preset).
pub fn core_marker(text: &str) -> Option<usize> {
    text.lines()
        .map(str::trim)
        .take_while(|l| l.is_empty() || l.starts_with('#'))
        .find_map(|l| {
            l.strip_prefix('#')?
                .trim()
                .strip_prefix("core ")?
                .trim()
                .parse()
                .ok()
        })
}

/// Whether the compute records of list `text` are those the game needs to
/// play: it dispatched them, and was played in the world ([`PLAYED`]). A list
/// of a run that ended in the menus knows too few.
pub fn proves_use(text: &str) -> bool {
    text.lines().any(|l| l.trim_end() == PLAYED)
}

/// Every container hash the readable ones of `records` name.
pub fn hashes<'r>(records: impl Iterator<Item = &'r str>) -> BTreeSet<String> {
    let mut out: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for r in records {
        // The state is not needed: a record is read whole when it is made.
        let stages = r.split('\t').nth(1).unwrap_or_default();
        out.extend(parse_stages(stages).iter().flatten().map(|(_, h)| *h));
    }
    out.into_iter().map(str::to_owned).collect()
}

/// Whether `dir` holds container `hash`, whole (its bytes hash to its name).
pub fn has_container(dir: &Path, hash: &str) -> bool {
    std::fs::read(dir.join(format!("{hash}.cdxil")))
        .is_ok_and(|b| super::cache_dir::container_hash(&b) == hash)
}

/// The containers of a library's `containers/` folder that lists name:
/// each is read and hashed once, whatever number of lists ask.
pub struct Stock<'a> {
    dir: &'a Path,
    have: BTreeSet<String>,
    lack: BTreeSet<String>,
}

impl<'a> Stock<'a> {
    pub fn new(dir: &'a Path) -> Stock<'a> {
        Stock {
            dir,
            have: BTreeSet::new(),
            lack: BTreeSet::new(),
        }
    }

    /// Those of `hashes` the folder lacks or holds damaged.
    pub fn missing(&mut self, hashes: &BTreeSet<String>) -> BTreeSet<String> {
        let new: Vec<&String> = hashes
            .iter()
            .filter(|h| !self.have.contains(*h) && !self.lack.contains(*h))
            .collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let whole: Vec<bool> = std::thread::scope(|s| {
            let parts: Vec<_> = new
                .chunks(new.len().div_ceil(threads).max(1))
                .map(|part| {
                    s.spawn(|| {
                        let has = part.iter().map(|h| has_container(self.dir, h));
                        has.collect::<Vec<bool>>()
                    })
                })
                .collect();
            let each = parts.into_iter().map(|p| p.join().unwrap_or_default());
            each.flatten().collect()
        });
        for (h, whole) in new.into_iter().zip(whole) {
            if whole {
                self.have.insert(h.clone());
            } else {
                self.lack.insert(h.clone());
            }
        }
        hashes.difference(&self.have).cloned().collect()
    }

    /// `hashes` were put into the folder.
    pub fn added(&mut self, hashes: &BTreeSet<String>) {
        for h in hashes {
            self.lack.remove(h);
            self.have.insert(h.clone());
        }
    }
}

/// A list checked against a containers folder (`victory warm --vk
/// --dry-run`): no backend needed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Check {
    pub records: usize,
    pub compute: usize,
    pub graphics: usize,
    /// PSO-book records (`p`): their shader libraries are primed.
    pub created: usize,
    /// Lines this build cannot read.
    pub unreadable: usize,
    /// Readable lines naming a container `dir` lacks.
    pub without_container: usize,
}

impl Check {
    /// Records `victory warm --vk` skips.
    pub fn broken(&self) -> usize {
        self.unreadable + self.without_container
    }
}

/// `records` checked against `stock`.
pub fn check<'r>(records: impl Iterator<Item = &'r str> + Clone, stock: &mut Stock) -> Check {
    let lack = stock.missing(&hashes(records.clone()));
    let mut c = Check::default();
    for line in records {
        c.records += 1;
        match parse(line) {
            None => c.unreadable += 1,
            Some(l) if l.stages().iter().any(|(_, h)| lack.contains(*h)) => {
                c.without_container += 1;
            }
            Some(Line::Compute(_)) => c.compute += 1,
            Some(Line::Graphics { .. }) => c.graphics += 1,
            Some(Line::Created { .. }) => c.created += 1,
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn container(tag: &str) -> (Vec<u8>, String) {
        let bytes = format!("DXBC container {tag}").into_bytes();
        let hash = super::super::cache_dir::container_hash(&bytes);
        (bytes, hash)
    }

    fn graphics_line(vs: &str, ps: &str) -> String {
        let state: String = PsoState::default()
            .encode()
            .iter()
            .map(|w| format!("{w:08x}"))
            .collect();
        format!("g\tvertex:{vs},pixel:{ps}\t{state}\t28,0\t45\t1\t0")
    }

    fn created_line(vs: &str, ps: &str) -> String {
        let state: String = PsoState::default()
            .encode()
            .iter()
            .map(|w| format!("{w:08x}"))
            .collect();
        format!("p\tvertex:{vs},pixel:{ps}\t{state}")
    }

    #[test]
    fn parses_pso_book_lines() {
        let p = created_line("00000000000000aa", "00000000000000bb");
        assert!(is_created(&p));
        assert!(!is_created(&graphics_line(
            "00000000000000aa",
            "00000000000000bb"
        )));
        match parse(&p) {
            Some(Line::Created { stages, state }) => {
                assert_eq!(
                    stages,
                    vec![
                        ("vertex", "00000000000000aa"),
                        ("pixel", "00000000000000bb")
                    ]
                );
                assert_eq!(state, PsoState::default());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(parse(&p).unwrap().stages().len(), 2);
        // A book line with a draw's fields, or a broken state, is no record.
        for bad in [
            format!("{p}\t28\t45\t1\t0"),
            "p\tvertex:00000000000000aa\t0".to_owned(),
            "p\tvertex:00000000000000aa".to_owned(),
        ] {
            assert_eq!(parse(&bad), None, "{bad:?}");
        }
    }

    #[test]
    fn gzip_round_trips() {
        let text = "c\tcompute:0123456789abcdef\n".repeat(1000);
        let packed = gzip(text.as_bytes()).unwrap();
        assert!(is_gzip(&packed));
        assert!(packed.len() < text.len() / 10);
        assert_eq!(gunzip(&packed).unwrap(), text.as_bytes());
        // Damaged: a byte of the stream, or the trailer's size.
        let mut bad = packed.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x55;
        assert!(gunzip(&bad).is_err());
        let mut bad = packed.clone();
        let at = bad.len() - 4;
        bad[at] ^= 1;
        assert!(gunzip(&bad).is_err());
        assert!(gunzip(&[0x1f, 0x8b]).is_err());
    }

    #[test]
    fn reads_plain_and_gzip_lists_alike() {
        let dir = tempfile::tempdir().unwrap();
        let text = "c\tcompute:0123456789abcdef\nc\tcompute:fedcba9876543210\n";
        let plain = dir.path().join("a.txt");
        let packed = dir.path().join("a.txt.gz");
        std::fs::write(&plain, text).unwrap();
        std::fs::write(&packed, gzip(text.as_bytes()).unwrap()).unwrap();
        assert_eq!(read(&plain).unwrap(), text);
        assert_eq!(read(&packed).unwrap(), text);
        assert!(read(&dir.path().join("none.txt")).is_err());
    }

    #[test]
    fn a_preset_header_is_no_record() {
        let text = "# prologue + early open world\n# core 2\nc\tcompute:0123456789abcdef\n\ng\tx\n";
        assert_eq!(records(text).count(), 2);
        assert_eq!(core_marker(text), Some(2));
        // Only in the header: a later "# core" line is no marker.
        assert_eq!(core_marker("c\tcompute:0123456789abcdef\n# core 9\n"), None);
        assert_eq!(core_marker("c\tcompute:0123456789abcdef\n"), None);
        assert_eq!(core_marker("# core many\n"), None);
    }

    #[test]
    fn parses_compute_and_graphics_lines() {
        let g = graphics_line("00000000000000aa", "00000000000000bb");
        match parse(&g) {
            Some(Line::Graphics {
                stages,
                state,
                colors,
                depth,
                samples,
                ia_rects,
            }) => {
                assert_eq!(
                    stages,
                    vec![
                        ("vertex", "00000000000000aa"),
                        ("pixel", "00000000000000bb")
                    ]
                );
                assert_eq!(state, PsoState::default());
                assert_eq!(colors, vec![28, 0]);
                assert_eq!((depth, samples, ia_rects), (45, 1, false));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            parse("c\tcompute:0123456789abcdef"),
            Some(Line::Compute(vec![("compute", "0123456789abcdef")]))
        );
        for bad in [
            "",
            "c",
            "c\tcompute:0123",
            "c\tcompute:0123456789ABCDEF",
            "c\tcomputer:0123456789abcdef",
            "x\tcompute:0123456789abcdef",
            "g\tvertex:0123456789abcdef\t0\t\t0\t1\t0",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn finds_missing_containers_and_checks() {
        let dir = tempfile::tempdir().unwrap();
        let (a, ha) = container("a");
        let (b, hb) = container("b");
        let (_, hc) = container("c");
        std::fs::write(dir.path().join(format!("{ha}.cdxil")), &a).unwrap();
        std::fs::write(dir.path().join(format!("{hb}.cdxil")), &b).unwrap();
        // Damaged: named c, holds a's bytes.
        std::fs::write(dir.path().join(format!("{hc}.cdxil")), &a).unwrap();
        let text = format!(
            "c\tcompute:{ha}\n{}\n{}\nnot a record\n\n{}\n",
            graphics_line(&ha, &hb),
            graphics_line(&ha, &hc),
            created_line(&hb, &ha)
        );
        assert_eq!(hashes(records(&text)).len(), 3);
        let mut stock = Stock::new(dir.path());
        assert_eq!(
            stock
                .missing(&hashes(records(&text)))
                .into_iter()
                .collect::<Vec<_>>(),
            vec![hc.clone()]
        );
        let c = check(records(&text), &mut stock);
        assert_eq!(
            c,
            Check {
                records: 5,
                compute: 1,
                graphics: 1,
                created: 1,
                unreadable: 1,
                without_container: 1,
            }
        );
        assert_eq!(c.broken(), 2);
    }

    /// A real list (a preset, `.txt` or `.txt.gz`) reads whole: every line
    /// a record this build parses. `VICTORY_TEST_VK_LIST=<file>`; with
    /// `VICTORY_TEST_VK_CONTAINERS=<dir>` too, every shader it names must
    /// be there (after a `victory warm --vk --dry-run` filled them from the
    /// archive). Skipped when unset (docs/asset-policy.md: real files come
    /// from the environment).
    #[test]
    fn a_real_list_reads_whole() {
        let Some(path) = std::env::var_os("VICTORY_TEST_VK_LIST") else {
            return;
        };
        let text = read(Path::new(&path)).unwrap();
        let n = records(&text).count();
        assert!(n > 0);
        let unreadable: Vec<&str> = records(&text).filter(|l| parse(l).is_none()).collect();
        assert!(
            unreadable.is_empty(),
            "{} of {n} unreadable, first: {:?}",
            unreadable.len(),
            unreadable.first()
        );
        if let Some(dir) = std::env::var_os("VICTORY_TEST_VK_CONTAINERS") {
            let c = check(records(&text), &mut Stock::new(Path::new(&dir)));
            assert_eq!(c.broken(), 0, "{c:?}");
            assert_eq!(c.compute + c.graphics + c.created, n);
        }
    }
}
