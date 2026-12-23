//! Every hook planned against the title's own file, on any host:
//!
//! ```text
//! VICTORY_TITLE_EXE=<the title's exe> \
//!     cargo test --release -p victory-loader dry_run -- --nocapture
//! ```
//!
//! Without the variable the test does nothing. Nothing of the file is kept or
//! printed but offsets. With `VICTORY_HOOKS_OUT=<folder outside the
//! repository>` the image is written there as it is before and after, with the
//! hooks' code, for a disassembler.
//!
//! What it proves of each edit, beyond the bytes that planning compares:
//! - the edit and its surroundings occur once in the title's code;
//! - it begins and ends where instructions do, read from the start of its
//!   function, and stays inside that function;
//! - no direct branch of the title's code, no relocated pointer and no function
//!   entry lands inside it, past its first byte, and if it is more than one
//!   instruction, its function has no jump through a register (whose table
//!   could name one of them);
//! - no base relocation touches its bytes;
//! - every branch in what is written goes to the title or to the hooks'
//!   code.

use std::collections::BTreeSet;

use super::*;
use victory_pe::{ImageInfo, layout};

/// The switch's value that the tests plan a hook with: all it can do.
pub(super) fn value_for(hook: &Hook) -> &'static str {
    match hook.name {
        "insertq" => "force",
        "settings-tier" => "gi:low,ai:medium",
        "visual-tier" => "probes:0.5,lights:0.7,lod-lights:0.7,series-s",
        "population" => "cars:0.75,parked:0.75,people:0.75",
        _ => "1",
    }
}

/// The file as the loader maps it, and what its tables say.
struct Title {
    info: ImageInfo,
    bytes: Vec<u8>,
    /// The code sections.
    code: Vec<std::ops::Range<usize>>,
    /// `.pdata`: functions and their parts, sorted.
    functions: Vec<std::ops::Range<usize>>,
    /// Where a base relocation is applied, and what it points to.
    relocations: Vec<(usize, usize)>,
}

fn u32_at(b: &[u8], at: usize) -> usize {
    layout::read_u32(b, at).unwrap() as usize
}

impl Title {
    fn read(path: &std::ffi::OsStr) -> Title {
        let file = std::fs::read(path).expect("VICTORY_TITLE_EXE");
        let hash = blake3::hash(&file).to_hex();
        assert!(hash.starts_with(BUILD), "not the build of the hooks");
        let info = ImageInfo::parse(&file).unwrap();
        let mut bytes = vec![0u8; info.size_of_image as usize];
        let mut code = Vec::new();
        for s in &info.sections {
            let at = s.rva as usize;
            let Some(from) = info.rva_to_file_offset(s.rva) else {
                continue;
            };
            let raw = &file[from as usize..];
            let len = (s.virtual_size.min(s.file_size) as usize).min(raw.len());
            bytes[at..at + len].copy_from_slice(&raw[..len]);
            if s.characteristics & 0x2000_0000 != 0 {
                code.push(at..at + len);
            }
        }
        let table = |index: usize| {
            let d = layout::data_directory_offset(&file, index).unwrap();
            let (at, len) = (u32_at(&file, d), u32_at(&file, d + 4));
            &bytes[at..at + len]
        };
        let mut functions: Vec<_> = table(3)
            .chunks_exact(12)
            .map(|f| u32_at(f, 0)..u32_at(f, 4))
            .filter(|f| f.start != 0)
            .collect();
        functions.sort_by_key(|f| f.start);
        let mut relocations = Vec::new();
        let mut blocks = table(layout::dir::BASERELOC);
        while blocks.len() >= 8 {
            let (page, len) = (u32_at(blocks, 0), u32_at(blocks, 4));
            if len < 8 {
                break;
            }
            for e in blocks[8..len].chunks_exact(2) {
                let e = usize::from(u16::from_le_bytes([e[0], e[1]]));
                if e >> 12 == 10 {
                    let at = page + (e & 0xFFF);
                    let to = layout::read_u64(&bytes, at).unwrap() as usize;
                    relocations.push((at, to.wrapping_sub(info.image_base as usize)));
                }
            }
            blocks = &blocks[len..];
        }
        Title {
            info,
            bytes,
            code,
            functions,
            relocations,
        }
    }

    /// The function part that holds `at`, if `.pdata` knows one; else the
    /// gap between two (functions without a frame).
    fn around(&self, at: usize) -> std::ops::Range<usize> {
        let i = self.functions.partition_point(|f| f.start <= at);
        let section = self.code.iter().find(|c| c.contains(&at)).unwrap();
        let before = i.checked_sub(1).map(|i| self.functions[i].clone());
        match before {
            Some(f) if f.contains(&at) => f,
            _ => {
                let end = self.functions.get(i).map_or(section.end, |f| f.start);
                before.map_or(section.start, |f| f.end)..end
            }
        }
    }

    /// Calls `each` with every instruction of the code: function by function,
    /// and the gaps between them.
    fn instructions(&self, mut each: impl FnMut(usize, &insn::Insn)) {
        for section in &self.code {
            let mut cuts: BTreeSet<usize> = BTreeSet::from([section.start, section.end]);
            for f in &self.functions {
                if section.contains(&f.start) {
                    cuts.extend([f.start, f.end]);
                }
            }
            let cuts: Vec<usize> = cuts.into_iter().collect();
            for w in cuts.windows(2) {
                let mut at = w[0];
                while at < w[1] {
                    match insn::decode(&self.bytes[at..w[1].min(at + 15)]) {
                        Some(i) => {
                            each(at, &i);
                            at += i.len;
                        }
                        None => at += 1,
                    }
                }
            }
        }
    }

    /// How often `what` occurs in the code (two at most).
    fn occurrences(&self, what: &[u8]) -> usize {
        self.code
            .iter()
            .flat_map(|c| self.bytes[c.clone()].windows(what.len()))
            .filter(|w| w[0] == what[0] && *w == what)
            .take(2)
            .count()
    }
}

#[test]
fn dry_run_of_every_hook_against_the_title() {
    let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
        println!("VICTORY_TITLE_EXE is not set: nothing to check");
        return;
    };
    let title = Title::read(&path);
    // The one hook that needs a partner (the heap feed's ring).
    pool_close::feed(0, 0, 0);
    let base = title.info.image_base as usize;
    // As far below the image as the loader's search may go in practice.
    let arena_at = base - 0x100_0000;
    let every = |h: &Hook| Some(value_for(h).to_owned());
    let (plan, outcomes) = plan(Image::copy(base, &title.bytes), arena_at, &every);

    // Branches into code, once for all edits.
    let inside = |to: usize| {
        plan.edits
            .iter()
            .find(|e| to > e.at && to < e.at + e.old.len())
    };
    let mut instructions = 0usize;
    title.instructions(|at, i| {
        instructions += 1;
        if let Some(to) = i.target(&title.bytes[at..at + i.len], at as u64)
            && let Some(e) = inside(to as usize)
        {
            // The title's branch, unless it is in code that goes.
            let gone = |x: usize| x >= e.at && x < e.at + e.old.len();
            assert!(gone(at), "{}: +{at:#x} branches into +{to:#x}", e.what);
        }
    });
    for (at, to) in &title.relocations {
        assert!(inside(*to).is_none(), "+{at:#x} points into +{to:#x}");
        for e in &plan.edits {
            let end = e.at + e.old.len();
            assert!(at + 8 <= e.at || *at >= end, "{}: +{at:#x} moves", e.what);
        }
    }
    println!(
        "{instructions} instructions, {} pointers",
        title.relocations.len()
    );

    for (hook, outcome) in HOOKS.iter().zip(&outcomes) {
        let Outcome::Planned { edits, says } = outcome else {
            panic!("{}: {outcome:?}", hook.name);
        };
        println!("{} ({:?}): {says}", hook.name, hook.class);
        for e in &plan.edits[edits.clone()] {
            check(&title, e, base, arena_at..arena_at + plan.arena.len());
        }
    }
    write_out(&title, &plan);
}

/// One edit, against the whole title (see the module's list).
fn check(title: &Title, e: &Edit, base: usize, arena: std::ops::Range<usize>) {
    let end = e.at + e.old.len();
    assert_eq!(title.bytes[e.at..end], e.old, "{}", e.what);
    assert!(e.code, "{}: data edits need checks of their own", e.what);
    let around = title.around(e.at);
    assert!(end <= around.end, "{}: past its function", e.what);
    // Instruction starts, from the function's own start.
    let mut at = around.start;
    let mut starts = BTreeSet::new();
    while at < end {
        starts.insert(at);
        at += insn::decode(&title.bytes[at..around.end]).map_or(1, |i| i.len);
    }
    assert!(
        starts.contains(&e.at) && at == end,
        "{}: +{:#x} is not whole instructions",
        e.what,
        e.at
    );
    if starts.range(e.at..end).count() > 1 {
        let mut at = around.start;
        while at < around.end {
            let code = &title.bytes[at..around.end];
            let op = usize::from(matches!(code[0], 0x41 | 0x49));
            assert!(
                !(code[op] == 0xFF && matches!(code.get(op + 1), Some(0xE0..=0xE7))),
                "{}: a jump through a register at +{at:#x}",
                e.what
            );
            at += insn::decode(code).map_or(1, |i| i.len);
        }
    }
    // The bytes with as much around them as it takes to be the only ones.
    let mut context = 0;
    while title.occurrences(&title.bytes[e.at - context..end + context]) != 1 {
        context += 16;
        assert!(context <= 512, "{}: +{:#x} is not unique", e.what, e.at);
    }
    // Where the new code goes.
    let mut at = 0;
    while at < e.new.len() {
        let i = insn::decode(&e.new[at..]).unwrap();
        if let Some(to) = i.target(&e.new[at..], (base + e.at + at) as u64) {
            let to = to as usize;
            let kept = |x: usize| x < base + e.at || x >= base + end;
            let in_title = to > base && to < base + title.bytes.len() && kept(to);
            let own = to >= base + e.at && to < base + e.at + e.new.len();
            assert!(in_title || own || arena.contains(&to), "{}", e.what);
        }
        at += i.len;
    }
    println!(
        "  +{:#x} {} bytes in +{:#x}..+{:#x}, unique with {context} bytes around: {}",
        e.at,
        e.old.len(),
        around.start,
        around.end,
        e.what
    );
}

/// The image before and after, and the hooks' code, for a disassembler.
fn write_out(title: &Title, plan: &Plan) {
    let Some(out) = std::env::var_os("VICTORY_HOOKS_OUT").map(std::path::PathBuf::from) else {
        return;
    };
    victory_core::ensure_outside_repo(&out).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let mut after = title.bytes.clone();
    let mut list = String::new();
    for e in &plan.edits {
        after[e.at..e.at + e.new.len()].copy_from_slice(&e.new);
        list.push_str(&format!("{:x} {:x} {}\n", e.at, e.old.len(), e.what));
    }
    std::fs::write(out.join("before.img"), &title.bytes).unwrap();
    std::fs::write(out.join("after.img"), &after).unwrap();
    std::fs::write(out.join("arena.bin"), &plan.arena).unwrap();
    std::fs::write(out.join("edits.txt"), list).unwrap();
}
