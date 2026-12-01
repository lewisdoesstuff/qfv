//! `VICTORY_T2_BIND_COUNT` (toggled!, off; counters only): what T2's bind
//! needs to know before it is built (cpath/t2-sizing-2026-12-01.md, main
//! 12-01). T2 binds a table as one copy of the descriptors the draw's
//! shaders name, with nulls elsewhere. That is the same as today's fill of
//! the whole 0..n only where nothing reads a slot the used set leaves out,
//! and only a read at an index computed in the code can.
//!
//! 1. **Per shader**, from its console program by the translator's own
//!    tracing (`victory_shader::resource::track`; nothing the translator
//!    makes or the shader cache keeps changes): the tables it reads a
//!    descriptor from at a computed index, and of those the ones read only
//!    at a root constant's index (`RootIndexedView`), which the bind
//!    evaluates and already names (`selected`).
//! 2. **Per table walked** (`State::tables`, each table made afresh): whether
//!    its used set (the used resources' slots and the root-constant picks)
//!    is all of 0..n, the slots of 0..n it leaves out, and whether the
//!    shader reads that table at an index the bind cannot evaluate.
//!
//! With the switch off at launch, shaders are not traced (their tables
//! count as "shader not traced").

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the counts are taken.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_T2_BIND_COUNT")
}

/// A shader's tables (bit per root slot, 0..63) read at a computed index:
/// any, and those the bind cannot evaluate (not a root constant's index).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Computed {
    pub(crate) any: u64,
    pub(crate) open: u64,
    /// Whether the shader was traced.
    pub(crate) known: bool,
}

/// Shaders traced, with a computed in-table read, with one the bind cannot
/// evaluate, not traced (the tracing failed). Since the start.
static SHADERS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The tables of `program` (the program of `container` that was
/// translated) read at a computed index.
pub(crate) fn computed(
    container: &victory_shader::Container,
    program: Option<&victory_shader::NativeProgram>,
) -> Computed {
    let Some(program) = program else {
        return Computed {
            known: true,
            ..Computed::default()
        };
    };
    match trace(container, program) {
        Ok(c) => {
            SHADERS[0].fetch_add(1, Relaxed);
            if c.any != 0 {
                SHADERS[1].fetch_add(1, Relaxed);
            }
            if c.open != 0 {
                SHADERS[2].fetch_add(1, Relaxed);
            }
            c
        }
        Err(_) => {
            SHADERS[3].fetch_add(1, Relaxed);
            Computed::default()
        }
    }
}

fn trace(
    container: &victory_shader::Container,
    program: &victory_shader::NativeProgram,
) -> Result<Computed, victory_shader::ShaderError> {
    use victory_shader::RootType;
    use victory_shader::resource::Source;
    // As the translator takes it (`emit::translate_plain`).
    let mut native = program.clone();
    victory_shader::emit::host_form(container, &mut native);
    let p = victory_shader::spill::build(&native)?;
    let st = victory_shader::structure::structure(&p);
    let res = victory_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let mut c = Computed {
        known: true,
        ..Computed::default()
    };
    for d in &res.descriptors {
        for leaf in d.source.leaves() {
            let (load, first, lanes) = match *leaf {
                Source::Loaded { load, first } => (load, first, false),
                Source::Fetched { load, first } => (load, first, true),
                _ => continue,
            };
            let Ok(i) = res.scalar.binary_search_by_key(&load, |(site, _)| *site) else {
                continue;
            };
            let address = res.scalar[i].1;
            let Some(base) = native.layout.get(address.param) else {
                continue;
            };
            if base.root != RootType::Table || (address.dynamic.is_none() && !lanes) {
                continue;
            }
            let bit = 1u64 << (base.slot & 63);
            c.any |= bit;
            // A root constant's index (`resource`'s `root_indexed_view`):
            // the same table slot and byte.
            let byte = address.offset.wrapping_add(u32::from(first) * 4);
            let evaluated = !lanes
                && res
                    .root_indexed_views
                    .iter()
                    .any(|v| v.table_slot == base.slot && v.byte_offset == byte);
            if !evaluated {
                c.open |= bit;
            }
        }
    }
    Ok(c)
}

thread_local! {
    /// The shader whose tables `State::tables` walks now.
    static SHADER: Cell<Computed> = const {
        Cell::new(Computed { any: 0, open: 0, known: false })
    };
    /// Scratch: which of a table's slots 0..n are named.
    static NAMED: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
}

/// The shader whose tables are walked next.
pub(crate) fn shader(c: Computed) {
    SHADER.set(c);
}

/// Since the last line: tables walked; used set all of 0..n; not; slots of
/// 0..n left out; of the not, read at an index the bind cannot evaluate,
/// and read at a root constant's index only; of the 0..n, read at an index
/// the bind cannot evaluate; shader not traced.
static TABLES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A table at root slot `slot`, `n` slots long, the shader naming
/// `entries` and picking `selected` by root constants.
pub(crate) fn table(slot: u8, n: u32, entries: &[&victory_shader::UsedResource], selected: &[u32]) {
    let c = SHADER.get();
    let named = NAMED.with(|v| {
        let v = &mut *v.borrow_mut();
        v.clear();
        v.resize(n as usize, false);
        for k in entries
            .iter()
            .map(|u| u.table_offset_dwords / 8)
            .chain(selected.iter().copied())
        {
            if let Some(at) = v.get_mut(k as usize) {
                *at = true;
            }
        }
        v.iter().filter(|&&b| b).count() as u64
    });
    let bit = 1u64 << (slot & 63);
    let open = c.open & bit != 0;
    TABLES[0].fetch_add(1, Relaxed);
    if named == u64::from(n) {
        TABLES[1].fetch_add(1, Relaxed);
        if open {
            TABLES[6].fetch_add(1, Relaxed);
        }
    } else {
        TABLES[2].fetch_add(1, Relaxed);
        TABLES[3].fetch_add(u64::from(n) - named, Relaxed);
        if open {
            TABLES[4].fetch_add(1, Relaxed);
        } else if c.any & bit != 0 {
            TABLES[5].fetch_add(1, Relaxed);
        }
    }
    if !c.known {
        TABLES[7].fetch_add(1, Relaxed);
    }
}

/// The counts with the frame lines, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let t = TABLES
        .each_ref()
        .map(|s| s.swap(0, Relaxed) as f64 / frames);
    let s = SHADERS.each_ref().map(|s| s.load(Relaxed));
    tracing::info!(
        "T2 bind count per frame (VICTORY_T2_BIND_COUNT): {:.0} tables walked; used set all of 0..n {:.0}, not {:.0} ({:.0} slots of 0..n left out); of the not, read at an index the bind cannot evaluate {:.1}, at a root constant's index only {:.1}; of the 0..n, read at an index the bind cannot evaluate {:.1}; shader not traced {:.1} | shaders so far: {} traced, {} read a table at a computed index, {} at one the bind cannot evaluate, {} not traced",
        t[0],
        t[1],
        t[2],
        t[3],
        t[4],
        t[5],
        t[6],
        t[7],
        s[0],
        s[1],
        s[2],
        s[3]
    );
}
