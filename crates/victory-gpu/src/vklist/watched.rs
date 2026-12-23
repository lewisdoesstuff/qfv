//! The watched shaders (`VICTORY_VK_WATCH_SHADERS`): their last calls with the
//! tables they bound, before and after the descriptor sync, for a fault report
//! or a capture.

use super::*;

/// r1o (runs 1120-1130: compute 17af15c4015cb4b6 is on the card at 4 of 7
/// device losses, an atomic fault each time): the calls of the shaders named
/// in `VICTORY_VK_WATCH_SHADERS` (hashes, comma-separated) keep their tables'
/// text; the last [`WATCHED_KEPT`] of each listed shader go into the
/// device-fault report, and the first 8 calls are logged.
pub(super) fn watch() -> &'static [String] {
    static WATCH: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    WATCH.get_or_init(|| {
        std::env::var("VICTORY_VK_WATCH_SHADERS")
            .map(|v| watch_list(&v))
            .unwrap_or_default()
    })
}

pub(super) fn watched_shader(hash: &str) -> bool {
    watched_in(watch(), &[hash])
}

/// Calls kept per watched shader (r1t, run 1140: one ring for all let a
/// frequent draw push a rare dispatch out, so each listed hash has its own).
pub(super) const WATCHED_KEPT: usize = 4;

/// One watched call: its text at Draw, the view tables it binds, and their
/// state after the next Execute's sync (r1q, Neon 12-03: t0 at Draw, t1
/// after the sync, then at the fault).
pub(super) struct Watched {
    /// The listed hash the call matched (its ring).
    pub(super) key: String,
    pub(super) text: String,
    /// (root slot, heap start, first slot).
    pub(super) tables: Vec<(u8, u64, u32)>,
    pub(super) t1: Option<String>,
    /// The frame of the call (t1 is said for every call of a capture frame).
    pub(super) frame: u64,
    /// r1z2: t2 was said (at the first present after the call's list ran).
    pub(super) t2_said: bool,
    /// The call's number among the watched calls.
    pub(super) call: u64,
    /// r1z2: colour target 0 right after the draw (capture frames).
    pub(super) snap: Option<Snap>,
    /// r1z3: the recording the call is in ([`Recorder::seq`]).
    pub(super) seq: u32,
    /// r1z3: the epoch of the latest submitted execution of that recording.
    pub(super) ran: Option<victory_vk::submit::GpuEpoch>,
    /// r1z3: the vertex buffers as the card had them after the draw.
    pub(super) vsnaps: Vec<VSnap>,
}

static WATCHED: std::sync::Mutex<std::collections::VecDeque<Watched>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// The state of the first [`TABLE_LOOK`] slots of a view table: per slot,
/// whether the title's heap holds a record (`T`, read through the engine;
/// `?` unreadable) and whether the mirror wrote the slot (`M`), then the
/// first record's first 16 bytes. `t-` / `-M` / `TM` / `--` per slot.
fn table_state(heap_start: u64, base: u32) -> String {
    use std::fmt::Write;
    let mut out = format!("slot {base}:");
    let mut first: Option<[u8; TITLE_RECORD]> = None;
    // r1s: why each `T-` slot (a title record the mirror did not write) is so,
    // with its record's first 12 bytes.
    let mut whys = Vec::new();
    for slot in base..base.saturating_add(TABLE_LOOK) {
        let rec = title_record(heap_start, slot);
        let written = crate::vkdesc::kind_at(slot).is_some();
        let title = match rec {
            Some(r) if r.iter().any(|&b| b != 0) => {
                first.get_or_insert(r);
                if !written {
                    let w = |i: usize| {
                        u32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4]))
                    };
                    whys.push(format!(
                        "{slot} {} [{:#010x} {:#010x} {:#010x}]",
                        crate::vkdesc::unwritten_why(slot, &r),
                        w(0),
                        w(1),
                        w(2)
                    ));
                }
                'T'
            }
            Some(_) => '-',
            None => '?',
        };
        let mirror = if written { 'M' } else { '-' };
        let _ = write!(out, " {title}{mirror}");
    }
    if let Some(r) = first {
        let lo = u64::from_le_bytes(r[..8].try_into().unwrap_or([0; 8]));
        let hi = u64::from_le_bytes(r[8..16].try_into().unwrap_or([0; 8]));
        let _ = write!(out, " (first title record {lo:#018x} {hi:#018x})");
    }
    if !whys.is_empty() {
        let _ = write!(out, " unwritten: {}", whys.join("; "));
    }
    out
}

/// The view tables of `roots` (root slot, heap start, first slot).
pub(super) fn view_tables(roots: &[Root], heaps: &[usize; 2]) -> Vec<(u8, u64, u32)> {
    roots
        .iter()
        .enumerate()
        .filter_map(|(r, root)| match *root {
            Root::Table(handle) => {
                view_table(heaps, handle).map(|(start, base)| (r as u8, start, base))
            }
            _ => None,
        })
        .collect()
}

pub(super) fn tables_state(tables: &[(u8, u64, u32)]) -> String {
    tables
        .iter()
        .map(|&(r, start, base)| format!("\n      root {r} {}", table_state(start, base)))
        .collect()
}

/// The mirror's view in each written slot of `tables` (the first
/// [`TABLE_LOOK`] of each): the texture, its format and source, and the
/// draws, clears and copies that wrote it (`vkdesc::slot_text`).
fn tables_named(tables: &[(u8, u64, u32)]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for &(r, _, base) in tables {
        for slot in base..base.saturating_add(TABLE_LOOK) {
            if crate::vkdesc::kind_at(slot).is_some() {
                let (text, _, _) = crate::vkdesc::slot_text(slot);
                let _ = write!(out, "\n      root {r} {text}{}", title_values(slot));
            }
        }
    }
    out
}

/// Bytes of a buffer slot's title range shown by [`title_values`] (r1z2:
/// 512, the composite's whole constant buffer; was 64).
const VALUES_LOOK: usize = 512;

/// r1y (run 1152: at frame 1024 the composite's input, t1703, held the art
/// and its output was black; the composite reads t1703, a storage buffer and
/// a constant buffer): a buffer slot's title range and its first
/// [`VALUES_LOOK`] bytes as the title has them now, as f32 (empty for a slot
/// that names no title range).
fn title_values(slot: u32) -> String {
    let Some(b) = crate::backend::vk() else {
        return String::new();
    };
    let Some(r) = b.heap.title_of(slot) else {
        return String::new();
    };
    let n = (r.end.saturating_sub(r.start) as usize).min(VALUES_LOOK);
    let mut bytes = vec![0u8; n];
    if !b.engine.read_bytes(r.start, &mut bytes) {
        return format!(" title {:#x}..{:#x} (unreadable)", r.start, r.end);
    }
    let floats: Vec<String> = bytes
        .chunks_exact(4)
        .map(|w| format!("{}", f32::from_le_bytes(w.try_into().unwrap_or([0; 4]))))
        .collect();
    format!(
        " title {:#x}..{:#x} first {n} bytes as f32 [{}]",
        r.start,
        r.end,
        floats.join(" ")
    )
}

/// r1y: after a capture frame's GPU work, the watched calls of capture
/// frames once more (t2): their slots' views and the buffers' title values,
/// to set beside t0 (Draw) and t1 (the sync). r1z3 (run 1155: r1z2 took
/// "t1 said" for "its list ran", freed a snapshot its list had not yet
/// written, and the copy wrote freed memory: a device loss): a call is due
/// once an execution of its own recording was submitted ([`watched_ran`]),
/// and is read after that execution's epoch, each once; with its snapshots.
pub(crate) fn watched_at_present(frame: u64, _after: victory_vk::submit::GpuEpoch) {
    let Some(b) = active() else { return };
    let mut q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let due = |w: &Watched| crate::capture::wanted(w.frame) && w.ran.is_some() && !w.t2_said;
    if !q.iter().any(due) {
        return;
    }
    for w in q.iter_mut().filter(|w| due(w)) {
        let Some(ran) = w.ran else { continue };
        let passed = matches!(b.submit.handle().wait_epoch(ran, 10_000_000_000), Ok(true));
        w.t2_said = true;
        let head = w.text.lines().next().unwrap_or("");
        tracing::info!(
            "vk: a watched call's tables after its list ran (r1y t2, present of frame {frame}):\n{head}{}{}",
            tables_state(&w.tables),
            tables_named(&w.tables)
        );
        if passed {
            for v in &w.vsnaps {
                tracing::info!(
                    "vk: a watched draw's vertex buffer as the card had it after the draw (r1z3; call {}, slot {}): {}",
                    w.call,
                    v.slot,
                    words_text(&v.read())
                );
            }
        }
        if let Some(s) = w.snap.take() {
            let name = format!("frame-{}-after-call-{}", w.frame, w.call);
            if passed {
                say_snap(&s, &name);
            } else {
                tracing::warn!(
                    name,
                    "vk: a snapshot's copy did not pass in 10 s; left unread"
                );
            }
        }
    }
}

/// After an Execute's descriptor sync, the recordings `seqs` were submitted
/// at `epoch` (`execute`): their watched calls are looked at again (t1, once;
/// the first 16 said outside capture frames) and remember the epoch (r1z3:
/// their own list's execution, not the next Execute's).
pub(crate) fn watched_ran(seqs: &[u32], epoch: victory_vk::submit::GpuEpoch) {
    let mut q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if q.is_empty() {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    for w in q.iter_mut().filter(|w| seqs.contains(&w.seq)) {
        w.ran = Some(epoch);
        if w.t1.is_some() {
            continue;
        }
        // r1x (run 1150: the composite's slots were TM on colour and black
        // frames alike): what each written slot names after the sync.
        let state = tables_state(&w.tables) + &tables_named(&w.tables);
        if crate::capture::wanted(w.frame) || SAID.fetch_add(1, Relaxed) < 16 {
            let head = w.text.lines().next().unwrap_or("");
            tracing::info!(
                "vk: a watched call's tables after the Execute's sync (r1q t1):\n{head}{state}"
            );
        }
        w.t1 = Some(state);
    }
}

/// The fault note: each kept watched call with its tables at Draw (t0),
/// after the sync (t1) and now (the fault).
fn watched_note() -> String {
    let q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = format!(
        "victory-vk: the last {} calls of the watched shaders (VICTORY_VK_WATCH_SHADERS; up to {WATCHED_KEPT} each), oldest first; tables per slot: T title record, M mirror written:\n",
        q.len()
    );
    for w in q.iter() {
        s.push_str(&w.text);
        s.push_str("\n    t1 (after the Execute's sync):");
        s.push_str(w.t1.as_deref().unwrap_or(" (no Execute since)"));
        s.push_str("\n    at the fault:");
        s.push_str(&tables_state(&w.tables));
        s.push('\n');
    }
    s
}

/// Whether any of `hashes` is in `watch` (r1q: a draw is watched if any of
/// its stages is).
pub(super) fn watched_in(watch: &[String], hashes: &[&str]) -> bool {
    hashes
        .iter()
        .any(|h| watch.iter().any(|w| w.eq_ignore_ascii_case(h)))
}

/// `VICTORY_VK_WATCH_SHADERS`'s list: hashes, comma-separated, any case.
pub(super) fn watch_list(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// The listed hash a call's `hashes` match first (its ring's key).
pub(super) fn watch_key(watch: &[String], hashes: &[&str]) -> Option<String> {
    hashes
        .iter()
        .find_map(|h| watch.iter().find(|w| w.eq_ignore_ascii_case(h)).cloned())
}

/// Keeps `w`, dropping the oldest call of its key when that key already has
/// [`WATCHED_KEPT`]; other keys' calls stay.
pub(super) fn push_watched(q: &mut std::collections::VecDeque<Watched>, w: Watched) {
    if q.iter().filter(|o| o.key == w.key).count() >= WATCHED_KEPT
        && let Some(i) = q.iter().position(|o| o.key == w.key)
    {
        q.remove(i);
    }
    q.push_back(w);
}

pub(super) fn keep_watched(
    what: &str,
    shaders: &[Arc<crate::pipeline::Shader>],
    roots: &[Root],
    heaps: &[usize; 2],
    state: &str,
    snap: Option<Snap>,
    seq: u32,
    vsnaps: Vec<VSnap>,
) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    register_fault_note();
    let n = SEEN.fetch_add(1, Relaxed);
    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
    let key = watch_key(watch(), &hashes).unwrap_or_default();
    let tables = view_tables(roots, heaps);
    let text = format!(
        "  {what} {hashes:?} (call {n}, frame {}):{state}{}{}\n    t0 (at Draw):{}",
        crate::frame::current(),
        roots_text(roots),
        tables_text(roots, heaps, false, true),
        tables_state(&tables)
    );
    if crate::capture::wanted(crate::frame::current()) {
        tracing::info!("vk: a watched call in a capture frame (r1z2 t0):\n{text}");
    }
    if n < 8 {
        tracing::info!("vk: a watched shader's call (r1o):\n{text}");
    }
    let mut q = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    push_watched(
        &mut q,
        Watched {
            key,
            text,
            tables,
            t1: None,
            frame: crate::frame::current(),
            t2_said: false,
            call: n,
            snap,
            seq,
            ran: None,
            vsnaps,
        },
    );
}

/// The fault note (once): the watched shaders' calls, then the calls the
/// breadcrumbs name, then (vk-w24a) the descriptor graveyard's scan.
pub(crate) fn register_fault_note() {
    static NOTE: std::sync::Once = std::sync::Once::new();
    NOTE.call_once(|| {
        victory_vk::sync::set_fault_note(Box::new(|| {
            let mut s = String::new();
            if !WATCHED.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                s.push_str(&watched_note());
            }
            s.push_str(&crumb_calls_note());
            // vk-w24a: the descriptor graveyard's scan (VICTORY_VK_W24A_GRAVE=1).
            if victory_vk::desc::grave::on()
                && let Some(b) = crate::backend::vk_if_made()
            {
                s.push_str(&victory_vk::desc::grave::scan(&b.heap, &b.views));
            }
            s
        }));
    });
}
