//! The last calls of every recording, named by the breadcrumbs of a lost
//! device: their roots, tables and any word near the fault address, in words.

use super::*;

/// r1t (runs 1139-1141: each loss came in a shader the watch list did not
/// name yet): with breadcrumbs on, every draw and dispatch keeps its roots
/// here under a context id the breadcrumbs carry, and the fault report
/// shows the tables of the calls the breadcrumbs name, whatever their shader.
struct CallCtx {
    pub(super) what: &'static str,
    pub(super) hashes: Vec<String>,
    pub(super) roots: Vec<Root>,
    pub(super) heaps: [usize; 2],
    pub(super) frame: u64,
}

/// Calls kept (the breadcrumbs keep as many tags).
const CALLS_KEPT: usize = 1 << 16;

static CALLS: std::sync::Mutex<std::collections::VecDeque<(u64, CallCtx)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Bytes of a root view's memory the fault note reads to look for the fault
/// addresses (main 12-03: a pointer embedded in data).
const VIEW_LOOK: usize = 4096;

/// How near a value must be to a fault range to be named (either side).
const NEAR: u64 = 16 << 20;

/// Keeps the call's roots for a fault report and gives the recorder its id
/// (breadcrumbs on only).
pub(super) fn keep_call(
    rec: &mut Recorder,
    what: &'static str,
    shaders: &[Arc<crate::pipeline::Shader>],
    roots: &[Root],
    heaps: &[usize; 2],
) {
    if !rec.crumbs_on() {
        return;
    }
    static NEXT: AtomicU64 = AtomicU64::new(1);
    register_fault_note();
    let id = NEXT.fetch_add(1, Relaxed);
    let ctx = CallCtx {
        what,
        hashes: shaders.iter().map(|s| s.hash.clone()).collect(),
        roots: roots.to_vec(),
        heaps: *heaps,
        frame: crate::frame::current(),
    };
    {
        let mut q = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() == CALLS_KEPT {
            q.pop_front();
        }
        q.push_back((id, ctx));
    }
    rec.set_call_ctx(id);
}

/// The values among `bytes` (8-byte aligned words, little-endian) within
/// [`NEAR`] of any of `ranges`: (byte offset, value).
pub(super) fn near_fault(bytes: &[u8], ranges: &[(i32, u64, u64)]) -> Vec<(usize, u64)> {
    bytes
        .chunks_exact(8)
        .enumerate()
        .filter_map(|(i, w)| {
            let v = u64::from_le_bytes(w.try_into().ok()?);
            ranges
                .iter()
                .any(|&(_, lo, hi)| {
                    v != 0 && v >= lo.saturating_sub(NEAR) && v < hi.saturating_add(NEAR)
                })
                .then_some((i * 8, v))
        })
        .collect()
}

/// A root view's first bytes (title memory) and any word near a fault range.
fn view_bytes_text(address: u64, ranges: &[(i32, u64, u64)]) -> String {
    let Some(b) = crate::backend::vk() else {
        return String::new();
    };
    let mut bytes = vec![0u8; VIEW_LOOK];
    if !b.engine.read_bytes(address, &mut bytes) {
        return format!("\n      (its {VIEW_LOOK} bytes at title {address:#x} are unreadable)");
    }
    let head: Vec<String> = bytes
        .chunks_exact(8)
        .take(8)
        .map(|w| {
            format!(
                "{:#018x}",
                u64::from_le_bytes(w.try_into().unwrap_or([0; 8]))
            )
        })
        .collect();
    let near = near_fault(&bytes, ranges);
    let near_text = if near.is_empty() {
        format!("none in its first {VIEW_LOOK} bytes")
    } else {
        near.iter()
            .take(16)
            .map(|(o, v)| format!("+{o:#x}: {v:#x}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "\n      first 64 bytes: {}\n      words near a fault address: {near_text}",
        head.join(" ")
    )
}

/// The fault note's calls the breadcrumbs name: each one's roots (with its
/// root views' first bytes), its tables with raw slot bytes, and the title
/// records against the mirror now.
pub(super) fn crumb_calls_note() -> String {
    use std::fmt::Write;
    let Some(found) = victory_vk::sync::fault_found() else {
        return String::new();
    };
    let mut out = String::from(
        "victory-vk: the calls the breadcrumbs name (r1t; roots, tables with raw slot bytes, title records now):\n",
    );
    let mut said = std::collections::HashSet::new();
    for &(queue, stage, marker) in &found.markers {
        let (list, seg, call) = victory_vk::sync::crumb_parts(marker);
        let Some(ctx) = victory_vk::sync::crumb_call(marker) else {
            let _ = writeln!(
                out,
                "  {queue} {stage:?} list {list} segment {seg} call {call}: no call context"
            );
            continue;
        };
        if !said.insert(ctx) {
            let _ = writeln!(
                out,
                "  {queue} {stage:?} list {list} segment {seg} call {call}: as above"
            );
            continue;
        }
        let kept = {
            let q = CALLS.lock().unwrap_or_else(|e| e.into_inner());
            q.iter()
                .rev()
                .find(|e| e.0 == ctx)
                .map(|(_, c)| (c.what, c.hashes.clone(), c.roots.clone(), c.heaps, c.frame))
        };
        let Some((what, hashes, roots, heaps, frame)) = kept else {
            let _ = writeln!(
                out,
                "  {queue} {stage:?} list {list} segment {seg} call {call}: its context is gone"
            );
            continue;
        };
        let _ = write!(
            out,
            "  {queue} {stage:?} list {list} segment {seg} call {call}: {what} {hashes:?} (frame {frame}):{}",
            roots_text(&roots)
        );
        for (r, root) in roots.iter().enumerate() {
            if let Root::View(address) = *root
                && address != 0
            {
                let _ = write!(
                    out,
                    "\n    root {r} view's memory:{}",
                    view_bytes_text(address, &found.ranges)
                );
            }
        }
        out.push_str(&tables_text(&roots, &heaps, false, true));
        let _ = writeln!(
            out,
            "\n    title records now:{}",
            tables_state(&view_tables(&roots, &heaps))
        );
    }
    out
}

/// r1p: the root array's views and constants in words: a root view's title
/// address, its home's class and the card address it resolves to.
pub(super) fn roots_text(roots: &[Root]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let b = crate::backend::vk();
    for (r, root) in roots.iter().enumerate() {
        match *root {
            Root::View(address) => {
                let (class, card) = match b {
                    Some(b) => {
                        let mut snap = b.addr();
                        let card = b.resolve(&mut snap, address, None).map_or_else(
                            |m| format!("miss {m:?}"),
                            |r| format!("card {:#x} room {:#x}", r.address, r.room),
                        );
                        (format!("{:?}", b.engine.home_class(address)), card)
                    }
                    None => (String::new(), String::new()),
                };
                let _ = write!(
                    out,
                    "\n    root {r} view at title {address:#x} ({class}) -> {card}"
                );
            }
            Root::Table(_) => {}
            ref other => {
                let _ = write!(out, "\n    root {r} {other:?}");
            }
        }
    }
    out
}

/// The text of `roots`' descriptor tables (the first 6, 8 slots each), then
/// the other live textures at the same source addresses; `small` notes the
/// small textures for the capture's read-back; `raw` adds each slot's 16
/// descriptor bytes as the card reads them (r1p: run 1133's read at
/// 0x6d675000 lay 1.2 GiB from any object, a garbage descriptor's look).
pub(super) fn tables_text(roots: &[Root], heaps: &[usize; 2], small: bool, raw: bool) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let mut sources = Vec::new();
    for (r, root) in roots.iter().enumerate() {
        let Root::Table(handle) = *root else {
            continue;
        };
        let Some(base) = heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .filter(|h| !h.samplers())
            .find_map(|h| h.index(handle))
        else {
            continue;
        };
        let _ = write!(out, "\n    root {r} table at slot {base}:");
        for slot in base..base.saturating_add(8) {
            let (text, at, t) = crate::vkdesc::slot_text(slot);
            let _ = write!(out, "\n      {text}");
            if raw && let Some(bytes) = crate::backend::vk().and_then(|b| b.heap.slot_bytes(slot)) {
                let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0; 8]));
                let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap_or([0; 8]));
                let _ = write!(out, " [bytes {lo:#018x} {hi:#018x}]");
                // r1v: binding 1, when it holds more than the texel null.
                if let Some(b) = crate::backend::vk()
                    && let Some(tb) = b.heap.texel_slot_bytes(slot)
                    && tb != [0; 16]
                {
                    let lo = u64::from_le_bytes(tb[..8].try_into().unwrap_or([0; 8]));
                    let hi = u64::from_le_bytes(tb[8..].try_into().unwrap_or([0; 8]));
                    let _ = write!(out, " [texel {lo:#018x} {hi:#018x}]");
                }
            }
            if small && let Some(t) = t {
                flip::note_small(&t);
            }
            if at != 0 && !sources.contains(&at) {
                sources.push(at);
            }
        }
        if out.matches("root ").count() >= 6 {
            break;
        }
    }
    for at in sources {
        let same = crate::vk_tex::global().at_source(at);
        if same.len() > 1 {
            let _ = write!(out, "\n    {} textures at {at:#x}:", same.len());
            for t in same {
                let _ = write!(out, "\n      {}", crate::vkdesc::texture_text(&t));
            }
        }
    }
    out
}

/// The r1l picture log (vk-mem 12-03, the green movie): on a capture frame,
/// a draw into the presented texture or a dispatch says its shaders and, per
/// descriptor table of its root array (the first 6), the first 8 view-heap
/// slots: the texture each names (format, size, source and its class, the
/// draws, clears and copies into it), then the other live textures at the
/// same source address (one allocation seen in several formats is several
/// images under vk).
pub(super) fn say_tables(
    what: &str,
    targets: &[u64],
    shaders: &[Arc<crate::pipeline::Shader>],
    roots: &[Root],
    heaps: &[usize; 2],
) {
    // r1p: the root views and each slot's raw descriptor bytes too.
    let out = roots_text(roots) + &tables_text(roots, heaps, true, true);
    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
    tracing::info!(
        frame = crate::frame::current(),
        targets = ?targets,
        shaders = ?hashes,
        "vk: {what} tables (r1l):{out}"
    );
}
