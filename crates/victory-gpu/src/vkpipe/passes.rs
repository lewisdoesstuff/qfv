//! Passes over a stage's SPIR-V once it is translated.

use super::*;

/// Mesh programs translated since the start, those the placement changed,
/// their stores placed and left.
static MESH_HOIST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A mesh stage's SPIR-V with its output stores placed early (as it was when
/// nothing could move). Logged for the first one and every 50th.
pub(super) fn mesh_hoist(words: Vec<u32>) -> Vec<u32> {
    let t = times::Began::now();
    let placed = victory_vk::shader::mesh_hoist::place(&words);
    times::note(Work::Rewrite, t, &"mesh", words.len(), String::new);
    let n = MESH_HOIST[0].fetch_add(1, Ordering::Relaxed) + 1;
    let out = match placed {
        Some((out, s)) => {
            MESH_HOIST[1].fetch_add(1, Ordering::Relaxed);
            MESH_HOIST[2].fetch_add(u64::from(s.stores), Ordering::Relaxed);
            MESH_HOIST[3].fetch_add(u64::from(s.kept), Ordering::Relaxed);
            out
        }
        None => words,
    };
    if n == 1 || n.is_multiple_of(50) {
        tracing::info!(
            programs = n,
            changed = MESH_HOIST[1].load(Ordering::Relaxed),
            stores_placed = MESH_HOIST[2].load(Ordering::Relaxed),
            stores_left = MESH_HOIST[3].load(Ordering::Relaxed),
            last_us = t.elapsed().as_micros() as u64,
            "vk mesh hoist (VICTORY_SHADER_MESH_HOIST=0 off): mesh output stores placed where their values are made"
        );
    }
    out
}

/// Stages the guard-tree pass looked at (past its gate), those it changed,
/// their bool tree nodes before and after, the pass runs made (not read
/// from the cache) and their microseconds.
static GUARD: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `s` with its guard trees simplified (`victory_vk::shader::guard_simplify`)
/// and the key it goes by when the pass changed it, else `s` itself and
/// `None`. A stage the gate lets in is looked up under `salted()`: the
/// cache keeps its rewrite there, or an entry with no words when the pass
/// left it as it was, so the pass runs once per stage. Logged for the first
/// run and every 50th.
pub(super) fn guard_simplify(
    b: &Backend,
    s: Spirv,
    salted: impl FnOnce() -> Key,
) -> (Spirv, Option<[u8; 32]>) {
    use victory_vk::shader::guard_simplify as gs;
    if !gs::gated(&s.words) {
        return (s, None);
    }
    GUARD[0].fetch_add(1, Ordering::Relaxed);
    let key = salted();
    if let Some(hit) = b.cache.get(&key) {
        if hit.words.is_empty() {
            return (s, None);
        }
        GUARD[1].fetch_add(1, Ordering::Relaxed);
        return (hit, Some(key.0));
    }
    let t = times::Began::now();
    let made = gs::simplify(&s.words);
    times::note(Work::Rewrite, t, &"guards", s.words.len(), String::new);
    let us = t.elapsed().as_micros() as u64;
    let n = GUARD[4].fetch_add(1, Ordering::Relaxed) + 1;
    GUARD[5].fetch_add(us, Ordering::Relaxed);
    let (out, stored, key_out) = match made {
        Some((words, st)) => {
            GUARD[1].fetch_add(1, Ordering::Relaxed);
            GUARD[2].fetch_add(u64::from(st.nodes_before), Ordering::Relaxed);
            GUARD[3].fetch_add(u64::from(st.nodes_after), Ordering::Relaxed);
            let out = Spirv {
                words,
                wave_size: s.wave_size,
            };
            (out, None, Some(key.0))
        }
        None => {
            let mark = Spirv {
                words: Vec::new(),
                wave_size: s.wave_size,
            };
            (s, Some(mark), None)
        }
    };
    if let Err(e) = b.cache.put(&key, stored.as_ref().unwrap_or(&out)) {
        tracing::debug!(error = %e, "vk: guard-simplified translation not cached");
    }
    if n == 1 || n.is_multiple_of(50) {
        tracing::info!(
            runs = n,
            gated = GUARD[0].load(Ordering::Relaxed),
            changed = GUARD[1].load(Ordering::Relaxed),
            nodes_before = GUARD[2].load(Ordering::Relaxed),
            nodes_after = GUARD[3].load(Ordering::Relaxed),
            total_us = GUARD[5].load(Ordering::Relaxed),
            last_us = us,
            "vk guard simplify (VICTORY_SHADER_GUARD_SIMPLIFY=0 off): bool guard trees rewritten smaller"
        );
    }
    (out, key_out)
}
