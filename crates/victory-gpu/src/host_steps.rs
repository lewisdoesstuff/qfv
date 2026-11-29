//! A submission's steps found by an index (`VICTORY_STEP_INDEX`, fork
//! 84c5dc00), out of `host.rs` for its size.

use super::*;

/// Whether a submission's passes over its lists' steps find a step's copy
/// by an index instead of a search (`VICTORY_STEP_INDEX`; on by default since base30, `0` off;
/// `alt`: twenty seconds with, twenty without, in turn, each change said in
/// the log). The same copies, ranges and order come out
/// ([`declared_by_index`], [`stale_under_flights`]); what goes is a lock
/// and a search of a list per refresh step and a search of two lists per
/// range given to shaders.
pub(super) fn step_index() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: OnceLock<u8> = OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_STEP_INDEX").as_deref() {
        // On by default since base30 (`0` off).
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => 1,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a submission's steps find their copy by an index from now (VICTORY_STEP_INDEX=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, by a search as usual"
                    }
                );
            }
            on
        }
    }
}

/// The ranges (from, to) given to shaders, as `given` names them in order,
/// per copy: the copies in the order they first come, each range once, in
/// the order it first comes. What the search per step gives
/// ([`declared_writes`], `Host::card_before`), found by an index.
pub(super) fn declared_by_index<'a>(
    given: impl Iterator<Item = (&'a std::sync::Arc<crate::shadow::Shadow>, (usize, usize))>,
) -> Vec<Declared> {
    grouped(given.map(|(shadow, range)| (std::sync::Arc::as_ptr(shadow) as usize, shadow, range)))
        .into_iter()
        .map(|(shadow, ranges)| (shadow.clone(), ranges))
        .collect()
}

/// `given` (a key, what the key stands for, a range) as one entry per key,
/// in the order the keys first come, each with its ranges, every range
/// once, in the order it first comes ([`declared_by_index`]).
pub(super) fn grouped<T>(
    given: impl Iterator<Item = (usize, T, (usize, usize))>,
) -> Vec<(T, Vec<(usize, usize)>)> {
    let mut out: Vec<(T, Vec<(usize, usize)>)> = Vec::new();
    let mut place: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut seen: std::collections::HashSet<(usize, usize, usize)> =
        std::collections::HashSet::new();
    for (key, of, range) in given {
        if !seen.insert((key, range.0, range.1)) {
            continue;
        }
        let at = *place.entry(key).or_insert_with(|| {
            out.push((of, Vec::new()));
            out.len() - 1
        });
        out[at].1.push(range);
    }
    out
}

#[cfg(test)]
mod grouped_tests {
    /// What the search per step gives (`declared_writes` without the
    /// switch), for keys that stand for themselves.
    fn searched(given: &[(usize, (usize, usize))]) -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut back: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for &(key, range) in given {
            match back.iter_mut().find(|(k, _)| *k == key) {
                Some((_, ranges)) => {
                    if !ranges.contains(&range) {
                        ranges.push(range);
                    }
                }
                None => back.push((key, vec![range])),
            }
        }
        back
    }

    /// The index gives what the search gives: the same keys in the same
    /// order, each with the same ranges in the same order, whatever comes
    /// twice and however the keys take turns.
    #[test]
    fn the_index_gives_what_the_search_gives() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |below: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        assert!(super::grouped(std::iter::empty::<(usize, usize, (usize, usize))>()).is_empty());
        for (keys, ranges, steps) in [(1, 1, 5), (3, 4, 200), (40, 6, 3000), (500, 50, 3000)] {
            for _ in 0..20 {
                let given: Vec<(usize, (usize, usize))> = (0..steps)
                    .map(|_| {
                        let from = next(ranges) * 64;
                        (0x1000 + next(keys) * 8, (from, from + 16 + next(2) * 16))
                    })
                    .collect();
                let by_index = super::grouped(given.iter().map(|&(key, range)| (key, key, range)));
                assert_eq!(
                    by_index,
                    searched(&given),
                    "{keys} keys, {ranges} ranges, {steps} steps"
                );
            }
        }
    }
}

/// The ranges of `runs`' steps that give memory to shaders, with the copy
/// each is of; `carded`: only those of copies in the card's memory.
pub(super) fn given_to_shaders<'a>(
    runs: &'a [&'a HostList],
    carded: bool,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> {
    let mut given = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step
                && (!carded || shadow.carded() || shadow.is_table())
            {
                given.push((shadow.clone(), (*address, *address + *len)));
            }
        }
    }
    given
}
