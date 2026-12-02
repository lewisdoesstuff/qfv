//! Sparse bind coalescing (CPU only). Package: WP-15 (Haiku, t3-OK).

/// One page run to bind: `pages` sparse pages from `buffer_page` in the
/// pool's buffer to `memory_page` in backing block `memory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindRun {
    pub buffer_page: u64,
    pub memory: u32,
    pub memory_page: u64,
    pub pages: u64,
}

/// Coalesces single-page binds `(buffer_page, block, memory_page)` into runs
/// (adjacent in both the buffer and the same block), keeping the last bind
/// of a page when it repeats. The input may come in any order. The runs come
/// out sorted by `buffer_page`, never overlap, cover exactly the pages bound,
/// and are as long as possible (no two neighbouring runs could be joined).
/// No allocation beyond the input's size; O(n log n).
pub fn coalesce(binds: &[(u64, u32, u64)]) -> Vec<BindRun> {
    // A stable sort by page keeps equal pages in input order, so the last
    // bind of a page is the one left after the dedupe below.
    let mut sorted = binds.to_vec();
    sorted.sort_by_key(|b| b.0);

    let mut kept: Vec<(u64, u32, u64)> = Vec::with_capacity(sorted.len());
    for b in sorted {
        match kept.last_mut() {
            Some(top) if top.0 == b.0 => *top = b,
            _ => kept.push(b),
        }
    }

    // Pages are now unique and ascending, so a greedy join gives maximal runs.
    let mut runs: Vec<BindRun> = Vec::new();
    for (page, memory, at) in kept {
        if let Some(r) = runs.last_mut() {
            if r.buffer_page + r.pages == page
                && r.memory == memory
                && r.memory_page + r.pages == at
            {
                r.pages += 1;
                continue;
            }
        }
        runs.push(BindRun {
            buffer_page: page,
            memory,
            memory_page: at,
            pages: 1,
        });
    }
    runs
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn run(buffer_page: u64, memory: u32, memory_page: u64, pages: u64) -> BindRun {
        BindRun {
            buffer_page,
            memory,
            memory_page,
            pages,
        }
    }

    /// Checks `runs` against the last-bind-wins model of `binds`: same pages,
    /// same targets, sorted, disjoint, maximal.
    fn check(binds: &[(u64, u32, u64)], runs: &[BindRun]) {
        let mut model = BTreeMap::new();
        for &(page, block, at) in binds {
            model.insert(page, (block, at));
        }
        let mut got = BTreeMap::new();
        for r in runs {
            assert!(r.pages > 0, "empty run {r:?}");
            for i in 0..r.pages {
                let prev = got.insert(r.buffer_page + i, (r.memory, r.memory_page + i));
                assert!(prev.is_none(), "page {} in two runs", r.buffer_page + i);
            }
        }
        assert_eq!(got, model);
        for w in runs.windows(2) {
            let (a, b) = (w[0], w[1]);
            assert!(
                a.buffer_page + a.pages <= b.buffer_page,
                "not sorted: {a:?} {b:?}"
            );
            let joinable = a.buffer_page + a.pages == b.buffer_page
                && a.memory == b.memory
                && a.memory_page + a.pages == b.memory_page;
            assert!(!joinable, "not maximal: {a:?} {b:?}");
        }
    }

    #[test]
    fn vk_cpu_coalesce_joins_runs_and_keeps_the_last_bind() {
        let binds = [
            (10, 0, 100),
            (11, 0, 101),
            (12, 0, 102),
            (13, 1, 103),
            (11, 0, 200),
        ];
        assert_eq!(
            coalesce(&binds),
            vec![
                run(10, 0, 100, 1),
                run(11, 0, 200, 1),
                run(12, 0, 102, 1),
                run(13, 1, 103, 1),
            ]
        );
        let long: Vec<_> = (0..512).map(|i| (1000 + i, 2, 7000 + i)).collect();
        assert_eq!(coalesce(&long), vec![run(1000, 2, 7000, 512)]);
    }

    #[test]
    fn vk_cpu_coalesce_edge_cases() {
        assert_eq!(coalesce(&[]), vec![]);
        assert_eq!(coalesce(&[(5, 3, 9)]), vec![run(5, 3, 9, 1)]);
        // Unsorted input, one run.
        assert_eq!(
            coalesce(&[(3, 0, 13), (1, 0, 11), (2, 0, 12), (0, 0, 10)]),
            vec![run(0, 0, 10, 4)]
        );
        // Adjacent in the buffer, but another block: two runs.
        assert_eq!(
            coalesce(&[(0, 0, 10), (1, 1, 11)]),
            vec![run(0, 0, 10, 1), run(1, 1, 11, 1)]
        );
        // Adjacent in the buffer and block, but not in memory: two runs.
        assert_eq!(
            coalesce(&[(0, 0, 10), (1, 0, 12)]),
            vec![run(0, 0, 10, 1), run(1, 0, 12, 1)]
        );
        // Memory adjacent but descending: two runs.
        assert_eq!(
            coalesce(&[(0, 0, 11), (1, 0, 10)]),
            vec![run(0, 0, 11, 1), run(1, 0, 10, 1)]
        );
        // A gap in the buffer: two runs.
        assert_eq!(
            coalesce(&[(0, 0, 10), (2, 0, 12)]),
            vec![run(0, 0, 10, 1), run(2, 0, 12, 1)]
        );
        // A repeat that restores the run, and one that breaks it.
        assert_eq!(
            coalesce(&[(0, 0, 10), (1, 0, 99), (2, 0, 12), (1, 0, 11)]),
            vec![run(0, 0, 10, 3)]
        );
        assert_eq!(
            coalesce(&[(0, 0, 10), (1, 0, 11), (2, 0, 12), (1, 4, 11)]),
            vec![run(0, 0, 10, 1), run(1, 4, 11, 1), run(2, 0, 12, 1)]
        );
        // The last pages of the pool (128 GiB / 64 KiB).
        let top = (1u64 << 37) / 65536 - 2;
        assert_eq!(
            coalesce(&[(top + 1, 0, 8), (top, 0, 7)]),
            vec![run(top, 0, 7, 2)]
        );
    }

    #[test]
    fn vk_cpu_coalesce_matches_the_model_on_random_binds() {
        // xorshift64*: fixed seeds, no dependency.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for round in 0..200 {
            let n = (next() % 2000) as usize;
            let span = 1 + next() % 600;
            let blocks = 1 + (next() % 3) as u32;
            let mut binds = Vec::with_capacity(n);
            // Mostly runs (how sparse binds arrive), some noise and repeats.
            while binds.len() < n {
                let page = next() % span;
                let block = (next() % blocks as u64) as u32;
                let at = next() % 1000;
                let len = 1 + next() % 40;
                for i in 0..len {
                    binds.push((page + i, block, at + i));
                }
                if next() % 4 == 0 {
                    binds.push((next() % span, block, next() % 1000));
                }
            }
            let runs = coalesce(&binds);
            check(&binds, &runs);
            if round == 0 {
                assert!(!runs.is_empty());
            }
        }
    }
}
