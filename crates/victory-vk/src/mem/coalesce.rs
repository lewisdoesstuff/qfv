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
/// of a page when it repeats.
pub fn coalesce(binds: &[(u64, u32, u64)]) -> Vec<BindRun> {
    todo!("WP-15")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "WP-15: not built yet"]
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
                BindRun {
                    buffer_page: 10,
                    memory: 0,
                    memory_page: 100,
                    pages: 1
                },
                BindRun {
                    buffer_page: 11,
                    memory: 0,
                    memory_page: 200,
                    pages: 1
                },
                BindRun {
                    buffer_page: 12,
                    memory: 0,
                    memory_page: 102,
                    pages: 1
                },
                BindRun {
                    buffer_page: 13,
                    memory: 1,
                    memory_page: 103,
                    pages: 1
                },
            ]
        );
        let long: Vec<_> = (0..512).map(|i| (1000 + i, 2, 7000 + i)).collect();
        assert_eq!(
            coalesce(&long),
            vec![BindRun {
                buffer_page: 1000,
                memory: 2,
                memory_page: 7000,
                pages: 512
            }]
        );
    }
}
