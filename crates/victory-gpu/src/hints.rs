//! Diagnostics: the hint census (main, user direction 11-28; `inplace/R1.md`).
//! The title declares, per allocation, how it means to use the memory: the
//! console's protection bits (CPU access, caching, the GPU's access) and
//! the allocation's type, and `XMemAlloc`'s attributes. xmem keeps only
//! what the PC's memory takes. This records them all, as asked, grouped by
//! their bit pattern, beside what the memory then does here: pages noted
//! written (the title's and the kernel's writes, ours), shader writes
//! declared into it, what our copies of it refresh by class, and what those
//! copies cost. Which bits go with shader writes says what they mean (by
//! observation only).
//!
//! The patterns are kept in order of first sight (at most 254). Each 64 KiB
//! page of the title-VA table's span (2^37 bytes) knows its pattern.
//! Memory above the span is counted in bytes only. Nothing here changes
//! what is done.

#[cfg(feature = "diagnostics")]
mod on {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

    use crate::watch::PAGE;

    const PAGES: usize = (crate::c4table::SPAN as usize) / PAGE;
    static GROUP: [AtomicU8; PAGES] = [const { AtomicU8::new(0) }; PAGES];

    /// A bit pattern: where it came from (0 a reservation, 1 `XMemAlloc`),
    /// the protection asked and the kind (or the attributes), how many
    /// allocations, bytes reserved (allocated), bytes committed into them.
    struct Pattern {
        /// The lowest and highest title address its calls named.
        low: u64,
        high: u64,
        source: u8,
        protect: u32,
        kind: u64,
        count: u64,
        reserved: u64,
        committed: u64,
    }
    static PATTERNS: Mutex<Vec<Pattern>> = Mutex::new(Vec::new());

    pub(super) const MARKED: usize = 0;
    pub(super) const DECLARED: usize = 1;
    pub(super) const COST_NS: usize = 2;
    /// Refreshed bytes by class (`crate::shadow::CLASS_NAMES`): 3..7.
    pub(super) const REFRESHED: usize = 3;
    const M: usize = 7;
    static C: [[AtomicU64; M]; 256] = [const { [const { AtomicU64::new(0) }; M] }; 256];

    fn id(source: u8, protect: u32, kind: u64, bytes: u64) -> u8 {
        id_at(source, protect, kind, bytes, 0)
    }

    fn id_at(source: u8, protect: u32, kind: u64, bytes: u64, addr: u64) -> u8 {
        let mut p = PATTERNS.lock().unwrap_or_else(|e| e.into_inner());
        let at = match p
            .iter()
            .position(|x| x.source == source && x.protect == protect && x.kind == kind)
        {
            Some(i) => i,
            None if p.len() < 254 => {
                p.push(Pattern {
                    low: u64::MAX,
                    high: 0,
                    source,
                    protect,
                    kind,
                    count: 0,
                    reserved: 0,
                    committed: 0,
                });
                p.len() - 1
            }
            // Full: the last pattern takes the rest.
            None => p.len() - 1,
        };
        p[at].count += 1;
        p[at].reserved += bytes;
        if addr != 0 {
            p[at].low = p[at].low.min(addr);
            p[at].high = p[at].high.max(addr.saturating_add(bytes));
        }
        if source != 1 && kind & 0x1000 != 0 {
            p[at].committed += bytes;
        }
        (at + 1) as u8
    }

    fn set(at: usize, len: usize, id: u8) {
        let (first, last) = (at / PAGE, (at + len).div_ceil(PAGE).min(PAGES));
        for page in first..last {
            GROUP[page].store(id, Relaxed);
        }
    }

    pub(super) fn of(address: usize) -> usize {
        GROUP
            .get(address / PAGE)
            .map_or(0, |g| g.load(Relaxed) as usize)
    }

    pub(super) fn reserved(at: usize, len: usize, protect: u32, kind: u32) {
        let g = id_at(0, protect, u64::from(kind), len as u64, at as u64);
        set(at, len, g);
    }

    /// A call into a reservation (`base` given: a commit, or a part of a
    /// placeholder split off): its pages take its bits.
    pub(super) fn within(at: usize, len: usize, protect: u32, kind: u32) {
        let g = id_at(2, protect, u64::from(kind), len as u64, at as u64);
        set(at, len, g);
    }

    /// Physical pages allocated with `flags` (counted; where they are
    /// mapped is not followed).
    pub(super) fn physical(bytes: usize, flags: u64) {
        id(3, 0, flags, bytes as u64);
    }

    pub(super) fn allocated(at: usize, len: usize, attributes: u64) {
        let g = id_at(1, 0, attributes, len as u64, at as u64);
        // Small blocks share pages: a page takes the last one's pattern.
        if at != 0 && at < crate::c4table::SPAN as usize {
            set(at, len, g);
        }
    }

    pub(super) fn committed(at: usize, len: usize) {
        let g = of(at);
        if g > 0 {
            let mut p = PATTERNS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(x) = p.get_mut(g - 1) {
                x.committed += len as u64;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn count(g: usize, what: usize) -> u64 {
        C[g][what].load(Relaxed)
    }

    pub(super) fn add(address: usize, what: usize, n: u64) {
        C[of(address)][what].fetch_add(n, Relaxed);
    }

    /// `len` bytes from `address`, each 64 KiB page's share to its own
    /// pattern (not all to the start's: main 11-28, the 0x8404 split's
    /// 350 MB/f of shader writes in 27 MB).
    pub(super) fn add_range(address: usize, len: usize, what: usize) {
        let end = address.saturating_add(len);
        let mut at = address;
        while at < end {
            if at / PAGE >= PAGES {
                C[0][what].fetch_add((end - at) as u64, Relaxed);
                return;
            }
            let next = ((at / PAGE + 1) * PAGE).min(end);
            // Pages of one pattern in a row, one add.
            let g = of(at);
            let mut to = next;
            while to < end && of(to) == g {
                to = ((to / PAGE + 1) * PAGE).min(end);
            }
            C[g][what].fetch_add((to - at) as u64, Relaxed);
            at = to;
        }
    }

    /// The class the bits declare (decoded from the platform's public
    /// documentation of the protection and memory type values; checked
    /// against the writes counted beside it).
    fn decode(source: u8, protect: u32, kind: u64) -> String {
        if source == 3 {
            return "physical pages' flags".to_string();
        }
        if source == 1 {
            let t = (kind >> 29) & 0xf;
            let name = match t {
                0 => "heap, not GPU-visible",
                1 => "GPU write-combined",
                2 => "GPU read-only, write-combined",
                3 => "GPU cacheable, coherent",
                4 => "GPU read-only, CPU-cached",
                5 => "command buffer, write-combined",
                6 => "command buffer, cacheable",
                7..=9 => "physical",
                0xA => "GPU uncached",
                0xB => "shader code, GPU read-only",
                0xC => "GPU-executable, write-combined",
                _ => "memory type unknown",
            };
            return format!("memtype {t:#x}, {name}");
        }
        let mut s = match protect & 0x1f800 {
            0 => "no GPU bits",
            0x800 => "GPU no access",
            0x1000 => "GPU read-only",
            0x2000 => "GPU read-write",
            0x4000 => "GPU execute",
            0x8000 => "GPU execute-read",
            0x10000 => "GPU execute-read-write",
            _ => "GPU bits mixed",
        }
        .to_string();
        if protect & 0x20000 != 0 {
            s += ", coherent";
        }
        if protect & 0x40000 != 0 {
            s += ", GPU uncached";
        }
        if protect & 0x400 != 0 {
            s += ", CPU write-combined";
        }
        s
    }

    pub(super) fn line(frames: f64) {
        let p = PATTERNS.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(usize, String, u64)> = Vec::new();
        for g in 0..=p.len() {
            let c: Vec<u64> = (0..M).map(|i| C[g][i].swap(0, Relaxed)).collect();
            let (name, reserved) = match g {
                0 => (
                    "no hint known (not a reservation or XMemAlloc of ours, or above 2^37)"
                        .to_string(),
                    0,
                ),
                _ => {
                    let x = &p[g - 1];
                    (
                        format!(
                            "{} ({}) protect {:#x} {} {:#x}: {} allocations, {} MB reserved, {} MB committed, at {:#x}..{:#x}",
                            match x.source {
                                0 => "reservation",
                                1 => "XMemAlloc",
                                2 => "commit or split in a reservation",
                                _ => "physical pages",
                            },
                            decode(x.source, x.protect, x.kind),
                            x.protect,
                            match x.source {
                                0 | 2 => "kind",
                                1 => "attributes",
                                _ => "flags",
                            },
                            x.kind,
                            x.count,
                            x.reserved >> 20,
                            x.committed >> 20,
                            if x.low == u64::MAX { 0 } else { x.low },
                            x.high,
                        ),
                        x.reserved,
                    )
                }
            };
            if c.iter().all(|&v| v == 0) && reserved == 0 {
                continue;
            }
            let mb = |v: u64| v as f64 / frames / 1048576.0;
            rows.push((
                g,
                format!(
                    "[{g}] {name}; per frame: {:.0} pages noted written, {:.2} MB shader writes declared, refreshed MB R1 {:.2} / table shader-written {:.2} / window {:.2} / outside {:.2}, copies' cost {:.2} ms",
                    c[MARKED] as f64 / frames,
                    mb(c[DECLARED]),
                    mb(c[REFRESHED]),
                    mb(c[REFRESHED + 1]),
                    mb(c[REFRESHED + 2]),
                    mb(c[REFRESHED + 3]),
                    c[COST_NS] as f64 / frames / 1e6,
                ),
                reserved,
            ));
        }
        rows.sort_by(|a, b| b.2.cmp(&a.2));
        tracing::info!(
            "hint census ({} patterns; diagnostics): {}",
            p.len(),
            rows.into_iter()
                .map(|r| r.1)
                .collect::<Vec<_>>()
                .join(" | ")
        );
    }
}

/// The title's `XMemAlloc` gave `at` for `len` bytes with `attributes`
/// (victory-hle's xmem). Diagnostics only.
pub fn title_memory_alloc_hint(at: usize, len: usize, attributes: u64) {
    #[cfg(feature = "diagnostics")]
    on::allocated(at, len, attributes);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len, attributes);
}

/// victory-hle's xmem: a call into a reservation (`base` given) with what
/// was asked. Diagnostics only.
pub fn title_memory_within_hint(at: usize, len: usize, protect: u32, kind: u32) {
    // The protection of a part split off a reservation (step 3's GPU-bits
    // rule, `crate::writeback`), in every build.
    #[cfg(windows)]
    crate::writeback::reserved(at, len, protect);
    #[cfg(feature = "diagnostics")]
    on::within(at, len, protect, kind);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len, protect, kind);
}

/// victory-hle's xmem: physical pages allocated with `flags`.
/// Diagnostics only.
pub fn title_memory_physical_hint(bytes: usize, flags: u64) {
    #[cfg(feature = "diagnostics")]
    on::physical(bytes, flags);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (bytes, flags);
}

/// `watch::title_memory_reserved`: a reservation and what was asked.
pub(crate) fn reserved(at: usize, len: usize, protect: u32, kind: u32) {
    #[cfg(feature = "diagnostics")]
    on::reserved(at, len, protect, kind);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len, protect, kind);
}

/// `watch::title_memory_committed`.
pub(crate) fn committed(at: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    on::committed(at, len);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len);
}

/// A page noted written (`watch::note`, `watch::unclean`).
pub(crate) fn marked(page: usize) {
    #[cfg(feature = "diagnostics")]
    on::add(page * crate::watch::PAGE, on::MARKED, 1);
    #[cfg(not(feature = "diagnostics"))]
    let _ = page;
}

/// Shaders declared to write `len` bytes at `address`.
pub(crate) fn declared(address: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    on::add_range(address, len, on::DECLARED);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (address, len);
}

/// A refresh of `len` bytes at `address` by a copy of class `class`.
#[cfg(feature = "diagnostics")]
pub(crate) fn refreshed(address: usize, len: usize, class: usize) {
    on::add_range(address, len, on::REFRESHED + class.min(3));
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::on;
    use crate::watch::PAGE;
    use std::sync::atomic::Ordering::Relaxed;

    /// A range over two patterns gives each its own pages' bytes, not all
    /// to the pattern its start lies in.
    #[test]
    fn a_range_is_shared_by_the_patterns_of_its_pages() {
        // Patterns of their own (bits no title asks for), at 100 GiB.
        let at = 100usize << 30;
        on::reserved(at, 2 * PAGE, 0x7777_0001, 0x1);
        on::reserved(at + 2 * PAGE, 6 * PAGE, 0x7777_0002, 0x1);
        let (a, b) = (on::of(at), on::of(at + 2 * PAGE));
        assert_ne!(a, b);
        let before = (on::count(a, on::DECLARED), on::count(b, on::DECLARED));
        on::add_range(at + PAGE / 2, 3 * PAGE, on::DECLARED);
        assert_eq!(
            on::count(a, on::DECLARED) - before.0,
            (PAGE + PAGE / 2) as u64
        );
        assert_eq!(
            on::count(b, on::DECLARED) - before.1,
            (PAGE + PAGE / 2) as u64
        );
        let _ = Relaxed;
    }
}

/// `ns` of a copy's work, the copy starting at `address`.
#[cfg(feature = "diagnostics")]
pub(crate) fn cost(address: usize, ns: u64) {
    on::add(address, on::COST_NS, ns);
}

/// The frame line.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    if frames > 0.0 {
        on::line(frames);
    }
}
