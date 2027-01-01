use super::*;

// ---- the sites -------------------------------------------------------------

#[test]
fn the_sites_match_expected_bounds_and_digests() {
    // `.pdata` bounds: thunk (16) + body.
    assert_eq!(SITES[0].len, 0x4d9_f1f0 - 0x4d9_efc0);
    assert_eq!(SITES[1].len, 0x4ee_cb15 - 0x4ee_c8d0);
    for s in &SITES {
        assert_eq!(s.body - s.thunk, 16);
        assert_eq!(s.blake3.len(), 64);
        assert!(s.blake3.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(!s.calls.is_empty());
    }
}

#[test]
fn subpage_chunk_masks_cover_exact_512b_ranges_and_drain() {
    let base = 0x10_0000usize;
    assert_eq!(chunk_mask_for_range(base, base, base + 32), 0x01);
    assert_eq!(chunk_mask_for_range(base, base + 512, base + 544), 0x02);
    assert_eq!(
        chunk_mask_for_range(base, base + 4096 - 32, base + 4096),
        0x80
    );
    // Straddling chunks 1 and 2.
    assert_eq!(chunk_mask_for_range(base, base + 1020, base + 1028), 0x06);
    // Full page.
    assert_eq!(chunk_mask_for_range(base, base, base + 4096), 0xFF);
    // Out of page.
    assert_eq!(chunk_mask_for_range(base, base + 4096, base + 4128), 0x00);

    let r = Region::new(base, 4 * PAGE);
    // Mark a single 32-byte slot in chunk 3 of page 2.
    assert!(r.mark_range(base + 2 * PAGE + 3 * 512, 32));
    let mut got = Vec::new();
    r.take_with_subpages(base, base + 4 * PAGE, |p, sm| got.push((p, sm)));
    assert_eq!(got, vec![(2, 1u8 << 3)]);

    // Second drain is empty.
    let mut got2 = Vec::new();
    r.take_with_subpages(base, base + 4 * PAGE, |p, sm| got2.push((p, sm)));
    assert!(got2.is_empty());

    // Table span tracks exact per-page chunk masks.
    let entry_slot_0 = 0u32; // offset 0 -> chunk 0 of page 0
    let entry_slot_32 = (32u32 * 32) << 11; // offset 1024 -> chunk 2 of page 0
    let mut entries = Vec::new();
    entries.extend_from_slice(&entry_slot_0.to_le_bytes());
    entries.extend_from_slice(&entry_slot_32.to_le_bytes());
    let span = table_span(base, &entries);
    assert_eq!(span.pages, 1);
    assert_eq!(span.chunks[0], 0b0000_0101);
}

/// Synthetic image holding two dummy sites with `PROLOGUE` and valid `call`
/// instructions, plus their matching `Site` descriptors.
fn fake_sites_and_image() -> (Vec<Site>, Vec<u8>) {
    let mut img = vec![0u8; 0x2000];
    let b1 = 0x400usize;
    let b2 = 0x800usize;
    img[b1 + 16..b1 + 32].copy_from_slice(&PROLOGUE);
    img[b2 + 16..b2 + 32].copy_from_slice(&PROLOGUE);
    img[b1 + 0x40] = 0xAA;
    img[b2 + 0x40] = 0x55;
    let c1a = 0x100usize;
    let c1b = 0x120usize;
    let c2 = 0x200usize;
    for (c, target) in [(c1a, b1), (c1b, b1), (c2, b2)] {
        img[c] = 0xE8;
        let rel = target as i64 - (c as i64 + 5);
        img[c + 1..c + 5].copy_from_slice(&(rel as i32).to_le_bytes());
    }
    let h1: &'static str = Box::leak(
        blake3::hash(&img[b1..b1 + 0x100])
            .to_hex()
            .to_string()
            .into_boxed_str(),
    );
    let h2: &'static str = Box::leak(
        blake3::hash(&img[b2..b2 + 0x100])
            .to_hex()
            .to_string()
            .into_boxed_str(),
    );
    let sites = vec![
        Site {
            name: "builder 1",
            thunk: b1,
            body: b1 + 16,
            len: 0x100,
            blake3: h1,
            calls: &[0x100, 0x120],
        },
        Site {
            name: "builder 2",
            thunk: b2,
            body: b2 + 16,
            len: 0x100,
            blake3: h2,
            calls: &[0x200],
        },
    ];
    (sites, img)
}

#[test]
fn check_takes_the_titles_code_and_nothing_else() {
    let (sites, mut img) = fake_sites_and_image();
    let (base, size) = (img.as_ptr() as usize, img.len());
    // SAFETY: our own buffer of `size` bytes.
    assert_eq!(unsafe { check_sites(&sites, base, size) }, Ok(()));
    // Too short an image.
    // SAFETY: as above (a shorter length).
    assert!(unsafe { check_sites(&sites, base, sites[1].thunk) }.is_err());
    // One byte of a body changed.
    let b = sites[1].body + 0x40;
    img[b] ^= 1;
    let base = img.as_ptr() as usize;
    // SAFETY: as above.
    let e = unsafe { check_sites(&sites, base, size) }.unwrap_err();
    assert!(e.contains("builder 2 differs"), "{e}");
    img[b] ^= 1;
    // Prologue byte changed.
    let p = sites[0].body + 4;
    img[p] ^= 1;
    // SAFETY: as above.
    let e = unsafe { check_sites(&sites, base, size) }.unwrap_err();
    assert!(e.contains("builder 1 prologue differs"), "{e}");
    img[p] ^= 1;
    // A call that goes elsewhere.
    let c = sites[0].calls[1];
    img[c + 1] ^= 0x10;
    // SAFETY: as above.
    let e = unsafe { check_sites(&sites, base, size) }.unwrap_err();
    assert!(e.contains("not a call of builder 1"), "{e}");
    img[c + 1] ^= 0x10;
    // SAFETY: as above.
    assert_eq!(unsafe { check_sites(&sites, base, size) }, Ok(()));
}

#[test]
fn install_leaves_another_build_alone() {
    let img = vec![0u8; 0x1000];
    install(
        "0000000000000000000000000000000000000000000000000000000000000000",
        img.as_ptr() as usize,
        img.len(),
        |_, _, _, _, _| panic!("no detour for another build"),
    );
    assert!(!installed());
}

// ---- the record --------------------------------------------------------------

/// A record: header with section counts `counts`, then `entries`.
fn record(alloc: u16, counts: [u8; 3], entries: &[u32]) -> Vec<u8> {
    let mut r = vec![0u8; 0x18];
    r[8..10].copy_from_slice(&alloc.to_le_bytes());
    (r[0xb], r[0xd], r[0xf]) = (counts[0], counts[1], counts[2]);
    for e in entries {
        r.extend(e.to_le_bytes());
    }
    r
}

/// An entry: source index `src` (11 bits), destination slot `slot` (10
/// bits at 16), and stray bits elsewhere the builder ignores.
fn entry(src: u32, slot: u32) -> u32 {
    (src & 0x7ff) | (slot & 0x3ff) << 16 | 0x0000_8000
}

#[test]
fn a_tables_pages_and_largest_slot_come_from_its_entries() {
    let entries = [entry(1, 0), entry(2, 5), entry(3, 127), entry(4, 128)];
    let r = record(200, [2, 1, 1], &entries);
    let header: &[u8; 0x18] = r[..0x18].try_into().unwrap();
    assert_eq!(entry_count(header), 4);
    // Page-aligned table: slots 0..=127 on page 0, 128 on page 1.
    let s = table_span(0x1000_0000, &r[0x18..]);
    assert_eq!(
        s,
        Span {
            pages: 0b11,
            chunks: [0x81, 0x01, 0, 0, 0, 0, 0, 0, 0],
            max_slot: 128,
            entries: 4
        }
    );
    // The same table 0xfe0 into a page: slot 0 on page 0, slots 5 to 128
    // (0xfe0 + 0xa0 .. 0xfe0 + 0x1020) on page 1.
    let s = table_span(0x1000_0fe0, &r[0x18..]);
    assert_eq!(s.pages, 0b11);
    // Slot 256 there reaches page 2.
    let s = table_span(0x1000_0fe0, &entry(0, 256).to_le_bytes());
    assert_eq!(s.pages, 0b100);
    // A slot straddling a page (table 16 bytes into a page, slot 127
    // ends 16 bytes into the next).
    let s = table_span(0x1000_0010, &entry(0, 127).to_le_bytes());
    assert_eq!(s.pages, 0b11);
    // The farthest: slot 1023 of a table at a page's last 32 bytes.
    let s = table_span(0x1000_0fe0, &entry(0, 1023).to_le_bytes());
    assert_eq!(s.pages, 1 << 8);
    assert_eq!(s.max_slot, 1023);
    // No entries: nothing.
    assert_eq!(table_span(0x1000_0000, &[]), Span::default());
}

// ---- the bitset --------------------------------------------------------------

fn drained(r: &Region, from: usize, to: usize) -> Vec<usize> {
    let mut v = Vec::new();
    r.take(from, to, |p| v.push(p));
    v
}

#[test]
fn word_masks_cover_a_page_range_exactly() {
    let all: Vec<(usize, u64)> = word_masks(3, 130).collect();
    assert_eq!(all, vec![(0, !0u64 << 3), (1, !0u64), (2, 0b11)]);
    assert_eq!(word_masks(64, 128).collect::<Vec<_>>(), vec![(1, !0u64)]);
    assert_eq!(word_masks(5, 5).count(), 0);
    assert_eq!(word_masks(70, 71).collect::<Vec<_>>(), vec![(1, 1 << 6)]);
}

#[test]
fn marks_are_drained_once_and_only_in_the_range_asked() {
    // A 27 MiB heap starting 0x800 into a page: 6,913 pages, 109 words.
    let start = 0x2_0000_0800usize;
    let r = Region::new(start, 27 << 20);
    assert_eq!(r.pages, (27 << 20) / PAGE + 1);
    assert_eq!(r.words.len(), r.pages.div_ceil(64));
    let base = start & !(PAGE - 1);
    assert!(r.mark_pages(base + 5 * PAGE, 0b101));
    assert!(r.mark_range(base + 63 * PAGE + 4000, 200)); // pages 63, 64
    assert!(!r.mark_range(base - 2 * PAGE, 100)); // before the heap
    assert!(!r.mark_pages(base + r.pages * PAGE, 1)); // after it
    // A range asked about drains only its pages.
    assert_eq!(drained(&r, base + 6 * PAGE, base + 64 * PAGE), vec![7, 63]);
    assert_eq!(drained(&r, base, base + r.pages * PAGE), vec![5, 64]);
    assert!(drained(&r, base, base + r.pages * PAGE).is_empty());
    // A mark across a word's edge, then a drain of its first page only.
    assert!(r.mark_range(base + 127 * PAGE, 2 * PAGE));
    assert_eq!(drained(&r, base + 127 * PAGE, base + 128 * PAGE), vec![127]);
    assert_eq!(drained(&r, base, base + 200 * PAGE), vec![128]);
}

#[test]
fn no_mark_is_lost_under_concurrent_drains() {
    // 8 writers mark pages (and write a word of the page first) while a
    // drainer drains again and again; every mark is drained exactly once
    // or is left for the last drain, and the word written before a mark is
    // seen by the drain that takes it.
    let pages = 6912usize;
    let r = std::sync::Arc::new(Region::new(0x1000_0000, pages * PAGE));
    let data: std::sync::Arc<Vec<AtomicU64>> =
        std::sync::Arc::new((0..pages).map(|_| AtomicU64::new(0)).collect());
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let per = 20_000u64;
    let writers: Vec<_> = (0..8u64)
        .map(|t| {
            let (r, data) = (r.clone(), data.clone());
            std::thread::spawn(move || {
                let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ t;
                let mut counts = vec![0u64; pages];
                for i in 0..per {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let p = (x as usize) % pages;
                    // The "bytes": a sequence number, then the mark.
                    data[p].store((t << 32) | (i + 1), Relaxed);
                    counts[p] += 1;
                    let first = 0x1000_0000 + p * PAGE;
                    if i % 2 == 0 {
                        assert!(r.mark_pages(first, 1));
                    } else {
                        assert!(r.mark_range(first + 8, 24));
                    }
                }
                counts
            })
        })
        .collect();
    let drainer = {
        let (r, stop, data) = (r.clone(), stop.clone(), data.clone());
        std::thread::spawn(move || {
            let mut seen = vec![false; pages];
            let mut takes = 0u64;
            while !stop.load(Acquire) {
                r.take(0x1000_0000, 0x1000_0000 + pages * PAGE, |p| {
                    seen[p] = true;
                    // The word written before the mark is seen (never 0
                    // once a writer marked the page).
                    assert_ne!(data[p].load(Relaxed), 0);
                });
                takes += 1;
            }
            (seen, takes)
        })
    };
    let mut marked = vec![false; pages];
    for w in writers {
        for (p, c) in w.join().unwrap().into_iter().enumerate() {
            marked[p] |= c != 0;
        }
    }
    stop.store(true, Release);
    let (mut seen, takes) = drainer.join().unwrap();
    // The marks after the drainer's last take.
    r.take(0x1000_0000, 0x1000_0000 + pages * PAGE, |p| seen[p] = true);
    assert!(takes > 0);
    assert_eq!(seen, marked);
    assert!(drained(&r, 0x1000_0000, 0x1000_0000 + pages * PAGE).is_empty());
}

/// Marks that are there already are left alone, and yet the last word written to a
/// page is read by a drain after it: few pages, so that marks and drains meet.
#[test]
fn a_mark_left_alone_is_still_drained_after_its_bytes() {
    const PAGES: usize = 3;
    const START: usize = 0x1000_0000;
    let r = Region::with(START, PAGES * PAGE, true);
    // (Each writer has its own word in each page.)
    let data: Vec<[AtomicU64; PAGES]> = (0..4).map(|_| Default::default()).collect();
    let running = AtomicUsize::new(data.len());
    let read = |seen: &mut Vec<[u64; PAGES]>| {
        r.take(START, START + PAGES * PAGE, |p| {
            for (seen, d) in seen.iter_mut().zip(&data) {
                seen[p] = d[p].load(Relaxed);
            }
        });
    };
    let mut seen = vec![[0u64; PAGES]; data.len()];
    std::thread::scope(|s| {
        for d in &data {
            let (r, running) = (&r, &running);
            s.spawn(move || {
                for i in 1..=200_000u64 {
                    let p = (i % PAGES as u64) as usize;
                    d[p].store(i, Relaxed);
                    let at = START + p * PAGE;
                    assert!(if i & 8 == 0 {
                        r.mark_pages(at, 1)
                    } else {
                        r.mark_range(at + 64, 32)
                    });
                }
                running.fetch_sub(1, Release);
            });
        }
        while running.load(Acquire) != 0 {
            read(&mut seen);
        }
    });
    read(&mut seen);
    for (seen, d) in seen.iter().zip(&data) {
        assert_eq!(*seen, d.each_ref().map(|w| w.load(Relaxed)));
    }
}

/// The drain of a 27 MiB overlap: what a take costs instead of the
/// overlap's `GetWriteWatch` (~30-450 µs). Prints, asserts a loose bound.
#[test]
fn serial_a_drain_of_the_overlap_is_cheap() {
    let r = Region::new(0x4000_0000, 27 << 20);
    let n = 10_000u32;
    let t = std::time::Instant::now();
    let mut pages = 0usize;
    for i in 0..n {
        // ~40 tables a take on a few pages.
        for k in 0..40usize {
            r.mark_pages(0x4000_0000 + ((i as usize * 7 + k * 13) % 6900) * PAGE, 1);
        }
        r.take(0x4000_0000, 0x4000_0000 + (27 << 20), |_| pages += 1);
    }
    let per = t.elapsed().as_nanos() as f64 / f64::from(n);
    eprintln!("mark 40 + drain 27 MiB: {per:.0} ns a take ({pages} pages)");
    let t = std::time::Instant::now();
    for _ in 0..n {
        r.take(0x4000_0000, 0x4000_0000 + (27 << 20), |_| pages += 1);
    }
    let clean = t.elapsed().as_nanos() as f64 / f64::from(n);
    eprintln!("drain of a clean 27 MiB: {clean:.0} ns a take");
    assert!(clean < 20_000.0, "{clean} ns");
}

// ---- the comparison ------------------------------------------------------------

fn bits(pages: &[usize], words: usize) -> Vec<u64> {
    let mut v = vec![0u64; words];
    for &p in pages {
        v[p >> 6] |= 1 << (p & 63);
    }
    v
}

#[test]
fn parity_allows_one_take_of_slack_both_ways() {
    let mut par = Parity::new(4);
    let mut c = PartCounts::default();
    let mut missed = Vec::new();
    // Take 1: page 1 both; 2 kernel only; 3 hook only; 200 outside the range.
    par.take(
        0,
        128,
        &bits(&[1, 2, 200], 4),
        &bits(&[1, 3, 200], 4),
        &mut c,
        &mut missed,
    );
    assert_eq!((c.ww, c.hook, c.both, c.missed, c.extra), (2, 2, 1, 0, 0));
    // Take 2: the hook names 2 late, the kernel names 3 late, 5 kernel-only.
    par.take(
        0,
        128,
        &bits(&[3, 5], 4),
        &bits(&[2], 4),
        &mut c,
        &mut missed,
    );
    assert_eq!((c.late, c.late_ww, c.missed, c.extra), (1, 1, 0, 0));
    assert!(missed.is_empty());
    // Take 3: nobody names 5 (a miss); 9 hook-only.
    par.take(0, 128, &bits(&[], 4), &bits(&[9], 4), &mut c, &mut missed);
    assert_eq!(c.missed, 1);
    assert_eq!(missed, vec![5]);
    // Take 4: 9 never written by the kernel's word: extra.
    par.take(0, 128, &bits(&[], 4), &bits(&[], 4), &mut c, &mut missed);
    assert_eq!(c.extra, 1);
    assert_eq!(c.takes, 4);
    // A take over another range leaves this one's debts alone.
    let mut c2 = PartCounts::default();
    par.take(0, 64, &bits(&[70], 4), &bits(&[], 4), &mut c2, &mut missed);
    assert_eq!(c2.ww, 0);
}

#[test]
fn hoisted_fence_mark_pages_and_set_range_cover_cross_word_spans() {
    let base = 0x4000_0000usize;
    for lazy in [false, true] {
        let r = Region::with(base, 200 * PAGE, lazy);
        // Empty mask is a no-op.
        assert!(!r.mark_pages(base, 0));
        assert!(drained(&r, base, base + 200 * PAGE).is_empty());

        // Cross-word mark_pages: pages 62, 63 (word 0) and 64, 65 (word 1).
        assert!(r.mark_pages(base + 62 * PAGE, 0b1111));
        assert_eq!(drained(&r, base, base + 200 * PAGE), vec![62, 63, 64, 65]);
        // Repeating marks with lazy=true re-sets cleared bits cleanly.
        assert!(r.mark_pages(base + 62 * PAGE, 0b1001));
        assert_eq!(drained(&r, base, base + 200 * PAGE), vec![62, 65]);

        // Cross-word mark_range spanning words 0, 1, 2.
        assert!(r.mark_range(base + 63 * PAGE, 66 * PAGE));
        let got = drained(&r, base, base + 200 * PAGE);
        assert_eq!(got, (63..129).collect::<Vec<_>>());
    }
}

#[test]
fn mark_pages_fast_path_matches_slow_loop_across_shifts_and_boundaries() {
    let base = 0x4000_0000usize;
    let total_pages = 200usize;
    let end = base + total_pages * PAGE;
    let masks: [u16; 12] = [
        0x0000, 0x0001, 0x0002, 0x0003, 0x0010, 0x00f0, 0x0101, 0x00ff, 0xff00, 0x8000, 0x8001,
        0xffff,
    ];
    for lazy in [false, true] {
        let fast = Region::with(base, total_pages * PAGE, lazy);
        let slow = Region::with(base, total_pages * PAGE, lazy);

        // Every shift 0..64 in word 0 and word 1 (all strictly in bounds -> fast path).
        for word_base in [0usize, 64] {
            for shift in 0..64usize {
                let first = base + (word_base + shift) * PAGE;
                for &mask in &masks {
                    let rf = fast.mark_pages(first, mask);
                    let rs = mask != 0 && slow.mark_pages_slow(first, mask, &[0xFF; 9]);
                    assert_eq!(
                        rf,
                        rs,
                        "lazy={lazy} p0={} mask={mask:#x}",
                        word_base + shift
                    );
                    assert_eq!(
                        drained(&fast, base, end),
                        drained(&slow, base, end),
                        "lazy={lazy} p0={} mask={mask:#x}",
                        word_base + shift
                    );
                }
            }
        }

        // Boundary ranges: before `base`, straddling `base`, near `end` (last 17 pages),
        // and past `end` (exercising both the fast/slow cutoff and clipped fallback).
        let boundary_firsts = [
            base - 17 * PAGE,
            base - 16 * PAGE,
            base - PAGE,
            base,
            end - 17 * PAGE,
            end - 16 * PAGE,
            end - 15 * PAGE,
            end - PAGE,
            end,
            end + PAGE,
        ];
        for first in boundary_firsts {
            for &mask in &masks {
                let rf = fast.mark_pages(first, mask);
                let rs = mask != 0 && slow.mark_pages_slow(first, mask, &[0xFF; 9]);
                assert_eq!(rf, rs, "lazy={lazy} first={first:#x} mask={mask:#x}");
                assert_eq!(
                    drained(&fast, base, end),
                    drained(&slow, base, end),
                    "lazy={lazy} first={first:#x} mask={mask:#x}"
                );
            }
        }
    }
}

// ---- TLS-batched marks ---------------------------------------------------------

#[test]
fn tls_marks_merges_same_word_and_flushes_completely() {
    let base = 0x5000_0000usize;
    let total_pages = 256usize;
    let end = base + total_pages * PAGE;
    // Empty `flush_tls()` is always a safe no-op.
    flush_tls();
    for lazy in [false, true] {
        let batched = Region::with(base, total_pages * PAGE, lazy);
        let imm = Region::with(base, total_pages * PAGE, lazy);
        let inputs = [
            (base, 0b0101u16),
            (base + 4 * PAGE, 0b0011u16),
            (base + 30 * PAGE, 0b1001u16),
            (base + 48 * PAGE, 0x00ffu16),
        ];
        TLS_MARKS.with(|g| {
            let mut buf = g.0.borrow_mut();
            assert_eq!(buf.len, 0);
            for (first, mask) in inputs {
                assert!(buf.try_push_pages(&batched, first, mask));
                assert!(imm.mark_pages(first, mask));
            }
            // All four tables landed in word 0: merged into a single entry and
            // not yet published to `batched`.
            assert_eq!(buf.len, 1);
            assert!(drained(&batched, base, end).is_empty());
            buf.flush_into(&batched);
            assert_eq!(buf.len, 0);
            // Second flush on an empty buffer is a no-op.
            buf.flush_into(&batched);
            assert_eq!(buf.len, 0);
        });
        assert_eq!(
            drained(&batched, base, end),
            drained(&imm, base, end),
            "lazy={lazy}"
        );
        assert!(drained(&batched, base, end).is_empty());
    }
}

#[test]
fn tls_marks_handles_cross_word_shifts_and_boundaries() {
    let base = 0x5000_0000usize;
    let total_pages = 200usize;
    let end = base + total_pages * PAGE;
    let masks: [u16; 11] = [
        0x0000, 0x0001, 0x0003, 0x0010, 0x00f0, 0x0101, 0x00ff, 0xff00, 0x8000, 0x8001, 0xffff,
    ];
    for lazy in [false, true] {
        let batched = Region::with(base, total_pages * PAGE, lazy);
        let imm = Region::with(base, total_pages * PAGE, lazy);
        let mut buf = TlsMarks::new();

        // Every shift 0..64 in word 0 and word 1, specifically exercising
        // `shift > 48` where `hi != 0` spills into `w + 1`.
        for word_base in [0usize, 64] {
            for shift in 0..64usize {
                let first = base + (word_base + shift) * PAGE;
                for &mask in &masks {
                    let pushed = buf.try_push_pages(&batched, first, mask);
                    if mask == 0 {
                        assert!(!pushed);
                    } else {
                        assert!(pushed);
                        buf.flush_into(&batched);
                    }
                    let _ = imm.mark_pages(first, mask);
                    assert_eq!(
                        drained(&batched, base, end),
                        drained(&imm, base, end),
                        "lazy={lazy} p0={} mask={mask:#x}",
                        word_base + shift
                    );
                }
            }
        }

        // Boundary/clipped addresses return `false` from `try_push_pages` so
        // `mark_built` falls back to immediate `Region::mark_pages`.
        for first in [base - PAGE, end - 15 * PAGE, end - PAGE, end, end + PAGE] {
            for &mask in &masks {
                assert!(!buf.try_push_pages(&batched, first, mask));
                let rb = batched.mark_pages(first, mask);
                let ri = imm.mark_pages(first, mask);
                assert_eq!(rb, ri);
                assert_eq!(drained(&batched, base, end), drained(&imm, base, end));
            }
        }
        assert_eq!(buf.len, 0);
    }
}

#[test]
fn tls_marks_flushes_automatically_on_capacity_overflow() {
    let base = 0x6000_0000usize;
    let words = 24usize;
    let total_pages = words * 64;
    let end = base + total_pages * PAGE;
    for lazy in [false, true] {
        let batched = Region::with(base, total_pages * PAGE, lazy);
        let imm = Region::with(base, total_pages * PAGE, lazy);
        let mut buf = TlsMarks::new();

        // Fill all 16 distinct word slots: nothing flushed yet.
        for w in 0..TLS_MARKS_CAP {
            let first = base + (w * 64 + 3) * PAGE;
            assert!(buf.try_push_pages(&batched, first, 0b101));
            assert!(imm.mark_pages(first, 0b101));
        }
        assert_eq!(buf.len as usize, TLS_MARKS_CAP);
        assert!(drained(&batched, base, end).is_empty());

        // 17th distinct word triggers automatic flush of the previous 16 words.
        let first16 = base + (TLS_MARKS_CAP * 64 + 7) * PAGE;
        assert!(buf.try_push_pages(&batched, first16, 0b11));
        assert_eq!(buf.len, 1);
        let auto_flushed = drained(&batched, base, end);
        assert_eq!(auto_flushed, drained(&imm, base, end), "lazy={lazy}");

        // Flush the 17th word and verify it matches immediate.
        assert!(imm.mark_pages(first16, 0b11));
        buf.flush_into(&batched);
        assert_eq!(buf.len, 0);
        assert_eq!(drained(&batched, base, end), drained(&imm, base, end));

        // Cross-word overflow: fill 15 distinct words, then push a cross-word
        // mark straddling word 15 and word 16 (`shift = 60 > 48`). Word 15
        // takes slot 15 (`len = 16`), then word 16 auto-flushes slots 0..16
        // and lands in slot 0 (`len = 1`).
        for w in 0..(TLS_MARKS_CAP - 1) {
            let first = base + (w * 64 + 1) * PAGE;
            assert!(buf.try_push_pages(&batched, first, 1));
            assert!(imm.mark_pages(first, 1));
        }
        assert_eq!(buf.len as usize, TLS_MARKS_CAP - 1);
        assert!(drained(&batched, base, end).is_empty());

        let straddle = base + ((TLS_MARKS_CAP - 1) * 64 + 60) * PAGE;
        assert!(buf.try_push_pages(&batched, straddle, 0xff));
        assert!(imm.mark_pages(straddle, 0xff));
        assert_eq!(buf.len, 1);
        let mut got = drained(&batched, base, end);
        buf.flush_into(&batched);
        got.extend(drained(&batched, base, end));
        got.sort_unstable();
        got.dedup();
        assert_eq!(got, drained(&imm, base, end), "lazy={lazy}");
    }
}

#[test]
fn tls_marks_randomized_sequence_matches_immediate_mark_pages() {
    let base = 0x7000_0000usize;
    let total_pages = 30 * 64;
    let end = base + total_pages * PAGE;
    for lazy in [false, true] {
        let batched = Region::with(base, total_pages * PAGE, lazy);
        let imm = Region::with(base, total_pages * PAGE, lazy);
        let mut buf = TlsMarks::new();
        let mut x = 0xA5A5_1234_9E37_79B9u64 ^ u64::from(lazy);
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };

        let mut got_all = Vec::new();
        for step in 0..2_000usize {
            // Mix in-bounds (mostly), cross-word, and boundary/out-of-bounds addresses.
            let first = match step % 23 {
                0 => base.wrapping_sub(PAGE),
                1 => end - ((step % 17) * PAGE),
                2 => end + PAGE,
                _ => {
                    let p = (next() as usize) % total_pages;
                    base + p * PAGE
                }
            };
            let mask = if step % 19 == 0 {
                0u16
            } else {
                (next() as u16) & 0x03ff | 1
            };
            if !buf.try_push_pages(&batched, first, mask) {
                let _ = batched.mark_pages(first, mask);
            }
            let _ = imm.mark_pages(first, mask);

            // Periodically simulate `Side::close()` flushing TLS marks and
            // `Region::take()` draining the heap.
            if step % 37 == 36 {
                buf.flush_into(&batched);
                assert_eq!(buf.len, 0);
                got_all.extend(drained(&batched, base, end));
                got_all.sort_unstable();
                got_all.dedup();
                assert_eq!(got_all, drained(&imm, base, end), "lazy={lazy} step={step}");
                got_all.clear();
            }
        }
        buf.flush_into(&batched);
        got_all.extend(drained(&batched, base, end));
        got_all.sort_unstable();
        got_all.dedup();
        assert_eq!(got_all, drained(&imm, base, end), "lazy={lazy} final");
    }
}

#[test]
fn tls_marks_concurrent_batched_flushes_never_lose_a_mark() {
    const PAGES: usize = 4;
    const START: usize = 0x1000_0000;
    // Extra tail pages so `first + 16 * PAGE <= r.end()` takes the TLS fast path.
    let r = Region::with(START, 32 * PAGE, true);
    let data: Vec<[AtomicU64; PAGES]> = (0..4).map(|_| Default::default()).collect();
    let running = AtomicUsize::new(data.len());
    let read = |seen: &mut Vec<[u64; PAGES]>| {
        r.take(START, START + PAGES * PAGE, |p| {
            for (seen, d) in seen.iter_mut().zip(&data) {
                seen[p] = d[p].load(Relaxed);
            }
        });
    };
    let mut seen = vec![[0u64; PAGES]; data.len()];
    std::thread::scope(|s| {
        for d in &data {
            let (r, running) = (&r, &running);
            s.spawn(move || {
                let mut buf = TlsMarks::new();
                for i in 1..=100_000u64 {
                    let p = (i % PAGES as u64) as usize;
                    d[p].store(i, Relaxed);
                    assert!(buf.try_push_pages(r, START + p * PAGE, 1));
                    if i % 8 == 0 {
                        buf.flush_into(r);
                    }
                }
                buf.flush_into(r);
                running.fetch_sub(1, Release);
            });
        }
        while running.load(Acquire) != 0 {
            read(&mut seen);
        }
    });
    read(&mut seen);
    for (seen, d) in seen.iter().zip(&data) {
        assert_eq!(*seen, d.each_ref().map(|w| w.load(Relaxed)));
    }
}
