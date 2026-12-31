//! More of what the tests beside the format ([`super::tests`]) check: the
//! fast lanes and blocks against the reference schedule and
//! [`super::reference`], on the inputs where they could part.

use super::testing::{model_stream, tables};
use super::*;

const FORMATS: [u8; 6] = [1, 3, 4, 5, 6, 7];

fn rng(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    }
}

/// The reference's whole decode: what [`decode`] did at first.
fn reference_decode(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let layout = Layout::of(bc).ok_or(Error("unsupported BC format"))?;
    let blocks = layout.blocks(dst.len())?;
    let mut records = vec![0u8; blocks * layout.stride()];
    let mut next = src.iter().copied();
    let fetch = |_| next.next();
    lanes(t, layout.widths, layout.per, blocks, fetch, &mut records)?;
    reference::unpack_records(bc, &records, dst, t)
}

/// Both decodes of one stream: the same result, the same bytes (also where
/// it is an error: what was in the destination, and what got written).
#[track_caller]
fn same_decode(t: &Tables, bc: u8, src: &[u8], len: usize) -> Result<(), Error> {
    let (mut want, mut got) = (vec![0x5au8; len], vec![0x5au8; len]);
    let r = reference_decode(bc, src, &mut want, t);
    assert_eq!(r, decode(bc, src, &mut got, t), "BC{bc}, {len} bytes out");
    assert!(want == got, "BC{bc}, {len} bytes out, {} in", src.len());
    r
}

/// Every block count around the vector widths, the ring's size and the
/// block stage's history, whole and cut short, and destinations that are no
/// whole number of blocks.
#[test]
fn decode_matches_the_reference_at_every_size() {
    PBIT_FIX_TEST.set(Some(true));
    let t = Tables::builtin().unwrap();
    let mut rand = rng(0x1234_5678_9abc_def1);
    for bc in FORMATS {
        let block = Layout::of(bc).unwrap().block;
        let sizes: &[usize] = if cfg!(debug_assertions) {
            &[
                1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257,
            ]
        } else {
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 39, 40, 63, 64, 65, 255, 256,
                257, 511, 512, 513, 1023,
            ]
        };
        for &blocks in sizes {
            let (src, _) = model_stream(&t, bc, blocks, rand() | 1);
            let len = blocks * block;
            assert_eq!(same_decode(&t, bc, &src, len), Ok(()));
            for cut in [0, 1, 7, 8, 9, src.len() / 2, src.len() - 1] {
                let _ = same_decode(&t, bc, &src[..cut.min(src.len())], len);
            }
            for len in [0, 1, len - 1, len + 1, len + block / 2, len + 40 * block] {
                let _ = same_decode(&t, bc, &src, len);
            }
        }
    }
    let mut none = [0u8; 16];
    for bc in [0, 2, 8, 255] {
        assert_eq!(
            decode(bc, &[1, 2, 3], &mut none, &t),
            Err(Error("unsupported BC format"))
        );
    }
}

/// Large textures (1 MiB of blocks), and streams with one bit wrong.
#[test]
fn decode_matches_the_reference_on_large_textures() {
    PBIT_FIX_TEST.set(Some(true));
    let t = Tables::builtin().unwrap();
    let mut rand = rng(0x0f1e_2d3c_4b5a_6978);
    // A debug build takes seconds a MiB.
    let len = if cfg!(debug_assertions) {
        32 << 10
    } else {
        1 << 20
    };
    for bc in FORMATS {
        let blocks = len / Layout::of(bc).unwrap().block;
        let (mut src, _) = model_stream(&t, bc, blocks, rand() | 1);
        assert_eq!(same_decode(&t, bc, &src, len), Ok(()));
        let at = rand() as usize % src.len();
        src[at] ^= 1 << (rand() % 8);
        let _ = same_decode(&t, bc, &src, len);
    }
}

/// Every symbol of every model at its first and last slot, and slot 0
/// (which no encoder makes): one fragment each, its state loaded whole, so
/// the bucket search and the 16-bit division meet each of their edges.
#[test]
fn every_symbols_edges_match_the_reference() {
    // Tables whose later buckets are one slot a symbol (frequency 1).
    let mut narrow = tables();
    for m in 0..MODELS {
        let used = m / 16 + 2;
        let rest = (1u32 << 16) - (1..used).map(|b| 1u32 << (b - 1)).sum::<u32>();
        for b in 0..used {
            let f = if b == 0 { rest } else { 1 };
            narrow[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&(f as u16).to_le_bytes());
        }
    }
    // One whose zero has the smallest frequency.
    let mut small = tables();
    for m in 0..16 {
        for (b, f) in [1u16, 0xffff].into_iter().enumerate() {
            small[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&f.to_le_bytes());
        }
    }
    // Width 7 reaches model groups 4 to 7, width 3 groups 0 to 3.
    let widths = [7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3];
    let mut rand = rng(0x7766_5544_3322_1101);
    for bytes in [
        include_bytes!("../bcpack-tables.bin").to_vec(),
        tables(),
        narrow,
        small,
    ] {
        let t = Tables::parse(&bytes).unwrap();
        // Per lane, its fragments: header (reset), length, a state.
        let mut queues = vec![Vec::new(); 16];
        for m in 0..MODELS {
            let half = if m / 16 >= 4 { 0 } else { 8 };
            let mut slots = vec![0u32, 1, 0xffff];
            for b in 0..BUCKETS {
                let (start, f) = (t.start[m][b], t.freq[m][b]);
                if start < 1 << 16 {
                    for k in 0..1u32 << b.saturating_sub(1) {
                        slots.extend([start + k * f, start + k * f + f - 1]);
                    }
                }
            }
            for slot in slots {
                let high = 0x100 | rand() as u32 & 0xffff;
                let lane = half + rand() as usize % 8;
                let group = widths[lane] - m as u8 / 16;
                let q: &mut Vec<u8> = &mut queues[lane];
                q.extend([group << 6 | 0x10 | (m as u8 % 16), 3]);
                q.extend((high << 16 | slot).to_be_bytes());
            }
        }
        // As long as the longest lane lasts; the others start over.
        let most = queues.iter().map(Vec::len).max().unwrap() / 6;
        for per in [1, 2] {
            let blocks = most / per;
            let mut at = [0usize; 16];
            let mut src = Vec::new();
            let fetch = |j: usize| {
                let b = queues[j][at[j] % queues[j].len()];
                at[j] += 1;
                src.push(b);
                Some(b)
            };
            let mut want = vec![0xa5u8; blocks * 16 * per];
            lanes(&t, &widths, per, blocks, fetch, &mut want).unwrap();
            let layout = Layout {
                widths: &[7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3],
                per,
                block: 16,
            };
            let mut got = vec![0xa5u8; want.len()];
            decode_lanes(&layout, &src, blocks, &mut got, &t).unwrap();
            assert!(want == got, "{per} symbols a block");
            got.fill(0xa5);
            scalar_lanes(&t, &widths, per, blocks, &src, &mut got).unwrap();
            assert!(want == got, "{per} symbols a block, scalar");
        }
    }
}

/// [`avx2::columns`]' 16-bit reciprocals: with the one step up, the exact
/// quotient and remainder for every offset a bucket of any frequency has.
#[test]
fn sixteen_bit_quotients_are_exact() {
    for f in 1u32..=0xffff {
        let r = ((1u32 << 16) / f).min(0xffff);
        // A bucket holds 2^k symbols, 128 at most, in 65536 slots.
        for q in 0..(0x1_0000 / f).min(128) {
            for offset in [q * f, q * f + f / 2, q * f + f - 1] {
                let short = (offset * r) >> 16;
                let rem = offset - short * f;
                let up = u32::from(rem >= f);
                assert_eq!(
                    (short + up, rem - up * f),
                    (q, offset % f),
                    "{offset} / {f}"
                );
            }
        }
    }
}

/// The block stage on tables of noise: every BC7 control word (any mode,
/// rotation, partition and subset count, consistent or not), any dictionary
/// and ranks, with the p-bit fix and without.
#[test]
fn blocks_of_any_tables_match_the_reference() {
    let mut rand = rng(0x2b99_2ddf_a232_49d7);
    let models = MODELS * BUCKETS * 2;
    let codes = models + 256 + 64 + 256 + 64 + 64;
    for round in 0..64u16 {
        let fix = round % 2 == 0;
        PBIT_FIX_TEST.set(Some(fix));
        let mut bytes = tables();
        for b in &mut bytes[models..] {
            *b = rand() as u8;
        }
        for (k, c) in bytes[codes..codes + 1024].chunks_exact_mut(2).enumerate() {
            // 512 of the 16384 words a round: all of them in 32, for either
            // setting of the fix.
            let mut ctrl = (k as u16) << 5 | round >> 1;
            let (mode, rot) = (ctrl & 7, ctrl >> 3 & 3);
            // Without the fix the first version shifts a 16-bit value by 16
            // for a rotated block of these modes (a panic in debug builds).
            if !fix && rot == 1 && matches!(mode, 0 | 1 | 3) {
                ctrl |= 2;
                ctrl &= !1;
            }
            c.copy_from_slice(&ctrl.to_le_bytes());
        }
        let t = Tables::parse(&bytes).unwrap();
        for bc in FORMATS {
            let layout = Layout::of(bc).unwrap();
            let blocks = 700;
            let mut records: Vec<u8> = (0..blocks * layout.stride())
                .map(|_| rand() as u8)
                .collect();
            if bc == 6 {
                for s in records.chunks_exact_mut(32) {
                    s[30] %= 14;
                }
            }
            if bc == 7 {
                // Every control code in turn, then any (0 is an error, and
                // ends the run).
                for (k, s) in (1..512u16).zip(records.chunks_exact_mut(32)) {
                    (s[30], s[31]) = ((k & 31) as u8, (k >> 5) as u8);
                }
            }
            let (mut want, mut got) = (
                vec![0x5au8; blocks * layout.block],
                vec![0x5au8; blocks * layout.block],
            );
            let r = reference::unpack_records(bc, &records, &mut want, &t);
            assert_eq!(r, unpack_records(bc, &records, &mut got, &t));
            let at = want.iter().zip(&got).position(|(a, b)| a != b);
            assert_eq!(
                at.map(|at| at / layout.block),
                None,
                "BC{bc}, round {round}"
            );
        }
    }
}

/// The control codes the title's tables hold, each one's blocks 128 bits.
#[test]
fn the_shipped_bc7_codes_fill_their_block() {
    PBIT_FIX_TEST.set(Some(true));
    let t = Tables::builtin().unwrap();
    for &ctrl in t.ctrl7.iter().filter(|&&c| c != 0) {
        assert_eq!(blocks::Shape::new(ctrl).bits, 128, "{ctrl:#x}");
    }
}
