//! Pure-Rust zero-dependency standard LZ4 raw block codec for the DirectStorage
//! on-disk streaming cache (`disk_cache`).
//!
//! Format: standard LZ4 raw block (sequences of token + optional extra literal
//! length + literals + 2-byte LE offset + optional extra match length; final
//! sequence omits offset/match).

const HASH_LOG: usize = 12;
const HASH_SIZE: usize = 1 << HASH_LOG;
const MIN_MATCH: usize = 4;
const LAST_LITERALS: usize = 5;
const MFLIMIT: usize = 12;
const MAX_DISTANCE: usize = 65_535;
const MIN_COMPRESSIBLE_LEN: usize = 16;

#[inline]
fn read_u32_le(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
}

#[inline]
fn hash4(val: u32) -> usize {
    (val.wrapping_mul(2_654_435_761) >> (32 - HASH_LOG)) as usize
}

#[inline]
fn write_extra_len(dst: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        dst.push(255);
        extra -= 255;
    }
    dst.push(extra as u8);
}

#[inline]
fn common_prefix_len(src: &[u8], mut a: usize, mut b: usize, limit: usize) -> usize {
    let start = b;
    while b + 8 <= limit {
        let va = u64::from_ne_bytes(src[a..a + 8].try_into().unwrap());
        let vb = u64::from_ne_bytes(src[b..b + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            let matched = (diff.trailing_zeros() / 8) as usize;
            #[cfg(target_endian = "big")]
            let matched = (diff.leading_zeros() / 8) as usize;
            return (b - start) + matched;
        }
        a += 8;
        b += 8;
    }
    while b < limit && src[a] == src[b] {
        a += 1;
        b += 1;
    }
    b - start
}

/// Compresses `src` into `dst` using the standard LZ4 raw block format.
///
/// Clears `dst` before writing. Returns `true` if the compressed output is
/// strictly smaller than `src.len()`, or `false` (leaving `dst` empty) if
/// `src` is incompressible or does not shrink.
pub(crate) fn compress_block(src: &[u8], dst: &mut Vec<u8>) -> bool {
    dst.clear();
    let len = src.len();
    if len < MIN_COMPRESSIBLE_LEN {
        return false;
    }

    let max_out = len;
    let mflimit = len - MFLIMIT;
    let match_limit = len - LAST_LITERALS;
    let mut table = [0u32; HASH_SIZE];

    let mut ip: usize = 0;
    let mut anchor: usize = 0;
    let mut search_miss: usize = 0;

    while ip <= mflimit {
        let cur_val = read_u32_le(src, ip);
        let h = hash4(cur_val);
        let ref_plus_1 = table[h];
        table[h] = (ip + 1) as u32;

        if ref_plus_1 != 0 {
            let ref_pos = (ref_plus_1 - 1) as usize;
            let offset = ip - ref_pos;
            if offset <= MAX_DISTANCE && read_u32_le(src, ref_pos) == cur_val {
                let match_len = MIN_MATCH
                    + common_prefix_len(src, ref_pos + MIN_MATCH, ip + MIN_MATCH, match_limit);
                let lit_len = ip - anchor;

                // Early bail-out if output would reach or exceed `src.len()`.
                let extra_lit_bytes = if lit_len >= 15 {
                    (lit_len - 15) / 255 + 1
                } else {
                    0
                };
                let ml_base = match_len - MIN_MATCH;
                let extra_ml_bytes = if ml_base >= 15 {
                    (ml_base - 15) / 255 + 1
                } else {
                    0
                };
                if dst.len() + 1 + extra_lit_bytes + lit_len + 2 + extra_ml_bytes >= max_out {
                    dst.clear();
                    return false;
                }

                let token_lit = lit_len.min(15) as u8;
                let token_ml = ml_base.min(15) as u8;
                dst.push((token_lit << 4) | token_ml);
                if lit_len >= 15 {
                    write_extra_len(dst, lit_len - 15);
                }
                dst.extend_from_slice(&src[anchor..ip]);
                dst.extend_from_slice(&(offset as u16).to_le_bytes());
                if ml_base >= 15 {
                    write_extra_len(dst, ml_base - 15);
                }

                ip += match_len;
                anchor = ip;
                search_miss = 0;

                if ip <= mflimit && ip >= 2 {
                    let prev_h = hash4(read_u32_le(src, ip - 2));
                    table[prev_h] = (ip - 1) as u32;
                }
                continue;
            }
        }

        search_miss += 1;
        ip += 1 + (search_miss >> 6);
    }

    // Emit final literals (no offset/match after the last sequence).
    let last_lits = len - anchor;
    let extra_lit_bytes = if last_lits >= 15 {
        (last_lits - 15) / 255 + 1
    } else {
        0
    };
    if dst.len() + 1 + extra_lit_bytes + last_lits >= max_out {
        dst.clear();
        return false;
    }

    let token_lit = last_lits.min(15) as u8;
    dst.push(token_lit << 4);
    if last_lits >= 15 {
        write_extra_len(dst, last_lits - 15);
    }
    dst.extend_from_slice(&src[anchor..len]);
    true
}

/// Decompresses a standard LZ4 raw block from `src` into `dst`.
///
/// Returns `Some(written_bytes)` on success, or `None` on any corrupt,
/// truncated, overflowing, or out-of-bounds input (never panics).
pub(crate) fn decompress_block(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    if src.is_empty() {
        return Some(0);
    }

    let src_len = src.len();
    let dst_len = dst.len();
    let mut s: usize = 0;
    let mut d: usize = 0;

    while s < src_len {
        let token = src[s];
        s += 1;

        // 1. Literal length + literal copy.
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let b = *src.get(s)?;
                s += 1;
                lit_len = lit_len.checked_add(b as usize)?;
                if b != 255 {
                    break;
                }
            }
        }
        if lit_len > src_len - s || lit_len > dst_len - d {
            return None;
        }
        if lit_len > 0 {
            // Fast path for short literal runs when both buffers have 16-byte headroom.
            if lit_len <= 16 && s + 16 <= src_len && d + 16 <= dst_len {
                // SAFETY: bounds checked above (`s + 16 <= src_len` and `d + 16 <= dst_len`);
                // `src` and `dst` are non-overlapping slices.
                unsafe {
                    let sp = src.as_ptr().add(s);
                    let dp = dst.as_mut_ptr().add(d);
                    let v0 = std::ptr::read_unaligned(sp.cast::<u64>());
                    let v1 = std::ptr::read_unaligned(sp.add(8).cast::<u64>());
                    std::ptr::write_unaligned(dp.cast::<u64>(), v0);
                    std::ptr::write_unaligned(dp.add(8).cast::<u64>(), v1);
                }
            } else {
                dst[d..d + lit_len].copy_from_slice(&src[s..s + lit_len]);
            }
            s += lit_len;
            d += lit_len;
        }

        // End of block: last sequence has no match.
        if s == src_len {
            return Some(d);
        }

        // 2. Match offset (2-byte LE, 1..=d).
        if src_len - s < 2 {
            return None;
        }
        let offset = u16::from_le_bytes([src[s], src[s + 1]]) as usize;
        s += 2;
        if offset == 0 || offset > d {
            return None;
        }

        // 3. Match length (base 4 + optional extra bytes).
        let ml_nibble = (token & 0x0f) as usize;
        let mut match_len = ml_nibble + MIN_MATCH;
        if ml_nibble == 15 {
            loop {
                let b = *src.get(s)?;
                s += 1;
                match_len = match_len.checked_add(b as usize)?;
                if b != 255 {
                    break;
                }
            }
        }
        if match_len > dst_len - d {
            return None;
        }

        // 4. Match copy (fast 8-byte unaligned path for offset >= 8, memset for
        // offset == 1, period-doubled 8-byte path for 2 <= offset < 8).
        let end = d + match_len;
        if offset >= 8 {
            let mut cur = d;
            let ptr = dst.as_mut_ptr();
            // SAFETY: `offset >= 8`, `d >= offset`, and `end <= dst_len`.
            // Because `offset >= 8`, each 8-byte read at `cur - offset` lies
            // strictly before `cur`, so writing 8 bytes at `cur` never overlaps
            // its own source.
            unsafe {
                while cur + 8 <= end {
                    let v = std::ptr::read_unaligned(ptr.add(cur - offset).cast::<u64>());
                    std::ptr::write_unaligned(ptr.add(cur).cast::<u64>(), v);
                    cur += 8;
                }
                while cur < end {
                    *ptr.add(cur) = *ptr.add(cur - offset);
                    cur += 1;
                }
            }
        } else if offset == 1 {
            let byte = dst[d - 1];
            dst[d..end].fill(byte);
        } else if match_len <= 16 {
            for cur in d..end {
                dst[cur] = dst[cur - offset];
            }
        } else {
            // Smallest multiple of `offset` that is >= 8 (guarantees non-overlapping
            // 8-byte chunk copies once we prime `step - offset` bytes).
            const STEP: [usize; 8] = [0, 8, 8, 9, 8, 10, 12, 14];
            let step = STEP[offset];
            let warm = step - offset;
            let mut cur = d;
            for _ in 0..warm {
                dst[cur] = dst[cur - offset];
                cur += 1;
            }
            let ptr = dst.as_mut_ptr();
            // SAFETY: `cur == d + step - offset`, so `cur - step == d - offset < d`,
            // `step >= 8`, and `end <= dst_len`. The `step` bytes in
            // `dst[cur - step .. cur]` contain an exact integer number of periods
            // of the `offset`-byte pattern, so copying from `cur - step` in 8-byte
            // chunks reproduces the exact repeating sequence.
            unsafe {
                while cur + 8 <= end {
                    let v = std::ptr::read_unaligned(ptr.add(cur - step).cast::<u64>());
                    std::ptr::write_unaligned(ptr.add(cur).cast::<u64>(), v);
                    cur += 8;
                }
                while cur < end {
                    *ptr.add(cur) = *ptr.add(cur - step);
                    cur += 1;
                }
            }
        }

        d = end;
    }

    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip_exact(input: &[u8]) {
        let mut comp = Vec::new();
        let compressed = compress_block(input, &mut comp);
        if compressed {
            assert!(
                comp.len() < input.len(),
                "compressed {} bytes to {} (must strictly shrink)",
                input.len(),
                comp.len()
            );
            let mut out = vec![0xCCu8; input.len()];
            let n = decompress_block(&comp, &mut out).expect("decompress valid block");
            assert_eq!(n, input.len());
            assert_eq!(out, input);
        } else {
            assert!(comp.is_empty());
        }
    }

    fn xorshift64(seed: &mut u64) -> u64 {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        x
    }

    #[test]
    fn round_trip_zeros_and_repeating_patterns() {
        for &size in &[0usize, 1, 5, 15, 16, 17, 64, 4096, 65_536, 262_144] {
            let zeros = vec![0u8; size];
            round_trip_exact(&zeros);
            if size >= 1024 {
                let mut comp = Vec::new();
                assert!(compress_block(&zeros, &mut comp));
                assert!(comp.len() * 20 < zeros.len());
            } else if size >= 32 {
                let mut comp = Vec::new();
                assert!(compress_block(&zeros, &mut comp));
                assert!(comp.len() * 2 < zeros.len());
            }
        }

        // Repeating periods of 1, 2, 3, 4, 5, 6, 7, 8, 13, 257 bytes.
        for period in [1usize, 2, 3, 4, 5, 6, 7, 8, 13, 257] {
            let mut data = Vec::with_capacity(65_536);
            for i in 0..65_536 {
                data.push(((i % period).wrapping_mul(37).wrapping_add(11)) as u8);
            }
            let mut comp = Vec::new();
            assert!(
                compress_block(&data, &mut comp),
                "period {period} should compress"
            );
            let mut out = vec![0xAAu8; data.len()];
            let n = decompress_block(&comp, &mut out).unwrap();
            assert_eq!(n, data.len());
            assert_eq!(out, data, "mismatch for period {period}");
        }
    }

    #[test]
    fn incompressible_random_returns_false() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for &size in &[0usize, 15, 16, 1024, 65_536, 262_144] {
            let mut data = vec![0u8; size];
            for chunk in data.chunks_mut(8) {
                let v = xorshift64(&mut seed).to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
            let mut comp = Vec::new();
            assert!(
                !compress_block(&data, &mut comp),
                "random data of size {size} should not compress"
            );
            assert!(comp.is_empty());
        }
    }

    #[test]
    fn round_trip_mixed_structured_game_like_blocks() {
        let mut seed = 0xdead_beef_cafe_babeu64;
        for &size in &[
            32usize, 128, 1000, 4095, 4096, 4097, 32_768, 131_072, 262_144,
        ] {
            let mut data = vec![0u8; size];
            let mut pos = 0;
            while pos < size {
                let kind = (xorshift64(&mut seed) % 4) as usize;
                let run = ((xorshift64(&mut seed) % 128) as usize + 1).min(size - pos);
                match kind {
                    0 => {
                        // Zero run
                        data[pos..pos + run].fill(0);
                    }
                    1 => {
                        // Copy from earlier window (simulates repeating vertex/texture blocks)
                        if pos >= 16 {
                            let back = ((xorshift64(&mut seed) as usize) % pos.min(4096)).max(1);
                            for i in 0..run {
                                data[pos + i] = data[pos + i - back];
                            }
                        }
                    }
                    2 => {
                        // Small period pattern
                        let p = ((xorshift64(&mut seed) % 7) as usize) + 1;
                        for i in 0..run {
                            data[pos + i] = ((i % p) as u8).wrapping_mul(53);
                        }
                    }
                    _ => {
                        // High-entropy literals
                        for b in &mut data[pos..pos + run] {
                            *b = (xorshift64(&mut seed) & 0xff) as u8;
                        }
                    }
                }
                pos += run;
            }
            round_trip_exact(&data);
        }
    }

    #[test]
    fn decompress_handcrafted_small_offsets_exact() {
        for offset in 1usize..=8 {
            // Craft a raw LZ4 block: `offset` literal bytes, then a match of
            // length 40 at `offset`, then 0 trailing literals.
            let mut block = Vec::new();
            let lit_len = offset;
            let match_len = 40usize;
            let ml_extra = match_len - 4 - 15; // 21
            block.push(((lit_len as u8) << 4) | 15);
            for i in 0..offset {
                block.push((0x10 + i) as u8);
            }
            block.extend_from_slice(&(offset as u16).to_le_bytes());
            block.push(ml_extra as u8);

            let mut out = vec![0u8; offset + match_len];
            let n = decompress_block(&block, &mut out).expect("handcrafted block");
            assert_eq!(n, offset + match_len);
            for (i, &b) in out.iter().enumerate() {
                assert_eq!(b, (0x10 + (i % offset)) as u8, "offset={offset} i={i}");
            }
        }
    }

    #[test]
    fn corrupt_and_truncated_inputs_rejected_without_panic() {
        let mut out = vec![0u8; 64];
        // Truncated literal length extension.
        assert_eq!(decompress_block(&[0xf0], &mut out), None);
        assert_eq!(decompress_block(&[0xf0, 0xff], &mut out), None);
        // Literal length exceeds src.
        assert_eq!(decompress_block(&[0x50, 1, 2], &mut out), None);
        // Literal length exceeds dst.
        assert_eq!(
            decompress_block(&[0x50, 1, 2, 3, 4, 5], &mut out[..4]),
            None
        );
        // Truncated offset (only 1 byte).
        assert_eq!(decompress_block(&[0x10, 0xaa, 0x01], &mut out), None);
        // Zero offset.
        assert_eq!(decompress_block(&[0x10, 0xaa, 0x00, 0x00], &mut out), None);
        // Offset > written bytes.
        assert_eq!(decompress_block(&[0x10, 0xaa, 0x02, 0x00], &mut out), None);
        // Truncated match length extension.
        assert_eq!(decompress_block(&[0x1f, 0xaa, 0x01, 0x00], &mut out), None);
        assert_eq!(
            decompress_block(&[0x1f, 0xaa, 0x01, 0x00, 0xff], &mut out),
            None
        );
        // Match overflows dst.
        assert_eq!(
            decompress_block(&[0x10, 0xaa, 0x01, 0x00], &mut out[..4]),
            None
        );

        // Truncating a valid compressed stream at every prefix must either
        // return None or a valid shorter decode, never panic.
        let src: Vec<u8> = (0..8192).map(|i| ((i / 3) ^ (i % 19)) as u8).collect();
        let mut comp = Vec::new();
        assert!(compress_block(&src, &mut comp));
        let mut buf = vec![0u8; src.len()];
        for cut in 1..comp.len() {
            let _ = decompress_block(&comp[..cut], &mut buf);
        }
    }

    #[test]
    fn decompress_throughput_sanity() {
        // 256 KiB realistic mixed block (repeating chunks + literals, ~2.5x ratio).
        let mut src = vec![0u8; 256 * 1024];
        for (i, b) in src.iter_mut().enumerate() {
            *b = if (i % 128) < 96 {
                ((i % 32) as u8).wrapping_mul(7)
            } else {
                ((i.wrapping_mul(2_654_435_761)) >> 24) as u8
            };
        }
        let mut comp = Vec::new();
        assert!(compress_block(&src, &mut comp));
        let ratio = src.len() as f64 / comp.len() as f64;

        let mut dst = vec![0u8; src.len()];
        let iters = 64;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let n = decompress_block(&comp, &mut dst).unwrap();
            assert_eq!(n, src.len());
        }
        let elapsed = t0.elapsed();
        let total_mb = (src.len() * iters) as f64 / (1024.0 * 1024.0);
        let mb_s = total_mb / elapsed.as_secs_f64().max(1e-9);
        assert_eq!(dst, src);
        // Log speed & ratio for test visibility (even in debug builds it's fast).
        eprintln!(
            "lz4 decompress_throughput_sanity: ratio={ratio:.2}x compressed={}B/{}B speed={mb_s:.1} MiB/s ({:.2} ms for {iters}x256KiB)",
            comp.len(),
            src.len(),
            elapsed.as_secs_f64() * 1000.0
        );
    }
}
