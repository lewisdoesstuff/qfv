//! Retail RAGE9 emitters. VICTORY_RAGE9_DRAW_HOOKS=0 leaves all five entries alone.
//! The three graphics functions consume the low lane, compute the high one.
//! Require both clear, so neither the masked broadcast nor clearing +20 changes state.
use super::patch;
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use std::time::Instant;

type Emit = unsafe fn(usize, usize, usize, usize, u64) -> bool;
static EMIT: OnceLock<Emit> = OnceLock::new();
static BASE: OnceLock<usize> = OnceLock::new();

/// Called before title installation by the host.
pub fn register(emit: Emit) {
    let _ = EMIT.set(emit);
}

// RVA, verified length, whole-instruction prefix length, FNV-1a fingerprint.
// Build identity is checked separately by peng_cpu. No prefix is RIP relative.
const SITES: [(usize, usize, usize, u64); 5] = [
    (0x4e33e10, 497, 6, 0xeaac25f2cf9773d5),
    (0x555e800, 475, 6, 0xd4c18b551c5a2253),
    (0x555e640, 435, 5, 0xfe0a2043d4bad774),
    (0x248ca90, 322, 6, 0x490d9dfd935aad72),
    (0x4da1210, 80, 5, 0x222c02f9c5cae807),
];

pub(super) unsafe fn verify(base: usize, size: usize) -> Result<(), &'static str> {
    if size < 0x75e7600 {
        return Err("short RAGE9 image");
    }
    for (at, len, _, hash) in SITES {
        // SAFETY: all spans end before the final signature slot checked above.
        let bytes = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
        if bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        }) != hash
        {
            return Err("RAGE9 emitter differs");
        }
    }
    Ok(())
}

fn tally(site: usize, fast: bool) {
    static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static START: OnceLock<Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let n = COUNTS[2 * site + usize::from(!fast)].fetch_add(1, Relaxed);
    if n & 4095 != 0 {
        return;
    }
    let now = START.get_or_init(Instant::now).elapsed().as_secs() / 10;
    if now > LAST.load(Relaxed) && LAST.fetch_max(now, Relaxed) < now {
        let [a, b, c, d, e, f, g, h, i, j] = COUNTS.each_ref().map(|x| x.swap(0, Relaxed));
        tracing::info!(
            "rage9_draw_hooks: e33e10={a}/{b} 55e800={c}/{d} 55e640={e}/{f} 248ca90={g}/{h} root32={i}/{j}"
        );
    }
}

unsafe extern "system" fn probe(
    ctx: usize,
    arg: usize,
    extra: usize,
    site: usize,
    index: usize,
) -> bool {
    // SAFETY: installed only at the fingerprinted Win64 entries.
    let fast = unsafe {
        attempt(
            ctx,
            arg,
            extra,
            site,
            index,
            *BASE.get().unwrap(),
            *EMIT.get().unwrap(),
        )
    };
    tally(site, fast);
    fast
}

unsafe fn attempt(
    ctx: usize,
    arg: usize,
    extra: usize,
    site: usize,
    index: usize,
    base: usize,
    emit: Emit,
) -> bool {
    if ctx == 0 {
        return false;
    }
    // SAFETY: title supplies the live context, resource wrapper and setter source;
    // globals are in the verified mapped image. The recording thread owns ctx.
    unsafe {
        let word = |addr: usize| (addr as *const usize).read_unaligned();
        // 4da1140 packs the word after TLS init. Its helper compares shadow data,
        // not COM state. Reproduce only count=1 and byte-sized indices. Keep bit 38
        // for the original state flush, including propagation to the other lane.
        if site == 4 {
            if extra as u32 != 1 || index as u32 > 255 || arg == 0 {
                return false;
            }
            let dst = (ctx + 0x47a48 + 4 * (index as u32 as usize)) as *mut u32;
            let value = (arg as *const u32).read_unaligned();
            if dst.read_unaligned() != value {
                dst.write_unaligned(value);
                *((ctx + 0x24) as *mut u8) |= 0x40;
            }
            return true;
        }
        let list = word(ctx + 0x127c8);
        if list == 0
            || word(ctx + 0x20) != 0
            || word(ctx + 0x12520) != 0
            || word(ctx + 0x12528) != 0
            || word(ctx + 0x122c0) != 0
            || word(ctx + 0x12198) != 0
            || ((ctx + 0x12780 + 0x1b1a0) as *const u32).read_unaligned() != 0
            || word(ctx + 0x32148) == 0
        {
            return false;
        }
        if site == 2 {
            return emit(site, list, 0, 0, arg as u32 as u64);
        }
        if arg == 0 {
            return false;
        }
        let sig = word(base + if site == 3 { 0x75e75f0 } else { 0x75e75f8 });
        if sig == 0 {
            return false;
        }
        let (buffer, offset) = if site == 1 {
            let start = word(base + 0x75df140);
            if start == 0 || arg < start {
                return false;
            }
            (word(base + 0x75df108), (arg - start) as u64)
        } else {
            let flags = ((arg + 0x10) as *const u16).read_unaligned();
            let bias = if flags & 0x2040 != 0 {
                ((arg + 0x14) as *const u32).read_unaligned()
            } else {
                0
            };
            (word(arg + 0x20), u64::from(bias.wrapping_add(extra as u32)))
        };
        buffer != 0 && emit(site, list, sig, buffer, offset)
    }
}

// Save the four integer arguments. A copy of R9 serves as probe's fifth
// argument above its 32-byte home area. Restore all arguments before replay.
fn stub(site: usize, probe: usize, prefix: &[u8]) -> Vec<u8> {
    let mut v = vec![
        0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x89, 0x4c, 0x24,
        0x20, // fifth arg
        0x41, 0xb9,
    ];
    v.extend((site as u32).to_le_bytes());
    v.extend([0x48, 0xb8]);
    v.extend(probe.to_le_bytes());
    v.extend([
        0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x84, 0xc0, 0x74,
        1, 0xc3,
    ]);
    v.extend(prefix);
    v
}

pub(super) unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: the caller maps the image exclusively through installation.
    unsafe { verify(base, size)? };
    EMIT.get().ok_or("missing GPU bridge")?;
    BASE.set(base).map_err(|_| "already installed")?;
    let mut plans = Vec::new();
    for (site, (at, _, len, _)) in SITES.into_iter().enumerate() {
        // SAFETY: verified image, only position-independent register pushes displaced.
        let prefix = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }.to_vec();
        let mut code = stub(site, probe as *const () as usize, &prefix);
        let end = code.len();
        code.extend([0; 5]);
        let addr = arena.emit_bytes(&code)?;
        let back = patch::rel_jump(addr + end, base + at + len)?;
        // SAFETY: final five bytes in the just-reserved writable stub.
        unsafe { std::ptr::copy_nonoverlapping(back.as_ptr(), (addr + end) as *mut u8, 5) };
        plans.push((at, prefix, patch::rel_jump(base + at, addr)?));
    }
    for (at, prefix, jump) in plans {
        // SAFETY: checked entry and no running title threads.
        unsafe { patch::write_in_place(base, size, at, &prefix, &jump)? }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn switches() {
        for value in ["0", "off", "false"] {
            assert!(
                !super::super::Enabled::from_lookup(
                    |k| (k == "VICTORY_RAGE9_DRAW_HOOKS").then(|| value.to_string())
                )
                .unwrap()
                .rage9_draw_hooks
            );
        }
    }
    #[test]
    fn executable_stub_restores_arguments_and_stack() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
            fn VirtualFree(addr: *mut u8, len: usize, kind: u32) -> i32;
        }
        unsafe extern "system" fn check(
            a: usize,
            b: usize,
            c: usize,
            site: usize,
            d: usize,
        ) -> bool {
            (a, b, c, site, d) == (11, 22, 33, 4, 44)
        }
        unsafe extern "system" fn original(
            a: usize,
            b: usize,
            c: usize,
            d: usize,
            e: usize,
        ) -> usize {
            a + 10 * b + 100 * c + 1000 * d + 10000 * e
        }
        // SAFETY: page contains a Win64 stub tail-jumping to an ABI-matched function.
        unsafe {
            let page = VirtualAlloc(std::ptr::null_mut(), 4096, 0x3000, 0x40);
            assert!(!page.is_null());
            let mut code = stub(4, check as *const () as usize, &[0x48, 0xb8]);
            code.extend((original as *const () as usize).to_le_bytes());
            code.extend([0xff, 0xe0]);
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            let run: unsafe extern "system" fn(usize, usize, usize, usize, usize) -> usize =
                std::mem::transmute(page);
            assert_eq!(run(11, 22, 33, 44, 55) & 255, 1);
            assert_eq!(run(11, 22, 33, 45, 55), original(11, 22, 33, 45, 55));
            assert_ne!(VirtualFree(page, 0, 0x8000), 0);
        }
    }
    #[test]
    fn guard_and_shadow_parity() {
        unsafe fn fake(site: usize, list: usize, sig: usize, buf: usize, off: u64) -> bool {
            matches!(
                (site, list, sig, buf, off),
                (2, 7, 0, 0, 23) | (0 | 3, 7, 8, 9, 3) | (1, 7, 8, 9, 64)
            )
        }
        let mut data = vec![0usize; 0x49000 / 8];
        let ctx = data.as_mut_ptr() as usize;
        data[0x127c8 / 8] = 7;
        data[0x32148 / 8] = 1;
        let mut globals = vec![0usize; 0x9000 / 8];
        let base = globals.as_mut_ptr() as usize - 0x75df000;
        globals[0x140 / 8] = 100;
        globals[0x108 / 8] = 9;
        globals[0x85f0 / 8] = 8;
        globals[0x85f8 / 8] = 8;
        let wrapper = [0usize, 0, 0x0000000500002040, 0, 9];
        // SAFETY: synthetic buffers cover every accessed offset.
        unsafe {
            assert!(attempt(ctx, 23, 0, 2, 0, base, fake));
            for at in [
                0x20, 0x12520, 0x12528, 0x12198, 0x122c0, 0x2d920, 0x32148, 0x127c8,
            ] {
                data[at / 8] ^= if at == 0x127c8 { 7 } else { 1 };
                assert!(!attempt(ctx, 23, 0, 2, 0, base, fake));
                data[at / 8] ^= if at == 0x127c8 { 7 } else { 1 };
            }
            for site in [0, 3] {
                assert!(attempt(
                    ctx,
                    wrapper.as_ptr() as usize,
                    0xfffffffe,
                    site,
                    0,
                    base,
                    fake
                ));
            }
            assert!(attempt(ctx, 164, 0, 1, 0, base, fake));
            assert!(!attempt(ctx, 99, 0, 1, 0, base, fake));
            let val = 123u32;
            let arg = &val as *const _ as usize;
            assert!(!attempt(ctx, arg, 2, 4, 2, base, fake));
            assert!(attempt(ctx, arg, 1, 4, 2, base, fake));
            assert_eq!(data[0x47a50 / 8], 123);
            assert_eq!(data[4], 1 << 38);
            assert!(!attempt(ctx, 23, 0, 2, 0, base, fake));
            data[4] = 0;
            assert!(attempt(ctx, arg, 1, 4, 2, base, fake));
            assert_eq!(data[4], 0);
        }
    }
}
