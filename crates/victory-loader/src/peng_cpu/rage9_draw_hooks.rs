//! Retail RAGE9 emitters. VICTORY_RAGE9_DRAW_HOOKS=0 leaves all five entries alone.
//! The three graphics functions consume the low lane, compute the high one.
//! Commit lane changes only after the bridge accepts the command.
use super::patch;
mod native;
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use std::time::Instant;

type Emit = unsafe fn(usize, usize, usize, usize, u64, u32, &[u32], &[(u32, u64)], usize) -> bool;
const LANES: [usize; 2] = [0x3fffffdffff, 0x3720002f0ff];
const ROOT: usize = 1 << 38;
const SHARED: usize = 0x700000f0ff;
static FB: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DIRTY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
fn reject(reason: usize) -> bool {
    FB[reason].fetch_add(1, Relaxed);
    false
}
static EMIT: OnceLock<Emit> = OnceLock::new();
static BASE: OnceLock<usize> = OnceLock::new();

pub use native::{Apply, drain as rage9_drain, register_pending_flag as register_drain_flag};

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
    // SAFETY: the broadcast operand is inside the checked image.
    if unsafe { ((base + 0x615c3a0) as *const [usize; 2]).read_unaligned() } != LANES {
        return Err("RAGE9 lane filters differ");
    }
    for (at, len, hash) in SITES
        .map(|(a, b, _, h)| (a, b, h))
        .into_iter()
        .chain(native::HELPERS)
    {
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

static PATHS: [[AtomicU64; 4]; 4] = [const { [const { AtomicU64::new(0) }; 4] }; 4];
static BITS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
static CALLBACKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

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
        let [list, cb, refs, act, dirty, table, state, bridge] =
            FB.each_ref().map(|x| x.swap(0, Relaxed));
        let [gfx, cmp] = DIRTY.each_ref().map(|x| x.swap(0, Relaxed));
        let union = gfx | cmp;
        let [clean, root, post, fallback] = PATHS
            .each_ref()
            .map(|row| row.each_ref().map(|v| v.swap(0, Relaxed)));
        let callbacks = CALLBACKS.each_ref().map(|v| v.swap(0, Relaxed));
        let mut bits: Vec<_> = BITS
            .iter()
            .enumerate()
            .map(|(i, n)| (i, n.swap(0, Relaxed)))
            .filter(|&(_, n)| n != 0)
            .collect();
        bits.sort_unstable_by_key(|&(_, n)| std::cmp::Reverse(n));
        let native = native::NATIVE.each_ref().map(|v| v.swap(0, Relaxed));
        let drained = native::DRAINED.each_ref().map(|v| v.swap(0, Relaxed));
        let saved = native::SAVED.swap(0, Relaxed);
        let unhandled = native::OTHER.each_ref().map(|v| v.swap(0, Relaxed));
        tracing::info!(
            "rage9_draw_hooks: e33e10={a}/{b} 55e800={c}/{d} 55e640={e}/{f} 248ca90={g}/{h} root32={i}/{j} fb_list0={list} fb_cb={cb} fb_ref={refs} fb_act0={act} fb_dirty={dirty} dirty_or={union:#018x} gfx_or={gfx:#018x} compute_or={cmp:#018x} fb_table={table} fb_state={state} fb_bridge={bridge} fast_no_flush={clean:?} fast_bit38={root:?} fast_native_flush={native:?} drained_native={drained:?} root_calls_saved={saved} unhandled={unhandled:x?} fast_post_flush={post:?} fallback={fallback:?} cb_by_site={callbacks:?} fb_dirty_bits={bits:?}"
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
    if site == 4 || fast {
        tally(site, fast);
    }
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
        if list == 0 {
            return reject(0);
        }
        let compute = site == 3;
        let lane = usize::from(compute);
        let pending = word(ctx + 0x20);
        let mut lanes = [
            word(ctx + 0x12520) | (pending & LANES[0]),
            word(ctx + 0x12528) | (pending & LANES[1]),
        ];
        let dirty = lanes[lane];
        // Include callback traffic in the per-bit distribution. A callback can
        // rewrite either dirty lane before the title selects a flush helper.
        if dirty & !ROOT != 0 {
            let mut bits = dirty;
            while bits != 0 {
                BITS[bits.trailing_zeros() as usize].fetch_add(1, Relaxed);
                bits &= bits - 1;
            }
        }
        // The refcount pointer is touched only by the callback.
        if dirty & 0x30000000000 != 0 && word(ctx + 0x122c0) != 0 {
            CALLBACKS[site].fetch_add(1, Relaxed);
            return reject(if word(ctx + 0x12198) == 0 { 2 } else { 1 });
        }
        if dirty & !ROOT != 0 {
            DIRTY[lane].fetch_or(dirty as u64, Relaxed);
            return reject(4);
        }
        if !compute && word(ctx + 0x32148) == 0 {
            return reject(3);
        }
        if (!compute || dirty != 0) && ((ctx + 0x2d920) as *const u32).read_unaligned() != 0 {
            return reject(6);
        }
        let mut slot = 0;
        let mut values: &[u32] = &[];
        if dirty == ROOT {
            let (desc, params, tables, shadow) = if compute {
                let d = word(ctx + 0x10);
                if d == 0
                    || word(ctx + 0x32148) != word(d + 0x120)
                    || word(ctx + 0x32150) != word(d + 0x118)
                {
                    return reject(6);
                }
                (d, 0x108, 0x479e0, 0x475a0)
            } else {
                (word(ctx + 0x12328), 0x50, 0x32180, 0x47a48)
            };
            if desc == 0 {
                return reject(6);
            }
            let param = |i: usize| *((desc + params + i) as *const u8);
            // A missing active table forces a builder call even on a root-only flush.
            if (0..4).any(|i| param(i) != 255 && word(ctx + tables + i * 8) == 0) {
                return reject(5);
            }
            slot = u32::from(param(6));
            let count = usize::from(param(7));
            values = std::slice::from_raw_parts((ctx + shadow) as *const u32, count);
            lanes[lane] = 0;
            lanes[1 - lane] |= SHARED;
        }
        let submit = |sig, buffer, offset| {
            if !emit(site, list, sig, buffer, offset, slot, values, &[], 0) {
                return reject(7);
            }
            PATHS[usize::from(dirty != 0)][site].fetch_add(1, Relaxed);
            if pending != 0 || dirty != 0 {
                ((ctx + 0x12520) as *mut [usize; 2]).write_unaligned(lanes);
                ((ctx + 0x20) as *mut usize).write_unaligned(0);
            }
            if !compute {
                *((ctx + 0x121a4) as *mut u8) = 1;
            }
            true
        };
        if site == 2 {
            return submit(0, 0, arg as u32 as u64);
        }
        if arg == 0 {
            return reject(7);
        }
        let sig = word(base + if site == 3 { 0x75e75f0 } else { 0x75e75f8 });
        if sig == 0 {
            return reject(7);
        }
        let (buffer, offset) = if site == 1 {
            let start = word(base + 0x75df140);
            if start == 0 || arg < start {
                return reject(7);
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
        if buffer == 0 {
            return reject(7);
        }
        submit(sig, buffer, offset)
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

// Rejoin after the title's callback, table builders, pipeline changes and
// active-list check. At these points the original COM arguments are final.
// Never replay the entry after this point, even if the bridge declines.
const POST: [(usize, usize); 4] = [
    (0x4e33f91, 7),
    (0x555e976, 6),
    (0x555e789, 7),
    (0x248cbba, 7),
];

unsafe fn post(
    site: usize,
    list: usize,
    sig: usize,
    buffer: usize,
    offset: u64,
    eligible: bool,
) -> bool {
    // SAFETY: these are the final arguments of a verified list call.
    if let Some(ok) = unsafe { native::submit(site, list, sig, buffer, offset, eligible) } {
        if !ok {
            PATHS[3][site].fetch_add(1, Relaxed);
        }
        tally(site, ok);
        return ok;
    }
    let fast = eligible
        && list != 0
        && EMIT
            .get()
            .is_some_and(|emit| unsafe { emit(site, list, sig, buffer, offset, 0, &[], &[], 0) });
    PATHS[if fast { 2 } else { 3 }][site].fetch_add(1, Relaxed);
    tally(site, fast);
    fast
}

unsafe extern "system" fn indirect<const SITE: usize>(
    list: usize,
    sig: usize,
    max: u32,
    buffer: usize,
    offset: u64,
    count: usize,
    count_offset: u64,
) {
    type Method = unsafe extern "system" fn(usize, usize, u32, usize, u64, usize, u64);
    // SAFETY: the verified call loaded the live list vtable before reaching us.
    unsafe {
        if !post(
            SITE,
            list,
            sig,
            buffer,
            offset,
            max == 1 && count == 0 && count_offset == 0,
        ) {
            let table = *(list as *const usize);
            let method = *((table + 0x1e8) as *const Method);
            method(list, sig, max, buffer, offset, count, count_offset);
        }
    }
}

unsafe extern "system" fn mesh(list: usize, x: u32, y: u32, z: u32) {
    type Method = unsafe extern "system" fn(usize, u32, u32, u32);
    // SAFETY: the original tail jump supplies the list and mesh dimensions.
    unsafe {
        if !post(2, list, 0, 0, u64::from(x), y == 1 && z == 1) {
            let table = *(list as *const usize);
            let method = *((table + 0x408) as *const Method);
            method(list, x, y, z);
        }
    }
}

fn post_code(site: usize, from: usize, target: usize) -> Result<Vec<u8>, &'static str> {
    let len = POST[site].1;
    let call = patch::rel_call(from + len - 5, target)?;
    if site == 2 {
        // lea rax,[rip+disp32] keeps the existing epilogue and jmp rax.
        let mut code = vec![0x48, 0x8d, 0x05];
        code.extend_from_slice(&call[1..]);
        Ok(code)
    } else {
        // Pad before CALL so the return address remains unchanged.
        let mut code = vec![0x90; len - 5];
        code.extend(call);
        Ok(code)
    }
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
        plans.push((at, prefix, patch::rel_jump(base + at, addr)?.to_vec()));
    }
    let targets = [
        indirect::<0> as *const (),
        indirect::<1> as *const (),
        mesh as *const (),
        indirect::<3> as *const (),
    ];
    for (site, (at, len)) in POST.into_iter().enumerate() {
        let mut thunk = vec![0x48, 0xb8];
        thunk.extend((targets[site] as usize).to_le_bytes());
        thunk.extend([0xff, 0xe0]);
        let addr = arena.emit_bytes(&thunk)?;
        // SAFETY: each instruction is inside its fingerprinted emitter.
        let original =
            unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }.to_vec();
        plans.push((at, original, post_code(site, base + at, addr)?));
    }
    if super::switch_on_lookup(
        &|key| std::env::var(key).ok(),
        "VICTORY_RAGE9_NATIVE_FLUSH",
        true,
    ) {
        for (at, original, target) in native::calls() {
            let mut thunk = vec![0x48, 0xb8];
            thunk.extend((target as usize).to_le_bytes());
            thunk.extend([0xff, 0xe0]);
            let addr = arena.emit_bytes(&thunk)?;
            let expected = patch::rel_call(base + at, base + original)?;
            // SAFETY: checked image; validate every call before publishing any patch.
            unsafe {
                patch::check_bytes(base, size, at, &expected)?;
            }
            plans.push((
                at,
                expected.to_vec(),
                patch::rel_call(base + at, addr)?.to_vec(),
            ));
        }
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
            // Exercise the same executable trampoline with a root-only graphics draw.
            unsafe extern "system" fn mesh(
                ctx: usize,
                arg: usize,
                extra: usize,
                site: usize,
                index: usize,
            ) -> bool {
                unsafe fn capture(
                    _: usize,
                    _: usize,
                    _: usize,
                    _: usize,
                    x: u64,
                    slot: u32,
                    values: &[u32],
                    _: &[(u32, u64)],
                    _: usize,
                ) -> bool {
                    x == 8 && slot == 3 && values == [42]
                }
                // SAFETY: test supplies a complete context and descriptor below.
                unsafe { attempt(ctx, arg, extra, site, index, 0, capture) }
            }
            let mut context = vec![0usize; 0x49000 / 8];
            let mut desc = [255u8; 0x60];
            desc[0x56..0x58].copy_from_slice(&[3, 1]);
            context[0x12328 / 8] = desc.as_ptr() as usize;
            context[0x127c8 / 8] = 1;
            context[0x32148 / 8] = 1;
            context[0x47a48 / 8] = 42;
            context[4] = ROOT;
            let mesh_code = stub(2, mesh as *const () as usize, &[0x31, 0xc0, 0xc3]);
            std::ptr::copy_nonoverlapping(mesh_code.as_ptr(), page.add(256), mesh_code.len());
            let draw: unsafe extern "system" fn(usize, usize, usize, usize) -> bool =
                std::mem::transmute(page.add(256));
            assert!(draw(context.as_mut_ptr() as usize, 8, 0, 0));
            assert_eq!(context[4], 0);
            assert_eq!(context[0x12528 / 8], SHARED);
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
    fn post_calls_preserve_return_addresses_and_mesh_tail_target() {
        for (site, (at, len)) in POST.into_iter().enumerate() {
            let (start, size, _, _) = SITES[site];
            assert!(at >= start && at + len <= start + size);
            for target in [at - 1000, at + 1000] {
                let code = post_code(site, at, target).unwrap();
                assert_eq!(code.len(), len);
                if site == 2 {
                    assert_eq!(&code[..3], &[0x48, 0x8d, 0x05]);
                } else {
                    assert_eq!(code[len - 5], 0xe8);
                }
                let rel = i32::from_le_bytes(code[len - 4..].try_into().unwrap());
                assert_eq!((at + len).wrapping_add_signed(rel as isize), target);
            }
        }
    }

    #[test]
    fn post_rejection_forwards_original_arguments_once() {
        static CALLS: AtomicU64 = AtomicU64::new(0);
        extern "system" fn original(
            _: usize,
            sig: usize,
            max: u32,
            buf: usize,
            off: u64,
            count: usize,
            end: u64,
        ) {
            if (sig, max, buf, off, count, end) == (11, 2, 33, 1 << 40, 55, 66) {
                CALLS.fetch_add(1, Relaxed);
            }
        }
        extern "system" fn original_mesh(_: usize, x: u32, y: u32, z: u32) {
            if (x, y, z) == (7, 8, 9) {
                CALLS.fetch_add(10, Relaxed);
            }
        }
        let mut table = [0usize; 130];
        table[0x1e8 / 8] = original as *const () as usize;
        table[0x408 / 8] = original_mesh as *const () as usize;
        let ptr = table.as_ptr();
        let list = &ptr as *const _ as usize;
        // SAFETY: fake list contains ABI-compatible methods at both offsets.
        unsafe {
            indirect::<0>(list, 11, 2, 33, 1 << 40, 55, 66);
            mesh(list, 7, 8, 9);
        }
        assert_eq!(CALLS.load(Relaxed), 11);
    }

    #[test]
    fn guard_and_shadow_parity() {
        unsafe fn fake(
            site: usize,
            list: usize,
            sig: usize,
            buf: usize,
            off: u64,
            slot: u32,
            values: &[u32],
            _: &[(u32, u64)],
            _: usize,
        ) -> bool {
            if !values.is_empty() {
                assert_eq!(slot, 5);
                assert_eq!(values, &[0, 0, 123]);
            }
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
            for at in [0x20, 0x12520, 0x2d920, 0x32148, 0x127c8] {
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
            let mut desc = [0xffu8; 0x130];
            desc[0x56..0x58].copy_from_slice(&[5, 3]);
            data[0x12328 / 8] = desc.as_ptr() as usize;
            data[0x12198 / 8] = 1;
            data[0x122c0 / 8] = 1;
            data[0x12528 / 8] = 1 << 50;
            data[4] |= 1 << 17;
            assert!(!attempt(ctx, 24, 0, 2, 0, base, fake));
            assert_eq!(data[4], ROOT | (1 << 17));
            assert!(attempt(ctx, 23, 0, 2, 0, base, fake));
            assert_eq!(data[0x12528 / 8], SHARED | (1 << 50) | (1 << 17));
            assert_eq!(data[0x12520 / 8], 0);
            assert_eq!(data[4], 0);
            desc[0x10e..0x110].copy_from_slice(&[5, 3]);
            data[2] = desc.as_ptr() as usize;
            data[0x32148 / 8] = usize::MAX;
            data[0x32150 / 8] = usize::MAX;
            data[0x475a8 / 8] = 123;
            data[0x12528 / 8] = ROOT;
            data[0x12520 / 8] = 1 << 48;
            assert!(attempt(
                ctx,
                wrapper.as_ptr() as usize,
                0xfffffffe,
                3,
                0,
                base,
                fake
            ));
            assert_eq!(data[0x12520 / 8], SHARED | (1 << 48));
            assert_eq!(data[0x12528 / 8], 0);
            assert!(attempt(ctx, arg, 1, 4, 2, base, fake));
            assert_eq!(data[4], 0);
        }
    }
}
