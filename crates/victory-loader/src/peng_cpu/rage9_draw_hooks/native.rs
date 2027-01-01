//! Replace only the root portion of a verified flush. The caller still owns
//! callback/refcount handling, pipeline setup and cross-lane propagation.
use super::*;
use std::cell::Cell;

type Flush = unsafe extern "system" fn(usize, usize);
type Compute = unsafe extern "system" fn(usize);
type Allocate = unsafe extern "system" fn(usize, *mut usize, u32);
type Build = unsafe extern "system" fn(usize, usize, usize);

pub(super) const HELPERS: [(usize, usize, u64); 3] = [
    (0x32130, 1005, 0xa7172cbcc3af80c0),
    (0x32520, 3936, 0xcf126b203d72900a),
    // Exclude the independently patched prefetch prologue.
    (0x248c2b7, 1004, 0x1b135ba5e601f6af),
];

pub(super) fn calls() -> [(usize, usize, *const ()); 8] {
    [
        (0x4e33fd2, 0x32130, graphics as *const ()),
        (0x555e9b4, 0x32130, graphics as *const ()),
        (0x555e7c5, 0x32130, graphics as *const ()),
        (0x4e33f2c, 0x32520, full as *const ()),
        (0x555e91c, 0x32520, full as *const ()),
        (0x555e73b, 0x32520, full as *const ()),
        (0x33468, 0x32130, nested as *const ()),
        (0x248cb73, 0x248c2a0, compute as *const ()),
    ]
}

thread_local! {
 // Full flush also has non-emitter callers. Only its final root call may
 // defer, and only inside one of the three verified emitter calls.
 static FULL:Cell<usize>=const {Cell::new(0)};
 static PENDING:Cell<Option<Batch>>=const {Cell::new(None)};
}
pub(super) static NATIVE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static SAVED: AtomicU64 = AtomicU64::new(0);
pub(super) static OTHER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Default)]
struct Batch {
    list: usize,
    compute: bool,
    roots: [(u32, u64); 20],
    len: usize,
    tables: usize,
    srvs: usize,
    slot: u32,
    addr: usize,
    count: usize,
}

impl Batch {
    fn push(&mut self, slot: u32, value: usize) {
        self.roots[self.len] = (slot, value as u64);
        self.len += 1;
    }
    // SAFETY: list and context live through the immediately following draw.
    unsafe fn replay(&self) {
        type Set = unsafe extern "system" fn(usize, u32, u64);
        type Constants = unsafe extern "system" fn(usize, u32, u32, usize, u32);
        // SAFETY: verified QFV list layout. No descriptor is allocated twice.
        unsafe {
            let vt = *(self.list as *const usize);
            let delta = usize::from(self.compute) * 8;
            for (i, &(slot, value)) in self.roots[..self.len].iter().enumerate() {
                let offset = if i < self.tables {
                    0x120
                } else if i < self.srvs {
                    0x160
                } else {
                    0x170
                };
                let set = *((vt + offset - delta) as *const Set);
                set(self.list, slot, value);
            }
            if self.count != 0 {
                let set = *((vt + 0x140 - delta) as *const Constants);
                set(self.list, self.slot, self.count as u32, self.addr, 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn table_groups_rebind_views_constants_and_preserve_other_lane() {
        for compute in [false, true] {
            let mut data = vec![0usize; 0x49000 / 8];
            let ctx = data.as_mut_ptr() as usize;
            let list = [0usize; 8];
            let mut desc = [0u8; 0x130];
            let (params, cache, views, shadow, rebind) = if compute {
                (0x108, 0x479e0, 0xdac0, 0x475a0, 17)
            } else {
                (0x50, 0x32180, 0xda40, 0x47a48, 16)
            };
            desc[params..params + 12].copy_from_slice(&[2, 3, 4, 5, 0, 0, 9, 2, 6, 2, 8, 1]);
            data[0x127c8 / 8] = list.as_ptr() as usize;
            data[if compute { 2 } else { 0x12328 / 8 }] = desc.as_ptr() as usize;
            if !compute {
                data[0x32148 / 8] = 1;
            }
            data[views / 8] = 101;
            data[views / 8 + 1] = 102;
            data[views / 8 + 8] = 103;
            for bit in [0, 4, 12] {
                for i in 0..4 {
                    for j in 0..4 {
                        data[cache / 8 + j] = 10 + j;
                        data[0x32160 / 8 + j] = 20 + j;
                    }
                    let dirty = ROOT | (1 << 36) | (1 << 37) | (1 << rebind) | (1 << (bit + i));
                    data[0x12528 / 8] = dirty;
                    data[0x12520 / 8] = 1 << 51;
                    // SAFETY: synthetic list, descriptor and all context spans are live.
                    // Every table has a supplied handle so no title allocator can run.
                    assert!(unsafe { prepare(ctx, dirty, compute, 0) });
                    let b = PENDING.take().unwrap();
                    assert_eq!((b.tables, b.srvs, b.len), (4, 6, 7));
                    for j in 0..4 {
                        let expected = if j == i { 20 + j } else { 10 + j };
                        assert_eq!(data[cache / 8 + j], expected);
                        assert_eq!(b.roots[j], ((j + 2) as u32, expected as u64));
                    }
                    assert_eq!(&b.roots[4..7], &[(6, 101), (7, 102), (8, 103)]);
                    assert_eq!((b.slot, b.addr, b.count), (9, ctx + shadow, 2));
                    assert_eq!(data[0x12520 / 8], 1 << 51);
                }
            }
            data[0x2d920 / 8] = 1;
            // SAFETY: same synthetic context, pending work must reject before mutation.
            assert!(!unsafe { prepare(ctx, ROOT, compute, 0) });
            assert!(PENDING.take().is_none());
        }
    }
}

pub(super) unsafe fn submit(
    site: usize,
    list: usize,
    sig: usize,
    buffer: usize,
    offset: u64,
    eligible: bool,
) -> Option<bool> {
    let b = PENDING.take()?;
    // SAFETY: no intervening title calls on this suffix except the checked
    // empty pending-list helper. Constants point into the live context.
    unsafe {
        let values = if b.count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(b.addr as *const u32, b.count)
        };
        let ok = eligible
            && list == b.list
            && b.compute == (site == 3)
            && EMIT.get().is_some_and(|emit| {
                emit(
                    site,
                    list,
                    sig,
                    buffer,
                    offset,
                    b.slot,
                    values,
                    &b.roots[..b.len],
                    b.tables,
                )
            });
        if ok {
            NATIVE[site].fetch_add(1, Relaxed);
            SAVED.fetch_add((b.len + usize::from(b.count != 0)) as u64, Relaxed);
        } else {
            b.replay();
        }
        Some(ok)
    }
}

unsafe extern "system" fn full(ctx: usize, dirty: usize) {
    let old = FULL.replace(ctx);
    // SAFETY: verified original call ABI. Retain all PSO and IA state work.
    unsafe {
        let run: Flush = std::mem::transmute(*BASE.get().unwrap() + 0x32520);
        run(ctx, dirty);
    }
    FULL.set(old);
}
unsafe extern "system" fn nested(ctx: usize, dirty: usize) {
    // SAFETY: same ABI as the tail of the full flush.
    unsafe {
        if FULL.get() == ctx {
            graphics(ctx, dirty)
        } else {
            let run: Flush = std::mem::transmute(*BASE.get().unwrap() + 0x32130);
            run(ctx, dirty);
        }
    }
}
unsafe extern "system" fn graphics(ctx: usize, dirty: usize) {
    // SAFETY: called at a verified graphics flush call.
    unsafe {
        let base = *BASE.get().unwrap();
        if !prepare(ctx, dirty, false, base) {
            OTHER[0].fetch_or(dirty as u64, Relaxed);
            let run: Flush = std::mem::transmute(base + 0x32130);
            run(ctx, dirty);
        }
    }
}
unsafe extern "system" fn compute(ctx: usize) {
    // SAFETY: called at the verified compute flush call.
    unsafe {
        let base = *BASE.get().unwrap();
        let dirty = word(ctx + 0x12528);
        if !prepare(ctx, dirty, true, base) {
            OTHER[1].fetch_or(dirty as u64, Relaxed);
            let run: Compute = std::mem::transmute(base + 0x248c2a0);
            run(ctx);
        } else {
            *((ctx + 0x12528) as *mut usize) = 0;
        }
    }
}
unsafe fn word(p: usize) -> usize {
    // SAFETY: caller supplies a readable context, descriptor or image field.
    unsafe { (p as *const usize).read_unaligned() }
}
unsafe fn prepare(ctx: usize, dirty: usize, compute: bool, base: usize) -> bool {
    // SAFETY: caller verified helper bodies and owns the live recording context.
    unsafe {
        let list = word(ctx + 0x127c8);
        let empty = || *((ctx + 0x2d920) as *const u32) == 0;
        if list == 0 || !empty() || word(list + 0x18) < word(list + 0x30) {
            return false;
        }
        let (d, params, records, cache, views, shadow, rebind) = if compute {
            let d = word(ctx + 0x10);
            if d == 0
                || word(ctx + 0x32148) != word(d + 0x120)
                || word(ctx + 0x32150) != word(d + 0x118)
            {
                return false;
            }
            (d, 0x108, 0xe8, 0x479e0, 0xdac0, 0x475a0, 1 << 17)
        } else {
            if word(ctx + 0x32148) == 0 {
                return false;
            }
            (
                word(ctx + 0x12328),
                0x50,
                0x30,
                0x32180,
                0xda40,
                0x47a48,
                1 << 16,
            )
        };
        if d == 0 {
            return false;
        }
        let param = |i: usize| *((d + params + i) as *const u8);
        if param(9) > 8 || param(11) > 8 {
            return false;
        }
        let mut b = Batch {
            list,
            compute,
            ..Default::default()
        };
        let mask = || if compute { word(ctx + 0x12528) } else { dirty };
        for i in 0..4 {
            if param(i) == 255 {
                continue;
            }
            let at = ctx + cache + i * 8;
            let cached = word(at);
            if mask() & (0x1011 << i) == 0 && cached != 0 {
                if mask() & rebind != 0 {
                    b.push(param(i).into(), cached);
                }
                continue;
            }
            let mut handle = word(ctx + 0x32160 + i * 8);
            if handle == 0 {
                let record = word(d + records + i * 8);
                let count = *((record + 8) as *const u16);
                if !compute && count == 0 {
                    continue;
                }
                // Use the installed allocator and builder1 entry, including descriptor
                // registration, CBV hooks and any ring rollover. No list lock held here.
                let alloc: Allocate = std::mem::transmute(base + 0x2484aa0);
                let build: Build = std::mem::transmute(base + 0x4d9efc0);
                alloc(ctx + 0x12780, &mut handle, u32::from(count));
                build(ctx, record, handle);
                handle = handle.wrapping_add(word(base + 0x75e73b0));
            }
            *(at as *mut usize) = handle;
            b.push(param(i).into(), handle);
        }
        b.tables = b.len;
        for group in 0..2 {
            if mask() & (1 << (36 + group)) != 0 {
                let first = u32::from(param(8 + group * 2));
                for i in 0..usize::from(param(9 + group * 2)) {
                    b.push(first + i as u32, word(ctx + views + group * 64 + i * 8));
                }
            }
            if group == 0 {
                b.srvs = b.len;
            }
        }
        if mask() & ROOT != 0 {
            b.slot = param(6).into();
            b.count = param(7).into();
            b.addr = ctx + shadow;
        }
        // If a builder queued work or the draw will be suppressed, apply the
        // roots now. Never leave a deferred batch across an arbitrary title call.
        if !empty() || word(ctx + 0x127c8) != list || (!compute && word(ctx + 0x32148) == 0) {
            b.replay();
        } else {
            PENDING.set(Some(b));
        }
        true
    }
}
