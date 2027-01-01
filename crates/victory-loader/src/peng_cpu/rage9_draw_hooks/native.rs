//! Replace the root portion of all 16 verified RAGE9 flush call sites (13
//! graphics `0x32130` callers + 3 compute `0x248c2a0` callers). Batches root
//! tables, root SRVs/UAVs, and root32 constants into TLS and drains them under
//! the single Vulkan `Recorder` lock of the immediately following draw/dispatch.
use super::*;
use std::cell::Cell;

type Flush = unsafe extern "system" fn(usize, usize);
type Compute = unsafe extern "system" fn(usize);
type Allocate = unsafe extern "system" fn(usize, *mut usize, u32);
type Build = unsafe extern "system" fn(usize, usize, usize);
pub type Apply = unsafe fn(*mut (), bool, &[(u32, u64)], usize, u32, &[u32]);

const MAX_CONST_DWORDS: usize = 64;

pub(super) const HELPERS: [(usize, usize, u64); 3] = [
    (0x32130, 1005, 0xa7172cbcc3af80c0),
    (0x32520, 3936, 0xcf126b203d72900a),
    // Exclude the independently patched prefetch prologue.
    (0x248c2b7, 1004, 0x1b135ba5e601f6af),
];

/// Every verified call to `0x32130` (13 graphics sites, including `0x33468` at
/// the tail of `0x32520`) and `0x248c2a0` (3 compute sites: `0x248ca90`,
/// `0x56b02` direct `Dispatch`, and `0x248ccc3` global compute indirect).
pub(super) fn calls() -> [(usize, usize, *const ()); 16] {
    [
        // Graphics mesh/indirect emitters + tail of full flush 0x32520
        (0x4e33fd2, 0x32130, graphics as *const ()),
        (0x555e9b4, 0x32130, graphics as *const ()),
        (0x555e7c5, 0x32130, graphics as *const ()),
        (0x33468, 0x32130, graphics as *const ()),
        // Graphics direct DrawInstanced / DrawIndexedInstanced / Draw indirect emitters
        (0xbfdbb, 0x32130, graphics as *const ()),
        (0xbfe18, 0x32130, graphics as *const ()),
        (0xbfeb4, 0x32130, graphics as *const ()),
        (0x274886, 0x32130, graphics as *const ()),
        (0x248cf36, 0x32130, graphics as *const ()),
        (0x248d137, 0x32130, graphics as *const ()),
        (0x248d2e0, 0x32130, graphics as *const ()),
        (0x248d487, 0x32130, graphics as *const ()),
        (0x248d630, 0x32130, graphics as *const ()),
        // Compute indirect (0x248ca90), direct Dispatch (0x56b02), global compute indirect
        (0x248cb73, 0x248c2a0, compute as *const ()),
        (0x56b02, 0x248c2a0, compute as *const ()),
        (0x248ccc3, 0x248c2a0, compute as *const ()),
    ]
}

thread_local! {
    static PENDING: Cell<Option<Batch>> = const { Cell::new(None) };
}
static SET_PENDING: OnceLock<fn(usize)> = OnceLock::new();
pub(super) static NATIVE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static DRAINED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(super) static SAVED: AtomicU64 = AtomicU64::new(0);
pub(super) static OTHER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Registers the host callback that mirrors the current thread's pending list
/// pointer (`0` when empty) so `victory-gpu::list::vk_side` avoids indirect
/// calls when no batch is queued.
pub fn register_pending_flag(set_pending: fn(usize)) {
    let _ = SET_PENDING.set(set_pending);
}

#[inline]
fn note_pending(list: usize) {
    if let Some(f) = SET_PENDING.get() {
        f(list);
    }
}

#[inline]
fn take_pending() -> Option<Batch> {
    let b = PENDING.take();
    if b.is_some() {
        note_pending(0);
    }
    b
}

struct Batch {
    list: usize,
    compute: bool,
    roots: [(u32, u64); 20],
    len: usize,
    tables: usize,
    srvs: usize,
    slot: u32,
    vals: [u32; MAX_CONST_DWORDS],
    count: usize,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            list: 0,
            compute: false,
            roots: [(0, 0); 20],
            len: 0,
            tables: 0,
            srvs: 0,
            slot: 0,
            vals: [0; MAX_CONST_DWORDS],
            count: 0,
        }
    }
}

impl Batch {
    fn push(&mut self, slot: u32, value: usize) {
        self.roots[self.len] = (slot, value as u64);
        self.len += 1;
    }

    // SAFETY: list is alive on the recording thread and no lock on `list` is held.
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
                set(
                    self.list,
                    self.slot,
                    self.count as u32,
                    self.vals.as_ptr() as usize,
                    0,
                );
            }
        }
    }
}

/// Drains any pending batched root updates for the current thread.
///
/// When `target_list != 0` and matches the pending batch's list, applies the
/// roots directly onto `side` under the caller's existing Vulkan list lock.
/// Otherwise (when called with `target_list == 0` before locking a different
/// list), replays the pending batch onto its original list via COM.
///
/// # Safety
/// When `target_list != 0`, `side` must be a valid exclusive pointer to
/// `target_list`'s Vulkan `Side` and `apply` must match its type. When
/// `target_list == 0`, no lock on the pending batch's list may be held.
pub unsafe fn drain(target_list: usize, side: *mut (), apply: Apply) {
    let Some(b) = take_pending() else {
        return;
    };
    if target_list != 0 && b.list == target_list && !side.is_null() {
        // SAFETY: caller holds exclusive lock on `target_list`'s `Side`.
        unsafe {
            apply(
                side,
                b.compute,
                &b.roots[..b.len],
                b.tables,
                b.slot,
                &b.vals[..b.count],
            );
        }
        DRAINED[usize::from(b.compute)].fetch_add(1, Relaxed);
        SAVED.fetch_add((b.len + usize::from(b.count != 0)) as u64, Relaxed);
    } else {
        // SAFETY: no lock is held on `b.list` (and `PENDING` is already empty).
        unsafe { b.replay() };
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
    let b = take_pending()?;
    // SAFETY: `b.vals` is a self-contained copy; `list` is live on this thread.
    unsafe {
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
                    &b.vals[..b.count],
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

unsafe extern "system" fn graphics(ctx: usize, dirty: usize) {
    // SAFETY: called at a verified graphics flush call (`0x32130`).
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
    // SAFETY: called at a verified compute flush call (`0x248c2a0`).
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
        if let Some(old) = take_pending() {
            old.replay();
        }
        let list = word(ctx + 0x127c8);
        let empty = || *((ctx + 0x2d920) as *const u32) == 0;
        if list == 0 || !empty() || word(list + 0x18) < word(list + 0x30) {
            return false;
        }
        let (d, params, records, cache, views, shadow, rebind) = if compute {
            let d = word(ctx + 0x10);
            if d == 0 {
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
        if param(9) > 8 || param(11) > 8 || usize::from(param(7)) > MAX_CONST_DWORDS {
            return false;
        }
        if compute {
            let pso = word(d + 0x120);
            let need_pso = word(ctx + 0x32148) != pso
                && (word(d + 0x50) & 0x300000000000000) != 0x200000000000000;
            if need_pso && pso == 0 {
                return false;
            }
            if need_pso {
                *((ctx + 0x32148) as *mut usize) = pso;
                std::ptr::copy_nonoverlapping(
                    (pso + 0x10) as *const u8,
                    (list + 0x544) as *mut u8,
                    32,
                );
                let vt = word(list);
                let set_pso: unsafe extern "system" fn(usize, usize) =
                    std::mem::transmute(word(vt + 0xc8));
                set_pso(list, pso);
                *((ctx + 0x123b0) as *mut usize) = 0;
                *((ctx + 0x12520) as *mut usize) = LANES[0];
            }
            let rs = word(d + 0x118);
            if word(ctx + 0x32150) != rs {
                let vt = word(list);
                let set_rs: unsafe extern "system" fn(usize, usize) =
                    std::mem::transmute(word(vt + 0x108));
                set_rs(list, rs);
                *((ctx + 0x32150) as *mut usize) = word(d + 0x118);
                *((ctx + 0x1252c) as *mut u8) |= 0x70;
            }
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
            let count = usize::from(param(7));
            b.slot = param(6).into();
            b.count = count;
            if count != 0 {
                std::ptr::copy_nonoverlapping(
                    (ctx + shadow) as *const u32,
                    b.vals.as_mut_ptr(),
                    count,
                );
            }
        }
        // If a builder queued work or the draw will be suppressed, apply the
        // roots now. Never leave a deferred batch across an arbitrary title call.
        if !empty() || word(ctx + 0x127c8) != list || (!compute && word(ctx + 0x32148) == 0) {
            b.replay();
        } else {
            PENDING.set(Some(b));
            note_pending(list);
        }
        true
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
            let list = [0usize; 192];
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
            let shadow_u32 =
                unsafe { std::slice::from_raw_parts_mut((ctx + shadow) as *mut u32, 2) };
            shadow_u32[0] = 0x11223344;
            shadow_u32[1] = 0x55667788;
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
                    let b = take_pending().unwrap();
                    assert_eq!((b.tables, b.srvs, b.len), (4, 6, 7));
                    for j in 0..4 {
                        let expected = if j == i { 20 + j } else { 10 + j };
                        assert_eq!(data[cache / 8 + j], expected);
                        assert_eq!(b.roots[j], ((j + 2) as u32, expected as u64));
                    }
                    assert_eq!(&b.roots[4..7], &[(6, 101), (7, 102), (8, 103)]);
                    assert_eq!((b.slot, b.count), (9, 2));
                    assert_eq!(&b.vals[..2], &[0x11223344, 0x55667788]);
                    assert_eq!(data[0x12520 / 8], 1 << 51);
                }
            }
            data[0x2d920 / 8] = 1;
            // SAFETY: same synthetic context, pending work must reject before mutation.
            assert!(!unsafe { prepare(ctx, ROOT, compute, 0) });
            assert!(take_pending().is_none());
        }
    }

    #[test]
    fn compute_pso_and_root_sig_change_updates_context_and_drains() {
        static PSO_SEEN: AtomicU64 = AtomicU64::new(0);
        static RS_SEEN: AtomicU64 = AtomicU64::new(0);
        unsafe extern "system" fn fake_pso(_list: usize, pso: usize) {
            PSO_SEEN.store(pso as u64, Relaxed);
        }
        unsafe extern "system" fn fake_rs(_list: usize, rs: usize) {
            RS_SEEN.store(rs as u64, Relaxed);
        }
        let mut vt = [0usize; 64];
        vt[0xc8 / 8] = fake_pso as *const () as usize;
        vt[0x108 / 8] = fake_rs as *const () as usize;
        let mut list = [0usize; 192];
        list[0] = vt.as_ptr() as usize;
        let mut pso = [0usize; 8];
        pso[2] = 0xaaaa;
        pso[3] = 0xbbbb;
        pso[4] = 0xcccc;
        pso[5] = 0xdddd;
        let mut data = vec![0usize; 0x49000 / 8];
        let ctx = data.as_mut_ptr() as usize;
        let mut desc = [0u8; 0x130];
        desc[0x108..0x108 + 12].copy_from_slice(&[255, 255, 255, 255, 0, 0, 5, 1, 6, 1, 7, 1]);
        unsafe {
            *(desc.as_mut_ptr().add(0x118) as *mut usize) = 0xdead_beef;
            *(desc.as_mut_ptr().add(0x120) as *mut usize) = pso.as_ptr() as usize;
        }
        data[0x127c8 / 8] = list.as_mut_ptr() as usize;
        data[0x10 / 8] = desc.as_ptr() as usize;
        data[0xdac0 / 8] = 0x1000;
        data[0xdac0 / 8 + 8] = 0x2000;
        unsafe { *((ctx + 0x475a0) as *mut u32) = 42 };
        assert!(unsafe { prepare(ctx, 0, true, 0) });
        assert_eq!(PSO_SEEN.load(Relaxed), pso.as_ptr() as u64);
        assert_eq!(RS_SEEN.load(Relaxed), 0xdead_beef);
        assert_eq!(data[0x32148 / 8], pso.as_ptr() as usize);
        assert_eq!(data[0x32150 / 8], 0xdead_beef);
        assert_eq!(data[0x12520 / 8], LANES[0]);
        let mut applied = (false, 0usize, 0u32, 0u32);
        unsafe fn cap(
            side: *mut (),
            compute: bool,
            roots: &[(u32, u64)],
            _tables: usize,
            slot: u32,
            values: &[u32],
        ) {
            let out = unsafe { &mut *(side as *mut (bool, usize, u32, u32)) };
            *out = (compute, roots.len(), slot, values[0]);
        }
        unsafe { drain(list.as_mut_ptr() as usize, (&raw mut applied).cast(), cap) };
        assert_eq!(applied, (true, 2, 5, 42));
        assert!(take_pending().is_none());
    }
}
