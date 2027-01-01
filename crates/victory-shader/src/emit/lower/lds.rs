//! Shared and global data share instructions (`ds_*`).

use super::*;

/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
pub(super) const GS_ALLOC_REQ: u16 = 9;

/// Whether `i` reads or writes LDS.
pub(super) fn is_lds(i: &Inst) -> bool {
    matches!(i.fields, Fields::Ds { .. })
        && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_BOUNDS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether dynamic LDS accesses are bounds-checked against the program's allocated LDS size
/// (`VICTORY_SHADER_LDS_BOUNDS`; on unless `=0`).
pub(crate) fn bounds_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BOUNDS.with(|c| c.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_LDS_BOUNDS").as_deref() != Ok("0"))
}

/// A resolved LDS dword address with optional bounds check.
enum LdsAddr {
    /// Unchecked pointer (bounds checks disabled, or constant index statically in bounds).
    Direct(V),
    /// Dynamic pointer `p` valid only when `in_bounds` (`i1`) is true.
    Checked { p: V, in_bounds: V },
    /// Statically out of bounds: reads return `0`; writes and atomics are dropped.
    OutOfBounds,
}

fn const_u32(m: &crate::emit::bitcode::Module, v: V) -> Option<u32> {
    match v {
        V::Const(c) => match m.consts[c as usize].1 {
            crate::emit::bitcode::Const::Int(k) => Some(k as u32),
            _ => None,
        },
        _ => None,
    }
}

impl Lower<'_> {
    /// LDS (thread-group shared memory) and `ds_swizzle`.
    pub(super) fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        // Merged geometry stages keep vertices in LDS: a geometry program
        // reads its input primitive's there, and an export or geometry
        // program writes its outputs there (I/O raising names both).
        if let Some(r) = self.gs_lds(inst, (b, i), dst_reg, guard) {
            return r;
        }
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = offset & 0x8000 != 0
                || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let use_quad = mesh_quad || quad && self.s.pixel && crate::emit::quad_helpers::on();
            if use_quad && offset & 0x8000 != 0 && crate::emit_spirv::options::quad_swizzle_fast() {
                if let Some(r) = self.try_fast_quad_swizzle(x, offset) {
                    let reg = dst_reg.ok_or("a swizzle result")?;
                    self.write(inst, Reg::V(reg), r, guard);
                    return Ok(());
                }
            }
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            // A pixel's quad through quad reads, helper lanes included (`quad_helpers.rs`).
            let r = if use_quad {
                self.quad_pick(x, src)
            } else {
                self.read_lane(x, src)
            };
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4
            // within the wave; a source lane outside EXEC gives 0. (
            // the title's checkerboard shadow-mask generators read their
            // neighbours' samples with it; without them every shadowed light
            // was multiplied by an empty mask.)
            // shortcut: a source lane that is not at this instruction on the
            // host (it left through a branch, not a guard) is read as the
            // host gives it; the console reads 0.
            self.cross_lane(false)?;
            if self.paired {
                // the lane named is in either half: read both, pick by its number
                let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
                let o = self.s.m.i32(offset);
                let at = self.s.m.bin(c, Bin::Add, at, o);
                let two = self.s.m.i32(2);
                let src = self.s.m.bin(c, Bin::LShr, at, two);
                let k63 = self.s.m.i32(63);
                let src = self.s.m.bin(c, Bin::And, src, k63);
                let (b, i) = self.at_inst;
                let data_op = data.first().ok_or("a permute source")?;
                let (x0, x1) = self.both_halves(|l| {
                    let x = l.vgprs(inst, data_op, 1)?[0];
                    Ok(match l.guard(b, i)? {
                        Some(g) => {
                            let z = l.s.m.i32(0);
                            l.s.m.select(l.cur, g, x, z)
                        }
                        None => x,
                    })
                })?;
                let r0 = self.read_lane(x0, src);
                let r1 = self.read_lane(x1, src);
                let c = self.cur;
                let k32 = self.s.m.i32(32);
                let low = self.s.m.cmp(c, pred::IULT, src, k32);
                let r = self.s.m.select(c, low, r0, r1);
                let reg = dst_reg.ok_or("a permute result")?;
                self.write(inst, Reg::V(reg), r, guard);
                return Ok(());
            }
            if self.exchange.as_ref().is_some_and(|e| !e.1) {
                // a console wave of 64 run as two host waves: the lane named
                // may be in the other one; lower via LDS staging when uniform
                let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
                let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
                let o = self.s.m.i32(offset);
                let at = self.s.m.bin(c, Bin::Add, at, o);
                let two = self.s.m.i32(2);
                let src = self.s.m.bin(c, Bin::LShr, at, two);
                let k63 = self.s.m.i32(63);
                let src = self.s.m.bin(c, Bin::And, src, k63);
                let x = match guard {
                    Some(g) => {
                        let z = self.s.m.i32(0);
                        self.s.m.select(c, g, x, z)
                    }
                    None => x,
                };
                let r = self.bperm_halves(c, src, x)?;
                let reg = dst_reg.ok_or("a permute result")?;
                self.write(inst, Reg::V(reg), r, guard);
                return Ok(());
            }
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let last = self.s.m.i32(self.wave() - 1);
            let src = self.s.m.bin(c, Bin::And, src, last);
            let x = match guard {
                Some(g) => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(c, g, x, z)
                }
                None => x,
            };
            let r = self.read_lane(x, src);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let p = self.lds_addr(a, offset, true);
                let w = self.lds_load(p);
                let c = self.cur;
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = self.kept(inst, reg)?;
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use crate::emit::bitcode::Rmw;
                let (p, cond) = match self.lds_addr(a, offset, false) {
                    LdsAddr::OutOfBounds => return Ok(()),
                    LdsAddr::Direct(p) => (p, guard),
                    LdsAddr::Checked { p, in_bounds } => (p, Some(self.and_cond(guard, in_bounds))),
                };
                let at = self.begin_guarded(cond);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut offs = Vec::new();
            for (off, w) in elements {
                for k in 0..w {
                    offs.push(off + 4 * k);
                }
            }
            if offs.len() > 1
                && bounds_on()
                && crate::emit_spirv::options::lds_read_coalesce()
                && const_u32(&self.s.m, a).is_none()
            {
                let min_off = *offs.iter().min().unwrap();
                if offs.iter().all(|&off| (off - min_off) & 3 == 0) {
                    // Resolve old destination values BEFORE `begin_guarded(guard)` so any
                    // bitcast emitted by `i32_of` stays in `head` and dominates the outer OpPhi.
                    let old_vals: Option<Vec<V>> = guard.map(|_| {
                        (0..offs.len())
                            .map(|n| {
                                inst.read(Reg::V(reg + n as u8))
                                    .and_then(|ov| self.i32_of(ov).ok())
                                    .unwrap_or_else(|| self.s.m.i32(0))
                            })
                            .collect()
                    });
                    let at = self.begin_guarded(guard);
                    let vals = self.lds_read_coalesced(a, &offs, min_off);
                    let merged = if let Some(olds) = old_vals {
                        let pairs: Vec<(V, V)> = vals.into_iter().zip(olds).collect();
                        self.end_guarded(at, &pairs)
                    } else {
                        vals
                    };
                    for (n, x) in merged.into_iter().enumerate() {
                        self.write(inst, Reg::V(reg + n as u8), x, None);
                    }
                    return Ok(());
                }
            }
            for (n, off) in offs.into_iter().enumerate() {
                let p = self.lds_addr(a, off, true);
                let x = self.lds_load(p);
                self.write(inst, Reg::V(reg + n as u8), x, guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            if stores.len() == 1 {
                let (off, x) = stores[0];
                let (p, cond) = match self.lds_addr(a, off, false) {
                    LdsAddr::OutOfBounds => return Ok(()),
                    LdsAddr::Direct(p) => (p, guard),
                    LdsAddr::Checked { p, in_bounds } => (p, Some(self.and_cond(guard, in_bounds))),
                };
                let at = self.begin_guarded(cond);
                self.s.m.store(self.cur, p, x);
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let at = self.begin_guarded(guard);
            // Resolve all LDS addresses and bounds predicates BEFORE opening any
            // inner guarded branch so values defined for later stores always
            // dominate their uses across `end_guarded` merge blocks.
            let resolved: Vec<(LdsAddr, V)> = stores
                .into_iter()
                .map(|(off, x)| (self.lds_addr(a, off, false), x))
                .collect();
            if crate::emit_spirv::options::lds_guard_coalesce() {
                let mut open_checked: Option<(V, _)> = None;
                for (addr, x) in resolved {
                    match addr {
                        LdsAddr::OutOfBounds => {}
                        LdsAddr::Direct(p) => {
                            if let Some((_, inner)) = open_checked.take() {
                                self.end_guarded(inner, &[]);
                            }
                            self.s.m.store(self.cur, p, x);
                        }
                        LdsAddr::Checked { p, in_bounds } => {
                            if open_checked.as_ref().is_some_and(|(g, _)| *g == in_bounds) {
                                self.s.m.store(self.cur, p, x);
                            } else {
                                if let Some((_, inner)) = open_checked.take() {
                                    self.end_guarded(inner, &[]);
                                }
                                let inner = self.begin_guarded(Some(in_bounds));
                                self.s.m.store(self.cur, p, x);
                                open_checked = Some((in_bounds, inner));
                            }
                        }
                    }
                }
                if let Some((_, inner)) = open_checked {
                    self.end_guarded(inner, &[]);
                }
            } else {
                for (addr, x) in resolved {
                    match addr {
                        LdsAddr::OutOfBounds => {}
                        LdsAddr::Direct(p) => {
                            self.s.m.store(self.cur, p, x);
                        }
                        LdsAddr::Checked { p, in_bounds } => {
                            let w_at = self.begin_guarded(Some(in_bounds));
                            self.s.m.store(self.cur, p, x);
                            self.end_guarded(w_at, &[]);
                        }
                    }
                }
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use crate::emit::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let zero = self.s.m.i32(0);
        let (p, cond, oob_val) = match self.lds_addr(a, offset, false) {
            LdsAddr::OutOfBounds => {
                if let Some(reg) = dst_reg {
                    self.write(inst, Reg::V(reg), zero, guard);
                }
                return Ok(());
            }
            LdsAddr::Direct(p) => (p, guard, outside),
            LdsAddr::Checked { p, in_bounds } => {
                let oob = match guard {
                    Some(g) => self.s.m.select(self.cur, g, zero, outside),
                    None => zero,
                };
                (p, Some(self.and_cond(guard, in_bounds)), oob)
            }
        };
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(cond);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, oob_val)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(cond);
        let r = match rmw {
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, oob_val)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// Number of dwords belonging to the title's own LDS allocation (excluding any
    /// trailing `exchange` or `wave_base` scratch dwords appended by the translator).
    fn title_lds_dwords(&self) -> u32 {
        let mut n = self.s.lds_dwords;
        if let Some((at, ..)) = self.exchange {
            n = n.min(at);
        }
        if let Some(at) = self.halves {
            n = n.min(at);
        }
        n
    }

    /// Resolves LDS dword pointer for byte address `a + bytes`, optionally bounds-checking
    /// against [`Self::title_lds_dwords`] (`VICTORY_SHADER_LDS_BOUNDS`).
    /// When `clamp_for_read` is true, a dynamic out-of-bounds index is clamped to `0` so the
    /// caller can issue a branchless `OpLoad` and select `0` when `!in_bounds`.
    fn lds_addr(&mut self, a: V, bytes: u32, clamp_for_read: bool) -> LdsAddr {
        let c = self.cur;
        let bound = self.title_lds_dwords();
        let check = bounds_on();
        if check && bound == 0 {
            return LdsAddr::OutOfBounds;
        }
        if let Some(base) = const_u32(&self.s.m, a) {
            let idx = base.wrapping_add(bytes) >> 2;
            if check && idx >= bound {
                return LdsAddr::OutOfBounds;
            }
            let idx_v = self.s.m.i32(idx);
            let lds = self.s.lds();
            return LdsAddr::Direct(self.s.m.element(c, lds, idx_v));
        }
        let o = self.s.m.i32(bytes);
        let at = self.s.m.bin(c, Bin::Add, a, o);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, at, two);
        if !check {
            let lds = self.s.lds();
            return LdsAddr::Direct(self.s.m.element(c, lds, index));
        }
        let limit = self.s.m.i32(bound);
        let in_bounds = self.s.m.cmp(c, pred::IULT, index, limit);
        let idx = if clamp_for_read {
            let z = self.s.m.i32(0);
            self.s.m.select(c, in_bounds, index, z)
        } else {
            index
        };
        let lds = self.s.lds();
        let p = self.s.m.element(c, lds, idx);
        LdsAddr::Checked { p, in_bounds }
    }

    /// Loads one dword from a resolved LDS address, returning `0` when out of bounds.
    fn lds_load(&mut self, addr: LdsAddr) -> V {
        let c = self.cur;
        match addr {
            LdsAddr::Direct(p) => self.s.m.load(c, p),
            LdsAddr::Checked { p, in_bounds } => {
                let v = self.s.m.load(c, p);
                let z = self.s.m.i32(0);
                self.s.m.select(c, in_bounds, v, z)
            }
            LdsAddr::OutOfBounds => self.s.m.i32(0),
        }
    }

    /// Coalesces bounds checks for multi-dword `ds_read` (`b64`/`b96`/`b128`/`read2`) with
    /// dynamic base `a` and dword-aligned relative offsets (`(off - min_off) & 3 == 0`).
    ///
    /// Fast path (`all_ok`): `min_at <= u32::MAX - span && ((min_at + span) >> 2) < bound`.
    /// Because no 32-bit wrap occurs across `[min_off, max_off]`, every `(a + off) >> 2` equals
    /// `min_idx + ((off - min_off) >> 2)` and is strictly `< bound`, so loads run directly
    /// with zero per-dword checks or selects (allowing `LDS.64`/`LDS.128` vectorization).
    ///
    /// Slow path (`!all_ok`): exact per-dword clamped loads (`lds_addr(..., true)` +
    /// `lds_load`), preserving 100% lossless partial-OOB = 0 and 32-bit wrap semantics.
    fn lds_read_coalesced(&mut self, a: V, offs: &[u32], min_off: u32) -> Vec<V> {
        let bound = self.title_lds_dwords();
        if bound == 0 {
            let z = self.s.m.i32(0);
            return vec![z; offs.len()];
        }
        let max_off = *offs.iter().max().unwrap();
        let span = max_off.wrapping_sub(min_off);

        // Pre-resolve ALL shared address/bounds values BEFORE opening the branch so
        // every value dominates both `fast` and `slow`.
        let head = self.cur;
        let min_at = if min_off == 0 {
            a
        } else {
            let mo = self.s.m.i32(min_off);
            self.s.m.bin(head, Bin::Add, a, mo)
        };
        let two = self.s.m.i32(2);
        let min_idx = self.s.m.bin(head, Bin::LShr, min_at, two);
        let max_at = if span == 0 {
            min_at
        } else {
            let sp = self.s.m.i32(span);
            self.s.m.bin(head, Bin::Add, min_at, sp)
        };
        let max_idx = self.s.m.bin(head, Bin::LShr, max_at, two);
        let limit = self.s.m.i32(bound);
        let max_ok = self.s.m.cmp(head, pred::IULT, max_idx, limit);
        let all_ok = if span == 0 {
            max_ok
        } else {
            let no_wrap_limit = self.s.m.i32(u32::MAX - span);
            let no_wrap = self.s.m.cmp(head, pred::IULE, min_at, no_wrap_limit);
            self.s.m.bin(head, Bin::And, no_wrap, max_ok)
        };

        let (fast, slow, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(head, Term::CondBr(all_ok, fast, slow));

        // Fast path: contiguous unchecked LDS loads.
        self.cur = fast;
        let lds = self.s.lds();
        let mut fast_vals = Vec::with_capacity(offs.len());
        for &off in offs {
            let dwords_delta = (off - min_off) >> 2;
            let idx = if dwords_delta == 0 {
                min_idx
            } else {
                let dk = self.s.m.i32(dwords_delta);
                self.s.m.bin(fast, Bin::Add, min_idx, dk)
            };
            let p = self.s.m.element(fast, lds, idx);
            fast_vals.push(self.s.m.load(fast, p));
        }
        self.s.m.terminate(fast, Term::Br(join));

        // Slow path: partial-OOB or wrap edge case; exact per-dword clamped loads.
        self.cur = slow;
        let mut slow_vals = Vec::with_capacity(offs.len());
        for &off in offs {
            let p = self.lds_addr(a, off, true);
            slow_vals.push(self.lds_load(p));
        }
        let slow_end = self.cur;
        self.s.m.terminate(slow_end, Term::Br(join));

        self.cur = join;
        let i32_ty = self.s.t.i32;
        let mut out = Vec::with_capacity(offs.len());
        for (fv, sv) in fast_vals.into_iter().zip(slow_vals) {
            let phi = self.s.m.phi(join, i32_ty);
            self.s.m.set_phi(phi, vec![(fv, fast), (sv, slow_end)]);
            out.push(phi);
        }
        out
    }

    /// Fast path for constant quad-mode `ds_swizzle_b32` (`offset & 0x8000 != 0`,
    /// `VICTORY_SHADER_QUAD_SWIZZLE_FAST`).
    ///
    /// - `(p, p, p, p)` -> single `quadReadLaneAt(x, p)` (`OpGroupNonUniformQuadBroadcast`)
    /// - `(1, 0, 3, 2)` (`0x80B1`) -> `quadOp(x, 0)` (`QuadSwapHorizontal`)
    /// - `(2, 3, 0, 1)` (`0x804E`) -> `quadOp(x, 1)` (`QuadSwapVertical`)
    /// - `(3, 2, 1, 0)` (`0x801B`) -> `quadOp(x, 2)` (`QuadSwapDiagonal`)
    /// - `(0, 1, 2, 3)` (`0x80E4`) -> identity `x`
    fn try_fast_quad_swizzle(&mut self, x: V, offset: u32) -> Option<V> {
        let p0 = offset & 3;
        let p1 = (offset >> 2) & 3;
        let p2 = (offset >> 4) & 3;
        let p3 = (offset >> 6) & 3;
        let c = self.cur;
        if (p0, p1, p2, p3) == (0, 1, 2, 3) {
            return Some(x);
        }
        if p0 == p1 && p1 == p2 && p2 == p3 {
            self.s.flags |= flags::WAVE_OPS;
            let lane = self.s.m.i32(p0);
            return Some(self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, lane],
            ));
        }
        let dir = match (p0, p1, p2, p3) {
            (1, 0, 3, 2) => 0u32,
            (2, 3, 0, 1) => 1,
            (3, 2, 1, 0) => 2,
            _ => return None,
        };
        self.s.flags |= flags::WAVE_OPS;
        let dir_k = self.s.m.i32(dir);
        Some(self.s.op(
            c,
            "quadOp.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            123,
            &[x, dir_k],
        ))
    }

    fn and_cond(&mut self, a: Option<V>, b: V) -> V {
        match a {
            Some(g) => self.s.m.bin(self.cur, Bin::And, g, b),
            None => b,
        }
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

    /// The lanes of the wave that run IR block `b` wait for each other ([`WaveLds`]): what any
    /// of them wrote to LDS before is there for all.
    pub(super) fn lanes_wait(&mut self, b: usize) {
        use crate::emit::bitcode::barriers::{SYNC_WAVE, SYNC_WAVE_PART};
        let all = self.wave_lds.as_ref().is_some_and(|w| w.all[b]);
        let mode = if all { SYNC_WAVE } else { SYNC_WAVE_PART };
        let mode = self.s.m.i32(mode as u32);
        let void = self.s.t.void;
        self.s
            .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// The two host waves of a console wave meet (a group barrier with a shared-memory
    /// fence): LDS writes before are seen by reads after.
    pub(super) fn lds_meeting(&mut self) {
        self.note_sync(self.cur_ir);
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        self.s
            .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }
}
