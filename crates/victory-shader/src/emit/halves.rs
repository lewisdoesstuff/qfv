//! `VICTORY_HALVES_AS_BITS` (on; `=0` off; keyed in the shader cache, and
//! on in this crate's tests): two fixes after fxceless 58de9bf4 "Mouths move"
//! (audit `audit-fxceless-2026-11-24.md`):
//!
//! - Pull request #927 (tippythetaidum): d16 typed loads and stores at a
//!   table's fixed places, and format loads of whole dwords whose every use
//!   reads one half as a half float, move 16-bit integers bit-exactly through
//!   unsigned twin views ([`super::super::HostShader::half_views`]). On the
//!   console the bits go through a 16-bit float or integer view alike; the
//!   float path changed them (the face network reads its indices this way).
//! - Upstream VIctory #3124: an SDWA 16-bit result with dst_unused 1 (sext)
//!   and WORD_0 copies bit 15 upward; the reserved dst_unused 3 is refused.
//!   (A 16-bit -1 written with sext came out as 0x0000FFFF.)

use std::collections::HashSet;

use super::super::bitcode::{Attr, Bin, V};
use super::{Fields, Inst, Lower, Operand, Reg, Role, RootType, Site, Source, Value, Why};

/// Whether `VICTORY_HALVES_AS_BITS` is on (unless `=0`; always in tests).
pub(super) fn on() -> bool {
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HALVES_AS_BITS").is_none_or(|v| v != "0"))
}

impl<'a> Lower<'a> {
    /// The table descriptor `src` is, as (root parameter, dword in the
    /// table), when the code loads it from a fixed place in a table: the
    /// load's own place, not the start of the range its used-resource
    /// entry describes (a range of several descriptors starts before most
    /// of them). `None` for a descriptor picked at run time, built in the
    /// code or chosen by control flow.
    fn half_table_place(&self, src: &Source) -> Option<(u8, u32)> {
        let Source::Loaded { load, first } = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        (rp.root == RootType::Table && a.dynamic.is_none())
            .then(|| (rp.slot, a.offset / 4 + u32::from(*first)))
    }

    /// Whether the typed access `inst` through `src` moves halves (16 bits a
    /// channel, as unsigned integers): a d16 access, or a format load read
    /// only as halves, at a place every access through which does. The
    /// place is noted for the host ([`super::super::HostShader::half_views`]).
    pub(super) fn half_place(&mut self, src: &Source, inst: &Inst, typed: bool, d16: bool) -> bool {
        let place = typed
            .then(|| self.half_table_place(src))
            .flatten()
            .filter(|p| {
                self.halves_only.contains(p) && (d16 || self.format_load_read_as_halves(inst))
            });
        if let Some(place) = place {
            self.half_views.insert(place);
        }
        place.is_some()
    }

    /// The component kind of a typed buffer view loaded at `site` (`first`)
    /// for the access `ui`: unsigned integers (5) where it moves halves,
    /// floats (9) otherwise; with the view kind's 0x400.
    pub(super) fn half_component(&self, site: Site, first: u8, ui: &Inst) -> u32 {
        let un = ui.name();
        let halves = self
            .half_table_place(&Source::Loaded { load: site, first })
            .is_some_and(|p| {
                self.halves_only.contains(&p)
                    && (un.contains("_format_d16_") || self.format_load_read_as_halves(ui))
            });
        if halves { 0x405 } else { 0x409 }
    }

    /// A typed buffer load's four channels: as unsigned integers where it
    /// moves `halves`, as floats otherwise.
    pub(super) fn typed_load(
        &mut self,
        (site, src, u): (Site, &Source, u32),
        halves: bool,
        index: V,
        iu: V,
    ) -> Result<V, Why> {
        let c = self.cur;
        if halves {
            let h = self.handle(site, src, false, (10 | u, 0x405))?;
            let i32t = self.s.t.i32;
            let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            Ok(self.s.op(
                c,
                "bufferLoad.i32",
                Attr::ReadOnly,
                ret,
                68,
                &[h, index, iu],
            ))
        } else {
            let h = self.handle(site, src, false, (10 | u, 0x409))?;
            let ret = self.s.t.res_ret;
            Ok(self.s.op(
                c,
                "bufferLoad.f32",
                Attr::ReadOnly,
                ret,
                68,
                &[h, index, iu],
            ))
        }
    }

    /// A d16 load's channel `f` as the 16 bits of its VGPR half: its own low
    /// bits where the load moved halves, the float narrowed otherwise.
    pub(super) fn d16_half(&mut self, f: V, halves: bool) -> V {
        let c = self.cur;
        if halves {
            let low = self.s.m.i32(0xffff);
            self.s.m.bin(c, Bin::And, f, low)
        } else {
            let i32t = self.s.t.i32;
            self.s
                .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
        }
    }

    /// `x`'s low 16 bits sign-extended to 32 (SDWA sext with WORD_0).
    pub(super) fn sext16(&mut self, x: V) -> V {
        let c = self.cur;
        let k16 = self.s.m.i32(16);
        let t = self.s.m.bin(c, Bin::Shl, x, k16);
        self.s.m.bin(c, Bin::AShr, t, k16)
    }

    /// Whether every use of `value`, a typed buffer load's result, reads
    /// one 16-bit half of it as a half float: a `v_fma_mix*` source with
    /// its `op_sel_hi` bit set, or `v_cvt_f32_f16`. A program that takes a
    /// format load apart like that reads a 16-bit integer view on the
    /// console (the load gives the zero-extended integer, whose bits are a
    /// half; a float view's value it would not take apart). A use is a
    /// read as an operand ([`crate::ir::operand_reads`]): a later write of
    /// the register reads the value only to keep it in the lanes EXEC
    /// leaves alone, and a phi carries it on, its own uses counting. False
    /// without a use.
    fn read_only_as_halves(&self, value: Value) -> bool {
        let p = self.x.p;
        let mut used = false;
        let mut seen = HashSet::from([value]);
        let mut todo = vec![value];
        while let Some(value) = todo.pop() {
            for b in &p.blocks {
                for phi in b.phis.iter().filter(|phi| phi.args.contains(&value)) {
                    if seen.insert(phi.value) {
                        todo.push(phi.value);
                    }
                }
                for i in &b.insts {
                    if !i.reads.iter().any(|r| r.1 == value) {
                        continue;
                    }
                    let operands = crate::ir::operand_reads(p, i);
                    let regs: Vec<Reg> = i
                        .reads
                        .iter()
                        .filter(|r| r.1 == value && operands.contains(&r.0))
                        .map(|r| r.0)
                        .collect();
                    if regs.is_empty() {
                        continue;
                    }
                    used = true;
                    let Fields::Valu(v) = &i.fields else {
                        return false;
                    };
                    match i.name() {
                        "v_cvt_f32_f16" => {}
                        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                            let whole = v.src.iter().enumerate().any(|(k, op)| {
                                matches!(*op, Operand::Vector { reg, .. } if regs.contains(&Reg::V(reg)))
                                    && v.opsel_hi >> k & 1 == 0
                            });
                            if whole {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        used
    }

    /// Whether `inst` is a format load of whole dwords (not d16) whose
    /// every channel is read only as halves ([`Self::read_only_as_halves`]).
    fn format_load_read_as_halves(&self, inst: &Inst) -> bool {
        let Fields::Buffer {
            data: Some(Operand::Vector { reg, .. }),
            ..
        } = inst.fields
        else {
            return false;
        };
        let name = inst.name();
        let count = match name
            .strip_prefix("buffer_load_format_")
            .or(name.strip_prefix("tbuffer_load_format_"))
        {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return false,
        };
        (0..count).all(|k| {
            inst.write(Reg::V(reg + k))
                .is_some_and(|v| self.read_only_as_halves(v))
        })
    }

    /// The table places ([`Self::half_table_place`]) every access through which
    /// moves halves: a d16 access, or a format load read only as halves
    /// ([`Self::format_load_read_as_halves`]). A place the program reaches
    /// otherwise too is left out (a format load of numbers beside one of
    /// halves, a raw or scalar load, a descriptor chosen by control flow),
    /// and so is every place of a table the program also picks from at run
    /// time: what the program makes of such a view is not halves alone.
    pub(super) fn places_read_as_halves(&self) -> std::collections::BTreeSet<(u8, u32)> {
        let mut halves = std::collections::BTreeSet::new();
        if !on() {
            return halves;
        }
        let mut other = std::collections::BTreeSet::new();
        let mut picked = HashSet::new();
        for d in &self.x.res.descriptors {
            if d.role == Role::Sampler {
                continue;
            }
            let inst = self
                .x
                .p
                .blocks
                .get(d.site.0)
                .and_then(|b| b.insts.get(d.site.1));
            let half = matches!(d.source, Source::Loaded { .. })
                && inst.is_some_and(|i| {
                    (i.name().starts_with("buffer_") && i.name().contains("_format_d16_"))
                        || self.format_load_read_as_halves(i)
                });
            for leaf in d.source.leaves() {
                let Source::Loaded { load, .. } = leaf else {
                    continue;
                };
                let Some(a) = self.scalar.get(load) else {
                    continue;
                };
                if a.dynamic.is_some() {
                    if let Some(rp) = self.x.native.layout.get(a.param)
                        && rp.root == RootType::Table
                    {
                        picked.insert(rp.slot);
                    }
                } else if let Some(place) = self.half_table_place(leaf) {
                    if half {
                        halves.insert(place);
                    } else {
                        other.insert(place);
                    }
                }
            }
        }
        halves.retain(|p| !other.contains(p) && !picked.contains(&p.0));
        halves
    }
}
