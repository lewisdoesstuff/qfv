//! Upstream VIctory fixes, each behind a switch (on unless `=0`; keyed in the
//! shader cache through `TRANSLATION_SWITCHES`; on in this crate's tests).
//! Default-on after mission1 run 436 (picture agent): no picture change.
//! Audit: `audit-picture-upstream-3325-3333-2026-11-26.md`.
//!
//! - `VICTORY_DPP_REV_SRC1=1`, upstream #3325: with DPP, the integer reverse
//!   subtracts and the reverse 32-bit shifts take the other lane's value for
//!   their *second* source (LLVM `SIInstrInfo::isSrc1DPPRevOpcode`; Mesa's
//!   README-ISA, "DPP with integer subrev and shifts"). Without it the shift
//!   amount or subtrahend was shuffled instead.
//! - `VICTORY_HALF_STRADDLE=1`, upstream #3333: a 16-bit raw buffer load at
//!   byte 3 of a dword takes its high byte from the next dword (it came back
//!   zero).
//! - `VICTORY_SMEM_ALIGN=1`, upstream #3349: scalar loads from title memory
//!   drop the two low bits of the base, the offset register and the immediate
//!   each on its own before adding them.
//! - `VICTORY_CODE_RECORDS=1`, upstream #3351: scalar buffer loads through a
//!   descriptor built around a code table keep its NUM_RECORDS (dwords past it
//!   read 0; they read the table's last word).
//! - `VICTORY_OPSEL_VOP3=1`, upstream #3364: the VOP3 forms of VOP1 and VOP2
//!   16-bit operations ignore op_sel (low halves in, low half out; measured
//!   on gfx1036 upstream); only the VOP3-only 16-bit operations honour it.

/// The source DPP applies to for opcode `name`: 1 for the reverse integer
/// subtracts and 32-bit shifts with the switch, else 0.
pub(super) fn source(name: &str) -> usize {
    usize::from(
        rev_on()
            && matches!(
                name,
                "v_subrev_nc_u32"
                    | "v_subrev_co_ci_u32"
                    | "v_lshlrev_b32"
                    | "v_lshrrev_b32"
                    | "v_ashrrev_i32"
            ),
    )
}

fn rev_on() -> bool {
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DPP_REV_SRC1").is_none_or(|v| v != "0"))
}

/// Whether `VICTORY_HALF_STRADDLE` is set (always in tests).
pub(super) fn straddle_on() -> bool {
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HALF_STRADDLE").is_none_or(|v| v != "0"))
}

fn flag(name: &str, cell: &'static std::sync::OnceLock<bool>) -> bool {
    if cfg!(test) {
        return true;
    }
    *cell.get_or_init(|| std::env::var_os(name).is_none_or(|v| v != "0"))
}

/// `VICTORY_SMINMAX_SCC=1` (off; always in tests; Vice-Tay 3c83a339 through
/// VIctory-NVIDIA 532127a7a): `s_min_*` and `s_max_*` set SCC to "the first
/// operand was taken", not to "the result is not zero".
pub(in crate::emit) fn sminmax_scc_on() -> bool {
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SMINMAX_SCC").is_some_and(|v| v == "1"))
}

/// Whether `VICTORY_SMEM_ALIGN` is set (always in tests).
pub(super) fn smem_align_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    flag("VICTORY_SMEM_ALIGN", &ON)
}

/// Whether `VICTORY_CODE_RECORDS` is set (always in tests).
pub(super) fn code_records_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    flag("VICTORY_CODE_RECORDS", &ON)
}

/// The op_sel bits a 16-bit VALU `inst` honours: none on the VOP3 forms of
/// VOP1 and VOP2 operations with `VICTORY_OPSEL_VOP3` (upstream #3364), else
/// `opsel` as written.
pub(super) fn half_opsel(inst: &crate::ir::Inst, opsel: u8) -> u8 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let m = &inst.machine;
    if flag("VICTORY_OPSEL_VOP3", &ON)
        && m.encoding == crate::gfx10::Encoding::Vop3
        && matches!(m.opcode, 0x100..0x140 | 0x180..0x200)
    {
        0
    } else {
        opsel
    }
}
