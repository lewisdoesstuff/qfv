//! Lengths of x86-64 instructions, and where their relative operands lie:
//! what a patch needs to know about code it moves or covers. Pure, so a dry
//! run on any host checks the same thing that the loader does.
//!
//! It decodes lengths only, for the encodings a 64-bit compiler emits (the
//! legacy maps, VEX and EVEX). Anything it is not sure of is `None`, and the
//! patch is refused. Checked against a full disassembler over a whole title
//! (`docs/title-hooks.md`).

/// One decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub len: usize,
    /// Offset of a RIP-relative operand's 32-bit displacement.
    pub rip_disp: Option<usize>,
    /// A relative branch or call: its displacement's offset and size.
    pub rel: Option<(usize, usize)>,
    /// Control does not go on to the next instruction (`ret`, `jmp`,
    /// `int3`, `ud2`, `int 29h`).
    pub ends: bool,
}

impl Insn {
    /// Where a relative branch at the start of `code` (address `at`) goes.
    pub fn target(&self, code: &[u8], at: u64) -> Option<u64> {
        let (off, size) = self.rel?;
        let d = match size {
            1 => i64::from(*code.get(off)? as i8),
            _ => i64::from(i32::from_le_bytes(code.get(off..off + 4)?.try_into().ok()?)),
        };
        Some(at.wrapping_add(self.len as u64).wrapping_add_signed(d))
    }
}

/// What follows an opcode.
#[derive(Clone, Copy)]
struct Shape {
    modrm: bool,
    imm: usize,
}
const NONE: Shape = Shape {
    modrm: false,
    imm: 0,
};
const M: Shape = Shape {
    modrm: true,
    imm: 0,
};
const fn i(imm: usize) -> Shape {
    Shape { modrm: false, imm }
}
const fn mi(imm: usize) -> Shape {
    Shape { modrm: true, imm }
}

/// The one-byte map. `z`: the size of an `imm16/32` here. `next`: the byte
/// after the opcode (the group's ModRM).
fn one_byte(op: u8, z: usize, wide: bool, addr32: bool, next: u8) -> Option<Shape> {
    Some(match op {
        0x00..=0x3F => match op & 7 {
            0..=3 => M,
            4 => i(1),
            5 => i(z),
            _ => return None,
        },
        0x50..=0x5F => NONE,
        0x63 => M,
        0x68 => i(z),
        0x69 => mi(z),
        0x6A => i(1),
        0x6B => mi(1),
        0x6C..=0x6F => NONE,
        0x80 | 0x83 => mi(1),
        0x81 => mi(z),
        0x84..=0x8E => M,
        // `pop r/m`; with another reg field it is XOP, which is not decoded.
        0x8F if (next >> 3) & 7 == 0 => M,
        0x90..=0x99 | 0x9B..=0x9F => NONE,
        0xA0..=0xA3 => i(if addr32 { 4 } else { 8 }),
        0xA4..=0xA7 => NONE,
        0xA8 => i(1),
        0xA9 => i(z),
        0xAA..=0xAF => NONE,
        0xB0..=0xB7 => i(1),
        0xB8..=0xBF => i(if wide { 8 } else { z }),
        0xC0 | 0xC1 => mi(1),
        0xC2 | 0xCA => i(2),
        0xC3 | 0xC9 | 0xCB | 0xCC | 0xCF => NONE,
        0xC6 => mi(1),
        0xC7 => mi(z),
        0xC8 => i(3),
        0xCD => i(1),
        0xD0..=0xD3 | 0xD8..=0xDF => M,
        0xD7 => NONE,
        0xE4..=0xE7 => i(1),
        0xEC..=0xEF | 0xF1 | 0xF4 | 0xF5 => NONE,
        0xF6 => mi(usize::from((next >> 3) & 7 < 2)),
        0xF7 => mi(if (next >> 3) & 7 < 2 { z } else { 0 }),
        0xF8..=0xFD => NONE,
        0xFE | 0xFF => M,
        _ => return None,
    })
}

/// The `0F` map without its branches. `sse4a`: after F2 or 66, where `0F 78`
/// has two immediate bytes.
fn two_byte(op: u8, sse4a: bool) -> Option<Shape> {
    Some(match op {
        0x05..=0x09 | 0x0B | 0x0E => NONE,
        0x00..=0x03 | 0x0D => M,
        0x0F => mi(1),
        0x10..=0x23 | 0x28..=0x2F => M,
        0x30..=0x37 => NONE,
        0x40..=0x6F => M,
        0x70..=0x73 => mi(1),
        0x74..=0x76 | 0x79 | 0x7C..=0x7F => M,
        0x77 => NONE,
        0x78 => mi(if sse4a { 2 } else { 0 }),
        0x90..=0x9F => M,
        0xA0..=0xA2 | 0xA8..=0xAA => NONE,
        0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4..=0xC6 => mi(1),
        0xA3 | 0xA5 | 0xAB | 0xAD..=0xB9 | 0xBB..=0xC1 | 0xC3 | 0xC7 => M,
        0xC8..=0xCF => NONE,
        0xD0..=0xFF => M,
        _ => return None,
    })
}

/// The instruction at the start of `code`. `None`: not one this decodes, or
/// the bytes run out.
pub fn decode(code: &[u8]) -> Option<Insn> {
    let mut at = 0;
    let (mut p66, mut p67, mut pf2, mut rex) = (false, false, false, 0u8);
    let op = loop {
        let b = *code.get(at)?;
        at += 1;
        if at > 15 {
            return None;
        }
        match b {
            0x66 => p66 = true,
            0x67 => p67 = true,
            0xF2 => pf2 = true,
            0xF0 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => {}
            0x40..=0x4F => {
                // Counts only right before the opcode.
                rex = b;
                let next = *code.get(at)?;
                if !is_legacy_prefix(next) && next & 0xF0 != 0x40 {
                    continue;
                }
                rex = 0;
                continue;
            }
            _ => break b,
        }
    };
    let wide = rex & 8 != 0;
    let z = if p66 && !wide { 2 } else { 4 };
    let next = code.get(at).copied().unwrap_or(0);
    // Branches first: their operand is a displacement, not an immediate.
    let branch = |at: usize, size: usize, ends: bool| {
        (!p66 && code.len() >= at + size).then_some(Insn {
            len: at + size,
            rip_disp: None,
            rel: Some((at, size)),
            ends,
        })
    };
    let shape = match op {
        0x70..=0x7F | 0xE0..=0xE3 => return branch(at, 1, false),
        0xEB => return branch(at, 1, true),
        0xE8 => return branch(at, 4, false),
        0xE9 => return branch(at, 4, true),
        0x0F => {
            let op2 = *code.get(at)?;
            at += 1;
            match op2 {
                0x80..=0x8F => return branch(at, 4, false),
                0x38 | 0x3A => {
                    at += 1; // the third opcode byte
                    mi(usize::from(op2 == 0x3A))
                }
                _ => two_byte(op2, pf2 || p66)?,
            }
        }
        // VEX (in 64-bit code C4 and C5 are nothing else).
        0xC4 | 0xC5 => {
            let map = if op == 0xC5 { 1 } else { next & 0x1F };
            at += if op == 0xC5 { 1 } else { 2 };
            let op2 = *code.get(at)?;
            at += 1;
            vector(map, op2)?
        }
        // EVEX.
        0x62 => {
            let map = next & 7;
            at += 3;
            let op2 = *code.get(at)?;
            at += 1;
            vector(map, op2)?
        }
        _ => one_byte(op, z, wide, p67, next)?,
    };
    let mut rip_disp = None;
    if shape.modrm {
        let modrm = *code.get(at)?;
        at += 1;
        let (md, rm) = (modrm >> 6, modrm & 7);
        if md != 3 {
            let mut base = rm;
            if rm == 4 {
                base = *code.get(at)? & 7;
                at += 1;
            }
            match md {
                0 if base == 5 => {
                    if rm == 5 {
                        rip_disp = Some(at);
                    }
                    at += 4;
                }
                1 => at += 1,
                2 => at += 4,
                _ => {}
            }
        }
    }
    let len = at + shape.imm;
    let ends = matches!(op, 0xC2 | 0xC3 | 0xCA | 0xCB | 0xCC | 0xCF)
        || (op == 0x0F && next == 0x0B)
        || (op == 0xCD && next == 0x29) // __fastfail
        || (op == 0xFF && matches!((next >> 3) & 7, 4 | 5));
    (len <= 15 && code.len() >= len).then_some(Insn {
        len,
        rip_disp,
        rel: None,
        ends,
    })
}

fn is_legacy_prefix(b: u8) -> bool {
    matches!(
        b,
        0x66 | 0x67 | 0xF2 | 0xF0 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65
    )
}

/// The VEX and EVEX maps: a ModRM always, but for `vzeroupper`.
fn vector(map: u8, op: u8) -> Option<Shape> {
    Some(match map {
        1 => match op {
            0x77 => NONE,
            0x70..=0x73 | 0xC2 | 0xC4..=0xC6 => mi(1),
            _ => M,
        },
        2 => M,
        3 => mi(1),
        _ => return None,
    })
}

/// Whether `code` is whole instructions, to its last byte.
pub fn is_whole(code: &[u8]) -> bool {
    let mut at = 0;
    while at < code.len() {
        match decode(&code[at..]) {
            Some(insn) => at += insn.len,
            None => return false,
        }
    }
    true
}

/// `code`, moved from address `from` to address `to`: RIP-relative operands
/// still name what they named. `None` if it is not whole instructions, holds a
/// relative branch, or an operand is out of reach from `to`.
pub fn relocated(code: &[u8], from: u64, to: u64) -> Option<Vec<u8>> {
    let mut out = code.to_vec();
    let mut at = 0;
    while at < code.len() {
        let insn = decode(&code[at..])?;
        if insn.rel.is_some() {
            return None;
        }
        if let Some(d) = insn.rip_disp {
            let d = at + d;
            let old = i64::from(i32::from_le_bytes(code[d..d + 4].try_into().ok()?));
            let moved = i32::try_from(old + (from as i64 - to as i64)).ok()?;
            out[d..d + 4].copy_from_slice(&moved.to_le_bytes());
        }
        at += insn.len;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn len(code: &[u8]) -> Option<usize> {
        decode(code).map(|i| i.len)
    }

    #[test]
    fn insn_lengths_of_each_form() {
        for (code, n) in [
            (&[0x90][..], 1),
            (&[0x41, 0x57], 2),                                   // push r15
            (&[0x48, 0x83, 0xEC, 0x28], 4),                       // sub rsp, 28h
            (&[0x48, 0x81, 0xEC, 0, 1, 0, 0], 7),                 // sub rsp, imm32
            (&[0x66, 0x81, 0xC1, 0x34, 0x12], 5),                 // add cx, imm16
            (&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8], 10),          // mov rax, imm64
            (&[0xB8, 1, 2, 3, 4], 5),                             // mov eax, imm32
            (&[0x8B, 0x44, 0x24, 0x08], 4),                       // mov eax, [rsp+8]
            (&[0x8B, 0x04, 0x25, 0, 0, 0, 0], 7),                 // mov eax, [disp32]
            (&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0], 9),  // mov rax, gs:[58h]
            (&[0xF7, 0xC1, 1, 0, 0, 0], 6),                       // test ecx, imm32
            (&[0xF7, 0xD9], 2),                                   // neg ecx
            (&[0xF6, 0x41, 0x10, 0x01], 4),                       // test byte [rcx+10h], 1
            (&[0x0F, 0xBA, 0x2C, 0x18, 0x00], 5),                 // bts dword [rax+rbx], 0
            (&[0xF0, 0x48, 0x0F, 0xB1, 0x11], 5),                 // lock cmpxchg [rcx], rdx
            (&[0xF2, 0x44, 0x0F, 0x78, 0xCF, 0x08, 0x00], 7),     // insertq xmm9, xmm7, 8, 0
            (&[0x0F, 0x01, 0xFC], 3),                             // clzero
            (&[0xC5, 0xF8, 0x77], 3),                             // vzeroupper
            (&[0xC5, 0xFC, 0x29, 0x40, 0x20], 5),                 // vmovaps [rax+20h], ymm0
            (&[0xC5, 0xF9, 0x70, 0xC0, 0x4E], 5),                 // vpshufd xmm0, xmm0, 4Eh
            (&[0xC4, 0xE2, 0xB8, 0xF2, 0xC2], 5),                 // andn rax, r8, rdx
            (&[0xC4, 0xE3, 0x7D, 0x18, 0xC0, 0x01], 6),           // vinsertf128
            (&[0x62, 0xF1, 0x7C, 0x48, 0x28, 0x41, 0x01], 7),     // vmovaps zmm0, [rcx+40h]
            (&[0x66, 0x0F, 0x3A, 0x0F, 0xC1, 0x08], 6),           // palignr
            (&[0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0], 10), // nop word cs:[rax+rax]
        ] {
            assert_eq!(len(code), Some(n), "{code:02x?}");
            // A byte short: refused, never a shorter instruction.
            assert_eq!(len(&code[..n - 1]), None, "{code:02x?} cut");
        }
        for bad in [&[0x06][..], &[0x9A, 0, 0, 0, 0, 0, 0], &[0xD4, 0x0A], &[]] {
            assert_eq!(len(bad), None, "{bad:02x?}");
        }
    }

    #[test]
    fn insn_branches_and_rip_operands() {
        let call = [0xE8, 0x10, 0, 0, 0];
        let i = decode(&call).unwrap();
        assert_eq!((i.rel, i.ends), (Some((1, 4)), false));
        assert_eq!(i.target(&call, 0x1000), Some(0x1015));
        let back = [0x72, 0xF4];
        let i = decode(&back).unwrap();
        assert_eq!(i.target(&back, 0x1000), Some(0xFF6));
        assert!(decode(&[0xEB, 0x00]).unwrap().ends);
        assert!(decode(&[0xC3]).unwrap().ends);
        assert!(decode(&[0xFF, 0x25, 0, 0, 0, 0]).unwrap().ends);
        // mov r11, [rip+d] ; cmp byte [rip+d], imm8
        assert_eq!(
            decode(&[0x4C, 0x8B, 0x1D, 1, 2, 3, 4]).unwrap().rip_disp,
            Some(3)
        );
        let i = decode(&[0x80, 0x3D, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!((i.len, i.rip_disp), (7, Some(2)));
    }

    #[test]
    fn insn_moved_code_names_the_same_data() {
        // push rsi ; mov rax, [rip+0x100]
        let code = [0x56, 0x48, 0x8B, 0x05, 0x00, 0x01, 0x00, 0x00];
        let moved = relocated(&code, 0x10_0000, 0x20_0000).unwrap();
        assert_eq!(&moved[..4], &code[..4]);
        let d = i32::from_le_bytes(moved[4..].try_into().unwrap());
        assert_eq!(0x20_0008 + i64::from(d), 0x10_0008 + 0x100);
        // Out of reach, a branch, and a cut instruction are refused.
        assert_eq!(relocated(&code, 0, 1 << 40), None);
        assert_eq!(relocated(&[0xE8, 0, 0, 0, 0], 0, 0x1000), None);
        assert_eq!(relocated(&code[..6], 0, 0x1000), None);
        assert!(is_whole(&code) && !is_whole(&code[..7]));
    }
}
