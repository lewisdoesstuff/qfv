//! `insertq` on a CPU that lacks it.
//!
//! The instruction belongs to AMD's SSE4a, which the console has and an Intel
//! PC has not. There each one raises an exception that
//! [`crate::console_insn`] answers, at a few microseconds a time. The title
//! has 19 of them, some in loops over instances (up to 256 in one call) and
//! over pixels of a texture block. Each becomes a call to a few SSE2
//! instructions that do the same.
//!
//! The stub touches nothing but the target register: it keeps the one register
//! it borrows on the stack and changes no flag. The upper half of the target's
//! 128 bits is undefined by AMD's manual; a Zen CPU clears it, and so do
//! this and [`crate::console_insn`].
//!
//! On a CPU with SSE4a nothing is changed (`VICTORY_HOOK_INSERTQ=force` puts
//! it in anyway, for tests).

use super::{Class, Draft, Hook, Refused};

pub static HOOK: Hook = Hook {
    name: "insertq",
    switch: "VICTORY_HOOK_INSERTQ",
    class: Class::Parity,
    what: "SSE4a's insertq without an exception each (CPUs that lack it)",
    plan,
    live: None,
    report: None,
};

/// Each `insertq xmm, xmm, length, index` and its bytes' length.
const SITES: [Site; 19] = [
    Site::new(0x27_C8F2, 9, 7, 8, 0),
    Site::new(0x27_E9F1, 8, 7, 24, 0),
    Site::new(0x2E_7FF1, 0, 1, 16, 16),
    Site::new(0x7F_1AC9, 11, 12, 16, 16),
    Site::new(0x7F_1B29, 4, 3, 16, 16),
    Site::new(0x7F_1B38, 5, 3, 16, 16),
    Site::new(0x7F_1B44, 6, 3, 16, 16),
    Site::new(0xF7_5FB3, 14, 13, 16, 16),
    Site::new(0xF7_62B7, 14, 13, 16, 16),
    Site::new(0xF7_65B5, 14, 13, 16, 16),
    Site::new(0xF7_68B0, 14, 13, 16, 16),
    Site::new(0x269_DCB2, 4, 5, 16, 48),
    Site::new(0x32B_C150, 0, 2, 16, 16),
    Site::new(0x43D_440E, 0, 0, 8, 8),
    Site::new(0x43D_491B, 0, 0, 8, 8),
    Site::new(0x455_BAC7, 1, 1, 8, 16),
    Site::new(0x508_4782, 0, 0, 8, 24),
    Site::new(0x546_D4A2, 0, 0, 8, 24),
    Site::new(0x55B_1811, 1, 1, 8, 24),
];

/// The low `len` bits of `src` go to bit `idx` of `dst`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Site {
    at: usize,
    dst: u8,
    src: u8,
    len: u8,
    idx: u8,
}

impl Site {
    const fn new(at: usize, dst: u8, src: u8, len: u8, idx: u8) -> Site {
        Site {
            at,
            dst,
            src,
            len,
            idx,
        }
    }

    /// The instruction as an assembler writes it.
    fn code(&self) -> Vec<u8> {
        let mut c = vec![0xF2];
        c.extend(rex(self.dst, self.src));
        c.extend([0x0F, 0x78, modrm(3, self.dst, self.src), self.len, self.idx]);
        c
    }

    /// The stub, for the address `at` (16-aligned).
    fn stub(&self) -> Vec<u8> {
        let (d, s) = (self.dst, self.src);
        let t = (0..).find(|t| *t != d && *t != s).unwrap_or(0);
        let mut c = vec![0x48, 0x8D, 0x64, 0x24, 0xE0]; // lea rsp, [rsp-20h]
        c.push(0xF3); // movdqu [rsp], t
        c.extend(rex(t, 0));
        c.extend([0x0F, 0x7F, modrm(0, t, 4), 0x24]);
        c.push(0xF3); // movq t, s (its upper half is 0)
        c.extend(rex(t, s));
        c.extend([0x0F, 0x7E, modrm(3, t, s)]);
        for (group, by) in [(6, 64 - self.len), (2, 64 - self.len - self.idx)] {
            c.push(0x66); // psllq t, by ; psrlq t, by
            c.extend(rex(0, t));
            c.extend([0x0F, 0x73, modrm(3, group, t), by]);
        }
        c.push(0x66); // pand d, [rip+mask]
        c.extend(rex(d, 0));
        c.extend([0x0F, 0xDB, modrm(0, d, 5)]);
        let disp = c.len();
        c.extend([0; 4]);
        let after = c.len();
        c.push(0x66); // por d, t
        c.extend(rex(d, t));
        c.extend([0x0F, 0xEB, modrm(3, d, t)]);
        c.push(0xF3); // movdqu t, [rsp]
        c.extend(rex(t, 0));
        c.extend([0x0F, 0x6F, modrm(0, t, 4), 0x24]);
        c.extend([0x48, 0x8D, 0x64, 0x24, 0x20, 0xC3]); // lea rsp, [rsp+20h] ; ret
        // The mask after it, aligned as `pand` wants it.
        c.resize(c.len().next_multiple_of(16), 0xCC);
        let mask = c.len();
        c[disp..after].copy_from_slice(&((mask - after) as u32).to_le_bytes());
        let field = (u64::MAX >> (64 - self.len)) << self.idx;
        c.extend((!field).to_le_bytes());
        c.extend(0u64.to_le_bytes());
        c
    }
}

/// The REX prefix that `reg` and `rm` need, if any.
fn rex(reg: u8, rm: u8) -> Option<u8> {
    let r = (reg >> 3) << 2 | rm >> 3;
    (r != 0).then_some(0x40 | r)
}

fn modrm(md: u8, reg: u8, rm: u8) -> u8 {
    md << 6 | (reg & 7) << 3 | rm & 7
}

/// Whether the CPU has SSE4a (CPUID 8000_0001h, ECX bit 6).
fn has_sse4a() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & (1 << 6) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    if has_sse4a() && !value.trim().eq_ignore_ascii_case("force") {
        return Err(Refused::NotNeeded("this CPU has the instruction"));
    }
    for site in &SITES {
        let to = d.place(&site.stub());
        let old = site.code();
        let mut new = vec![0xE8]; // call stub ; nop
        new.extend(d.rel32("insertq", site.at + 5, to)?);
        new.extend(if old.len() == 7 {
            &[0x66, 0x90][..]
        } else {
            &[0x90]
        });
        d.code("insertq", site.at, &old, &new)?;
    }
    Ok(format!("{} places", SITES.len()))
}

#[cfg(test)]
mod tests {
    use super::super::insn;
    use super::*;

    #[test]
    fn sites_are_the_instruction_that_the_decoder_knows() {
        for s in &SITES {
            let code = s.code();
            let i = insn::decode(&code).unwrap();
            assert_eq!(i.len, code.len());
            assert!(s.len > 0 && s.len + s.idx <= 64);
        }
        assert_eq!(
            SITES[0].code(),
            [0xF2, 0x44, 0x0F, 0x78, 0xCF, 0x08, 0x00],
            "xmm9 from xmm7"
        );
    }

    #[test]
    fn stubs_are_whole_instructions_that_read_their_own_mask() {
        for s in &SITES {
            let stub = s.stub();
            let (mut at, mut masks) = (0, 0);
            loop {
                let i = insn::decode(&stub[at..]).unwrap();
                if let Some(d) = i.rip_disp {
                    let disp = u32::from_le_bytes(stub[at + d..at + d + 4].try_into().unwrap());
                    let mask = at + i.len + disp as usize;
                    assert_eq!((mask % 16, mask + 16), (0, stub.len()));
                    masks += 1;
                }
                at += i.len;
                if i.ends {
                    break;
                }
            }
            assert_eq!(masks, 1);
        }
    }

    /// The stub run for real: every form in use, on both sides of the
    /// register file, against the bit field's definition.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn stubs_do_what_insertq_does() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for s in &SITES {
            let run = Runner::new(s);
            for _ in 0..200 {
                let before: [[u64; 2]; 16] = std::array::from_fn(|_| [next(), next()]);
                let after = run.call(&before);
                let ones = u64::MAX >> (64 - s.len);
                let (d, from) = (before[s.dst as usize][0], before[s.src as usize][0]);
                let want = d & !(ones << s.idx) | (from & ones) << s.idx;
                for r in 0..16 {
                    let want = if r == s.dst as usize {
                        [want, 0]
                    } else {
                        before[r]
                    };
                    assert_eq!(after[r], want, "{s:x?} xmm{r}");
                }
            }
        }
    }

    /// A stub in executable memory, called with every xmm register set.
    #[cfg(target_arch = "x86_64")]
    struct Runner(usize);

    #[cfg(target_arch = "x86_64")]
    impl Runner {
        fn new(s: &Site) -> Runner {
            Runner(super::super::exec::leak(&s.stub()))
        }

        fn call(&self, regs: &[[u64; 2]; 16]) -> [[u64; 2]; 16] {
            let mut out = [[0u64; 2]; 16];
            // SAFETY: the stub returns, keeps the stack, and touches xmm
            // registers only, all of which are declared.
            unsafe {
                std::arch::asm!(
                    "movdqu xmm0, [{i}]", "movdqu xmm1, [{i} + 16]",
                    "movdqu xmm2, [{i} + 32]", "movdqu xmm3, [{i} + 48]",
                    "movdqu xmm4, [{i} + 64]", "movdqu xmm5, [{i} + 80]",
                    "movdqu xmm6, [{i} + 96]", "movdqu xmm7, [{i} + 112]",
                    "movdqu xmm8, [{i} + 128]", "movdqu xmm9, [{i} + 144]",
                    "movdqu xmm10, [{i} + 160]", "movdqu xmm11, [{i} + 176]",
                    "movdqu xmm12, [{i} + 192]", "movdqu xmm13, [{i} + 208]",
                    "movdqu xmm14, [{i} + 224]", "movdqu xmm15, [{i} + 240]",
                    "call {f}",
                    "movdqu [{o}], xmm0", "movdqu [{o} + 16], xmm1",
                    "movdqu [{o} + 32], xmm2", "movdqu [{o} + 48], xmm3",
                    "movdqu [{o} + 64], xmm4", "movdqu [{o} + 80], xmm5",
                    "movdqu [{o} + 96], xmm6", "movdqu [{o} + 112], xmm7",
                    "movdqu [{o} + 128], xmm8", "movdqu [{o} + 144], xmm9",
                    "movdqu [{o} + 160], xmm10", "movdqu [{o} + 176], xmm11",
                    "movdqu [{o} + 192], xmm12", "movdqu [{o} + 208], xmm13",
                    "movdqu [{o} + 224], xmm14", "movdqu [{o} + 240], xmm15",
                    i = in(reg) regs.as_ptr(),
                    o = in(reg) out.as_mut_ptr(),
                    f = in(reg) self.0,
                    out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                    out("xmm4") _, out("xmm5") _, out("xmm6") _, out("xmm7") _,
                    out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _,
                    out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _,
                );
            }
            out
        }
    }
}
