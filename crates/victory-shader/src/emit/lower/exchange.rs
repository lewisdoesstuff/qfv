//! `VICTORY_WAVE_EXCHANGE_OPT` (on; `=0`: the exchanges and barriers as before Wave 10C; part
//! of the translation through `TRANSLATION_SWITCHES`): a console wave64 compute program run as
//! two host waves of 32 hands values between its halves through shared memory
//! ([`Lower::exchange_halves`], a lane read at a computed lane): each exchange is a write, a
//! group barrier, the reads, and a second barrier so that the next exchange does not overwrite
//! what the other half still reads. The shadow programs run 45-57 of them
//! (`CS_ShadowRenderTiledCascadesAlphaCB`: 91 group barriers).
//!
//! With the switch:
//! - successive exchanges alternate between two shared arrays of their own (`xchg0`, `xchg1`,
//!   four dwords per console wave), so one exchange's reads and the next one's write touch
//!   different memory and the second barrier orders nothing there. The group barriers that
//!   order no conflicting shared-memory access are then dropped (`bitcode/barriers.rs`), these
//!   and any other of the program's; one where the next exchange uses the same array (a loop
//!   of one exchange, a path that skips one) stays;
//! - two values exchanged at the same place (a first-lane read's "which half has a lane" with
//!   the value; the two dwords of a 64-bit sum) go in one exchange.
//!
//! Each exchange still writes before its first barrier and reads after it, so every value read
//! is the one the other half wrote for it: the same values as before, in fewer meetings.

use super::*;

/// Whether the switch is on (unless `=0`).
pub(in crate::emit) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_EXCHANGE_OPT").is_none_or(|v| v != "0"))
}

/// Dwords of each exchange array per console wave: two values, one for each half.
pub(super) const WORDS: u32 = 4;

/// Whether a program with `lds_dwords` of its own (and `wave_base`'s counter) and groups of
/// `group` threads takes its exchanges in the two arrays: with the switch, where the whole
/// fits D3D12's 32 KiB of group-shared memory (else they go past its LDS as before).
pub(super) fn fits(lds_dwords: u32, group: u32) -> bool {
    on() && (lds_dwords + 1 + 2 * WORDS * group.div_ceil(64)) * 4 <= 32 * 1024
}

/// The two exchange arrays, made on first use, and which one the next exchange takes.
pub(super) struct Sets {
    on: bool,
    next: usize,
    arrays: [Option<V>; 2],
}

impl Sets {
    /// `on`: the program's exchanges use the arrays ([`fits`]).
    pub(super) fn new(on: bool) -> Sets {
        Sets {
            on,
            next: 0,
            arrays: [None; 2],
        }
    }

    pub(super) fn on(&self) -> bool {
        self.on
    }
}

impl Lower<'_> {
    /// The shared array the next exchange uses, and the index in it of the first exchange dword
    /// of this thread's console wave ([`Self::exchange_pair`]). With the switch, the two
    /// exchange arrays in turn; without it, the program's LDS at `slot`.
    pub(super) fn exchange_at(&mut self, slot: u32) -> (V, V) {
        if !self.xsets.on() {
            let pair = self.exchange_pair(slot);
            return (self.s.lds(), pair);
        }
        let k = self.xsets.next;
        self.xsets.next ^= 1;
        let array = match self.xsets.arrays[k] {
            Some(a) => a,
            None => {
                let waves = match self.x.native.io {
                    StageIo::Cs(cs) => cs.threads.iter().product::<u32>().div_ceil(64),
                    _ => 1,
                };
                let i32t = self.s.t.i32;
                let ty = self.s.m.array(WORDS * waves.max(1), i32t);
                let g = self
                    .s
                    .m
                    .global(if k == 0 { "xchg0" } else { "xchg1" }, ty, 3);
                self.xsets.arrays[k] = Some(g);
                g
            }
        };
        let pair = self.exchange_pair(slot);
        (array, pair)
    }

    /// [`Self::exchange_halves`] of `a` and of `b`, in one exchange with the switch: each host
    /// wave gives its two values for its half, and both get (lower half's, upper half's) of
    /// each.
    pub(super) fn exchange_halves2(&mut self, at: usize, a: V, b: V) -> ((V, V), (V, V)) {
        let slot = match &self.exchange {
            Some((slot, false, _)) if self.xsets.on() && !self.local => *slot,
            // (no other half, each half on its own, or the switch off: as before)
            _ => {
                let x = self.exchange_halves(at, a);
                let y = self.exchange_halves(at, b);
                return (x, y);
            }
        };
        let (array, pair) = self.exchange_at(slot);
        let cl = self.console_lane();
        let (five, two) = (self.s.m.i32(5), self.s.m.i32(2));
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let ia = self.s.m.bin(at, Bin::Add, pair, half);
        let ib = self.s.m.bin(at, Bin::Add, ia, two);
        let pa = self.s.m.element(at, array, ia);
        self.s.m.store(at, pa, a);
        let pb = self.s.m.element(at, array, ib);
        self.s.m.store(at, pb, b);
        self.group_sync(at);
        let mut got = [a; 4];
        for (k, g) in got.iter_mut().enumerate() {
            let off = self.s.m.i32(k as u32);
            let i = self.s.m.bin(at, Bin::Add, pair, off);
            let p = self.s.m.element(at, array, i);
            *g = self.s.m.load(at, p);
        }
        // (the barrier pass drops this one where the next exchange uses the other array)
        self.group_sync(at);
        ((got[0], got[1]), (got[2], got[3]))
    }
}
