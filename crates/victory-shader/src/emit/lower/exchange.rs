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

/// Whether `VICTORY_SHADER_WAVE64_PER_LANE` is enabled (default ON unless `=0`/`off`):
/// allows per-lane wave64 lowering to emulate cross-half `ds_bpermute_b32` via a
/// workgroup-shared LDS staging buffer when every lane of the workgroup reaches the block,
/// falling back cleanly to `pairs` on divergent control flow or LDS budget exhaustion.
pub(crate) fn wave64_per_lane() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WAVE64_PER_LANE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_WAVE64_PER_LANE").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off"))
        })
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`wave64_per_lane`], for its thread only.
    pub(crate) static TEST_WAVE64_PER_LANE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Dwords of each exchange array per console wave: two values, one for each half.
pub(super) const WORDS: u32 = 4;

/// Dwords of each `ds_bpermute_b32` staging array per console wave: one slot per console lane.
const BPERM_WORDS: u32 = 64;

/// Whether a program with `lds_dwords` of its own (and `wave_base`'s counter) and groups of
/// `group` threads takes its exchanges in the two arrays: with the switch, where the whole
/// fits D3D12's 32 KiB of group-shared memory (else they go past its LDS as before).
pub(super) fn fits(lds_dwords: u32, group: u32) -> bool {
    on() && (lds_dwords + 1 + 2 * WORDS * group.div_ceil(64)) * 4 <= 32 * 1024
}

/// The two exchange arrays, made on first use, and which one the next exchange takes.
/// Also tracks lazy `ds_bpermute_b32` staging arrays for per-lane wave64 lowering.
pub(super) struct Sets {
    on: bool,
    next: usize,
    arrays: [Option<V>; 2],
    bperm_next: usize,
    bperm_arrays: [Option<V>; 2],
}

impl Sets {
    /// `on`: the program's exchanges use the arrays ([`fits`]).
    pub(super) fn new(on: bool) -> Sets {
        Sets {
            on,
            next: 0,
            arrays: [None; 2],
            bperm_next: 0,
            bperm_arrays: [None; 2],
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

    /// Emulates `ds_bpermute_b32` across two 32-lane host waves representing one 64-lane
    /// console wave by staging each lane's guarded value `x` into a per-console-wave 64-dword
    /// workgroup-shared array (`bperm0`/`bperm1`), synchronizing, and reading `src` (`0..63`).
    ///
    /// Strictly requires uniform workgroup convergence (`all_lanes` and `group_all`) and
    /// enough remaining LDS inside D3D12's 32 KiB budget; otherwise calls `need(self.cur_ir)`
    /// and returns `Err("a lane permute across two host waves")` so the shader falls back
    /// cleanly to `pairs`.
    pub(super) fn bperm_halves(&mut self, at: usize, src: V, x: V) -> Result<V, Why> {
        const WHY: Why = "a lane permute across two host waves";
        if !wave64_per_lane() || self.local {
            return Err(WHY);
        }
        if !self.all_lanes(self.cur_ir) {
            need(self.cur_ir);
            return Err(WHY);
        }
        if self
            .group_all
            .as_ref()
            .is_some_and(|all| !all.get(self.cur_ir).copied().unwrap_or(false))
        {
            need(self.cur_ir);
            return Err(WHY);
        }
        let waves = match self.x.native.io {
            StageIo::Cs(cs) => cs.threads.iter().product::<u32>().div_ceil(64).max(1),
            _ => return Err(WHY),
        };
        let xchg_dwords = if self.xsets.on() {
            2 * WORDS * waves
        } else {
            2 * waves
        };
        let base_dwords = self.s.lds_dwords + 1 + xchg_dwords;
        let single_bytes = (base_dwords + BPERM_WORDS * waves) * 4;
        if single_bytes > 32 * 1024 {
            return Err(WHY);
        }
        let double = (base_dwords + 2 * BPERM_WORDS * waves) * 4 <= 32 * 1024;
        let k = if double {
            let k = self.xsets.bperm_next;
            self.xsets.bperm_next ^= 1;
            k
        } else {
            0
        };
        let array = match self.xsets.bperm_arrays[k] {
            Some(a) => a,
            None => {
                let i32t = self.s.t.i32;
                let ty = self.s.m.array(BPERM_WORDS * waves, i32t);
                let g = self
                    .s
                    .m
                    .global(if k == 0 { "bperm0" } else { "bperm1" }, ty, 3);
                self.xsets.bperm_arrays[k] = Some(g);
                g
            }
        };
        let cl = self.console_lane();
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(at, Bin::LShr, thread, six);
        let wave_off = self.s.m.bin(at, Bin::Shl, wave, six);
        let w_idx = self.s.m.bin(at, Bin::Add, wave_off, cl);
        let w_ptr = self.s.m.element(at, array, w_idx);
        self.s.m.store(at, w_ptr, x);
        self.group_sync(at);
        let r_idx = self.s.m.bin(at, Bin::Add, wave_off, src);
        let r_ptr = self.s.m.element(at, array, r_idx);
        let r = self.s.m.load(at, r_ptr);
        self.group_sync(at);
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave64_per_lane_switch_respects_test_override() {
        assert!(wave64_per_lane());
        TEST_WAVE64_PER_LANE.set(Some(false));
        assert!(!wave64_per_lane());
        TEST_WAVE64_PER_LANE.set(Some(true));
        assert!(wave64_per_lane());
        TEST_WAVE64_PER_LANE.set(None);
    }
}
