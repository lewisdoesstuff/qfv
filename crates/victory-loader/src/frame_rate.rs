//! The title's internal frame-rate & simulation-step cap (`VICTORY_FPS` /
//! `VICTORY_FRAME_RATE`, opt-out via `VICTORY_TITLE_FPS=off`).
//!
//! Without this patch, overriding `SetFrameIntervalX` in `victory-gpu::frame`
//! lets the title present faster than 30 fps while the title itself still
//! reads `30` from its graphics settings (`+0x210`), keeping `frame_us =
//! 33333` (`+0x98f84ac`) and clamping the simulation's minimum timestep
//! (`+0x2241fd0` -> `+0x6849844`) to `1/30 s` per frame. Every frame shorter
//! than 33.3 ms then advances game time by a full 33.3 ms (running at 1.33x
//! speed at 40 fps, 2x speed at 60 fps).
//!
//! Derived from the sandbar fork's `crates/victory-loader/src/frame_rate.rs`
//! (commit `79ae87cc0`, GPL-3.0): three BLAKE3-verified reads of `+0x210` in
//! `game_scarlett_master.exe` 1.0.2.1 are patched together at load (all three
//! or none; no title bytes are stored here) so `frame_us`, the title's own
//! QPC limiter (`+0x120530`), script rate queries (`+0x3eaf5d0`), per-frame
//! scalers (`+0x234490`), and the simulation's minimum step (`1 / rate`) all
//! match the requested rate.

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    /// This site matched, but another site could not be patched.
    Withheld,
    Failed(&'static str),
}

/// What a site in the title's image does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `mov eax, [reg+210h]` before `frame_us` is computed: becomes
    /// `mov eax, rate ; nop` (6 bytes).
    Load,
    /// `+0x2241fd0`, the rate the simulation timers' minimum step (`1 / rate`,
    /// `+0x6849844`) is derived from: `cmp dword [rax+210h], 0` becomes
    /// `mov eax, rate ; jmp +13` to its `vcvtsi2ss` (7 bytes). Uses `1000`
    /// for unlimited (`rate == 0`).
    SimRate,
}

/// A read of the setting to patch: its image offset, kind, and the length and
/// BLAKE3 hash (hex) of the bytes checked before anything is written.
#[derive(Clone, Copy)]
pub struct Site {
    pub at: usize,
    pub kind: Kind,
    pub len: usize,
    pub hash: &'static str,
}

/// The three reads (`game_scarlett_master.exe` 1.0.2.1, image offsets).
pub const SITES: [Site; 3] = [
    // +0x1e0fb30: mov eax, [rdi+210h] ... mov [+0x98f84ac], eax
    Site {
        at: 0x1e0fc62,
        kind: Kind::Load,
        len: 56,
        hash: "cd1788fdbef9991dd4f69d96f68c438bd9b739b149e532c4839db140f95ad6e7",
    },
    // +0x22434a0: mov eax, [rsi+210h] ... mov [+0x98f84ac], eax
    Site {
        at: 0x224359a,
        kind: Kind::Load,
        len: 58,
        hash: "dbf806417dd47b8d671825844b93516843e04d5c43cc3bc157cd473d9b905e50",
    },
    // +0x2241fd0: cmp dword [rax+210h], 0 ; je ; call ; mov eax, [rax+210h] ; vcvtsi2ss xmm0, xmm0, rax
    Site {
        at: 0x2241fdb,
        kind: Kind::SimRate,
        len: 25,
        hash: "8f23569c5501b2bf3c68aab953ce563647a47e6d2c872e4273b51a9d7f2365f1",
    },
];

/// Parses a `VICTORY_FPS` / `VICTORY_FRAME_RATE` value into the title rate:
/// `None` for unset / `"0"` / `"title"` (leave title untouched), `Some(0)` for
/// `"unlimited"` / `"uncapped"` (title's "no limit", 1000 Hz sim floor), or
/// `Some(rate.clamp(1, 1000))` for a positive integer.
pub fn parse_rate(raw: &str) -> Option<u32> {
    let s = raw.trim();
    if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("title") {
        return None;
    }
    if s.eq_ignore_ascii_case("unlimited") || s.eq_ignore_ascii_case("uncapped") {
        return Some(0);
    }
    match s.parse::<u32>() {
        Ok(fps) if fps > 0 => Some(fps.clamp(1, 1000)),
        _ => None,
    }
}

/// The rate asked for by the environment (`VICTORY_TITLE_FPS`, else
/// `VICTORY_FPS`, else `VICTORY_FRAME_RATE`). `VICTORY_TITLE_FPS=off`
/// explicitly disables the title patch.
pub fn asked_rate() -> Option<u32> {
    if let Ok(explicit) = std::env::var("VICTORY_TITLE_FPS") {
        let s = explicit.trim();
        if s.eq_ignore_ascii_case("off") {
            return None;
        }
        if !s.is_empty() {
            return parse_rate(s);
        }
    }
    let raw = std::env::var("VICTORY_FPS")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var("VICTORY_FRAME_RATE").ok())?;
    parse_rate(&raw)
}

/// Replacement machine code for `site` at `rate` (`0` = unlimited).
pub fn replacement(kind: Kind, rate: u32) -> Vec<u8> {
    match kind {
        // mov eax, rate ; nop
        Kind::Load => {
            let r = rate.to_le_bytes();
            vec![0xb8, r[0], r[1], r[2], r[3], 0x90]
        }
        // mov eax, rate ; jmp +13 (lands 20 bytes on, at vcvtsi2ss)
        Kind::SimRate => {
            let r = (if rate == 0 { 1000 } else { rate }).to_le_bytes();
            vec![0xb8, r[0], r[1], r[2], r[3], 0xeb, 0x0d]
        }
    }
}

/// Patches all frame-rate sites together before any title code runs.
/// Every site must match its BLAKE3 hash and be writable before any byte is
/// changed.
///
/// # Safety
/// The image stays mapped and all in-range sites are readable. No thread
/// executes its code or changes its mappings until this call returns.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, rate: u32, sites: &[Site]) -> Vec<Patched> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let instructions: Vec<_> = sites
        .iter()
        .map(|site| replacement(site.kind, rate))
        .collect();
    let mut results: Vec<_> = sites
        .iter()
        .zip(&instructions)
        .map(|(site, code)| {
            if site.len < code.len() || site.at.checked_add(site.len).is_none_or(|end| end > size) {
                return Patched::Failed("outside the image");
            }
            // SAFETY: caller guarantees readability and stable mappings.
            let bytes =
                unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.len) };
            if blake3::hash(bytes).to_hex().as_str() == site.hash {
                Patched::Done
            } else {
                Patched::Differs
            }
        })
        .collect();

    let mut permissions = Vec::with_capacity(sites.len() * 2);
    if results.iter().all(|&done| done == Patched::Done) {
        'sites: for (index, (site, code)) in sites.iter().zip(&instructions).enumerate() {
            let start = base + site.at;
            for at in [start, start + code.len() - 1] {
                let mut old = 0;
                // SAFETY: site is inside the image and no title code is running.
                if unsafe { VirtualProtect(at as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) }
                    == 0
                {
                    results[index] = Patched::Failed("Windows would not make it writable");
                    break 'sites;
                }
                permissions.push((at, old));
            }
        }
    }

    if results.iter().all(|&done| done == Patched::Done) {
        for (site, code) in sites.iter().zip(&instructions) {
            let at = base + site.at;
            // SAFETY: every page of this instruction is writable and no title
            // code has started executing yet.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
                if FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len()) == 0 {
                    tracing::warn!(
                        offset = site.at,
                        "frame rate: instruction cache flush failed"
                    );
                }
            }
        }
    } else {
        for result in &mut results {
            if *result == Patched::Done {
                *result = Patched::Withheld;
            }
        }
    }

    for (at, old) in permissions.into_iter().rev() {
        let mut ignored = 0;
        // SAFETY: restoring the protection saved above.
        unsafe { VirtualProtect(at as *const _, 1, old, &mut ignored) };
    }

    results
}

/// Applies the title frame-rate & simulation-step patch when `VICTORY_FPS` or
/// `VICTORY_FRAME_RATE` requests a rate.
///
/// # Safety
/// Same requirements as [`apply`]: the title image is mapped and no thread is
/// executing its code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    let Some(rate) = asked_rate() else {
        return;
    };
    // SAFETY: forwarded from caller.
    let results = unsafe { apply(base, size, rate, &SITES) };
    let patched = results.iter().filter(|&&r| r == Patched::Done).count();
    if patched == SITES.len() {
        let sim_rate = if rate == 0 { 1000 } else { rate };
        tracing::info!(
            rate,
            sim_rate,
            sites = patched,
            "frame rate: patched title frame time and simulation minimum step"
        );
    } else {
        tracing::warn!(
            rate,
            ?results,
            "frame rate: title sites did not match; simulation step left at title default"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rate_matches_victory_fps_semantics() {
        assert_eq!(parse_rate(""), None);
        assert_eq!(parse_rate("0"), None);
        assert_eq!(parse_rate("title"), None);
        assert_eq!(parse_rate("TITLE"), None);
        assert_eq!(parse_rate("unlimited"), Some(0));
        assert_eq!(parse_rate("UNCAPPED"), Some(0));
        assert_eq!(parse_rate("60"), Some(60));
        assert_eq!(parse_rate("120"), Some(120));
        assert_eq!(parse_rate("2400"), Some(1000));
        assert_eq!(parse_rate("bogus"), None);
    }

    #[test]
    fn replacements_and_site_hashes_are_well_formed() {
        let code = replacement(Kind::SimRate, 60);
        assert_eq!(
            code.len() + usize::from(code[6]),
            20,
            "jump must land 20 bytes on, at vcvtsi2ss"
        );
        assert_eq!(replacement(Kind::Load, 60), [0xb8, 60, 0, 0, 0, 0x90]);
        assert_eq!(replacement(Kind::SimRate, 0)[1..5], 1000u32.to_le_bytes());
        for site in &SITES {
            assert_eq!(site.hash.len(), 64);
            assert!(site.hash.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(site.len >= replacement(site.kind, 60).len());
        }
    }
}
