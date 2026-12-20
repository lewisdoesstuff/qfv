//! Verified live RAGE9 graphics settings access (`game_scarlett_master.exe`
//! 1.0.2.1): checks all BLAKE3 code/data anchors once before any title code
//! runs, and if every anchor matches, exposes null-checked atomic reads/writes
//! for Tier-1 per-frame live graphics settings (zero title calls, aligned
//! 1-byte / 4-byte stores).
//!
//! If any anchor differs (another build of the title), live access stays
//! disabled and the in-game menu gracefully falls back to `settings.xml`
//! (next-launch persistence). No title bytes or strings are stored here.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

/// A BLAKE3-verified region of the title image (containing no relocations).
#[derive(Clone, Copy)]
pub struct Anchor {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// Anchors pinning the live settings holder pointer, manager vtable slot,
/// parser member offset tables, and Tier-1 mirror global stores (`1.0.2.1`).
pub const ANCHORS: [Anchor; 12] = [
    // flat getter (holder global +0xaad3ce0 -> vtbl[0x48] -> +0x450)
    Anchor {
        at: 0x504c1c0,
        len: 0x36,
        hash: "6f8bb4644f97da8cc5cd3bb09f4b6bee27466493f72a5413cacba44bc622da04",
    },
    // vtbl[0x48] = lea rax,[rcx+0x848]; ret
    Anchor {
        at: 0x5073a10,
        len: 0x8,
        hash: "42ff58b18d5eaada6ba4ebc9eb657dbc62c455a3cc5e9ba5bfff9120364298d4",
    },
    // apply: lodScale -> +0xa15e200
    Anchor {
        at: 0x224360a,
        len: 0x10,
        hash: "c2ece5fdb8bc433a1b08c9d087d91c06f4ec1e5b3ea6e19f43d507306538acbb",
    },
    // apply: maxTexUpgradesPerFrame / smallCullThreshold -> +0x6849848 / +0x684984c
    Anchor {
        at: 0x224362d,
        len: 0x34,
        hash: "57a9132eca3075c35f2dccdc7ce8ba18927e42d01fc1f17be9c9b990bc7e305b",
    },
    // apply: texLodScale_* -> +0x7453e20
    Anchor {
        at: 0x224366c,
        len: 0x5b,
        hash: "f5a7aee39fb2e2dc90f43d886e9d024a58b4739662e418c923866320034b7d41",
    },
    // per-frame motionBlurScale / motionBlurLimit sync
    Anchor {
        at: 0xca4290,
        len: 0x50,
        hash: "bdd30e9ea25c88eceeaab8df8dc8e1348f63a4979d12bd0a98c95787d705c389",
    },
    // per-frame sharpness sync (mgr+0xb10 -> +0xab46804)
    Anchor {
        at: 0x4506e0,
        len: 0x36,
        hash: "139b8cb8e06b07f6d9688bb39644ae3e255d54358ef68ac20750195b913756e6",
    },
    // apply helper: sharpen on/off -> +0xab467ff
    Anchor {
        at: 0x1bf6090,
        len: 0x14,
        hash: "1bf172c32c1db531f2408593fe5401d884f4f0d8faa6c85c5fb2c1a68da30318",
    },
    // vehicleLodBias setter (-> +0x8fe0850)
    Anchor {
        at: 0x5eef340,
        len: 0x9,
        hash: "488053b6185c4fc4cc28d96577e50e98b93ffa2aafffce614841d3eaebc7dba7",
    },
    // parser offset tables pinning every struct field offset
    Anchor {
        at: 0x6c3702a,
        len: 0x70,
        hash: "62b6ae6c8e3203212e0fd5bd910d7664d44423d52d7a788c98d330d1869655fe",
    },
    Anchor {
        at: 0x6c3859a,
        len: 0x140,
        hash: "5203423742a76fb75b4f116c7f2149defb0375971e6f6e30c7a4792d3b7a2fb5",
    },
    Anchor {
        at: 0x6c39282,
        len: 0x20,
        hash: "3a0c6c68f633519d83521bb18361bdbea8020e91d9f50ff43ee6463deaf09bf1",
    },
];

// Verified 1.0.2.1 RVAs and struct offsets (pinned by ANCHORS).
const HOLDER_GLOBAL_RVA: usize = 0xaad3ce0;
const MGR_IN_HOLDER_OFF: usize = 0x8;
const CURRENT_FLAT_IN_MGR: usize = 0xc98;
const SHARPNESS_SLIDER_IN_MGR: usize = 0xb10;

// Flat collection offsets (from `mgr + 0xc98`).
const OFF_LOD_SCALE: usize = 0xd4;
const OFF_TEX_LOD_GLOBAL: usize = 0xd8;
const OFF_SMALL_CULL: usize = 0x10c;
const OFF_MAX_TEX_UPGRADES: usize = 0x110;
const OFF_MOTION_BLUR_SCALE: usize = 0x124;
const OFF_SHARPEN_ON: usize = 0x160;
const OFF_VEHICLE_LOD_BIAS: usize = 0x184;

// Live mirror global RVAs (from `base`).
const MIRROR_LOD_SCALE_RVA: usize = 0xa15e200;
const MIRROR_TEX_LOD_GLOBAL_RVA: usize = 0x7453e20;
const MIRROR_SMALL_CULL_RVA: usize = 0x684984c;
const MIRROR_MAX_TEX_UPGRADES_RVA: usize = 0x6849848;
const MIRROR_SHARPEN_ON_RVA: usize = 0xab467ff;
const MIRROR_VEHICLE_LOD_BIAS_RVA: usize = 0x8fe0850;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);

/// Verifies every BLAKE3 anchor in `base..base+size` before title code runs.
/// Returns `true` and arms live access only if all 12 anchors match exactly.
///
/// # Safety
/// The title image at `base..base+size` must stay mapped for the process's
/// lifetime, and no title thread may have mutated `.data` yet.
pub unsafe fn verify_and_arm(base: usize, size: usize) -> bool {
    if std::env::var("VICTORY_LIVE_GAME_SETTINGS")
        .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "off"))
    {
        return false;
    }
    for anchor in &ANCHORS {
        if anchor.at.checked_add(anchor.len).is_none_or(|e| e > size) {
            return false;
        }
        // SAFETY: caller guarantees `base..base+size` is readable.
        let bytes =
            unsafe { std::slice::from_raw_parts((base + anchor.at) as *const u8, anchor.len) };
        if blake3::hash(bytes).to_hex().as_str() != anchor.hash {
            tracing::info!(
                at = format_args!("{:#x}", anchor.at),
                "live_settings: anchor mismatch (different title build); live RAGE9 hooks disabled"
            );
            return false;
        }
    }
    IMAGE_BASE.store(base, Relaxed);
    ARMED.store(true, Relaxed);
    tracing::info!(
        anchors = ANCHORS.len(),
        "live_settings: all BLAKE3 anchors matched; live RAGE9 graphics hooks armed"
    );
    true
}

/// Resolves `(base, mgr, current_flat)` on every call, null-checking both
/// pointer levels so pre-boot and post-shutdown calls return `None` safely.
fn resolve_ptrs() -> Option<(usize, usize, usize)> {
    if !ARMED.load(Relaxed) {
        return None;
    }
    let base = IMAGE_BASE.load(Relaxed);
    if base == 0 {
        return None;
    }
    // SAFETY: anchors verified this exact global holds a pointer to the 16-byte
    // settings holder (`0` before boot or after shutdown).
    let holder = unsafe { std::ptr::read_volatile((base + HOLDER_GLOBAL_RVA) as *const usize) };
    if holder < 0x10000 {
        return None;
    }
    let mgr = unsafe { std::ptr::read_volatile((holder + MGR_IN_HOLDER_OFF) as *const usize) };
    if mgr < 0x10000 {
        return None;
    }
    Some((base, mgr, mgr + CURRENT_FLAT_IN_MGR))
}

/// Which Tier-1 live setting to read or write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveField {
    SharpenEnabled,
    MotionBlurScale,
    SharpenIntensity,
    LodScale,
    TexLodGlobal,
    VehicleLodBias,
    SmallCull,
    MaxTexUpgrades,
}

pub fn read_bool(field: LiveField) -> Option<bool> {
    let (base, _mgr, flat) = resolve_ptrs()?;
    match field {
        LiveField::SharpenEnabled => {
            // SAFETY: naturally aligned u8 read from verified live global.
            let v = unsafe { std::ptr::read_volatile((base + MIRROR_SHARPEN_ON_RVA) as *const u8) };
            let _ = flat;
            Some(v != 0)
        }
        _ => None,
    }
}

pub fn write_bool(field: LiveField, val: bool) -> bool {
    let Some((base, _mgr, flat)) = resolve_ptrs() else {
        return false;
    };
    match field {
        LiveField::SharpenEnabled => {
            let b = u8::from(val);
            // Write struct first, live mirror second.
            // SAFETY: naturally aligned 1-byte stores at verified offsets.
            unsafe {
                std::ptr::write_volatile((flat + OFF_SHARPEN_ON) as *mut u8, b);
                std::ptr::write_volatile((base + MIRROR_SHARPEN_ON_RVA) as *mut u8, b);
            }
            true
        }
        _ => false,
    }
}

pub fn read_f32(field: LiveField) -> Option<f32> {
    let (base, mgr, flat) = resolve_ptrs()?;
    // SAFETY: naturally aligned 4-byte float reads at verified offsets.
    let val = unsafe {
        match field {
            LiveField::MotionBlurScale => {
                std::ptr::read_volatile((flat + OFF_MOTION_BLUR_SCALE) as *const f32)
            }
            LiveField::SharpenIntensity => {
                std::ptr::read_volatile((mgr + SHARPNESS_SLIDER_IN_MGR) as *const f32)
            }
            LiveField::LodScale => {
                std::ptr::read_volatile((base + MIRROR_LOD_SCALE_RVA) as *const f32)
            }
            LiveField::TexLodGlobal => {
                std::ptr::read_volatile((base + MIRROR_TEX_LOD_GLOBAL_RVA) as *const f32)
            }
            LiveField::VehicleLodBias => {
                std::ptr::read_volatile((base + MIRROR_VEHICLE_LOD_BIAS_RVA) as *const f32)
            }
            LiveField::SmallCull => {
                std::ptr::read_volatile((base + MIRROR_SMALL_CULL_RVA) as *const f32)
            }
            LiveField::MaxTexUpgrades => {
                std::ptr::read_volatile((base + MIRROR_MAX_TEX_UPGRADES_RVA) as *const i32) as f32
            }
            LiveField::SharpenEnabled => return None,
        }
    };
    val.is_finite().then_some(val)
}

pub fn write_f32(field: LiveField, val: f32) -> bool {
    if !val.is_finite() {
        return false;
    }
    let Some((base, mgr, flat)) = resolve_ptrs() else {
        return false;
    };
    // Write struct first, mirror global second (all 4-byte aligned, atomic on x86-64).
    // SAFETY: verified offsets pinned by ANCHORS.
    unsafe {
        match field {
            LiveField::MotionBlurScale => {
                std::ptr::write_volatile((flat + OFF_MOTION_BLUR_SCALE) as *mut f32, val);
                true
            }
            LiveField::SharpenIntensity => {
                std::ptr::write_volatile((mgr + SHARPNESS_SLIDER_IN_MGR) as *mut f32, val);
                true
            }
            LiveField::LodScale => {
                std::ptr::write_volatile((flat + OFF_LOD_SCALE) as *mut f32, val);
                std::ptr::write_volatile((base + MIRROR_LOD_SCALE_RVA) as *mut f32, val);
                true
            }
            LiveField::TexLodGlobal => {
                std::ptr::write_volatile((flat + OFF_TEX_LOD_GLOBAL) as *mut f32, val);
                std::ptr::write_volatile((base + MIRROR_TEX_LOD_GLOBAL_RVA) as *mut f32, val);
                true
            }
            LiveField::VehicleLodBias => {
                std::ptr::write_volatile((flat + OFF_VEHICLE_LOD_BIAS) as *mut f32, val);
                std::ptr::write_volatile((base + MIRROR_VEHICLE_LOD_BIAS_RVA) as *mut f32, val);
                true
            }
            LiveField::SmallCull => {
                std::ptr::write_volatile((flat + OFF_SMALL_CULL) as *mut f32, val);
                std::ptr::write_volatile((base + MIRROR_SMALL_CULL_RVA) as *mut f32, val);
                true
            }
            LiveField::MaxTexUpgrades => {
                let n = (val.round() as i32).clamp(1, 32);
                std::ptr::write_volatile((flat + OFF_MAX_TEX_UPGRADES) as *mut i32, n);
                std::ptr::write_volatile((base + MIRROR_MAX_TEX_UPGRADES_RVA) as *mut i32, n);
                true
            }
            LiveField::SharpenEnabled => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_are_valid_blake3_hex() {
        for a in &ANCHORS {
            assert_eq!(a.hash.len(), 64);
            assert!(a.hash.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(a.len > 0);
        }
    }

    #[test]
    fn unarmed_reads_and_writes_are_noops() {
        assert_eq!(read_bool(LiveField::SharpenEnabled), None);
        assert_eq!(read_f32(LiveField::LodScale), None);
        assert!(!write_f32(LiveField::LodScale, 1.0));
    }
}
