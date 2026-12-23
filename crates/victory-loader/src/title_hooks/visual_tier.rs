//! Numbers of the title's visual tuning, scaled as it reads them.
//!
//! `VICTORY_HOOK_VISUAL_TIER=probes:0.5,lights:0.7,lod-lights:0.7,series-s`
//!
//! The title reads about 1,750 tuning numbers when it starts, each by the hash
//! of its name through one function ([`READ`]): `(hash, default) -> number`.
//! This hook passes every read on and scales the answer for a few of them:
//!
//! | Word | Scales | Effect of less |
//! |---|---|---|
//! | `probes` | world light probes updated a frame (four budgets of 256) | the same probes over more frames: indirect light follows changes later |
//! | `lights` | distances at which lights, their shadows and their highlights end, for lights that have none of their own | fewer far lights |
//! | `lod-lights` | ranges of the far lights that stand for real ones | fewer lights on the horizon |
//!
//! `series-s` makes the function look for the Series S value of every
//! number first, where the title has one, not the Series X value
//! ([`VARIANT`]). Those are values that its makers chose and tested.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, share};

pub static HOOK: Hook = Hook {
    name: "visual-tier",
    switch: "VICTORY_HOOK_VISUAL_TIER",
    class: Class::Tier,
    what: "light probe budget, light distances, Series S tuning",
    plan,
    live: None,
    report: None,
};

/// `read(ecx hash, xmm1 default) -> xmm0`: a push, the frame, the hash kept,
/// the default stored.
const READ: usize = 0x501_ACA0;
const READ_CODE: [u8; 13] = [
    0x56, 0x48, 0x83, 0xEC, 0x30, 0x89, 0xCE, 0xC5, 0xFA, 0x11, 0x4C, 0x24, 0x2C,
];
/// The choice of the console whose value comes first: `jne` to Series S's.
const VARIANT: usize = 0x501_ACFC;
const VARIANT_CODE: [u8; 2] = [0x75, 0x0C];
const VARIANT_NEW: [u8; 2] = [0xEB, 0x0C];

/// Numbers that are scaled together.
struct Group {
    key: &'static str,
    /// Hashes of the numbers' names.
    hashes: &'static [u32],
    /// The smallest share that may be asked for.
    least: f32,
    /// A scaled number never goes below this.
    floor: f32,
    /// The title keeps these as whole numbers.
    whole: bool,
}

const GROUPS: [Group; 3] = [
    Group {
        key: "probes",
        hashes: &[0xA5E2_DBEF, 0x8F95_1E81, 0x222D_4619, 0x196F_013A],
        least: 0.125,
        floor: 32.0,
        whole: true,
    },
    Group {
        key: "lights",
        hashes: &[
            0x2920_7FA4,
            0xF696_137C,
            0x4DD9_8BDF,
            0x3752_3EA3,
            0xAB88_1670,
        ],
        least: 0.25,
        floor: 1.0,
        whole: false,
    },
    Group {
        key: "lod-lights",
        hashes: &[0x29A9_A31A, 0xD80D_37D8, 0x778E_C49D],
        least: 0.25,
        floor: 1.0,
        whole: false,
    },
];

/// Each group's share, as bits of an `f32`.
static SHARES: [AtomicU32; GROUPS.len()] =
    [const { AtomicU32::new(1.0f32.to_bits()) }; GROUPS.len()];
/// The title's function, behind the hook.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// The switch's value: each group's share, and whether Series S's numbers
/// come first.
fn parse(value: &str) -> Result<([f32; GROUPS.len()], bool), Refused> {
    let mut shares = [1.0; GROUPS.len()];
    let mut series_s = false;
    for (key, v) in super::pairs(value) {
        if key == "series-s" && v.is_empty() {
            series_s = true;
        } else if let Some(g) = GROUPS.iter().position(|g| g.key == key) {
            shares[g] = share(&key, &v, GROUPS[g].least)?;
        } else {
            return Err(Refused::Value(format!(
                "{key}: expected probes, lights or lod-lights with a share, or series-s"
            )));
        }
    }
    if !series_s && shares == [1.0; GROUPS.len()] {
        return Err(Refused::Value("nothing asked for".into()));
    }
    Ok((shares, series_s))
}

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let (shares, series_s) = parse(value)?;
    let mut says = Vec::new();
    if shares != [1.0; GROUPS.len()] {
        let hook = read as *const () as usize;
        let original = d.detour("visual tuning read", READ, &READ_CODE, hook)?;
        ORIGINAL.store(original, Relaxed);
        for ((g, to), k) in GROUPS.iter().zip(&SHARES).zip(shares) {
            to.store(k.to_bits(), Relaxed);
            if k != 1.0 {
                says.push(format!("{} x{k}", g.key));
            }
        }
    }
    if series_s {
        d.code(
            "visual tuning's console",
            VARIANT,
            &VARIANT_CODE,
            &VARIANT_NEW,
        )?;
        says.push("Series S numbers first".into());
    }
    Ok(says.join(", "))
}

/// `number`, scaled if its name is in a group.
fn scaled(hash: u32, number: f32, shares: &[AtomicU32; GROUPS.len()]) -> f32 {
    for (g, k) in GROUPS.iter().zip(shares) {
        if g.hashes.contains(&hash) {
            let k = f32::from_bits(k.load(Relaxed));
            // One at or below the floor already stays as it is.
            return if k == 1.0 || number <= g.floor {
                number
            } else {
                let less = (number * k).max(g.floor);
                if g.whole { less.trunc() } else { less }
            };
        }
    }
    number
}

/// In front of the title's function.
extern "win64" fn read(hash: u32, default: f32) -> f32 {
    // SAFETY: the displaced start of the title's function, which goes on into
    // it (set before the hook was).
    let original: extern "win64" fn(u32, f32) -> f32 =
        unsafe { std::mem::transmute(ORIGINAL.load(Relaxed)) };
    let number = original(hash, default);
    // Some numbers have the value that the title holds now as their default.
    // When it reads those again, that is the answer it got here before.
    static GIVEN: [AtomicU32; SLOTS] = [const { AtomicU32::new(f32::NAN.to_bits()) }; SLOTS];
    let given = slot(hash).map(|i| &GIVEN[i]);
    if let Some(given) = given
        && number.to_bits() == default.to_bits()
        && number.to_bits() == given.load(Relaxed)
    {
        return number;
    }
    let less = scaled(hash, number, &SHARES);
    if let Some(given) = given {
        given.store(less.to_bits(), Relaxed);
    }
    less
}

/// Room for each number of every group, and a number's place in it.
const SLOTS: usize = 12;

fn slot(hash: u32) -> Option<usize> {
    GROUPS
        .iter()
        .flat_map(|g| g.hashes)
        .position(|h| *h == hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_named_numbers_are_scaled() {
        let shares = [0.5f32, 0.7, 1.0].map(|k| AtomicU32::new(k.to_bits()));
        let of = |hash, n| scaled(hash, n, &shares);
        assert_eq!(of(0xA5E2_DBEF, 256.0), 128.0);
        assert_eq!(of(0xA5E2_DBEF, 40.0), 32.0, "the floor");
        assert_eq!(of(0xA5E2_DBEF, 16.0), 16.0, "never up to the floor");
        assert_eq!(of(0x2920_7FA4, 1000.0), 700.0);
        assert_eq!(of(0x29A9_A31A, 500.0), 500.0, "its share is 1");
        assert_eq!(of(0x1234_5678, 256.0), 256.0);
        let numbers: usize = GROUPS.iter().map(|g| g.hashes.len()).sum();
        assert_eq!(numbers, SLOTS);
        assert_eq!((slot(0xA5E2_DBEF), slot(0x778E_C49D)), (Some(0), Some(11)));
        // Whole where the title keeps whole numbers.
        let shares = [0.7f32, 0.7, 1.0].map(|k| AtomicU32::new(k.to_bits()));
        assert_eq!(scaled(0xA5E2_DBEF, 256.0, &shares), 179.0);
    }

    #[test]
    fn the_switch_names_groups() {
        assert_eq!(
            parse("probes:0.5,series-s").unwrap(),
            ([0.5, 1.0, 1.0], true)
        );
        assert_eq!(parse("series-s").unwrap(), ([1.0; 3], true));
        for bad in [
            "1",
            "probes",
            "probes:0.01",
            "lights:2",
            "fog:0.5",
            "lights:1",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
