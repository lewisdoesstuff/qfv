//! The title's own quality levels, lowered as its settings are applied.
//!
//! `VICTORY_HOOK_SETTINGS_TIER=gi:low,ai:medium,...`
//!
//! The title carries the quality levels of its engine (low, medium, high,
//! ultra) for each part of the picture, with their tables, but takes the levels
//! from a preset of the console it runs on: `settings.xml` does not hold
//! them. Every path that applies settings copies them with one call ([`COPY`])
//! and then tells the parts of the engine. This hook lets the copy
//! happen and then lowers the levels that were asked for in the copy, so
//! tables, sizes and listeners all agree.
//!
//! **Only down.** A level is set only if it costs less than the preset's
//! ([`Field::cost`]). The title's memory pools are laid out for the console's
//! preset, and a higher level may not fit.
//!
//! The first time, the log names the preset's level of every field in
//! [`FIELDS`]. `VICTORY_HOOK_SETTINGS_TIER=log` does only that. The levels are
//! data of the title that no static reading shows.
//!
//! Most of these size buffers when the title starts, so the hook has to be in
//! from the start, as it is, and always asks for the same levels.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "settings-tier",
    switch: "VICTORY_HOOK_SETTINGS_TIER",
    class: Class::Tier,
    what: "the title's own quality levels, lowered part by part",
    plan,
    live: None,
    report: None,
};

/// `copy(rcx to, rdx from) -> to`, called where settings are applied.
const COPY: usize = 0x1D7_1374;
const COPY_CODE: [u8; 5] = [0xE8, 0xD7, 0xF3, 0xFF, 0xFF];
const COPY_FN: usize = 0x1D7_0750;
/// The system settings in the collection that is copied.
const SYSTEM: usize = 0x450;

const LEVELS: [&str; 4] = ["low", "medium", "high", "ultra"];

/// One level in the title's settings.
struct Field {
    key: &'static str,
    what: &'static str,
    /// Its offset in the system settings (a `u32`).
    at: usize,
    /// What each level costs, in order (not every table rises).
    cost: [u8; 4],
}

const RISING: [u8; 4] = [0, 1, 2, 3];

const fn field(key: &'static str, what: &'static str, at: usize) -> Field {
    Field {
        key,
        what,
        at,
        cost: RISING,
    }
}

const FIELDS: [Field; 14] = [
    field("gi", "global illumination: probes and passes", 0x58),
    field("rt", "ray tracing: range and detail of the scene", 0xA8),
    // The smallest sun map is medium's: 1536, 1280, 2048, 4096 texels.
    Field {
        key: "sun",
        what: "sun shadow map size",
        at: 0x50,
        cost: [1, 0, 2, 3],
    },
    field("lamps", "local shadow map size", 0x68),
    field("soft", "shadow filter", 0x15C),
    field("fog-light", "volumetric lighting volume", 0x190),
    field("fog-march", "volumetric ray march", 0x194),
    field("ambient", "ambient lighting volume", 0x44),
    field("probes", "reflection probe size", 0x74),
    field("mirrors", "mirror resolution", 0x6C),
    field("trees", "tree detail", 0x178),
    field("grass-shadows", "grass in shadow maps", 0x154),
    field("hair", "hair simulation", 0xD0),
    // Low and medium are tuned for a 60 fps frame: AI in slices at 10 and
    // 20 Hz instead of 25, and longer intervals as the frame grows past
    // 16.7 ms instead of 33.
    field("ai", "how often AI updates", 0x244),
];

/// No change asked for.
const KEEP: u8 = u8::MAX;
/// The level asked for, by field.
static ASKED: [AtomicU8; FIELDS.len()] = [const { AtomicU8::new(KEEP) }; FIELDS.len()];
static SAID: AtomicBool = AtomicBool::new(false);

/// The switch's value as levels by field.
fn parse(value: &str) -> Result<[u8; FIELDS.len()], Refused> {
    let mut asked = [KEEP; FIELDS.len()];
    if super::is_on(value) || value.trim().eq_ignore_ascii_case("log") {
        return Ok(asked);
    }
    for (key, level) in super::pairs(value) {
        let field = FIELDS.iter().position(|f| f.key == key);
        let level_at = LEVELS.iter().position(|l| *l == level);
        let (Some(f), Some(l)) = (field, level_at) else {
            return Err(Refused::Value(format!(
                "{key}:{level}: expected one of {} and a level of {}",
                FIELDS.map(|f| f.key).join(" "),
                LEVELS.join(" ")
            )));
        };
        asked[f] = l as u8;
    }
    Ok(asked)
}

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let asked = parse(value)?;
    let hook = copy as *const () as usize;
    d.retarget("settings copy", COPY, COPY_CODE, hook)?;
    for (to, from) in ASKED.iter().zip(asked) {
        to.store(from, Relaxed);
    }
    let changes: Vec<String> = FIELDS
        .iter()
        .zip(asked)
        .filter(|(_, l)| *l != KEEP)
        .map(|(f, l)| format!("{} at most {}", f.key, LEVELS[l as usize]))
        .collect();
    Ok(if changes.is_empty() {
        "only logs the console's levels".into()
    } else {
        changes.join(", ")
    })
}

/// The level that `field` gets: `asked`, if it costs less than `preset`. A
/// preset that is none of the four stays.
fn lowered(field: &Field, preset: u32, asked: u8) -> u32 {
    let cost = |l: u32| field.cost.get(l as usize).copied();
    match (cost(preset), cost(u32::from(asked))) {
        (Some(now), Some(then)) if then < now => u32::from(asked),
        _ => preset,
    }
}

/// In place of the copy.
extern "win64" fn copy(to: usize, from: usize) -> usize {
    // SAFETY: the title's own function, called as it was called here.
    let run: extern "win64" fn(usize, usize) -> usize =
        unsafe { std::mem::transmute(title(COPY_FN)) };
    let copied = run(to, from);
    let say = !SAID.swap(true, Relaxed);
    for (field, asked) in FIELDS.iter().zip(&ASKED) {
        // SAFETY: inside the collection that was just written, by the thread
        // that wrote it.
        let at = unsafe { &mut *((to + SYSTEM + field.at) as *mut u32) };
        let preset = *at;
        let level = lowered(field, preset, asked.load(Relaxed));
        *at = level;
        if say {
            let name = |l: u32| LEVELS.get(l as usize).copied().unwrap_or("custom");
            tracing::info!(
                console = name(preset),
                now = name(level),
                "title settings: {} ({})",
                field.key,
                field.what
            );
        }
    }
    copied
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_only_go_down_by_cost() {
        let by = |key: &str| FIELDS.iter().find(|f| f.key == key).unwrap();
        assert_eq!(lowered(by("gi"), 1, 0), 0);
        assert_eq!(lowered(by("gi"), 0, 1), 0, "never up");
        assert_eq!(lowered(by("gi"), 2, 2), 2);
        assert_eq!(lowered(by("gi"), 2, KEEP), 2);
        assert_eq!(lowered(by("gi"), 4, 0), 4, "a custom level stays");
        // The sun's medium is its smallest map.
        assert_eq!(lowered(by("sun"), 0, 1), 1);
        assert_eq!(lowered(by("sun"), 1, 0), 1);
        assert_eq!(lowered(by("sun"), 3, 0), 0);
    }

    #[test]
    fn the_switch_names_fields_and_levels() {
        let asked = parse("gi:low, AI:Medium").unwrap();
        assert_eq!(asked[0], 0);
        assert_eq!(asked[FIELDS.len() - 1], 1);
        assert_eq!(asked.iter().filter(|l| **l != KEEP).count(), 2);
        assert_eq!(parse("log").unwrap(), [KEEP; FIELDS.len()]);
        assert_eq!(parse("1").unwrap(), [KEEP; FIELDS.len()]);
        for bad in ["gi", "gi:max", "water:low", "low"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn fields_are_apart() {
        for (i, a) in FIELDS.iter().enumerate() {
            assert_eq!(a.at % 4, 0);
            for b in &FIELDS[i + 1..] {
                assert!(a.key != b.key && a.at != b.at);
            }
        }
    }
}
