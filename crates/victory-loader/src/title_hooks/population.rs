//! Fewer cars and people on the title's streets.
//!
//! `VICTORY_PATCH_POPULATION=cars:0.75,parked:0.75,people:0.75`
//!
//! The title's own code takes about 150 of the 177 thread-ms that a frame
//! costs at least, and it is flat: what lowers it is having less to
//! simulate. Its settings for density have no reader on a console. The products
//! that decide how many it aims for still have a factor each that is always 1:
//!
//! - [`CARS`]: a factor of the target for moving cars, written once at start;
//! - [`PARKED`]: a factor of the target for parked cars, never anything
//!   but 1, multiplied in last;
//! - [`PEOPLE`]: the two calls that ask for the share of ambient people.
//!
//! These are targets for what the title makes up itself. Whoever and
//! whatever a script puts in the world is not counted here.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, share, title};

pub static HOOK: Hook = Hook {
    name: "population",
    switch: "VICTORY_PATCH_POPULATION",
    class: Class::Tier,
    what: "fewer moving cars, parked cars and people",
    plan,
    live: None,
    report: None,
};

/// `mov rax, imm64`: the factor (1.0) in the lower half.
const CARS: usize = 0x5B4_CB3C;
const CARS_CODE: [u8; 10] = [0x48, 0xB8, 0x00, 0x00, 0x80, 0x3F, 0x10, 0x00, 0x00, 0x00];
/// `vmulss xmm0, xmm0, [rip+factor]`, the last step before `ret`.
const PARKED: usize = 0x4F5_66C0;
const PARKED_CODE: [u8; 8] = [0xC5, 0xFA, 0x59, 0x05, 0x74, 0x16, 0x55, 0x05];
/// The two calls of `share() -> xmm0`, and it.
const PEOPLE: [(usize, [u8; 5]); 2] = [
    (0x4_0670, [0xE8, 0x0B, 0xFF, 0xFF, 0xFF]),
    (0x4E5_930E, [0xE8, 0x6D, 0x72, 0x1E, 0xFB]),
];
const PEOPLE_SHARE: usize = 0x4_0580;

/// The smallest share: below it streets look broken, not empty.
const LEAST: f32 = 0.25;

static PEOPLE_K: AtomicU32 = AtomicU32::new(1.0f32.to_bits());

#[derive(Debug, PartialEq)]
struct Asked {
    cars: Option<f32>,
    parked: Option<f32>,
    people: Option<f32>,
}

fn parse(value: &str) -> Result<Asked, Refused> {
    let mut a = Asked {
        cars: None,
        parked: None,
        people: None,
    };
    for (key, v) in super::pairs(value) {
        let to = match &*key {
            "cars" => &mut a.cars,
            "parked" => &mut a.parked,
            "people" => &mut a.people,
            _ => {
                return Err(Refused::Value(format!(
                    "{key}: expected cars, parked or people, each with a share"
                )));
            }
        };
        *to = Some(share(&key, &v, LEAST)?);
    }
    if (a.cars, a.parked, a.people) == (None, None, None) {
        return Err(Refused::Value("nothing asked for".into()));
    }
    Ok(a)
}

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let asked = parse(value)?;
    let mut says = Vec::new();
    if let Some(k) = asked.cars {
        let mut new = CARS_CODE;
        new[2..6].copy_from_slice(&k.to_le_bytes());
        d.code("moving cars", CARS, &CARS_CODE, &new)?;
        says.push(format!("moving cars x{k}"));
    }
    if let Some(k) = asked.parked {
        let factor = d.place(&k.to_le_bytes());
        let mut new = PARKED_CODE;
        new[4..].copy_from_slice(&d.rel32("parked cars", PARKED + 8, factor)?);
        d.code("parked cars", PARKED, &PARKED_CODE, &new)?;
        says.push(format!("parked cars x{k}"));
    }
    if let Some(k) = asked.people {
        PEOPLE_K.store(k.to_bits(), Relaxed);
        for (at, old) in PEOPLE {
            d.retarget("people", at, old, people as *const () as usize)?;
        }
        says.push(format!("people x{k}"));
    }
    Ok(says.join(", "))
}

/// In place of the title's share of ambient people.
extern "win64" fn people() -> f32 {
    // SAFETY: the title's own function, called as it was called here.
    let share: extern "win64" fn() -> f32 = unsafe { std::mem::transmute(title(PEOPLE_SHARE)) };
    share() * f32::from_bits(PEOPLE_K.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_who_and_how_many() {
        assert_eq!(
            parse("cars:0.5,people:0.75").unwrap(),
            Asked {
                cars: Some(0.5),
                parked: None,
                people: Some(0.75)
            }
        );
        for bad in ["1", "cars", "cars:0", "cars:1.5", "boats:0.5"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_factor_of_one_is_what_is_there() {
        assert_eq!(CARS_CODE[2..6], 1.0f32.to_le_bytes());
    }
}
