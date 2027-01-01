//! Which button prompts the title shows: its own Xbox ones, or PlayStation
//! ones (cross, circle, square, triangle, L1, L2, R1, R2 and the touchpad).
//! `VICTORY_PROMPTS`: `auto` (the default; also unset, empty or not
//! understood), `xbox` or `playstation`.
//!
//! The family is settled once and kept for the session: with `xbox` or
//! `playstation` when the switch is first read, with `auto` the first time
//! the title reads its prompt movie (a few seconds after start; it reads it
//! once, so prompts cannot follow a pad switched during play). Then every
//! HID device present is asked its ids on the spot (the PlayStation pads'
//! scan thread may not have found the pad yet): any DualShock 3, DualShock
//! 4, DualSense or DualSense Edge means PlayStation, even beside an Xbox
//! pad, since Steam Input, DS4Windows and the DualShock 3's drivers present
//! a virtual Xbox pad beside the real Sony one; else Xbox.
//!
//! The PlayStation prompts are handed to the title at the read
//! ([`at_read`]): the title draws every prompt from one Scaleform movie of
//! vector sprites, one zlib stream in its data archive. It is known by what
//! it holds (its `.input_icons.Main_Button_<N>` export names), not by where
//! it is: no offset, no archive scan, nothing cached on disk. The first time
//! it is read, `victory_game::prompt_glyphs::rebuild` replaces shapes of the
//! title's own movie (frames, names and scripts stay byte for byte) at the
//! movie's own length, and that is copied over the inflated bytes, then and
//! at any later read. Whatever fails, the title gets its own bytes; a read
//! never fails because of this.
//!
//! From Aspect12's build (GPL-3.0-or-later), without its keyboard and mouse
//! prompts; the movie's rebuild is credited in `victory_game::prompt_glyphs`.

use std::panic::AssertUnwindSafe;
use std::sync::OnceLock;
use std::time::Instant;

use victory_game::prompt_glyphs;

use super::gameinput::{self, HidDevice};

/// What `VICTORY_PROMPTS` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    /// PlayStation prompts if a Sony pad is connected, else Xbox.
    Auto,
    /// The title's own prompts, untouched.
    Xbox,
    /// PlayStation prompts, with or without a pad.
    PlayStation,
}

/// The prompts shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Xbox,
    PlayStation,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Xbox => "Xbox",
            Family::PlayStation => "PlayStation",
        }
    }
}

/// A value of `VICTORY_PROMPTS`, regardless of case and surrounding spaces;
/// empty is `auto`, and `None` is a value not understood.
fn parse(value: &str) -> Option<Choice> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Some(Choice::Auto),
        "xbox" => Some(Choice::Xbox),
        "playstation" => Some(Choice::PlayStation),
        _ => None,
    }
}

/// The controllers present when `auto` settles the family: the HID
/// devices, and how many XInput pads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Pads {
    hid: Vec<HidDevice>,
    xinput: usize,
}

/// Lists the controllers present now, on the calling thread.
fn pads() -> Pads {
    Pads {
        hid: gameinput::hid_devices(),
        xinput: gameinput::xinput_pads(),
    }
}

/// The family once settled ([`family_in`]).
static FAMILY: OnceLock<Family> = OnceLock::new();

/// `VICTORY_PROMPTS`, read once. A value not understood is logged once and
/// taken as `auto`. `xbox` and `playstation` settle the family at once (its
/// log line), as they need no pad.
pub(crate) fn choice() -> Choice {
    static CHOICE: OnceLock<Choice> = OnceLock::new();
    *CHOICE.get_or_init(|| {
        // (Unset in tests: PlayStation, so that dstorage's do not depend on the
        // pads of the PC they run on.)
        let unset = if cfg!(test) { "playstation" } else { "" };
        let value = std::env::var("VICTORY_PROMPTS").unwrap_or_else(|_| unset.into());
        let choice = parse(&value).unwrap_or_else(|| {
            tracing::warn!("prompts: VICTORY_PROMPTS=\"{value}\" not understood: auto");
            Choice::Auto
        });
        if choice != Choice::Auto {
            family_in(&FAMILY, choice, Pads::default);
        }
        choice
    })
}

/// With `auto`: PlayStation if a PlayStation pad is among `pads`' HID
/// devices, else Xbox, and why. An Xbox pad beside a Sony one changes nothing (a remapper's
/// virtual one would always win otherwise). A pad's model and transport for
/// the log are the first PlayStation pad's.
fn rule(pads: &Pads) -> (Family, String) {
    let sony = pads.hid.iter().find_map(|device| {
        let model = gameinput::playstation_model(device.vendor, device.product)?;
        Some((model, if device.bluetooth { "Bluetooth" } else { "USB" }))
    });
    match sony {
        Some((model, over)) => (Family::PlayStation, format!("auto: {model} over {over}")),
        None => (
            Family::Xbox,
            format!("auto: no Sony pad, {} XInput pad(s)", pads.xinput),
        ),
    }
}

/// The family `choice` gives and why; `detect` lists the controllers
/// present, and is called (and timed) only with `auto`.
fn settle(choice: Choice, detect: impl FnOnce() -> Pads) -> (Family, String) {
    match choice {
        Choice::Xbox => (Family::Xbox, "VICTORY_PROMPTS=xbox".into()),
        Choice::PlayStation => (Family::PlayStation, "VICTORY_PROMPTS=playstation".into()),
        Choice::Auto => {
            let began = Instant::now();
            let pads = detect();
            let (family, why) = rule(&pads);
            let ms = began.elapsed().as_millis();
            (family, format!("{why}; enumeration {ms} ms"))
        }
    }
}

/// The family in `cell`, settled by the first call (with [`settle`]) and
/// logged once: `prompts: PlayStation (auto: DualSense over USB;
/// enumeration 18 ms)`. Later calls, from any thread, get the same answer
/// without a lock.
fn family_in(cell: &OnceLock<Family>, choice: Choice, detect: impl FnOnce() -> Pads) -> Family {
    *cell.get_or_init(|| {
        let (family, why) = settle(choice, detect);
        tracing::info!("prompts: {} ({why})", family.name());
        family
    })
}

/// The largest inflated read looked at; the title's prompt movie is under
/// half of it.
const LARGEST: usize = 64 << 10;

/// The family's movie once rebuilt; `None` when it could not be.
static MOVIE: OnceLock<Option<Vec<u8>>> = OnceLock::new();

/// dstorage's hook on a zlib-only read of a file: `out` is exactly what it
/// inflated, which the title sees once the request completes. Replaced by
/// the family's prompt movie when it is the title's prompt movie and the
/// family is PlayStation; otherwise not a byte is touched. For
/// every other read (thousands) it costs the switch's compare, a length
/// compare and a 3-byte check; with `xbox`, the first compare only.
pub(crate) fn at_read(out: &mut [u8]) {
    // When the live 3-style prompt hook is active, it needs the title's
    // untouched original Xbox icon movie so it can embed all 3 styles.
    if super::live_prompts::installed() {
        return;
    }
    hook(out, choice(), &FAMILY, pads, &MOVIE, rebuild);
}

/// The title's prompt movie rebuilt for `family`: PlayStation labels.
fn rebuild(family: Family, movie: &[u8]) -> Result<Vec<u8>, String> {
    match family {
        Family::PlayStation => prompt_glyphs::rebuild(movie),
        Family::Xbox => Err("the title's own prompts are not rebuilt".into()),
    }
}

/// [`at_read`] with its state passed in (tests). Whether `out` was replaced.
fn hook(
    out: &mut [u8],
    choice: Choice,
    family: &OnceLock<Family>,
    detect: impl FnOnce() -> Pads,
    movie: &OnceLock<Option<Vec<u8>>>,
    rebuild: impl FnOnce(Family, &[u8]) -> Result<Vec<u8>, String>,
) -> bool {
    if choice == Choice::Xbox || out.len() > LARGEST || !out.starts_with(b"GFX") {
        return false;
    }
    if !prompt_glyphs::is_prompt_movie(out) {
        return false;
    }
    let family = family_in(family, choice, detect);
    if family == Family::Xbox {
        return false;
    }
    let mut first = false;
    let title: &[u8] = out;
    let rebuilt = movie.get_or_init(|| {
        first = true;
        let began = Instant::now();
        // A panic in the rebuild is a failed rebuild, never a failed read.
        let made = std::panic::catch_unwind(AssertUnwindSafe(|| rebuild(family, title)))
            .unwrap_or_else(|_| Err("the rebuild panicked".into()));
        let why = match made {
            Ok(new) if new.len() == title.len() => {
                let ms = began.elapsed().as_secs_f64() * 1000.0;
                tracing::info!(
                    "prompts: {} prompt movie served (rebuilt in {ms:.1} ms)",
                    family.name()
                );
                return Some(new);
            }
            Ok(new) => format!("{} bytes, not the title's {}", new.len(), title.len()),
            Err(why) => why,
        };
        tracing::warn!(
            "prompts: the prompt movie could not be rebuilt ({why}): Xbox prompts shown"
        );
        None
    });
    // Copied only over a read of the same length: the title's buffer is
    // filled exactly, never part of it.
    match rebuilt {
        Some(new) if new.len() == out.len() => {
            out.copy_from_slice(new);
            if !first {
                tracing::debug!("prompts: {} prompt movie served again", family.name());
            }
            true
        }
        _ => false,
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn device(vendor: u16, product: u16, bluetooth: bool) -> HidDevice {
        HidDevice {
            vendor,
            product,
            bluetooth,
        }
    }

    /// The HID devices `hid` and `xinput` XInput pads.
    fn present(hid: &[HidDevice], xinput: usize) -> Pads {
        Pads {
            hid: hid.to_vec(),
            xinput,
        }
    }

    #[test]
    fn the_switch_reads_regardless_of_case_and_spaces() {
        assert_eq!(parse(""), Some(Choice::Auto));
        assert_eq!(parse("  "), Some(Choice::Auto));
        assert_eq!(parse("auto"), Some(Choice::Auto));
        assert_eq!(parse(" AUTO "), Some(Choice::Auto));
        assert_eq!(parse("xbox"), Some(Choice::Xbox));
        assert_eq!(parse("Xbox\t"), Some(Choice::Xbox));
        assert_eq!(parse("playstation"), Some(Choice::PlayStation));
        assert_eq!(parse(" PlayStation "), Some(Choice::PlayStation));
        // Not understood: taken as auto by `choice`, with a warning.
        assert_eq!(parse("ps5"), None);
        assert_eq!(parse("play station"), None);
        assert_eq!(parse("1"), None);
        assert_eq!(parse("keyboard"), None);
    }

    #[test]
    fn a_sony_pad_picks_playstation_even_beside_an_xbox_pad() {
        let xbox = device(0x045E, 0x0B12, false);
        let keyboard = device(0x046D, 0xC31C, false);
        let dualsense = device(0x054C, 0x0CE6, true);
        let dualshock = device(0x054C, 0x09CC, false);
        // Sony only.
        assert_eq!(
            rule(&present(&[keyboard, dualsense], 0)),
            (
                Family::PlayStation,
                "auto: DualSense over Bluetooth".to_string()
            )
        );
        assert_eq!(
            rule(&present(&[dualshock], 0)),
            (
                Family::PlayStation,
                "auto: DualShock 4 over USB".to_string()
            )
        );
        // Xbox only.
        assert_eq!(
            rule(&present(&[xbox, keyboard], 1)),
            (
                Family::Xbox,
                "auto: no Sony pad, 1 XInput pad(s)".to_string()
            )
        );
        // Both: a remapper's virtual Xbox pad beside the real Sony one.
        assert_eq!(rule(&present(&[xbox, dualsense], 1)).0, Family::PlayStation);
        assert_eq!(rule(&present(&[dualsense, xbox], 2)).0, Family::PlayStation);
    }

    #[test]
    fn no_sony_pad_picks_xbox_and_a_dualshock_3_playstation() {
        let keyboard = device(0x046D, 0xC31C, false);
        let cases: [&[HidDevice]; 2] = [&[], &[keyboard]];
        for hid in cases {
            assert_eq!(rule(&present(hid, 0)).0, Family::Xbox);
        }
        // A DualShock 3, which its drivers also present as an Xbox pad.
        let dualshock_3 = device(0x054C, 0x0268, false);
        assert_eq!(
            rule(&present(&[keyboard, dualshock_3], 1)),
            (
                Family::PlayStation,
                "auto: DualShock 3 over USB".to_string()
            )
        );
    }

    #[test]
    fn only_auto_looks_for_pads() {
        let sony = || present(&[device(0x054C, 0x0DF2, false)], 0);
        let none = || -> Pads { panic!("no pad is looked for") };
        assert_eq!(settle(Choice::Xbox, none).0, Family::Xbox);
        assert_eq!(settle(Choice::PlayStation, none).0, Family::PlayStation);
        let (family, why) = settle(Choice::Auto, sony);
        assert_eq!(family, Family::PlayStation);
        assert!(
            why.starts_with("auto: DualSense over USB; enumeration "),
            "{why}"
        );
        assert_eq!(settle(Choice::Auto, || present(&[], 1)).0, Family::Xbox);
        assert_eq!(settle(Choice::Auto, Pads::default).0, Family::Xbox);
    }

    #[test]
    fn the_family_is_settled_once() {
        let cell = OnceLock::new();
        assert_eq!(
            family_in(&cell, Choice::Auto, || present(
                &[device(0x054C, 0x0CE6, false)],
                0
            )),
            Family::PlayStation
        );
        // A pad gone later, or another answer, changes nothing.
        assert_eq!(
            family_in(&cell, Choice::Auto, Pads::default),
            Family::PlayStation
        );
        assert_eq!(
            family_in(&cell, Choice::Xbox, || panic!("settled")),
            Family::PlayStation
        );
    }

    // The movie hook, on movies of our own (docs/asset-policy.md).

    use victory_formats::swf;

    fn tag(code: u16, body: &[u8]) -> Vec<u8> {
        let mut t = (code << 6 | 63).to_le_bytes().to_vec();
        t.extend_from_slice(&(body.len() as u32).to_le_bytes());
        t.extend_from_slice(body);
        t
    }

    /// A rectangle in pixels, with `notches` small steps on top (labels that
    /// cost bytes as lettering does), as one closed path of edges in twips.
    fn rectangle(x0: f64, y0: f64, x1: f64, y1: f64, notches: usize) -> Vec<swf::Edge> {
        let mut points = vec![(x0, y0)];
        for i in 1..=notches {
            let x = x0 + (x1 - x0) * i as f64 / (notches + 1) as f64;
            points.extend([(x, y0), (x, y0 + 0.3), (x + 0.2, y0 + 0.3), (x + 0.2, y0)]);
        }
        points.extend([(x1, y0), (x1, y1), (x0, y1)]);
        let twips = |(x, y): (f64, f64)| ((x * 20.0).round() as i32, (y * 20.0).round() as i32);
        (0..points.len())
            .map(|i| swf::Edge {
                from: twips(points[i]),
                ctrl: None,
                to: twips(points[(i + 1) % points.len()]),
                fill0: 1,
                fill1: 0,
                line: 0,
                moved: i == 0,
            })
            .collect()
    }

    /// A movie of our own shaped like the title's prompt movie (as
    /// prompt_glyphs' own test movie): per button a sprite with a disc and a
    /// label, two labels for the triggers, exported under the names the
    /// title's prompts have.
    pub(in crate::modules) fn prompt_movie() -> Vec<u8> {
        // Signature, version, length (set below), an empty frame rectangle,
        // frame rate, frame count.
        let mut m = vec![b'G', b'F', b'X', 8, 0, 0, 0, 0, 0, 0, 30, 1, 0];
        let (mut next, mut names) = (1u16, Vec::new());
        for n in [4u32, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39] {
            let mut parts = vec![
                rectangle(1.5, 1.5, 62.5, 62.5, 4),
                rectangle(16.0, 19.0, 33.0, 45.0, 30),
            ];
            if matches!(n, 35 | 37) {
                parts.push(rectangle(32.0, 17.0, 53.0, 45.0, 30));
            }
            let mut sprite = Vec::new();
            for (depth, edges) in parts.iter().enumerate() {
                m.extend(swf::define_shape3(next, [255, 255, 255, 255], edges));
                let mut place = vec![2];
                place.extend_from_slice(&(depth as u16 + 1).to_le_bytes());
                place.extend_from_slice(&next.to_le_bytes());
                sprite.extend(tag(swf::PLACE_OBJECT2, &place));
                next += 1;
            }
            sprite.extend(tag(swf::SHOW_FRAME, &[]));
            sprite.extend(tag(swf::END, &[]));
            let mut body = next.to_le_bytes().to_vec();
            body.extend_from_slice(&[1, 0]);
            body.extend(sprite);
            m.extend(tag(swf::DEFINE_SPRITE, &body));
            names.push((next, format!("our_pkg{}{n}", prompt_glyphs::SYMBOL_SUFFIX)));
            next += 1;
        }
        let mut symbols = (names.len() as u16).to_le_bytes().to_vec();
        for (id, name) in &names {
            symbols.extend_from_slice(&id.to_le_bytes());
            symbols.extend_from_slice(name.as_bytes());
            symbols.push(0);
        }
        m.extend(tag(swf::SYMBOL_CLASS, &symbols));
        m.extend(tag(swf::SHOW_FRAME, &[]));
        m.extend(tag(swf::END, &[]));
        let len = m.len() as u32;
        m[4..8].copy_from_slice(&len.to_le_bytes());
        m
    }

    fn no_pads() -> Pads {
        panic!("no pad is looked for")
    }

    fn no_rebuild(_: Family, _: &[u8]) -> Result<Vec<u8>, String> {
        panic!("nothing is rebuilt")
    }

    /// The PlayStation rebuild, for that family only.
    fn playstation(family: Family, m: &[u8]) -> Result<Vec<u8>, String> {
        assert_eq!(family, Family::PlayStation);
        prompt_glyphs::rebuild(m)
    }

    #[test]
    fn a_read_that_is_not_the_prompt_movie_is_untouched() {
        let (family, movie) = (OnceLock::new(), OnceLock::new());
        // Not a movie: any zlib-only read.
        let mut data: Vec<u8> = (0..4096u32).map(|i| (i * 7) as u8).collect();
        let before = data.clone();
        assert!(!hook(
            &mut data,
            Choice::PlayStation,
            &family,
            no_pads,
            &movie,
            no_rebuild
        ));
        assert_eq!(data, before);
        // Another movie: without the button names.
        let mut other = b"GFX\x08\0\0\0\0\0\0\x1e\x01\0\x40\0\0\0".to_vec();
        let before = other.clone();
        assert!(!hook(
            &mut other,
            Choice::PlayStation,
            &family,
            no_pads,
            &movie,
            no_rebuild
        ));
        assert_eq!(other, before);
        // The prompt movie past the largest size looked at.
        let mut big = swf::with_length(prompt_movie(), LARGEST + 1).unwrap();
        let before = big.clone();
        assert!(!hook(
            &mut big,
            Choice::PlayStation,
            &family,
            no_pads,
            &movie,
            no_rebuild
        ));
        assert_eq!(big, before);
        // Nothing was settled or made.
        assert!(family.get().is_none() && movie.get().is_none());
    }

    #[test]
    fn with_xbox_the_prompt_movie_is_untouched() {
        let (family, movie) = (OnceLock::new(), OnceLock::new());
        let mut m = prompt_movie();
        let before = m.clone();
        assert!(!hook(
            &mut m,
            Choice::Xbox,
            &family,
            no_pads,
            &movie,
            no_rebuild
        ));
        assert_eq!(m, before);
        assert!(family.get().is_none() && movie.get().is_none());
    }

    #[test]
    fn with_playstation_the_movie_is_replaced_at_its_length() {
        let (family, movie) = (OnceLock::new(), OnceLock::new());
        let original = prompt_movie();
        let mut m = original.clone();
        assert!(hook(
            &mut m,
            Choice::PlayStation,
            &family,
            no_pads,
            &movie,
            playstation
        ));
        assert_eq!(m.len(), original.len());
        assert_ne!(m, original);
        assert!(prompt_glyphs::is_prompt_movie(&m));
        assert_eq!(swf::declared_len(&m), Some(original.len()));
        assert_eq!(family.get(), Some(&Family::PlayStation));
        // A second read gets the same bytes without a second rebuild.
        let mut again = original.clone();
        assert!(hook(
            &mut again,
            Choice::PlayStation,
            &family,
            no_pads,
            &movie,
            no_rebuild
        ));
        assert_eq!(again, m);
        // A read of another length is left as it is.
        let mut longer = swf::with_length(original.clone(), original.len() + 16).unwrap();
        let before = longer.clone();
        assert!(!hook(
            &mut longer,
            Choice::PlayStation,
            &family,
            no_pads,
            &movie,
            no_rebuild
        ));
        assert_eq!(longer, before);
    }

    #[test]
    fn auto_follows_the_pads_present_at_the_first_read() {
        let original = prompt_movie();
        let dualsense = || present(&[device(0x054C, 0x0CE6, false)], 0);
        // A Sony pad: replaced.
        let (family, movie) = (OnceLock::new(), OnceLock::new());
        let mut m = original.clone();
        assert!(hook(
            &mut m,
            Choice::Auto,
            &family,
            dualsense,
            &movie,
            playstation
        ));
        assert_ne!(m, original);
        // An Xbox pad: untouched, nothing rebuilt, and that is kept.
        let (family, movie) = (OnceLock::new(), OnceLock::new());
        let mut m = original.clone();
        let xbox = || present(&[], 1);
        assert!(!hook(
            &mut m,
            Choice::Auto,
            &family,
            xbox,
            &movie,
            no_rebuild
        ));
        assert_eq!(m, original);
        assert!(!hook(
            &mut m,
            Choice::Auto,
            &family,
            dualsense,
            &movie,
            no_rebuild
        ));
        assert_eq!(family.get(), Some(&Family::Xbox));
        assert!(movie.get().is_none());
    }

    #[test]
    fn a_failed_rebuild_leaves_the_title_s_bytes() {
        let original = prompt_movie();
        let fails: [fn(Family, &[u8]) -> Result<Vec<u8>, String>; 3] = [
            |_, _| Err("a part is not a shape".into()),
            |_, m| Ok(vec![0; m.len() + 1]),
            |_, _| panic!("a rebuild that panics"),
        ];
        for rebuild in fails {
            let (family, movie) = (OnceLock::new(), OnceLock::new());
            let mut m = original.clone();
            assert!(!hook(
                &mut m,
                Choice::PlayStation,
                &family,
                no_pads,
                &movie,
                rebuild
            ));
            assert_eq!(m, original);
            assert_eq!(movie.get(), Some(&None));
            // And stays so: no second try.
            assert!(!hook(
                &mut m,
                Choice::PlayStation,
                &family,
                no_pads,
                &movie,
                no_rebuild
            ));
            assert_eq!(m, original);
        }
    }
}
