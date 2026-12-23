//! Which shader libraries a warm need not make.
//!
//! The first drawing of a PSO asks the driver's cache for the whole pipeline
//! and links it from libraries only if that is not there. A drawn (`g`)
//! record's whole pipeline is in the cache after a warm, so its libraries
//! serve only other PSOs with its programs, and a PSO-book record (`p`) that a
//! `g` record's pipeline serves too ([`Whole`]) needs no library at all.
//! Neither is free: NVIDIA's driver shares nothing between a whole pipeline
//! and the libraries of the same programs (`victory_vk::shader::pipeline::warm`'s
//! module docs), so every library made for nothing is two compiles lost.

use std::collections::HashSet;

use victory_decode::pso::PsoState;

use super::vk_list::{self, Line};

/// A pipeline's name by all that decides which of the driver's compiles it
/// is made of: its programs and its state, but for what neither program can
/// see ([`seen_by_programs`]).
type Whole = [u8; 32];

/// `state` drawn into `formats` with `samples`, without what no program
/// compile depends on (measured on 621.40: another one is a cache hit): the
/// culling, the depth bias, the depth format, the index strip cut, the
/// blending of targets not written and the factors of blending that is off.
fn seen_by_programs(state: &PsoState, formats: &[u32], samples: u32) -> PsoState {
    let mut s = state.clone();
    s.raster.cull_mode = 0;
    s.raster.front_counter_clockwise = 0;
    s.raster.depth_bias = 0;
    s.raster.depth_bias_clamp = 0.0;
    s.raster.slope_scaled_depth_bias = 0.0;
    s.strip_cut = 0;
    s.depth_format = u32::from(s.depth_format != 0);
    s.sample_count = samples.max(1);
    let written = formats.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1);
    let written = written.min(s.target_formats.len());
    s.target_count = written as u32;
    s.target_formats = [0; 8];
    s.target_formats[..written].copy_from_slice(&formats[..written]);
    let off = PsoState::default().blend.targets[0];
    for i in 0..s.blend.targets.len() {
        if s.blend.independent == 0 {
            s.blend.targets[i] = state.blend.targets[0];
        }
        let t = &mut s.blend.targets[i];
        if i >= written {
            *t = off;
        } else if t.enable == 0 && t.logic_op_enable == 0 {
            *t = victory_decode::pso::TargetBlend {
                write_mask: t.write_mask,
                ..off
            };
        }
    }
    s.blend.independent = 1;
    s
}

fn whole(
    stages: &[(&'static str, &str)],
    state: &PsoState,
    formats: &[u32],
    samples: u32,
) -> Whole {
    let mut h = blake3::Hasher::new();
    for (stage, hash) in stages {
        h.update(stage.as_bytes());
        h.update(hash.as_bytes());
    }
    for w in seen_by_programs(state, formats, samples).encode() {
        h.update(&w.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The pipelines the `g` records of `records` make whole.
fn drawn_whole(records: &[String]) -> HashSet<Whole> {
    drawn(records)
        .filter_map(|r| match vk_list::parse(r)? {
            Line::Graphics {
                stages,
                state,
                colors,
                samples,
                // With the rectangle list's geometry stage it is another
                // pipeline, unless the PSO declares that list.
                ia_rects: false,
                ..
            } => Some(whole(&stages, &state, &colors, samples)),
            _ => None,
        })
        .collect()
}

fn drawn(records: &[String]) -> impl Iterator<Item = &String> {
    records.iter().filter(|r| r.starts_with("g\t"))
}

/// Whether book record `p`, drawn into the formats it declares, is one of
/// `made`.
fn covered(p: &str, made: &HashSet<Whole>) -> bool {
    let Some(Line::Created { stages, state }) = vk_list::parse(p) else {
        return false;
    };
    let formats = &state.target_formats[..(state.target_count as usize).min(8)];
    made.contains(&whole(&stages, &state, formats, state.sample_count))
}

/// Takes out of `records` the book's (`p`) that a `g` record of theirs
/// covers; how many they were. The first `core` stay.
pub fn drop_covered(records: &mut Vec<String>, core: usize) -> usize {
    let made = drawn_whole(records);
    let before = records.len();
    let mut at = 0;
    records.retain(|r| {
        at += 1;
        at <= core || !vk_list::is_created(r) || !covered(r, &made)
    });
    before - records.len()
}

/// A record's stages field, and its programs.
fn stages(record: &str) -> &str {
    record.split('\t').nth(1).unwrap_or_default()
}

fn programs(record: &str) -> impl Iterator<Item = &str> {
    stages(record).split(',')
}

/// For a warm without the book's records: `p` records for the libraries a
/// run may still ask for of the programs its `g` records (`records`) draw
/// with. With the `book`'s text: one for each of those programs in a PSO no
/// `g` record covers. Without one, one for each pairing of the `g` records:
/// nothing says which PSOs are to come.
pub fn leftovers(records: &[String], book: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(book) = book else {
        let mut seen = HashSet::new();
        for r in drawn(records) {
            if seen.insert(stages(r)) {
                let state = r.split('\t').nth(2).unwrap_or_default();
                out.push(format!("p\t{}\t{state}", stages(r)));
            }
        }
        return out;
    };
    let made = drawn_whole(records);
    let mut open: HashSet<&str> = drawn(records).flat_map(|r| programs(r)).collect();
    for r in vk_list::records(book).filter(|r| vk_list::is_created(r)) {
        if programs(r).any(|p| open.contains(p)) && !covered(r, &made) {
            for p in programs(r) {
                open.remove(p);
            }
            out.push(r.to_owned());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &PsoState) -> String {
        s.encode().iter().map(|w| format!("{w:08x}")).collect()
    }

    fn state(change: impl Fn(&mut PsoState)) -> PsoState {
        let mut s = PsoState {
            target_formats: [28, 24, 0, 0, 0, 0, 0, 0],
            target_count: 2,
            depth_format: 40,
            sample_count: 1,
            ..PsoState::default()
        };
        change(&mut s);
        s
    }

    fn stages(vs: u32, ps: u32) -> String {
        format!("vertex:{vs:016x},pixel:{ps:016x}")
    }

    fn drawn(vs: u32, ps: u32, s: &PsoState, colors: &str) -> String {
        format!("g\t{}\t{}\t{colors}\t40\t1\t0", stages(vs, ps), hex(s))
    }

    fn created(vs: u32, ps: u32, s: &PsoState) -> String {
        format!("p\t{}\t{}", stages(vs, ps), hex(s))
    }

    /// Whether the book record `p` is left out beside `g`.
    fn covers(g: &str, p: String) -> bool {
        let mut r = vec![p.clone(), g.to_owned(), p];
        // Never one of the core.
        let n = drop_covered(&mut r, 1);
        assert_eq!(r.len(), 3 - n);
        n == 1
    }

    #[test]
    fn a_pso_drawn_before_needs_no_library() {
        let g = drawn(1, 2, &state(|_| {}), "28,24");
        let p = |change: &dyn Fn(&mut PsoState)| created(1, 2, &state(change));
        assert!(covers(&g, p(&|_| {})));
        // State no program sees.
        assert!(covers(&g, p(&|s| s.raster.cull_mode = 1)));
        assert!(covers(&g, p(&|s| s.raster.depth_bias = 7)));
        assert!(covers(&g, p(&|s| s.depth_format = 20)));
        // Factors of a blend that is off; the second target's own state when
        // the targets share the first's; a target past the last one written.
        assert!(covers(&g, p(&|s| s.blend.targets[0].src = 5)));
        assert!(covers(&g, p(&|s| s.blend.targets[1].write_mask = 1)));
        assert!(covers(&g, p(&|s| s.blend.targets[5].write_mask = 1)));
        let g = drawn(1, 2, &state(|_| {}), "28,24,0");
        assert!(covers(&g, p(&|_| {})));
    }

    #[test]
    fn another_pairing_or_output_state_does() {
        let g = drawn(1, 2, &state(|_| {}), "28,24");
        let p = |change: &dyn Fn(&mut PsoState)| created(1, 2, &state(change));
        assert!(!covers(&g, created(1, 3, &state(|_| {}))));
        assert!(!covers(&g, created(3, 2, &state(|_| {}))));
        assert!(!covers(&g, p(&|s| s.blend.targets[0].enable = 1)));
        assert!(!covers(&g, p(&|s| s.blend.targets[0].write_mask = 1)));
        assert!(!covers(
            &g,
            p(&|s| {
                s.blend.independent = 1;
                s.blend.targets[1].write_mask = 1;
            })
        ));
        assert!(!covers(&g, p(&|s| s.target_count = 1)));
        assert!(!covers(&g, p(&|s| s.depth.depth_write_mask ^= 1)));
        assert!(!covers(&g, p(&|s| s.sample_count = 4)));
        assert!(!covers(&g, p(&|s| s.topology = 1)));
        // Drawn into other formats than it declares, or as rectangles.
        let other = drawn(1, 2, &state(|_| {}), "28,10");
        assert!(!covers(&other, p(&|_| {})));
        let rects = format!("{}1", g.strip_suffix('0').unwrap());
        assert!(!covers(&rects, p(&|_| {})));
        // The factors of a blend that is on.
        let on = |src| {
            state(move |s| {
                s.blend.targets[0].enable = 1;
                s.blend.targets[0].src = src;
            })
        };
        let g = drawn(1, 2, &on(5), "28,24");
        assert!(covers(&g, created(1, 2, &on(5))));
        assert!(!covers(&g, created(1, 2, &on(6))));
    }

    #[test]
    fn a_warm_without_the_book_makes_the_libraries_it_leaves_open() {
        let plain = state(|_| {});
        let masked = state(|s| s.blend.targets[0].write_mask = 1);
        let records = vec![
            drawn(1, 2, &plain, "28,24"),
            drawn(1, 2, &masked, "28,24"),
            drawn(3, 4, &plain, "28,24"),
            "c\tcompute:0000000000000001".into(),
        ];
        // No book: each pairing's.
        let got = leftovers(&records, None);
        assert_eq!(got, [created(1, 2, &plain), created(3, 4, &plain)]);
        let book = [
            // Drawn before.
            created(1, 2, &plain),
            created(1, 2, &masked),
            // Programs 1 and 4 in a new pairing, 3 in a new state; 4 again.
            created(1, 4, &plain),
            created(3, 4, &masked),
            created(9, 4, &masked),
            // No program of ours.
            created(8, 9, &plain),
        ];
        let got = leftovers(&records, Some(&book.join("\n")));
        assert_eq!(got, [created(1, 4, &plain), created(3, 4, &masked)]);
    }
}
