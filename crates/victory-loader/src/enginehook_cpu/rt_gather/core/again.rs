//! The look run again, against an earlier look of the same walk.
//!
//! Run after the title's walk, it shows whatever the walk (its own code,
//! the title's functions it calls and everything they call) wrote that
//! the look reads: such a record's second look differs, and the field is
//! named. Run twice before the walk, it shows what other threads change
//! meanwhile: the same names, with no walk in between. Together they say
//! whether the look can run before the commit of every record.

use crate::enginehook_cpu::rt_gather::core::walk::{Look, Looks};
use crate::enginehook_cpu::rt_gather::core::world::World;

/// The first records kept with a field that changed.
pub const KEPT: usize = 16;

/// What a second look of one walk found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Again {
    /// Records looked at twice, and the ones whose two looks are equal.
    pub records: u32,
    pub equal: u32,
    /// The walk's lists differ (length or entities): nothing else is
    /// compared for that walk.
    pub lists_changed: u32,
    /// Records by field that differs; a record counts once for each of
    /// its fields.
    pub changed: Vec<(&'static str, u32)>,
    /// The first changed records: entity, kind and the first field.
    pub first: Vec<(u64, u8, &'static str)>,
}

fn once(out: &mut Vec<&'static str>, name: &'static str) {
    if !out.contains(&name) {
        out.push(name);
    }
}

/// Pushes the name of each listed field that differs between two values.
macro_rules! differ {
    ($out:ident, $b:expr, $a:expr; $($name:literal => ($($field:tt)+);)*) => {
        $(if $b.$($field)+ != $a.$($field)+ {
            once($out, $name);
        })*
    };
}

const BYTE_129: [&str; 8] = [
    "entry-byte-129-bit-01",
    "entry-byte-129-bit-02",
    "entry-byte-129-bit-04",
    "entry-byte-129-bit-08",
    "entry-byte-129-bit-10",
    "entry-byte-129-bit-20",
    "entry-byte-129-bit-40-used",
    "entry-byte-129-bit-80",
];

/// A record whose arm is another: from which (row) to which.
const ARMS: [[&str; 3]; 3] = [
    [
        "arm-nothing",
        "arm-nothing-to-given",
        "arm-nothing-to-entity",
    ],
    ["arm-given-to-nothing", "arm-given", "arm-given-to-entity"],
    ["arm-entity-to-nothing", "arm-entity-to-given", "arm-entity"],
];

fn arm(look: &Look) -> usize {
    match look {
        Look::Nothing => 0,
        Look::Given(_) => 1,
        Look::Entity(_) => 2,
    }
}

/// The values read at the walk's entry that are not the same bits in
/// two readings. Bits, not values: a value that is no number is equal to
/// itself here.
pub fn world(b: &World, a: &World, out: &mut Vec<&'static str>) {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let fields = [
        ("entry-value-frame", b.frame == a.frame),
        ("entry-value-camera", bits(&b.camera) == bits(&a.camera)),
        ("entry-value-camera-cell", b.camera_cell == a.camera_cell),
        ("entry-value-fade", bits(&b.fade) == bits(&a.fade)),
        ("entry-value-switches", b.switches == a.switches),
        ("entry-value-piece-switch", b.piece_switch == a.piece_switch),
        (
            "entry-value-body-axis",
            bits(&b.body_axis) == bits(&a.body_axis),
        ),
        ("entry-value-image-constants", {
            let of = |w: &World| {
                [
                    bits(&[w.cell, w.one, w.cell_back, w.height_step]),
                    bits(&w.cell_weights),
                    bits(&w.row1),
                ]
            };
            of(b) == of(a) && b.row2 == a.row2
        }),
        ("entry-value-addresses", {
            let of = |w: &World| {
                [
                    w.scales,
                    w.heights,
                    w.heights_count,
                    w.strand_count,
                    w.marked_count,
                    w.marked_on,
                    w.entity_records,
                    w.build_word,
                    w.scene_geometry,
                ]
            };
            of(b) == of(a)
        }),
    ];
    out.extend(
        fields
            .into_iter()
            .filter(|(_, same)| !same)
            .map(|(name, _)| name),
    );
}

/// The fields of a record's look that differ between the two.
fn fields(before: &Looks, b: &Look, after: &Looks, a: &Look, out: &mut Vec<&'static str>) {
    let (b, a) = match (b, a) {
        (Look::Entity(b), Look::Entity(a)) => (b, a),
        (Look::Given(b), Look::Given(a)) => {
            differ! { out, b, a;
                "arm" => (arm); "given-record" => (record); "given-level" => (asked); "given-flags" => (flags);
                "given-entity" => (entity); "given-cell" => (cell); "given-radius" => (radius);
                "given-handle-answer" => (a6); "given-byte-12a" => (a7); "given-byte-125" => (high_125);
            }
            return;
        }
        _ => {
            if b != a {
                out.push(ARMS[arm(b)][arm(a)]);
            }
            return;
        }
    };
    differ! { out, b.entry, a.entry;
        "entry-entity" => (entity); "entry-record" => (record); "entry-kind" => (kind); "entry-handle-answer" => (handle_flag);
        "entry-always" => (always); "entry-byte-125" => (high_125); "entry-byte-12a" => (flags_12a);
        "entry-radius" => (radius.to_bits()); "entry-distance" => (distance2.to_bits()); "entry-scene-limit" => (v56c.to_bits());
        "entry-level-asked" => (asked); "entry-level" => (level); "entry-model" => (model); "entry-model-field-10" => (v528);
    }
    // Bit by bit: the look uses bit 40h alone (the reach of the entity).
    let moved = b.entry.flags_129 ^ a.entry.flags_129;
    for (bit, name) in BYTE_129.into_iter().enumerate() {
        if moved >> bit & 1 != 0 {
            once(out, name);
        }
    }
    differ! { out, b.prep, a.prep;
        "near-test" => (near); "attached-record" => (attached); "attached-count" => (counted); "entity-record-field" => (v530);
        "entity-record-asked" => (v530_asked); "table-id" => (v5a8); "table-live" => (v67c); "table-touch" => (touch);
        "tag-row" => (tag_row); "pieces-list" => (pieces); "pieces-list-count" => (count); "second-list" => (second);
        "second-list-count" => (second_count); "shape" => (shape); "model-test-a" => (v5e4); "model-test-b" => (v5e0);
        "height" => (v5b4); "height-half" => (half);
    }
    let (pb, pa) = (before.pieces_of(b), after.pieces_of(a));
    if pb.len() != pa.len() {
        once(out, "pieces-count");
    } else {
        for (b, a) in pb.iter().zip(pa) {
            differ! { out, b, a;
                "piece" => (piece); "piece-second-list" => (second_list); "piece-counts" => (counts); "piece-counted" => (counted);
                "piece-parts" => (v318); "piece-rows" => (rows); "piece-calls" => (calls);
            }
        }
    }
    let (kb, ka) = (before.spots_of(b), after.spots_of(a));
    if kb.len() != ka.len() {
        once(out, "kind-9-places-count");
    } else {
        for (b, a) in kb.iter().zip(ka) {
            differ! { out, b, a; "kind-9-place" => (index); "kind-9-place-list" => (second); "kind-9-place-rows" => (rows); }
        }
    }
    differ! { out, b, a; "strands-merged" => (merged); }
    if before.body_of(b) != after.body_of(a) {
        once(out, "merged-body");
    }
    let (sb, sa) = (before.strands_of(b), after.strands_of(a));
    if sb.len() != sa.len() {
        once(out, "strands-count");
    } else {
        for (b, a) in sb.iter().zip(sa) {
            differ! { out, b, a;
                "strand-which" => (index); "strand-site" => (site); "strand-record" => (at);
                "strand-mask" => (mask); "strand-a9" => (a9); "strand-a11" => (a11);
                "strand-cell" => (cell); "strand-size" => (size.to_bits());
            }
        }
    }
    if before.asks_of(b) != after.asks_of(a) {
        once(out, "near-asks-of-strands");
    }
}

/// Compares a later look of a walk with an earlier one.
pub fn again(before: &Looks, after: &Looks) -> Again {
    let mut out = Again::default();
    if before.entities.len() != after.entities.len()
        || before
            .entities
            .iter()
            .zip(&after.entities)
            .any(|(b, a)| b.0 != a.0)
    {
        out.lists_changed = 1;
        return out;
    }
    let mut names = Vec::new();
    for ((entity, b), (_, a)) in before.entities.iter().zip(&after.entities) {
        out.records += 1;
        names.clear();
        fields(before, b, after, a, &mut names);
        if names.is_empty() {
            out.equal += 1;
            continue;
        }
        if out.first.len() < KEPT {
            out.first.push((*entity, b.kind(), names[0]));
        }
        for &name in &names {
            out.count(name, 1);
        }
    }
    if before.near_calls != after.near_calls {
        out.count("near-asks-of-entities", 1);
    }
    if before.part_calls != after.part_calls {
        out.count("own-parts-given", 1);
    }
    out
}

impl Again {
    /// Adds `n` to the count of `name`.
    pub fn count(&mut self, name: &'static str, n: u32) {
        match self.changed.iter_mut().find(|(have, _)| *have == name) {
            Some((_, sum)) => *sum += n,
            None => self.changed.push((name, n)),
        }
    }

    pub fn add(&mut self, other: Again) {
        self.records += other.records;
        self.equal += other.equal;
        self.lists_changed += other.lists_changed;
        for (name, n) in other.changed {
            self.count(name, n);
        }
        let room = KEPT.saturating_sub(self.first.len());
        self.first.extend(other.first.into_iter().take(room));
    }
}

#[cfg(test)]
#[path = "tests/again.rs"]
mod tests;
