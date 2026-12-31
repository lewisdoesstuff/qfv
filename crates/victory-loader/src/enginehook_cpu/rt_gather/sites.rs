//! Verified retail `1.0.2.1` (`b99f876b74d4a77f`) site table for `list/rt-gather`,
//! ported from `SavageCore/EngineHook` v3.3.0
//! (`a0f91fcef682c720306c84bc52eaa7717309973a`, GPL-3.0-or-later,
//! `crates/enginehook-adapter/sites/rt-gather.toml`).

use super::Places;
use super::core::compare::ARMS;
use crate::enginehook_cpu::call_target;
use crate::peng_cpu::patch::{check_blake3, check_bytes};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Walk,
    Geometry,
    Instance,
    Spot,
    Strand,
    Body(usize),
    Scene,
    Given(usize),
    Part,
    Near(usize),
    Tail,
    Tagged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteRow {
    pub name: &'static str,
    pub form: Form,
    pub rva: usize,
    pub bytes: [u8; 5],
    pub blake3: &'static str,
    pub target_rva: usize,
}

pub const WALK_SITE: SiteRow = SiteRow {
    name: "walk_call_16efab6",
    form: Form::Walk,
    rva: 0x16efab6,
    bytes: [0xe8, 0x15, 0x25, 0xb7, 0x01],
    blake3: "3eb3f01595fdaf49030a9f604e4bdbf86d9cb39ca706fdff155c70c145a6956e",
    target_rva: 0x3261fd0,
};

pub const SITES: [SiteRow; 20] = [
    WALK_SITE,
    SiteRow {
        name: "geometry_call_326af31",
        form: Form::Geometry,
        rva: 0x326af31,
        bytes: [0xe8, 0xca, 0x6a, 0x02, 0xfd],
        blake3: "d91b6f313b620021ea368152f8ce94dc8ac71533fb54876b448ab691021962e7",
        target_rva: 0x291a00,
    },
    SiteRow {
        name: "instance_call_326b1bc",
        form: Form::Instance,
        rva: 0x326b1bc,
        bytes: [0xe8, 0x0f, 0x8a, 0xc2, 0x01],
        blake3: "cdfb5e7e14ceade0b0a34377bbeac229d126e4de574e3861d4809f59dcbd3595",
        target_rva: 0x4e93bd0,
    },
    SiteRow {
        name: "spot_call_326447f",
        form: Form::Spot,
        rva: 0x326447f,
        bytes: [0xe8, 0x4c, 0xf7, 0xc2, 0x01],
        blake3: "fd79a150c003347c92fc7b6621a20689307bbedd9e22cd4589fc44e4fae9b163",
        target_rva: 0x4e93bd0,
    },
    SiteRow {
        name: "body_strand_call_3265669",
        form: Form::Body(0),
        rva: 0x3265669,
        bytes: [0xe8, 0x62, 0xe5, 0xc2, 0x01],
        blake3: "8348db6b06c3f589d94a6f54240c38ffb9fd65253a72ad2a800c60ffae3b918d",
        target_rva: 0x4e93bd0,
    },
    SiteRow {
        name: "strand_call_326578c",
        form: Form::Strand,
        rva: 0x326578c,
        bytes: [0xe8, 0x3f, 0xe4, 0xc2, 0x01],
        blake3: "771b551fe58af1e3a1543e2c6d5fe64a67ba5ac52afc738d19455c1184d845c1",
        target_rva: 0x4e93bd0,
    },
    SiteRow {
        name: "body_strand_call_3265910",
        form: Form::Body(1),
        rva: 0x3265910,
        bytes: [0xe8, 0xbb, 0xe2, 0xc2, 0x01],
        blake3: "ddfc5c0ec2732fc796e9f881af8f8bcaa57e602edbc7632a2660a79156077f24",
        target_rva: 0x4e93bd0,
    },
    SiteRow {
        name: "scene_instance_call_3265fbf",
        form: Form::Scene,
        rva: 0x3265fbf,
        bytes: [0xe8, 0x0c, 0xdc, 0xc2, 0x01],
        blake3: "cc844f454f3b844c51552ec9b5ac0d9c9c8d2b250ae8aadc3550822feeff186d",
        target_rva: 0x4e93bd0,
    },
    SiteRow {
        name: "given_call_32628e2",
        form: Form::Given(0), // kind-0-or-21
        rva: 0x32628e2,
        bytes: [0xe8, 0x29, 0x44, 0x00, 0x00],
        blake3: "fa7d5be92066024f522f11fd9dd86b656bb663bf2a5f3311cbf2de36fa0f6857",
        target_rva: 0x3266d10,
    },
    SiteRow {
        name: "given_call_3262985",
        form: Form::Given(1), // composite
        rva: 0x3262985,
        bytes: [0xe8, 0xe6, 0x5e, 0x44, 0xfd],
        blake3: "8a0a90c81e38dadf9c8b4698e5b908cfb3032b42c16099995a5b3d7df672bd7b",
        target_rva: 0x6a8870,
    },
    SiteRow {
        name: "given_call_326293f",
        form: Form::Given(2), // kind-25
        rva: 0x326293f,
        bytes: [0xe8, 0x9c, 0xcd, 0xef, 0x01],
        blake3: "536972d65bbd791980b6c318c1cbb20f9f117f549440a0f49570c497a7dd8538",
        target_rva: 0x515f6e0,
    },
    SiteRow {
        name: "given_call_3262997",
        form: Form::Given(3), // kind-8
        rva: 0x3262997,
        bytes: [0xe8, 0xe4, 0x5a, 0x00, 0x00],
        blake3: "ffe853ed17e4ba3c9950c15856751a48bf88990c3928d7b8b36fbc2d87a64896",
        target_rva: 0x3268480,
    },
    SiteRow {
        name: "given_call_3265d75",
        form: Form::Given(4), // simple-model
        rva: 0x3265d75,
        bytes: [0xe8, 0x76, 0x78, 0x10, 0x02],
        blake3: "189d7449ae263d0688a853401e57f30fe4c1dcb223cbe35f4278e856a686ea29",
        target_rva: 0x536d5f0,
    },
    SiteRow {
        name: "given_call_3262b2c",
        form: Form::Given(5), // kind-2
        rva: 0x3262b2c,
        bytes: [0xe8, 0xff, 0x61, 0x00, 0x00],
        blake3: "3be265ccdbc86fbc1f3b0b23c60bf029fdd83caa4f3cbe351e7196f6ba68630b",
        target_rva: 0x3268d30,
    },
    SiteRow {
        name: "given_call_3262b54",
        form: Form::Given(6), // kind-23
        rva: 0x3262b54,
        bytes: [0xe8, 0x87, 0x69, 0x00, 0x00],
        blake3: "59554cb0c0e1050dba3d0d931f9197e05a32fe1711eaa90a3673046ed8254058",
        target_rva: 0x32694e0,
    },
    SiteRow {
        name: "part_call_3263480",
        form: Form::Part,
        rva: 0x3263480,
        bytes: [0xe8, 0x6b, 0xa1, 0x10, 0x02],
        blake3: "d120be512e5312e4d94e5a2c07075402c0440373b0aadbaf50890fd6950d0e0b",
        target_rva: 0x536d5f0,
    },
    SiteRow {
        name: "near_call_326306e",
        form: Form::Near(0),
        rva: 0x326306e,
        bytes: [0xe8, 0x5d, 0x6c, 0x00, 0x00],
        blake3: "69ffb2a6205c464d1944ba6b711159e3631ffdff06c805921b87cd472031ea3d",
        target_rva: 0x3269cd0,
    },
    SiteRow {
        name: "near_call_3264ddf",
        form: Form::Near(1),
        rva: 0x3264ddf,
        bytes: [0xe8, 0xec, 0x4e, 0x00, 0x00],
        blake3: "67212e08c6c0df037988d434ef0242d403a2c10ec729d4ac09ee5bd05e6ce942",
        target_rva: 0x3269cd0,
    },
    SiteRow {
        name: "tail_call_3265fe5",
        form: Form::Tail,
        rva: 0x3265fe5,
        bytes: [0xe8, 0x76, 0x5e, 0x00, 0x00],
        blake3: "e617ccb7857ae3b72f56dd5d73c729db791b8236c48787bf5abfc7608a0cf0c2",
        target_rva: 0x326be60,
    },
    SiteRow {
        name: "tagged_call_32637b9",
        form: Form::Tagged,
        rva: 0x32637b9,
        bytes: [0xe8, 0x62, 0x4f, 0x44, 0xfd],
        blake3: "b4ead9c695c71a38ad82764bf3cd09f41a7a095f83bc18cabb29b88483b732d6",
        target_rva: 0x6a8720,
    },
];

pub const PLACES_RVAS: Places = Places {
    tan: 0x5f40840,
    handle_flag: 0x4e3e340,
    level_for: 0x52ec9d0,
    model_test_a: 0x4ec8070,
    model_test_b: 0x4ecaff0,
    kind9_pool: 0x4e929d0,
    kind9_second: 0x4e4c850,
    kind9_key_at: 0x58,
    kind9_flags_at: 0x84,
    body_picture: 0x1736b20,
    body_frame: 0x261df20,
    strand_room: 0x554f7c0,
    fade_shared: 0x4e65350,
    fade_shared_first: 0x4e656e0,
    fade_own: 0x5579b90,
    fade_own_first: 0x4edf480,
    fade_copies: 0xa15e080,
    fade_step: 0x6159ce0,
    fade_pick: 0x6172270,
    thread_kind_at: 0x12d8,
    slot_matrix: 0xa0,
    slot_bounds: 0xb0,
    slot_centre: 0xc0,
    slot_shape_switch: 0xe0,
    slot_shape: 0xf8,
    slot_shape_other: 0x100,
    slot_fade: 0x178,
    slot_fade_first: 0x180,
    frame: 0x77ae494,
    camera: 0x840d8d0,
    camera_cell: 0x840d8c0,
    fade: 0x6adb3c4,
    switches: 0x840d8e1,
    scales: 0xab4a400,
    cell: 0x615a290,
    one: 0x5fc6ed8,
    cell_weights: 0x6159c90,
    cell_back: 0x615ad78,
    row1: 0x6159bc0,
    row2: 0x615afb0,
    height_step: 0x6159c28,
    piece_switch: 0x840dc58,
    heights: 0x8406468,
    heights_count: 0x840647a,
    body_axis: 0x8fdbdb0,
    strand_count: 0x840647c,
    marked_count: 0x840647e,
    marked_on: 0x840d8e3,
    entity_records: 0x8406440,
    scene_geometry: 0x840db40,
    build_word: 0x840d918,
    body_geometry: 0x840dbc0,
    marked_list: 0x84063e8,
    marked_rows: 0x840d890,
    mark_scale: 0x615b98c,
    build_record: 0x4ee0570,
    entity_record: 0x5094fa0,
    tag_row: 0x5310dd0,
    touch: 0x4e89f90,
    touch_second: 0x4e2f880,
    height_place: 0x4e94180,
    kind_record: 0x6a87c0,
    pool_room: 0x4ee01b0,
    body_geometry_own_fn: 0x326b1e0,
    body_geometry_fn: 0x552d4c0,
    curve: 0x4dacf70,
    mark: 0x261ee30,
    grow_marked_rows: 0x5d42850,
    part_near: 0x4e51ee0,
    part_far: 0x4e51ed0,
    slot_part_drawn: 0x60,
    slot_part_type: 0x68,
    head_owner: 0x85626b0,
    head_words: 0x616de60,
    head_list: 0x8406390,
    head_base: 0xa943aa0,
    build_records: 0x84063d8,
    cleared_word: 0x840db58,
    kept_heap: 0x84063e0,
    kept_heap_begin_at: 0x20,
    heights_halves: 0x8406460,
    geometry_tables: 0x840d850,
    geometry_current: 0x840d8a8,
};

/// Checks table shape: one of each form, consistent instance/near targets.
pub fn verify_shape(rows: &[SiteRow]) -> Result<(), &'static str> {
    let one = |form: Form| rows.iter().filter(|row| row.form == form).count() == 1;
    let all = [
        Form::Walk,
        Form::Geometry,
        Form::Instance,
        Form::Spot,
        Form::Strand,
        Form::Body(0),
        Form::Body(1),
        Form::Scene,
        Form::Part,
        Form::Near(0),
        Form::Near(1),
        Form::Tail,
        Form::Tagged,
    ]
    .into_iter()
    .all(one)
        && (0..ARMS.len()).all(|which| one(Form::Given(which)));
    let instance = rows
        .iter()
        .find(|row| row.form == Form::Instance)
        .map(|row| row.target_rva);
    let same = rows
        .iter()
        .filter(|row| {
            matches!(
                row.form,
                Form::Spot | Form::Strand | Form::Body(_) | Form::Scene
            )
        })
        .all(|row| Some(row.target_rva) == instance);
    let near = |site| {
        rows.iter()
            .find(|row| row.form == Form::Near(site))
            .map(|row| row.target_rva)
    };
    let same = same && near(0) == near(1);
    let targets = rows
        .iter()
        .all(|row| call_target(row.rva, &row.bytes) == Some(row.target_rva));
    if all && same && targets && rows.len() == 13 + ARMS.len() {
        Ok(())
    } else {
        Err("rt_gather site table shape mismatch")
    }
}

/// Verifies every site row's bytes and BLAKE3 digest against the mapped image.
///
/// # Safety
/// `base..base + size` is mapped and readable.
pub unsafe fn verify_all(base: usize, size: usize) -> Result<(), &'static str> {
    verify_shape(&SITES)?;
    for row in &SITES {
        // SAFETY: caller guarantees mapped image.
        unsafe {
            check_bytes(base, size, row.rva, &row.bytes)?;
            check_blake3(base, size, row.rva, row.rva + row.bytes.len(), row.blake3)?;
        }
    }
    Ok(())
}
