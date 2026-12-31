use super::*;
use crate::enginehook_cpu::rt_gather::core::compare::tests::strands_scene;
use crate::enginehook_cpu::rt_gather::core::entry::ent;
use crate::enginehook_cpu::rt_gather::core::entry::tests::{Fake, MODEL, S};
use crate::enginehook_cpu::rt_gather::core::mem::Sparse;
use crate::enginehook_cpu::rt_gather::core::walk::{look, look_all};

const E0: u64 = 0x40_0000;
const P0: u64 = 0x8_1000;
/// The title's table of geometries: one group.
const TABLE: u64 = 0x60_0000;
const POOL: u64 = 0x70_0000;

/// A title that answers from the test's bytes and writes down what it
/// was asked.
#[derive(Default)]
struct Hand {
    m: Sparse,
    said: Vec<String>,
    /// Geometries by piece: the address answered (0: refused).
    geometry: Vec<(u64, u64)>,
    /// What the next instances answer (all ones when it runs out).
    instances: Vec<u32>,
    near: bool,
    handle_flag: u32,
    refuses: bool,
    pool_room: u32,
    body_geometry: u64,
    /// The rows of the instances, in order; the lines asked for.
    rows: Vec<[[u8; 16]; 4]>,
    asked: std::sync::Mutex<Vec<u64>>,
}

impl Memory for Hand {
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        self.m.bytes(at)
    }
    fn ask(&self, at: u64) {
        self.asked.lock().unwrap().push(at);
    }
}

impl Hands for Hand {
    fn write(&mut self, at: u64, bytes: &[u8]) {
        self.m.put(at, bytes);
    }
    fn build_record(
        &mut self,
        request: &mut [u8; REQUEST],
        out: &mut [u8; RECORD],
        third: u32,
        fourth: u32,
        fifth: u32,
        sixth: u8,
    ) {
        let word = u32::from_le_bytes([request[0x88], request[0x89], request[0x8A], request[0x8B]]);
        out[0] = word as u8;
        self.said
            .push(format!("record {word:x} {third} {fourth} {fifth} {sixth}"));
    }
    fn given(&mut self, arm: Unported, _: u64, record: u64, rest: [u64; 6]) -> u32 {
        self.said
            .push(format!("given {arm:?} {record:x} {rest:x?}"));
        if self.instances.is_empty() {
            u32::MAX
        } else {
            self.instances.remove(0)
        }
    }
    fn scene_instance(&mut self, _: u64, record: [u64; 3], geometry: u64) -> u32 {
        self.said
            .push(format!("scene {:x} {geometry:x}", record[1]));
        0
    }
    fn tail(&mut self, _: u64) {
        self.said.push("tail".into());
    }
    fn geometry(&mut self, _: u64, entity: u64, piece: u64, args: &Geometry, _: &mut u16) -> u64 {
        self.said.push(format!(
            "geometry {entity:x} {piece:x} {} {}",
            args.which, args.counted
        ));
        self.geometry
            .iter()
            .find(|(p, _)| *p == piece)
            .map_or(0, |(_, g)| *g)
    }
    fn instance(
        &mut self,
        _: u64,
        record: u64,
        geometry: u64,
        rows: &[[u8; 16]; 4],
        a5: u32,
        a6: u8,
        mask: u8,
        a8: u32,
        a9: u64,
        last: [u8; 4],
    ) -> u32 {
        self.rows.push(*rows);
        self.said.push(format!(
            "instance {record:x} {geometry:x} {a5} {a6} {mask:x} {a8} {a9} {last:?}"
        ));
        if self.instances.is_empty() {
            u32::MAX
        } else {
            self.instances.remove(0)
        }
    }
    fn near(
        &mut self,
        _: u64,
        record: u64,
        _: u32,
        a4: u32,
        a5: u16,
        a6: u32,
        out: Option<&mut u32>,
        a8: u8,
    ) -> bool {
        self.said.push(format!(
            "near {record:x} {a4} {a5:x} {a6:x} {} {a8}",
            out.is_some()
        ));
        self.near
    }
    fn entity_record(&mut self, entity: u64) -> u64 {
        self.said.push(format!("entity-record {entity:x}"));
        0x77
    }
    fn tag_row(&mut self, entity: u64) {
        self.said.push(format!("tag-row {entity:x}"));
    }
    fn touch(&mut self, table: u64, second_form: bool) {
        self.said.push(format!("touch {table:x} {second_form}"));
    }
    fn height_place(&mut self, _: u64, key: i32) -> (u64, u32, bool) {
        self.said.push(format!("height {key}"));
        (0x90_0000, 0x12, true)
    }
    fn kind_record(&mut self, record: u64, pointer: u64, count: u32) {
        self.said
            .push(format!("kind-record {record:x} {pointer:x} {count}"));
    }
    fn handle_flag(&self, _: u32) -> u32 {
        self.handle_flag
    }
    fn tagged(&mut self, entity: u64, pointer: u64, count: u32) -> bool {
        self.said
            .push(format!("tagged {entity:x} {pointer:x} {count}"));
        !self.refuses
    }
    fn pool_room(&self) -> u32 {
        self.pool_room
    }
    fn body_geometry(&mut self, entity: u64, body: u64, own: bool) -> u64 {
        self.said
            .push(format!("body-geometry {entity:x} {body:x} {own}"));
        self.body_geometry
    }
    fn curve(&self, kind: u8, size: f32, distance: f32) -> f32 {
        f32::from(kind) + size + distance
    }
    fn mark(&mut self, body: u64, word: u32, number: u32) {
        self.said.push(format!("mark {body:x} {word:x} {number}"));
    }
    fn grow_marked_rows(&mut self, capacity: u32) {
        self.said.push(format!("grow {capacity}"));
        let w = World::test();
        self.m
            .put_u32(w.marked_rows, capacity)
            .put_u64(w.marked_rows + 8, 0x92_0000);
    }
}

/// Two ordinary entities with two pieces each, the pool of build records
/// and one geometry for each piece in the title's table.
fn scene() -> Hand {
    let mut m = Sparse::default();
    m.put_u32(S + 0xAC, 2).put_u64(S + 0xB0, 0x30_0000);
    m.put_u32(S + 0xF0, 0x100)
        .put_u32(S + 0xF4, 1)
        .put_u32(S + 0xF8, 1);
    for i in 0..2u64 {
        let (record, e) = (0x30_0000 + 0x18 * i, E0 + 0x1000 * i);
        m.put_u64(record, e)
            .put_u32(e + ent::FRAME, 77)
            .put_u64(e + ent::MODEL, MODEL)
            .put_u8(e + ent::KIND, 5);
    }
    m.put_u64(MODEL + 0x10, 0x5555)
        .put_u64(MODEL + 0x50, 0x5_0000);
    m.put_u64(0x5_0000, 0x8_0000).put_u16(0x5_0000 + 8, 2);
    for j in 0..2 {
        m.put_u64(0x8_0000 + 8 * j, P0 + 0x100 * j)
            .put_u8(P0 + 0x100 * j + 0x34, 1);
    }
    let w = World::test();
    m.put_u64(w.build_records, POOL).put_u16(w.build_word, 5);
    let mut hand = Hand {
        m,
        ..Hand::default()
    };
    for j in 0..2u64 {
        let g = TABLE + 0x100 * j;
        // No build record yet, a key, and bits the walk clears.
        hand.m
            .put_u32(g, 0xFFFF_0000)
            .put_u64(g + 8, 0xABC0 + j)
            .put_u64(g + 0x10, 0x8000_0000_0000_0123);
        hand.geometry.push((P0 + 0x100 * j, g));
    }
    hand
}

fn looks(h: &Hand) -> Looks {
    let mut looks = Looks::default();
    look_all(
        h,
        &Fake::default(),
        &World::test(),
        S,
        16,
        &mut looks,
        |_, _, _| {},
    );
    looks
}

fn never(_: &Hand, _: u64, _: &mut Looks) -> Look {
    panic!("no record is looked at again")
}

#[test]
fn an_entitys_pieces_get_their_geometry_and_an_instance_in_order() {
    let (mut h, w) = (scene(), World::test());
    let looks = looks(&h);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    let calls: Vec<&str> = h
        .said
        .iter()
        .map(|s| s.split(' ').next().unwrap())
        .collect();
    assert_eq!(
        calls.iter().filter(|c| **c == "geometry").count(),
        calls.iter().filter(|c| **c == "instance").count()
    );
    assert_eq!(
        calls[..5],
        [
            "entity-record",
            "geometry",
            "instance",
            "geometry",
            "instance"
        ],
        "{:?}",
        h.said
    );
    assert_eq!(calls.len(), 10);
    // A geometry without a build record takes the number of the next
    // one, once; the walk keeps bit 63 alone of its third word.
    assert_eq!(h.u32(TABLE), 0x0005_0000);
    assert_eq!(h.u64(TABLE + 0x10), 0x8000_0000_0000_0000);
    let first: Vec<&String> = h
        .said
        .iter()
        .filter(|s| s.starts_with("instance"))
        .collect();
    assert!(
        first[0].starts_with(&format!("instance 300000 {TABLE:x} 5 ")),
        "{}",
        first[0]
    );
}

#[test]
fn a_walk_block_by_block_with_the_look_between_is_the_whole_walk() {
    let (mut whole, w, t) = (scene(), World::test(), Fake::default());
    let all = looks(&whole);
    commit(&mut whole, &t, &w, S, std::slice::from_ref(&all), never);
    // One record a block, each looked at after the commit of the one before.
    let mut h = scene();
    let head = crate::enginehook_cpu::rt_gather::core::head::head(&h, &t, &w, S);
    let mut walk = Walk::begin(&mut h, &w, S);
    for i in 0..crate::enginehook_cpu::rt_gather::core::walk::records(&h, S) {
        let mut block = Looks::default();
        assert!(crate::enginehook_cpu::rt_gather::core::walk::look_block(
            &h,
            &t,
            &w,
            &head,
            S,
            i,
            i + 1,
            &mut block
        ));
        walk.block(&mut h, &t, &w, S, &block, never);
    }
    Walk::end(&mut h, &w, S);
    assert!(!h.said.is_empty());
    assert_eq!(h.said, whole.said);
}

#[test]
fn a_refused_geometry_gets_no_instance() {
    let (mut h, w) = (scene(), World::test());
    h.geometry.clear();
    let looks = looks(&h);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    assert!(
        h.said.iter().all(|s| !s.starts_with("instance")) && h.said.len() == 6,
        "{:?}",
        h.said
    );
}

#[test]
fn the_head_makes_the_scenes_own_build_records() {
    let (mut h, w) = (scene(), World::test());
    h.m.put_u8(S + 0x40A, 2 | 4)
        .put_u32(S + 0xFC, 7)
        .put_u32(S + 0xF8, 9)
        .put_u8(S + 0xE9, 1);
    h.m.put(w.head_words, &[0x11; 16]);
    assert_eq!(head(&mut h, &w, S), (5, 6));
    assert_eq!(
        h.said,
        [
            "record 11111111 7 9 0 0",
            "record 3003f 7 9 0 0",
            "record 30038 7 9 0 0"
        ]
    );
    assert_eq!(h.u16(w.build_word), 8);
    assert_eq!(
        [
            h.u8(POOL + 5 * 0x74),
            h.u8(POOL + 6 * 0x74),
            h.u8(POOL + 7 * 0x74)
        ],
        [0x11, 0x3F, 0x38]
    );

    // Bit 0: the other pair of words; no bit: nothing.
    let mut h = scene();
    h.m.put_u8(S + 0x40A, 1);
    assert_eq!(head(&mut h, &w, S), (u32::MAX, 5));
    assert_eq!(h.said, ["record 30000 0 1 0 1", "record 30001 0 1 0 1"]);
    let mut h = scene();
    assert_eq!(head(&mut h, &w, S), (u32::MAX, u32::MAX));
    assert!(h.said.is_empty());
}

#[test]
fn a_written_cell_clears_the_instance_it_held() {
    let (mut h, w) = (scene(), World::test());
    h.m.put_u64(S + 0xD0, 0xF_0000)
        .put_u64(S + 0x28, 0xF_8000)
        .put_u64(w.cleared_word, 0x1234);
    h.m.put_u32(0xF_0000 + 8 * 3 + 4, 2)
        .put(0xF_8000 + 2 * 0x60, &[0xEE; 0x60]);
    h.m.put_u32(0xF_0000 + 8 * 4 + 4, u32::MAX);
    write_cell(&mut h, &w, S, 3, 2.5, 9);
    assert_eq!((h.f32(0xF_0000 + 24), h.u32(0xF_0000 + 28)), (2.5, 9));
    let old = 0xF_8000 + 2 * 0x60;
    assert_eq!(
        (h.bytes::<0x40>(old), h.u64(old + 0x50), h.u8(old + 0x40)),
        ([0; 0x40], 0x1234, 0xEE)
    );
    // A cell that held nothing: only the cell is written.
    write_cell(&mut h, &w, S, 4, 1.0, 7);
    assert_eq!(h.u32(0xF_0000 + 36), 7);
}

#[test]
fn the_geometry_of_a_key_is_found_in_the_titles_table_as_the_title_does() {
    let (mut m, w) = (Sparse::default(), World::test());
    assert_eq!(
        tails::geometry_of(&m, &w, 0xABC),
        0,
        "a table without groups"
    );
    // The second of the two tables is the current one: four groups.
    m.put_u32(w.geometry_current, 1)
        .put_u32(w.geometry_tables + 16, 4)
        .put_u64(w.geometry_tables + 24, TABLE);
    let key = 0xABCu64;
    let hash = {
        let mut x = key;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        (x ^ x >> 33) as u32
    };
    let group = TABLE + u64::from(hash >> 7 & 3) * 0x790;
    // A full group of other tags (FFh is not "never used"), so the search
    // goes on to the next one.
    m.put(group, &[0xFF; 16]);
    let next = TABLE + u64::from((hash >> 7).wrapping_add(1) & 3) * 0x790;
    let mut tags = [0x80u8; 16];
    tags[2] = hash as u8 & 0x7F;
    m.put(next, &tags).put_u64(next + 0x10 + 2 * 0x78, key);
    assert_eq!(tails::geometry_of(&m, &w, key), next + 0x10 + 2 * 0x78 + 8);
    assert_eq!(
        tails::geometry_of(&m, &w, key + 1),
        0,
        "ends at a place never used"
    );
}

#[test]
fn a_record_whose_bit_40h_turned_is_looked_at_again_at_its_turn() {
    let (mut h, w) = (scene(), World::test());
    let looks = looks(&h);
    h.m.put_u8(E0 + 0x1000 + ent::FLAGS_129, 0x40);
    let mut asked = Vec::new();
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        |h, record, fresh| {
            asked.push(record);
            let t = Fake::default();
            let head = crate::enginehook_cpu::rt_gather::core::head::head(h, &t, &World::test(), S);
            look(h, &t, &World::test(), &head, S, record, fresh)
        },
    );
    assert_eq!(asked, [0x30_0018]);
    // Both entities still get their pieces: the second from the new look.
    assert_eq!(
        h.said
            .iter()
            .filter(|s| s.starts_with("geometry 401000"))
            .count(),
        h.said
            .iter()
            .filter(|s| s.starts_with("geometry 400000"))
            .count()
    );

    // The same when the title's answer for the entity's handle is another.
    let mut h = scene();
    h.m.put_u32(E0 + ent::HANDLE, 9);
    let looks = self::looks(&h);
    h.handle_flag = 1;
    asked.clear();
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        |h, record, fresh| {
            asked.push(record);
            let t = Fake {
                handle_flag: 1,
                ..Fake::default()
            };
            let head = crate::enginehook_cpu::rt_gather::core::head::head(h, &t, &World::test(), S);
            look(h, &t, &World::test(), &head, S, record, fresh)
        },
    );
    assert_eq!(asked, [0x30_0000]);
}

#[test]
fn strands_with_pieces_of_their_own_get_their_instances_and_cells() {
    let (m, w) = (strands_scene(), World::test());
    let mut h = Hand {
        m,
        ..Hand::default()
    };
    let g = TABLE + 0x4000;
    h.m.put_u64(w.build_records, POOL).put_u16(w.build_word, 3);
    h.m.put_u32(g, 0xFFFF_0000).put_u64(g + 8, 0xABC);
    h.geometry.push((P0, g));
    // The key's place in the title's table: one group, the first place.
    h.m.put_u32(w.geometry_tables, 1)
        .put_u64(w.geometry_tables + 8, TABLE);
    let hash = {
        let mut x = 0xABCu64;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        (x ^ x >> 33) as u32
    };
    let mut tags = [0x80u8; 16];
    tags[0] = hash as u8 & 0x7F;
    h.m.put(TABLE, &tags)
        .put_u64(TABLE + 0x10, 0xABC)
        .put_u16(TABLE + 0x18 + 2, 3);
    let looks = looks(&h);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    let instances: Vec<&String> = h
        .said
        .iter()
        .filter(|s| s.starts_with("instance"))
        .collect();
    assert_eq!(instances.len(), 3, "{:?}", h.said);
    assert!(
        instances
            .iter()
            .all(|s| s.contains(&format!(" {:x} 3 ", TABLE + 0x18))),
        "the table's own record and its number: {instances:?}"
    );
}

/// The scene with a third call that carries a height for each piece.
fn heights_scene() -> (Hand, Fake) {
    const A: u64 = 0xA_0000;
    let mut h = scene();
    let v528 = h.u64(MODEL + 0x10);
    h.m.put_u16(v528 + 0x18, 1)
        .put_u8(S + 0x311, 1)
        .put_u8(S + 0x11A, 1);
    for i in 0..2 {
        let e = E0 + 0x1000 * i;
        h.m.put_u8(e + 0x127, 0x80)
            .put_u64(0x30_0000 + 0x18 * i + 8, 1 << 0x11);
        h.m.put_u64(e + 0x110, A)
            .put_u64(A + 0x18, A + 0x100)
            .put_u16(e + 0x11C, 0xFFFF);
    }
    for j in 0..2 {
        h.m.put_u8(P0 + 0x100 * j + 0x34, 0x21);
    }
    (
        h,
        Fake {
            model_test_a: true,
            ..Fake::default()
        },
    )
}

#[test]
fn a_height_is_found_or_made_and_a_full_table_cuts_the_piece() {
    let w = World::test();
    let (mut h, t) = heights_scene();
    let mut looks = Looks::default();
    look_all(&h, &t, &w, S, 16, &mut looks, |_, _, _| {});
    // An empty table with room: the height is made once, as entry 0,
    // and found by the calls after it.
    h.m.put_u64(w.heights_halves, 0x91_0000);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    assert_eq!(
        h.said.iter().filter(|s| s.starts_with("height")).count(),
        4,
        "the fake's table never finds: {:?}",
        h.said
    );
    assert_eq!(h.u16(w.heights_count), 4);
    // The place the title's function gave: the key, and the count before.
    let pair = 0x90_0000 + 0x90 + 2 * 8;
    assert_eq!((h.i32(pair + 0x10), h.u32(pair + 0x14)), (0, 3));

    // A full table without the height: no third call, and the pieces
    // after a cut one hand on a count that is one less.
    let (mut h, _) = heights_scene();
    h.m.put_u16(w.heights_count, 0x1D);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    assert!(
        h.said
            .iter()
            .all(|s| !s.starts_with("height") && !s.starts_with("geometry 400000 81000 2")),
        "{:?}",
        h.said
    );
    assert!(
        h.said.contains(&"geometry 400000 81100 0 0".to_string()),
        "{:?}",
        h.said
    );
}

#[test]
fn an_entity_the_near_function_takes_gets_nothing_more() {
    let (mut h, w) = (scene(), World::test());
    h.m.put_u8(S + 0x2F4, 1)
        .put_f32(S + 0x2F8, 1.0e6)
        .put_u8(E0 + ent::FLAGS_125, 0x80)
        .put_u8(E0 + 0x12C, 1);
    let looks = looks(&h);
    assert_eq!(looks.near_calls.len(), 1);
    h.near = true;
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    assert!(
        h.said[0].starts_with("near 300000 ") && h.said[0].ends_with(" ffff ffffffff false 0"),
        "{:?}",
        h.said
    );
    assert!(
        h.said[1..]
            .iter()
            .all(|s| !s.contains(" 400000 ") && !s.contains(" 300000 ")),
        "{:?}",
        h.said
    );
    // Not taken: the entity goes on as any other.
    let mut h = scene();
    h.m.put_u8(S + 0x2F4, 1)
        .put_f32(S + 0x2F8, 1.0e6)
        .put_u8(E0 + ent::FLAGS_125, 0x80)
        .put_u8(E0 + 0x12C, 1);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    assert!(
        h.said[1..].iter().any(|s| s.starts_with("geometry 400000")),
        "{:?}",
        h.said
    );
}

#[test]
fn a_simple_model_is_called_by_what_its_cell_holds_and_takes_the_cell() {
    let (mut h, w) = (scene(), World::test());
    h.m.put_u64(S + 0xD0, 0xF_0000)
        .put_u64(S + 0x28, 0xF_8000)
        .put_u32(0xF_0000 + 8 * 2 + 4, u32::MAX);
    let g = Given {
        arm: Unported::SimpleModel,
        record: 0x30_0000,
        asked: 1,
        flags: 0,
        entity: E0,
        cell: 2,
        radius: 3.0f32.to_bits(),
        a6: 1,
        a7: 0,
        high_125: true,
    };
    h.instances = vec![7];
    given(&mut h, &w, S, &g);
    assert_eq!(h.said, ["given SimpleModel 300000 [0, 1, 0, 1, 0, 0]"]);
    assert_eq!((h.f32(0xF_0000 + 16), h.u32(0xF_0000 + 20)), (3.0, 7));
    // Now the cell holds as much: no call, or a call that leaves the
    // cell alone when the record asks for it.
    given(&mut h, &w, S, &g);
    assert_eq!(h.said.len(), 1);
    h.instances = vec![8];
    given(&mut h, &w, S, &Given { flags: 0x8000, ..g });
    assert_eq!(h.said[1], "given SimpleModel 300000 [0, 1, 0, 1, 0, 1]");
    assert_eq!(h.u32(0xF_0000 + 20), 7);
}

#[test]
fn after_the_loop_come_the_scenes_own_instance_and_the_last_function() {
    let (mut h, w) = (scene(), World::test());
    h.geometry.clear();
    h.m.put_u32(S + 0x10C, 2)
        .put_u64(S + 0x38, 0xF_4000)
        .put_u32(0xF_4000, 1);
    h.m.put_u8(S + 0x11C, 1).put_f32(S + 0x3C8, 2.0);
    let looks = looks(&h);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    let n = h.said.len();
    assert_eq!(
        h.said[n - 2..],
        [
            format!("scene {:x} {:x}", (0b10u64 << 17) + 0x38, w.scene_geometry),
            "tail".to_string()
        ]
    );
}

#[test]
fn a_tagged_kind_18_entity_joins_the_titles_row_or_is_passed_over() {
    let (mut h, w) = (scene(), World::test());
    h.m.put_u8(E0 + ent::KIND, 0x12)
        .put_u8(S + 0xE9, 1)
        .put_u64(E0 + 0x4C0, 0xBEEF)
        .put_u32(E0 + 0x768, 3);
    let looks = looks(&h);
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    let first: Vec<&str> = h
        .said
        .iter()
        .take(3)
        .map(|s| s.split(' ').next().unwrap())
        .collect();
    assert_eq!(
        (first, &h.said[1][..]),
        (
            vec!["tag-row", "tagged", "geometry"],
            "tagged 400000 beef 3"
        )
    );

    let mut h = scene();
    h.m.put_u8(E0 + ent::KIND, 0x12).put_u8(S + 0xE9, 1);
    h.refuses = true;
    commit(
        &mut h,
        &Fake::default(),
        &w,
        S,
        std::slice::from_ref(&looks),
        never,
    );
    assert!(
        h.said.iter().all(|s| !s.starts_with("geometry 400000")),
        "{:?}",
        h.said
    );
    assert!(
        h.said.iter().any(|s| s.starts_with("geometry 401000")),
        "the next entity goes on: {:?}",
        h.said
    );
}

/// The merged body of the check's tests, with the title's lists.
fn body_hand() -> Hand {
    let w = World::test();
    let mut h = Hand {
        m: crate::enginehook_cpu::rt_gather::core::compare::tests::body_scene(),
        pool_room: 0x2000,
        body_geometry: 0x66_0000,
        ..Hand::default()
    };
    h.m.put_u64(w.build_records, POOL)
        .put_u64(w.marked_list, 0x93_0000)
        .put_u64(w.entity_records, 0x94_0000);
    h
}

#[test]
fn a_merged_bodys_strands_get_their_two_geometries_and_are_marked() {
    let (mut h, w, t) = (body_hand(), World::test(), Fake::default());
    let e = crate::enginehook_cpu::rt_gather::core::entry::tests::E;
    let looks = looks(&h);
    h.instances = vec![1, 2, 3, 4];
    commit(&mut h, &t, &w, S, std::slice::from_ref(&looks), never);
    // The head made the scene's three records (byte 40Ah = 7): 0, and 1.
    let after: Vec<&String> = h
        .said
        .iter()
        .skip_while(|s| !s.starts_with("body-geometry"))
        .collect();
    assert_eq!(after[0], &format!("body-geometry {e:x} f1000 true"));
    let instances: Vec<&&String> = after.iter().filter(|s| s.starts_with("instance")).collect();
    assert_eq!(instances.len(), 4, "{after:?}");
    assert!(
        instances[0].starts_with(&format!("instance 30000 {:x} 0 6 20 0 ", w.body_geometry))
            && instances[0].ends_with("[0, 0, 0, 1]"),
        "{}",
        instances[0]
    );
    assert!(
        instances[3].starts_with("instance 30000 660000 1 4 40 2 ")
            && instances[3].ends_with("[0, 0, 0, 0]"),
        "{}",
        instances[3]
    );
    assert!(
        after.iter().all(|s| !s.starts_with("mark")),
        "the scene does not mark"
    );

    // A scene that marks: once for each strand. A list of marked strands:
    // the three are listed, the entity's row and its first strand written.
    let mut h = body_hand();
    h.m.put_u8(S + 0x409, 1)
        .put_u8(w.marked_on, 1)
        .put_u16(e + 0x12E, 2)
        .put_u32(0x94_0000 + 2 * 0x44 + 0x3C, 0xFFFF_0001);
    h.m.put_u16(w.marked_count, 5).put_u16(w.strand_count, 0x10);
    h.instances = vec![1, 2, 3, 4];
    commit(&mut h, &t, &w, S, std::slice::from_ref(&looks), never);
    assert_eq!(
        h.said
            .iter()
            .filter(|s| s.starts_with("mark f1000 14 "))
            .count(),
        3,
        "{:?}",
        h.said
    );
    assert_eq!(
        (
            h.u16(w.marked_count),
            h.u16(0x93_0000 + 5 * 2),
            h.u16(0x93_0000 + 7 * 2)
        ),
        (8, 0, 2)
    );
    assert!(h.said.contains(&"grow 1".to_string()));
    assert_eq!(
        (
            h.u32(w.marked_rows + 4),
            h.u64(0x92_0000),
            h.u32(0x92_0000 + 8)
        ),
        (1, e, 3 << 16 | 5)
    );
    // The count of strands in bodies takes the last marked strand's
    // number and one, and the entity's record keeps the count before.
    assert_eq!(
        (h.u16(w.strand_count), h.u16(0x94_0000 + 2 * 0x44 + 0x3E)),
        (0x13, 0x10)
    );

    // No room for another build record, or no geometry of the entity's.
    let mut h = body_hand();
    h.pool_room = 3;
    commit(&mut h, &t, &w, S, std::slice::from_ref(&looks), never);
    assert!(
        h.said.iter().all(|s| !s.starts_with("instance")),
        "{:?}",
        h.said
    );
    let mut h = body_hand();
    h.body_geometry = 0;
    commit(&mut h, &t, &w, S, std::slice::from_ref(&looks), never);
    assert_eq!(
        h.said.iter().filter(|s| s.starts_with("instance")).count(),
        3
    );
}

#[test]
fn a_bodys_rows_made_ahead_are_the_rows_and_a_record_that_moved_is_made_again() {
    let (w, t) = (World::test(), Fake::default());
    // The scene's strands with rows that have a length.
    let hand = || {
        let mut h = body_hand();
        for i in 0..3u64 {
            let r = crate::enginehook_cpu::rt_gather::core::tail::tests::LIST + 0x40 * i;
            h.m.put_f32(r, 1.0)
                .put_f32(r + 0x14, 2.0)
                .put_f32(r + 0x28, 3.0);
        }
        h
    };
    let mut plain = hand();
    let here = looks(&plain);
    assert!(here.ready.is_empty());
    plain.asked.lock().unwrap().clear();
    commit(&mut plain, &t, &w, S, std::slice::from_ref(&here), never);
    assert!(plain.asked.lock().unwrap().is_empty() && plain.rows.len() == 4);

    let mut ahead = hand();
    let mut afar = Looks {
        afar: true,
        ..Looks::default()
    };
    look_all(&ahead, &t, &w, S, 16, &mut afar, |_, _, _| {});
    assert_eq!((afar.ready.len(), &afar.strands), (4, &here.strands));
    ahead.asked.lock().unwrap().clear();
    commit(&mut ahead, &t, &w, S, std::slice::from_ref(&afar), never);
    assert_eq!((&ahead.said, &ahead.rows), (&plain.said, &plain.rows));
    let last = here.strands.last().unwrap().at;
    assert!(
        ahead.asked.lock().unwrap().contains(&last),
        "{:x?}",
        ahead.asked.lock().unwrap()
    );

    // The last strand's record turns between the look and its turn: its
    // rows are of what it holds then, the others are as they were.
    let turned = |mut h: Hand| {
        h.m.put_f32(last, 0.25).put_f32(last + 4, 0.75);
        h
    };
    let (mut now, mut moved) = (turned(hand()), turned(hand()));
    commit(&mut now, &t, &w, S, std::slice::from_ref(&here), never);
    commit(&mut moved, &t, &w, S, std::slice::from_ref(&afar), never);
    assert_eq!(moved.rows, now.rows);
    assert_ne!(moved.rows[3], plain.rows[3]);

    // Without the entity's geometry the strands outside the body are
    // passed over with their rows.
    let (mut one, mut other) = (hand(), hand());
    (one.body_geometry, other.body_geometry) = (0, 0);
    commit(&mut one, &t, &w, S, std::slice::from_ref(&here), never);
    commit(&mut other, &t, &w, S, std::slice::from_ref(&afar), never);
    assert_eq!((one.rows.len(), &one.rows), (3, &other.rows));
}

#[test]
fn the_lines_of_a_look_made_afar_are_asked_for_before_their_records_turn() {
    let (w, t) = (World::test(), Fake::default());
    let mut h = scene();
    h.m.put_u32(0x30_0000 + 0x14, 0x740)
        .put_u32(0x30_0018 + 0x14, u32::MAX);
    h.m.put_u64(E0 + 0x1000 + 0x110, 0xA_0000)
        .put_u64(0xA_0000 + 0x18, 0xA_0100);
    let mut afar = Looks {
        afar: true,
        ..Looks::default()
    };
    look_all(&h, &t, &w, S, 16, &mut afar, |_, _, _| {});
    h.asked.lock().unwrap().clear();
    commit(&mut h, &t, &w, S, std::slice::from_ref(&afar), never);
    let asked = h.asked.lock().unwrap();
    assert!(
        asked.contains(&(E0 + ent::FLAGS_129))
            && asked.contains(&(E0 + 0x1000 + ent::FLAGS_129))
            && asked.contains(&0xA_0010),
        "{asked:x?}"
    );
    // The kept build records of the entity that has some, also when the
    // look was made here; none without the title's heap of them.
    let kept = |asked: &[u64]| {
        asked
            .iter()
            .copied()
            .filter(|at| *at >= w.kept_records)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        kept(&asked),
        [0x740, 0x780, 0x7C0].map(|at| w.kept_records + at)
    );
    drop(asked);
    let here = looks(&h);
    h.asked.lock().unwrap().clear();
    commit(&mut h, &t, &w, S, std::slice::from_ref(&here), never);
    assert_eq!(kept(&h.asked.lock().unwrap()).len(), 3);
    assert_eq!(h.asked.lock().unwrap().len(), 3);
    h.asked.lock().unwrap().clear();
    commit(
        &mut h,
        &t,
        &World {
            kept_records: 0,
            ..w
        },
        S,
        std::slice::from_ref(&here),
        never,
    );
    assert!(h.asked.lock().unwrap().is_empty());
}

#[test]
fn the_composites_lines_are_asked_for_before_the_first_of_their_group_and_change_nothing() {
    let composites = || {
        let mut h = scene();
        for i in 0..2u64 {
            let e = E0 + 0x1000 * i;
            h.m.put_u8(e + ent::KIND, 1)
                .put_u8(e + ent::FLAGS_B16, 8)
                .put_u32(e + 0x854, 1)
                .put_u64(e + 0x858, 0xB_0000 + 0x1000 * i);
        }
        h
    };
    let (w, t) = (
        World::test(),
        Fake {
            shape: 0xC_9000,
            ..Fake::default()
        },
    );
    let walk = |asks: bool| {
        let mut h = composites();
        let mut looks = Looks::default();
        look_all(&h, &t, &w, S, 64, &mut looks, |_, _, _| {});
        h.asked.lock().unwrap().clear();
        let mut walk = Walk::begin(&mut h, &w, S);
        walk.composites = asks;
        walk.block(&mut h, &t, &w, S, &looks, never);
        Walk::end(&mut h, &w, S);
        let asked = h.asked.lock().unwrap().clone();
        (h.said, asked)
    };
    let ((with, asked), (without, none)) = (walk(true), walk(false));
    assert_eq!(
        with.iter()
            .filter(|s| s.starts_with("given Composite"))
            .count(),
        2,
        "{with:?}"
    );
    assert_eq!(with, without);
    // Both lists once: the second composite is in the first one's group.
    assert_eq!(
        [0xB_0000, 0xB_1000].map(|list| asked.iter().filter(|at| **at == list).count()),
        [1, 1]
    );
    assert!(!none.iter().any(|at| (0xB_0000..0xC_0000).contains(at)));
}

/// The blocks looked at, all of them, before the first is committed:
/// what helpers do at most.
fn early(
    h: &mut Hand,
    t: &impl Title,
    w: &World,
    again: impl Fn(&Hand, u64, &mut Looks) -> Look + Copy,
    title: &Fake,
) -> [u32; 4] {
    let head = crate::enginehook_cpu::rt_gather::core::head::head(&*h, title, w, S);
    let blocks: Vec<Looks> = (0..crate::enginehook_cpu::rt_gather::core::walk::records(&*h, S))
        .map(|i| {
            let mut block = Looks::default();
            assert!(crate::enginehook_cpu::rt_gather::core::walk::look_block(
                &*h,
                t,
                w,
                &head,
                S,
                i,
                i + 1,
                &mut block
            ));
            block
        })
        .collect();
    let mut walk = Walk::begin(h, w, S);
    for block in &blocks {
        walk.block(h, title, w, S, block, again);
    }
    Walk::end(h, w, S);
    walk.late
}

#[test]
fn looks_made_before_every_commit_are_the_walk_for_an_entity_listed_twice_and_a_shared_model() {
    // The scene's entities share one model and its pieces; the second
    // record is made to list the first entity again.
    let twice = || {
        let mut h = scene();
        h.m.put_u64(0x30_0000 + 0x18, E0);
        h
    };
    let (w, t) = (World::test(), Fake::default());
    // Each record looked at after the commit of the one before.
    let mut turn_by_turn = twice();
    let head = crate::enginehook_cpu::rt_gather::core::head::head(&turn_by_turn, &t, &w, S);
    let mut walk = Walk::begin(&mut turn_by_turn, &w, S);
    for i in 0..crate::enginehook_cpu::rt_gather::core::walk::records(&turn_by_turn, S) {
        let mut block = Looks::default();
        assert!(crate::enginehook_cpu::rt_gather::core::walk::look_block(
            &turn_by_turn,
            &t,
            &w,
            &head,
            S,
            i,
            i + 1,
            &mut block
        ));
        walk.block(&mut turn_by_turn, &t, &w, S, &block, never);
    }
    Walk::end(&mut turn_by_turn, &w, S);
    let mut before = twice();
    assert_eq!(early(&mut before, &t, &w, never, &t), [0; 4]);
    assert!(
        before
            .said
            .iter()
            .filter(|s| s.starts_with(&format!("geometry {E0:x} ")))
            .count()
            >= 4,
        "{:?}",
        before.said
    );
    assert_eq!(before.said, turn_by_turn.said);
}

#[test]
fn a_look_made_where_the_title_cannot_be_asked_is_made_again_by_the_commit() {
    let handled = || {
        let mut h = scene();
        h.m.put_u32(E0 + ent::HANDLE, 5);
        h.handle_flag = 1;
        h
    };
    let (w, t) = (
        World::test(),
        Fake {
            handle_flag: 1,
            ..Fake::default()
        },
    );
    let mut plain = handled();
    let mut all = Looks::default();
    look_all(&plain, &t, &w, S, 16, &mut all, |_, _, _| {});
    commit(&mut plain, &t, &w, S, std::slice::from_ref(&all), never);
    // The helper's title does not ask the handle's test: the first
    // record's look is void and the commit makes it itself.
    let again = |h: &Hand, record: u64, fresh: &mut Looks| {
        look(
            h,
            &t,
            &World::test(),
            &crate::enginehook_cpu::rt_gather::core::head::head(h, &t, &World::test(), S),
            S,
            record,
            fresh,
        )
    };
    let mut helped = handled();
    let elsewhere = crate::enginehook_cpu::rt_gather::core::title::Elsewhere::new(&t, 4);
    assert_eq!(early(&mut helped, &elsewhere, &w, again, &t), [1, 0, 0, 0]);
    assert_eq!(helped.said, plain.said);
}

#[test]
fn blocks_looked_at_by_helpers_on_other_threads_are_the_walk() {
    use crate::enginehook_cpu::rt_gather::core::handover::Board;
    use crate::enginehook_cpu::rt_gather::core::walk::{look_block, look_block_while, records};
    let handled = || {
        let mut h = scene();
        h.m.put_u32(E0 + ent::HANDLE, 5);
        h.handle_flag = 1;
        h
    };
    let (w, t) = (
        World::test(),
        Fake {
            handle_flag: 1,
            ..Fake::default()
        },
    );
    let mut plain = handled();
    let mut all = Looks::default();
    look_all(&plain, &t, &w, S, 16, &mut all, |_, _, _| {});
    commit(&mut plain, &t, &w, S, std::slice::from_ref(&all), never);
    let again = |h: &Hand, record: u64, fresh: &mut Looks| {
        look(
            h,
            &t,
            &World::test(),
            &crate::enginehook_cpu::rt_gather::core::head::head(h, &t, &World::test(), S),
            S,
            record,
            fresh,
        )
    };
    for round in 0..40 {
        // The helpers read the scene as it is before the walk; a block
        // is one record, so that every record can be a helper's.
        let (before, mut helped) = (handled(), handled());
        let head = crate::enginehook_cpu::rt_gather::core::head::head(&before, &t, &w, S);
        let blocks = records(&before, S) as usize;
        let board: Board<Looks> = Board::new(blocks, 2, || Looks {
            afar: true,
            ..Looks::default()
        });
        board.open(blocks);
        std::thread::scope(|scope| {
            for me in 0..2 {
                let (board, before, t, w, head) = (&board, &before, &t, &w, &head);
                scope.spawn(move || {
                    let elsewhere =
                        crate::enginehook_cpu::rt_gather::core::title::Elsewhere::new(t, 4);
                    if board.enter(me) {
                        board.help(|k, rows, hold| {
                            rows.clear();
                            look_block_while(
                                before,
                                &elsewhere,
                                w,
                                head,
                                S,
                                k as u32,
                                k as u32 + 1,
                                rows,
                                || hold.on(),
                            );
                        });
                        board.leave(me);
                    }
                });
            }
            if round % 2 == 1 {
                std::thread::yield_now();
            }
            let mut walk = Walk::begin(&mut helped, &w, S);
            let mut own = Looks::default();
            for k in 0..blocks {
                let (rows, _) = board.fetch(k, &mut own, |k, rows| {
                    rows.clear();
                    look_block(&before, &t, &w, &head, S, k as u32, k as u32 + 1, rows);
                });
                walk.block(&mut helped, &t, &w, S, rows, again);
            }
            board.close();
            Walk::end(&mut helped, &w, S);
        });
        assert_eq!(helped.said, plain.said, "round {round}");
    }
}
