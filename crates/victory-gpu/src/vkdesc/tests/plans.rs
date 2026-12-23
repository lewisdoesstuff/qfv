//! What a view record asks of the heap, and the address cache behind it.

use super::*;

// P3, vk-lead 12-02: each kind of record the title writes asks the heap
// for the right descriptor: structured and raw buffers are storage
// buffers, typed ones texel buffers (writable for a UAV), a bad format is
// a null of the texel kind, textures wait for P2.
#[test]
fn vk_cpu_plan_by_view_kind() {
    let none = |_: usize| None;
    let at = 0x2_0000_0000u64;
    assert_eq!(
        plan(&View::Constant(at, 256), none),
        Plan::Cbv {
            address: at,
            size: 256
        }
    );
    // Structured: stride 16, from element 4.
    let v = View::Placed(
        false,
        buffer_resource(0x1000),
        srv_words(4, 64, 16, 0, 0, at),
    );
    assert_eq!(
        plan(&v, none),
        Plan::Buffer {
            address: at + 64,
            len: 1024,
            shape: Shape::Storage,
            writable: false,
            stride: 16
        }
    );
    // Raw unordered: 4 bytes an element.
    let v = View::Placed(
        true,
        buffer_resource(0x1000),
        uav_words(8, 100, 0, 1, 0, at),
    );
    assert_eq!(
        plan(&v, none),
        Plan::Buffer {
            address: at + 32,
            len: 400,
            shape: Shape::Storage,
            writable: true,
            stride: 1
        }
    );
    // Typed: R32_FLOAT (41), shader and unordered.
    let v = View::Placed(
        false,
        buffer_resource(0x1000),
        srv_words(0, 64, 0, 0, 41, at),
    );
    // r1u (run 1142): by default a typed view is written as storage, the way
    // translated shaders read it (raw); texel with VICTORY_VK_TYPED_AS_RAW=0.
    let View::Placed(_, _, d) = &v else {
        unreachable!()
    };
    let words: &[u32; 10] = d[..10].try_into().unwrap();
    let base = u64::from(d[10]) | u64::from(d[11]) << 32;
    let Plan::Buffer { shape, len, .. } = buffer_plan_as(base, words, false, false) else {
        panic!("a typed buffer view is a buffer");
    };
    assert_eq!((shape, len), (Shape::Texel(Format::R32_SFLOAT), 256));
    let Plan::Buffer { shape, len, .. } = buffer_plan_as(base, words, false, true) else {
        panic!("a typed buffer view is a buffer");
    };
    assert_eq!((shape, len), (Shape::Storage, 256));
    let v = View::Placed(
        true,
        buffer_resource(0x1000),
        uav_words(0, 64, 0, 0, 41, at),
    );
    let View::Placed(_, _, d) = &v else {
        unreachable!()
    };
    let words: &[u32; 10] = d[..10].try_into().unwrap();
    assert!(matches!(
        buffer_plan_as(base, words, true, false),
        Plan::Buffer {
            shape: Shape::Texel(_),
            writable: true,
            ..
        }
    ));
    assert!(matches!(
        buffer_plan_as(base, words, true, true),
        Plan::Buffer {
            shape: Shape::Storage,
            writable: true,
            ..
        }
    ));
    // No format, no stride, not raw: nothing to read it as. A depth
    // format is no texel format either.
    let v = View::Placed(
        false,
        buffer_resource(0x1000),
        srv_words(0, 64, 0, 0, 0, at),
    );
    assert_eq!(plan(&v, none), Plan::Null(NullKind::Storage));
    let v = View::Placed(
        false,
        buffer_resource(0x1000),
        srv_words(0, 64, 0, 0, 40, at),
    );
    assert_eq!(plan(&v, none), Plan::Null(NullKind::UniformTexel));
    // Textures, placed and by object; a null resource is a null.
    let tex = View::Placed(true, texture_resource(), uav_words(0, 1, 0, 0, 28, at));
    assert_eq!(plan(&tex, none), Plan::Texture { unordered: true });
    let mut d = [0u32; 10];
    d[0] = 28;
    d[1] = 4;
    assert_eq!(
        plan(&View::Shader(0x1000, Some(d)), none),
        Plan::Texture { unordered: false }
    );
    assert_eq!(
        plan(&View::Shader(0, Some(d)), none),
        Plan::Null(NullKind::SampledImage)
    );
    // A resource object that is a buffer gives the view's base.
    let mut d = [0u32; 10];
    d[1] = 1;
    d[6] = 8;
    d[7] = 4;
    let base = |r: usize| (r == 0x1000).then_some(at);
    assert_eq!(
        plan(&View::Shader(0x1000, Some(d)), base),
        Plan::Buffer {
            address: at,
            len: 32,
            shape: Shape::Storage,
            writable: false,
            stride: 4
        }
    );
    assert_eq!(plan(&View::Sampler([0; 13]), none), Plan::Sampler);
    assert_eq!(plan(&View::ConsoleSampler([0; 27]), none), Plan::Sampler);
}

// Run 1648 (XLAT-2 on, device lost on an invalid card read): the
// address cache must follow the table, not the allocation it sits in.
// A table whose mapping changed in the same allocation (as a freed
// snapshot's memory coming back as a newer one) never answers from
// what the older one cached.
#[test]
fn vk_cpu_addr_cache_follows_the_table_not_its_allocation() {
    use victory_mem::{ArenaId, Class, Home, Kind, Range, RangeTable};
    use victory_vk::addr::{AddrTable, ArenaVk};
    let title = 0x5_0000_0000u64;
    let ranges = |arena: Option<u32>| {
        let mut r = RangeTable::default();
        if let Some(id) = arena {
            r.insert(
                Range::new(title, 0x10_0000),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(id),
                    offset: 0,
                },
            )
            .unwrap();
        }
        std::sync::Arc::new(r)
    };
    let obj = |n: u64| ArenaVk {
        buffer: vk::Buffer::from_raw(n),
        address: n << 32,
        size: 0x10_0000,
    };
    let mut t = AddrTable::new(ranges(Some(1)));
    t.add_arena(ArenaId(1), obj(1));
    t.add_arena(ArenaId(2), obj(2));
    let mut snap = std::sync::Arc::new(t);
    let at = std::sync::Arc::as_ptr(&snap);
    let first = resolve_cached(&snap, title + 0x100, 0x40);
    assert_eq!(first, Some((1 << 32 | 0x100, Class::Section)));
    // Cached: the same answer again.
    assert_eq!(
        resolve_cached(&snap, title + 0x200, 0x40).unwrap().0,
        1 << 32 | 0x200
    );
    // The home moves to arena 2 and arena 1 goes, in the same allocation.
    let t = std::sync::Arc::get_mut(&mut snap).unwrap();
    t.set_ranges(ranges(Some(2)));
    t.remove_arena(ArenaId(1)).unwrap();
    assert_eq!(std::sync::Arc::as_ptr(&snap), at, "same allocation");
    assert_eq!(
        resolve_cached(&snap, title + 0x100, 0x40),
        Some((2 << 32 | 0x100, Class::Section)),
        "never arena 1's address from the older table's entry"
    );
    // Unmapped (same allocation again): no translation at all.
    std::sync::Arc::get_mut(&mut snap)
        .unwrap()
        .set_ranges(ranges(None));
    assert_eq!(resolve_cached(&snap, title + 0x100, 0x40), None);
    // An arena's object replaced in place: the new object's address.
    let t = std::sync::Arc::get_mut(&mut snap).unwrap();
    t.set_ranges(ranges(Some(2)));
    assert_eq!(resolve_cached(&snap, title, 4).unwrap().0, 2 << 32);
    std::sync::Arc::get_mut(&mut snap)
        .unwrap()
        .add_arena(ArenaId(2), obj(3));
    assert_eq!(resolve_cached(&snap, title, 4).unwrap().0, 3 << 32);
}

// P3, vk-lead 12-02: a slot's kind is kept as one byte and comes back.
#[test]
fn vk_cpu_slot_kinds_round_trip() {
    assert_eq!(kind_from(0), None);
    for k in [
        NullKind::SampledImage,
        NullKind::StorageImage,
        NullKind::UniformTexel,
        NullKind::StorageTexel,
        NullKind::Uniform,
        NullKind::Storage,
    ] {
        assert_eq!(kind_from(code(k)), Some(k));
    }
    assert!(is_buffer_view(NullKind::Storage) && !is_buffer_view(NullKind::Uniform));
}
