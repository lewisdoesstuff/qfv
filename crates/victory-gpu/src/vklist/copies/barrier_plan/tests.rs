//! The barrier rules without a card: each rule by example, then random calls
//! against the rules written out one at a time.

use std::cell::Cell;

use super::*;

const ALL: Readers = Readers {
    on: true,
    common: true,
};
const NONE: Readers = Readers {
    on: false,
    common: false,
};

/// Resources at multiples of 0x1000; the odd thousands are buffers.
fn is_buffer(r: u64) -> bool {
    r / 0x1000 % 2 == 1
}
const TEX: u64 = 0x2000;
const TEX2: u64 = 0x4000;
const BUF: u64 = 0x3000;

fn transition(resource: u64, before: u32, after: u32, flags: u32) -> TitleBarrier {
    TitleBarrier {
        kind: 0,
        flags,
        first: resource,
        second: 0xffff_ffff | u64::from(before) << 32,
        last: u64::from(after),
    }
}

fn aliasing(before: u64, after: u64) -> TitleBarrier {
    TitleBarrier {
        kind: 1,
        flags: 0,
        first: before,
        second: after,
        last: 0,
    }
}

fn unordered(resource: u64) -> TitleBarrier {
    TitleBarrier {
        kind: 2,
        flags: 0,
        first: resource,
        second: 0,
        last: 0,
    }
}

fn legacy(list: &[TitleBarrier], readers: Readers) -> BarrierPlan {
    BarrierPlan::legacy(list.iter().copied(), readers, is_buffer)
}

const RENDER_TARGET: u32 = 0x4;
const UNORDERED_ACCESS: u32 = 0x8;
const PIXEL_READ: u32 = 0x80;
const COPY_SOURCE: u32 = 0x800;

#[test]
fn a_texture_handed_to_a_write_is_read_before_and_written_after() {
    let p = legacy(&[transition(TEX, PIXEL_READ, RENDER_TARGET, 0)], ALL);
    assert_eq!(p.list.len(), 1);
    assert_eq!(p.reads.as_slice(), [TEX as usize]);
    assert_eq!(p.writes.as_slice(), [(TEX as usize, true)]);
    assert!(p.discards.is_empty());
    assert!(p.textures_only && !p.buffers);
}

#[test]
fn a_write_state_before_is_not_a_read_and_common_only_when_asked() {
    for (before, readers, reads) in [
        (RENDER_TARGET, ALL, 0),
        (UNORDERED_ACCESS | PIXEL_READ, ALL, 0),
        (0, ALL, 1),
        (
            0,
            Readers {
                on: true,
                common: false,
            },
            0,
        ),
        (PIXEL_READ, NONE, 0),
        (COPY_SOURCE, ALL, 1),
    ] {
        let p = legacy(&[transition(TEX, before, PIXEL_READ, 0)], readers);
        assert_eq!(p.reads.len(), reads, "before {before:#x}");
        assert!(p.writes.is_empty());
    }
}

/// The first half of a split barrier does nothing; the second transitions.
#[test]
fn the_first_half_of_a_split_barrier_records_nothing() {
    let begin = legacy(&[transition(TEX, PIXEL_READ, RENDER_TARGET, 1)], ALL);
    assert!(begin.list.is_empty() && begin.reads.is_empty() && begin.writes.is_empty());
    let end = legacy(&[transition(TEX, PIXEL_READ, RENDER_TARGET, 2)], ALL);
    assert_eq!(end.list.len(), 1);
    assert_eq!((end.reads.len(), end.writes.len()), (1, 1));
}

/// However many barriers name buffers, one unordered access barrier follows
/// them all, and value writes are flushed before the call.
#[test]
fn buffers_add_one_unordered_access_barrier_at_the_end() {
    let p = legacy(
        &[
            unordered(BUF),
            transition(TEX, PIXEL_READ, RENDER_TARGET, 0),
            transition(BUF, UNORDERED_ACCESS, PIXEL_READ, 0),
        ],
        NONE,
    );
    assert_eq!(p.list.len(), 4);
    assert_eq!(p.list[0], UAV);
    assert_eq!(p.list[3], UAV);
    assert!(p.buffers && !p.textures_only);
    // A split barrier's first half on a buffer still orders its writes.
    let p = legacy(&[transition(BUF, UNORDERED_ACCESS, PIXEL_READ, 1)], NONE);
    assert_eq!(p.list.as_slice(), [UAV]);
}

#[test]
fn an_aliasing_barrier_discards_the_texture_that_comes() {
    let p = legacy(&[aliasing(TEX, TEX2), aliasing(TEX, 0)], ALL);
    assert_eq!(p.discards.as_slice(), [TEX2 as usize]);
    assert_eq!(p.list.len(), 2);
    assert!(!p.textures_only && p.reads.is_empty() && p.writes.is_empty());
}

/// A UAV barrier of no resource orders every write: it names no texture, so
/// buffer writes are flushed too.
#[test]
fn an_unordered_barrier_of_everything_names_nothing() {
    let p = legacy(&[unordered(0)], ALL);
    assert_eq!(p.list.as_slice(), [UAV]);
    assert!(!p.textures_only && !p.buffers && p.writes.is_empty());
}

#[test]
fn an_unknown_type_is_counted_and_records_nothing() {
    let odd = TitleBarrier {
        kind: 9,
        ..unordered(TEX)
    };
    let p = legacy(&[odd, unordered(TEX)], ALL);
    assert_eq!((p.unknown, p.list.len()), (1, 1));
    assert!(!p.textures_only);
}

#[test]
fn a_barrier_asks_once_what_it_names() {
    let asked = Cell::new(0);
    let list = [
        transition(TEX, 0, RENDER_TARGET, 0),
        unordered(BUF),
        unordered(0),
        aliasing(TEX, TEX2),
    ];
    BarrierPlan::legacy(list.into_iter(), ALL, |r| {
        asked.set(asked.get() + 1);
        is_buffer(r)
    });
    assert_eq!(asked.get(), 2);
}

/// Splitmix64: the tests' own source of random calls.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

/// Random calls of up to 40 barriers (past the list's 32 places): every part
/// of the plan is what its own rule says of the call.
#[test]
fn random_calls_follow_every_rule() {
    let mut rng = Rng(12);
    let states = [
        0u32, 0x1, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0xc0, 0x400, 0x800, 0x1000, 0x2000,
    ];
    let resources = [0u64, TEX, TEX2, BUF, 0x5000, 0x6000];
    let writes = |s: u32| s & (0x4 | 0x8 | 0x10 | 0x400 | 0x1000) != 0;
    for round in 0..4000 {
        let readers = Readers {
            on: rng.below(2) == 0,
            common: rng.below(2) == 0,
        };
        let call: Vec<TitleBarrier> = (0..rng.below(41))
            .map(|_| match rng.below(8) {
                0 => aliasing(rng.pick(&resources), rng.pick(&resources)),
                1 => unordered(rng.pick(&resources)),
                2 if round % 4 == 0 => TitleBarrier {
                    kind: 7,
                    ..unordered(rng.pick(&resources))
                },
                _ => transition(
                    rng.pick(&resources),
                    rng.pick(&states),
                    rng.pick(&states),
                    rng.pick(&[0, 0, 0, 1, 2]),
                ),
            })
            .collect();
        let p = legacy(&call, readers);

        let buffers = call.iter().any(|b| b.kind != 1 && is_buffer(b.first));
        let mut list: Vec<ConsoleBarrier> = call
            .iter()
            .filter_map(|b| console_barrier(b.decode()))
            .collect();
        list.extend(buffers.then_some(UAV));
        assert_eq!(p.list.as_slice(), list, "round {round}");
        assert_eq!(p.buffers, buffers, "round {round}");

        let whole = |b: &&TitleBarrier| b.kind == 0 && b.first != 0 && b.flags & 1 == 0;
        let before = |b: &TitleBarrier| (b.second >> 32) as u32;
        let reads: Vec<usize> = call
            .iter()
            .filter(whole)
            .filter(|b| readers.on && !writes(before(b)) && (before(b) != 0 || readers.common))
            .map(|b| b.first as usize)
            .collect();
        assert_eq!(p.reads.as_slice(), reads, "round {round}");

        let written: Vec<(usize, bool)> = call
            .iter()
            .filter(|b| (whole(b) && writes(b.last as u32)) || (b.kind == 2 && b.first != 0))
            .map(|b| (b.first as usize, b.kind == 0))
            .collect();
        assert_eq!(p.writes.as_slice(), written, "round {round}");

        let discards: Vec<usize> = call
            .iter()
            .filter(|b| b.kind == 1 && b.second != 0)
            .map(|b| b.second as usize)
            .collect();
        assert_eq!(p.discards.as_slice(), discards, "round {round}");

        let textures = call
            .iter()
            .all(|b| matches!(b.kind, 0 | 2) && b.first != 0 && !is_buffer(b.first));
        assert_eq!(p.textures_only, textures, "round {round}");
        let unknown = call.iter().filter(|b| b.kind == 7).count() as u64;
        assert_eq!(p.unknown, unknown, "round {round}");
        assert_eq!(p.coarse, 0);
    }
}

// ---- the enhanced groups ------------------------------------------------

fn texture(resource: usize, layouts: (i32, i32), access: (u32, u32), flags: u32) -> TextureBarrier {
    TextureBarrier {
        head: BarrierHead {
            sync_before: 0x11,
            sync_after: 0x22,
            access_before: access.0,
            access_after: access.1,
        },
        layout_before: layouts.0,
        layout_after: layouts.1,
        resource,
        range: [1, 2, 3, 4],
        planes: [0, 1],
        flags,
        _pad: 0,
    }
}

fn texture_group(list: &[TextureBarrier]) -> D3D12_BARRIER_GROUP {
    D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: list.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: list.as_ptr().cast(),
        },
    }
}

fn global_group(list: &[D3D12_GLOBAL_BARRIER]) -> D3D12_BARRIER_GROUP {
    D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: list.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: list.as_ptr(),
        },
    }
}

const SHADER_READ: i32 = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0;
const TARGET: i32 = D3D12_BARRIER_LAYOUT_RENDER_TARGET.0;

#[test]
fn a_texture_group_keeps_the_titles_sync_and_access() {
    let list = [texture(TEX as usize, (SHADER_READ, TARGET), (5, 6), 0)];
    let p = BarrierPlan::groups(&[texture_group(&list)], ALL, true);
    assert_eq!(
        p.list.as_slice(),
        [ConsoleBarrier::Global {
            sync_before: 0x11,
            sync_after: 0x22,
            access_before: 5,
            access_after: 6,
        }]
    );
    assert_eq!(p.reads.as_slice(), [TEX as usize]);
    assert_eq!(p.writes.as_slice(), [(TEX as usize, true)]);
    assert!(p.textures_only && p.discards.is_empty() && p.discard_ranges.is_empty());
}

/// A layout before that is undefined, or the discard flag, gives the contents
/// up; the subresources are kept only when asked for.
#[test]
fn an_enhanced_discard_names_its_texture_and_range() {
    let list = [
        texture(TEX as usize, (UNDEFINED, TARGET), (0, 0), 0),
        texture(TEX2 as usize, (TARGET, TARGET), (0, 0), 1),
        texture(0x6000, (SHADER_READ, SHADER_READ), (0, 0), 0),
        texture(0, (UNDEFINED, TARGET), (0, 0), 1),
    ];
    let p = BarrierPlan::groups(&[texture_group(&list)], NONE, true);
    assert_eq!(p.discards.as_slice(), [TEX as usize, TEX2 as usize]);
    assert_eq!(
        p.discard_ranges,
        [(TEX as usize, [1, 2, 3, 4]), (TEX2 as usize, [1, 2, 3, 4])]
    );
    assert_eq!(p.list.len(), 4);
    let p = BarrierPlan::groups(&[texture_group(&list)], NONE, false);
    assert_eq!(p.discards.len(), 2);
    assert!(p.discard_ranges.is_empty());
}

#[test]
fn a_write_access_hands_a_texture_over_whatever_its_layout() {
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    let none = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    let read = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    let common = D3D12_BARRIER_LAYOUT_COMMON.0;
    for (after, access, writes) in [
        (common, uav, true),
        (common, uav | read, true),
        (common, uav | none, false),
        (common, read, false),
        (TARGET, none, true),
        (SHADER_READ, read, false),
    ] {
        assert_eq!(
            enhanced_writes(after, access),
            writes,
            "{after} {access:#x}"
        );
    }
}

/// No layout is both one to read before and one that writes, and an undefined
/// one is neither.
#[test]
fn a_layout_reads_or_writes_never_both() {
    for layout in -1..64 {
        let reads = enhanced_reads_before(layout, true);
        assert!(!(reads && enhanced_writes(layout, 0)), "layout {layout}");
        assert!(
            reads || !enhanced_reads_before(layout, false),
            "layout {layout}"
        );
    }
    assert!(!enhanced_reads_before(UNDEFINED, true));
    assert!(!enhanced_writes(UNDEFINED, 0));
}

#[test]
fn a_group_that_cannot_be_read_waits_for_everything() {
    let mut unread = texture_group(&[]);
    unread.NumBarriers = 3;
    let odd = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE(9),
        ..global_group(&[D3D12_GLOBAL_BARRIER::default()])
    };
    // A slice of nothing still has an address; the title's null has none.
    unread.Anonymous.pTextureBarriers = std::ptr::null();
    let p = BarrierPlan::groups(&[unread, odd], ALL, true);
    assert_eq!(p.list.as_slice(), [COARSE, COARSE]);
    assert_eq!(p.coarse, 2);
    assert!(!p.textures_only);
}

/// An empty group says nothing at all, of any type.
#[test]
fn an_empty_group_changes_nothing() {
    let p = BarrierPlan::groups(&[global_group(&[])], ALL, true);
    assert!(p.list.is_empty() && p.textures_only && p.coarse == 0);
}

/// More barriers than the list has places for are all there, in order.
#[test]
fn a_long_call_loses_no_barrier() {
    for len in [31usize, 32, 33, 34, 100] {
        let list: Vec<D3D12_GLOBAL_BARRIER> = (0..len)
            .map(|i| D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(i as i32),
                ..Default::default()
            })
            .collect();
        let (a, b) = list.split_at(len / 2);
        let p = BarrierPlan::groups(&[global_group(a), global_group(b)], ALL, true);
        assert_eq!(p.list.len(), len);
        for (i, barrier) in p.list.iter().enumerate() {
            let ConsoleBarrier::Global { sync_before, .. } = barrier else {
                panic!("barrier {i} is {barrier:?}");
            };
            assert_eq!(*sync_before, i as u32);
        }
        assert!(!p.textures_only);
    }
}
