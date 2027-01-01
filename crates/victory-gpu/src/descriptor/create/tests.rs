//! Views made the quick way name what the long way names.

use super::*;

/// A small xorshift: the same cases every run.
struct Rand(u64);

impl Rand {
    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        all[(self.0 % all.len() as u64) as usize]
    }
}

/// A placed view as a title may describe it: now and then of a texture, with
/// other bytes where a description leaves words open.
fn placed(r: &mut Rand) -> (bool, [u32; 14], [u32; 16]) {
    let junk = [0, 7, 0xdead_beef];
    let mut res = [0u32; 14];
    (res[0], res[1], res[13]) = (r.of(&[1, 1, 1, 3]), r.of(&junk), r.of(&junk));
    (res[2], res[4], res[5]) = (r.of(&[0, 0x1_0000]), r.of(&[64, 4096, 9000]), r.of(&[0, 1]));
    (res[6], res[7], res[9]) = (1, 0x1_0001, r.of(&[0, 1]));
    (res[11], res[12]) = (r.of(&[0, 1]), r.of(&[0, 4, 1 << 30]));
    let mut view = [0u32; 16];
    for w in &mut view {
        *w = r.of(&[0, 1, 5]);
    }
    (view[1], view[3], view[9]) = (r.of(&[1, 1, 1, 4]), r.of(&junk), r.of(&junk));
    (view[10], view[11]) = (r.of(&[0, 0x1000, 0x2_3400]), r.of(&[0, 1, 0xff]));
    let unordered = r.of(&[true, false]);
    if unordered {
        // No padding here: the high half of the first element, whose offset in
        // bytes must fit 64 bits.
        view[3] = r.of(&[0, 7]);
    }
    (unordered, res, view)
}

/// A buffer's quick record is the one of its whole shape, whoever numbered it
/// first, and the view it names is the title's with its open words zero.
#[test]
fn a_placed_buffers_quick_record_is_the_one_of_its_shape() {
    let slot = [0u32; 8];
    let at = slot.as_ptr() as u64;
    let mut r = Rand(0x5EED_0FB0);
    let mut quick = 0;
    for _ in 0..20_000 {
        let (unordered, res, view) = placed(&mut r);
        let taken = placed_buffer(at, unordered, &res, &view);
        assert_eq!(taken, res[0] == 1 && view[1] == 1);
        if !taken {
            continue;
        }
        quick += 1;
        let words = record_words(at);
        let (res, view) = (
            victory_decode::view::placed_resource_words(res, true),
            victory_decode::view::placed_view_words(view, unordered, true),
        );
        let whole = View::Placed(unordered, res, view);
        assert_eq!(view_of_words(words), Some(whole.clone()));
        assert_eq!([words[1], words[2]], words_for(whole));
    }
    assert!(quick > 5000, "{quick}");
}

/// Threads that meet the same new shapes at once give each one number.
#[test]
fn new_shapes_have_one_number_on_every_thread() {
    let one = |t: usize| {
        (0..3000)
            .map(|i| {
                let i = (i * [1, 7, 11, 13][t]) % 3000;
                let mut res = [0u32; 14];
                (res[0], res[4]) = (1, 0x77_0000 + i as u32);
                let mut view = [0u32; 16];
                (view[1], view[7], view[10]) = (1, 16, 0x1000);
                let slot = [0u32; 8];
                let at = slot.as_ptr() as u64;
                assert!(placed_buffer(at, false, &res, &view));
                (i, record_words(at))
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let all: Vec<_> = std::thread::scope(|s| {
        let all: Vec<_> = (0..4).map(|t| s.spawn(move || one(t))).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(all.iter().all(|a| a == &all[0]));
    let distinct: std::collections::BTreeSet<_> = all[0].values().collect();
    assert_eq!(distinct.len(), 3000);
}

/// The table builder's own view, made by its length, is the one that the
/// device's method makes of its descriptions, whatever they leave unwritten.
#[cfg(windows)]
#[test]
fn a_fixed_view_is_the_one_of_its_descriptions() {
    let srv = FixedSrv::new(0x4d);
    let slots = [[0x5555_5555u32; 8]; 2];
    let at = |i: usize| slots[i].as_ptr() as u64;
    let mut r = Rand(0x5EED_F1ED);
    let mut direct = 0;
    for i in 0..20_000u64 {
        let size = r.of(&[0u16, 1, 2, 3, 16, 100, 128, 128, 4097, 0xfff0, 0xffff]);
        // (From 1 TiB on, a view is an entry of the view table.)
        let high = r.of(&[0u64, 0x12 << 32, 0xff << 32, 0x100 << 32]);
        let address = high | (i % 64) << 8;
        let (mut resource, mut view) = srv.describe(address, size);
        let junk = r.of(&[0, 0xdead_beef]);
        (resource[1], resource[13], view[3], view[9]) = (junk, junk, junk, junk);
        create_placed_srv(std::ptr::null(), &resource, &view, at(0));
        // SAFETY: a slot of our own.
        let made = unsafe { srv.make(at(1), address, size) };
        assert_eq!(
            record_words(at(1)),
            record_words(at(0)),
            "{size} at {address:#x}"
        );
        if let Some(words) = made {
            assert_eq!(words, record_words(at(1)));
            direct += 1;
        }
        // The rest of a descriptor stays as it was.
        // SAFETY: as above.
        let slot = unsafe { (at(1) as *const [u32; 8]).read_volatile() };
        assert_eq!(slot[3..], [0x5555_5555; 5]);
    }
    assert!(direct > 10_000, "{direct}");
    assert!(FixedSrv::stands_for(
        create_placed_srv as *const () as usize
    ));
    assert!(!FixedSrv::stands_for(
        create_placed_uav as *const () as usize
    ));
}

#[cfg(windows)]
#[test]
fn cbv_quick_write_matches_create_cbv() {
    let cases = [
        (0x1000_0000u64, 0x10u32, true),
        (0x1_0000_0100u64, 0x100u32, true),
        (0x7fff_ffff_0000u64, 0x4000u32, true), // 16 KiB aligned to 256
        (0x1000_0000u64, 0x4010u32, false),     // >= 16 KiB and not multiple of 256
        (1u64 << 47, 0x10u32, false),           // address past 47 bits
    ];
    for (addr, size, expect_fast) in cases {
        let desc: [u32; 4] = [addr as u32, (addr >> 32) as u32, size, 0];
        let mut slot_fast = [0xaaaa_aaaau32; 8];
        let mut slot_ref = [0xaaaa_aaaau32; 8];
        let fast = unsafe { cbv_quick_write(slot_fast.as_mut_ptr() as u64, addr, size) };
        assert_eq!(fast, expect_fast, "addr={addr:#x} size={size:#x}");
        if fast {
            create_cbv(std::ptr::null_mut(), &desc, slot_ref.as_mut_ptr() as u64);
            assert_eq!(slot_fast, slot_ref, "addr={addr:#x} size={size:#x}");
        }
    }
    assert!(!unsafe { cbv_quick_write(0, 0x1000, 0x10) });
}
