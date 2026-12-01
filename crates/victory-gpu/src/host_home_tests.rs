//! `crate::home_consts` (H1, `VICTORY_HOME_CONSTANTS`): the title's copies
//! into class C done on the card, and class C constants read in place, on
//! the software adapter only (`VICTORY_D3D12_WARP=1`, diagnostics builds;
//! the arena is a class C one of the test's, `vram_home::place_for_tests`).

use super::*;
use crate::home_consts::{C_CARD_FILL, C_FILL_ASKED, C_FILL_OVER, C_STEP_OVER, COUNTS};

/// The host on the software adapter with a class C arena of `len` bytes, or
/// nothing (the test then does nothing).
fn warp_arena(len: usize) -> Option<(&'static Host, usize)> {
    let host = host()?;
    // SAFETY: a plain query.
    let software = host
        .adapter
        .as_ref()
        .and_then(|a| unsafe { a.GetDesc1() }.ok())
        .is_some_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
    if !software || !crate::vram_home::on() {
        crate::test_child::run_in_child(
            "home_consts",
            &["home_consts_tests::gpu_"],
            &[("VICTORY_D3D12_WARP", "1")],
            "not the software adapter, or no home memory",
        );
        return None;
    }
    let at = crate::vram_home::place_for_tests(len)?;
    Some((host, at))
}

fn put(at: usize, bytes: &[u8]) {
    // SAFETY: inside the test's arena, mapped for good.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
}

fn get(at: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    crate::vram_home::copy_from(
        out.as_mut_ptr(),
        at as *const u8,
        len,
        crate::vram_home::Site::Other,
    );
    out
}

/// Two recordings of one submission each copy their own constants into
/// the same class C block and read the block (a copy out of it, on the
/// card, where a draw would read it): each reads its own, as the console's
/// queue would have it. On the CPU the second's copy would have run before
/// the first list's read.
#[test]
#[cfg_attr(
    not(feature = "diagnostics"),
    ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
)]
fn gpu_two_lists_copying_into_one_block_each_read_their_own() {
    let Some((host, at)) = warp_arena(4 << 20) else {
        return;
    };
    const N: usize = 256;
    let (one, two, block, read_one, read_two) =
        (at, at + 0x1000, at + 0x10000, at + 0x20000, at + 0x30000);
    put(one, &[0x11; N]);
    put(two, &[0x22; N]);
    put(block, &[0x55; N]);
    let a = host.new_list().expect("a host list");
    let b = host.new_list().expect("a host list");
    a.set_home_constants(true);
    b.set_home_constants(true);
    assert!(crate::home_consts::copy(&a, block, one, N));
    assert!(crate::home_consts::copy(&a, read_one, block, N));
    assert!(crate::home_consts::copy(&b, block, two, N));
    assert!(crate::home_consts::copy(&b, read_two, block, N));
    // The destinations go with the submission as the flights' writes.
    assert_eq!(
        flight_back_ranges(&[&a]),
        vec![(block, block + N), (read_one, read_one + N)]
    );
    a.close();
    b.close();
    host.execute(&[&a, &b]);
    settle_now(WHY_SYNC);
    assert_eq!(
        get(read_one, N),
        vec![0x11; N],
        "the first list read the second's"
    );
    assert_eq!(
        get(read_two, N),
        vec![0x22; N],
        "the second list read the first's"
    );
    assert_eq!(
        get(block, N),
        vec![0x22; N],
        "the block holds the last copy"
    );
    drop((a, b));
}

/// Refused, left to the CPU as before: the recording does not take the
/// switch, the destination is not class C, the source is not home memory.
#[test]
#[cfg_attr(
    not(feature = "diagnostics"),
    ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
)]
fn gpu_copies_the_card_cannot_do_are_left_to_the_cpu() {
    let Some((host, at)) = warp_arena(2 << 20) else {
        return;
    };
    let plain = vec![7u8; 64];
    let off = host.new_list().expect("a host list");
    off.set_home_constants(false);
    assert!(!crate::home_consts::copy(&off, at, at + 4096, 64));
    let on = host.new_list().expect("a host list");
    on.set_home_constants(true);
    assert!(!crate::home_consts::copy(
        &on,
        plain.as_ptr() as usize,
        at,
        64
    ));
    assert!(!crate::home_consts::copy(
        &on,
        at,
        plain.as_ptr() as usize,
        64
    ));
    assert!(on.deferred().home_card_copies.is_empty());
    assert!(off.deferred().home_card_copies.is_empty());
    assert!(flight_back_ranges(&[&on, &off]).is_empty());
}

/// A constant buffer in class C is read in place (no fill) only by a
/// recording that takes the switch; and what is still asked as a fill over
/// bytes the recording copied on the card, or as a CPU step of the
/// submission over them, is counted.
#[test]
#[cfg_attr(
    not(feature = "diagnostics"),
    ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
)]
fn gpu_class_c_constants_in_place_and_what_is_out_of_order_counted() {
    let Some((host, at)) = warp_arena(2 << 20) else {
        return;
    };
    if crate::cbv_in_place::mode() != 1 {
        return;
    }
    let buffer = at + 0x40000;
    crate::shadow::register(0x4843_0001, buffer as u64, 0x10000);
    let on = host.new_list().expect("a host list");
    on.set_home_constants(true);
    let (gpu, _) = crate::cbv_in_place::place(&on, (buffer + 256) as u64, 256)
        .expect("read in place with the switch");
    let shadow = crate::shadow::find((buffer + 256) as u64, 256).expect("its copy");
    assert_eq!(gpu, shadow.gpu((buffer + 256) as u64));
    let off = host.new_list().expect("a host list");
    off.set_home_constants(false);
    assert!(crate::cbv_in_place::place(&off, (buffer + 256) as u64, 256).is_none());

    // H1b: a view past its copy's end, still inside the arena, in place.
    assert!(
        crate::cbv_in_place::place(&on, (buffer + 0x10000 - 256) as u64, 512).is_some(),
        "past the copy's end, inside the arena"
    );

    let count = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let (asked, over, steps, carded) = (
        count(C_FILL_ASKED),
        count(C_FILL_OVER),
        count(C_STEP_OVER),
        count(C_CARD_FILL),
    );
    assert!(crate::home_consts::copy(&on, buffer, at, 512));
    on.fill_scratch((buffer + 128) as *const u8, 64)
        .expect("a fill");
    // H1b: done on the card; without GPU upload heaps it is left to the
    // CPU, and counted as out of order.
    let on_card = count(C_CARD_FILL) > carded;
    if !on_card {
        assert!(count(C_FILL_ASKED) > asked);
        assert!(
            count(C_FILL_OVER) > over,
            "a fill over bytes copied on the card"
        );
    }
    // A later recording of the submission reading them on the CPU.
    let later = host.new_list().expect("a host list");
    later
        .deferred()
        .copies
        .push(Step::Fill(0, buffer + 256, 16));
    // The later one's, and the recording's own if it was left to the CPU.
    let own = u64::from(!on_card);
    home_card_order(&[&on, &later]);
    assert_eq!(count(C_STEP_OVER) - steps, 1 + own, "CPU steps over them");
    // An earlier recording reads what was there before, as it should.
    let before = count(C_STEP_OVER);
    home_card_order(&[&later, &on]);
    assert_eq!(count(C_STEP_OVER) - before, own);
    drop(shadow);
    crate::shadow::unregister(0x4843_0001, buffer as u64);
}

/// H1b: two recordings of one submission each copy their constants into one
/// class C block on the card and fill from it (a constant buffer the card
/// cannot read in place): each fill, done on the card in the queue's order,
/// holds its own recording's constants.
#[test]
#[cfg_attr(
    not(feature = "diagnostics"),
    ignore = "the software adapter: VICTORY_D3D12_WARP=1, diagnostics builds"
)]
fn gpu_fills_over_card_copies_are_the_cards_in_order() {
    let Some((host, at)) = warp_arena(4 << 20) else {
        return;
    };
    const N: usize = 256;
    let (one, two, block) = (at, at + 0x1000, at + 0x10000);
    put(one, &[0x11; N]);
    put(two, &[0x22; N]);
    put(block, &[0x55; N]);
    let a = host.new_list().expect("a host list");
    let b = host.new_list().expect("a host list");
    a.set_home_constants(true);
    b.set_home_constants(true);
    assert!(crate::home_consts::copy(&a, block, one, N));
    let Some(ga) = crate::home_consts::fill(&a, block + 16, 64) else {
        eprintln!("home_consts tests: no GPU upload heaps; card fills not tried");
        return;
    };
    assert!(crate::home_consts::copy(&b, block, two, N));
    let gb = crate::home_consts::fill(&b, block + 16, 64).expect("a card fill");
    let mapped = |list: &HostList, gpu: u64| {
        let d = list.deferred();
        let c = d
            .card_scratch
            .iter()
            .find(|c| c.gpu <= gpu && gpu < c.gpu + crate::home_consts::CHUNK)
            .expect("its chunk");
        c.data + (gpu - c.gpu) as usize
    };
    let (pa, pb) = (mapped(&a, ga), mapped(&b, gb));
    a.close();
    b.close();
    host.execute(&[&a, &b]);
    settle_now(WHY_SYNC);
    assert_eq!(get(pa, 64), vec![0x11; 64], "the first list's fill");
    assert_eq!(get(pb, 64), vec![0x22; 64], "the second list's fill");
    drop((a, b));
}
