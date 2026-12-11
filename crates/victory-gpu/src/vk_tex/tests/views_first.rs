//! vk-w16b (runs 2047/2048/2060: device lost reading a 4 MiB image-arena
//! block freed 5 s after its last image): the mips worker's re-point of a
//! handle's slots writes only views made before a gate the card has passed,
//! as residency swaps, alias-private moves, superseded-retire re-points and
//! adopts do (`vkdesc::prepare_views`). Through the fake card.

use super::*;

/// A handle (bit 62 set), as the mips layer makes them.
const HANDLE: u64 = (1 << 62) | (1 << 24) | 7;

/// The views a show's re-point writes are made by `views_first`, for the
/// handle's key and the image to show, once: a second ask for the same image
/// finds them made (0), so no second gate is read for it.
#[test]
fn mips_views_first_makes_the_views_of_the_image_to_show_once() {
    let (t, card) = setup();
    card.prepare_makes.store(3, Relaxed);
    let a = make(&t, 1);
    let img = a.texture();
    let made = crate::vk_tex::mips::views_first(&*card, HANDLE, &img);
    assert_eq!(made, 3, "the views the re-point will write");
    assert_eq!(
        crate::vk_tex::mips::views_first(&*card, HANDLE, &img),
        0,
        "made already: no view is made by the re-point"
    );
    let asked: Vec<u64> = card.prepares.lock().unwrap().iter().map(|p| p.0).collect();
    assert_eq!(asked, vec![img.image.as_raw(); 2]);
}

/// `gate_wait` reads `submitted()` after the views were made and returns
/// only once the card has reached it: every list that was in flight when
/// the views took their texture-header indices is done, so none of them can
/// read a slot the re-point is about to give one of those indices. Fails on
/// the code before (the worker re-pointed as soon as the item's copy was
/// reached, whatever lists were in flight).
#[test]
fn mips_gate_wait_holds_the_show_until_lists_in_flight_are_done() {
    let (_t, card) = setup();
    // Lists submitted up to e(9); the card has run up to e(3).
    card.set_epoch(9);
    *card.reached_to.lock().unwrap() = e(3);
    let waits0 = crate::vk_tex::mips::MIPS_GATE_WAITS.load(Relaxed);
    let late0 = crate::vk_tex::mips::MIPS_LATE_VIEWS.load(Relaxed);
    let done = Arc::new(AtomicBool::new(false));
    let releaser = {
        let (card, done) = (card.clone(), done.clone());
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(80));
            // Not yet: e(8) still leaves a list of the gate running.
            *card.reached_to.lock().unwrap() = e(8);
            std::thread::sleep(std::time::Duration::from_millis(80));
            done.store(true, Relaxed);
            *card.reached_to.lock().unwrap() = e(9);
        })
    };
    let t0 = std::time::Instant::now();
    crate::vk_tex::mips::gate_wait(&*card, &[HANDLE], 2);
    assert!(
        done.load(Relaxed),
        "returned before the card reached the gate ({:?})",
        t0.elapsed()
    );
    releaser.join().unwrap();
    assert!(crate::vk_tex::mips::MIPS_GATE_WAITS.load(Relaxed) > waits0);
    assert!(crate::vk_tex::mips::MIPS_LATE_VIEWS.load(Relaxed) >= late0 + 2);
}

/// With the gate reached at once (nothing in flight), `gate_wait` does not
/// stall the worker.
#[test]
fn mips_gate_wait_returns_at_once_when_nothing_is_in_flight() {
    let (_t, card) = setup();
    card.set_epoch(4);
    *card.reached_to.lock().unwrap() = e(4);
    let t0 = std::time::Instant::now();
    crate::vk_tex::mips::gate_wait(&*card, &[HANDLE], 1);
    assert!(t0.elapsed() < std::time::Duration::from_secs(1));
}
