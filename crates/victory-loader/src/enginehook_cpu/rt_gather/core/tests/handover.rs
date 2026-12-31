use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Barrier};

use super::*;

/// A block's rows in these tests: the block's number and who looked.
type Rows = (usize, &'static str);

fn board(blocks: usize, helpers: usize) -> Board<Rows> {
    Board::new(blocks, helpers, || (usize::MAX, "nobody"))
}

/// The walk's thread fetches every block in order and gets each block's
/// own rows.
fn walk(board: &Board<Rows>, blocks: usize) -> Vec<(Rows, From)> {
    let mut own = (usize::MAX, "nobody");
    (0..blocks)
        .map(|k| {
            let (rows, from) = board.fetch(k, &mut own, |k, rows| *rows = (k, "walk"));
            (*rows, from)
        })
        .collect()
}

#[test]
fn a_helper_that_never_comes_leaves_the_walk_as_it_was() {
    let board = board(8, 2);
    board.open(5);
    let got = walk(&board, 5);
    assert_eq!(
        got,
        (0..5)
            .map(|k| ((k, "walk"), From::Board))
            .collect::<Vec<_>>()
    );
    assert_eq!(board.close(), Waited::default());
    // And no helper gets in between walks.
    assert!(!board.enter(0));
    assert_eq!(board.help(|_, _, _| panic!("nothing to take")), 0);
}

#[test]
fn blocks_a_helper_finished_first_are_the_helpers() {
    let board = board(8, 1);
    board.open(6);
    assert!(board.enter(0));
    assert_eq!(board.help(|k, rows, _| *rows = (k, "helper")), 6);
    board.leave(0);
    let got = walk(&board, 6);
    assert_eq!(
        got,
        (0..6)
            .map(|k| ((k, "helper"), From::Board))
            .collect::<Vec<_>>()
    );
    assert_eq!(board.close(), Waited::default());
}

#[test]
fn a_walk_has_no_more_blocks_than_the_board_has_room_for() {
    let board = board(3, 0);
    assert_eq!(board.room(), 3);
    board.open(10);
    assert_eq!(board.help(|k, rows, _| *rows = (k, "helper")), 3);
    board.close();
}

#[test]
fn for_a_slow_helper_the_walk_does_the_next_block_and_then_that_one_itself() {
    let board = Arc::new(board(4, 1));
    board.open(4);
    let (holding, release) = (Arc::new(Barrier::new(2)), Arc::new(AtomicBool::new(false)));
    let helper = {
        let (board, holding, release) = (board.clone(), holding.clone(), release.clone());
        std::thread::spawn(move || {
            assert!(board.enter(0));
            let done = board.help(|k, rows, _| {
                if k == 0 {
                    // Holds block 0 until the walk is over it.
                    holding.wait();
                    while !release.load(SeqCst) {
                        std::thread::yield_now();
                    }
                }
                *rows = (k, "helper");
            });
            board.leave(0);
            done
        })
    };
    holding.wait();
    let mut own = (usize::MAX, "nobody");
    let mut looked = Vec::new();
    let (rows, from) = board.fetch(0, &mut own, |k, rows| {
        looked.push(k);
        *rows = (k, "walk");
    });
    assert_eq!((*rows, from), ((0, "walk"), From::Own));
    assert_eq!(
        looked,
        [1, 0],
        "the next free block first, then the held one"
    );
    let (rows, from) = board.fetch(1, &mut own, |_, _| panic!("block 1 is ready"));
    assert_eq!((*rows, from), ((1, "walk"), From::Board));
    release.store(true, SeqCst);
    // The helper's late answer for block 0 is dropped; it goes on with
    // what is free.
    let rest: Vec<_> = (2..4)
        .map(|k| *board.fetch(k, &mut own, |k, rows| *rows = (k, "walk")).0)
        .collect();
    assert_eq!(rest.iter().map(|r| r.0).collect::<Vec<_>>(), [2, 3]);
    board.close();
    assert!(helper.join().unwrap() >= 1);
}

#[test]
fn the_close_waits_for_a_helper_that_is_inside() {
    let board = Arc::new(board(2, 1));
    board.open(2);
    let inside = Arc::new(Barrier::new(2));
    let left = Arc::new(AtomicBool::new(false));
    let helper = {
        let (board, inside, left) = (board.clone(), inside.clone(), left.clone());
        std::thread::spawn(move || {
            assert!(board.enter(0));
            inside.wait();
            std::thread::sleep(std::time::Duration::from_millis(20));
            left.store(true, SeqCst);
            board.leave(0);
        })
    };
    inside.wait();
    let mut lifts = Vec::new();
    let waited = board
        .close_within(std::time::Duration::MAX, |helper, up| {
            lifts.push((helper, up, left.load(SeqCst)))
        })
        .unwrap();
    assert!(
        left.load(SeqCst),
        "the close returned after the helper left"
    );
    assert_eq!(waited.sleeps, 1, "20 ms are not waited for by turning");
    assert_eq!(
        lifts,
        [(0, true, false), (0, false, true)],
        "lifted while it was inside, put back after"
    );
    helper.join().unwrap();
}

#[test]
fn a_helper_is_told_that_its_block_was_dropped() {
    let board = board(1, 1);
    board.open(1);
    assert!(board.enter(0));
    let mut said = Vec::new();
    board.help(|k, rows, hold| {
        said.push(hold.on());
        // The walk's thread comes for the block: none is free, so it
        // looks itself.
        let mut own = (usize::MAX, "nobody");
        assert_eq!(
            board.fetch(k, &mut own, |k, rows| *rows = (k, "walk")),
            (&(0, "walk"), From::Own)
        );
        said.push(hold.on());
        *rows = (k, "too late");
    });
    assert_eq!(said, [true, false]);
    board.leave(0);
    assert_eq!(board.close(), Waited::default());
}

#[test]
fn walks_that_sleep_for_their_helper_one_after_the_other_all_end() {
    // The helper holds every walk a little longer than the close turns:
    // the sleep, the wake and the next walk's sleep follow each other.
    let board = Arc::new(board(1, 1));
    let over = Arc::new(AtomicBool::new(false));
    let helper = {
        let (board, over) = (board.clone(), over.clone());
        std::thread::spawn(move || {
            while !over.load(SeqCst) {
                if board.enter(0) {
                    std::thread::sleep(TURNING * 3);
                    board.leave(0);
                }
                std::hint::spin_loop();
            }
        })
    };
    let mut slept = 0;
    for _ in 0..100 {
        board.open(1);
        while board.seats[0].state.load(SeqCst) == OUT {
            std::hint::spin_loop();
        }
        slept += board
            .close_within(std::time::Duration::from_secs(20), |_, _| {})
            .expect("the helper leaves")
            .sleeps;
    }
    over.store(true, SeqCst);
    helper.join().unwrap();
    assert!(slept > 50, "{slept}");
}

#[test]
fn in_every_order_each_block_comes_once_and_whole() {
    const BLOCKS: usize = 48;
    for helpers in 0..4usize {
        let board = Arc::new(Board::<Rows>::new(BLOCKS, helpers, || {
            (usize::MAX, "nobody")
        }));
        let walks = Arc::new(AtomicUsize::new(0));
        let over = Arc::new(AtomicBool::new(false));
        let threads: Vec<_> = (0..helpers)
            .map(|h| {
                let (board, over) = (board.clone(), over.clone());
                std::thread::spawn(move || {
                    while !over.load(SeqCst) {
                        if board.enter(h) {
                            board.help(|k, rows, _| {
                                // Some blocks are slow, by helper and number.
                                if (k + h) % 7 == 0 {
                                    std::thread::yield_now();
                                }
                                *rows = (k, "helper");
                            });
                            board.leave(h);
                        } else {
                            std::thread::yield_now();
                        }
                    }
                })
            })
            .collect();
        for round in 0..300usize {
            let blocks = 1 + round % BLOCKS;
            board.open(blocks);
            let mut own = (usize::MAX, "nobody");
            for k in 0..blocks {
                let (rows, _) = board.fetch(k, &mut own, |k, rows| {
                    if k % 5 == round % 5 {
                        std::thread::yield_now();
                    }
                    *rows = (k, "walk");
                });
                assert_eq!(rows.0, k, "helpers {helpers}, round {round}");
            }
            board.close();
            walks.fetch_add(1, SeqCst);
        }
        over.store(true, SeqCst);
        threads.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(walks.load(SeqCst), 300);
    }
}

#[test]
fn a_helper_that_never_leaves_is_named_by_the_close() {
    let board = board(2, 2);
    board.open(2);
    assert!(board.enter(1));
    let stuck = board.close_within(std::time::Duration::from_millis(20), |_, _| {});
    assert!(
        matches!(stuck, Err((1, waited)) if waited.sleeps == 1),
        "{stuck:?}"
    );
    board.leave(1);
    assert_eq!(
        board.close_within(std::time::Duration::from_millis(20), |_, _| {}),
        Ok(Waited::default())
    );
}
