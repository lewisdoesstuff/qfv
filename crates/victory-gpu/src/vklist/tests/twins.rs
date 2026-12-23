//! Depth twins: when a copy back may wait, and how many a run of dispatches
//! makes.

use super::*;

// ---- Wave 17A ------------------------------------------------------------------------

#[test]
fn w17a_settle_keeps_a_twin_only_for_a_dispatch_writing_it_unread() {
    let same = |a: &u32, b: &u32| a == b;
    // Pending: shadow maps 1 and 2. The next dispatch writes 1 and reads
    // texture 7 through an SRV: 1 stays pending, 2 goes back.
    assert_eq!(
        twins_settle_plan(&[1, 2], &[1], Some(&[7][..]), same),
        vec![false, true]
    );
    // It also reads 1 through an SRV: 1 goes back first.
    assert_eq!(
        twins_settle_plan(&[1, 2], &[1, 2], Some(&[1][..]), same),
        vec![true, false]
    );
    // A dispatch that may read anything (no translation, heap-indexed
    // views): everything goes back.
    assert_eq!(
        twins_settle_plan(&[1, 2], &[1, 2], None, same),
        vec![true, true]
    );
    assert!(twins_settle_plan(&[], &[1], None, same).is_empty());
}

/// W40-4 `VICTORY_VK_TWIN_LAZY_BACK`: a dispatch that does not name a
/// pending twin's texture leaves it pending; one whose table SRVs name
/// it, or that reads the view heap by index, sends it back first; with
/// the switch off the Wave 17A rule (back before every dispatch not
/// writing it) is kept, reason by reason.
#[test]
fn w40_lazy_twin_back_waits_for_a_reader() {
    let same = |a: &u32, b: &u32| a == b;
    use Settle::{Heap, Srv, Stay, Unwritten};
    // Pending: 1 and 2. A dispatch writing nothing twinned, reading 7.
    assert_eq!(
        twins_settle_why(&[1, 2], &[], Some(&[7][..]), true, same),
        vec![Stay, Stay],
        "an unrelated dispatch leaves both pending"
    );
    assert_eq!(
        twins_settle_why(&[1, 2], &[], Some(&[7][..]), false, same),
        vec![Unwritten, Unwritten],
        "=0: both go back"
    );
    // Writing 1, reading 2 through an SRV: 2 goes back, 1 stays.
    assert_eq!(
        twins_settle_why(&[1, 2], &[1], Some(&[2][..]), true, same),
        vec![Stay, Srv]
    );
    // Reading 1 through an SRV while writing it: back first, either way.
    for lazy in [true, false] {
        assert_eq!(
            twins_settle_why(&[1], &[1], Some(&[1][..]), lazy, same),
            vec![Srv]
        );
    }
    // Heap-indexed (or untranslated): everything goes back.
    for lazy in [true, false] {
        assert_eq!(
            twins_settle_why(&[1, 2], &[1], None, lazy, same),
            vec![Heap, Heap]
        );
    }
    // `=0` is the Wave 17A plan exactly.
    for (pending, writes, reads) in [
        (&[1u32, 2][..], &[1u32][..], Some(&[7u32][..])),
        (&[1, 2], &[1, 2], Some(&[1][..])),
        (&[1, 2], &[], None),
        (&[3], &[3], Some(&[][..])),
    ] {
        let old = twins_settle_plan(pending, writes, reads, same);
        let why = twins_settle_why(pending, writes, reads, false, same);
        assert_eq!(old, why.iter().map(|&s| s != Stay).collect::<Vec<_>>());
    }
}

/// One recording of twin uses, as the list side runs them with the
/// switch on: per dispatch the copies into and back out of the twin of
/// texture 1 (one subresource), with `Draw` flushing everything.
#[derive(Clone, Copy)]
enum Call {
    /// A dispatch writing texture 1's twin; `true`: also reading 1 by SRV.
    Shadow(bool),
    /// A dispatch writing nothing twinned.
    Other,
    /// A depth draw into texture 1 (marks it stale, flushes).
    DepthDraw,
    Close,
}

/// (copies into the twin, copies back) for `calls` with the deferral, and
/// as before Wave 17A (a copy back after every shadow dispatch, a copy in
/// whenever stale).
fn w17a_simulate(calls: &[Call]) -> ((u32, u32), (u32, u32)) {
    let same = |a: &u32, b: &u32| a == b;
    let (mut stale, mut pending) = (true, false);
    let (mut into, mut back) = (0, 0);
    let (mut stale_old, mut into_old, mut back_old) = (true, 0, 0);
    for &c in calls {
        match c {
            Call::Shadow(reads) => {
                let reads_v: Vec<u32> = if reads { vec![1] } else { vec![9] };
                if pending
                    && twins_settle_plan(&[1u32], &[1], Some(reads_v.as_slice()), same)
                        == vec![true]
                {
                    back += 1;
                    pending = false;
                }
                if !pending && stale {
                    into += 1;
                    stale = false;
                }
                pending = true;
                if stale_old {
                    into_old += 1;
                    stale_old = false;
                }
                back_old += 1;
            }
            Call::Other => {
                if pending && twins_settle_plan(&[1u32], &[], Some(&[][..]), same) == vec![true] {
                    back += 1;
                    pending = false;
                }
            }
            Call::DepthDraw | Call::Close => {
                if pending {
                    back += 1;
                    pending = false;
                }
                if matches!(c, Call::DepthDraw) {
                    stale = true;
                    stale_old = true;
                }
            }
        }
    }
    ((into, back), (into_old, back_old))
}

#[test]
fn w17a_consecutive_shadow_dispatches_keep_the_twin_hot() {
    use Call::*;
    // Four tiled shadow dispatches in a row: one copy in, one back
    // (before: one in, four back).
    let (now, old) = w17a_simulate(&[
        Shadow(false),
        Shadow(false),
        Shadow(false),
        Shadow(false),
        Close,
    ]);
    assert_eq!(now, (1, 1));
    assert_eq!(old, (1, 4));
    // A depth draw between them: back before it, in again after it.
    let (now, old) = w17a_simulate(&[Shadow(false), DepthDraw, Shadow(false), Close]);
    assert_eq!(now, (2, 2));
    assert_eq!(old, (2, 2));
    // A dispatch that reads the depth texture through an SRV: the twin's
    // writes go back before it.
    let (now, _) = w17a_simulate(&[Shadow(false), Shadow(true), Close]);
    assert_eq!(now, (1, 2));
    // An unrelated dispatch in between: the twin's writes go back (it may
    // read the depth texture through a view not listed).
    let (now, _) = w17a_simulate(&[Shadow(false), Other, Shadow(false), Close]);
    assert_eq!(now, (1, 2));
}

#[test]
fn w17a_discard_covers_only_whole_textures() {
    // The all-subresources form.
    assert!(discard_covers([u32::MAX, 0, 0, 0], (1, 6)));
    // Subresource index 0 of a one-subresource texture.
    assert!(discard_covers([0, 0, 0, 0], (1, 1)));
    assert!(!discard_covers([0, 0, 0, 0], (1, 6)));
    // An explicit range over every mip and slice, or past them.
    assert!(discard_covers([0, 1, 0, 6], (1, 6)));
    assert!(discard_covers([0, u32::MAX, 0, u32::MAX], (1, 3)));
    // One face of a cube, or from slice 1.
    assert!(!discard_covers([0, 1, 2, 1], (1, 6)));
    assert!(!discard_covers([0, 1, 1, 5], (1, 6)));
}
