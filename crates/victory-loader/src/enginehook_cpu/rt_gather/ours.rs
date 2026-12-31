//! Our walk in the title's place: a block of records is looked at (by this
//! thread or by the helper) and at once committed here, in the title's order.

use std::cell::RefCell;

use super::core::commit::Walk;
use super::core::head::head;
use super::core::mem::Process;
use super::core::walk::{Looks, end, look, look_block, records};
use super::hand::Hand;
use super::helpers::Help;
use super::{Asked, BLOCK, PLACES, Places, helpers};

thread_local! {
    /// This thread's looks, kept between walks.
    static LOOKS: RefCell<Looks> = RefCell::new(Looks::default());
}

/// In place of the title's walk of the scene at `scene`. The title's walk
/// returns nothing.
pub(super) extern "system" fn walk(scene: usize, _: usize, _: usize, _: usize) -> usize {
    let Some(places) = PLACES.get() else {
        tracing::error!(
            scene = format_args!("{scene:#x}"),
            "enginehook_cpu rt_gather: walk called before install"
        );
        return 0;
    };
    run(places, scene, helpers::taken());
    0
}

fn run(places: &'static Places, scene: usize, help: Help) {
    // SAFETY: the walk reads and writes what the title's walk does, on the
    // thread that was about to run it.
    let (m, mut hand) = unsafe { (Process::new(), Hand::new(places)) };
    let s = scene as u64;
    LOOKS.with_borrow_mut(|looks| {
        let (world, asked) = (places.world(&m), Asked(places));
        let seen = head(&m, &asked, &world, s);
        let again = |hand: &Hand, record: u64, fresh: &mut Looks| {
            look(hand, &asked, &world, &seen, s, record, fresh)
        };
        let size = records(&m, s);
        // With a helper the walk's end is found first, and only the blocks
        // before it are handed out.
        let last = if help == Help::Nothing {
            size
        } else {
            end(&m, s, size)
        };
        let mut helper = helpers::open(places, s, world, seen, last, help);
        let mut walk = Walk::begin(&mut hand, &world, s);
        let mut from = 0;
        loop {
            let (k, to) = ((from / BLOCK) as usize, last.min(from + BLOCK));
            let (rows, on): (&Looks, bool) = match &mut helper {
                Some(helper) => {
                    let rows = helper.fetch(k, looks, |k, rows| {
                        rows.clear();
                        let from = k as u32 * BLOCK;
                        look_block(
                            &m,
                            &asked,
                            &world,
                            &seen,
                            s,
                            from,
                            last.min(from + BLOCK),
                            rows,
                        );
                    });
                    (rows, true)
                }
                None => {
                    looks.clear();
                    let on = look_block(&m, &asked, &world, &seen, s, from, to, looks);
                    (&*looks, on)
                }
            };
            walk.block(&mut hand, &asked, &world, s, rows, again);
            if !on || to >= last {
                break;
            }
            from = to;
        }
        if let Some(helper) = helper {
            helper.close(walk.late);
        }
        Walk::end(&mut hand, &world, s);
    });
}
