//! The larger rooms of a [`Recorder`](super::Recorder), kept by the thread from
//! one recording to the next (`VICTORY_VK_REC_ROOMS`, on; `=0`: made anew).
//!
//! A recorder was 18 KB, half of it the root arguments of twelve stages. Each
//! list's begin filled them on the stack, moved them into the recorder and the
//! recorder into its box; and it asked the heap for its short lists one by one. A
//! recording sets arguments of two or three stages. Here only the stages that the
//! last one touched are made new.
//!
//! Invariant: what [`take`] gives is as new: every stage at its default, every
//! list empty, no page named.

use std::cell::RefCell;
use std::ops::Index;
use std::sync::OnceLock;

use super::named::NamedPages;
use super::{ColorTarget, MAX_TARGETS, StageArgs, vk};

const STAGES: usize = 6;

/// Rooms a thread keeps: the lists that it records at a time.
const SPARES: usize = 4;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REC_ROOMS").map_or(true, |v| v.trim() != "0"))
}

/// The root arguments by bind point and stage. (Empty once given back.)
#[derive(Default)]
pub(super) struct ArgsTable {
    all: Vec<[StageArgs; STAGES]>,
    /// Per bind point, the stages that [`ArgsTable::stage`] gave out.
    touched: [u8; 2],
}

impl ArgsTable {
    fn new() -> ArgsTable {
        ArgsTable {
            all: vec![[StageArgs::default(); STAGES]; 2],
            touched: [0; 2],
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    /// The arguments of a stage, to be changed.
    #[inline]
    pub(super) fn stage(&mut self, b: usize, stage: usize) -> &mut StageArgs {
        self.touched[b] |= 1 << stage;
        &mut self.all[b][stage]
    }

    pub(super) fn renew(&mut self) {
        for (all, touched) in self.all.iter_mut().zip(&mut self.touched) {
            for s in (0..STAGES).filter(|s| *touched >> s & 1 != 0) {
                all[s] = StageArgs::default();
            }
            *touched = 0;
        }
    }
}

impl Index<usize> for ArgsTable {
    type Output = [StageArgs; STAGES];
    #[inline]
    fn index(&self, b: usize) -> &Self::Output {
        &self.all[b]
    }
}

/// What a recorder takes at its begin and gives back when it is dropped.
#[derive(Default)]
pub(super) struct Rooms {
    pub(super) args: ArgsTable,
    pub(super) named: NamedPages,
    /// Per bind point, `RvRec::shadow`.
    pub(super) shadows: [Vec<u8>; 2],
    pub(super) colors: Vec<ColorTarget>,
    pub(super) viewports: Vec<vk::Viewport>,
    pub(super) scissors: Vec<vk::Rect2D>,
}

impl Rooms {
    /// (Not the default, which is what is left of rooms given back.)
    fn made() -> Rooms {
        Rooms {
            args: ArgsTable::new(),
            named: NamedPages::new(),
            shadows: Default::default(),
            colors: Vec::with_capacity(MAX_TARGETS),
            viewports: Vec::with_capacity(16),
            scissors: Vec::with_capacity(16),
        }
    }

    fn renew(&mut self) {
        self.args.renew();
        self.named.renew();
        for s in &mut self.shadows {
            // (`resize` makes its bytes 0 again.)
            s.clear();
        }
        self.colors.clear();
        self.viewports.clear();
        self.scissors.clear();
    }
}

std::thread_local! {
    static SPARE: RefCell<Vec<Rooms>> = const { RefCell::new(Vec::new()) };
}

/// Rooms as new.
pub(super) fn take() -> Rooms {
    let kept = SPARE.try_with(|s| s.try_borrow_mut().ok()?.pop());
    kept.ok().flatten().unwrap_or_else(Rooms::made)
}

/// The rooms of a recorder that ends.
pub(super) fn give_back(mut rooms: Rooms) {
    if !on() || rooms.args.all.is_empty() {
        return;
    }
    rooms.renew();
    let _ = SPARE.try_with(|s| {
        if let Ok(mut s) = s.try_borrow_mut()
            && s.len() < SPARES
        {
            s.push(rooms);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_new(r: &Rooms) -> bool {
        let new = StageArgs::default();
        (0..2).all(|b| {
            r.args[b]
                .iter()
                .all(|s| (s.views, s.ranges, s.words) == (new.views, new.ranges, new.words))
        }) && r.shadows.iter().all(Vec::is_empty)
            && r.colors.is_empty()
            && r.viewports.is_empty()
            && r.scissors.is_empty()
    }

    /// Whatever a recording left in its rooms, the next one finds them as new;
    /// and lists recorded at a time have rooms of their own.
    #[test]
    fn vk_cpu_rooms_are_as_new_for_the_next_recording() {
        for n in 0..50usize {
            let mut some: Vec<Rooms> = (0..1 + n % 6).map(|_| take()).collect();
            for (i, r) in some.iter_mut().enumerate() {
                assert!(is_new(r));
                let page = victory_mem::Range::new(0x10_0000, 64);
                let mut names = Vec::new();
                r.named.push(&mut names, page);
                r.named
                    .push(&mut names, victory_mem::Range::new(0x10_0100, 64));
                assert_eq!(names, [page], "none of the last recording's names");
                let s = r.args.stage((n + i) % 2, (n * 7 + i) % STAGES);
                (s.views[31], s.ranges[0], s.words[63]) = (7, 9, 11);
                r.shadows[i % 2].resize(512, 0xAA);
                r.viewports.push(vk::Viewport::default());
                r.scissors.push(vk::Rect2D::default());
            }
            some.into_iter().for_each(give_back);
        }
    }
}
