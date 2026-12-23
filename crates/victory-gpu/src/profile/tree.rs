//! The calls of one thread, a node a frame.

use super::*;

// ---------------------------------------------------------------------
// Samples: a tree of calls per thread.
// ---------------------------------------------------------------------

/// A hash for small keys of ours (addresses and indices), not for
/// anything a stranger chooses.
#[derive(Default, Clone, Copy)]
pub(super) struct Fast(pub(super) u64);

impl Hasher for Fast {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v));
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

pub(super) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<Fast>>;

/// A frame as called from its parent's: `address` is the instruction the
/// thread was at (an innermost frame) or a byte inside the call that has
/// not returned (the others), so both lie in the function they belong to.
pub(super) struct Node {
    pub(super) parent: u32,
    pub(super) address: u64,
    /// Of the samples that ended here: microseconds of wall clock they
    /// stand for, microseconds of those the thread was on a processor (by
    /// its cycle counter), and how many they were.
    pub(super) wall: u64,
    pub(super) cpu: u64,
    pub(super) hits: u32,
    /// The same, of samples in long frames ([`Config::long_us`]).
    pub(super) long: (u64, u64, u32),
}

/// The address of the node that stands for the frames not kept, between
/// the thread's first frame and the outermost one kept.
pub(super) const CUT: u64 = 1;
/// The address of the node samples go to once the trees are full.
pub(super) const FULL: u64 = 2;

/// The calls of one thread, each sample at the node of its innermost frame.
pub(super) struct Tree {
    pub(super) nodes: Vec<Node>,
    children: FastMap<(u32, u64), u32>,
}

impl Tree {
    pub(super) fn new() -> Tree {
        Tree {
            nodes: vec![Node {
                parent: 0,
                address: 0,
                wall: 0,
                cpu: 0,
                hits: 0,
                long: (0, 0, 0),
            }],
            children: FastMap::default(),
        }
    }

    fn child(&mut self, parent: u32, address: u64) -> u32 {
        *self.children.entry((parent, address)).or_insert_with(|| {
            self.nodes.push(Node {
                parent,
                address,
                wall: 0,
                cpu: 0,
                hits: 0,
                long: (0, 0, 0),
            });
            self.nodes.len() as u32 - 1
        })
    }

    /// The node of a stack, `frames` from the innermost; `whole` if they
    /// reach the thread's first frame. With `room` false no node is made:
    /// what is new goes to the [`FULL`] node.
    pub(super) fn place(&mut self, frames: &[u64], whole: bool, room: bool) -> u32 {
        let mut at = 0;
        if !whole {
            at = self.child(0, CUT);
        }
        for &address in frames.iter().rev() {
            at = match self.children.get(&(at, address)) {
                Some(&next) => next,
                None if room => self.child(at, address),
                None => return self.child(0, FULL),
            };
        }
        at
    }
}

/// The trees' nodes together, at most (56 bytes each with their index).
pub(super) const MOST_NODES: usize = 1_500_000;
