//! The set of slots that name one texture key: one slot inline, a list, or a
//! set once the list is long.

use super::*;

/// Wave 36: inline single-slot fast path for `KeySlots` (replaces heap-allocated
/// `BTreeSet<u32>` which was 1.49% of total CPU cycles at CPI ~2.0 in uProf).
///
/// vk-take-pin-batch: a key named by many slots of one shard (a texture
/// most draw tables use) keeps them in a hash set (`Big`) past
/// [`KEY_SET_BIG`] slots: `Many`'s `contains` on every insert and
/// `position` on every remove walked the whole list under the shard's lock
/// (`Rev::set`, and `leave_image`'s `Rev::remove`, both at IPC 0.2-0.4 in
/// uProf 1777). `VICTORY_VK_KEY_SET_BIG=0`: lists only, as before.
#[derive(Default)]
pub(super) enum KeySlotSet {
    #[default]
    Empty,
    /// Wave H4b: inline up to 6 slots inside the existing enum size (fits in
    /// the 32-byte `Big(FxHashSet<u32>)` footprint — zero extra RAM, avoids
    /// heap allocation and pointer chases for 2..=6 slot textures).
    Small([u32; 6], u8),
    Many(Vec<u32>),
    Big(victory_mem::fxhash::FxHashSet<u32>),
}

/// Slots a `Many` list holds before it becomes a `Big` set; a `Big` set
/// that falls to a quarter of it goes back to a list.
const KEY_SET_BIG: usize = 32;

/// `VICTORY_VK_KEY_SET_BIG` (default on; `0`: off).
fn key_set_big_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEY_SET_BIG").map_or(true, |v| v.trim() != "0"))
}

/// Lists that became `Big` sets, since the last 10 s line.
pub(crate) static KEY_SETS_BIG: AtomicU64 = AtomicU64::new(0);

impl KeySlotSet {
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, KeySlotSet::Empty)
    }

    pub(super) fn len(&self) -> usize {
        match self {
            KeySlotSet::Empty => 0,
            KeySlotSet::Small(_, n) => usize::from(*n),
            KeySlotSet::Many(v) => v.len(),
            KeySlotSet::Big(s) => s.len(),
        }
    }

    pub(super) fn insert(&mut self, slot: u32) {
        match self {
            KeySlotSet::Empty => *self = KeySlotSet::Small([slot, 0, 0, 0, 0, 0], 1),
            KeySlotSet::Small(arr, len) => {
                let n = usize::from(*len);
                if arr[..n].contains(&slot) {
                    return;
                }
                if n < 6 {
                    arr[n] = slot;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(12);
                    v.extend_from_slice(arr);
                    v.push(slot);
                    *self = KeySlotSet::Many(v);
                }
            }
            KeySlotSet::Many(v) => {
                if !v.contains(&slot) {
                    if v.len() >= KEY_SET_BIG && key_set_big_on() {
                        let mut s: victory_mem::fxhash::FxHashSet<u32> =
                            victory_mem::fxhash::FxHashSet::with_capacity_and_hasher(
                                v.len() * 2,
                                Default::default(),
                            );
                        s.extend(v.iter().copied());
                        s.insert(slot);
                        *self = KeySlotSet::Big(s);
                        KEY_SETS_BIG.fetch_add(1, Relaxed);
                    } else {
                        v.push(slot);
                    }
                }
            }
            KeySlotSet::Big(s) => {
                s.insert(slot);
            }
        }
    }

    pub(super) fn remove(&mut self, slot: u32) {
        match self {
            KeySlotSet::Empty => {}
            KeySlotSet::Small(arr, len) => {
                let n = usize::from(*len);
                if let Some(pos) = arr[..n].iter().position(|&x| x == slot) {
                    let last = n - 1;
                    arr[pos] = arr[last];
                    *len -= 1;
                    if *len == 0 {
                        *self = KeySlotSet::Empty;
                    }
                }
            }
            KeySlotSet::Many(v) => {
                if let Some(pos) = v.iter().position(|&x| x == slot) {
                    v.swap_remove(pos);
                }
                if v.len() <= 6 {
                    if v.is_empty() {
                        *self = KeySlotSet::Empty;
                    } else {
                        let mut arr = [0u32; 6];
                        let n = v.len();
                        arr[..n].copy_from_slice(v);
                        *self = KeySlotSet::Small(arr, n as u8);
                    }
                }
            }
            KeySlotSet::Big(s) => {
                s.remove(&slot);
                if s.len() <= KEY_SET_BIG / 4 {
                    let v: Vec<u32> = s.iter().copied().collect();
                    *self = match v.len() {
                        0 => KeySlotSet::Empty,
                        n if n <= 6 => {
                            let mut arr = [0u32; 6];
                            arr[..n].copy_from_slice(&v);
                            KeySlotSet::Small(arr, n as u8)
                        }
                        _ => KeySlotSet::Many(v),
                    };
                }
            }
        }
    }

    pub(super) fn to_sorted_vec(&self) -> Vec<u32> {
        match self {
            KeySlotSet::Empty => Vec::new(),
            KeySlotSet::Small(arr, len) => {
                let mut out = arr[..usize::from(*len)].to_vec();
                out.sort_unstable();
                out
            }
            KeySlotSet::Many(v) => {
                let mut out = v.clone();
                out.sort_unstable();
                out
            }
            KeySlotSet::Big(s) => {
                let mut out: Vec<u32> = s.iter().copied().collect();
                out.sort_unstable();
                out
            }
        }
    }

    pub(super) fn for_each(&self, mut f: impl FnMut(u32)) {
        match self {
            KeySlotSet::Empty => {}
            KeySlotSet::Small(arr, len) => {
                for &s in &arr[..usize::from(*len)] {
                    f(s);
                }
            }
            KeySlotSet::Many(v) => {
                for &s in v {
                    f(s);
                }
            }
            KeySlotSet::Big(s) => {
                for &x in s {
                    f(x);
                }
            }
        }
    }
}

/// The slots of one texture key.
#[derive(Default)]
pub(super) struct KeySlots {
    /// The texture they were written against (0: none yet).
    pub(super) id: u64,
    pub(super) slots: KeySlotSet,
    /// How many of them hold a null for want of a texture.
    pub(super) pending: u32,
}
