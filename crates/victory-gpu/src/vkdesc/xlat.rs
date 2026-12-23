/// Entries of a thread's cache (2,048 x 64 B: 128 KiB, L2-resident).
pub(crate) const SLOTS: usize = 2048;

/// M5: [`Cache::own`] calls that changed the owner (each drops every
/// entry of that thread's cache), since the last split line.
pub(crate) static OWNER_CHANGES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy)]
struct Entry<V: Copy> {
    key: u64,
    generation: u32,
    val: Option<V>,
}

pub(crate) struct Cache<V: Copy, H> {
    entries: Vec<Entry<V>>,
    generation: u32,
    /// What the entries were made under (an address table's pointer),
    /// and the holder that keeps it from being freed and its address
    /// reused while the entries name it.
    owner: usize,
    _held: Option<H>,
}

impl<V: Copy, H> Default for Cache<V, H> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            generation: 1,
            owner: 0,
            _held: None,
        }
    }
}

#[inline]
fn at(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - SLOTS.trailing_zeros())) as usize
}

impl<V: Copy, H> Cache<V, H> {
    /// Makes `owner` the entries' owner: a new one drops every entry.
    #[inline]
    pub(crate) fn own(&mut self, owner: usize, hold: impl FnOnce() -> H) {
        if owner == self.owner {
            return;
        }
        OWNER_CHANGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            // Generations wrapped: an old entry could pass for new.
            for e in &mut self.entries {
                e.val = None;
            }
            self.generation = 1;
        }
        self.owner = owner;
        self._held = Some(hold());
    }

    #[inline]
    pub(crate) fn get(&self, owner: usize, key: u64) -> Option<V> {
        if owner != self.owner || owner == 0 {
            return None;
        }
        let e = self.entries.get(at(key))?;
        (e.generation == self.generation && e.key == key)
            .then_some(e.val)
            .flatten()
    }

    #[inline]
    pub(crate) fn put(&mut self, owner: usize, key: u64, val: V) {
        if owner != self.owner || owner == 0 {
            return;
        }
        if self.entries.is_empty() {
            self.entries = vec![
                Entry {
                    key: 0,
                    generation: 0,
                    val: None,
                };
                SLOTS
            ];
        }
        self.entries[at(key)] = Entry {
            key,
            generation: self.generation,
            val: Some(val),
        };
    }
}
