//! vk-l3-desc-shrink: the release hook's id lookup (`Table::by_id`),
//! direct-indexed by [`TextureId`] instead of hashed.
//!
//! uProf 1710: `Textures::by_id` ran at IPC 0.36 (a hash, a control-byte
//! probe and a bucket read per call, all random). Texture ids are dense:
//! they start at 1, grow by one per texture (twins share the counter) and
//! are never reused. Ids map to fixed chunks of [`CHUNK`] entries; a chunk
//! is allocated on its first insert and freed when its last entry goes, so
//! memory follows the live textures, not the watermark (old ids die with
//! their textures; only the small chunk-pointer list grows with the
//! watermark: 8 bytes per [`CHUNK`] ids).
//!
//! Same contract as the `FxHashMap` it replaces; callers hold `Table`'s lock.

use std::sync::Weak;

use victory_mem::TextureId;

/// Entries per chunk (1 KiB of `Option<Weak<_>>`).
const CHUNK: usize = 128;

struct Chunk<T> {
    live: usize,
    slots: [Option<Weak<T>>; CHUNK],
}

pub(super) struct IdMap<T> {
    chunks: Vec<Option<Box<Chunk<T>>>>,
    len: usize,
}

impl<T> Default for IdMap<T> {
    fn default() -> Self {
        IdMap {
            chunks: Vec::new(),
            len: 0,
        }
    }
}

#[inline]
fn split(id: TextureId) -> (usize, usize) {
    let i = id.0 as usize;
    (i / CHUNK, i % CHUNK)
}

impl<T> IdMap<T> {
    #[inline]
    pub(super) fn get(&self, id: &TextureId) -> Option<&Weak<T>> {
        let (c, i) = split(*id);
        self.chunks.get(c)?.as_ref()?.slots[i].as_ref()
    }

    #[inline]
    pub(super) fn contains_key(&self, id: &TextureId) -> bool {
        self.get(id).is_some()
    }

    /// Returns the entry `id` had.
    pub(super) fn insert(&mut self, id: TextureId, w: Weak<T>) -> Option<Weak<T>> {
        let (c, i) = split(id);
        if c >= self.chunks.len() {
            self.chunks.resize_with(c + 1, || None);
        }
        let chunk = self.chunks[c].get_or_insert_with(|| {
            Box::new(Chunk {
                live: 0,
                slots: std::array::from_fn(|_| None),
            })
        });
        let old = chunk.slots[i].replace(w);
        if old.is_none() {
            chunk.live += 1;
            self.len += 1;
        }
        old
    }

    pub(super) fn remove(&mut self, id: &TextureId) -> Option<Weak<T>> {
        let (c, i) = split(*id);
        let cell = self.chunks.get_mut(c)?;
        let chunk = cell.as_mut()?;
        let old = chunk.slots[i].take()?;
        chunk.live -= 1;
        self.len -= 1;
        if chunk.live == 0 {
            *cell = None;
        }
        Some(old)
    }

    /// Every entry, by ascending id.
    pub(super) fn iter(&self) -> impl Iterator<Item = (TextureId, &Weak<T>)> {
        self.chunks.iter().enumerate().flat_map(|(c, chunk)| {
            chunk.iter().flat_map(move |chunk| {
                chunk.slots.iter().enumerate().filter_map(move |(i, w)| {
                    w.as_ref().map(|w| (TextureId((c * CHUNK + i) as u32), w))
                })
            })
        })
    }

    pub(super) fn clear(&mut self) {
        self.chunks.clear();
        self.len = 0;
    }

    #[allow(dead_code)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Chunks allocated now (tests).
    #[cfg(test)]
    fn chunks_live(&self) -> usize {
        self.chunks.iter().flatten().count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn id_map_inserts_gets_removes_and_frees_chunks() {
        let mut m: IdMap<u32> = IdMap::default();
        let held: Vec<Arc<u32>> = (0..1000u32).map(Arc::new).collect();
        for (n, a) in held.iter().enumerate() {
            assert!(
                m.insert(TextureId(n as u32 + 1), Arc::downgrade(a))
                    .is_none()
            );
        }
        assert_eq!(m.len(), 1000);
        assert!(!m.contains_key(&TextureId(0)));
        assert!(!m.contains_key(&TextureId(1001)));
        assert!(!m.contains_key(&TextureId(u32::MAX)));
        for n in 1..=1000u32 {
            let w = m.get(&TextureId(n)).unwrap();
            assert_eq!(*w.upgrade().unwrap(), n - 1);
        }
        // Replacing returns the old entry and keeps the count.
        let other = Arc::new(7u32);
        assert!(m.insert(TextureId(5), Arc::downgrade(&other)).is_some());
        assert_eq!(m.len(), 1000);
        assert_eq!(*m.get(&TextureId(5)).unwrap().upgrade().unwrap(), 7);
        // Removing every id of the first chunks frees them.
        let before = m.chunks_live();
        for n in 1..=600u32 {
            assert!(m.remove(&TextureId(n)).is_some());
            assert!(m.remove(&TextureId(n)).is_none());
            assert!(!m.contains_key(&TextureId(n)));
        }
        assert_eq!(m.len(), 400);
        assert!(m.chunks_live() < before);
        assert_eq!(m.chunks_live(), 1000 / CHUNK - 600 / CHUNK + 1);
        for n in 601..=1000u32 {
            assert!(m.contains_key(&TextureId(n)));
        }
        let ids: Vec<u32> = m.iter().map(|(id, _)| id.0).collect();
        assert_eq!(ids, (601..=1000u32).collect::<Vec<_>>());
        m.clear();
        assert_eq!(m.len(), 0);
        assert!(m.get(&TextureId(700)).is_none());
        assert!(m.remove(&TextureId(700)).is_none());
    }

    /// A dead texture's entry is still found (as before): the callers check
    /// `strong_count` / `upgrade`.
    #[test]
    fn id_map_keeps_dead_weaks_until_removed() {
        let mut m: IdMap<u32> = IdMap::default();
        let a = Arc::new(1u32);
        m.insert(TextureId(3), Arc::downgrade(&a));
        drop(a);
        assert!(m.get(&TextureId(3)).is_some_and(|w| w.strong_count() == 0));
        assert!(m.remove(&TextureId(3)).is_some());
        assert_eq!(m.chunks_live(), 0);
    }
}
