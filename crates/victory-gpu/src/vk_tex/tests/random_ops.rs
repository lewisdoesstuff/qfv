//! Random runs of what the title, its heap slots, the release hook, the audit
//! and the retire do to a few textures over the same memory, against a model
//! that keeps only the title's bytes: a texture a slot names shows them, or
//! has what it lacks queued.

use std::collections::BTreeMap;

use super::*;

/// The places in title memory, and the textures (keys) each may have.
const PLACES: u64 = 3;
const KEYS: u64 = 4;
/// Subresources of a texture here (two mips).
const SUBS: usize = 2;

/// Key `j` over place `n`.
fn key_no(j: u64, n: u64) -> u64 {
    100 * j + n
}

/// Every lookup says the same: the fast mirror has a key exactly when the
/// table has it ready, with the same texture, which its id finds too.
fn assert_lookups_agree(t: &Textures, keys: impl Iterator<Item = TexKey>) {
    let mut live = 0;
    for k in keys {
        let fast = t.lookup(&k);
        let slow = match t.table.lock().unwrap().slots.get(&k) {
            Some(Slot::Ready(a)) => Some(a.clone()),
            Some(Slot::Creating(_)) => panic!("{k:?} left half made"),
            None => None,
        };
        match (&fast, &slow) {
            (Some(f), Some(s)) => {
                assert!(Arc::ptr_eq(f, s), "{k:?}: two textures");
                assert_eq!(f.key(), k);
                let found = t.by_id(f.texture_id()).expect("found by id");
                assert!(Arc::ptr_eq(&found, f), "{k:?}: another by its id");
                live += 1;
            }
            (None, None) => {}
            _ => panic!(
                "{k:?}: lookup {:?}, table {:?}",
                fast.is_some(),
                slow.is_some()
            ),
        }
    }
    // No id is found that no key has, and no key was left out above.
    let table = t.table.lock().unwrap();
    assert_eq!(table.by_id.iter().count(), live, "ids");
    assert_eq!(table.slots.len(), live, "slots");
    drop(table);
    assert_eq!(t.live_snapshot().len(), live, "the mirror");
}

/// One texture as the model has it.
struct Tex {
    a: Arc<VkTexture>,
    /// Its place.
    n: u64,
    /// The version of the title's bytes each subresource of its image has
    /// (0: none).
    image: [u64; SUBS],
    /// Which subresources' pages are guarded: a store to one marks it, once.
    armed: [bool; SUBS],
}

struct Model {
    t: Arc<Textures>,
    card: Arc<FakeCard>,
    rng: Rng,
    /// The version of the title's bytes at each place, counted up by stores.
    title: BTreeMap<u64, [u64; SUBS]>,
    /// The textures in the tables or in limbo.
    texs: BTreeMap<u32, Tex>,
    limbo: Vec<TextureId>,
    /// Of `limbo`, those that waited once for a fresh texture's views.
    gated: HashSet<TextureId>,
    /// The guard's marks since the last release.
    marks: Vec<(TextureId, usize)>,
    /// Slot writes whose `on_named` is still on its way.
    namings: Vec<(TexKey, u64)>,
    /// What the last audit would retire.
    cands: Vec<Arc<VkTexture>>,
    /// How much of the card's logs is taken into account already.
    seen: (usize, usize),
}

impl Model {
    fn new(seed: u64) -> Model {
        let (t, card) = setup();
        t.stale_on.store(true, Relaxed);
        *card.named_slots.lock().unwrap() = Some(Default::default());
        // Every epoch is reached: a re-point waits for one check only.
        *card.reached_to.lock().unwrap() = e(1 << 40);
        Model {
            t,
            card,
            rng: Rng(seed),
            title: (1..=PLACES).map(|n| (n, [1; SUBS])).collect(),
            texs: BTreeMap::new(),
            limbo: Vec::new(),
            gated: HashSet::new(),
            marks: Vec::new(),
            namings: Vec::new(),
            cands: Vec::new(),
            seen: (0, 0),
        }
    }

    fn slots(&self, k: TexKey) -> u32 {
        let named = self.card.named_slots.lock().unwrap();
        named.as_ref().unwrap().get(&k).copied().unwrap_or(0)
    }

    fn set_slots(&self, k: TexKey, count: u32) {
        let mut named = self.card.named_slots.lock().unwrap();
        named.as_mut().unwrap().insert(k, count);
    }

    /// What the card was told since the last call: guards, marks, uploads.
    fn take_card(&mut self) {
        let ops = self.card.src_ops.lock().unwrap();
        for op in &ops[self.seen.0..] {
            match *op {
                SrcOp::Guard { id, .. } | SrcOp::Rearm { id, .. } => {
                    if let Some(x) = self.texs.get_mut(&id.0) {
                        x.armed = [true; SUBS];
                    }
                }
                SrcOp::Unguard { id, .. } => {
                    if let Some(x) = self.texs.get_mut(&id.0) {
                        x.armed = [false; SUBS];
                    }
                }
                SrcOp::Mark { id, .. } => self.marks.extend((0..SUBS).map(|s| (id, s))),
            }
        }
        self.seen.0 = ops.len();
        drop(ops);
        let log = self.card.log.lock().unwrap();
        for op in &log[self.seen.1..] {
            if let Op::Upload { id, subs } = op
                && let Some(x) = self.texs.get_mut(&id.0)
            {
                for &s in subs {
                    x.image[s as usize] = self.title[&x.n][s as usize];
                }
            }
        }
        self.seen.1 = log.len();
        drop(log);
        // The guard of a stale texture was let go of (`pause_source`).
        for x in self.texs.values_mut().filter(|x| x.a.is_stale()) {
            x.armed = [false; SUBS];
        }
    }

    fn make(&mut self, j: u64, n: u64) {
        let k = key(key_no(j, n));
        let a = over(&self.t, key_no(j, n), n);
        let id = a.texture_id();
        if self.texs.contains_key(&id.0) {
            return;
        }
        // Slots that name an older texture of the key are written with this
        // one: `on_named` for its id.
        if self.slots(k) > 0 {
            self.namings.push((k, a.id()));
        }
        let x = Tex {
            a,
            n,
            image: [0; SUBS],
            armed: [false; SUBS],
        };
        self.texs.insert(id.0, x);
    }

    /// The title writes a subresource of place `n`: each guarded texture
    /// over it is marked, and its page opened.
    fn store(&mut self, n: u64, s: usize) {
        // A store to a texture in limbo that is not stale is left out: its
        // mark finds no texture and is lost, and the relink does not make up
        // for it.
        let lost = |id: &TextureId| {
            let x = &self.texs[&id.0];
            x.n == n && !x.a.is_stale()
        };
        if self.limbo.iter().any(lost) {
            return;
        }
        self.title.get_mut(&n).unwrap()[s] += 1;
        for x in self.texs.values_mut().filter(|x| x.n == n && x.armed[s]) {
            x.armed[s] = false;
            self.marks.push((x.a.texture_id(), s));
        }
    }

    /// A release: the slot writes are synced first, then the hook.
    fn release_list(&mut self) {
        self.sync_slots();
        let dirty: Vec<(TextureId, Range)> = std::mem::take(&mut self.marks)
            .into_iter()
            .filter_map(|(id, s)| Some((id, sub_range(&self.texs.get(&id.0)?.a, s))))
            .collect();
        self.t.on_release_with(&rec(), &dirty, &mut Vec::new());
    }

    fn sync_slots(&mut self) {
        for (k, id) in std::mem::take(&mut self.namings) {
            self.t.on_named_with(k, id);
        }
    }

    /// The frame coalescing's next frame (the clock is the process's).
    fn next_frame(&mut self) {
        for x in self.texs.values() {
            x.a.last_upload_frame.store(u32::MAX, Relaxed);
        }
        lock(&self.t.table).held_frame = u32::MAX;
    }

    fn audit(&mut self) {
        self.t.audit();
        self.cands = self
            .texs
            .values()
            .filter(|x| x.a.superseded() && self.slots(x.a.key()) == 0)
            .map(|x| x.a.clone())
            .collect();
    }

    /// The check of what is in limbo, between audit passes: a texture goes
    /// back into the tables if a slot names it and its key is free, waits
    /// once for the views of a fresh texture of its key, or goes.
    fn check_limbo(&mut self) {
        self.t.retire_check(&*self.card, None);
        for id in std::mem::take(&mut self.limbo) {
            let a = self.texs[&id.0].a.clone();
            let named = self.slots(a.key()) > 0;
            if self.t.by_id(id).is_some() {
                assert!(named, "only a named one comes back");
                self.gated.remove(&id);
            } else if named && self.gated.insert(id) {
                assert!(self.t.lookup(&a.key()).is_some(), "or it came back");
                self.limbo.push(id);
            } else {
                assert!(!a.is_stale(), "it left the gauge");
                self.texs.remove(&id.0);
                self.gated.remove(&id);
            }
        }
        assert_eq!(self.t.retire_counts()[5], self.limbo.len() as u64);
        // They go now, not at a later title entry: one that waits there and
        // is overlapped by a new texture is asked about once more
        // (`eager_decide_step`), and one made stale then stays in the gauge
        // when it goes.
        self.t.retire_drops(usize::MAX);
        self.t.drain_dead();
    }

    /// An audit pass's retire: limbo is checked, then what the audit chose
    /// (a slot may name some of it by now) is unlinked.
    fn retire_pass(&mut self) {
        // The marks of a texture that is not stale would be lost in limbo.
        self.release_list();
        self.take_card();
        // Twice: the pass checks too, and leaves nothing waiting then.
        self.check_limbo();
        let cands = std::mem::take(&mut self.cands);
        let waited = std::mem::take(&mut self.limbo);
        self.t.retire_pass(&*self.card, cands.clone());
        for id in waited {
            self.texs.remove(&id.0);
            self.gated.remove(&id);
        }
        for a in cands {
            let id = a.texture_id();
            if self.texs.contains_key(&id.0) && self.t.by_id(id).is_none() {
                self.limbo.push(id);
            }
        }
        assert_eq!(self.t.retire_counts()[5], self.limbo.len() as u64);
        self.t.retire_drops(usize::MAX);
        self.t.drain_dead();
    }

    /// The title releases a resource: its slots are forgotten with it.
    fn release_key(&mut self, k: TexKey) {
        let Some(a) = self.t.lookup(&k) else { return };
        let (card, forget) = (self.card.clone(), k);
        assert!(self.t.release(
            &k,
            || {},
            move || {
                let mut named = card.named_slots.lock().unwrap();
                named.as_mut().unwrap().remove(&forget);
            },
            || {}
        ));
        assert!(!a.is_stale(), "it left the gauge");
        self.texs.remove(&a.texture_id().0);
    }

    fn step(&mut self) {
        let (j, n) = (self.rng.below(KEYS), 1 + self.rng.below(PLACES));
        let k = key(key_no(j, n));
        match self.rng.below(33) {
            0..=4 => self.make(j, n),
            5..=8 => {
                // A slot names a texture of the key: the one in the tables,
                // or one in limbo (the writer looked it up before).
                let named = self.t.lookup(&k).or_else(|| {
                    let mut it = self.limbo.iter().map(|id| &self.texs[&id.0].a);
                    it.find(|a| a.key() == k).cloned()
                });
                if let Some(a) = named {
                    let count = self.slots(k);
                    self.set_slots(k, count + 1);
                    if count == 0 {
                        self.namings.push((k, a.id()));
                    }
                }
            }
            9..=11 => self.set_slots(k, 0),
            12..=17 => {
                let s = self.rng.below(SUBS as u64) as usize;
                self.store(n, s);
            }
            18..=21 => self.release_list(),
            22 => {
                // A staging ring with little room left.
                let room = self.rng.below(3) as usize;
                *self.card.ring_room.lock().unwrap() = Some(room);
                self.release_list();
                *self.card.ring_room.lock().unwrap() = None;
            }
            23 | 24 => self.next_frame(),
            25 => self.sync_slots(),
            26 | 27 => self.audit(),
            28 | 29 => self.retire_pass(),
            30 => self.check_limbo(),
            31 => {
                self.t.eager_decide_step();
            }
            _ => {
                if self.rng.below(3) == 0 {
                    self.release_key(k);
                }
            }
        }
        self.take_card();
    }

    /// What `id` has queued: an earlier release left it, or the coalescing
    /// holds it, or its mark waits for the next release.
    fn queued(&self, id: TextureId, s: usize) -> bool {
        let table = lock(&self.t.table);
        let has = |m: &BTreeMap<TextureId, std::collections::BTreeSet<u32>>| {
            m.get(&id).is_some_and(|q| q.contains(&(s as u32)))
        };
        has(&table.pending) || has(&table.held) || self.marks.contains(&(id, s))
    }

    fn check(&self, step: u32) {
        let keys = (0..KEYS).flat_map(|j| (1..=PLACES).map(move |n| key(key_no(j, n))));
        assert_lookups_agree(&self.t, keys);
        for x in self.texs.values() {
            let (id, k) = (x.a.texture_id(), x.a.key());
            // Not in the tables, no slot shows it, or its naming is on its
            // way: nothing to hold it to yet.
            if self.t.by_id(id).is_none()
                || self.slots(k) == 0
                || self.namings.contains(&(k, x.a.id()))
            {
                continue;
            }
            assert!(!x.a.is_stale(), "step {step}: {id:?} is named and stale");
            for s in 0..SUBS {
                assert!(
                    x.image[s] == self.title[&x.n][s] || self.queued(id, s),
                    "step {step}: {id:?} is named, shows old bytes in {s} and has nothing queued"
                );
            }
        }
        let c = self.t.counters();
        let stale = self.texs.values().filter(|x| x.a.is_stale()).count();
        assert_eq!(c.stale_now, stale as u64, "step {step}: the gauge");
        invariant(&c);
        assert_eq!(self.card.violations.load(Relaxed), 0, "step {step}");
    }

    /// With room for everything, two frames on, every texture a slot names
    /// shows the title's bytes.
    fn settle(&mut self) {
        for _ in 0..2 {
            self.next_frame();
            self.release_list();
            self.take_card();
        }
        for x in self.texs.values() {
            let k = x.a.key();
            if self.t.by_id(x.a.texture_id()).is_some() && self.slots(k) > 0 {
                assert_eq!(x.image, self.title[&x.n], "{:?}", x.a.texture_id());
            }
        }
    }
}

/// Through random creations over the same memory, stores, slot writes that
/// arrive late, audits, stale decisions, unlinks, relinks, re-points and
/// releases: the lookups agree, no texture a slot names is stale, none shows
/// bytes older than the title's without the upload queued, and the gauge of
/// stale textures counts them.
#[test]
fn a_texture_a_slot_names_is_never_left_with_old_bytes() {
    // (went stale, named when stale, relinked, re-pointed, dropped)
    let mut met = [0u64; 5];
    for seed in 1..=6u64 {
        let mut m = Model::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for step in 0..2500 {
            m.step();
            m.check(step);
            if step % 100 == 99 {
                m.settle();
                m.check(step);
            }
        }
        let (c, r) = (m.t.counters(), m.t.retire_counts());
        for (sum, v) in met
            .iter_mut()
            .zip([c.went_stale, c.named_stale, r[1], r[2], r[3]])
        {
            *sum += v;
        }
    }
    // Each happened often enough for the above to mean something.
    assert!(met.iter().all(|&n| n >= 10), "{met:?}");
}
