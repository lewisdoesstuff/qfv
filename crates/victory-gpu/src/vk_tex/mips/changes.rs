//! The title's mip calls: a handle's changes opened, read into, issued and,
//! once every read has landed, completed in order.

use super::*;

/// Opens a change of `r` to the levels from `first` on, bringing `new`.
fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    CHANGES.fetch_add(1, Relaxed);
    let max_dim = mips_max_dim();
    let (first, new) = if max_dim > 0 && !r.range.cpu_read && !r.range.shifted {
        if let Some(shape) = r.shape.as_ref() {
            let eff = clamped_first(&shape.td, first, max_dim);
            if eff > first {
                CLAMPED_STREAMED.fetch_add(1, Relaxed);
            }
            (eff, (new.0.max(eff), new.1.max(eff)))
        } else {
            (first, new)
        }
    } else {
        (first, new)
    };
    let name = r
        .range
        .content
        .filter(|_| !r.range.cpu_read && r.shape.is_some())
        .map(|c| Name {
            path: c.path,
            index: c.index,
            first,
        });
    let found = name.and_then(|n| store.find(n, &r.key, r.range.texinfo));
    if found.is_some() {
        FOUND.fetch_add(1, Relaxed);
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        region: None,
        open: 0,
        failed: false,
        issued: false,
        name,
        found,
        landed: BTreeMap::new(),
        asked: Instant::now(),
    });
}

/// A handle for `range`, its first change open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    let _t = timed(Spot::hand_out);
    HANDED.fetch_add(1, Relaxed);
    let key = desc_key(&range.desc);
    let shape = shape_of(
        &key,
        (range.kind == Kind::Whole && range.shifted).then_some(range.first),
    )
    .map(Arc::new);
    if shape.is_none() {
        let (texinfo, class) = (range.texinfo, range.class);
        premise(Premise::Place, || {
            format!(
                "no host description of texinfo {texinfo:#x}'s (class {class:#x}) {key:x?}: its levels are not uploaded"
            )
        });
    }
    let mips = shape.as_ref().map_or(0, |s| s.td.mips);
    let mut record = Record {
        range: *range,
        key,
        shape,
        shown: None,
        vk: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        ready: VecDeque::new(),
        busy: false,
        begun: false,
        cpu_image: None,
        loaded: None,
        successor: 0,
        predecessor: 0,
    };
    with_mips(|m| {
        open_change(
            &mut m.store,
            &mut record,
            range.first,
            (range.first, mips.max(range.first)),
        );
        let handle = insert(m, record);
        // Immediate show of store-found image on a brand-new handle:
        // no descriptor slot names `handle` yet, so no view-gate is needed and
        // create_texture's first write_view + swap_levels never hit null/black.
        if let Ok(r) = record_in(&mut m.entries, handle)
            && r.vk.is_none()
            && r.shown.is_none()
            && let Some(c) = r.changes.front_mut()
            && let Some(image) = c.found.clone()
        {
            let name = c.name.take();
            let first = c.first;
            let vk = handle_texture(TexKey::Handle(handle), image.clone());
            super::super::global().handle_insert(TexKey::Handle(handle), &vk);
            r.vk = Some(vk);
            r.shown = Some(Shown {
                first,
                image,
                name,
                whole: true,
            });
            SHOWS.fetch_add(1, Relaxed);
            FOUND_IMMEDIATE.fetch_add(1, Relaxed);
        }
        handle
    })
}

/// The in-place handle's level set becomes the levels from `first` on.
pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        let Mips { entries, store, .. } = m;
        let r = match record_in(entries, handle) {
            Ok(r) if r.loaded.is_none() => r,
            Ok(_) => {
                return premise(Premise::OtherKind, || {
                    format!("set_levels({handle:#x}, {first}) of a loaded handle")
                });
            }
            Err(kind) => return premise(kind, || format!("set_levels({handle:#x}, {first})")),
        };
        let before = r.target;
        open_change(store, r, first, (first, before.max(first)));
    });
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose image was found in the store.
pub fn wants_reads(handle: u64) -> bool {
    with_mips_ref(|m| match mip_record_ref(m, handle) {
        Ok(r) => !r
            .changes
            .back()
            .is_some_and(|c| !c.issued && c.found.is_some()),
        Err(_) => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store.
pub fn not_read(len: u64) {
    READS_SAVED.fetch_add(1, Relaxed);
    READ_BYTES_SAVED.fetch_add(len, Relaxed);
}

/// Bytes of a handle's region: the range's image, at least the layouts'.
fn region_len(r: &Record) -> usize {
    let layout = r.shape.as_ref().map_or(0, |s| {
        let full = s.layout.as_ref().map_or(0, |l| l.size);
        let shifted = s.shifted.as_ref().map_or(0, |(l, _)| l.size);
        let source = s.td.source.as_ref().map_or(0, |src| {
            src.subresources
                .iter()
                .map(|&(o, l)| o + l)
                .max()
                .unwrap_or(0)
        });
        full.max(shifted).max(source)
    });
    r.range.size.max(layout) as usize
}

/// The destination of one read of the handle's open change: memory of ours
/// for the bytes the title's memory held from `offset` (from the value of
/// the memory field) on. Never null: for a handle not known, or with no
/// change open, the bytes land in memory of their own and are dropped.
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    let _t = timed(Spot::read_into);
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    READS.fetch_add(1, Relaxed);
    READ_BYTES.fetch_add(len, Relaxed);
    if !split() {
        // As run 2002: the region made and the read entered under the
        // records' lock.
        return with_mips(|m| {
            let target = match read_target(m, handle, offset, len, None) {
                Target::Make(size, id) => {
                    let made = Memory::new(size);
                    match read_target(m, handle, offset, len, Some((id, made))) {
                        Target::Have(mem, id) => Some((mem, id)),
                        _ => None,
                    }
                }
                Target::Have(mem, id) => Some((mem, id)),
                Target::Nothing => None,
            };
            enter_read(handle, offset, len, target)
        });
    }
    let target = match with_mips(|m| read_target(m, handle, offset, len, None)) {
        Target::Have(mem, id) => Some((mem, id)),
        Target::Nothing => None,
        // The region made outside the lock (a miss of the pool commits
        // fresh memory), then given to the change if it still has none.
        Target::Make(size, id) => {
            let made = Memory::new(size);
            match with_mips(|m| read_target(m, handle, offset, len, Some((id, made)))) {
                Target::Have(mem, id) => Some((mem, id)),
                _ => None,
            }
        }
    };
    enter_read(handle, offset, len, target)
}

/// Where a read lands ([`read_target`]).
enum Target {
    /// The open change's region and the change.
    Have(Arc<Memory>, u64),
    /// The open change (by id) has no region yet: one of this size first.
    Make(usize, u64),
    /// Nowhere of a change (said): memory of its own.
    Nothing,
}

/// The open change of `handle` that a read of `[offset, offset + len)` goes
/// into, counted open (once it has a region; `made` is the region made for
/// change `id`, given to it if it still has none).
fn read_target(
    m: &mut Mips,
    handle: u64,
    offset: u64,
    len: u64,
    made: Option<(u64, Option<Arc<Memory>>)>,
) -> Target {
    let r = match record_in(&mut m.entries, handle) {
        Err(kind) => {
            premise(kind, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x})")
            });
            return Target::Nothing;
        }
        Ok(r) if r.loaded.is_some() => {
            premise(Premise::OtherKind, || {
                format!("read_into({handle:#x}) of a loaded handle")
            });
            return Target::Nothing;
        }
        Ok(r) => r,
    };
    let size = region_len(r);
    if made.is_none() && offset.saturating_add(len) > size as u64 {
        premise(Premise::Place, || {
            format!(
                "a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes"
            )
        });
    }
    let c = match r.changes.back_mut().filter(|c| !c.issued) {
        Some(c) if c.found.is_some() => {
            premise(Premise::NoChange, || {
                format!("read_into({handle:#x}) of a change answered from the store")
            });
            return Target::Nothing;
        }
        Some(c) => c,
        None => {
            premise(Premise::NoChange, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open")
            });
            return Target::Nothing;
        }
    };
    match made {
        None if c.region.is_none() => return Target::Make(size.max((offset + len) as usize), c.id),
        None => {}
        Some((id, made)) => {
            if c.id != id {
                premise(Premise::NoChange, || {
                    format!(
                        "read_into({handle:#x}, {offset:#x}, {len:#x}): its change was issued while its region was made"
                    )
                });
                return Target::Nothing;
            }
            if c.region.is_none() {
                c.region = made;
            }
        }
    }
    match c.region.clone() {
        Some(mem) if (offset + len) as usize <= mem.len => {
            c.open += 1;
            Target::Have(mem, c.id)
        }
        _ => {
            premise(Premise::Place, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x}): no region for it")
            });
            Target::Nothing
        }
    }
}

/// The read enters the landing index (its region's entry, made at its first
/// read); its destination is returned. No target: a region of its own whose
/// bytes nothing takes.
fn enter_read(handle: u64, offset: u64, len: u64, target: Option<(Arc<Memory>, u64)>) -> *mut u8 {
    let (mem, change, from) = match target {
        Some((mem, change)) => (mem, change, offset as usize),
        None => match Memory::new(len as usize) {
            Some(mem) => (mem, u64::MAX, 0),
            None => return std::ptr::NonNull::<u8>::dangling().as_ptr(),
        },
    };
    let at = mem.at + from;
    let mut regions = lock_landings();
    let l = regions.entry(mem.at).or_insert_with(|| {
        REGIONS.fetch_add(1, Relaxed);
        Landing {
            memory: mem.clone(),
            handle,
            change,
            reads: Vec::new(),
            landed: BTreeMap::new(),
            failed: false,
        }
    });
    l.reads.push((from, from + len as usize, false));
    drop(regions);
    at as *mut u8
}

/// Every read of the handle's open change has been asked for: the change is
/// complete when they have all landed, at once if there is none.
pub fn issued(handle: u64) {
    with_mips(|m| {
        let Mips {
            entries,
            store,
            work,
            ..
        } = m;
        let r = match record_in(entries, handle) {
            Ok(r) if r.loaded.is_none() => r,
            Ok(_) => {
                return premise(Premise::OtherKind, || {
                    format!("issued({handle:#x}) of a loaded handle")
                });
            }
            Err(kind) => return premise(kind, || format!("issued({handle:#x})")),
        };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => {
                return premise(Premise::NoChange, || {
                    format!("issued({handle:#x}) with no change open")
                });
            }
        }
        advance(store, work, handle, r);
    });
    wake();
}

/// Whether a read into the handle is still to land.
pub fn reads_pending(handle: u64) -> bool {
    with_mips_ref(|m| match mip_record_ref(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// Completes `r`'s changes that are complete, oldest first, each only once
/// the one before it is: each becomes a [`Done`] for the worker.
pub(super) fn advance(store: &mut Store, work: &mut VecDeque<u64>, handle: u64, r: &mut Record) {
    let mut any = false;
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else {
            break;
        };
        if let Some(d) = complete(store, handle, r, c) {
            r.ready.push_back(d);
            any = true;
        }
    }
    if any && !r.busy {
        work.push_back(handle);
    }
}

/// What the worker does for a complete change: the subresources of its new
/// levels whose bytes landed whole.
fn complete(store: &mut Store, handle: u64, r: &mut Record, c: Change) -> Option<Done> {
    let Some(shape) = r.shape.clone() else {
        if let (Some(name), Some(image)) = (c.name, &c.found) {
            store.release(name, image);
        }
        return None;
    };
    if let Some(found) = &c.found {
        // Already shown immediately at `hand_out`: its store hold moved into
        // `r.shown.name`, so skip the redundant worker job + gate wait.
        if c.name.is_none()
            && r.shown
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(&s.image, found))
        {
            return None;
        }
        return Some(Done {
            id: c.id,
            asked: c.asked,
            completed: Instant::now(),
            first: c.first,
            new: c.new,
            region: None,
            upload: Vec::new(),
            missing: 0,
            found: c.found,
            name: c.name,
            tries: 0,
        });
    }
    let (mips, slices) = levels_slices(&shape);
    // Where each title subresource's bytes are in the region.
    let at = |sub: u32| -> Option<(u64, u64)> {
        match (&shape.shifted, r.range.shifted) {
            (Some((_, subs)), true) => {
                let (slice, level) = (sub / mips, sub % mips);
                let first = r.range.first;
                let shifted_mips = mips.checked_sub(first)?;
                subs.get((slice * shifted_mips + level.checked_sub(first)?) as usize)
                    .copied()
            }
            (None, true) if r.range.first > 0 => None,
            _ => shape
                .td
                .source
                .as_ref()?
                .subresources
                .get(sub as usize)
                .copied(),
        }
    };
    let mut upload = Vec::new();
    let mut missing = 0;
    for level in c.new.0..c.new.1.min(mips) {
        for slice in 0..slices {
            let sub = slice * mips + level;
            let ok = !c.failed
                && c.region.as_ref().is_some_and(|mem| {
                    at(sub).is_some_and(|(o, l)| {
                        l > 0
                            && (o + l) as usize <= mem.len
                            && covers(&c.landed, o as usize, (o + l) as usize)
                    })
                });
            if ok {
                upload.push(sub);
            } else {
                missing += 1;
            }
        }
    }
    if missing > 0 {
        let (new, failed) = (c.new, c.failed);
        premise(
            if failed {
                Premise::Unlanded
            } else {
                Premise::Place
            },
            || {
                format!(
                    "handle {handle:#x}: {missing} pieces of levels {}..{} it brings landed in no read whole{}: not uploaded",
                    new.0,
                    new.1,
                    if failed { " (a read failed)" } else { "" }
                )
            },
        );
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|s| s.first == c.first) {
        return None;
    }
    Some(Done {
        id: c.id,
        asked: c.asked,
        completed: Instant::now(),
        first: c.first,
        new: c.new,
        region: c.region,
        upload,
        missing,
        found: None,
        name: c.name,
        tries: 0,
    })
}
