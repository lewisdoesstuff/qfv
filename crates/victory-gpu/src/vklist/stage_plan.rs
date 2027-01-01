//! What binding a stage does, in two or three lines beside each other.
//!
//! A bind read the pipeline, its stages, the stage's layout and root views, the
//! shader, its translation, the user data and the shader's facts: some ten places
//! that lie apart, and in a dense scene a draw's shaders are seldom in the caches.
//! But all that comes out of it is a list of words and views by root slot. A
//! [`StagePlan`] is that list. A plan is kept once for all shaders that ask for
//! the same, so there are few, and the ones in use stay in the caches.
//!
//! `VICTORY_VK_STAGE_PLAN` (on; `=0`: each bind by the shader's facts, as before).
//!
//! Invariants:
//! - A plan is a function of the translation alone, and a stage's arguments are a
//!   function of its plan, the bound heaps and the roots in [`StagePlan::roots`].
//!   So where the recorder holds what one shader's plan gave, it holds what
//!   another shader with that plan would be given.
//! - A plan's view indices are those of the stage's [`RootLayout::root_views`]:
//!   both come from [`RootLayout::for_title`] of the same translation.
//! - A plan, once made, is never freed: there are as many as there are kinds of
//!   stages, each of [`StagePlan`]'s size.

use std::collections::HashSet;

use super::*;

/// The switch, read when a recording first meets a pipeline.
pub(super) fn stage_plan_on() -> bool {
    #[cfg(test)]
    if OFF.load(Relaxed) {
        return false;
    }
    crate::toggled!("VICTORY_VK_STAGE_PLAN", on)
}

/// The switch off (a test's A/B).
#[cfg(test)]
pub(super) static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The most a plan holds; a stage that asks for more has none.
const WORDS: usize = 64;
const RUNS: usize = 16;
const VIEWS: usize = 8;

/// Where a plan's words come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum From {
    /// `len` constants from `dword` on.
    Constants,
    /// A table's offset in its heap.
    Table,
    /// [`HostWord::ViewBias`].
    Bias,
    /// [`HostWord::ViewAddressLow`] and its other half, of the entry at `dword`.
    AddressLow,
    AddressHigh,
}

/// The words from `at` on, of root slot `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Run {
    dword: u32,
    at: u8,
    len: u8,
    slot: u8,
    from: From,
}

/// Root view `index` of the stage, from root slot `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct View {
    kind: RootViewKind,
    slot: u8,
    index: u8,
    biased: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[repr(C, align(64))]
pub(crate) struct StagePlan {
    /// [`stage_roots`] of the stage.
    pub(super) roots: u64,
    /// Bit `i` (`i < words`): word `i` is not written by any `Run` in
    /// `run[..runs]`, so in-place writes zero it when non-zero.
    uncovered_mask: u64,
    /// How many of each there are.
    words: u8,
    runs: u8,
    views: u8,
    view: [View; VIEWS],
    run: [Run; RUNS],
}

/// The user data of `host` as runs, in its order (`None`: some of it is none of
/// [`From`], or there is too much).
fn runs_of(user_data: &[UserData]) -> Option<Vec<Run>> {
    let mut runs: Vec<Run> = Vec::new();
    for u in user_data {
        let from = match u.root {
            RootType::Constants => From::Constants,
            RootType::Table => From::Table,
            RootType::Other(USER_VIEW_BIAS) => From::Bias,
            RootType::Other(USER_VIEW_ADDRESS) => From::AddressLow,
            RootType::Other(k) if k == USER_VIEW_ADDRESS + 1 => From::AddressHigh,
            _ => return None,
        };
        let at = u8::try_from(u.index)
            .ok()
            .filter(|&i| usize::from(i) < WORDS)?;
        if from == From::Constants
            && let Some(r) = runs.last_mut()
            && r.from == From::Constants
            && r.slot == u.slot
            && at == r.at + r.len
            && Some(u.dword) == r.dword.checked_add(u32::from(r.len))
        {
            r.len += 1;
            continue;
        }
        runs.push(Run {
            dword: u.dword,
            at,
            len: 1,
            slot: u.slot,
            from,
        });
    }
    (runs.len() <= RUNS).then_some(runs)
}

impl StagePlan {
    #[cfg(test)]
    pub(super) fn empty_for_test() -> StagePlan {
        StagePlan {
            roots: 0,
            uncovered_mask: 0,
            words: 0,
            runs: 0,
            views: 0,
            view: [View {
                kind: RootViewKind::Cbv,
                slot: 0,
                index: 0,
                biased: false,
            }; VIEWS],
            run: [Run {
                dword: 0,
                at: 0,
                len: 0,
                slot: 0,
                from: From::Constants,
            }; RUNS],
        }
    }

    /// The plan of a stage of `host`, whose facts are `facts`, or `None` for one
    /// that reads what is not of its roots and heaps, or more than a plan holds.
    pub(super) fn of(host: &HostShader, facts: &StageFacts) -> Option<&'static StagePlan> {
        Some(intern(Self::make(host, facts)?))
    }

    fn make(host: &HostShader, facts: &StageFacts) -> Option<StagePlan> {
        if facts.uses_memory || !facts.plain_views {
            return None;
        }
        let layout = RootLayout::for_title(
            &host.root_cbvs,
            &host.root_srvs,
            &host.root_uavs,
            host.user_data_dwords(),
            true,
        );
        let runs = runs_of(&host.user_data)?;
        let words = usize::try_from(layout.user_data_words).ok()?;
        if words > WORDS || facts.views.len() > VIEWS {
            return None;
        }
        let mut covered = 0u64;
        for r in &runs {
            let at = usize::from(r.at);
            let len = usize::from(r.len);
            if at + len > words {
                return None;
            }
            let run_mask = if len == 64 {
                u64::MAX
            } else {
                ((1u64 << len) - 1) << at
            };
            // Overlapping runs would need a pre-zero pass to match `words()`;
            // real shaders assign each user-data dword once.
            if covered & run_mask != 0 {
                return None;
            }
            covered |= run_mask;
        }
        let all_mask = if words == 64 {
            u64::MAX
        } else {
            (1u64 << words) - 1
        };
        let mut plan = StagePlan {
            roots: facts.roots?,
            uncovered_mask: all_mask & !covered,
            words: words as u8,
            runs: runs.len() as u8,
            views: facts.views.len() as u8,
            view: [View {
                kind: RootViewKind::Cbv,
                slot: 0,
                index: 0,
                biased: false,
            }; VIEWS],
            run: [Run {
                dword: 0,
                at: 0,
                len: 0,
                slot: 0,
                from: From::Constants,
            }; RUNS],
        };
        for (to, v) in plan.view.iter_mut().zip(facts.views.iter()) {
            if v.special && v.slot != SLOT_STRIDES {
                return None;
            }
            *to = View {
                kind: v.kind,
                slot: v.slot,
                index: u8::try_from(view_index(&layout, v.slot, v.kind)?).ok()?,
                biased: v.biased,
            };
        }
        plan.run[..runs.len()].copy_from_slice(&runs);
        Some(plan)
    }

    /// Whether the plan's view indices and word count are those of `layout`.
    pub(super) fn is_of(&self, layout: &RootLayout) -> bool {
        u32::from(self.words) == layout.user_data_words
            && self
                .views()
                .iter()
                .all(|v| view_index(layout, v.slot, v.kind) == Some(u32::from(v.index)))
    }

    #[inline]
    fn views(&self) -> &[View] {
        &self.view[..usize::from(self.views).min(VIEWS)]
    }

    /// Calls `f(slot, dword, user_word_at, len)` for every `From::Constants`
    /// run in this plan. Returns `false` if any run's `dword` exceeds
    /// `u16::MAX`.
    #[cfg(test)]
    #[allow(dead_code)]
    #[inline]
    pub(super) fn for_each_const_run(&self, mut f: impl FnMut(u8, u16, u8, u8)) -> bool {
        for r in &self.run[..usize::from(self.runs).min(RUNS)] {
            if r.from == From::Constants {
                let Ok(dword) = u16::try_from(r.dword) else {
                    return false;
                };
                f(r.slot, dword, r.at, r.len);
            }
        }
        true
    }

    /// Walks every run and root view in this plan, classifying each entry for
    /// [`DrawFastPath`].
    #[inline]
    pub(super) fn for_each_fast_run(&self, mut f: impl FnMut(FastRun)) -> bool {
        for r in &self.run[..usize::from(self.runs).min(RUNS)] {
            match r.from {
                From::Constants => {
                    let Ok(dword) = u16::try_from(r.dword) else {
                        return false;
                    };
                    f(FastRun::Const(r.slot, dword, r.at, r.len));
                }
                From::Table => f(FastRun::Table(r.slot, r.at)),
                From::Bias => f(FastRun::Bias(r.slot, r.at)),
                From::AddressLow | From::AddressHigh => f(FastRun::Other(r.slot)),
            }
        }
        for v in self.views() {
            if v.slot != SLOT_STRIDES {
                f(FastRun::View(v.slot, v.index, v.kind, v.biased));
            }
        }
        true
    }
}

/// Classification of a [`StagePlan`] entry for [`DrawFastPath`].
#[derive(Clone, Copy, Debug)]
pub(super) enum FastRun {
    Const(u8, u16, u8, u8),
    Table(u8, u8),
    Bias(u8, u8),
    View(u8, u8, RootViewKind, bool),
    Other(u8),
}

impl StagePlan {
    /// The stage's user-data words from `roots`, into `out` (as
    /// [`user_words_into`] gives them). `heap_start` and `buffer_address` as there.
    #[cfg(test)]
    #[inline]
    pub(super) fn words(
        &self,
        out: &mut Words,
        roots: &[Root],
        heap_start: impl Fn(u64) -> Option<u64>,
        buffer_address: impl Fn(u64) -> Option<u64>,
    ) {
        out.clear(usize::from(self.words));
        for r in &self.run[..usize::from(self.runs).min(RUNS)] {
            let root = roots.get(usize::from(r.slot));
            let at = usize::from(r.at);
            let Words {
                words,
                unset,
                outside,
                no_address,
                ..
            } = &mut *out;
            let Some(to) = words.get_mut(at..at + usize::from(r.len)) else {
                continue;
            };
            match (r.from, root) {
                (From::Constants, Some(Root::Constants(c))) => {
                    // (Past the constants that are set: 0, as cleared.)
                    let from = c.get(r.dword as usize..).unwrap_or_default();
                    let n = to.len().min(from.len());
                    to[..n].copy_from_slice(&from[..n]);
                }
                (From::Table, Some(&Root::Table(handle))) => match heap_start(handle) {
                    Some(start) => to[0] = handle.wrapping_sub(start) as u32,
                    None => *outside += 1,
                },
                (From::Constants | From::Table, _) => *unset += u32::from(r.len),
                (From::Bias, Some(&Root::View(address))) => to[0] = view_bias(address),
                (From::Bias, _) => {}
                (From::AddressLow | From::AddressHigh, _) => {
                    let address = match root {
                        Some(&Root::Table(table)) => {
                            buffer_address(table + u64::from(r.dword) * 4).unwrap_or(0)
                        }
                        _ => 0,
                    };
                    *no_address += u32::from(address == 0);
                    to[0] = if r.from == From::AddressLow {
                        address as u32
                    } else {
                        (address >> 32) as u32
                    };
                }
            }
        }
    }

    /// Writes the stage's user-data words directly into `dst` (at least
    /// `self.words` elements) with inline dirty detection, eliminating the
    /// intermediate `Side::words` buffer copy/compare.
    ///
    /// Returns `(dirty, unset, outside, no_address)` where `dirty` is true iff
    /// any word in `dst[..self.words]` changed.
    #[inline]
    pub(super) fn write_into(
        &self,
        dst: &mut [u32],
        roots: &[Root],
        heap_start: impl Fn(u64) -> Option<u64>,
        buffer_address: impl Fn(u64) -> Option<u64>,
    ) -> (bool, u32, u32, u32) {
        let mut dirty = false;
        let mut unset = 0u32;
        let mut outside = 0u32;
        let mut no_address = 0u32;

        // Zero any word indices in `0..self.words` not written by any `Run`.
        let mut unc = self.uncovered_mask;
        while unc != 0 {
            let idx = unc.trailing_zeros() as usize;
            unc &= unc - 1;
            if let Some(slot) = dst.get_mut(idx)
                && *slot != 0
            {
                *slot = 0;
                dirty = true;
            }
        }

        for r in &self.run[..usize::from(self.runs).min(RUNS)] {
            let root = roots.get(usize::from(r.slot));
            let at = usize::from(r.at);
            let Some(to) = dst.get_mut(at..at + usize::from(r.len)) else {
                continue;
            };
            match (r.from, root) {
                (From::Constants, Some(Root::Constants(c))) => {
                    let from = c.get(r.dword as usize..).unwrap_or_default();
                    let n = to.len().min(from.len());
                    if to[..n] != from[..n] {
                        to[..n].copy_from_slice(&from[..n]);
                        dirty = true;
                    }
                    // Past the constants that are set: 0, matching `out.clear`.
                    for w in &mut to[n..] {
                        if *w != 0 {
                            *w = 0;
                            dirty = true;
                        }
                    }
                }
                (From::Table, Some(&Root::Table(handle))) => match heap_start(handle) {
                    Some(start) => {
                        let val = handle.wrapping_sub(start) as u32;
                        if to[0] != val {
                            to[0] = val;
                            dirty = true;
                        }
                    }
                    None => {
                        outside += 1;
                        if to[0] != 0 {
                            to[0] = 0;
                            dirty = true;
                        }
                    }
                },
                (From::Constants | From::Table, _) => {
                    unset += u32::from(r.len);
                    for w in to {
                        if *w != 0 {
                            *w = 0;
                            dirty = true;
                        }
                    }
                }
                (From::Bias, Some(&Root::View(address))) => {
                    let val = view_bias(address);
                    if to[0] != val {
                        to[0] = val;
                        dirty = true;
                    }
                }
                (From::Bias, _) => {
                    if to[0] != 0 {
                        to[0] = 0;
                        dirty = true;
                    }
                }
                (From::AddressLow | From::AddressHigh, _) => {
                    let address = match root {
                        Some(&Root::Table(table)) => {
                            buffer_address(table + u64::from(r.dword) * 4).unwrap_or(0)
                        }
                        _ => 0,
                    };
                    no_address += u32::from(address == 0);
                    let val = if r.from == From::AddressLow {
                        address as u32
                    } else {
                        (address >> 32) as u32
                    };
                    if to[0] != val {
                        to[0] = val;
                        dirty = true;
                    }
                }
            }
        }
        (dirty, unset, outside, no_address)
    }
}

/// The one plan equal to `plan`.
fn intern(plan: StagePlan) -> &'static StagePlan {
    static ALL: std::sync::Mutex<Option<HashSet<&'static StagePlan>>> = std::sync::Mutex::new(None);
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(HashSet::new);
    if let Some(p) = all.get(&plan) {
        return p;
    }
    let p: &'static StagePlan = Box::leak(Box::new(plan));
    all.insert(p);
    p
}

impl Args<'_> {
    /// [`Args::bind_stage`] of a stage with a plan. `shader`: the stage's, asked
    /// for only where a view lies in no known buffer.
    pub(super) fn bind_plan<'s>(
        &mut self,
        snap: &mut Arc<AddrTable>,
        rec: &mut Recorder,
        stage: Stage,
        plan: &StagePlan,
        shader: impl Fn() -> &'s str,
    ) {
        let heap_ranges = self.heap_ranges;
        let words_len = usize::from(plan.words);
        if words_len > 0 {
            let (unset, outside, no_address) =
                rec.update_user_data_in_place(self.bind, stage, words_len, |dst| {
                    let (dirty, unset, outside, no_address) = plan.write_into(
                        dst,
                        self.roots,
                        |h| Self::heap_start_in(heap_ranges, h),
                        Self::buffer_address,
                    );
                    (dirty, (unset, outside, no_address))
                });
            Self::note_missing_counts(self.counts, &self.missed, unset, outside, no_address, 0);
        }
        self.planned.set(self.planned.get() + 1);
        let views = plan.views();
        if !views.is_empty() {
            let sparse_dup = crate::vk_tex::sparse_dup::on();
            let (mut snap_seq, buffers_gen) =
                if self.view_cache.is_some() && rec.is_quiet() && !sparse_dup {
                    (snap.seq(), crate::title_buffers::generation())
                } else {
                    (0, 0)
                };
            for v in views {
                let index = u32::from(v.index);
                if v.slot == SLOT_STRIDES {
                    let strides = &self.b.strides;
                    let (at, bytes) = (strides.address, strides.bytes());
                    rec.set_root_view_range(self.bind, stage, index, at, bytes);
                    continue;
                }
                self.bind_view_with_gens(
                    snap,
                    rec,
                    stage,
                    index,
                    v.slot,
                    v.kind,
                    v.biased,
                    &shader,
                    &mut snap_seq,
                    buffers_gen,
                    sparse_dup,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests;
