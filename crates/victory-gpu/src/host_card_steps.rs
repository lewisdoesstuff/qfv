//! Title buffer copies that read title memory flights in the air write,
//! done on the card behind the flights instead of on the CPU after a wait
//! for them (`VICTORY_CARD_COPIES`, on by default since base30m; `=0` off). Narrowed from
//! AvatarManz's `VICTORY_CARD_STEPS` (cc03ecbc, stage 2), copies only.
//!
//! Why: one title copy of 2 KiB a frame (0xdc07ea000+0x800 in runs 309 and
//! 313, to a new place each frame) reads bytes a pass of an earlier
//! submission writes on the card. Done on the CPU it has to wait until the
//! flights ahead have run, been copied back and landed (`relay_wait`): the
//! submitting thread stood ~11 ms a frame while the card drained, then the
//! card stood idle while the thread caught up (run 313's timeline). The
//! bytes really change (77-85 % of the waits, `fill_check`), so reading
//! ahead (`fill_ahead`) is no answer.
//!
//! What is done: a list of ours goes to the card in front of the
//! submission's lists, in the same call. It copies the bytes from the host
//! copy the flights write into a buffer of ours, and from there into the
//! destination's host copy. The CPU leaves the copy out.
//!
//! Why that is the value the CPU would have copied after the wait. After
//! the wait title memory holds, for every byte read, what the title wrote,
//! or what the last of the flights that wrote it wrote. The host copy on
//! the card holds the same when our list runs: every flight that may write
//! one of these bytes writes this same host copy ([`holder`]: a write
//! through another host copy, a read-back or a value written behind a
//! flight there, and the old wait is taken), they are all ahead of our
//! list on the queue, and the title's own bytes are brought up to date by
//! a refresh step of our list, prepared like any other list's (under
//! flights' declared writes: `stale_under_flights`, which settles if it
//! cannot). Nothing of this submission writes these bytes ahead of our
//! list: its steps run before all its lists either way, and [`plan`]
//! refuses when another step writes what is read, or when the
//! submission's own shaders declare a write of either side ahead of the
//! copy (on the CPU such a copy is held past the run, `Batch::hold`).
//!
//! For the destination our list declares a shader write, exactly the bytes
//! copied, after a refresh of them: from there on it is what any shader's
//! write is. The relay compares, and puts what changed into title memory
//! before the title is told anything of this flight. Later submissions'
//! CPU steps that read it find it declared and wait. Refused: another step
//! of the submission reads or writes the destination on the CPU, or a
//! refresh brings another host copy of it up to date ([`plan`],
//! [`elsewhere`]). While such a copy is in the air a submission that
//! refreshes another host copy of its destination, or reads it in a host
//! step, waits for it ([`copied_read`]).
//!
//! Only with the relay's second stage (`relay_exact`).

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// Whether the switch is on (`VICTORY_CARD_COPIES`, on by default since
/// base30m after run 335: the "title memory read" settle 4.6 ms -> 0,
/// 0.5 copies a frame done on the card, none refused; `=0` off).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_CARD_COPIES").is_none_or(|v| v != "0");
        if on {
            tracing::info!(
                "title buffer copies that read what flights write: done on the card behind them (VICTORY_CARD_COPIES; =0 off)"
            );
        }
        on
    })
}

/// The bytes of our buffer between reading and writing: what one
/// submission may do this way.
const BETWEEN: u64 = 1 << 20;

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

impl Writer {
    fn again(&self) -> Writer {
        Writer {
            shadow: self.shadow.clone(),
            ..*self
        }
    }
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                out.extend(flight.texture_back_ranges.iter().map(|&(from, to)| Writer {
                    shadow: None,
                    from,
                    to,
                    copy: false,
                }));
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Copy(held) => out.extend(held_places(std::slice::from_ref(held)).map(
                |(from, to)| Writer {
                    shadow: None,
                    from,
                    to,
                    copy: false,
                },
            )),
            Late::Signal(..) => {}
        }
    }
    out
}

/// The destinations of copies done here that have not landed.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if !on() {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(Writer::again);
    flying.flat_map(Taken::copied).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a host step (`Step::Host`): that reads title memory, where
/// the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies.iter().any(|w| {
                w.from < *at + *len
                    && *at < w.to
                    && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))
            }),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            _ => false,
        })
    })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy {
        dst: usize,
        src: usize,
        len: usize,
        asked: bool,
    },
    /// A fill of upload memory (it reads title memory).
    Fill { src: usize, len: usize, asked: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh {
        shadow: usize,
        from: usize,
        to: usize,
    },
    /// The submission's shaders write there (declared).
    GpuWrite { from: usize, to: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The copies of `does` (by place) to be done on the card: all that are
/// asked for, or why not. Our list does them all in front of the
/// submission's, every read before every write, so that is right only if no
/// step, asked for or not, writes what one of them reads or writes, no CPU
/// step reads what one of them writes, and no shader write of the
/// submission declared ahead of one meets what it reads or writes.
fn plan(does: &[Does]) -> Result<Vec<usize>, &'static str> {
    let mut asked = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads what flights write"),
            Does::Fill { asked: true, .. } => return Err("a fill reads what flights write"),
            Does::Copy { asked: true, .. } => asked.push(i),
            _ => {}
        }
    }
    for &i in &asked {
        let Does::Copy { dst, src, len, .. } = does[i] else {
            continue;
        };
        let (src, dst) = ((src, src + len), (dst, dst + len));
        for (k, d) in does.iter().enumerate() {
            let (read, written) = match *d {
                Does::Copy { dst, src, len, .. } => {
                    (Some((src, src + len)), Some((dst, dst + len)))
                }
                Does::Fill { src, len, .. } => (Some((src, src + len)), None),
                Does::Read { from, to, .. } => (Some((from, to)), None),
                Does::GpuWrite { from, to } => {
                    if k < i && (meet((from, to), src) || meet((from, to), dst)) {
                        return Err("the submission's shaders write it ahead of the copy");
                    }
                    (None, None)
                }
                Does::Refresh { .. } | Does::Run => (None, None),
            };
            if written.is_some_and(|w| meet(w, src)) {
                return Err("a copy of the submission writes what it reads");
            }
            if k != i && written.is_some_and(|w| meet(w, dst)) {
                return Err("another copy of the submission writes what it writes");
            }
            if read.is_some_and(|r| meet(r, dst)) {
                return Err("a step of the submission reads what it writes");
            }
        }
    }
    Ok(asked)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh {
            shadow: s,
            from: a,
            to: b,
        } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => {
                return Err("a read-back, a held copy or a value behind a flight is written there");
            }
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => {
                return Err("flights write it through two host copies");
            }
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if !shadow.card_writable() || (from as u64) < start || to as u64 > start + len {
        return Err("no host copy the card can write holds all of it");
    }
    Ok(shadow)
}

/// Whether every page of `[from, to)` can be read.
fn mapped(from: usize, to: usize) -> bool {
    let mut bytes = vec![0u8; to - from];
    read_into(from as *const u8, &mut bytes)
}

/// A copy done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    to: (Arc<Shadow>, usize),
}

/// Records what [`on`] describes into `list` (open): `reads` are copied
/// into `between` (source, offset in it, offset in `between`, bytes), then
/// `writes` out of it (destination, offset in it, offset in `between`,
/// bytes). Every buffer is left in the common state, as the submission's
/// lists expect them.
fn record(
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, list) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !list.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                list.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let mut barriers = vec![transition(between, dest, source)];
    barriers.extend(
        sources
            .iter()
            .map(|b| transition(b, source, if both(b) { dest } else { common })),
    );
    let mut done: Vec<D3D12_RESOURCE_BARRIER> =
        dests.iter().map(|b| transition(b, dest, common)).collect();
    done.push(transition(between, source, common));
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        // C4-3: what shaders wrote through the page table, seen through the
        // copies' own buffers.
        crate::c4read::alias_barrier(list);
        // What earlier lists' shaders wrote, first.
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        list.ResourceBarrier(&done);
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    list: HostList,
    between: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// Since the last frame-rate line: copies done on the card, their bytes,
/// submissions that waited instead (refused by a check), and submissions
/// taken.
static DONE: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What [`Host::card_copies`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (their
/// list by address, their place in it).
pub(super) struct Taken {
    own: Own,
    steps: std::collections::HashSet<(usize, usize)>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is done by this.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    fn copied(&self) -> impl Iterator<Item = Writer> + '_ {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        POOL.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(self.own);
    }
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is title copies that read what they write, and all of them can
    /// be done on the card ([`on`]), the list that does them. `None` if
    /// nothing is in the way or the old wait is due. Under the submission
    /// lock.
    pub(super) fn card_copies(&self, runs: &[&HostList]) -> Option<Taken> {
        if !on() || !relay_exact() {
            return None;
        }
        let (written, copies) = {
            let line = line();
            if line.written.is_empty() {
                return None;
            }
            (line.written.clone(), copies(&line))
        };
        blocked_by(&written, runs, false)?;
        let taken = if copied_read(&copies, runs) {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_copies(&written, runs)
        };
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                DONE[2].fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                refused(why);
                let _ = why;
                None
            }
        }
    }

    fn take_copies(
        &self,
        written: &[(usize, usize)],
        runs: &[&HostList],
    ) -> Result<Option<Taken>, &'static str> {
        let mut does = Vec::new();
        // Which step each is. One list's lock at a time: a submission may
        // name a list twice.
        let mut steps = Vec::new();
        // Reads that go ahead of the flights (`fill_ahead`), as
        // `blocked_by` notes them when it lets them.
        let mut ahead = Vec::new();
        for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                does.push(match step {
                    &Step::Copy(dst, src, len) => {
                        let into = touches(written, dst, dst + len);
                        let from = touches(written, src, src + len);
                        let asked = into || (from && !fill_ahead::ahead(src, len));
                        if from && !asked {
                            ahead.push((src, len));
                        }
                        Does::Copy {
                            dst,
                            src,
                            len,
                            asked,
                        }
                    }
                    &Step::Fill(_, src, len) => {
                        let from = touches(written, src, src + len);
                        let asked = from && !fill_ahead::ahead(src, len);
                        if from && !asked {
                            ahead.push((src, len));
                        }
                        Does::Fill { src, len, asked }
                    }
                    Step::Texture(staging) => {
                        let (at, len) = staging.memory();
                        Does::Read {
                            from: at,
                            to: at + len,
                            asked: touches(written, at, at + len),
                        }
                    }
                    &Step::Host(_, (from, to)) if from < to => Does::Read {
                        from,
                        to,
                        asked: false,
                    },
                    Step::Refresh(shadow, at, len) => Does::Refresh {
                        shadow: Arc::as_ptr(shadow) as usize,
                        from: *at,
                        to: *at + *len,
                    },
                    &Step::GpuWrite(_, at, len) => Does::GpuWrite {
                        from: at,
                        to: at + len,
                    },
                    Step::Run(_) => Does::Run,
                    Step::Host(..) => continue,
                });
                steps.push((std::ptr::from_ref::<HostList>(list) as usize, i));
            }
        }
        let chosen = plan(&does)?;
        if chosen.is_empty() {
            return Ok(None);
        }
        let writers = {
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(Writer::again));
            all
        };
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        let mut at = 0u64;
        for &i in &chosen {
            let Does::Copy { dst, src, len, .. } = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to copy");
            }
            if at + len as u64 > BETWEEN {
                return Err("too much at once");
            }
            let from = holder(&writers, src, src + len)?;
            if !mapped(src, src + len) {
                return Err("not all of what it reads is mapped");
            }
            let to = holder(&writers, dst, dst + len)?;
            if elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len) {
                return Err("another host copy of what it writes is refreshed");
            }
            if !mapped(dst, dst + len) {
                return Err("not all of what it writes is mapped");
            }
            ops.push(Op {
                from: (from, src),
                len,
                at,
                to: (to, dst),
            });
            at = (at + len as u64).next_multiple_of(256);
        }
        let Some(own) = self.own_list() else {
            return Err("no host list or buffer for it");
        };
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut copied = Vec::new();
        // First every refresh, then the write: the bytes compared with are
        // the title's.
        for op in &ops {
            let (from, src) = (&op.from.0, op.from.1 as u64);
            let (to, dst) = (&op.to.0, op.to.1 as u64);
            from.refresh(&own.list, src, op.len as u64);
            reads.push((&from.buffer, from.offset(src), op.at, op.len as u64));
            to.refresh(&own.list, dst, op.len as u64);
            writes.push((&to.buffer, to.offset(dst), op.at, op.len as u64));
        }
        for op in &ops {
            let (to, dst) = (&op.to.0, op.to.1);
            to.gpu_writes(&own.list, dst as u64, op.len as u64);
            copied.push((to.clone(), dst, dst + op.len));
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| {
            format!(
                "{} title copies done on the card, {at} bytes (VICTORY_CARD_COPIES)",
                ops.len()
            )
        });
        record(&own.list.list, &own.between, &reads, &writes);
        own.list.close();
        // The reads that go ahead are checked when the flights land, as
        // with the old way.
        {
            let mut noted = fill_ahead::Batch::new(true);
            for (src, len) in ahead {
                noted.read(src, len);
            }
        }
        DONE[3].fetch_add(1, Ordering::Relaxed);
        for op in &ops {
            DONE[0].fetch_add(1, Ordering::Relaxed);
            DONE[1].fetch_add(op.len as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            noted(op);
        }
        Ok(Some(Taken {
            own,
            steps: chosen.iter().map(|&i| steps[i]).collect(),
            copied,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer(BETWEEN)?;
        name(&between, || "title copies done on the card".into());
        let list = self.new_list().ok()?;
        Some(Own { list, between })
    }
}

/// Diagnostics: the copies done on the card since the last frame-rate
/// line, by bytes, host copy read and host copy written (start and
/// length): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);
/// Diagnostics: why submissions were left to the wait, since the last line.
#[cfg(feature = "diagnostics")]
static REFUSED: Mutex<Option<std::collections::HashMap<&'static str, u64>>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(op: &Op) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let e = noted
        .get_or_insert_with(Default::default)
        .entry((op.len, op.from.0.span(), op.to.0.span()))
        .or_default();
    *e = (e.0 + 1, op.from.1, op.to.1);
}

#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *REFUSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .entry(why)
        .or_default() += 1;
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if !on() {
        return;
    }
    let d: Vec<f64> = DONE
        .iter()
        .map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "title copies done on the card instead of waiting for flights, per frame (VICTORY_CARD_COPIES): {:.2} copies, {:.1} KB, \
         in {:.2} submissions; {:.2} submissions refused and waited",
        d[0],
        d[1] / 1024.0,
        d[3],
        d[2],
    );
    #[cfg(feature = "diagnostics")]
    {
        let refused = REFUSED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let mut refused: Vec<_> = refused.into_iter().collect();
        refused.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
        if !refused.is_empty() {
            let text: Vec<String> = refused
                .iter()
                .map(|(why, n)| format!("{why} {:.2}", *n as f64 / frames))
                .collect();
            tracing::info!(
                "title copies left to the wait, per frame, by why: {}",
                text.join("; ")
            );
        }
        let noted = NOTED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            tracing::info!(
                "done on the card, per frame: {:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                 to that of {:#x}+{:#x} (last {dst:#x})",
                n as f64 / frames,
                from.0,
                from.1,
                to.0,
                to.1
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy {
            dst,
            src,
            len,
            asked,
        }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked }
    }

    /// Only copies that are asked for are taken, all of them, and a step
    /// that stands in none of their ways changes nothing.
    #[test]
    fn copies_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, false),
            Does::Refresh {
                shadow: 1,
                from: 0,
                to: 9000,
            },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read {
                from: 3100,
                to: 4000,
                asked: false,
            },
            copy(7000, 8000, 50, true),
            Does::GpuWrite {
                from: 3000,
                to: 3100,
            },
        ];
        assert_eq!(plan(&does), Ok(vec![3, 6]));
        assert_eq!(plan(&[copy(0, 64, 8, false)]), Ok(vec![]));
    }

    /// Everything that could make the card's order another than the CPU's
    /// refuses the lot, wherever in the submission it stands.
    #[test]
    fn steps_in_one_anothers_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        let refused = |other: Does| {
            assert!(plan(&[taken, other]).is_err(), "{other:?} after");
            assert!(plan(&[other, taken]).is_err(), "{other:?} before");
        };
        for asked in [false, true] {
            // Writes what it reads.
            refused(copy(5099, 9000, 1, asked));
            // Writes what it writes.
            refused(copy(999, 9000, 2, asked));
            // Reads what it writes.
            refused(copy(7000, 1050, 10, asked));
            refused(Does::Read {
                from: 900,
                to: 1001,
                asked: false,
            });
        }
        refused(fill(1099, 64, false));
        refused(Does::Run);
        // A texture or a fill that itself waits for flights.
        refused(Does::Read {
            from: 1,
            to: 2,
            asked: true,
        });
        refused(fill(1, 1, true));
        // Into itself, and the same list twice.
        assert!(plan(&[copy(1000, 1050, 100, true)]).is_err());
        assert!(plan(&[taken, taken]).is_err());
        // Ends that touch are apart.
        assert!(
            plan(&[
                taken,
                copy(900, 9000, 100, false),
                copy(1100, 9000, 5, false),
                copy(4900, 9000, 100, false)
            ])
            .is_ok()
        );
    }

    /// The submission's shaders declared ahead of the copy, on either of its
    /// sides: the CPU would hold it past the run (`Batch::hold`). Behind the
    /// copy they come after it either way.
    #[test]
    fn shader_writes_ahead_of_a_copy_refuse_it() {
        let taken = copy(1000, 5000, 100, true);
        assert!(
            plan(&[
                Does::GpuWrite {
                    from: 5050,
                    to: 5060
                },
                taken
            ])
            .is_err()
        );
        assert!(
            plan(&[
                Does::GpuWrite {
                    from: 900,
                    to: 1001
                },
                taken
            ])
            .is_err()
        );
        assert_eq!(
            plan(&[
                taken,
                Does::GpuWrite {
                    from: 5050,
                    to: 5060
                }
            ]),
            Ok(vec![0])
        );
        assert_eq!(
            plan(&[
                taken,
                Does::GpuWrite {
                    from: 900,
                    to: 1001
                }
            ]),
            Ok(vec![0])
        );
        assert_eq!(
            plan(&[Does::GpuWrite { from: 0, to: 1000 }, taken]),
            Ok(vec![1])
        );
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh {
            shadow: 7,
            from: 100,
            to: 200,
        }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, a held copy or a read-back is in no
    /// host copy before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer {
            shadow: None,
            from: 100,
            to: 108,
            copy: false,
        }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn gpu_the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) = unsafe {
            (
                std::slice::from_raw_parts_mut(a_data, 1 << 16),
                std::slice::from_raw_parts_mut(b_data, 1 << 16),
            )
        };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list().unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            &own.list.list,
            &own.between,
            &[
                (&a, 33, 0, 100),
                (&a, 2000, 256, 100),
                (&a, 5001, 512, 7),
                (&a, 9, 1024, 4),
            ],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(out_data, 4) },
            &was[9..13]
        );
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        // As the landing does: its next use records anew.
        POOL.lock().unwrap().push(own);
        let own = host.own_list().unwrap();
        own.list.close();
    }
}
