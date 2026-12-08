//! Capture: the state machine, the per-thread call buffers, the live-object
//! table and list histories, and the writer thread (`trace` explains the
//! phases).
//!
//! **A call record** (`Kind::Call`, `Kind::Object`): `seq u64, tid u16,
//! method u16, this u32 (object id), flags u8`, then the method's arguments
//! as `trace::methods` writes them, then what the call handed back (a new
//! object's id, an address) where the method has that.
//!
//! **Ids.** Every object of ours the title holds gets an id at its creation
//! (1 is the device); a released object's address may be reused, its id
//! never is. [`id_of`] looks an address up (`UNKNOWN` for one never seen).
//!
//! **Where a call goes.** [`enter`] takes a seq (a global counter: the
//! replay's order) and writes the head; the method's shim writes its
//! arguments; [`leave`] files it: before the window a list's calls are kept
//! as its history since its reset (the prologue, if the list is still open
//! when the window starts), creations go into the live table, a few state
//! calls are kept; within the window every call goes into its thread's
//! buffer, drained to the writer at each present.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, Instant};

use super::format::{self, Enc, Kind, Packed};
use super::methods as m;
use super::{DISCOVERY, DONE, HISTORY, STATE, WINDOW, state};
use crate::object::This;

/// The device's id.
pub(crate) const DEVICE_ID: u32 = 1;
/// An object we never saw made (counted; the replay passes null).
pub(crate) const UNKNOWN: u32 = u32::MAX;

/// Call flags.
pub(crate) const PROLOGUE: u8 = 1;
pub(crate) const STATE_CALL: u8 = 2;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---- ids ----------------------------------------------------------------

static IDS: OnceLock<RwLock<HashMap<usize, u32>>> = OnceLock::new();
static NEXT_ID: AtomicU32 = AtomicU32::new(2);
static UNKNOWNS: AtomicU64 = AtomicU64::new(0);

fn ids() -> &'static RwLock<HashMap<usize, u32>> {
    IDS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// The id of object `p` (0 for null).
pub(crate) fn id_of(p: This) -> u32 {
    if p.is_null() {
        return 0;
    }
    if p == crate::device::device() {
        return DEVICE_ID;
    }
    match ids()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(p as usize))
    {
        Some(&id) => id,
        None => {
            let n = UNKNOWNS.fetch_add(1, Relaxed);
            if n < 8 {
                tracing::warn!(object = ?p, "trace: an object never seen made is named (its id is unknown)");
            }
            UNKNOWN
        }
    }
}

// ---- threads and seq ------------------------------------------------------

static SEQ: AtomicU64 = AtomicU64::new(1);
static NEXT_TID: AtomicU32 = AtomicU32::new(1);
type Buf = Arc<Mutex<Vec<u8>>>;
static BUFS: Mutex<Vec<Buf>> = Mutex::new(Vec::new());

thread_local! {
    static TID: Cell<u16> = const { Cell::new(0) };
    static TBUF: std::cell::OnceCell<Buf> = const { std::cell::OnceCell::new() };
}

fn tid() -> u16 {
    TID.with(|t| {
        if t.get() == 0 {
            t.set(NEXT_TID.fetch_add(1, Relaxed).min(u32::from(u16::MAX)) as u16);
        }
        t.get()
    })
}

fn with_buf(f: impl FnOnce(&mut Vec<u8>)) {
    TBUF.with(|b| {
        let buf = b.get_or_init(|| {
            let buf: Buf = Arc::new(Mutex::new(Vec::with_capacity(1 << 20)));
            lock(&BUFS).push(buf.clone());
            buf
        });
        f(&mut lock(buf));
    });
}

/// Everything the threads' buffers hold now.
fn drain_bufs() -> Vec<u8> {
    let bufs = lock(&BUFS).clone();
    let mut all = Vec::new();
    for b in bufs {
        let mut b = lock(&b);
        all.extend_from_slice(&b);
        b.clear();
    }
    all
}

// ---- one call -------------------------------------------------------------

/// A call being recorded: its head is written; the shim adds its
/// arguments to `e`.
pub(crate) struct Call {
    pub(crate) e: Enc,
    pub(crate) seq: u64,
    pub(crate) method: u16,
    this: usize,
}

/// A call starts (`None`: nothing is recorded now).
#[inline]
pub(crate) fn enter(this: This, method: u16) -> Option<Call> {
    let st = state();
    if !(HISTORY..=WINDOW).contains(&st) {
        return None;
    }
    if st == WINDOW && samples_counters(method) {
        sample_counters();
    }
    if st == WINDOW && matches!(method, m::Q_EXECUTE | m::Q_EXECUTE_X) {
        desc_sync();
    }
    let seq = SEQ.fetch_add(1, Relaxed);
    let mut e = Enc::with_capacity(48);
    e.u64(seq).u16(tid()).u16(method).u32(id_of(this)).u8(0);
    Some(Call {
        e,
        seq,
        method,
        this: this as usize,
    })
}

/// The flags byte's place in a call's head.
const FLAGS_AT: usize = 8 + 2 + 2 + 4;

fn set_flags(e: &mut Enc, flags: u8) {
    e.0[FLAGS_AT] = flags;
}

/// A call is done: filed where the phase says.
pub(crate) fn leave(c: Call) {
    if matches!(c.method, m::L_WAIT_VALUE | m::L_WAIT_VALUE64)
        && let Some(b) = c.e.0.get(FLAGS_AT + 1..FLAGS_AT + 9)
    {
        note_counter(
            u64::from_le_bytes(b.try_into().expect("8 bytes")),
            c.method == m::L_WAIT_VALUE64,
        );
    }
    if m::is_list_method(c.method) {
        leave_list(c);
        return;
    }
    let st = state();
    if st == WINDOW {
        window(c);
        return;
    }
    // Before the window: what the replay needs of the state.
    match c.method {
        m::Q_SIGNAL | m::Q_SIGNAL2 | m::F_SIGNAL => note_signal(&c),
        m::D_SET_INTERVAL | m::D_SCHEDULE | m::D_REGISTER_POOL | m::D_UNREGISTER_POOL => {
            let mut c = c;
            set_flags(&mut c.e, STATE_CALL);
            lock(&STATE_CALLS).push((c.seq, c.e.0));
        }
        _ => {}
    }
}

/// A list's call (its shim's `this` is the list).
fn leave_list(c: Call) {
    let hist = lists()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&c.this)
        .cloned();
    let Some(hist) = hist else {
        // A list never seen made: only the window can use it.
        if state() == WINDOW {
            window(c);
        }
        return;
    };
    let mut h = lock(&hist);
    if h.cut {
        drop(h);
        if state() == WINDOW {
            window(c);
        }
        return;
    }
    match c.method {
        m::L_RESET | m::L_RESET_X => {
            h.buf.clear();
            h.open = true;
        }
        m::L_CLOSE => {
            // A closed list needs no prologue; its recording is kept whole
            // (the replay records it again at its start).
            format::put_record(&mut h.buf, Kind::Call, &c.e.0);
            h.last = std::mem::take(&mut h.buf);
            h.open = false;
            return;
        }
        _ => {}
    }
    h.calls += 1;
    format::put_record(&mut h.buf, Kind::Call, &c.e.0);
}

/// Records a call of the window into its thread's buffer.
fn window(c: Call) {
    if !m::is_list_method(c.method) && c.seq <= START_SEQ.load(Relaxed) {
        return;
    }
    let end = END_SEQ.load(Relaxed);
    if end != 0 && c.seq > end {
        return;
    }
    with_buf(|b| format::put_record(b, Kind::Call, &c.e.0));
    WINDOW_CALLS.fetch_add(1, Relaxed);
}

// ---- counters -------------------------------------------------------------

/// Memory the title's lists wait on, and the fences' slots: `(wide, the
/// value last seen)`. The title's CPU writes them (a fence's value, a
/// counter a queue waits for) at points within a frame that the replay
/// must keep: a frame's memory changes come at its start, and a counter
/// set that early let queues run ahead of the work they wait for (12-08:
/// the replay lost the device at frame 5 whenever counters came early).
static COUNTERS: Mutex<BTreeMap<u64, (bool, u64)>> = Mutex::new(BTreeMap::new());

/// A counter at `at` (a list waits on it, or a fence lives there).
pub(crate) fn note_counter(at: u64, wide: bool) {
    if at == 0 {
        return;
    }
    let mut c = lock(&COUNTERS);
    if let Some(e) = c.get_mut(&at) {
        e.0 |= wide;
        return;
    }
    let v = read_value(at, wide).unwrap_or(0);
    c.insert(at, (wide, v));
}

/// Queue and fence calls look at the counters first.
fn samples_counters(method: u16) -> bool {
    matches!(
        method,
        m::Q_EXECUTE
            | m::Q_EXECUTE_X
            | m::Q_SIGNAL
            | m::Q_SIGNAL2
            | m::Q_WAIT
            | m::Q_PRESENT
            | m::F_SIGNAL
            | m::F_SET_EVENT
    )
}

/// A counter's value, read without touching a page the card holds.
fn read_value(at: u64, wide: bool) -> Option<u64> {
    let mut b = [0u8; 8];
    let n = if wide { 8 } else { 4 };
    super::content::read_bytes(at, &mut b[..n]).then(|| u64::from_le_bytes(b))
}

/// The counters that changed since the last look: each a call of its own
/// (`m::COUNTER_WRITE`) ahead of the queue call that looks. The replay
/// writes them there (and leaves out what the card wrote: values a list or
/// a queue signal writes).
fn sample_counters() {
    let changed: Vec<(u64, u64, bool)> = {
        let mut c = lock(&COUNTERS);
        c.iter_mut()
            .filter_map(|(&a, (wide, last))| {
                let v = read_value(a, *wide)?;
                (v != *last).then(|| {
                    *last = v;
                    (a, v, *wide)
                })
            })
            .collect()
    };
    for (a, v, wide) in changed {
        let seq = SEQ.fetch_add(1, Relaxed);
        let mut e = Enc::with_capacity(40);
        e.u64(seq).u16(tid()).u16(m::COUNTER_WRITE).u32(0).u8(0);
        e.u64(a).u64(v).u8(u8::from(wide));
        window(Call {
            e,
            seq,
            method: m::COUNTER_WRITE,
            this: 0,
        });
    }
}

/// The counters at the window's start, as start-up calls (the replay
/// writes them before the window's first call).
fn counters_at_start() -> usize {
    let mut c = lock(&COUNTERS);
    let mut n = 0;
    for (&a, (wide, last)) in c.iter_mut() {
        let Some(v) = read_value(a, *wide) else {
            continue;
        };
        *last = v;
        let mut e = Enc::with_capacity(40);
        e.u64(0)
            .u16(tid())
            .u16(m::COUNTER_WRITE)
            .u32(0)
            .u8(STATE_CALL);
        e.u64(a).u64(v).u8(u8::from(*wide));
        send_record(Kind::Call, &e.0);
        n += 1;
    }
    n
}

// ---- descriptor syncs -----------------------------------------------------

/// Descriptor syncs so far, and the slots they held.
static DESC_SYNCS: AtomicU32 = AtomicU32::new(0);
static DESC_SLOTS: AtomicU64 = AtomicU64::new(0);
static SYNC_LOCK: Mutex<()> = Mutex::new(());

/// Before an ExecuteCommandLists of the window: the descriptor slots the
/// title changed since the last one, then a call (`m::DESC_SYNC`) that has
/// the replay write them there. The title rewrites slots within a frame (a
/// ring): slots taken at frame ends gave a list a later frame's slot
/// (12-08: a dispatch's table held title bytes, the device was lost).
fn desc_sync() {
    let _one = lock(&SYNC_LOCK);
    let k = DESC_SYNCS.fetch_add(1, Relaxed) + 1;
    let slots = super::desc::frame_end(k);
    if slots == 0 {
        return;
    }
    DESC_SLOTS.fetch_add(slots as u64, Relaxed);
    let seq = SEQ.fetch_add(1, Relaxed);
    let mut e = Enc::with_capacity(24);
    e.u64(seq).u16(tid()).u16(m::DESC_SYNC).u32(0).u8(0);
    e.u32(k);
    window(Call {
        e,
        seq,
        method: m::DESC_SYNC,
        this: 0,
    });
}

static START_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
static END_SEQ: AtomicU64 = AtomicU64::new(0);
static WINDOW_CALLS: AtomicU64 = AtomicU64::new(0);

// ---- objects --------------------------------------------------------------

/// A live object's creation call.
struct ObjRec {
    seq: u64,
    rec: Vec<u8>,
}

#[derive(Default)]
struct Live {
    objs: BTreeMap<u32, ObjRec>,
    cut: bool,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// A list's history: its calls since its reset (or creation) while open.
struct ListHist {
    id: u32,
    open: bool,
    buf: Vec<u8>,
    /// The last whole recording (reset to close): a list closed at the
    /// window's start may be executed within it.
    last: Vec<u8>,
    calls: u64,
    cut: bool,
}

static LISTS: OnceLock<RwLock<HashMap<usize, Arc<Mutex<ListHist>>>>> = OnceLock::new();

fn lists() -> &'static RwLock<HashMap<usize, Arc<Mutex<ListHist>>>> {
    LISTS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Fences: the last value a signal asked for (before the window).
static SIGNALS: Mutex<Option<HashMap<u32, u64>>> = Mutex::new(None);
/// State calls before the window (frame interval, page pools), in order.
static STATE_CALLS: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());

fn note_signal(c: &Call) {
    // `(fence id u32, value u64)` lead both signals' arguments; a fence's
    // own signal is `this`.
    let a = &c.e.0[FLAGS_AT + 1..];
    let (fence, value) = if c.method == m::F_SIGNAL {
        let this = u32::from_le_bytes(c.e.0[12..16].try_into().expect("4 bytes"));
        (
            this,
            a.get(..8)
                .map(|b| u64::from_le_bytes(b.try_into().expect("8"))),
        )
    } else {
        let f = a
            .get(..4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4")));
        let v = a
            .get(4..12)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8")));
        (f.unwrap_or(0), v)
    };
    if let Some(v) = value {
        let mut s = lock(&SIGNALS);
        let e = s.get_or_insert_with(HashMap::new).entry(fence).or_default();
        *e = (*e).max(v);
    }
}

/// A creation call is done: `out` is the object handed out (null: none).
/// `extra` adds what the replay needs of the new object after its id.
pub(crate) fn created(mut c: Call, ok: bool, out: This, extra: impl FnOnce(&mut Enc, This)) {
    if !ok || out.is_null() {
        // Nothing made: nothing for the replay to do.
        return;
    }
    let id = NEXT_ID.fetch_add(1, Relaxed);
    ids()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(out as usize, id);
    c.e.u32(id);
    extra(&mut c.e, out);
    if c.method == m::D_CREATE_LIST || c.method == m::D_CREATE_LIST_X {
        let cut = lock(&LIVE).as_ref().is_some_and(|l| l.cut);
        lists().write().unwrap_or_else(|e| e.into_inner()).insert(
            out as usize,
            Arc::new(Mutex::new(ListHist {
                id,
                open: true,
                buf: Vec::new(),
                last: Vec::new(),
                calls: 0,
                cut,
            })),
        );
    }
    if c.method == m::D_CREATE_FENCE {
        lock(&FENCES).insert(id, out as usize);
    }
    let in_window = {
        let mut live = lock(&LIVE);
        let live = live.get_or_insert_with(Live::default);
        if !live.cut {
            live.objs.insert(
                id,
                ObjRec {
                    seq: c.seq,
                    rec: c.e.0.clone(),
                },
            );
        }
        live.cut
    };
    if in_window && state() == WINDOW {
        window(c);
    }
}

/// A release is done: `count` is what it returned (0: the object is gone).
pub(crate) fn released(mut c: Call, count: u32) {
    if count != 0 {
        if state() == WINDOW {
            c.e.u32(count);
            window(c);
        }
        return;
    }
    let this = c.this;
    let id = u32::from_le_bytes(c.e.0[12..16].try_into().expect("4 bytes"));
    {
        let mut ids = ids().write().unwrap_or_else(|e| e.into_inner());
        if ids.get(&this) == Some(&id) {
            ids.remove(&this);
        }
    }
    {
        let mut l = lists().write().unwrap_or_else(|e| e.into_inner());
        if l.get(&this).is_some_and(|h| lock(h).id == id) {
            l.remove(&this);
        }
    }
    if let Some(live) = lock(&LIVE).as_mut()
        && !live.cut
    {
        live.objs.remove(&id);
    }
    lock(&FENCES).remove(&id);
    if state() == WINDOW {
        c.e.u32(0);
        window(c);
    }
}

/// Live fences: id and object.
static FENCES: Mutex<BTreeMap<u32, usize>> = Mutex::new(BTreeMap::new());

/// The live fences (id, object).
pub(crate) fn live_fences() -> Vec<(u32, This)> {
    lock(&FENCES)
        .iter()
        .map(|(&id, &p)| (id, p as This))
        .collect()
}

/// Shader containers the cache doesn't hold (`Kind::Blob` payloads): kept
/// until the trace file exists, then sent.
static BLOBS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

pub(crate) fn send_or_keep_blob(payload: Vec<u8>) {
    if lock(&WRITER).is_some() {
        send_record(Kind::Blob, &payload);
    } else {
        lock(&BLOBS).push(payload);
    }
}

// ---- history from other crates --------------------------------------------

/// xmem's events and the device's creation, in seq order: `(seq, source,
/// payload)` (source 0 xmem, 1 the device).
static XMEM: Mutex<Vec<(u64, u8, Vec<u8>)>> = Mutex::new(Vec::new());

pub(crate) fn xmem_event(payload: &[u8]) {
    let st = state();
    if !(HISTORY..=WINDOW).contains(&st) {
        return;
    }
    let seq = SEQ.fetch_add(1, Relaxed);
    if st == WINDOW {
        let mut e = Enc::new();
        e.u64(seq)
            .u16(tid())
            .u16(m::XMEM_EVENT)
            .u32(0)
            .u8(0)
            .raw(payload);
        window(Call {
            e,
            seq,
            method: m::XMEM_EVENT,
            this: 0,
        });
        return;
    }
    lock(&XMEM).push((seq, 0, payload.to_vec()));
}

/// xmem's reservations at addresses of its choosing (the replay's guards).
static RESERVED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

pub(crate) fn reserved(at: u64, len: u64) {
    if (HISTORY..=DISCOVERY).contains(&state()) {
        lock(&RESERVED).push((at, len));
    }
}

pub(crate) fn device_created(iid: &crate::object::Iid) {
    if !(HISTORY..=DISCOVERY).contains(&state()) {
        return;
    }
    let seq = SEQ.fetch_add(1, Relaxed);
    lock(&XMEM).push((seq, 1, iid.to_vec()));
}

/// The vk heap's regions and committed pieces (their net state before the
/// window; events within it are calls).
#[derive(Default)]
struct HeapNet {
    regions: Vec<(u8, u64, u64, bool)>,
    pieces: BTreeMap<u64, (u8, u64)>,
}
static HEAP: Mutex<Option<HeapNet>> = Mutex::new(None);

/// vk heap event kinds.
pub(crate) const HEAP_REGION: u8 = 0;
pub(crate) const HEAP_PIECE: u8 = 1;
pub(crate) const HEAP_GONE: u8 = 2;

/// The vk heap reserved a region, committed a piece or let one go.
pub(crate) fn heap_event(kind: u8, purpose: u8, at: u64, len: u64, watch: bool) {
    let st = state();
    if !(HISTORY..=WINDOW).contains(&st) {
        return;
    }
    if st == WINDOW {
        let seq = SEQ.fetch_add(1, Relaxed);
        let mut e = Enc::new();
        e.u64(seq).u16(tid()).u16(m::HEAP_EVENT).u32(0).u8(0);
        e.u8(kind).u8(purpose).u64(at).u64(len).u8(u8::from(watch));
        window(Call {
            e,
            seq,
            method: m::HEAP_EVENT,
            this: 0,
        });
        return;
    }
    let mut h = lock(&HEAP);
    let h = h.get_or_insert_with(HeapNet::default);
    match kind {
        HEAP_REGION => h.regions.push((purpose, at, len, watch)),
        HEAP_PIECE => {
            h.pieces.insert(at, (purpose, len));
        }
        _ => {
            h.pieces.remove(&at);
        }
    }
}

/// The payload of a heap record (`Kind::Heap`).
pub(crate) fn heap_payload(kind: u8, purpose: u8, at: u64, len: u64, watch: bool) -> Vec<u8> {
    let mut e = Enc::new();
    e.u8(kind).u8(purpose).u64(at).u64(len).u8(u8::from(watch));
    e.0
}

// ---- the writer -------------------------------------------------------------

enum Msg {
    Raw(Vec<u8>),
    Packed(Packed),
    /// Ends the chunk being filled.
    Flush,
    Finish(SyncSender<u64>),
}

struct Writer {
    tx: SyncSender<Msg>,
    path: std::path::PathBuf,
}

static WRITER: Mutex<Option<Writer>> = Mutex::new(None);

fn open_writer() -> std::io::Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os("VICTORY_TRACE_OUT").unwrap_or_default());
    refuse_f(&path)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::fs::File::create(&path)?;
    let (tx, rx) = sync_channel::<Msg>(16);
    std::thread::Builder::new()
        .name("trace-writer".into())
        .spawn(move || writer_thread(file, rx))?;
    *lock(&WRITER) = Some(Writer { tx, path });
    Ok(())
}

/// The trace never goes to `F:` (victory-notes rule, 12-08).
fn refuse_f(path: &std::path::Path) -> std::io::Result<()> {
    let s = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    if s.starts_with("f:") || s.starts_with("/f/") || s.starts_with("//?/f:") {
        return Err(std::io::Error::other("VICTORY_TRACE_OUT must not be on F:"));
    }
    Ok(())
}

fn writer_thread(file: std::fs::File, rx: Receiver<Msg>) {
    let mut w = std::io::BufWriter::with_capacity(4 << 20, file);
    let mut written = format::MAGIC.len() as u64;
    let _ = w.write_all(&format::MAGIC);
    let mut raw: Vec<u8> = Vec::with_capacity(format::CHUNK_BYTES + (1 << 20));
    let flush =
        |raw: &mut Vec<u8>, w: &mut std::io::BufWriter<std::fs::File>, written: &mut u64| {
            if raw.is_empty() {
                return;
            }
            let p = format::pack(raw);
            raw.clear();
            *written += p.len() as u64;
            let _ = format::write_packed(w, &p);
        };
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Raw(b) => {
                raw.extend_from_slice(&b);
                if raw.len() >= format::CHUNK_BYTES {
                    flush(&mut raw, &mut w, &mut written);
                }
            }
            Msg::Packed(p) => {
                flush(&mut raw, &mut w, &mut written);
                written += p.len() as u64;
                let _ = format::write_packed(&mut w, &p);
            }
            Msg::Flush => flush(&mut raw, &mut w, &mut written),
            Msg::Finish(done) => {
                flush(&mut raw, &mut w, &mut written);
                let _ = w.flush();
                let _ = done.send(written);
                return;
            }
        }
    }
}

/// Sends records' bytes (`format::put_record`d) to the writer.
pub(crate) fn send_raw(b: Vec<u8>) {
    if b.is_empty() {
        return;
    }
    if let Some(w) = lock(&WRITER).as_ref() {
        let _ = w.tx.send(Msg::Raw(b));
    }
}

/// Sends a chunk packed elsewhere (content's threads).
pub(crate) fn send_packed(p: Packed) {
    if let Some(w) = lock(&WRITER).as_ref() {
        let _ = w.tx.send(Msg::Packed(p));
    }
}

/// One record to the writer.
pub(crate) fn send_record(kind: Kind, payload: &[u8]) {
    let mut b = Vec::with_capacity(payload.len() + 8);
    format::put_record(&mut b, kind, payload);
    send_raw(b);
}

// ---- frames and the window ---------------------------------------------------

/// Frames of discovery, and of the window (`VICTORY_TRACE_FRAMES`, up to
/// 60, default 6: a multiple of 2 and 3, so double- and triple-buffered
/// title memory lines up when the replay loops). A timing trace is one
/// pass of 40 to 60 frames (`victory replay --warm 10`).
pub(crate) fn frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_TRACE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(6u32)
            .clamp(1, 60)
    })
}

static PRESENTS: AtomicU64 = AtomicU64::new(0);
static DISC_LEFT: AtomicU32 = AtomicU32::new(0);
static WINDOW_FRAME: AtomicU32 = AtomicU32::new(0);
static STARTED: OnceLock<Instant> = OnceLock::new();
static BUSY: AtomicBool = AtomicBool::new(false);

/// When the first present happened (the clock `VICTORY_TRACE_AT_S` counts
/// from).
fn started() -> Instant {
    *STARTED.get_or_init(Instant::now)
}

/// Whether discovery starts at this present: `VICTORY_TRACE_AT=<present>`,
/// else `VICTORY_TRACE_AT_S=<seconds since the first present>` (default
/// 150: the house save's world settles about 2.5 minutes in).
fn due(presents: u64) -> bool {
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    static AT_S: OnceLock<u64> = OnceLock::new();
    if let Some(at) = *AT.get_or_init(|| {
        std::env::var("VICTORY_TRACE_AT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    }) {
        return presents >= at;
    }
    let s = *AT_S.get_or_init(|| {
        std::env::var("VICTORY_TRACE_AT_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(150)
    });
    started().elapsed() >= Duration::from_secs(s)
}

/// At the start of every present call the title makes (its seq): moves the
/// phases on. Returns whether this present ends a frame of the window (its
/// record then follows the frame's deltas).
pub(crate) fn present(seq: u64) {
    let n = PRESENTS.fetch_add(1, Relaxed) + 1;
    let _ = started();
    match state() {
        HISTORY => {
            if due(n) && !BUSY.swap(true, Relaxed) {
                STATE.store(DISCOVERY, Relaxed);
                DISC_LEFT.store(frames(), Relaxed);
                super::content::begin_discovery();
                tracing::info!(
                    present = n,
                    frames = frames(),
                    "trace: discovery begins (the memory the card reads is noted)"
                );
                BUSY.store(false, Relaxed);
            }
        }
        DISCOVERY => {
            super::content::frame_end_discovery();
            if DISC_LEFT.fetch_sub(1, Relaxed) == 1 {
                start_window(seq, n);
            }
        }
        WINDOW => {
            let k = WINDOW_FRAME.fetch_add(1, Relaxed) + 1;
            let t = Instant::now();
            super::content::frame_end(k);
            send_raw(drain_bufs());
            tracing::info!(
                frame = k,
                ms = t.elapsed().as_millis() as u64,
                desc_syncs = DESC_SYNCS.load(Relaxed),
                desc_slots = DESC_SLOTS.load(Relaxed),
                "trace: window frame captured"
            );
            if k >= frames() {
                END_SEQ.store(seq, Relaxed);
            }
        }
        _ => {}
    }
}

/// After the present's call of the window's last frame: its record, then the
/// frame marker; the trace is finished once the calls in flight are in.
pub(crate) fn after_present(c: Call) {
    let seq = c.seq;
    let st = state();
    if st != WINDOW {
        return;
    }
    let k = WINDOW_FRAME.load(Relaxed);
    if k == 0 {
        // The present the window starts after.
        return;
    }
    window(c);
    let mut e = Enc::new();
    e.u32(k).u64(seq);
    with_buf(|b| format::put_record(b, Kind::Frame, &e.0));
    if END_SEQ.load(Relaxed) == seq && !BUSY.swap(true, Relaxed) {
        std::thread::Builder::new()
            .name("trace-finish".into())
            .spawn(finish)
            .ok();
    }
}

/// The snapshot at the window's start, written on the present's thread.
fn start_window(seq: u64, present: u64) {
    let t = Instant::now();
    if let Err(e) = open_writer() {
        tracing::error!(error = %e, "trace: the trace file could not be made; capture stops");
        STATE.store(DONE, Relaxed);
        return;
    }
    // From here every call of a later seq is the window's.
    START_SEQ.store(seq, Relaxed);
    STATE.store(WINDOW, Relaxed);
    // Lists: cut their histories (the open ones' are the prologue).
    let mut prologue: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut recorded: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut list_states = Vec::new();
    for h in lists().read().unwrap_or_else(|e| e.into_inner()).values() {
        let mut h = lock(h);
        h.cut = true;
        if h.open {
            for rec in format::records(&h.buf).flatten() {
                let seq = u64::from_le_bytes(rec.1[..8].try_into().expect("8"));
                let mut p = rec.1.to_vec();
                p[FLAGS_AT] = PROLOGUE;
                prologue.push((seq, p));
            }
            list_states.push((h.id, true));
        } else if h.last.is_empty() {
            list_states.push((h.id, false));
        } else {
            // Closed with a recording: recorded again at the replay's start.
            for rec in format::records(&h.last).flatten() {
                let seq = u64::from_le_bytes(rec.1[..8].try_into().expect("8"));
                let mut p = rec.1.to_vec();
                p[FLAGS_AT] = STATE_CALL;
                recorded.push((seq, p));
            }
        }
        h.buf = Vec::new();
        h.last = Vec::new();
    }
    prologue.sort_by_key(|p| p.0);
    recorded.sort_by_key(|p| p.0);
    // Objects: cut the live table.
    let objs: Vec<(u64, Vec<u8>)> = {
        let mut live = lock(&LIVE);
        let live = live.get_or_insert_with(Live::default);
        live.cut = true;
        let mut v: Vec<_> = std::mem::take(&mut live.objs)
            .into_values()
            .map(|o| (o.seq, o.rec))
            .collect();
        v.sort_by_key(|o| o.0);
        v
    };
    // The ranges the replay keeps free before anything else: xmem's
    // reservations and the vk heap's regions, alone in the first chunk.
    {
        let mut e = Enc::new();
        for &(at, len) in lock(&RESERVED).iter() {
            e.u64(at).u64(len);
        }
        if let Some(h) = lock(&HEAP).as_ref() {
            for &(_, at, len, _) in &h.regions {
                e.u64(at).u64(len);
            }
        }
        send_record(Kind::Ranges, &e.0);
        if let Some(w) = lock(&WRITER).as_ref() {
            let _ = w.tx.send(Msg::Flush);
        }
    }
    // The trace's head.
    let meta = |k: &str, v: String| {
        let mut e = Enc::new();
        e.str(&format!("{k}={v}"));
        send_record(Kind::Meta, &e.0);
    };
    meta("frames", frames().to_string());
    meta("present", present.to_string());
    meta("start_seq", seq.to_string());
    meta("newer", crate::device::newer().to_string());
    meta(
        "cache_dir",
        std::env::var("VICTORY_CACHE_DIR").unwrap_or_default(),
    );
    meta("objects", objs.len().to_string());
    meta("prologue", prologue.len().to_string());
    // The vk heap: regions and pieces (before xmem: the replay keeps their
    // ranges free from its start).
    if let Some(h) = lock(&HEAP).as_ref() {
        for &(purpose, at, len, watch) in &h.regions {
            send_record(
                Kind::Heap,
                &heap_payload(HEAP_REGION, purpose, at, len, watch),
            );
        }
        for (&at, &(purpose, len)) in &h.pieces {
            send_record(
                Kind::Heap,
                &heap_payload(HEAP_PIECE, purpose, at, len, false),
            );
        }
    }
    // xmem's history and the device's creation, then its views.
    for (seq, src, p) in lock(&XMEM).iter() {
        let mut e = Enc::new();
        e.u64(*seq).u8(*src).raw(p);
        send_record(Kind::Xmem, &e.0);
    }
    if let Some(write) = super::views_writer() {
        write(&mut |p: &[u8]| send_record(Kind::Views, p));
    }
    // Shader containers the cache lacks (the pipelines' records name them).
    for b in std::mem::take(&mut *lock(&BLOBS)) {
        send_record(Kind::Blob, &b);
    }
    // Live objects, by creation; then the state calls.
    for (_, rec) in &objs {
        send_record(Kind::Object, rec);
    }
    for (_, rec) in lock(&STATE_CALLS).iter() {
        send_record(Kind::Call, rec);
    }
    // Closed lists' last recordings (executed before they are reset again).
    for (_, rec) in &recorded {
        send_record(Kind::Call, rec);
    }
    // Fences at the window's start: the later of what they hold and what
    // was asked of them.
    let signals = lock(&SIGNALS).take().unwrap_or_default();
    for (id, value) in super::methods::fence_values(&signals) {
        let mut e = Enc::new();
        e.u32(id).u64(value);
        send_record(Kind::Fence, &e.0);
    }
    let counters = counters_at_start();
    tracing::info!(
        counters,
        "trace: counters (list waits, fence slots) at the window's start"
    );
    for (id, open) in list_states {
        let mut e = Enc::new();
        e.u32(id).u8(u8::from(open));
        send_record(Kind::ListState, &e.0);
    }
    // Descriptors as views, then title memory. The heaps: their creations'
    // records end with `(start, len)`; the description's kind leads the
    // arguments (after the pointer's flag byte).
    let heaps = objs
        .iter()
        .filter(|(_, rec)| {
            rec.len() >= FLAGS_AT + 1 + 16
                && u16::from_le_bytes([rec[10], rec[11]]) == m::D_CREATE_DESC_HEAP
        })
        .map(|(_, rec)| {
            let n = rec.len();
            let start = u64::from_le_bytes(rec[n - 16..n - 8].try_into().expect("8"));
            let len = u64::from_le_bytes(rec[n - 8..].try_into().expect("8"));
            let kind = if rec[FLAGS_AT + 1] == 1 {
                u32::from_le_bytes(rec[FLAGS_AT + 2..FLAGS_AT + 6].try_into().expect("4"))
            } else {
                0
            };
            (start, len, kind)
        })
        .collect();
    super::desc::set_heaps(heaps);
    super::desc::snapshot();
    let bytes = super::content::snapshot();
    // The prologue: the open lists' calls so far.
    let mut b = Vec::new();
    for (_, p) in &prologue {
        format::put_record(&mut b, Kind::Call, p);
    }
    send_raw(b);
    tracing::info!(
        objects = objs.len(),
        prologue = prologue.len(),
        memory_mb = bytes >> 20,
        ms = t.elapsed().as_millis() as u64,
        "trace: the window starts (snapshot written)"
    );
}

/// Ends the trace: the calls in flight are let in, then everything is
/// written and the file closed.
fn finish() {
    std::thread::sleep(Duration::from_millis(250));
    STATE.store(DONE, Relaxed);
    super::content::finish();
    send_raw(drain_bufs());
    let mut e = Enc::new();
    e.u64(START_SEQ.load(Relaxed))
        .u64(END_SEQ.load(Relaxed))
        .u64(WINDOW_CALLS.load(Relaxed))
        .u64(UNKNOWNS.load(Relaxed))
        .u64(u64::from(NEXT_ID.load(Relaxed)));
    send_record(Kind::End, &e.0);
    let w = lock(&WRITER).take();
    if let Some(w) = w {
        let (tx, rx) = sync_channel(1);
        let _ = w.tx.send(Msg::Finish(tx));
        let bytes = rx.recv_timeout(Duration::from_secs(120)).unwrap_or(0);
        let (cached, in_trace) = m::blob_counts();
        tracing::info!(
            path = %w.path.display(),
            mb = bytes >> 20,
            calls = WINDOW_CALLS.load(Relaxed),
            containers_in_cache = cached,
            containers_in_trace = in_trace,
            unknown_objects = UNKNOWNS.load(Relaxed),
            "trace: written; capture is over"
        );
    }
}
