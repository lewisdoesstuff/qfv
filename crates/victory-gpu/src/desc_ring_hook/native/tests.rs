//! Our builder 1 beside a plain one written from its description, and (with
//! `VICTORY_TITLE_EXE`) beside the title's own code: the same memory, given to
//! both, holds the same bytes after either.

use super::super::{Build, Region, check_sites, entry_count, post_build, pre_build, table_span};
use super::*;
use crate::descriptor::{create_cbv, create_placed_srv};

/// A small xorshift: the same cases every run.
struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 20) % n as u64) as usize
    }
}

/// Pages of our own, at a low address if there is room (views name memory below
/// 1 TiB), given back at the end.
struct Pages {
    at: usize,
    len: usize,
}

impl Pages {
    fn reserve(len: usize) -> Pages {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        let at = (0x10..0x400usize)
            .map(|k| k << 30)
            .find_map(|hint| {
                // SAFETY: asks for fresh pages at a hint, or fails.
                let p = unsafe { VirtualAlloc(hint as *const _, len, MEM_RESERVE, PAGE_NOACCESS) };
                (!p.is_null()).then_some(p as usize)
            })
            .expect("address space below 1 TiB");
        Pages { at, len }
    }

    fn commit(&self, from: usize, len: usize, code: bool) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc,
        };
        let kind = if code {
            PAGE_EXECUTE_READWRITE
        } else {
            PAGE_READWRITE
        };
        assert!(from + len <= self.len);
        // SAFETY: inside our own reservation.
        let p = unsafe { VirtualAlloc((self.at + from) as *const _, len, MEM_COMMIT, kind) };
        assert!(!p.is_null());
    }

    fn new(len: usize) -> Pages {
        let p = Pages::reserve(len);
        p.commit(0, len, false);
        p
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: committed whole by `new`; the tests hold one slice at a time.
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: our own reservation, no longer used.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

// ---- the memory a builder works on ---------------------------------------------

/// Slots a context has of each kind (more would run into the next array).
const SLOTS: [usize; 3] = [1800, 800, 400];
/// View objects of the title's resources.
const OBJECTS: usize = 4096;
/// An upload block, and the blocks of one context.
const BLOCK: usize = 0x1_0000;
const BLOCKS: usize = 64;

/// Offsets in one context's memory.
const CONTEXT: usize = 0;
const OBJECT: usize = 0x6_0000;
const DESCRIPTORS: usize = OBJECT + OBJECTS * 64;
const OWN: usize = DESCRIPTORS + OBJECTS * 32;
const OWN_SMALL: usize = OWN + 0x1_0000;
const SOURCE: usize = OWN_SMALL + 0x1_0000;
const SOURCE_LEN: usize = 0x4_0000;
const TABLES: usize = SOURCE + SOURCE_LEN;
const TABLES_LEN: usize = 0x10_0000;
const RECORDS: usize = TABLES + TABLES_LEN;
const EACH: usize = RECORDS + 0x10_0000;

/// Offsets in the memory that all contexts share.
const NULL_DESCRIPTORS: usize = 0;
const NULL_TABLES: usize = 0x400;
const DEVICE_AT: usize = 0x600;
const DEVICE_TABLE: usize = 0x700;
const VARIABLES: usize = 0xf00;
const BLOCK_RECORDS: usize = 0x1000;
const SHARED: usize = 0x1_0000;

/// Contexts with all they name, as the title would have them.
struct World {
    mem: Pages,
    contexts: usize,
}

impl World {
    fn new(contexts: usize) -> World {
        assert!(BLOCK_RECORDS + contexts * BLOCKS * 0x58 <= SHARED);
        let mem = Pages::new(SHARED + contexts * (EACH + BLOCKS * BLOCK));
        let w = World { mem, contexts };
        let mut r = Rand(0x5EED_7AB1);
        let at = w.mem.at;
        // SAFETY: all in `mem`, laid out by the offsets above.
        unsafe {
            for i in 0..11 {
                put(at + NULL_DESCRIPTORS + i * 32, [i as u32 + 0xA0; 8]);
                put(at + NULL_TABLES + i * 8, at + NULL_DESCRIPTORS + i * 32);
            }
            put(at + DEVICE_AT, at + DEVICE_TABLE);
            put(at + DEVICE_AT + 0x18, 1u8);
            put(at + DEVICE_TABLE + 0x88, create_cbv as *const () as usize);
            put(
                at + DEVICE_TABLE + METHOD,
                create_placed_srv as *const () as usize,
            );
            for b in 0..contexts * BLOCKS {
                put(at + BLOCK_RECORDS + b * 0x58 + 0x20, 40u32);
            }
            for n in 0..contexts {
                let c = w.context(n);
                let own = c - CONTEXT;
                for o in 0..OBJECTS {
                    let d = own + DESCRIPTORS + (o * 1237 % OBJECTS) * 32;
                    put(own + OBJECT + o * 64 + DESCRIPTOR, d);
                    put(own + OBJECT + o * 64 + SMALL_DESCRIPTOR, d);
                }
                for b in (own + DESCRIPTORS..own + TABLES).step_by(8) {
                    put(b, r.next());
                }
                for s in 0..SLOTS[0] {
                    put(c + OWN_VIEWS + s * 32 + DESCRIPTOR, own + OWN + s * 32);
                }
                for s in 0..SLOTS[2] {
                    let object = c + PART + s * 64 - 0xb340;
                    put(object + SMALL_DESCRIPTOR, own + OWN_SMALL + s * 32);
                }
                for (k, views) in [VIEWS, RESOURCES, SMALL_VIEWS].into_iter().enumerate() {
                    for s in 0..SLOTS[k] {
                        // One in eight slots is empty.
                        let v = match r.below(8) {
                            0 => 0,
                            _ => own + OBJECT + r.below(OBJECTS) * 64,
                        };
                        put(c + views + s * 8, v);
                    }
                }
                // Where the title keeps blocks to give back.
                put(c + 0x1_2200, c + 0x5_0000);
                w.refill(n);
            }
        }
        w
    }

    fn context(&self, n: usize) -> usize {
        self.mem.at + SHARED + n * EACH + CONTEXT
    }

    fn pool(&self) -> usize {
        self.mem.at + SHARED + self.contexts * EACH
    }

    /// Context `n` has all its upload memory again.
    fn refill(&self, n: usize) {
        let part = self.context(n) + PART;
        // SAFETY: the allocator's top and rest, in the context.
        unsafe {
            put(part + 0x90, self.pool() + (n + 1) * BLOCKS * BLOCK);
            put(part + 0x98, (BLOCKS * BLOCK) as u32);
        }
    }

    /// Constants slot `slot` of context `n` (or a small buffer's) has `size` new
    /// bytes.
    fn change(&self, n: usize, small: bool, slot: usize, size: u16, from: usize) {
        let c = self.context(n);
        let (sizes, views) = if small {
            (SMALL_SIZES, SMALL_VIEWS)
        } else {
            (SIZES, VIEWS)
        };
        // SAFETY: slots of the context.
        unsafe {
            put(c + sizes + slot * 2, size);
            put(c + views + slot * 8, c + SOURCE + from);
        }
    }

    /// Writes a record at place `i` of context `n`'s; its address.
    fn record(&self, n: usize, i: usize, counts: [u8; 3], entries: &[u32]) -> *const u8 {
        let at = self.context(n) + RECORDS + i;
        // SAFETY: inside the records' memory (the callers' `i`).
        unsafe {
            put(at, [0u8; 0x18]);
            put(at + 8, 1024u16);
            for (k, c) in [0xb, 0xd, 0xf].into_iter().zip(counts) {
                put(at + k, c);
            }
            for (k, e) in entries.iter().enumerate() {
                put(at + 0x18 + k * 4, *e);
            }
        }
        at as *const u8
    }
}

/// An entry with every bit that is not its slot or its place as `other` has it.
fn entry(slot: usize, place: usize, other: u32) -> u32 {
    slot as u32 | (place as u32 & 0x3ff) << 16 | other & 0xfc00_f800
}

/// Entries for the three sections.
fn entries(r: &mut Rand, counts: [u8; 3], few: usize) -> Vec<u32> {
    let mut all = Vec::new();
    for (k, n) in counts.into_iter().enumerate() {
        for _ in 0..n {
            let other = r.next() as u32;
            all.push(entry(r.below(SLOTS[k].min(few)), r.below(1024), other));
        }
    }
    all
}

// ---- a plain builder ------------------------------------------------------------

extern "system" fn plain_allocate(context: usize, size: usize, align: u32) -> usize {
    let part = context + PART;
    // SAFETY: a `World`'s context, whose memory never runs out in a test.
    unsafe {
        let (top, rest) = (get::<usize>(part + 0x90), get::<u32>(part + 0x98));
        let at = (top - size) & !(align as usize - 1);
        put(part + 0x90, at);
        put(part + 0x98, rest.checked_sub((top - at) as u32).unwrap());
        at
    }
}

extern "system" fn plain_hold(context: usize, slot: usize, upload: usize, wait: u32) {
    assert_eq!(wait, 0);
    // SAFETY: as above.
    unsafe { put(context + HELD + slot * 8, upload) }
}

/// The refresh as the title's is described, through the device's method.
extern "system" fn plain_refresh(context: usize, slot: usize, from: usize, size: usize) -> usize {
    let upload = plain_allocate(context, size, 16);
    plain_hold(context, slot, upload, 0);
    let view = context + OWN_VIEWS + slot * 32;
    // (What the title leaves unwritten.)
    let junk = 0xdead_beef;
    let mut resource = [0u32; 14];
    (resource[0], resource[1], resource[4], resource[13]) = (1, junk, size as u32, junk);
    (resource[6], resource[7], resource[9], resource[11]) = (1, 0x1_0001, 1, 1);
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[2], desc[3], desc[9]) = (39, 1, 0x1688, junk, junk);
    (desc[6], desc[8], desc[12]) = (size as u32 / 4, 1, CONSOLE);
    (desc[10], desc[11]) = (upload as u32, (upload >> 32) as u32);
    // SAFETY: as above.
    unsafe {
        std::ptr::copy_nonoverlapping(from as *const u8, upload as *mut u8, size);
        create_placed_srv(std::ptr::null(), &resource, &desc, get(view + DESCRIPTOR));
    }
    view
}

extern "system" fn plain_refresh_small(
    context: usize,
    slot: usize,
    from: usize,
    size: usize,
) -> usize {
    let upload = plain_allocate(context, size, 16);
    let view = context + PART + slot * 64 - 0xb340;
    // SAFETY: as above.
    unsafe {
        std::ptr::copy_nonoverlapping(from as *const u8, upload as *mut u8, size);
        put(get::<usize>(view + SMALL_DESCRIPTOR), [upload, size]);
    }
    view
}

const CONSOLE: u32 = 77;

std::thread_local! {
    /// The null descriptors' tables for [`plain`].
    static NULL_TABLES_OF: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// The builder as it is described: one entry after the other.
unsafe extern "system" fn plain(part: usize, record: *const u8, table: usize) {
    let c = part - PART;
    let nulls = NULL_TABLES_OF.get();
    // SAFETY: a `World`'s memory.
    unsafe {
        let mut at = record as usize + 0x18;
        for (section, count) in [0xb, 0xd, 0xf].into_iter().enumerate() {
            for _ in 0..*record.add(count) {
                let e: u32 = get(at);
                at += 4;
                let slot = (e & 0x7ff) as usize;
                let views = c + [VIEWS, RESOURCES, SMALL_VIEWS][section] + slot * 8;
                let sizes = c + [SIZES, 0, SMALL_SIZES][section] + slot * 2;
                if section != 1 && get::<u16>(sizes) != 0 {
                    let size = usize::from(get::<u16>(sizes));
                    put(sizes, 0u16);
                    let refresh = [plain_refresh, plain_refresh, plain_refresh_small][section];
                    put(views, refresh(c, slot, get(views), size));
                }
                let view: usize = get(views);
                let null = match (section, e >> 15 & 1, e >> 12 & 3) {
                    (2, ..) => 0,
                    (_, 1, _) => 4,
                    (_, _, kind) => kind as usize,
                };
                let from: usize = match view {
                    0 => get(nulls[section] + null * 8),
                    v => get(v + [DESCRIPTOR, DESCRIPTOR, SMALL_DESCRIPTOR][section]),
                };
                let to = table + ((e >> 16) as usize & 0x3ff) * 32;
                put(to, get::<[u8; 32]>(from));
            }
        }
    }
}

/// A title whose functions are the plain ones.
fn plain_title(w: &World) -> Title {
    let at = w.mem.at;
    let nulls = [0, 5, 10].map(|i| at + NULL_TABLES + i * 8);
    NULL_TABLES_OF.set(nulls);
    // SAFETY: in the shared memory.
    unsafe { put(at + VARIABLES, at + DEVICE_AT) };
    Title {
        refresh: plain_refresh,
        refresh_small: plain_refresh_small,
        allocate: plain_allocate,
        hold: plain_hold,
        nulls,
        // (No upload memory with another name.)
        uploads: at + VARIABLES + 8,
        uploads_cached: [const { AtomicUsize::new(0) }; 3],
        pool: 0,
        pool_cached: [const { AtomicUsize::new(0) }; 3],
        allow_inline_alloc: false,
        allow_inline_hold: false,
        device: at + VARIABLES,
        device_ours: AtomicUsize::new(0),
        srv: FixedSrv::new(CONSOLE),
    }
}

// ---- the title's code -------------------------------------------------------------

/// The parts of the title's image that builder 1 runs or reads, mapped from the
/// exe on this PC, with its variables naming a [`World`]'s memory.
struct Image {
    mem: Pages,
}

unsafe extern "system" fn copy_bytes(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's `memcpy`.
    unsafe { std::ptr::copy_nonoverlapping(from, to, n) };
    to
}

impl Image {
    /// `None` (said) without `VICTORY_TITLE_EXE`.
    fn open() -> Option<Image> {
        let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
            eprintln!("no VICTORY_TITLE_EXE: skipped");
            return None;
        };
        let file = std::fs::read(path).expect("the title's exe");
        let word = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let pe = word(0x3c);
        let sections = pe + 24 + (word(pe + 20) & 0xffff);
        let count = word(pe + 4) >> 16;
        let size = word(pe + 24 + 56);
        let mem = Pages::reserve(size);
        // Whole pages of code and constants, then of variables (left zero).
        let filled = [
            0x4000..0x7000,
            0x3_2000..0x3_3000,
            0x248_c000..0x248_d000,
            0x4d9_d000..0x4da_0000,
            0x4da_9000..0x4da_b000,
            0x4ee_c000..0x4ee_d000,
            0x5f4_0000..0x5f4_1000,
            0x615_c000..0x615_d000,
            0x61e_d000..0x61e_f000,
        ];
        for r in filled {
            mem.commit(r.start, r.len(), true);
            for page in r.step_by(PAGE) {
                let from = (0..count)
                    .map(|i| sections + 40 * i)
                    .find(|&s| (word(s + 12)..word(s + 12) + word(s + 16)).contains(&page))
                    .map(|s| word(s + 20) + page - word(s + 12))
                    .expect("a page of a section");
                let len = PAGE.min(file.len() - from);
                // SAFETY: just committed.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        file[from..].as_ptr(),
                        (mem.at + page) as *mut u8,
                        len,
                    )
                };
            }
        }
        for page in [0x679_4000, 0x75d_f000, 0x75e_7000, 0x875_9000, 0x9e1_d000] {
            mem.commit(page, PAGE, false);
        }
        Some(Image { mem })
    }

    /// Its variables name `w`'s memory; uploads have another name for the card if
    /// `card`.
    fn work_on(&self, w: &World, card: Option<usize>) {
        let (at, own) = (self.mem.at, w.mem.at);
        let len = w.contexts * BLOCKS * BLOCK;
        // SAFETY: variables on the pages committed above.
        unsafe {
            put(at + 0x679_4358, copy_bytes as *const () as usize);
            // The upload pool: base, blocks' records, a block's size, and the
            // base by its other name.
            put(at + 0x75d_f1b8, w.pool());
            put(at + 0x75d_f1c0, own + BLOCK_RECORDS);
            put(at + 0x75d_f1cc, BLOCK as u32);
            put(at + 0x75d_f138, card.unwrap_or(w.pool()));
            for (at_, first, n) in [(NULLS[0], 0, 5), (NULLS[1], 5, 5), (NULLS[2], 10, 1)] {
                for i in 0..n {
                    let d = own + NULL_DESCRIPTORS + (first + i) * 32;
                    put(at + at_ + i * 8, d);
                }
            }
            let uploads = card.map_or([0, 0, 0], |c| [w.pool(), len, c]);
            put(at + UPLOADS, uploads);
            put(at + DEVICE, own + DEVICE_AT);
        }
    }

    fn builder(&self) -> Build {
        // SAFETY: builder 1's code, from the exe.
        unsafe { std::mem::transmute::<usize, Build>(self.mem.at + super::super::SITES[0].body) }
    }

    fn title(&self) -> Title {
        // SAFETY: mapped as long as `self`; the tests drop the title first.
        unsafe { Title::at(self.mem.at) }
    }
}

// ---- both, on the same memory ------------------------------------------------------

/// Sizes of new constants: the usual one, others, and not multiples of 4 or 16.
const SIZES_OF: [u16; 8] = [0x80, 0x80, 0x80, 16, 64, 0x130, 1000, 4097];

/// Runs `its` and then ours on the same memory again and again; all of it must
/// be the same after either.
fn same_memory(w: &World, title: &Title, its: Build, rounds: usize) {
    let mut r = Rand(0xD1_5C0F_F1CE);
    let (mut before, mut after) = (vec![0u8; w.mem.len], vec![0u8; w.mem.len]);
    let part = w.context(0) + PART;
    for round in 0..rounds {
        w.refill(0);
        // Few slots: some named twice in a record. Many: most named once.
        let few = [12, 200, 1800][round % 3];
        for _ in 0..r.below(12) {
            let small = r.below(3) == 0;
            let slot = r.below(SLOTS[if small { 2 } else { 0 }].min(few));
            let size = SIZES_OF[r.below(SIZES_OF.len())];
            // (A small buffer's length is at most the title's 64 KiB, in 16s.)
            w.change(0, small, slot, size, r.below(SOURCE_LEN - 0x2000));
        }
        let counts = match round % 7 {
            0 => [0, 0, r.below(4) as u8],
            1 => [r.below(4) as u8, 0, 0],
            2 => [255, 255, 255],
            _ => [r.below(9) as u8, r.below(12) as u8, r.below(3) as u8],
        };
        let list = entries(&mut r, counts, few);
        let record = w.record(0, 0, counts, &list);
        // Tables are not always on 32 bytes of a page.
        let table = w.context(0) + TABLES + r.below(TABLES_LEN - 0x9000) / 4 * 4;

        before.copy_from_slice(w.mem.bytes());
        // SAFETY: a `World`'s memory, for both.
        unsafe { its(part, record, table) };
        after.copy_from_slice(w.mem.bytes());
        w.mem.bytes().copy_from_slice(&before);
        // SAFETY: as above; the CPU has AVX (the caller asked).
        let built = unsafe { title.build::<false>(part, record, table) };
        let ours = w.mem.bytes();
        if ours != &after[..] {
            let at = ours.iter().zip(&after).position(|(a, b)| a != b).unwrap();
            panic!("round {round} ({counts:?}): memory differs at {at:#x}");
        }
        let bytes: Vec<u8> = list.iter().flat_map(|e| e.to_le_bytes()).collect();
        assert_eq!(
            built.pages,
            table_span(table, &bytes).pages,
            "round {round}"
        );
        // SAFETY: the record just written.
        let header = unsafe { &*record.cast::<[u8; 0x18]>() };
        assert_eq!(entry_count(header), list.len());
    }
}

fn avx() -> bool {
    std::arch::is_x86_feature_detected!("avx")
}

#[test]
fn our_builder_leaves_the_memory_a_plain_one_leaves() {
    if !avx() {
        return;
    }
    let w = World::new(1);
    let title = plain_title(&w);
    same_memory(&w, &title, plain, 1500);
    // Another device than ours is called by its table (even after `device_ours`
    // was latched for the first device).
    extern "system" fn other(
        this: crate::object::This,
        resource: *const [u32; 14],
        desc: *const [u32; 16],
        handle: u64,
    ) {
        std::hint::black_box(0);
        create_placed_srv(this, resource, desc, handle);
    }
    // SAFETY: in the shared memory; second device at `DEVICE_AT + 0x40`.
    unsafe {
        put(w.mem.at + DEVICE_AT + 0x40, w.mem.at + DEVICE_TABLE);
        put(w.mem.at + DEVICE_AT + 0x40 + 0x18, 1u8);
        put(w.mem.at + VARIABLES, w.mem.at + DEVICE_AT + 0x40);
        put(
            w.mem.at + DEVICE_TABLE + METHOD,
            other as *const () as usize,
        );
    };
    same_memory(&w, &title, plain, 100);
    assert!(OTHER_DEVICE.take() > 0);
}

/// Builder 1's code is the expected one, and ours leaves the title's memory as it
/// does, bit for bit: the context, the uploads and their blocks, the descriptors
/// and the tables.
#[test]
fn our_builder_leaves_the_memory_the_titles_own_leaves() {
    let Some(image) = Image::open().filter(|_| avx()) else {
        return;
    };
    let (base, size) = (image.mem.at, image.mem.len);
    // SAFETY: the pages that hold the sites are mapped.
    unsafe {
        check_sites(&super::super::SITES, base, size).unwrap();
        check(base, size).unwrap();
    }
    let w = World::new(1);
    for card in [Some(0x12_3400_0000), None] {
        image.work_on(&w, card);
        let title = image.title();
        for inline in [1u8, 0] {
            // SAFETY: the device's byte that says how small buffers' views are made.
            unsafe { put(w.mem.at + DEVICE_AT + 0x18, inline) };
            same_memory(&w, &title, image.builder(), 1500);
        }
    }
    // Another image is left alone.
    // SAFETY: a byte of the mapped copy.
    unsafe {
        let at = base + REFRESH + 0x40;
        put(at, get::<u8>(at) ^ 1);
        let e = check(base, size).unwrap_err();
        assert!(e.contains("the constants' refresh differs"), "{e}");
        put(at, get::<u8>(at) ^ 1);
        put(base + SAMPLES, 7u32);
        assert!(check(base, size).is_err());
        assert!(check(base, REFRESH).is_err());
    }
}

/// `=verify` finds nothing where nothing differs, and finds a view that does.
#[test]
fn verify_counts_the_views_and_tables_that_differ() {
    if !avx() {
        return;
    }
    let image = Image::open();
    let w = World::new(1);
    let (title, its) = match &image {
        Some(i) => {
            i.work_on(&w, Some(0x12_3400_0000));
            (i.title(), i.builder())
        }
        None => (plain_title(&w), plain as Build),
    };
    let mut r = Rand(0xBEEF);
    let mut round = |title: &Title, its: Build| {
        w.refill(0);
        for _ in 0..4 {
            w.change(0, false, r.below(40), SIZES_OF[r.below(8)], r.below(0x1000));
        }
        let counts = [8, 4, 1];
        let record = w.record(0, 0, counts, &entries(&mut r, counts, 40));
        let table = w.context(0) + TABLES;
        // SAFETY: a `World`'s memory.
        unsafe { title.build_verified(its, w.context(0) + PART, record, table) };
    };
    for _ in 0..400 {
        round(&title, its);
    }
    assert_eq!(VERIFIED.take(), 400);
    assert!(VERIFIED_VIEWS.take() > 100);
    assert_eq!(
        (MISMATCHED.take(), MISMATCHED_VIEWS.take(), MOVED.take()),
        (0, 0, 0)
    );
    // Views of another console format than the title's.
    let wrong = Title {
        srv: FixedSrv::new(3),
        ..title
    };
    for _ in 0..100 {
        round(&wrong, its);
    }
    let differ = MISMATCHED_VIEWS.take();
    assert_eq!(MISMATCHED.take(), 0);
    assert!(differ > 10, "{differ}");
    // A builder that stores something else.
    unsafe extern "system" fn nothing(_: usize, _: *const u8, _: usize) {}
    round(&wrong, nothing);
    assert_eq!(MISMATCHED.take(), 1);
    let _ = MISMATCHED_VIEWS.take();
}

#[test]
fn the_switch_is_on_unless_told_otherwise() {
    assert_eq!(asked(None), Mode::Native);
    assert_eq!(asked(Some("1")), Mode::Native);
    assert_eq!(asked(Some("")), Mode::Native);
    assert_eq!(asked(Some("0")), Mode::Original);
    assert_eq!(asked(Some("off")), Mode::Original);
    assert_eq!(asked(Some(" verify ")), Mode::Verify);
}

// ---- inline ALLOCATE / HOLD fast paths and fallbacks -----------------------------

std::thread_local! {
    /// Synthetic pool state for the inline-refresh tests:
    /// `(pool_base, records_base, block_size, fresh_top, alloc_calls, hold_calls)`.
    static MOCK_POOL: std::cell::Cell<(usize, usize, u32, usize, usize, usize)> =
        const { std::cell::Cell::new((0, 0, 0, 0, 0, 0)) };
}

extern "system" fn mock_allocate(context: usize, size: usize, align: u32) -> usize {
    let (pool_base, records_base, block_size, fresh_top, alloc_calls, hold_calls) = MOCK_POOL.get();
    MOCK_POOL.set((
        pool_base,
        records_base,
        block_size,
        fresh_top,
        alloc_calls + 1,
        hold_calls,
    ));
    let part = context + PART;
    let mask = (align - 1) as usize;
    // SAFETY: a `World`'s context and pool records.
    unsafe {
        let try_one = || {
            let top: usize = get(part + BUMP_TOP);
            let rest: u32 = get(part + BUMP_REST);
            let at =
                (top.wrapping_sub(pool_base.wrapping_add(size)) & !mask).wrapping_add(pool_base);
            let taken = (top as u32).wrapping_sub(at as u32);
            let (new_rest, borrow) = rest.overflowing_sub(taken);
            if !borrow && at != 0 {
                put(part + BUMP_TOP, at);
                put(part + BUMP_REST, new_rest);
                Some(at)
            } else {
                None
            }
        };
        let upload = match try_one() {
            Some(at) => at,
            None => {
                // Fresh block fallback (matches the title's slow path after
                // taking a new pool page).
                put(part + BUMP_TOP, fresh_top);
                put(part + BUMP_REST, block_size);
                try_one().expect("fresh block fits allocation")
            }
        };
        inc_block_ref(upload, pool_base, records_base, block_size);
        upload
    }
}

extern "system" fn mock_hold(context: usize, slot: usize, upload: usize, wait: u32) {
    assert_eq!(wait, 0);
    let (pool_base, records_base, block_size, fresh_top, alloc_calls, hold_calls) = MOCK_POOL.get();
    MOCK_POOL.set((
        pool_base,
        records_base,
        block_size,
        fresh_top,
        alloc_calls,
        hold_calls + 1,
    ));
    // SAFETY: a `World`'s context, block records, and free-list buffer.
    unsafe {
        let held_at = context + HELD + slot * 8;
        let old: usize = get(held_at);
        if old != 0 {
            let rec =
                records_base + block_index(old, pool_base, block_size) as usize * BLOCK_RECORD_SIZE;
            let next = get::<u32>(rec + BLOCK_RECORD_REFCNT).wrapping_sub(1);
            put(rec + BLOCK_RECORD_REFCNT, next);
            if next == 0 {
                put(rec + 0x40, 0u64);
                let tail: usize = get(context + 0x1_2200);
                put(tail, rec);
                put(context + 0x1_2200, rec + 0x38);
                let retired: u32 = get(context + 0x1_2208);
                put(context + 0x1_2208, retired.wrapping_add(1));
            }
        }
        put(held_at, upload);
    }
}

/// Builds a [`Title`] wired to `mock_allocate` / `mock_hold` and synthetic pool
/// globals in `w`'s shared memory.
fn mock_pool_title(
    w: &World,
    block_size: u32,
    publish_globals: bool,
    allow_inline_alloc: bool,
    allow_inline_hold: bool,
) -> Title {
    let at = w.mem.at;
    let pool_globals = at + VARIABLES + 0x40;
    // SAFETY: `VARIABLES + 0x40..0x60` lies inside `SHARED` before `BLOCK_RECORDS`.
    unsafe {
        put(pool_globals, if publish_globals { w.pool() } else { 0 });
        put(
            pool_globals + POOL_RECORDS_OFF,
            if publish_globals {
                at + BLOCK_RECORDS
            } else {
                0
            },
        );
        put(
            pool_globals + POOL_BLOCK_SIZE_OFF,
            if publish_globals { block_size } else { 0 },
        );
    }
    Title {
        allocate: mock_allocate,
        hold: mock_hold,
        pool: pool_globals,
        pool_cached: [const { AtomicUsize::new(0) }; 3],
        allow_inline_alloc,
        allow_inline_hold,
        ..plain_title(w)
    }
}

/// Runs `step` once with both inline paths disabled (reference) and once with
/// `(allow_inline_alloc, allow_inline_hold)`, asserting byte-for-byte identical
/// memory across the entire [`World`] and returning `(alloc_calls, hold_calls)`
/// from the candidate run.
fn check_inline_parity(
    w: &World,
    block_size: u32,
    fresh_block_idx: usize,
    publish_globals: bool,
    allow_inline_alloc: bool,
    allow_inline_hold: bool,
    step: impl Fn(&Title),
) -> (usize, usize) {
    let fresh_top = w.pool() + (fresh_block_idx + 1) * block_size as usize;
    let before = w.mem.bytes().to_vec();

    // Reference: both inline fast paths off (title's allocate + hold).
    let ref_title = mock_pool_title(w, block_size, publish_globals, false, false);
    MOCK_POOL.set((
        w.pool(),
        w.mem.at + BLOCK_RECORDS,
        block_size,
        fresh_top,
        0,
        0,
    ));
    step(&ref_title);
    let expected = w.mem.bytes().to_vec();

    // Restore and run candidate.
    w.mem.bytes().copy_from_slice(&before);
    let cand_title = mock_pool_title(
        w,
        block_size,
        publish_globals,
        allow_inline_alloc,
        allow_inline_hold,
    );
    MOCK_POOL.set((
        w.pool(),
        w.mem.at + BLOCK_RECORDS,
        block_size,
        fresh_top,
        0,
        0,
    ));
    step(&cand_title);
    let got = w.mem.bytes();
    if got != &expected[..] {
        let diff = got.iter().zip(&expected).position(|(a, b)| a != b).unwrap();
        panic!(
            "inline ({allow_inline_alloc}, {allow_inline_hold}) differed from reference at {diff:#x}"
        );
    }
    let (_, _, _, _, alloc_calls, hold_calls) = MOCK_POOL.get();
    (alloc_calls, hold_calls)
}

#[test]
fn inline_alloc_and_hold_fast_paths_and_fallbacks_match_title() {
    if !avx() {
        return;
    }
    let w = World::new(1);
    let c = w.context(0);
    let part = c + PART;
    let pool = w.pool();
    let rec = |idx: usize| w.mem.at + BLOCK_RECORDS + idx * BLOCK_RECORD_SIZE;
    let refresh_one = |title: &Title, slot: usize, size: u16, src_off: usize| {
        // SAFETY: `World`'s context and source memory; AVX checked above.
        unsafe {
            title.refresh(c, slot, c + SOURCE + src_off, size);
        }
    };

    // 1. old == 0: both inline -> zero calls; heap_feed on (allow_inline_alloc=false)
    //    -> 1 allocate call, 0 hold calls; inline_hold off -> 0 allocate, 1 hold.
    // SAFETY: `World`'s context memory.
    unsafe {
        put(part + BUMP_TOP, pool + 2 * BLOCK);
        put(part + BUMP_REST, BLOCK as u32);
        put(c + HELD + 5 * 8, 0usize);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 3, true, true, true, |t| {
            refresh_one(t, 5, 0x80, 0);
        }),
        (0, 0),
        "old == 0 should elide both allocate and hold"
    );
    // SAFETY: `World`'s memory.
    unsafe {
        assert_eq!(get::<u32>(rec(1) + BLOCK_RECORD_REFCNT), 41);
        put(part + BUMP_TOP, pool + 2 * BLOCK);
        put(part + BUMP_REST, BLOCK as u32);
        put(c + HELD + 5 * 8, 0usize);
        put(rec(1) + BLOCK_RECORD_REFCNT, 40u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 3, true, false, true, |t| {
            refresh_one(t, 5, 0x80, 0);
        }),
        (1, 0),
        "heap_feed on must call allocate while still eliding old == 0 hold"
    );
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 2 * BLOCK);
        put(part + BUMP_REST, BLOCK as u32);
        put(c + HELD + 5 * 8, 0usize);
        put(rec(1) + BLOCK_RECORD_REFCNT, 40u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 3, true, true, false, |t| {
            refresh_one(t, 5, 0x80, 0);
        }),
        (0, 1),
        "inline_hold off must bump inline and call hold"
    );

    // 2. old != 0 on the SAME block: both inline -> 0 calls and refcount untouched;
    //    heap_feed on (allow_inline_alloc=false) -> 1 allocate call (inc), 0 hold
    //    calls (inline hold STILL decrements so refcount matches).
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 2 * BLOCK - 0x80);
        put(part + BUMP_REST, (BLOCK - 0x80) as u32);
        put(c + HELD + 5 * 8, pool + 2 * BLOCK - 0x80);
        put(rec(1) + BLOCK_RECORD_REFCNT, 40u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 3, true, true, true, |t| {
            refresh_one(t, 5, 0x80, 0x100);
        }),
        (0, 0),
        "same-block replacement should elide both calls and refcount traffic"
    );
    // SAFETY: `World`'s memory.
    unsafe {
        assert_eq!(get::<u32>(rec(1) + BLOCK_RECORD_REFCNT), 40);
        put(part + BUMP_TOP, pool + 2 * BLOCK - 0x80);
        put(part + BUMP_REST, (BLOCK - 0x80) as u32);
        put(c + HELD + 5 * 8, pool + 2 * BLOCK - 0x80);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 3, true, false, true, |t| {
            refresh_one(t, 5, 0x80, 0x100);
        }),
        (1, 0),
        "same-block with heap_feed on must still decrement after title allocate incremented"
    );

    // 3. old != 0 on a DIFFERENT block with old_ref > 1: both inline -> 0 calls,
    //    new block +1 and old block -1.
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 3 * BLOCK);
        put(part + BUMP_REST, BLOCK as u32);
        put(c + HELD + 7 * 8, pool + BLOCK + 0x100);
        put(rec(1) + BLOCK_RECORD_REFCNT, 5u32);
        put(rec(2) + BLOCK_RECORD_REFCNT, 2u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 4, true, true, true, |t| {
            refresh_one(t, 7, 0x80, 0x200);
        }),
        (0, 0),
        "cross-block with old_ref > 1 should elide both calls"
    );
    // SAFETY: `World`'s memory.
    unsafe {
        assert_eq!(get::<u32>(rec(1) + BLOCK_RECORD_REFCNT), 4);
        assert_eq!(get::<u32>(rec(2) + BLOCK_RECORD_REFCNT), 3);
    }

    // 4. old != 0 on a DIFFERENT block with old_ref == 1: inline alloc succeeds,
    //    inline hold falls back to title `hold` so the block retires to the free list.
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 3 * BLOCK);
        put(part + BUMP_REST, BLOCK as u32);
        put(c + HELD + 9 * 8, pool + BLOCK + 0x200);
        put(rec(1) + BLOCK_RECORD_REFCNT, 1u32);
        put(rec(2) + BLOCK_RECORD_REFCNT, 2u32);
        put(c + 0x1_2200, c + 0x5_0000);
        put(c + 0x1_2208, 0u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 4, true, true, true, |t| {
            refresh_one(t, 9, 0x80, 0x300);
        }),
        (0, 1),
        "old_ref == 1 must fall back to title hold to retire the block"
    );
    // SAFETY: `World`'s memory.
    unsafe {
        assert_eq!(get::<u32>(rec(1) + BLOCK_RECORD_REFCNT), 0);
        assert_eq!(get::<u32>(rec(2) + BLOCK_RECORD_REFCNT), 3);
        assert_eq!(get::<u32>(c + 0x1_2208), 1);
    }

    // 5. Page exhaustion (`rest < taken`): falls back to title `allocate`, then
    //    inline `hold` still runs on the new upload.
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 2 * BLOCK + 0x40);
        put(part + BUMP_REST, 0x40u32);
        put(c + HELD + 11 * 8, pool + BLOCK + 0x400);
        put(rec(1) + BLOCK_RECORD_REFCNT, 10u32);
        put(rec(4) + BLOCK_RECORD_REFCNT, 1u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 4, true, true, true, |t| {
            refresh_one(t, 11, 0x80, 0x400);
        }),
        (1, 0),
        "page exhaustion must fall back to title allocate while inline hold still runs"
    );

    // 6. Unaligned top (like a fresh page after its 0x18 header) and non-16 sizes.
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 5 * BLOCK - 0x18);
        put(part + BUMP_REST, (BLOCK - 0x18) as u32);
        put(c + HELD + 12 * 8, 0usize);
        put(rec(4) + BLOCK_RECORD_REFCNT, 3u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 6, true, true, true, |t| {
            refresh_one(t, 12, 17, 0x500);
            refresh_one(t, 12, 4097, 0x600);
        }),
        (0, 0),
        "unaligned top and odd sizes must match title bump arithmetic bit-for-bit"
    );

    // 7. Non-power-of-two block size exercises the division fallback in
    //    `block_index` and `same_block`.
    const ODD_BLOCK: usize = 0x1_2000;
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 3 * ODD_BLOCK);
        put(part + BUMP_REST, ODD_BLOCK as u32);
        put(c + HELD + 13 * 8, pool + ODD_BLOCK + 0x100);
        put(rec(1) + BLOCK_RECORD_REFCNT, 8u32);
        put(rec(2) + BLOCK_RECORD_REFCNT, 3u32);
    }
    assert_eq!(
        check_inline_parity(&w, ODD_BLOCK as u32, 4, true, true, true, |t| {
            refresh_one(t, 13, 0x80, 0x700);
            refresh_one(t, 13, 0x80, 0x800);
        }),
        (0, 0),
        "non-power-of-two block_size must match title division bit-for-bit"
    );

    // 8. Uninitialized pool globals (zeros): falls back cleanly to title functions
    //    for allocate and for non-zero old hold.
    // SAFETY: `World`'s memory.
    unsafe {
        put(part + BUMP_TOP, pool + 2 * BLOCK);
        put(part + BUMP_REST, BLOCK as u32);
        put(c + HELD + 14 * 8, pool + BLOCK + 0x80);
        put(rec(1) + BLOCK_RECORD_REFCNT, 6u32);
    }
    assert_eq!(
        check_inline_parity(&w, BLOCK as u32, 3, false, true, true, |t| {
            refresh_one(t, 14, 0x80, 0x900);
        }),
        (1, 1),
        "uninitialized pool globals must fall back to both title functions"
    );
}

// ---- how long it takes ----------------------------------------------------------------

/// The calling thread as the title's recording threads run: not below the locks'
/// ceiling, or each view would raise it and let it down again.
fn as_the_titles_threads() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo handle of the calling thread.
    unsafe { SetThreadPriority(GetCurrentThread(), victory_mem::ceiling::FLOOR) };
}

/// One thread's tables: nanoseconds each, the lower quartile over the chunks of
/// `rounds` passes of its records.
fn timed(
    w: &World,
    n: usize,
    rounds: usize,
    new: usize,
    few: usize,
    cold: bool,
    run: &dyn Fn(usize, *const u8, usize),
) -> f64 {
    const RECORDS_OF: usize = 512;
    let mut r = Rand(0x7157 + n as u64);
    as_the_titles_threads();
    let counts = [4u8, 6, 0];
    let list: Vec<(*const u8, Vec<usize>)> = (0..RECORDS_OF)
        .map(|i| {
            let mut e = entries(&mut r, counts, few);
            // A table has no holes.
            for (place, e) in e.iter_mut().enumerate() {
                *e = entry(slot_of(*e), place, *e);
            }
            let slots = e[..4].iter().map(|e| slot_of(*e)).collect();
            (w.record(n, i * 128, counts, &e), slots)
        })
        .collect();
    let part = w.context(n) + PART;
    let mut elsewhere = vec![0u8; if cold { 2 << 20 } else { 0 }];
    let (mut spent, mut table) = (Vec::new(), 0);
    for _ in 0..rounds {
        w.refill(n);
        for chunk in list.chunks(16) {
            // (The changes between draws are the title's work, not timed. Tables
            // of a chunk name slots of their own as far as they can.)
            for (_, slots) in chunk {
                for s in &slots[..new] {
                    w.change(n, false, *s, 0x80, r.below((SOURCE_LEN - 128) / 32) * 32);
                }
            }
            // (What the title does between draws: this core's caches hold other
            // things by the next one.)
            if cold {
                for line in elsewhere.iter_mut().step_by(64) {
                    *line = line.wrapping_add(1);
                }
            }
            let t = std::time::Instant::now();
            for (record, _) in chunk {
                run(part, *record, w.context(n) + TABLES + table);
                table = (table + 320) % (TABLES_LEN - 0x8000);
            }
            spent.push(t.elapsed().as_nanos() as f64 / chunk.len() as f64);
        }
    }
    spent.sort_unstable_by(f64::total_cmp);
    spent[spent.len() / 4]
}

/// The hook as it was (two walks around the title's own code) against ours, on
/// one thread and on six: `VICTORY_TITLE_EXE=... <exe> serial_bench --ignored
/// --nocapture`.
#[test]
#[ignore = "a benchmark"]
fn serial_bench_builder_1_against_the_titles_own() {
    let Some(image) = Image::open().filter(|_| avx()) else {
        return;
    };
    let w = World::new(6);
    image.work_on(&w, Some(0x12_3400_0000));
    let title = image.title();
    let its = image.builder();
    let start = w.context(0) + TABLES;
    let _ = super::super::REGION.set(Region::new(start, w.mem.at + w.mem.len - start));
    let before = |part: usize, record: *const u8, table: usize| {
        // SAFETY: a `World`'s memory.
        unsafe {
            let span = pre_build(record, table);
            its(part, record, table);
            post_build(0, record, table, span);
        }
    };
    let after = |part: usize, record: *const u8, table: usize| {
        // SAFETY: as above.
        unsafe {
            let built = title.build::<false>(part, record, table);
            super::super::mark_built(table, built.pages, &built.chunks);
            count(built);
        }
    };
    type Run<'a> = &'a (dyn Fn(usize, *const u8, usize) + Sync);
    // The least of the runs: each thread's mean.
    let of = |run: Run, threads: usize, new: usize, few: usize, cold: bool| {
        let w = &w;
        (0..3)
            .map(|_| {
                std::thread::scope(|s| {
                    let all: Vec<_> = (0..threads)
                        .map(|n| {
                            s.spawn(move || {
                                timed(w, n, 20, new, few, cold, &|a, b, c| run(a, b, c))
                            })
                        })
                        .collect();
                    let sum: f64 = all.into_iter().map(|t| t.join().unwrap()).sum();
                    sum / threads as f64
                })
            })
            .fold(f64::MAX, f64::min)
    };
    for (threads, few, cold) in [
        (1, 64, false),
        (1, 1800, false),
        (1, 1800, true),
        (6, 64, false),
        (6, 1800, false),
        (6, 1800, true),
    ] {
        for new in [0, 1, 2] {
            let a = of(&before, threads, new, few, cold);
            let b = of(&after, threads, new, few, cold);
            eprintln!(
                "{threads} thread(s), {few} slots{}, 10 entries, {new} new constants: \
                 {a:.1} -> {b:.1} ns a table",
                if cold { ", cold" } else { "" }
            );
        }
    }
    // The view alone.
    as_the_titles_threads();
    let slot = [0u32; 8];
    let srv = FixedSrv::new(CONSOLE);
    let (resource, view) = srv.describe(0x12_3400_0000, 0x80);
    let handle = slot.as_ptr() as u64;
    let n = 2_000_000u64;
    let t = std::time::Instant::now();
    for i in 0..n {
        let mut v = std::hint::black_box(view);
        v[10] = (i as u32) << 7;
        create_placed_srv(std::ptr::null(), &resource, &v, handle);
    }
    let general = t.elapsed().as_nanos() as f64 / n as f64;
    let t = std::time::Instant::now();
    for i in 0..n {
        // SAFETY: a slot of our own.
        std::hint::black_box(unsafe { srv.make(handle, 0x12_0000_0000 + (i << 7), 0x80) });
    }
    let fixed = t.elapsed().as_nanos() as f64 / n as f64;
    eprintln!("the view alone: {general:.1} -> {fixed:.1} ns");
}
