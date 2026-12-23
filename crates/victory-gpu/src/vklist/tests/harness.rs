//! The card tests' device, title memory, heaps, lists and queues.

use super::*;

// --- under vk, on the card ---------------------------------------------------------------

/// Runs the test in a child with the vk backend (latched once per
/// process). `true` in the child, where the test does its work. Run
/// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
/// inherits).
pub(super) fn in_vk(name: &str) -> bool {
    if crate::backend::on() {
        return true;
    }
    crate::test_child::run_in_child(
        "vklist",
        &["vklist::tests::gpu_vk_"],
        &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
        &format!("{name}: the backend is chosen once per process"),
    );
    false
}

pub(super) fn backend() -> &'static Backend {
    crate::vk_arenas::register();
    crate::backend::vk().expect("the vk backend is made in the child")
}

pub(super) fn vvl_clean() {
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

/// 32 MiB of write-watched title memory, a class A reservation the card
/// imports when it first names an address in it. Never freed.
pub(super) fn title() -> usize {
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
        assert!(mem.write_watch, "the title's memory is write-watched");
        let (at, len) = (mem.ptr as usize, mem.len);
        // Class A: cached private memory, reserved and committed at once.
        crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
        crate::vk_arenas::on_committed(at, len);
        at
    })
}

/// 32 MiB of write-watched class A title memory at a title address below 128 GiB, where
/// the memory directory reaches (`title` is a host address above 2^40, which a 40-bit
/// address cannot name). Made as `title` makes its region, at the first free hint from
/// 64 GiB up. Never freed.
pub(super) fn low_title() -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 32 * MIB;
        const LIMIT: u64 = 1 << 37;
        let mut hint = 1u64 << 36;
        loop {
            assert!(
                hint + (LEN as u64) <= LIMIT,
                "no free title address below 128 GiB"
            );
            // SAFETY: a new region at a hint address, `LEN` bytes, read-write; the pointer
            // is checked for null before any use.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const _,
                    LEN,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                let at = p as usize;
                // Class A: cached private memory, reserved and committed at once.
                crate::vk_arenas::on_reserved(at, LEN, 0x2004, 0x3000);
                crate::vk_arenas::on_committed(at, LEN);
                return at;
            }
            hint += 64 * MIB as u64;
        }
    })
}

/// The title writes `words` at `at`.
pub(super) fn put_words(at: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        // SAFETY: inside the title memory of `title`, 4-aligned, nothing else uses it.
        unsafe { ((at + i * 4) as *mut u32).write_volatile(*w) };
    }
}

/// `n` words at `at`.
pub(super) fn get_words(at: usize, n: usize) -> Vec<u32> {
    (0..n)
        // SAFETY: as `put_words`.
        .map(|i| unsafe { ((at + i * 4) as *const u32).read_volatile() })
        .collect()
}

pub(super) fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

pub(super) fn dev() -> This {
    crate::device::device()
}

/// Whether `done` became true within `limit` (polled).
pub(super) fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A descriptor heap of the title (shader-visible views placed in title memory).
pub(super) struct TitleHeap {
    pub(super) this: This,
    pub(super) start: u64,
}

impl TitleHeap {
    pub(super) fn handle(&self, i: u32) -> u64 {
        self.start + u64::from(i) * 32
    }
}

impl Drop for TitleHeap {
    fn drop(&mut self) {
        release(self.this);
    }
}

/// `CreateDescriptorHeap` through the device's table: `count` shader-visible views placed
/// at `at`.
pub(super) fn make_heap(count: u32, at: usize) -> TitleHeap {
    #[repr(C)]
    struct Extended {
        kind: u32,
        count: u32,
        flags: u32,
        nodes: u32,
        address: u64,
        size: u64,
    }
    let d = Extended {
        kind: 0,
        count,
        flags: 1,
        nodes: 0,
        address: at as u64,
        size: u64::from(count) * 32,
    };
    let mut out: This = std::ptr::null();
    let create = slot::<extern "system" fn(This, *const Extended, *const Iid, *mut This) -> HRESULT>(
        dev(),
        0x70,
    );
    assert_eq!(
        create(dev(), &d, &crate::descriptor::HEAP_IIDS[0], &mut out),
        S_OK
    );
    let start = slot::<extern "system" fn(This) -> u64>(out, 0x48)(out);
    TitleHeap { this: out, start }
}

/// `CreateUnorderedAccessView` of a raw buffer view of `words` 32-bit words at title address
/// `at`, as the title writes it (the placed form, the PC layout of the view).
pub(super) fn create_raw_uav(handle: u64, at: u64, words: u32) {
    let mut resource = [0u32; 14];
    resource[0] = 1;
    resource[4] = 0x10000;
    let view: [u32; 16] = [
        0,
        1,
        0,
        0,
        words,
        0,
        0,
        0,
        1,
        0,
        at as u32,
        (at >> 32) as u32,
        0,
        0,
        0,
        0,
    ];
    slot::<extern "system" fn(This, *const [u32; 14], *const [u32; 16], u64)>(dev(), 0x238)(
        dev(),
        &resource,
        &view,
        handle,
    );
}

/// The compute pipeline the title makes of `container`.
pub(super) fn compute_pso(container: &[u8]) -> This {
    let head = ComputeHead {
        root: std::ptr::null(),
        stage: Bytecode {
            code: container.as_ptr(),
            size: container.len(),
        },
    };
    let mut p: This = std::ptr::null();
    assert_eq!(
        create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    p
}

// The list's methods, by their slot in the title's (older) list layout.
pub(super) fn allocator() -> This {
    let mut a: This = std::ptr::null();
    let create =
        slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> HRESULT>(dev(), 0x48);
    assert_eq!(create(dev(), 0, &ALLOCATOR_IIDS[0], &mut a), S_OK);
    a
}
pub(super) fn new_list(allocator: This, pipeline: This) -> This {
    let mut l: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT,
    >(dev(), 0x60);
    assert_eq!(
        create(dev(), 0, 0, allocator, pipeline, &LIST_IIDS[0], &mut l),
        S_OK
    );
    l
}
pub(super) fn close(l: This) -> HRESULT {
    slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l)
}
pub(super) fn reset(l: This, allocator: This, pipeline: This) -> HRESULT {
    slot::<extern "system" fn(This, This, This) -> HRESULT>(l, 0x50)(l, allocator, pipeline)
}
pub(super) fn dispatch(l: This, x: u32, y: u32, z: u32) {
    slot::<extern "system" fn(This, u32, u32, u32)>(l, 0x70)(l, x, y, z);
}
pub(super) fn set_pipeline(l: This, p: This) {
    slot::<extern "system" fn(This, This)>(l, 0xc8)(l, p);
}
pub(super) fn set_heaps(l: This, heaps: &[This]) {
    slot::<extern "system" fn(This, u32, *const This)>(l, 0x100)(
        l,
        heaps.len() as u32,
        heaps.as_ptr(),
    );
}
pub(super) fn compute_table(l: This, root: u32, handle: u64) {
    slot::<extern "system" fn(This, u32, u64)>(l, 0x118)(l, root, handle);
}
pub(super) fn compute_constants(l: This, root: u32, values: &[u32]) {
    slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x138)(
        l,
        root,
        values.len() as u32,
        values.as_ptr(),
        0,
    );
}
pub(super) fn compute_srv(l: This, root: u32, address: u64) {
    slot::<extern "system" fn(This, u32, u64)>(l, 0x158)(l, root, address);
}
pub(super) fn compute_uav(l: This, root: u32, address: u64) {
    slot::<extern "system" fn(This, u32, u64)>(l, 0x168)(l, root, address);
}

/// A fence at 0.
pub(super) fn fence() -> This {
    let mut f: This = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f),
        S_OK
    );
    assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
    f
}
pub(super) fn completed(f: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
}
pub(super) fn queue_signal(q: This, f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x70)(q, f, value)
}

/// Executes `lists` on a new graphics queue and waits (10 s) for a title fence the queue
/// signals behind them.
pub(super) fn run(lists: &[This]) {
    let (q, f) = (queue(0), fence());
    execute_lists(q, lists);
    assert_eq!(queue_signal(q, f, 1), S_OK);
    assert!(
        within(Duration::from_secs(10), || completed(f) == 1),
        "the lists ran and the fence reached 1"
    );
    for o in [f, q] {
        assert_eq!(release(o), 0);
    }
}

/// Arenas out of the pool: made less free ones. Waits (5 s) for the retire queue to bring
/// back what earlier submissions held, so the number is the lists alive now.
pub(super) fn arenas_out(b: &Backend) -> usize {
    let out = || {
        let (made, free) = b.arenas.counts();
        made - free
    };
    let _ = within(Duration::from_secs(5), || out() == 0);
    out()
}

/// `PSO` of the `bias` shader (its translation primed under `name`).
pub(super) fn bias_pso(name: &[u8]) -> This {
    prime_translation(
        "compute",
        name,
        translated(
            hex(CS_BIAS),
            vec![user(0, 3, RootType::Other(USER_VIEW_BIAS), 0)],
            vec![3],
            vec![2],
        ),
    );
    compute_pso(name)
}
