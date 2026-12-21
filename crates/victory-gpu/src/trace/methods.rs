//! The methods a trace records: their ids, the shims that record them, how
//! the replay calls them again, and the traced copies of our objects'
//! tables.
//!
//! A shim has the method's own signature. It starts a record
//! ([`capture::enter`]: `None` outside capture, then it only calls the
//! method), writes the arguments ([`Arg`]), calls the method, and files the
//! record ([`capture::leave`], or `created`/`released`). The replay reads
//! the arguments back in the same order and calls the same function.
//!
//! Methods with plain arguments are declared once in [`plain!`] (shim and
//! replay both); the rest are written out in `custom.rs`. A method not
//! listed keeps its own slot (queries of state, markers, names: nothing the
//! replay needs).

use super::args::{Addr, Arg, F32, I32, Obj, P, Room, Skip, U32, U64, Usize};
use super::capture;
use super::format::{Dec, Short};
use super::replay::Ctx;
use crate::object::This;

#[path = "custom.rs"]
mod custom;
pub(crate) use custom::{blob_counts, containers_dir, fence_values, rt_op};

// ---- ids (the file's: never reuse one) --------------------------------------

/// List methods are below 100 (`is_list_method`): their `this` is a list.
pub(crate) const L_CLOSE: u16 = 1;
pub(crate) const L_RESET: u16 = 2;
pub(crate) const L_RESET_X: u16 = 3;
pub(crate) const L_DRAW: u16 = 4;
pub(crate) const L_DRAW_INDEXED: u16 = 5;
pub(crate) const L_DISPATCH: u16 = 6;
pub(crate) const L_DISPATCH_X: u16 = 7;
pub(crate) const L_DISPATCH_MESH: u16 = 8;
pub(crate) const L_DISPATCH_MESH_X: u16 = 9;
pub(crate) const L_COPY_BUFFER: u16 = 10;
pub(crate) const L_COPY_TEXTURE: u16 = 11;
pub(crate) const L_COPY_TEXTURE_X: u16 = 12;
pub(crate) const L_COPY_RESOURCE: u16 = 13;
pub(crate) const L_COPY_RESOURCE_X: u16 = 14;
pub(crate) const L_RESOLVE: u16 = 15;
pub(crate) const L_TOPOLOGY: u16 = 16;
pub(crate) const L_VIEWPORTS: u16 = 17;
pub(crate) const L_SCISSORS: u16 = 18;
pub(crate) const L_BLEND_FACTOR: u16 = 19;
pub(crate) const L_STENCIL_REF: u16 = 20;
pub(crate) const L_DEPTH_BOUNDS: u16 = 21;
pub(crate) const L_SET_PIPELINE: u16 = 22;
pub(crate) const L_BARRIER: u16 = 23;
pub(crate) const L_HEAPS: u16 = 24;
pub(crate) const L_COMPUTE_TABLE: u16 = 25;
pub(crate) const L_GRAPHICS_TABLE: u16 = 26;
pub(crate) const L_COMPUTE_CONSTANT: u16 = 27;
pub(crate) const L_GRAPHICS_CONSTANT: u16 = 28;
pub(crate) const L_COMPUTE_CONSTANTS: u16 = 29;
pub(crate) const L_GRAPHICS_CONSTANTS: u16 = 30;
pub(crate) const L_COMPUTE_VIEW: u16 = 31;
pub(crate) const L_GRAPHICS_VIEW: u16 = 32;
pub(crate) const L_INDEX_BUFFER: u16 = 33;
pub(crate) const L_VERTEX_BUFFERS: u16 = 34;
pub(crate) const L_TARGETS: u16 = 35;
pub(crate) const L_CLEAR_DSV: u16 = 36;
pub(crate) const L_CLEAR_RTV: u16 = 37;
pub(crate) const L_EXECUTE_INDIRECT: u16 = 38;
pub(crate) const L_COPY_MEMORY: u16 = 39;
pub(crate) const L_WRITE32: u16 = 40;
pub(crate) const L_WRITE64: u16 = 41;
pub(crate) const L_WAIT_VALUE: u16 = 42;
pub(crate) const L_WAIT_VALUE64: u16 = 43;
pub(crate) const L_QUERY_BEGIN: u16 = 44;
pub(crate) const L_QUERY_END: u16 = 45;
pub(crate) const L_RESOLVE_QUERIES: u16 = 46;
pub(crate) const L_BARRIER_GROUPS: u16 = 47;
pub(crate) const L_ALLOCATE_UPLOAD: u16 = 48;
pub(crate) const L_RELEASE: u16 = 49;
pub(crate) const L_RT_OP: u16 = 50;

pub(crate) const A_RESET: u16 = 101;
pub(crate) const A_RELEASE: u16 = 102;
pub(crate) const Q_EXECUTE: u16 = 103;
pub(crate) const Q_EXECUTE_X: u16 = 104;
pub(crate) const Q_SIGNAL: u16 = 105;
pub(crate) const Q_SIGNAL2: u16 = 106;
pub(crate) const Q_WAIT: u16 = 107;
pub(crate) const Q_PRESENT: u16 = 108;
pub(crate) const Q_COPY_PAGES: u16 = 109;
pub(crate) const Q_RELEASE: u16 = 110;
pub(crate) const F_SIGNAL: u16 = 120;
pub(crate) const F_SET_EVENT: u16 = 121;
pub(crate) const F_RELEASE: u16 = 122;

pub(crate) const D_CREATE_QUEUE: u16 = 140;
pub(crate) const D_CREATE_QUEUE_X: u16 = 141;
pub(crate) const D_CREATE_ALLOCATOR: u16 = 142;
pub(crate) const D_CREATE_LIST: u16 = 143;
pub(crate) const D_CREATE_LIST_X: u16 = 144;
pub(crate) const D_CREATE_GRAPHICS: u16 = 145;
pub(crate) const D_CREATE_COMPUTE: u16 = 146;
pub(crate) const D_CREATE_COMPUTE_X: u16 = 147;
pub(crate) const D_CREATE_STREAM: u16 = 148;
pub(crate) const D_CREATE_DESC_HEAP: u16 = 149;
pub(crate) const D_CREATE_ROOT: u16 = 150;
pub(crate) const D_CREATE_CBV: u16 = 151;
pub(crate) const D_CREATE_SRV: u16 = 152;
pub(crate) const D_CREATE_UAV: u16 = 153;
pub(crate) const D_CREATE_RTV: u16 = 154;
pub(crate) const D_CREATE_DSV: u16 = 155;
pub(crate) const D_CREATE_SAMPLER: u16 = 156;
pub(crate) const D_CREATE_SAMPLER_X: u16 = 157;
pub(crate) const D_CREATE_PLACED_SRV: u16 = 158;
pub(crate) const D_CREATE_PLACED_UAV: u16 = 159;
pub(crate) const D_COPY_DESCRIPTORS: u16 = 160;
pub(crate) const D_COPY_DESCRIPTORS_SIMPLE: u16 = 161;
pub(crate) const D_CREATE_COMMITTED: u16 = 162;
pub(crate) const D_CREATE_COMMITTED3: u16 = 163;
pub(crate) const D_CREATE_HEAP: u16 = 164;
pub(crate) const D_CREATE_PLACED: u16 = 165;
pub(crate) const D_CREATE_AT_ADDRESS: u16 = 166;
pub(crate) const D_CREATE_FENCE: u16 = 167;
pub(crate) const D_CREATE_QUERY_HEAP: u16 = 168;
pub(crate) const D_CREATE_SIGNATURE: u16 = 169;
pub(crate) const D_REGISTER_POOL: u16 = 170;
pub(crate) const D_UNREGISTER_POOL: u16 = 171;
pub(crate) const D_SET_INTERVAL: u16 = 172;
pub(crate) const D_SCHEDULE: u16 = 173;
pub(crate) const D_FRAME_WAIT: u16 = 174;

pub(crate) const R_RELEASE: u16 = 201;
pub(crate) const H_RELEASE: u16 = 202;
pub(crate) const DH_RELEASE: u16 = 203;
pub(crate) const P_RELEASE: u16 = 204;
pub(crate) const RS_RELEASE: u16 = 205;
pub(crate) const CS_RELEASE: u16 = 206;
pub(crate) const QH_RELEASE: u16 = 207;

/// Not a method: an xmem event within the window (`capture::xmem_event`).
pub(crate) const XMEM_EVENT: u16 = 250;
/// Not a method: a vk heap event within the window (`capture::heap_event`).
pub(crate) const HEAP_EVENT: u16 = 251;
/// Not a method: the title's CPU changed a counter (a value a list waits
/// on, a fence's slot) before a queue call (`capture::sample_counters`):
/// `address u64, value u64, wide u8`.
pub(crate) const COUNTER_WRITE: u16 = 252;
/// Not a method: the descriptor slots the title changed since the last
/// ExecuteCommandLists (`capture::desc_sync`), `sync u32`; the slots are
/// that sync's `Kind::DescDelta` records.
pub(crate) const DESC_SYNC: u16 = 253;

/// Whether `method`'s `this` is a list (its calls are the list's history).
pub(crate) fn is_list_method(method: u16) -> bool {
    method < 100 && method != L_RELEASE
}

/// Whether `method` hands out an object (its record ends with the new id).
pub(crate) fn creates(method: u16) -> bool {
    (D_CREATE_QUEUE..=D_CREATE_SIGNATURE).contains(&method)
        && !(D_CREATE_CBV..=D_COPY_DESCRIPTORS_SIMPLE).contains(&method)
}

/// Whether `method` releases (its record ends with the count left).
pub(crate) fn releases(method: u16) -> bool {
    matches!(
        method,
        L_RELEASE
            | A_RELEASE
            | Q_RELEASE
            | F_RELEASE
            | R_RELEASE
            | H_RELEASE
            | DH_RELEASE
            | P_RELEASE
            | RS_RELEASE
            | CS_RELEASE
            | QH_RELEASE
    )
}

// ---- plain methods ------------------------------------------------------------

/// Methods whose arguments are all [`Arg`] kinds: `id name = function(arg:
/// Kind, ...)`. Each gets a shim (recording) and a replay arm.
macro_rules! plain {
    ($( $id:ident $name:ident = $($path:ident)::+ ( $( $arg:ident : $kind:ty ),* ) $( -> $ret:ty )? ; )*) => {
        $(
            extern "system" fn $name(this: This $(, $arg: <$kind as Arg>::T)*) $( -> $ret )? {
                #[allow(unused_mut)]
                let Some(mut c) = capture::enter(this, $id) else {
                    return $($path)::+(this $(, $arg)*);
                };
                $( <$kind as Arg>::enc(&mut c.e, $arg); )*
                let r = $($path)::+(this $(, $arg)*);
                capture::leave(c);
                r
            }
        )*

        /// Plain methods: (id, the method, its shim).
        const PLAIN: &[(u16, *const (), *const ())] = &[
            $( ($id, $($path)::+ as *const (), $name as *const ()), )*
        ];

        /// Calls plain method `id` again (`None`: not a plain method).
        #[allow(clippy::redundant_closure_call)]
        fn replay_plain(id: u16, this: This, d: &mut Dec<'_>, cx: &Ctx) -> Option<Result<(), Short>> {
            match id {
                $(
                    $id => Some((|| -> Result<(), Short> {
                        $( #[allow(unused_mut)] let mut $arg = <$kind as Arg>::dec(d, cx)?; )*
                        let _ = $($path)::+(this $(, <$kind as Arg>::get(&mut $arg))*);
                        Ok(())
                    })()),
                )*
                _ => None,
            }
        }
    };
}

use crate::list::state as ls;

plain! {
    L_CLOSE close = crate::list::close() -> crate::object::HRESULT;
    L_RESET reset = crate::list::reset(allocator: Obj, pipeline: Obj) -> crate::object::HRESULT;
    L_RESET_X reset_x = crate::list::reset_x(allocator: Obj, pipeline: Obj, flags: U32) -> crate::object::HRESULT;
    L_DRAW draw = ls::draw(vertices: U32, instances: U32, first: U32, first_instance: U32);
    L_DRAW_INDEXED draw_indexed = ls::draw_indexed(indices: U32, instances: U32, first: U32, base: I32, first_instance: U32);
    L_DISPATCH dispatch = ls::dispatch(x: U32, y: U32, z: U32);
    L_DISPATCH_X dispatch_x = crate::list::dispatch_x(x: U32, y: U32, z: U32, flags: U32);
    L_DISPATCH_MESH dispatch_mesh = ls::dispatch_mesh(x: U32, y: U32, z: U32);
    L_DISPATCH_MESH_X dispatch_mesh_x = ls::dispatch_mesh_x(x: U32, flags: U64, indirect: Addr, payload: U64);
    L_COPY_BUFFER copy_buffer_region = crate::list::copy_buffer_region(dst: Obj, dst_offset: U64, src: Obj, src_offset: U64, len: U64);
    L_COPY_RESOURCE copy_resource = crate::list::copy_resource(dst: Obj, src: Obj);
    L_COPY_RESOURCE_X copy_resource_x = crate::list::copy_resource_x(dst: Obj, src: Obj, flags: U32);
    L_RESOLVE resolve = crate::list::resolve(dst: Obj, dst_sub: U32, src: Obj, src_sub: U32, format: U32);
    L_TOPOLOGY topology = ls::topology(topology: U32);
    L_BLEND_FACTOR blend_factor = ls::blend_factor(factor: P<[f32; 4]>);
    L_STENCIL_REF stencil_ref = ls::stencil_ref(reference: U32);
    L_DEPTH_BOUNDS depth_bounds = ls::depth_bounds(min: F32, max: F32);
    L_SET_PIPELINE set_pipeline = crate::list::set_pipeline(pipeline: Obj);
    L_COMPUTE_TABLE compute_table = ls::compute_table(slot: U32, handle: Addr);
    L_GRAPHICS_TABLE graphics_table = ls::graphics_table(slot: U32, handle: Addr);
    L_COMPUTE_CONSTANT compute_constant = ls::compute_constant(slot: U32, value: U32, offset: U32);
    L_GRAPHICS_CONSTANT graphics_constant = ls::graphics_constant(slot: U32, value: U32, offset: U32);
    L_COMPUTE_VIEW compute_view = ls::compute_view(slot: U32, address: Addr);
    L_GRAPHICS_VIEW graphics_view = ls::graphics_view(slot: U32, address: Addr);
    L_INDEX_BUFFER index_buffer = ls::index_buffer(view: P<crate::draw::IndexView>);
    L_EXECUTE_INDIRECT execute_indirect = crate::list::execute_indirect(signature: Obj, max: U32, arguments: Obj, offset: U64, count: Obj, count_offset: U64);
    L_COPY_MEMORY copy_memory = crate::list::copy_memory(dst: Addr, src: Addr, len: U64, flags: U32);
    L_WRITE32 write32 = crate::list::write32(address: Addr, value: U32, flush: U32, flags: U32);
    L_WRITE64 write64 = crate::list::write64(address: Addr, value: U64, flush: U32, flags: U32);
    L_WAIT_VALUE wait_value = crate::list::wait_value(address: Addr, comparison: U32, reference: U64);
    L_WAIT_VALUE64 wait_value64 = crate::list::wait_value64(address: Addr, comparison: U32, reference: U64);
    L_QUERY_BEGIN query_begin = crate::list::query_begin(heap: Obj, kind: U32, index: U32);
    L_QUERY_END query_end = crate::list::query_end(heap: Obj, kind: U32, index: U32);
    L_RESOLVE_QUERIES resolve_queries = crate::list::resolve_queries(heap: Obj, kind: U32, first: U32, count: U32, buffer: Obj, offset: U64);
    A_RESET allocator_reset = crate::list::allocator_reset() -> crate::object::HRESULT;
    D_CREATE_CBV create_cbv = crate::descriptor::create_cbv(desc: P<[u32; 4]>, handle: Addr);
    D_CREATE_SRV create_srv = crate::descriptor::create_srv(resource: Obj, desc: P<[u32; 10]>, handle: Addr);
    D_CREATE_UAV create_uav = crate::descriptor::create_uav(resource: Obj, counter: Obj, desc: P<[u32; 10]>, handle: Addr);
    D_CREATE_RTV create_rtv = crate::descriptor::create_rtv(resource: Obj, desc: P<[u32; 6]>, handle: Addr);
    D_CREATE_DSV create_dsv = crate::descriptor::create_dsv(resource: Obj, desc: P<[u32; 6]>, handle: Addr);
    D_CREATE_SAMPLER create_sampler = crate::descriptor::create_sampler(desc: P<[u32; 13]>, handle: Addr);
    D_CREATE_SAMPLER_X create_sampler_x = crate::descriptor::create_sampler_x(desc: P<[u32; 27]>, handle: Addr);
    D_CREATE_PLACED_SRV create_placed_srv = crate::descriptor::create_placed_srv(resource: P<[u32; 14]>, desc: P<[u32; 16]>, handle: Addr);
    D_CREATE_PLACED_UAV create_placed_uav = crate::descriptor::create_placed_uav(resource: P<[u32; 14]>, desc: P<[u32; 16]>, handle: Addr);
    D_COPY_DESCRIPTORS_SIMPLE copy_descriptors_simple = crate::descriptor::copy_simple(count: U32, dst: Addr, src: Addr, kind: U32);
    D_UNREGISTER_POOL unregister_page_pool = crate::resource::unregister_page_pool(handle: Usize) -> crate::object::HRESULT;
    D_REGISTER_POOL register_page_pool = crate::resource::register_page_pool(address: U64, pages: U32, out: Room<usize>) -> crate::object::HRESULT;
    D_FRAME_WAIT frame_wait = crate::frame::wait(kind: U32, timeout_ms: U32, list: Skip<*const u8>, flags: U32, token: Room<u64>) -> crate::object::HRESULT;
    D_SET_INTERVAL set_interval = crate::frame::set_interval(output: Skip<This>, length: U32, period: U32, flags: U32) -> crate::object::HRESULT;
    D_SCHEDULE schedule = crate::frame::schedule(kind: U32, offset: U32, list: Skip<*const u8>, flags: U32) -> crate::object::HRESULT;
}

/// Calls method `method` again on `this` with the record's arguments. The
/// record's id and handed-back values are read by the method's replay.
pub(crate) fn replay(
    method: u16,
    this_id: u32,
    this: This,
    d: &mut Dec<'_>,
    cx: &Ctx,
) -> Result<(), Short> {
    if let Some(r) = replay_plain(method, this, d, cx) {
        return r;
    }
    custom::replay(method, this_id, this, d, cx)
}

// ---- traced tables -------------------------------------------------------------

/// Every method with a shim: (the method, its shim).
fn shims() -> &'static std::collections::HashMap<usize, usize> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<usize, usize>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        PLAIN
            .iter()
            .map(|&(_, f, s)| (f as usize, s as usize))
            .chain(custom::all_shims().map(|(f, s)| (f as usize, s as usize)))
            .collect()
    })
}

/// Our objects' static tables and their slot counts.
fn known_tables() -> Vec<(*const *const (), usize)> {
    vec![
        crate::device::FUNCTIONS.slots(),
        crate::list::LIST_FUNCTIONS.slots(),
        crate::list::NEWER_LIST_FUNCTIONS.slots(),
        crate::list::ALLOCATOR_FUNCTIONS.slots(),
        crate::queue::FUNCTIONS.slots(),
        crate::queue::NEWER_FUNCTIONS.slots(),
        crate::fence::FUNCTIONS.slots(),
        crate::descriptor::FUNCTIONS.slots(),
        crate::resource::HEAP_FUNCTIONS.slots(),
        crate::resource::RESOURCE_FUNCTIONS.slots(),
        crate::pipeline::FUNCTIONS.slots(),
        crate::root::FUNCTIONS.slots(),
        crate::signature::FUNCTIONS.slots(),
        crate::query::FUNCTIONS.slots(),
    ]
}

/// The traced copy of `table` (one of [`known_tables`]): each slot with a
/// shim points at it, the rest as they were. Made once per table, kept for
/// the process. `None` for a table we don't know (left as it is).
pub(crate) fn traced_of(table: *const *const ()) -> Option<*const *const ()> {
    use std::sync::Mutex;
    static TABLES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, t)) = tables
        .iter()
        .find(|(o, t)| *o == table as usize || *t == table as usize)
    {
        return Some(t as *const *const ());
    }
    let len = known_tables().into_iter().find(|(t, _)| *t == table)?.1;
    let map = shims();
    // SAFETY: `table` is one of our static tables of `len` slots.
    let slots = unsafe { std::slice::from_raw_parts(table, len) };
    let copy: Vec<*const ()> = slots
        .iter()
        .map(|&f| match map.get(&(f as usize)) {
            Some(&s) => s as *const (),
            None => f,
        })
        .collect();
    let leaked: &'static [*const ()] = Box::leak(copy.into_boxed_slice());
    tables.push((table as usize, leaked.as_ptr() as usize));
    Some(leaked.as_ptr())
}
