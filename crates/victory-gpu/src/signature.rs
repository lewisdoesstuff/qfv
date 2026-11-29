//! Command signatures: the record layout of indirect execution. Kept for
//! translating it later.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{
    self, COMMAND_SIGNATURE, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const SIGNATURE_IIDS: [Iid; 4] = [
    guid(
        0xc36a797c,
        0xec80,
        0x4f0a,
        [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Desc {
    stride: u32,
    count: u32,
    /// Each a type and up to three 32-bit fields.
    arguments: *const [u32; 4],
    nodes: u32,
}

#[repr(C)]
struct Signature {
    object: Object,
    stride: u32,
    arguments: Vec<[u32; 4]>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    root: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.arguments.is_null() && desc.count > 0 {
        return E_INVALIDARG;
    }
    let arguments = if desc.count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` argument descriptions.
        unsafe { std::slice::from_raw_parts(desc.arguments, desc.count as usize) }.to_vec()
    };
    tracing::debug!(stride = desc.stride, ?arguments, "command signature");
    census(desc.stride, &arguments, !root.is_null());
    let signature = Box::new(Signature {
        object: Object::new(&FUNCTIONS),
        stride: desc.stride,
        arguments,
    });
    object::hand_out(COMMAND_SIGNATURE, signature, iid, &SIGNATURE_IIDS, out)
}

/// The D3D12 name of an indirect argument type; `None` for one D3D12 has
/// not (a console-only kind).
fn kind_name(kind: u32) -> Option<&'static str> {
    Some(match kind {
        0 => "draw",
        1 => "draw indexed",
        2 => "dispatch",
        3 => "vertex buffer view",
        4 => "index buffer view",
        5 => "constants",
        6 => "constant buffer view",
        7 => "shader resource view",
        8 => "unordered access view",
        9 => "dispatch rays",
        10 => "dispatch mesh",
        _ => return None,
    })
}

/// U7 (redesign-cpu-2026-11-30 §5): each distinct layout the title makes,
/// once, at info: its stride, whether it names a root signature, and each
/// argument by type with its fields, any type D3D12 has not (a descriptor
/// table or pipeline per record, say) marked. Decides whether
/// ExecuteIndirect can pass through one to one.
fn census(stride: u32, arguments: &[[u32; 4]], rooted: bool) {
    static SEEN: std::sync::Mutex<Vec<(u32, Vec<[u32; 4]>, bool)>> =
        std::sync::Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen
            .iter()
            .any(|(s, a, r)| *s == stride && a == arguments && *r == rooted)
        {
            return;
        }
        seen.push((stride, arguments.to_vec(), rooted));
    }
    let console_only = arguments
        .iter()
        .filter(|a| kind_name(a[0]).is_none())
        .count();
    let text: Vec<String> = arguments
        .iter()
        .map(|a| match kind_name(a[0]) {
            Some(name) => format!("{name} [{}, {}, {}]", a[1], a[2], a[3]),
            None => format!(
                "CONSOLE-ONLY type {:#x} [{:#x}, {:#x}, {:#x}]",
                a[0], a[1], a[2], a[3]
            ),
        })
        .collect();
    tracing::info!(
        "command signature made (U7): stride {stride}, {} root signature, {} arguments, {console_only} of a type D3D12 has not: {}",
        if rooted { "with a" } else { "no" },
        arguments.len(),
        text.join("; ")
    );
}

/// A signature's record stride and arguments (type, then up to three
/// fields each).
pub(crate) fn layout<'a>(this: This) -> Option<(u32, &'a [[u32; 4]])> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our signatures.
    let s = unsafe { &*this.cast::<Signature>() };
    Some((s.stride, &s.arguments))
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &SIGNATURE_IIDS).then_some(this);
    object::answer(COMMAND_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Signature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<COMMAND_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
