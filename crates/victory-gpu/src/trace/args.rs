//! How a method's arguments are written into a call record and read back
//! for the replay: one [`Arg`] per kind of argument. Object pointers become
//! object ids ([`capture::id_of`], [`Rx::obj`]); addresses that may lie in
//! memory of ours (descriptor heaps we allocate, fences) go through the
//! replay's address map ([`Rx::addr`]); title memory is the same address in
//! both processes. What a pointer points at is copied whole: the title's
//! stack is gone by the replay.

use super::format::{Dec, Enc, Short};
use crate::object::{Iid, This};

/// What the replay gives arguments: objects by id, addresses mapped.
pub(crate) trait Rx {
    /// The replay's object for a captured id (null for 0 or one not made).
    fn obj(&self, id: u32) -> This;
    /// A captured address in the replay (title memory: the same).
    fn addr(&self, at: u64) -> u64;
}

/// One kind of argument.
pub(crate) trait Arg {
    /// The argument's type in the method's signature.
    type T: Copy;
    /// What the replay keeps alive across the call.
    type Hold;
    fn enc(e: &mut Enc, v: Self::T);
    fn dec(d: &mut Dec<'_>, rx: &dyn Rx) -> Result<Self::Hold, Short>;
    fn get(h: &mut Self::Hold) -> Self::T;
}

macro_rules! plain {
    ($name:ident, $t:ty, $put:ident, $read:ident) => {
        pub(crate) struct $name;
        impl Arg for $name {
            type T = $t;
            type Hold = $t;
            fn enc(e: &mut Enc, v: $t) {
                e.$put(v as _);
            }
            fn dec(d: &mut Dec<'_>, _: &dyn Rx) -> Result<$t, Short> {
                Ok(d.$read()? as $t)
            }
            fn get(h: &mut $t) -> $t {
                *h
            }
        }
    };
}

plain!(U32, u32, u32, u32);
plain!(U64, u64, u64, u64);
plain!(I32, i32, i32, i32);
plain!(Usize, usize, u64, u64);

pub(crate) struct F32;
impl Arg for F32 {
    type T = f32;
    type Hold = f32;
    fn enc(e: &mut Enc, v: f32) {
        e.f32(v);
    }
    fn dec(d: &mut Dec<'_>, _: &dyn Rx) -> Result<f32, Short> {
        d.f32()
    }
    fn get(h: &mut f32) -> f32 {
        *h
    }
}

/// An object (one of ours), as its id.
pub(crate) struct Obj;
impl Arg for Obj {
    type T = This;
    type Hold = This;
    fn enc(e: &mut Enc, v: This) {
        e.u32(super::capture::id_of(v));
    }
    fn dec(d: &mut Dec<'_>, rx: &dyn Rx) -> Result<This, Short> {
        Ok(rx.obj(d.u32()?))
    }
    fn get(h: &mut This) -> This {
        *h
    }
}

/// An address or descriptor handle (mapped in the replay).
pub(crate) struct Addr;
impl Arg for Addr {
    type T = u64;
    type Hold = u64;
    fn enc(e: &mut Enc, v: u64) {
        e.u64(v);
    }
    fn dec(d: &mut Dec<'_>, rx: &dyn Rx) -> Result<u64, Short> {
        Ok(rx.addr(d.u64()?))
    }
    fn get(h: &mut u64) -> u64 {
        *h
    }
}

/// An interface id (16 bytes; null as zeros and a flag).
pub(crate) struct IidArg;
impl Arg for IidArg {
    type T = *const Iid;
    type Hold = Option<Box<Iid>>;
    fn enc(e: &mut Enc, v: *const Iid) {
        // SAFETY: the title passes an id or null.
        match unsafe { v.as_ref() } {
            None => e.u8(0),
            Some(iid) => e.u8(1).raw(iid),
        };
    }
    fn dec(d: &mut Dec<'_>, _: &dyn Rx) -> Result<Self::Hold, Short> {
        Ok(match d.u8()? {
            0 => None,
            _ => Some(Box::new(d.take(16)?.try_into().map_err(|_| Short)?)),
        })
    }
    fn get(h: &mut Self::Hold) -> *const Iid {
        h.as_deref().map_or(std::ptr::null(), |i| i as *const Iid)
    }
}

/// An object handed out (`out`): nothing recorded before the call; the
/// replay's room for it.
pub(crate) struct Out;
impl Arg for Out {
    type T = *mut This;
    type Hold = Box<This>;
    fn enc(_: &mut Enc, _: *mut This) {}
    fn dec(_: &mut Dec<'_>, _: &dyn Rx) -> Result<Box<This>, Short> {
        Ok(Box::new(std::ptr::null()))
    }
    fn get(h: &mut Box<This>) -> *mut This {
        &mut **h
    }
}

/// A pointer to one plain value (copied whole; null kept).
pub(crate) struct P<T>(std::marker::PhantomData<T>);
impl<T: Copy> Arg for P<T> {
    type T = *const T;
    type Hold = Option<Box<T>>;
    fn enc(e: &mut Enc, v: *const T) {
        if v.is_null() {
            e.u8(0);
        } else {
            // SAFETY: the title passes a value or null; as bytes.
            let bytes = unsafe { std::slice::from_raw_parts(v.cast::<u8>(), size_of::<T>()) };
            e.u8(1).raw(bytes);
        }
    }
    fn dec(d: &mut Dec<'_>, _: &dyn Rx) -> Result<Self::Hold, Short> {
        Ok(match d.u8()? {
            0 => None,
            _ => Some(Box::new(read_pod::<T>(d.take(size_of::<T>())?))),
        })
    }
    fn get(h: &mut Self::Hold) -> *const T {
        h.as_deref().map_or(std::ptr::null(), |v| v as *const T)
    }
}

/// A pointer to `BYTES` bytes (at most 64) whose type is `T` (a
/// description followed by more the method reads, a clear value): copied
/// whole into 8-byte aligned room.
pub(crate) struct PN<T, const BYTES: usize>(std::marker::PhantomData<T>);
impl<T, const BYTES: usize> Arg for PN<T, BYTES> {
    type T = *const T;
    type Hold = Option<Box<[u64; 8]>>;
    fn enc(e: &mut Enc, v: *const T) {
        const { assert!(BYTES <= 64) };
        if v.is_null() {
            e.u8(0);
        } else {
            // SAFETY: the title passes `BYTES` readable bytes or null.
            let bytes = unsafe { std::slice::from_raw_parts(v.cast::<u8>(), BYTES) };
            e.u8(1).raw(bytes);
        }
    }
    fn dec(d: &mut Dec<'_>, _: &dyn Rx) -> Result<Self::Hold, Short> {
        Ok(match d.u8()? {
            0 => None,
            _ => {
                let b = d.take(BYTES)?;
                let mut room = Box::new([0u64; 8]);
                // SAFETY: the room holds 64 bytes, `BYTES` at most.
                unsafe {
                    std::ptr::copy_nonoverlapping(b.as_ptr(), room.as_mut_ptr().cast(), BYTES)
                };
                Some(room)
            }
        })
    }
    fn get(h: &mut Self::Hold) -> *const T {
        h.as_deref().map_or(std::ptr::null(), |r| r.as_ptr().cast())
    }
}

/// Room the method writes a value into (a handle, a token): nothing
/// recorded; the replay's room is zeroed.
pub(crate) struct Room<T>(std::marker::PhantomData<T>);
impl<T: Copy> Arg for Room<T> {
    type T = *mut T;
    type Hold = Box<std::mem::MaybeUninit<T>>;
    fn enc(_: &mut Enc, _: *mut T) {}
    fn dec(_: &mut Dec<'_>, _: &dyn Rx) -> Result<Self::Hold, Short> {
        Ok(Box::new(std::mem::MaybeUninit::zeroed()))
    }
    fn get(h: &mut Self::Hold) -> *mut T {
        h.as_mut_ptr()
    }
}

/// An argument not recorded: the replay passes zero (null for a pointer).
pub(crate) struct Skip<T>(std::marker::PhantomData<T>);
impl<T: Copy> Arg for Skip<T> {
    type T = T;
    type Hold = ();
    fn enc(_: &mut Enc, _: T) {}
    fn dec(_: &mut Dec<'_>, _: &dyn Rx) -> Result<(), Short> {
        Ok(())
    }
    fn get(_: &mut ()) -> T {
        // SAFETY: only used for integers and raw pointers, for which all
        // zero bytes is a valid value (zero, null).
        unsafe { std::mem::zeroed() }
    }
}

/// A plain value from bytes (unaligned).
pub(crate) fn read_pod<T: Copy>(b: &[u8]) -> T {
    assert!(b.len() >= size_of::<T>());
    // SAFETY: `size_of::<T>()` bytes; `T` is plain data.
    unsafe { b.as_ptr().cast::<T>().read_unaligned() }
}

/// `n` plain values at `p` (null kept apart from empty).
pub(crate) fn enc_arr<T: Copy>(e: &mut Enc, p: *const T, n: usize) {
    if p.is_null() {
        e.u8(0);
        return;
    }
    // SAFETY: the title passes `n` values at `p`.
    let bytes = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n * size_of::<T>()) };
    e.u8(1).bytes(bytes);
}

/// What [`enc_arr`] wrote, as values (`None`: null).
pub(crate) fn dec_arr<T: Copy>(d: &mut Dec<'_>) -> Result<Option<Vec<T>>, Short> {
    if d.u8()? == 0 {
        return Ok(None);
    }
    let b = d.bytes()?;
    if size_of::<T>() == 0 || b.len() % size_of::<T>() != 0 {
        return Err(Short);
    }
    Ok(Some(
        b.chunks_exact(size_of::<T>()).map(read_pod::<T>).collect(),
    ))
}

/// The pointer the replay passes for a decoded array.
pub(crate) fn arr_ptr<T>(v: &Option<Vec<T>>) -> *const T {
    v.as_ref().map_or(std::ptr::null(), |v| v.as_ptr())
}

/// `n` objects at `p`, as ids.
pub(crate) fn enc_objs(e: &mut Enc, p: *const This, n: usize) {
    if p.is_null() {
        e.u8(0);
        return;
    }
    e.u8(1).var(n as u64);
    for i in 0..n {
        // SAFETY: the title passes `n` objects at `p`.
        e.u32(super::capture::id_of(unsafe { *p.add(i) }));
    }
}

/// What [`enc_objs`] wrote, as the replay's objects.
pub(crate) fn dec_objs(d: &mut Dec<'_>, rx: &dyn Rx) -> Result<Option<Vec<This>>, Short> {
    if d.u8()? == 0 {
        return Ok(None);
    }
    let n = d.var()? as usize;
    let mut v = Vec::with_capacity(n.min(1 << 16));
    for _ in 0..n {
        v.push(rx.obj(d.u32()?));
    }
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoRx;
    impl Rx for NoRx {
        fn obj(&self, id: u32) -> This {
            id as usize as This
        }
        fn addr(&self, at: u64) -> u64 {
            at ^ 1
        }
    }

    #[test]
    fn plain_values_and_pointers_round_trip() {
        let mut e = Enc::new();
        U32::enc(&mut e, 7);
        I32::enc(&mut e, -2);
        F32::enc(&mut e, 0.25);
        Addr::enc(&mut e, 0x1000);
        let v = [1u32, 2, 3, 4, 5, 6];
        P::<[u32; 6]>::enc(&mut e, &v);
        P::<[u32; 6]>::enc(&mut e, std::ptr::null());
        Skip::<*const u8>::enc(&mut e, std::ptr::null());
        enc_arr(&mut e, [9u64, 8].as_ptr(), 2);
        enc_arr::<u64>(&mut e, std::ptr::null(), 0);
        let mut d = Dec::new(&e.0);
        let rx = NoRx;
        assert_eq!(U32::dec(&mut d, &rx).unwrap(), 7);
        assert_eq!(I32::dec(&mut d, &rx).unwrap(), -2);
        assert_eq!(F32::dec(&mut d, &rx).unwrap(), 0.25);
        assert_eq!(Addr::dec(&mut d, &rx).unwrap(), 0x1001, "mapped");
        let mut h = P::<[u32; 6]>::dec(&mut d, &rx).unwrap();
        // SAFETY: the decoded box.
        assert_eq!(unsafe { *P::<[u32; 6]>::get(&mut h) }, v);
        let mut h = P::<[u32; 6]>::dec(&mut d, &rx).unwrap();
        assert!(P::<[u32; 6]>::get(&mut h).is_null());
        let mut h = Skip::<*const u8>::dec(&mut d, &rx).unwrap();
        assert!(Skip::<*const u8>::get(&mut h).is_null());
        assert_eq!(dec_arr::<u64>(&mut d).unwrap(), Some(vec![9, 8]));
        assert_eq!(dec_arr::<u64>(&mut d).unwrap(), None);
        assert_eq!(d.left(), 0);
    }
}
