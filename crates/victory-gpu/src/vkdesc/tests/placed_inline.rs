//! The page sync's inline paths against the plan of the whole view.

use super::*;
use crate::descriptor::{placed_storage_inline, view_of_words};

/// A small xorshift: the same cases every run.
struct Rand(u64);

impl Rand {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }
}

/// What the sync writes inline for a placed buffer view's record words is
/// what the full path plans for the view they name: the same address, length,
/// stride and access, for the raw and structured views, and nothing for any
/// other (a typed view, an empty one, one at no address, a texture).
#[test]
fn placed_buffers_written_inline_are_the_ones_planned() {
    const RAW: u32 = 1;
    let null = std::ptr::null();
    let slots = [0u64; 4];
    let at = slots.as_ptr() as u64;
    let mut r = Rand(0x5EED_1234_ABCD_0001);
    let (mut inline, mut left) = (0, 0);
    for _ in 0..4000 {
        // R32_TYPELESS, R8G8B8A8_UNORM, R16_UINT, none, one of no format.
        let format = r.of(&[39u32, 28, 57, 0, 200]);
        let stride = r.of(&[0u32, 4, 12, 16, 256]);
        let raw = r.of(&[0, RAW]);
        let (first, num) = (r.below(5000) as u32, r.of(&[0u32, 1, 7, 4096]));
        let address = r.of(&[0u64, 0x1000, 0x12_3456_7890, 0xff_ffff_0000]);
        let unordered = r.below(2) == 1;
        // A buffer nine times in ten.
        let resource = r.of(&[1u32, 1, 1, 1, 1, 1, 1, 1, 1, 3]);
        let mut res = [0u32; 14];
        res[0] = resource;
        let words = if unordered {
            let mut w = uav_words(first, num, stride, raw, format, address);
            if resource != 1 {
                w[1] = 4;
            }
            w
        } else {
            let mut w = srv_words(first, num, stride, raw, format, address);
            if resource != 1 {
                w[1] = 4;
            }
            w
        };
        if unordered {
            crate::descriptor::create_placed_uav(null, &res, &words, at);
        } else {
            crate::descriptor::create_placed_srv(null, &res, &words, at);
        }
        let record = crate::descriptor::record_words(at);
        let got = placed_storage_inline(record);
        let Some(view) = view_of_words(record) else {
            assert_eq!(got, None, "no view: {words:x?}");
            continue;
        };
        let storage = |stride: u32| stride > 0;
        let planned = match plan(&view, |_| None) {
            // A typed view may be planned as a storage buffer (without the
            // texel array): the inline path leaves it to the full one.
            Plan::Buffer {
                address: a,
                len,
                shape: Shape::Storage,
                writable,
                stride,
            } if structured_or_raw(&view) && storage(stride) && len > 0 && address != 0 => {
                Some((a, len, stride, writable))
            }
            _ => None,
        };
        assert_eq!(got, planned, "{unordered} {resource} {words:x?}");
        inline += u32::from(got.is_some());
        left += u32::from(got.is_none());
    }
    assert!(inline > 500 && left > 500, "{inline} inline, {left} left");
}

/// Whether a placed buffer view reads its memory as bytes or structures, not
/// through a format.
fn structured_or_raw(view: &View) -> bool {
    let View::Placed(unordered, resource, desc) = view else {
        return false;
    };
    let words: &[u32; 10] = desc[..10].try_into().unwrap();
    let bv = if *unordered {
        victory_decode::view::uav_buffer(words)
    } else {
        victory_decode::view::srv_buffer(words)
    };
    resource[0] == 1 && (bv.stride > 0 || bv.raw)
}
