//! The cull view's far corners computed in double precision.
//!
//! Each frame the title builds its cull view (`title+a1c600`) from a view slot:
//! its camera at `+0x40`, its projection at `+0x80` and its viewport at
//! `+0x200`, row-vector 4x4 matrices of `f32`. It asks `title+55ca220` for the
//! world points of the viewport's four corners at depth 0 and depth 1, and
//! builds the cull area from them. That function multiplies the three matrices
//! and inverts the product in `f32` with reciprocal estimates. With the far
//! plane at 10,000 and near at 0.05, at depth 1 `w` is about 1e-4 before the
//! divide: rounding moves each far corner by a hundred units or more between
//! frames while the camera stands still, causing nearby flowers and small props
//! at the area's edge to drop out for single frames.
//!
//! The eight calls to `title+55ca220` are retargeted to [`corner`], which
//! calls the title's function and then recomputes the far point from the same
//! matrices in `f64`. The near point and everything else stay the title's.
//!
//! `VICTORY_FIX_CULL_AREA=0` keeps the title's far points.
//!
//! Ported from PengVIn 0.3.2 by joshdude (`cull_area.rs`, GPL-3.0-or-later),
//! via `sanzaru-js/Bedrock` (`apps/larp/src/cull_area.rs`, GPL-3.0-or-later).

use super::super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "cull-area",
    switch: "VICTORY_FIX_CULL_AREA",
    class: Class::Fix,
    what: "the cull area's far corners are computed in double precision",
    plan,
    live: None,
    report: None,
};

/// `title+55ca220`: prologue and loads of the camera and projection from `rcx`.
const CORNER: usize = 0x55C_A220;
const CORNER_ENTRY: &[u8] = &[
    0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x6C, 0x24, 0x70, 0xC5, 0x78, 0x29,
    0x64, 0x24, 0x60, 0xC5, 0x78, 0x29, 0x5C, 0x24, 0x50, 0xC5, 0x78, 0x29, 0x54, 0x24, 0x40, 0xC5,
    0x78, 0x29, 0x4C, 0x24, 0x30, 0xC5, 0x78, 0x29, 0x44, 0x24, 0x20, 0xC5, 0xF8, 0x29, 0x7C, 0x24,
    0x10, 0xC5, 0xF8, 0x29, 0x34, 0x24, 0xC5, 0xF8, 0x28, 0xA9, 0x90, 0x00, 0x00, 0x00, 0xC4, 0xE2,
    0x79, 0x18, 0x41, 0x44, 0xC5, 0x78, 0x28, 0x81, 0xB0, 0x00, 0x00, 0x00, 0xC4, 0x62, 0x79, 0x18,
    0x49, 0x4C, 0xC5, 0xF8, 0x28, 0xB1, 0x80, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x79, 0x18, 0x59, 0x40,
    0xC5, 0xF8, 0x28, 0xB9, 0xA0, 0x00, 0x00, 0x00,
];

/// The eight calls inside `title+a1c600`: four for the 5-point area, four for
/// the 8-point area.
const CALLS: [(usize, [u8; 5]); 8] = [
    (0xA1_C6C9, [0xE8, 0x52, 0xDB, 0xBA, 0x04]),
    (0xA1_C6E6, [0xE8, 0x35, 0xDB, 0xBA, 0x04]),
    (0xA1_C703, [0xE8, 0x18, 0xDB, 0xBA, 0x04]),
    (0xA1_C720, [0xE8, 0xFB, 0xDA, 0xBA, 0x04]),
    (0xA1_C8AB, [0xE8, 0x70, 0xD9, 0xBA, 0x04]),
    (0xA1_C8CD, [0xE8, 0x4E, 0xD9, 0xBA, 0x04]),
    (0xA1_C8EF, [0xE8, 0x2C, 0xD9, 0xBA, 0x04]),
    (0xA1_C914, [0xE8, 0x07, 0xD9, 0xBA, 0x04]),
];

const CAMERA: usize = 0x40;
const PROJECTION: usize = 0x80;
const VIEWPORT: usize = 0x200;

type CornerFn = extern "win64" fn(*const u8, f32, f32, *mut [f32; 4], *mut [f32; 4]);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("cull area corner", CORNER, CORNER_ENTRY)?;
    for (at, call) in CALLS {
        d.retarget("cull area call", at, call, corner as *const () as usize)?;
    }
    Ok("far corners computed in f64 (8 calls)".into())
}

extern "win64" fn corner(slot: *const u8, x: f32, y: f32, near: *mut [f32; 4], far: *mut [f32; 4]) {
    // SAFETY: `plan` checked the prologue at `CORNER`, and the caller holds
    // valid `slot`, `near`, and `far` pointers for the title's signature.
    unsafe {
        let f: CornerFn = std::mem::transmute(title(CORNER));
        f(slot, x, y, near, far);
    }
    if slot.is_null() || far.is_null() {
        return;
    }
    // SAFETY: the slot the title's function just read its three 4x4 matrices from.
    let matrix = |at: usize| unsafe { slot.add(at).cast::<[f32; 16]>().read_unaligned() };
    if let Some(point) = far_point(
        &matrix(CAMERA),
        &matrix(PROJECTION),
        &matrix(VIEWPORT),
        x,
        y,
    ) {
        // SAFETY: the point the title's function just wrote.
        unsafe { far.write_unaligned(point) };
    }
}

type Matrix = [[f64; 4]; 4];

fn widened(m: &[f32; 16]) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| f64::from(m[r * 4 + c])))
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

/// Gauss-Jordan with partial pivoting; `None` for a singular/non-finite matrix.
fn inverse(m: &Matrix) -> Option<Matrix> {
    let mut a = *m;
    let mut inv: Matrix =
        std::array::from_fn(|r| std::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        a.swap(pivot, col);
        inv.swap(pivot, col);
        let d = a[col][col];
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        for c in 0..4 {
            a[col][c] /= d;
            inv[col][c] /= d;
        }
        for r in (0..4).filter(|&r| r != col) {
            let k = a[r][col];
            for c in 0..4 {
                a[r][c] -= k * a[col][c];
                inv[r][c] -= k * inv[col][c];
            }
        }
    }
    Some(inv)
}

/// World point corresponding to viewport `(x, y)` at depth `1.0`, computed in `f64`.
fn far_point(
    camera: &[f32; 16],
    projection: &[f32; 16],
    viewport: &[f32; 16],
    x: f32,
    y: f32,
) -> Option<[f32; 4]> {
    let to_viewport = product(
        &product(&widened(camera), &widened(projection)),
        &widened(viewport),
    );
    let from_viewport = inverse(&to_viewport)?;
    let at = [f64::from(x), f64::from(y), 1.0, 1.0];
    let h: [f64; 4] = std::array::from_fn(|c| (0..4).map(|k| at[k] * from_viewport[k][c]).sum());
    let point = [
        (h[0] / h[3]) as f32,
        (h[1] / h[3]) as f32,
        (h[2] / h[3]) as f32,
        1.0,
    ];
    point.iter().all(|v| v.is_finite()).then_some(point)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn title_like(c: [f32; 3], jitter: [f32; 2]) -> ([f32; 16], [f32; 16], [f32; 16]) {
        let camera = [
            0.0, 1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            c[1], -c[0], -c[2], 1.0,
        ];
        let projection = [
            1.218_750_1,
            0.0,
            0.0,
            0.0, //
            0.0,
            2.166_667,
            0.0,
            0.0, //
            jitter[0],
            jitter[1],
            -1.000_005,
            -1.0, //
            0.0,
            0.0,
            -0.050_000_25,
            0.0,
        ];
        let viewport = [
            208.0, 0.0, 0.0, 0.0, //
            0.0, -120.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            208.0, 120.0, 0.0, 1.0,
        ];
        (camera, projection, viewport)
    }

    const CORNERS: [([f32; 2], [f64; 2]); 4] = [
        ([0.0, 0.0], [-1.0, 1.0]),
        ([416.0, 0.0], [1.0, 1.0]),
        ([416.0, 240.0], [1.0, -1.0]),
        ([0.0, 240.0], [-1.0, -1.0]),
    ];

    fn exact(c: [f32; 3], jitter: [f32; 2], ndc: [f64; 2]) -> [f64; 3] {
        let (_, projection, _) = title_like(c, jitter);
        let p = |i: usize| f64::from(projection[i]);
        let z = p(14) / (p(11) - p(10));
        let seen =
            |axis: usize| (ndc[axis] * z * p(11) - z * f64::from(jitter[axis])) / p(axis * 5);
        [
            f64::from(c[0]) + seen(1),
            f64::from(c[1]) - seen(0),
            f64::from(c[2]) + z,
        ]
    }

    fn off(got: [f32; 4], want: [f64; 3]) -> f64 {
        (0..3)
            .map(|k| (f64::from(got[k]) - want[k]).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    const PLACE: [f32; 3] = [-3805.496, -6096.4756, 2592.5566];

    #[test]
    fn far_corners_lie_on_the_far_plane_through_the_viewport_corners() {
        for jitter in [[0.0, 0.0], [0.0007, -0.0011]] {
            let (camera, projection, viewport) = title_like(PLACE, jitter);
            for ([x, y], ndc) in CORNERS {
                let got = far_point(&camera, &projection, &viewport, x, y).expect("invertible");
                assert!(
                    off(got, exact(PLACE, jitter, ndc)) < 0.02,
                    "{x} {y}: {got:?}"
                );
                assert_eq!(got[3], 1.0);
            }
        }
    }

    #[test]
    fn a_view_with_no_inverse_leaves_the_titles_point() {
        let (camera, projection, _) = title_like(PLACE, [0.0; 2]);
        assert_eq!(far_point(&camera, &projection, &[0.0; 16], 0.0, 0.0), None);
        assert_eq!(far_point(&camera, &[f32::NAN; 16], &camera, 0.0, 0.0), None);
    }
}
