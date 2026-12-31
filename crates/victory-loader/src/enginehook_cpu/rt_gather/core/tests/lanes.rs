use super::*;

/// A small generator of the same numbers at every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A float of an ordinary size, now and then an odd one.
    fn float(&mut self) -> f32 {
        let n = self.next();
        match n % 61 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::NAN,
            3 => f32::INFINITY,
            4 => f32::MIN_POSITIVE / 2.0,
            5 => f32::from_bits(n as u32),
            _ => ((n >> 8) as u32 % 2_000_000) as f32 / 1000.0 - 500.0,
        }
    }
}

fn bits(b: &Batch) -> Vec<u32> {
    [b.d2, b.widest, b.size, b.fade]
        .iter()
        .flatten()
        .map(|f| f.to_bits())
        .collect()
}

#[test]
fn every_form_makes_the_plain_forms_bits() {
    let all = forms();
    assert_eq!(all.last().map(|f| f.0), Some("plain"));
    assert_eq!(
        form().0,
        all[0].0,
        "the widest the processor has is the one chosen"
    );
    println!(
        "forms checked on this processor: {:?}",
        all.iter().map(|f| f.0).collect::<Vec<_>>()
    );
    let mut n = Numbers(0x9E37_79B9_7F4A_7C15);
    for round in 0..20_000 {
        let mut b = Batch::default();
        for k in 0..N {
            (b.x[k], b.y[k], b.z[k], b.s0[k], b.s1[k], b.height[k]) = (
                n.float(),
                n.float(),
                n.float(),
                n.float(),
                n.float(),
                n.float(),
            );
        }
        let c = Same {
            camera: [n.float(), n.float(), n.float()],
            width: n.float(),
            fades: round % 3 != 0,
            v338: n.float(),
            v570: n.float(),
            v4f4: n.float(),
            x14: n.float(),
            v574: n.float(),
            near: n.float(),
            inverse: n.float(),
            fade2: n.float(),
            fade3: n.float(),
        };
        let mut reference = b.clone();
        plain(&c, &mut reference);
        for (name, form) in &all {
            let mut made = b.clone();
            form(&c, &mut made);
            assert_eq!(
                bits(&made),
                bits(&reference),
                "{name}, round {round}: {c:?} {b:?}"
            );
        }
    }
}

#[test]
fn without_a_fade_the_fades_numbers_are_left_alone() {
    let mut b = Batch {
        fade: [7.0; N],
        ..Batch::default()
    };
    for (_, form) in forms() {
        form(
            &Same {
                width: 2.0,
                ..Same::default()
            },
            &mut b,
        );
        assert_eq!(b.fade, [7.0; N]);
        assert_eq!((b.widest[0], b.size[0], b.d2[0]), (1.0, 2.0, 0.0));
    }
}
