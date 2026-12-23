//! The caches of translated views: what they keep, and what ends an entry.

use super::*;

// XLAT-2: every plain buffer outcome packs whole (round trip through the
// cache), one with a strides address that isn't its title address is
// refused, and the checker counts agreement and differences by kind.
#[test]
fn vk_cpu_xlat2_packs_translations_and_checks_them() {
    use xlat2::{At, DenseXlat, Pack};
    let title = 0x3_0000_1000u64;
    let all = [
        Xlat {
            desc: BufferDesc::Cbv {
                address: 0xAB_0000,
                len: 256,
            },
            raw: code(NullKind::Uniform),
            stride: 0,
            address: 0,
            title,
            texel: None,
        },
        Xlat {
            desc: BufferDesc::Storage {
                address: 0xAC_0000,
                len: 4096,
                writable: true,
            },
            raw: code(NullKind::Storage) | HAS_STRIDE,
            stride: 16,
            address: title,
            title,
            texel: None,
        },
        Xlat {
            desc: BufferDesc::Texel {
                address: 0xAD_0000,
                len: 1024,
                format: vk::Format::R32G32B32A32_SFLOAT,
                writable: false,
            },
            raw: code(NullKind::UniformTexel) | HAS_STRIDE,
            stride: 4,
            address: title,
            title,
            texel: None,
        },
        // Wave 11B: a typed view's storage descriptor with its texel one.
        Xlat {
            desc: BufferDesc::Storage {
                address: 0xAF_0000,
                len: 512,
                writable: true,
            },
            raw: code(NullKind::Storage) | HAS_TEXEL | HAS_STRIDE,
            stride: 4,
            address: title,
            title,
            texel: Some(vk::Format::R32_UINT),
        },
    ];
    let c = DenseXlat::new();
    for (n, x) in all.iter().enumerate() {
        let (s, l, w) = x.pack().expect("packs");
        assert_eq!((s, l), (title, x.card().1));
        assert_eq!(Xlat::unpack(s, l, w), Some(*x));
        assert!(c.put(At::Dense(n as u32), n as u64, 1, x));
        assert_eq!(
            c.get(At::Dense(n as u32), n as u64, |_, _, _| true),
            Some(*x)
        );
    }
    let odd = Xlat {
        address: title + 4,
        ..all[1]
    };
    assert_eq!(odd.pack(), None, "strides address is the title's");
    // Wave 11B: the texel descriptor is the storage one's range, access
    // and the kept format; a texel format kept with any other kind of
    // descriptor does not pack.
    assert_eq!(
        all[3].texel_desc(),
        Some(BufferDesc::Texel {
            address: 0xAF_0000,
            len: 512,
            format: vk::Format::R32_UINT,
            writable: true,
        })
    );
    assert_eq!(all[1].texel_desc(), None);
    let cbv_texel = Xlat {
        texel: Some(vk::Format::R32_UINT),
        ..all[0]
    };
    assert_eq!(cbv_texel.pack(), None, "texel only with a storage one");
    let texel_texel = Xlat {
        texel: Some(vk::Format::R32_UINT),
        ..all[2]
    };
    assert_eq!(texel_texel.pack(), None);
    // The checker: equal is ok; another descriptor, or none from the
    // full path, is bad and counted by the kept one's kind.
    let mut m = SyncMeters::default();
    xlat2_check([0; 3], &all[1], Some(&all[1]), &mut m);
    let moved = Xlat {
        desc: BufferDesc::Storage {
            address: 0xFF_0000,
            len: 4096,
            writable: true,
        },
        ..all[1]
    };
    xlat2_check([0; 3], &all[1], Some(&moved), &mut m);
    xlat2_check([0; 3], &all[0], None, &mut m);
    assert_eq!(m.x2[xlat2::CHECK_OK], 1);
    assert_eq!(m.x2[xlat2::CHECK_BAD], 2);
    assert_eq!(m.x2[xlat2::BAD_BY_KIND + 1], 1, "storage");
    assert_eq!(m.x2[xlat2::BAD_BY_KIND + 3], 1, "none from the full path");
}

// vk-desc-micro-opt: a pinned buffer translation (class B: its kind byte
// says it pins) packs whole with its pin flag; the wide check takes a
// slot that pins a range, names an image or holds a texel descriptor,
// never one with a BDA record or an acceleration structure, and the
// plain check (B4's card path) is unchanged.
#[test]
fn vk_cpu_xlat2_wide_keeps_pinned_and_takes_more_slots() {
    use xlat2::{At, DenseXlat, Pack};
    let title = 0x3_0000_2000u64;
    let pinned = Xlat {
        desc: BufferDesc::Storage {
            address: 0xAE_0000,
            len: 2048,
            writable: false,
        },
        raw: code(NullKind::Storage) | HAS_TITLE | HAS_STRIDE,
        stride: 4,
        address: title,
        title,
        texel: None,
    };
    let (s, l, w) = pinned.pack().expect("packs");
    assert_eq!((s, l), (title, 2048), "the pin's range is the span");
    assert_eq!(Xlat::unpack(s, l, w), Some(pinned));
    let c = DenseXlat::new();
    assert!(c.put(At::Dense(9), 9, 1, &pinned));
    assert_eq!(c.get(At::Dense(9), 9, |_, _, _| true), Some(pinned));
    for before in [
        0,
        code(NullKind::Storage) | HAS_TITLE,
        code(NullKind::Uniform) | HAS_TITLE,
        code(NullKind::SampledImage),
        code(NullKind::StorageImage) | HAS_TITLE,
        code(NullKind::Storage) | HAS_TEXEL | HAS_STRIDE,
    ] {
        assert!(xlat_ok_before(before, true), "{before:#x}");
    }
    for flag in [HAS_REC, HAS_ACCEL] {
        assert!(
            !xlat_ok_before(code(NullKind::Storage) | flag, true),
            "{flag:#x}"
        );
        assert!(
            !xlat_ok_before(code(NullKind::SampledImage) | flag, true),
            "{flag:#x}"
        );
    }
    for before in [
        code(NullKind::Storage) | HAS_TITLE,
        code(NullKind::SampledImage),
        code(NullKind::Storage) | HAS_TEXEL,
    ] {
        assert!(!xlat_ok_before(before, false), "{before:#x}");
        assert!(!xlat_plain_before(before), "{before:#x}");
    }
    assert!(xlat_ok_before(code(NullKind::Storage) | HAS_STRIDE, false));
    // Why a slow-path record skipped or did not fill the cache.
    assert_eq!(why_skip(code(NullKind::Storage) | HAS_TEXEL), 0);
    assert_eq!(why_skip(code(NullKind::Storage) | HAS_TITLE | HAS_TEXEL), 1);
    assert_eq!(why_skip(code(NullKind::StorageImage)), 2);
    assert_eq!(why_skip(code(NullKind::Storage) | HAS_REC), 3);
    assert_eq!(why_unkept(0, code(NullKind::Uniform)), 4);
    assert_eq!(why_unkept(1, code(NullKind::Storage) | HAS_TEXEL), 5);
    assert_eq!(why_unkept(1, code(NullKind::Storage) | HAS_TITLE), 6);
    assert_eq!(why_unkept(0, code(NullKind::Uniform) | HAS_TITLE), 6);
    assert_eq!(why_unkept(1, code(NullKind::Storage)), 7);
    assert_eq!(why_unkept(3, 0), 8);
}

// T2.1b: a texture view's outcome packs whole (descriptor bytes up to
// the heap's 16, the image, resource, texture id, the swap count's low
// bits, sampled or storage) and nothing it can't keep packs.
#[test]
fn vk_cpu_xlat2_texture_views_pack_whole() {
    use xlat2::{At, DenseXlat, Pack};
    let desc = |n: u8, len: u8| {
        let mut bytes = [0u8; victory_vk::desc::DESC_BYTES_MAX];
        for (i, b) in bytes.iter_mut().take(usize::from(len)).enumerate() {
            *b = n.wrapping_mul(31).wrapping_add(i as u8) | 1;
        }
        victory_vk::desc::DescBytes { bytes, len }
    };
    let x = |n: u64, unordered: bool, len: u8| TexXlat {
        resource: 0x7FF0_1234_5000 + n as usize * 0x40,
        texture_id: 1000 + n,
        swaps: (n as u32) * 3,
        image: vk::Handle::from_raw(0x0000_0201_DEAD_0000 + n * 0x100),
        bytes: desc(n as u8, len),
        unordered,
        is_handle: false,
        is_placed: false,
    };
    let all = [
        x(1, false, 4),
        x(2, true, 16),
        x(3, false, 16),
        x(4, true, 8),
    ];
    let c = DenseXlat::new();
    for (i, v) in all.iter().enumerate() {
        let (s, l, w) = v.pack().expect("packs");
        assert_eq!(TexXlat::unpack(s, l, w), Some(*v), "round trip {i}");
        assert!(c.put(At::Dense(i as u32), i as u64, 0, v));
        assert_eq!(
            c.get(At::Dense(i as u32), i as u64, |_, _, _| true),
            Some(*v)
        );
    }
    // The swap count is kept by its low 24 bits (with the image).
    let wide = TexXlat {
        swaps: 1 << 24 | 5,
        ..all[0]
    };
    let (s, l, w) = wide.pack().unwrap();
    let back = TexXlat::unpack(s, l, w).unwrap();
    assert_eq!(back.swaps, 5);
    assert_eq!(back, wide, "equal by the kept bits");
    // Bytes past the descriptor's length are not part of it.
    let mut tail = all[0];
    tail.bytes.bytes[20] = 0xAA;
    assert_eq!(tail, all[0]);
    let (s, l, w) = tail.pack().unwrap();
    assert_eq!(TexXlat::unpack(s, l, w).unwrap().bytes.bytes[20], 0);
    // Not kept: wider than the heap's stride, no texture, an id past u32.
    assert_eq!(x(5, false, 17).pack(), None);
    assert_eq!(
        TexXlat {
            texture_id: 0,
            ..all[0]
        }
        .pack(),
        None
    );
    assert_eq!(
        TexXlat {
            texture_id: 1 << 32,
            ..all[0]
        }
        .pack(),
        None
    );
    // Every field counts.
    assert_ne!(x(1, true, 4), all[0], "kind");
    assert_ne!(
        TexXlat {
            resource: 1,
            ..all[0]
        },
        all[0]
    );
    assert_ne!(TexXlat { swaps: 1, ..all[0] }, all[0]);
    assert_ne!(
        TexXlat {
            image: vk::Image::null(),
            ..all[0]
        },
        all[0]
    );
    assert_ne!(
        TexXlat {
            bytes: desc(9, 4),
            ..all[0]
        },
        all[0]
    );
    // Wave H6b: handle & placed flags round-trip through pack/unpack and
    // participate in equality.
    for (is_handle, is_placed) in [(true, false), (false, true), (true, true)] {
        let hp = TexXlat {
            is_handle,
            is_placed,
            ..all[0]
        };
        let (s, l, w) = hp.pack().expect("packs handle/placed");
        assert_eq!(TexXlat::unpack(s, l, w), Some(hp));
        assert_ne!(hp, all[0]);
    }
}

// T2.1b: the checker compares a texture hit with the full path's
// outcome and the slot it left (kind byte, texture id), byte for byte.
#[test]
fn vk_cpu_xlat2_texture_check_catches_any_difference() {
    let kept = TexXlat {
        resource: 0x7FF0_0000_1000,
        texture_id: 42,
        swaps: 2,
        image: vk::Handle::from_raw(0x5000),
        bytes: victory_vk::desc::DescBytes {
            bytes: [7; victory_vk::desc::DESC_BYTES_MAX],
            len: 16,
        },
        unordered: false,
        is_handle: false,
        is_placed: false,
    };
    let raw = code(NullKind::SampledImage);
    let mut m = SyncMeters::default();
    xlat2_tex_check([0; 3], &kept, Some(&kept), raw, 42, &mut m);
    assert_eq!(m.x2[xlat2::TEX_CHECK_OK], 1);
    assert_eq!(m.x2[xlat2::TEX_CHECK_BAD], 0);
    let mut byte = kept;
    byte.bytes.bytes[15] = 8;
    let swapped = TexXlat { swaps: 3, ..kept };
    let moved = TexXlat {
        image: vk::Handle::from_raw(0x6000),
        ..kept
    };
    for full in [Some(&byte), Some(&swapped), Some(&moved), None] {
        xlat2_tex_check([0; 3], &kept, full, raw, 42, &mut m);
    }
    // The full path's slot: a storage kind, another texture.
    xlat2_tex_check(
        [0; 3],
        &kept,
        Some(&kept),
        code(NullKind::StorageImage),
        42,
        &mut m,
    );
    xlat2_tex_check([0; 3], &kept, Some(&kept), raw, 43, &mut m);
    assert_eq!(m.x2[xlat2::TEX_CHECK_OK], 1);
    assert_eq!(m.x2[xlat2::TEX_CHECK_BAD], 6);
    assert_eq!(m.x2[xlat2::CHECK_BAD], 6, "in the line's check_bad too");
    const {
        assert!(xlat2::TEX_CHECK_BAD < xlat2::N_COUNTS);
    }
    // A slot a texture hit can take: no title range, texel, record or
    // acceleration structure (an image or a strided buffer before is
    // fine).
    assert!(tex_xlat_plain_before(0));
    assert!(tex_xlat_plain_before(code(NullKind::SampledImage)));
    assert!(tex_xlat_plain_before(code(NullKind::Storage) | HAS_STRIDE));
    for flag in [HAS_TITLE, HAS_TEXEL, HAS_REC, HAS_ACCEL] {
        assert!(!tex_xlat_plain_before(code(NullKind::StorageImage) | flag));
    }
}

// vk-desc-fast: the translated-record cache gives back what was put for a
// key under the same owner only: another key (also one on the same
// entry), another owner, or an owner taken again after another, misses.
#[test]
fn vk_cpu_xlat_cache_keeps_records_per_owner() {
    let x = |n: u64| Xlat {
        desc: BufferDesc::Storage {
            address: 0x1000 * n,
            len: 256,
            writable: false,
        },
        raw: code(NullKind::Storage) | HAS_STRIDE,
        stride: 16,
        address: 0x2000 * n,
        title: 0x2000 * n,
        texel: None,
    };
    let held = std::rc::Rc::new(());
    let mut c: xlat::Cache<Xlat, std::rc::Rc<()>> = xlat::Cache::default();
    // Nothing before an owner (and owner 0 is none).
    assert_eq!(c.get(0, 7), None);
    c.put(0, 7, x(1));
    assert_eq!(c.get(0, 7), None);
    c.own(0xA0, || held.clone());
    assert_eq!(c.get(0xA0, 7), None, "empty");
    c.put(0xA0, 7, x(1));
    assert_eq!(c.get(0xA0, 7), Some(x(1)));
    assert_eq!(c.get(0xA0, 8), None, "another key");
    assert_eq!(c.get(0xB0, 7), None, "another owner");
    // A put under an owner that is not the cache's is dropped.
    c.put(0xB0, 9, x(2));
    assert_eq!(c.get(0xB0, 9), None);
    // The holder keeps the owner alive while it owns the entries.
    assert_eq!(std::rc::Rc::strong_count(&held), 2);
    // Keys that land on one entry: the last put stands, the other misses.
    let mut collide = None;
    for k in 8..100_000u64 {
        c.put(0xA0, k, x(3));
        if c.get(0xA0, 7).is_none() {
            collide = Some(k);
            break;
        }
    }
    let k = collide.expect("some key shares key 7's entry");
    assert_eq!(c.get(0xA0, k), Some(x(3)));
    c.put(0xA0, 7, x(1));
    // A new owner drops everything, and taking the old one back does not
    // bring its entries back (its address may be another table's now).
    c.own(0xB0, || held.clone());
    assert_eq!(c.get(0xB0, 7), None);
    c.own(0xA0, || held.clone());
    assert_eq!(c.get(0xA0, 7), None);
    assert_eq!(std::rc::Rc::strong_count(&held), 2, "one holder at a time");
}

// vk-desc-fast: a cached record is written only over a slot whose kind
// byte needs nothing let go of: no image (reverse map, image array), no
// pinned title range, texel descriptor, BDA record or acceleration
// structure. A buffer's strides entry is handled by the write.
#[test]
fn vk_cpu_xlat_writes_only_over_plain_slots() {
    assert!(xlat_plain_before(0), "never written");
    for k in [
        NullKind::Uniform,
        NullKind::Storage,
        NullKind::UniformTexel,
        NullKind::StorageTexel,
    ] {
        assert!(xlat_plain_before(code(k)), "{k:?}");
        assert!(xlat_plain_before(code(k) | HAS_STRIDE), "{k:?} strided");
        for flag in [HAS_TITLE, HAS_TEXEL, HAS_REC, HAS_ACCEL] {
            assert!(!xlat_plain_before(code(k) | flag), "{k:?} {flag:#x}");
        }
    }
    assert!(!xlat_plain_before(code(NullKind::SampledImage)));
    assert!(!xlat_plain_before(code(NullKind::StorageImage)));
}

// vk-desc-fast: a record key names its view exactly (the cache's key), and
// a constant view's words always still name it (no `LIVE` read); an entry
// past every made one does not.
#[test]
fn vk_cpu_xlat_keys_and_validity() {
    let tag = crate::descriptor::VIEW_TAG;
    let a = [tag, 0x1000, (1 << 30) | 0x100];
    let b = [tag, 0x1001, (1 << 30) | 0x100];
    assert_ne!(
        crate::descriptor::record_key(a),
        crate::descriptor::record_key(b)
    );
    assert!(crate::descriptor::record_still_names(a));
    assert!(!crate::descriptor::record_still_names([
        tag,
        0x0FFF_FFFF,
        7
    ]));
    assert!(!crate::descriptor::record_still_names([0x1234_5678, 1, 2]));
}

// P3, vk-lead 12-02: the sync tells a changed record from the one last
// seen by its fingerprint: equal for the same words, different for
// neighbours (entries i and i + 1 of one generation), zero for none.
#[test]
fn vk_cpu_record_fingerprints_tell_records_apart() {
    let tag = u32::from_le_bytes(*b"vVIE");
    assert_eq!(fingerprint([0, 0, 0]), 0);
    assert_ne!(fingerprint([tag, 2, 1]), fingerprint([tag, 3, 1]));
    assert_ne!(fingerprint([tag, 2, 1]), fingerprint([tag, 2, 2]));
    assert_eq!(fingerprint([tag, 2, 1]), fingerprint([tag, 2, 1]));
    assert_ne!(fingerprint([tag, 0, 0]), 0);
    let bytes: Vec<u8> = [tag, 7, 9, 0xaaaa]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(words_of(&bytes), Some([tag, 7, 9]));
    assert_eq!(words_of(&bytes[..11]), None);
}
