//! Textures on the real card.

use super::*;

// vk-lead 12-02 (rung 1, run 1114): a texture released before any batch flushed its creation
// transition takes the transition out of the prelude when it retires, so the next batch never
// records a barrier on the destroyed image (the run's crash: nvoglv64 read 0x33a inside
// Prelude::record, the first batch after a 10 s pipeline stall). Fails on the code before: the
// transition stayed queued.
#[test]
fn gpu_vk_tex_a_texture_released_before_its_transition_ran_leaves_the_prelude() {
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    let card: Arc<dyn TexCard> = Arc::new(BackendTexCard::new(backend));
    t.attach(card);
    let d = plain(64, 64, RGBA8, 1);
    let size = victory_decode::texture::layout(&d).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let vt = t
        .get_or_create(key(77), &d, mem.ptr as u64)
        .expect("create");
    let image = vt.texture().image;
    assert!(
        backend.prelude.queued(image),
        "the creation transition is queued"
    );
    drop(vt);
    assert!(t.release(&key(77), || {}, || {}, || {}));
    t.drain_dead();
    assert!(
        !backend.prelude.queued(image),
        "the retired image's transition left the prelude"
    );
    // A batch records what is left of the prelude; the dead image is not in it.
    let h = backend.submit.handle();
    let e = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
    assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
    let t0 = std::time::Instant::now();
    while backend.submit.retire().pending() > 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    victory_vk::platform::host_free(mem);
    invariant(&t.counters());
}

// ---- the real card ----

/// One backend for the process (made on first use).
pub(super) fn real_backend() -> &'static victory_vk::backend::Backend {
    use std::sync::OnceLock;
    static B: OnceLock<&'static victory_vk::backend::Backend> = OnceLock::new();
    B.get_or_init(|| {
        crate::gate::card("vk_tex");
        let dir: &'static tempfile::TempDir = Box::leak(Box::new(tempfile::tempdir().unwrap()));
        let cfg = victory_vk::backend::Config {
            // `VICTORY_VK_VVL=1` (the validation layer, which `Device::new`
            // reads itself) and the config agree; the gpu tests that check
            // for validation errors read them with `take_messages`.
            vvl: std::env::var("VICTORY_VK_VVL").is_ok_and(|v| v == "1"),
            heap_slots: victory_vk::desc::TITLE_SLOTS,
            sampler_slots: 4096,
            compile_threads: 1,
            cache_dir: dir.path().to_path_buf(),
            staging_slab: 64 << 20,
            staging_slabs: 2,
            fence_slots: 64,
            device_extra: Default::default(),
            hdr: None,
        };
        Box::leak(Box::new(victory_vk::backend::Backend::new(&cfg).unwrap()))
    })
}

/// Sampled descs a title makes, by hand: runs 1000 and the other house runs
/// log only the *depth + unordered access* descs (below), so these are
/// representative, not logged: an RGBA8 chain, BC7 and BC1 (a cube) in the
/// library's 4 KiB pick, and a linear 16-bit texture.
fn sampled_descs() -> Vec<(&'static str, Desc)> {
    vec![
        ("rgba8 256 chain", plain(256, 256, RGBA8, 0)),
        ("bc7 512 chain", plain(512, 512, 98, 0)),
        (
            "bc1 cube 128",
            Desc {
                depth_or_array_size: 6,
                ..plain(128, 128, 71, 0)
            },
        ),
        (
            "r16 linear 100x60",
            Desc {
                layout: 1,
                ..plain(100, 60, 56, 1)
            },
        ),
    ]
}

/// The descs run 1000 (`runs/1000-house-rel-pgo-use/victory.log`, "depth
/// texture with unordered access") logged, flags and all: shadow-cascade
/// style arrays of format 53, and the 2560x1440 targets (19, 118). The card
/// makes them with no source.
fn logged_depth_descs() -> Vec<(&'static str, Desc)> {
    let uav = 2_150_629_382;
    let d = |w: u64, h: u32, layers: u16, format: u32, flags: u32| Desc {
        depth_or_array_size: layers,
        flags,
        ..plain(w, h, format, 1)
    };
    vec![
        ("512x512x1 f53", d(512, 512, 1, 53, uav)),
        ("256x256x3 f53", d(256, 256, 3, 53, uav)),
        ("128x128x6 f53", d(128, 128, 6, 53, uav)),
        ("2560x1440 f19", d(2560, 1440, 1, 19, 25_165_830)),
        ("2560x1440 f118", d(2560, 1440, 1, 118, uav)),
    ]
}

/// A by-hand `tex::TextureDesc` for a 2-D sampled texture (what
/// `texture_desc` must produce for it; the real-card test below must not
/// depend on the todo).
fn by_hand(d: &Desc, address: u64) -> tex::TextureDesc {
    let s = source_layout(d).expect("a layout");
    tex::TextureDesc {
        dxgi: d.format,
        image_type: vk::ImageType::TYPE_2D,
        extent: vk::Extent3D {
            width: s.width,
            height: s.height,
            depth: 1,
        },
        mips: s.mips,
        layers: s.layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED,
        source: Some(tex::Source {
            address,
            tiling: s.swizzle,
            subresources: s.subresources,
        }),
    }
}

/// Creates a texture with the real card from `td` over a class A host
/// buffer, writes the buffer from the CPU, uploads every dirty subresource
/// in a release-like item and waits for it.
fn create_and_upload(
    backend: &'static victory_vk::backend::Backend,
    card: &BackendTexCard,
    n: u32,
    desc: &Desc,
    make_desc: &dyn Fn(&Desc, u64) -> tex::TextureDesc,
) {
    use victory_vk::submit::QueueKind;
    let size = victory_decode::texture::layout(desc).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let address = mem.ptr as u64;
    assert!(
        !backend.engine.pages.window().contains(address),
        "the host buffer fell in the pool window"
    );
    let td = make_desc(desc, address);
    let t = card.create(TextureId(n), &td, None).unwrap();
    assert_ne!(t.image, vk::Image::null());
    assert_eq!(!backend.engine.textures.is_empty(), td.source.is_some());
    let h = backend.submit.handle();
    // The creation prelude (UNDEFINED -> GENERAL, the zero fill).
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    // The CPU write, then the upload of what it dirtied.
    // SAFETY: `mem` is `mem.len >= size` bytes of our own committed memory.
    unsafe { std::ptr::write_bytes(mem.ptr, 0x5a, size) };
    let all = tex::dirty_subresources(
        &t,
        Range {
            start: address,
            end: address + size as u64,
        },
    );
    assert_eq!(all.len(), td.source.as_ref().unwrap().subresources.len());
    let mut tickets = Vec::new();
    let mut rest = None;
    let epoch = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
            rest = Some(card.record_upload(
                &Rec {
                    device: Some(d),
                    cb,
                },
                &t,
                &all,
                &mut tickets,
            ));
        })
        .unwrap();
    assert_eq!(
        rest.unwrap().unwrap(),
        tex::Uploaded::default(),
        "all of it done, the ring not full"
    );
    assert!(!tickets.is_empty());
    backend.staging.commit(&tickets, epoch);
    assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
    backend.staging.recycle(epoch);
    card.retire(t, epoch);
    assert!(backend.engine.textures.is_empty());
    victory_vk::platform::host_free(mem);
}

#[test]
fn gpu_vk_tex_card_creates_and_uploads_hand_built_descs_on_the_real_backend() {
    // The card seam alone (no table, no conversion): `tex::create`, an upload
    // after a CPU write through `record_upload`, `tex::retire`.
    let backend = real_backend();
    let card = BackendTexCard::new(backend);
    for (n, (name, d)) in sampled_descs().iter().enumerate() {
        eprintln!("case {name}");
        create_and_upload(backend, &card, 1 + n as u32, d, &by_hand);
    }
    // The logged depth descs make an image with no source.
    for (n, (name, d)) in logged_depth_descs().iter().enumerate() {
        eprintln!("case {name}");
        // The description's own extent and layers (the layout may not know
        // these console format numbers).
        let td = tex::TextureDesc {
            dxgi: victory_decode::format::pc_format(d.format),
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: d.width as u32,
                height: d.height,
                depth: 1,
            },
            mips: u32::from(d.mip_levels),
            layers: u32::from(d.depth_or_array_size),
            samples: vk::SampleCountFlags::TYPE_1,
            usage: usage_of_by_hand(d.flags),
            source: None,
        };
        match card.create(TextureId(100 + n as u32), &td, None) {
            Ok(t) => {
                if d.format == 118 {
                    // Console D16 + S8 (the title's 2560x1440 depth target)
                    // is the PC's D24S8 through `pc_format`, with both
                    // aspects.
                    assert_eq!(t.format, vk::Format::D24_UNORM_S8_UINT, "{name}");
                    let info = victory_vk::fmt::from_dxgi(td.dxgi).unwrap();
                    assert_eq!(
                        info.aspect,
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                    );
                }
                // The creation prelude names the image: out before it goes.
                let h = backend.submit.handle();
                let e = h
                    .run_item(
                        victory_vk::submit::QueueKind::Graphics,
                        GpuEpoch::default(),
                        &mut |dev, cb| backend.prelude.record(dev, cb),
                    )
                    .unwrap();
                assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
                card.retire(t, e);
            }
            Err(e) => panic!("{name}: refused: {e}"),
        }
    }
}

/// `usage_of`'s table for the logged flags, by hand (the real function is
/// todo): depth + sampled, and storage for a colour image only (a
/// depth/stencil image can't be a storage image: WP-M18b).
fn usage_of_by_hand(flags: u32) -> vk::ImageUsageFlags {
    let mut u = vk::ImageUsageFlags::SAMPLED;
    if flags & 2 != 0 {
        u |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if flags & 4 != 0 && flags & 2 == 0 {
        u |= vk::ImageUsageFlags::STORAGE;
    }
    u
}

#[test]
fn gpu_vk_tex_title_descs_through_the_table_and_the_hook_on_the_real_backend() {
    // The whole path on the real backend: `get_or_create` (conversion and
    // `tex::create`), an upload after a CPU write through the hook body, and
    // Release with its drain.
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    t.attach(Arc::new(BackendTexCard::new(backend)));
    let h = backend.submit.handle();
    let mut n = 0u64;
    for (name, d) in sampled_descs().into_iter().chain(logged_depth_descs()) {
        n += 1;
        eprintln!("case {name}");
        let size = victory_decode::texture::layout(&d).unwrap().size as usize;
        let mem = host_alloc_outside_window(backend, size);
        let address = mem.ptr as u64;
        let vt = match t.get_or_create(key(n), &d, address) {
            Ok(vt) => vt,
            Err(e) => panic!("{name}: {e:?}"),
        };
        h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
        if vt.texture().desc.source.is_some() {
            // SAFETY: our own committed memory, `size` bytes.
            unsafe { std::ptr::write_bytes(mem.ptr, 0x5a, size) };
            let dirty = [(
                vt.texture_id(),
                Range {
                    start: address,
                    end: address + size as u64,
                },
            )];
            let mut tickets = Vec::new();
            let epoch = h
                .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
                    t.on_release_with(
                        &Rec {
                            device: Some(dev),
                            cb,
                        },
                        &dirty,
                        &mut tickets,
                    )
                })
                .unwrap();
            assert!(!tickets.is_empty(), "{name}: the hook recorded an upload");
            backend.staging.commit(&tickets, epoch);
            assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
            backend.staging.recycle(epoch);
        }
        drop(vt);
        assert!(t.release(&key(n), || {}, || {}, || {}));
        victory_vk::platform::host_free(mem);
    }
    let c = t.counters();
    invariant(&c);
    assert_eq!((c.live, c.dead_depth), (0, 0));
    assert!(backend.engine.textures.is_empty());
}

/// WP-M18b: D24S8 and D32S8 textures flagged for UAV and depth/stencil, made
/// through the real path, give no validation message (run with
/// `VICTORY_VK_VVL=1`) and no STORAGE usage.
#[test]
fn gpu_vk_tex_depth_stencil_with_uav_flags_makes_no_validation_messages() {
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let t = Textures::new();
    t.attach(Arc::new(BackendTexCard::new(backend)));
    let h = backend.submit.handle();
    // Messages of earlier tests in this process are theirs.
    let _ = victory_vk::device::take_messages();
    for (n, (name, format)) in [
        ("D24S8 (console 118)", 118u32),
        ("D32S8 (19)", 19),
        ("D32 (40)", 40),
    ]
    .into_iter()
    .enumerate()
    {
        let d = Desc {
            flags: 2 | 4,
            ..plain(256, 256, format, 1)
        };
        let vt = t
            .get_or_create(key(500 + n as u64), &d, addr(n as u64))
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(
            !vt.texture()
                .desc
                .usage
                .contains(vk::ImageUsageFlags::STORAGE),
            "{name}: no storage usage on a depth/stencil image"
        );
        h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |dev, cb| {
            backend.prelude.record(dev, cb)
        })
        .unwrap();
        drop(vt);
        assert!(t.release(&key(500 + n as u64), || {}, || {}, || {}));
    }
    t.drain_dead();
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

/// WP-M20a, the run 1120 case on the real backend: a texture over a class A
/// reservation the title made (write-watched, as xmem makes them), uploaded;
/// the CPU rewrites its bytes; nothing marks it but the heap's harvest at the
/// next `ExecuteCommandLists`; after that the hook uploads it again and the
/// image holds the new bytes (read back; run with `VICTORY_VK_VVL=1`).
#[test]
fn gpu_vk_tex_a_class_a_texture_the_cpu_rewrites_holds_the_new_bytes_after_the_harvest() {
    use crate::vk_arenas::{Arenas, BackendCard};
    use crate::vk_heap::{Config, Heap, SourceClass, Space, WinSpace};
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let _ = victory_vk::device::take_messages();
    // The title's reservation: write-watched memory below 2^40, committed,
    // reported to the glue as class A (a home in the engine's table).
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let len = MIB;
    let at = WinSpace
        .reserve(
            len,
            crate::vk_heap::REGION_LOWEST,
            crate::vk_heap::REGION_HIGHEST,
            true,
        )
        .expect("address space");
    assert!(WinSpace.commit(at, len));
    arenas.on_reserved(at as usize, len as usize, 0x2004, 0x3000);
    arenas.on_committed(at as usize, len as usize);
    let heap = Arc::new(Heap::with_config(
        arenas.clone(),
        Arc::new(WinSpace),
        Arc::new(crate::vk_heap::testing::NeverLater),
        Config::default(),
    ));
    let card = BackendTexCard::new(backend);
    assert!(card.sources.set(heap.clone()).is_ok());
    let t = Textures::new();
    t.attach(Arc::new(card));
    // 64x64 RGBA8, linear: one subresource, 256-byte rows (what comes back is
    // what was written).
    let desc = Desc {
        layout: 1,
        ..plain(64, 64, RGBA8, 1)
    };
    let size = victory_decode::texture::layout(&desc).unwrap().size as usize;
    assert_eq!(size, 64 * 64 * 4, "tight rows");
    let source = at + 0x2000;
    let vt = t.get_or_create(key(1), &desc, source).expect("made");
    assert_eq!(vt.source_class(), SourceClass::TitleWatched);
    let h = backend.submit.handle();
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    let write = |seed: u8| {
        // SAFETY: committed memory of ours, `len` bytes, `source` inside it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(source as *mut u8, size) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = seed.wrapping_add((i * 7 % 251) as u8);
        }
        bytes.to_vec()
    };
    let upload = |dirty: &[(TextureId, Range)]| {
        let mut tickets = Vec::new();
        let epoch = h
            .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
                t.on_release_with(
                    &Rec {
                        device: Some(d),
                        cb,
                    },
                    dirty,
                    &mut tickets,
                )
            })
            .unwrap();
        assert!(!tickets.is_empty(), "the hook recorded an upload");
        backend.staging.commit(&tickets, epoch);
        assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
        backend.staging.recycle(epoch);
        epoch
    };
    let read = |epoch: GpuEpoch| {
        backend
            .read_back(
                vt.texture().image,
                vk::Extent2D {
                    width: 64,
                    height: 64,
                },
                4,
                epoch,
            )
            .expect("read back")
    };
    // First bytes, uploaded as the create's first marking would.
    let first = write(1);
    let all = [(vt.texture_id(), Range::new(source, size as u64))];
    assert_eq!(read(upload(&all)), first, "the first upload");
    // (Whatever the create marked is behind us.)
    let _ = backend.engine.begin_submission(0, &[]);
    // The CPU rewrites the texture's bytes. Nothing tells the engine: before
    // the harvest no submission names the texture (run 1120's green movie).
    let second = write(100);
    assert_ne!(first, second);
    assert!(
        !backend
            .engine
            .begin_submission(1, &[])
            .dirty_textures
            .iter()
            .any(|(id, _)| *id == vt.texture_id()),
        "nothing but the harvest can name it"
    );
    heap.harvest_writes();
    // After the harvest the engine's plan names the texture.
    let plan = backend.engine.begin_submission(2, &[]);
    let dirty: Vec<_> = plan
        .dirty_textures
        .iter()
        .filter(|(id, _)| *id == vt.texture_id())
        .copied()
        .collect();
    assert!(!dirty.is_empty(), "the harvest marked the texture");
    assert!(
        dirty
            .iter()
            .all(|&(_, r)| r.start >= source && r.end <= source + size as u64 + 0x1000),
        "inside the texture's pages: {dirty:?}"
    );
    assert_eq!(
        read(upload(&dirty)),
        second,
        "the image holds the CPU's new bytes"
    );
    // Nothing more to do until the CPU writes again.
    heap.harvest_writes();
    assert!(
        !backend
            .engine
            .begin_submission(3, &[])
            .dirty_textures
            .iter()
            .any(|(id, _)| *id == vt.texture_id())
    );
    let c = t.counters();
    assert!(c.class_reuploads[SourceClass::TitleWatched.index()] >= 1);
    let (errors, _warnings, first_error) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first_error:?}");
    drop(vt);
    assert!(t.release(&key(1), || {}, || {}, || {}));
    assert_eq!(heap.class_harvest(SourceClass::TitleWatched).1, 0);
}

/// WP-M20b, on the real backend (class A reservation, as M20a's test): the
/// title wrote the texture's bytes **before** its vk texture existed (made at
/// first use). Nothing writes it afterwards and no harvest runs; the create
/// marked the source, so the next submission's plan names the texture, the
/// hook uploads it, and a read of the image after that upload (what a list
/// recorded after the hook samples or copies) is the bytes. Run with
/// `VICTORY_VK_VVL=1`. (Covers plan -> hook -> image on the real engine,
/// staging ring and card; the recorder's own first use is vk-lead's path.)
#[test]
fn gpu_vk_tex_a_texture_made_over_bytes_written_before_holds_them_after_the_first_release() {
    use crate::vk_arenas::{Arenas, BackendCard};
    use crate::vk_heap::{Config, Heap, SourceClass, Space, WinSpace};
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let _ = victory_vk::device::take_messages();
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let len = MIB;
    let at = WinSpace
        .reserve(
            len,
            crate::vk_heap::REGION_LOWEST,
            crate::vk_heap::REGION_HIGHEST,
            true,
        )
        .expect("address space");
    assert!(WinSpace.commit(at, len));
    arenas.on_reserved(at as usize, len as usize, 0x2004, 0x3000);
    arenas.on_committed(at as usize, len as usize);
    let heap = Arc::new(Heap::with_config(
        arenas.clone(),
        Arc::new(WinSpace),
        Arc::new(crate::vk_heap::testing::NeverLater),
        Config::default(),
    ));
    let card = BackendTexCard::new(backend);
    assert!(card.sources.set(heap.clone()).is_ok());
    let t = Textures::new();
    t.attach(Arc::new(card));
    let desc = Desc {
        layout: 1,
        ..plain(64, 64, RGBA8, 1)
    };
    let size = victory_decode::texture::layout(&desc).unwrap().size as usize;
    let source = at + 0x2000;
    // The bytes are there first.
    // SAFETY: committed memory of ours, `len` bytes, `source` inside it.
    let bytes = unsafe { std::slice::from_raw_parts_mut(source as *mut u8, size) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = 9u8.wrapping_add((i * 13 % 249) as u8);
    }
    let want = bytes.to_vec();
    let _ = backend.engine.begin_submission(0, &[]); // earlier marks, gone
    let vt = t.get_or_create(key(2), &desc, source).expect("made");
    assert_eq!(vt.source_class(), SourceClass::TitleWatched);
    assert_eq!(t.counters().initial_marks, 1);
    let h = backend.submit.handle();
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    // The next submission: the plan names the texture; the hook uploads.
    let plan = backend.engine.begin_submission(1, &[]);
    let dirty: Vec<_> = plan
        .dirty_textures
        .iter()
        .filter(|(id, _)| *id == vt.texture_id())
        .copied()
        .collect();
    assert!(!dirty.is_empty(), "the create marked the source");
    let mut tickets = Vec::new();
    let epoch = h
        .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
            t.on_release_with(
                &Rec {
                    device: Some(d),
                    cb,
                },
                &dirty,
                &mut tickets,
            )
        })
        .unwrap();
    assert!(!tickets.is_empty(), "the hook recorded an upload");
    backend.staging.commit(&tickets, epoch);
    assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
    backend.staging.recycle(epoch);
    let got = backend
        .read_back(
            vt.texture().image,
            vk::Extent2D {
                width: 64,
                height: 64,
            },
            4,
            epoch,
        )
        .expect("read back");
    assert_eq!(got, want, "the image holds the bytes written before it");
    // Nothing more is marked.
    assert!(
        !backend
            .engine
            .begin_submission(2, &[])
            .dirty_textures
            .iter()
            .any(|(id, _)| *id == vt.texture_id())
    );
    let (errors, _warnings, first_error) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first_error:?}");
    drop(vt);
    assert!(t.release(&key(2), || {}, || {}, || {}));
}

#[test]
fn gpu_vk_tex_forget_watch_stops_the_engine_and_policy_and_retire_after_it_is_harmless() {
    // Release's step 1 on the real engine and policy; `tex::retire`'s own
    // forgets, later, are no-ops.
    let backend = real_backend();
    let card = BackendTexCard::new(backend);
    let d = plain(256, 256, RGBA8, 0);
    let size = victory_decode::texture::layout(&d).unwrap().size as usize;
    let mem = host_alloc_outside_window(backend, size);
    let address = mem.ptr as u64;
    let id = TextureId(200);
    let t = card.create(id, &by_hand(&d, address), None).unwrap();
    assert_eq!(backend.engine.textures.len(), 1);
    assert_eq!(backend.policy.wanted(id), Some(0));
    card.forget_watch(id);
    assert!(backend.engine.textures.is_empty());
    assert_eq!(backend.policy.wanted(id), None);
    // The range goes to a new texture (as freed title memory would); the
    // dead one's retire leaves that watch alone.
    let again = card
        .create(TextureId(201), &by_hand(&d, address), None)
        .unwrap();
    // The creation prelude goes out before the images are retired (it names
    // them: a later test's release would otherwise record dead images).
    let h = backend.submit.handle();
    let e = h
        .run_item(
            victory_vk::submit::QueueKind::Graphics,
            GpuEpoch::default(),
            &mut |dev, cb| backend.prelude.record(dev, cb),
        )
        .unwrap();
    assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
    card.retire(t, backend.submit.handle().submitted());
    assert_eq!(backend.engine.textures.len(), 1);
    assert_eq!(backend.policy.wanted(TextureId(201)), Some(0));
    card.retire(again, backend.submit.handle().submitted());
    assert!(backend.engine.textures.is_empty());
    victory_vk::platform::host_free(mem);
}

/// WP-M28, on the real backend (class A reservation, as M20a's test): a
/// superseded texture no slot names goes stale when the title's rewrite is
/// found dirty: no upload, the image keeps the old bytes. The title writes
/// again, unseen. A slot names it (`on_named_with`): every subresource is
/// queued, and the next release's upload makes the image hold the **new**
/// bytes (read back from the card copy). Run with `VICTORY_VK_VVL=1`.
#[test]
fn gpu_vk_tex_m28_a_stale_texture_named_again_holds_the_new_bytes() {
    use crate::vk_arenas::{Arenas, BackendCard};
    use crate::vk_heap::{Config, Heap, SourceClass, Space, WinSpace};
    use victory_vk::submit::QueueKind;
    let backend = real_backend();
    let _ = victory_vk::device::take_messages();
    let arenas = Arc::new(Arenas::new());
    arenas.attach(Arc::new(BackendCard::new(backend)));
    let len = MIB;
    let at = WinSpace
        .reserve(
            len,
            crate::vk_heap::REGION_LOWEST,
            crate::vk_heap::REGION_HIGHEST,
            true,
        )
        .expect("address space");
    assert!(WinSpace.commit(at, len));
    arenas.on_reserved(at as usize, len as usize, 0x2004, 0x3000);
    arenas.on_committed(at as usize, len as usize);
    let heap = Arc::new(Heap::with_config(
        arenas.clone(),
        Arc::new(WinSpace),
        Arc::new(crate::vk_heap::testing::NeverLater),
        Config::default(),
    ));
    let card = BackendTexCard::new(backend);
    assert!(card.sources.set(heap.clone()).is_ok());
    let t = Textures::new();
    t.attach(Arc::new(card));
    t.stale_on.store(true, Relaxed);
    let desc = Desc {
        layout: 1,
        ..plain(64, 64, RGBA8, 1)
    };
    let size = victory_decode::texture::layout(&desc).unwrap().size as usize;
    let source = at + 0x2000;
    let vt = t.get_or_create(key(1), &desc, source).expect("made");
    assert_eq!(vt.source_class(), SourceClass::TitleWatched);
    // No heap slot names it: the real reverse map has none. (The audit's
    // flag, `superseded`, is set below by hand; its own tests are M25's.)
    assert_eq!(
        crate::vkdesc::slots_naming(&[(key(1), vt.id())]),
        vec![0],
        "no slot names it"
    );
    let h = backend.submit.handle();
    h.run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
        backend.prelude.record(d, cb)
    })
    .unwrap();
    let write = |seed: u8| {
        // SAFETY: committed memory of ours, `len` bytes, `source` inside it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(source as *mut u8, size) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = seed.wrapping_add((i * 7 % 251) as u8);
        }
        bytes.to_vec()
    };
    // One release: the hook over `dirty`; the tickets it made (none when the
    // texture was let go), committed and waited for.
    let release = |dirty: &[(TextureId, Range)]| {
        let mut tickets = Vec::new();
        let epoch = h
            .run_item(QueueKind::Graphics, GpuEpoch::default(), &mut |d, cb| {
                t.on_release_with(
                    &Rec {
                        device: Some(d),
                        cb,
                    },
                    dirty,
                    &mut tickets,
                )
            })
            .unwrap();
        let made = tickets.len();
        if made > 0 {
            backend.staging.commit(&tickets, epoch);
        }
        assert!(h.wait_epoch(epoch, 10_000_000_000).unwrap());
        if made > 0 {
            backend.staging.recycle(epoch);
        }
        (epoch, made)
    };
    let read = |epoch: GpuEpoch| {
        backend
            .read_back(
                vt.texture().image,
                vk::Extent2D {
                    width: 64,
                    height: 64,
                },
                4,
                epoch,
            )
            .expect("read back")
    };
    let mine = |plan: &victory_mem::SubmissionPlan| -> Vec<(TextureId, Range)> {
        plan.dirty_textures
            .iter()
            .filter(|(id, _)| *id == vt.texture_id())
            .copied()
            .collect()
    };
    // The first bytes, as the create's first marking uploads them (the
    // texture is not flagged yet).
    vt.superseded.store(false, Relaxed);
    let first = write(1);
    let all = [(vt.texture_id(), Range::new(source, size as u64))];
    let (epoch, made) = release(&all);
    assert!(made > 0, "the first upload");
    assert_eq!(read(epoch), first, "the first upload");
    // (Whatever the create marked is behind us.) The audit pass flags it.
    let _ = backend.engine.begin_submission(0, &[]);
    vt.superseded.store(true, Relaxed);

    // The title rewrites the texture; the harvest names it; the release finds
    // it dirty: stale. No upload; the card copy keeps the old bytes.
    let second = write(100);
    heap.harvest_writes();
    let dirty = mine(&backend.engine.begin_submission(1, &[]));
    assert!(!dirty.is_empty(), "the harvest marked the texture");
    let (epoch, made) = release(&dirty);
    assert_eq!(made, 0, "a stale texture is not uploaded");
    assert!(vt.is_stale());
    assert_eq!(
        read(epoch),
        first,
        "the card copy still holds the old bytes"
    );
    let c = t.counters();
    assert_eq!((c.went_stale, c.stale_now, c.named_stale), (1, 1, 0));
    assert!(c.stale_bytes_skipped > 0);

    // The title writes again: nothing needs to be seen.
    let third = write(200);
    assert_ne!(second, third);
    heap.harvest_writes();
    let dirty = mine(&backend.engine.begin_submission(2, &[]));
    let (_, made) = release(&dirty);
    assert_eq!(made, 0);
    assert!(vt.is_stale());

    // A slot names it: everything is queued; the next release uploads it, and
    // the card copy holds the newest bytes, which no walk ever saw dirty.
    t.on_named_with(key(1), vt.id());
    assert!(!vt.is_stale());
    assert_eq!(pending_of(&t), vec![(vt.texture_id().0, vec![0])]);
    let (epoch, made) = release(&[]);
    assert!(made > 0, "the queued subresources are uploaded");
    assert_eq!(read(epoch), third, "the image holds the new bytes");
    let c = t.counters();
    assert_eq!((c.named_stale, c.stale_now), (1, 0));
    let (errors, _warnings, first_error) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first_error:?}");
    drop(vt);
    assert!(t.release(&key(1), || {}, || {}, || {}));
}
