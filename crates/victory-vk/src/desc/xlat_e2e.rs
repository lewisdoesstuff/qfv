//! True Architecture A on the card (`VICTORY_VK_GPU_DESC_XLAT`): the heap's
//! tests of `xlat.comp` (a child of `heap.rs`, for the heap's fields).
//!
//! * every record class the card decodes (constant buffer views, placed raw
//!   and structured views, dictionary entries, zero and foreign records,
//!   misaligned, homeless, straddling, unbound and zero-length views) is the
//!   CPU's descriptor and strides entry bit for bit (the Rust model of
//!   `vkdesc.rs` `sync_page_fast`'s plain paths: `model_resolve`, the
//!   heap's packing, the storage null);
//! * an unchanged record is skipped, a changed one rewritten, a merged run
//!   keeps its earlier records, a masked slot is left alone, and the CPU's
//!   own writes of card slots (binding 0 and strides) land behind the
//!   card's pending ones;
//! * a compute and a graphics program read the descriptors the card wrote
//!   (and store through one);
//! * without card memory (or with `VICTORY_VK_GPU_DESC_XLAT=0`) the heap
//!   stays the CPU's.

use std::path::PathBuf;
use std::sync::Arc;

use ash::vk;
use victory_mem::{ArenaId, Class, Home, Kind, Range, RangeTable};

use super::*;
use crate::addr::{AddrTable, ArenaVk};
use crate::desc::TITLE_SLOTS;
use crate::desc::gpu::{GpuDesc, Packing};
use crate::desc::xlat::{self as xl, ArenaEntry, GROUP_SLOTS, XlatSetup};
use crate::device::Buf;
use crate::testkit::Kit;

/// "vVIE": a view record's first word (victory-gpu `VIEW_TAG`).
const TAG: u32 = 0x4549_5676;
const GEN_MASK: u32 = 0x3fff_ffff;

// The program's statistics (`xlat::STAT_NAMES`).
const S_SCANNED: usize = 0;
const S_UNCH: usize = 1;
const S_CBV: usize = 2;
const S_PLACED: usize = 3;
const S_DICT: usize = 4;
const S_NULL: usize = 5;
const S_KEEP: usize = 6;
const S_FAIL: usize = 7;
const S_DEFER: usize = 8;
const S_DICT_BAD: usize = 9;
const S_LIT: usize = 10;
const S_STRIDE: usize = 11;
const S_MASKED: usize = 12;
const S_EMPTY: usize = 13;
const S_LANE: usize = 14;

// Title homes: H1 (arena 1, the whole of buffer A), H2 (arena 2, buffer B,
// as two adjacent sections: one linear map, as the sparse pool's class B),
// H3 (arena 3, no Vulkan object: deferred), H4 (arena 1 again, at an
// offset).
const H1: u64 = 0x10_0000_0000;
const H2: u64 = 0x20_0000_0000;
const H3: u64 = 0x30_0000_0000;
const H4: u64 = 0x38_0000_0000;
const A_BYTES: u64 = 1 << 20;
const B_BYTES: u64 = 128 << 10;
const H4_OFFSET: u64 = 0x4_0000;
/// The program's output region of buffer A (a placed view the card
/// translated: the programs store through it).
const OUT_AT: u64 = 0x8_0000;
const OUT_BYTES: u32 = 0x4000;

/// The 128-slot group the runs stage (slots 384..512).
const GROUP: u32 = 3;

fn usage() -> vk::BufferUsageFlags {
    // (V3: typed views' texel descriptors are made over them too)
    vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
}

fn host() -> vk::MemoryPropertyFlags {
    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
}

fn rec(w: [u32; 3]) -> [u8; 32] {
    let mut r = [0u8; 32];
    for (i, x) in w.iter().enumerate() {
        r[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    // The record's other words (the CPU's, never read by the card).
    r[12..16].copy_from_slice(&0x5eed_5eedu32.to_le_bytes());
    r
}

/// A constant buffer view record (kind 1).
fn cbv(va: u64, len: u32) -> [u8; 32] {
    let code: u64 = if len < 1 << 14 {
        u64::from(len)
    } else {
        assert_eq!(len % 256, 0);
        u64::from(len >> 8) | 1 << 14
    };
    let p = va | code << 47;
    rec([TAG, p as u32, 1 << 30 | ((p >> 32) as u32 & GEN_MASK)])
}

/// A placed view record (kind 2): `base` and shape `n`.
fn placed(base: u64, n: u32) -> [u8; 32] {
    let p = base | u64::from(n) << 40;
    rec([TAG, p as u32, 2 << 30 | ((p >> 32) as u32 & GEN_MASK)])
}

/// A dictionary record (kind 0): entry `i`, generation `generation`.
fn dict(i: u32, generation: u32) -> [u8; 32] {
    rec([TAG, i, generation & GEN_MASK])
}

/// What the CPU's sync writes for a record, in Rust (the plain paths of
/// `sync_page_fast`, as `xlat.comp` decodes them).
struct Model {
    arenas: Vec<ArenaEntry>,
    pk: Packing,
    null: [u8; 16],
    lazy: bool,
    /// Placed shapes: (n, offset, len, stride).
    shapes: Vec<(u32, u64, u32, u32)>,
    /// Dictionary: (i, generation, va, len, stride, cbv).
    dict: Vec<(u32, u32, u64, u32, u32, bool)>,
    /// H19: constant buffer views on 16-byte rows (`cbv_vec4::cbv_range`).
    vec4: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Want {
    /// Binding 0's new bytes (`None`: left as it was).
    b0: Option<[u8; 16]>,
    /// The strides entry's new (stride, title address) (`None`: as it was).
    st: Option<(u32, u64)>,
    /// Whether the slot holds a buffer descriptor afterwards (`ST_KIND`).
    kind: bool,
    /// The program's category.
    cat: usize,
}

impl Model {
    fn want(&self, r: &[u8; 32], kind: bool) -> Want {
        let w = |i: usize| u32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap());
        let (w0, w1, w2) = (w(0), w(1), w(2));
        if w0 != TAG {
            if self.lazy && (w0 | w1 | w2) != 0 {
                return Want {
                    b0: None,
                    st: None,
                    kind,
                    cat: S_KEEP,
                };
            }
            if kind {
                return Want {
                    b0: Some(self.null),
                    st: Some((0, 0)),
                    kind: false,
                    cat: S_NULL,
                };
            }
            return Want {
                b0: None,
                st: None,
                kind: false,
                cat: S_EMPTY,
            };
        }
        let payload = u64::from(w2 & GEN_MASK) << 32 | u64::from(w1);
        let (va, len, stride, is_cbv, cat) = match w2 >> 30 {
            1 => {
                let va = payload & ((1 << 47) - 1);
                let code = (payload >> 47) as u32;
                let len = if code >> 14 == 0 {
                    code
                } else {
                    (code & 0x3fff) << 8
                };
                (va, len, 0, true, S_CBV)
            }
            2 => {
                let base = payload & ((1 << 40) - 1);
                let n = (payload >> 40) as u32;
                let (off, len, stride) = self
                    .shapes
                    .iter()
                    .find(|s| s.0 == n)
                    .map_or((0, 0, 0), |s| (s.1, s.2, s.3));
                (base + off, len, stride, false, S_PLACED)
            }
            _ => match self.dict.iter().find(|d| d.0 == w1 && d.1 == w2).copied() {
                Some((_, _, va, len, stride, c)) => (va, len, stride, c, S_DICT),
                None => {
                    return Want {
                        b0: Some(self.null),
                        st: Some((0, 0)),
                        kind: true,
                        cat: S_DICT_BAD,
                    };
                }
            },
        };
        let res = xl::model_resolve(&self.arenas, va, len);
        let b0 = match res {
            Ok(card) if is_cbv && self.vec4 => {
                let (a, l) = crate::desc::cbv_vec4::on_rows(card, u64::from(len));
                self.pk.pack(a, l).unwrap()
            }
            Ok(card) => self.pk.pack(card, u64::from(len)).unwrap(),
            Err(_) => self.null,
        };
        let st = if is_cbv { (0, 0) } else { (stride, va) };
        let cat = match res {
            Ok(_) => cat,
            Err(true) => S_DEFER,
            Err(false) => S_FAIL,
        };
        Want {
            b0: Some(b0),
            st: Some(st),
            kind: true,
            cat,
        }
    }
}

/// A heap with the card's descriptor writer, true Architecture A on (made
/// as `Heap::enable_gpu_desc` makes it, whatever the switches and the
/// heap's memory say), and a
/// timeline the host signals for the batches' completion.
struct Rig {
    heap: Heap,
    samplers: SamplerHeap,
    strides: StridesTable,
    g: Arc<GpuDesc>,
    sem: vk::Semaphore,
    value: u64,
    dir: PathBuf,
}

fn cache_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vk-xlat-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn timeline(dev: &crate::device::Device) -> vk::Semaphore {
    let mut ty = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    // SAFETY: valid create info; destroyed by the test.
    unsafe {
        dev.device
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
    }
    .unwrap()
}

impl Rig {
    /// `None` (the test skips, saying why) without a verified packing.
    fn new(k: &Kit, lazy: bool, tag: &str) -> Option<Rig> {
        Rig::with(k, lazy, tag, crate::desc::cbv_vec4::heap_cbv_vec4())
    }

    /// [`Rig::new`] with H19's `cbv_vec4` as given.
    fn with(k: &Kit, lazy: bool, tag: &str, vec4: bool) -> Option<Rig> {
        let dev = &k.dev;
        let mut heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let dir = cache_dir(tag);
        let samplers = SamplerHeap::new(dev, 2048, &dir).unwrap();
        let strides = StridesTable::new(dev).unwrap();
        // The card writes binding 0 by address wherever it is: in host
        // memory (no ReBAR, as t3) only slower. `Heap::enable_gpu_desc`
        // keeps true Architecture A off there (the fallback test); these
        // tests make the writer whatever the switch and the memory say.
        eprintln!("xlat rig: desc_heap_vram={}", heap.vram);
        let Some(pk) = heap.fast_storage.map(FastBufDesc::packing) else {
            eprintln!("SKIPPED: the view heap has no verified storage descriptor packing");
            heap.destroy(dev);
            samplers.destroy(dev);
            strides.destroy(dev);
            let _ = std::fs::remove_dir_all(&dir);
            return None;
        };
        let sem = timeline(dev);
        let setup = XlatSetup {
            b0: heap.address + heap.base as u64,
            slots: heap.slots.min(TITLE_SLOTS),
            strides: strides.address,
            strides_buffer: strides.buffer,
            packing: pk,
            null_storage: heap.nulls[NullKind::Storage.index()],
            lazy,
            cbv_vec4: vec4,
            heap_buffer: heap.buffer,
            b1: heap.texel.map_or(0, |(base, _)| heap.address + base as u64),
            b1_offset: heap.texel.map_or(0, |(base, _)| base as u64),
            b1_stride: heap.texel.map_or(0, |(_, stride)| stride as u32),
            texel_null: heap.nulls[NullKind::UniformTexel.index()],
            b2: heap.image.map_or(0, |(base, _)| heap.address + base as u64),
            b2_offset: heap.image.map_or(0, |(base, _)| base as u64),
            b2_stride: heap.image.map_or(0, |(_, stride)| stride as u32),
            image_null: heap.nulls[NullKind::SampledImage.index()],
        };
        let g = Arc::new(
            GpuDesc::new(
                dev,
                heap.buffer,
                heap.address + heap.base as u64,
                heap.base as u64,
                heap.slots,
                pk,
                &heap.nulls,
                NullKind::Storage.index() as u32,
                [sem, vk::Semaphore::null(), vk::Semaphore::null()],
                Some(&setup),
            )
            .unwrap(),
        );
        assert!(g.is_xlat());
        heap.gpu = Some(g.clone());
        strides.attach_gpu(g.clone());
        Some(Rig {
            heap,
            samplers,
            strides,
            g,
            sem,
            value: 0,
            dir,
        })
    }

    fn xg(&self) -> &xl::XlatGpu {
        self.g.xlat.as_ref().unwrap()
    }

    fn x(&self) -> &xl::XCore {
        self.g.core.x.as_ref().unwrap()
    }

    /// Seals the open batch into a prelude of its own and runs it (the
    /// batch is not done until [`Rig::finish`]). Its timeline value.
    fn prelude(&mut self, k: &Kit) -> u64 {
        self.value += 1;
        let v = self.value;
        let g = self.g.clone();
        let mut wrote = false;
        k.dev
            .once(|cb| {
                wrote = g.record(cb, 0, v);
                k.dev.host_read_barrier(cb);
            })
            .unwrap();
        assert!(wrote, "batch {v} recorded nothing");
        v
    }

    /// The batch of timeline value `v` is done (the host signals it).
    fn finish(&self, k: &Kit, v: u64) {
        // SAFETY: our timeline; `v` is past its value.
        unsafe {
            k.dev.device.signal_semaphore(
                &vk::SemaphoreSignalInfo::default()
                    .semaphore(self.sem)
                    .value(v),
            )
        }
        .unwrap();
        self.g.refresh_done();
    }

    fn b0(&self, slot: u32) -> [u8; 16] {
        self.heap.mapped_bytes(slot)
    }

    /// The CPU's copy of binding 0 (what the slot holds once its writes
    /// land; `Heap::slot_bytes` reads the heap for a slot the card may
    /// still write).
    fn shadow(&self, slot: u32) -> [u8; 16] {
        let i = slot as usize * 2;
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.heap.shadow[i].load(Ordering::Relaxed).to_le_bytes());
        out[8..].copy_from_slice(
            &self.heap.shadow[i + 1]
                .load(Ordering::Relaxed)
                .to_le_bytes(),
        );
        out
    }

    fn destroy(self, k: &Kit) {
        let dev = &k.dev;
        // SAFETY: idle (every `once` waited).
        unsafe { dev.device.destroy_semaphore(self.sem, None) };
        drop(self.g);
        self.heap.destroy(dev);
        self.samplers.destroy(dev);
        self.strides.destroy(dev);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// One staging of `[lo, hi)` of [`GROUP`], as `vkdesc_arch_a::stage` does
/// it: records copied, the card's lanes claimed (seeded with their kind)
/// where the CPU still has them, the others masked (given back if the card
/// had them).
fn stage(r: &Rig, lo: u32, hi: u32, recs: &[[u8; 32]], kind: &[bool], cpu: &[u32]) {
    stage_tx(r, lo, hi, recs, kind, cpu, &[]);
}

/// [`stage`], the lanes in `tx` seeded as maybe holding a texel descriptor
/// in binding 1 (V3: a CPU slot whose kind byte had `HAS_TEXEL`).
fn stage_tx(r: &Rig, lo: u32, hi: u32, recs: &[[u8; 32]], kind: &[bool], cpu: &[u32], tx: &[u32]) {
    let w = r.g.core.writer();
    let mut run = w.stage(GROUP, lo, hi).expect("room in the staging ring");
    // Lanes carrying the CPU's writes (an earlier run of the batch) keep
    // their bytes.
    let lit: [u32; 4] = std::array::from_fn(|w| run.lit_word(w));
    {
        let b = run.records();
        for lane in lo..hi {
            let l = lane as usize;
            if lit[l >> 5] >> (lane & 31) & 1 == 0 {
                b[l * 32..l * 32 + 32].copy_from_slice(&recs[l]);
            }
        }
    }
    for lane in lo..hi {
        let slot = GROUP * GROUP_SLOTS + lane;
        if cpu.contains(&lane) {
            run.mask(lane);
            w.release(slot);
            continue;
        }
        if !r.x().gpu.get(slot) {
            let texel = w.claim(slot) || tx.contains(&lane);
            run.seed(lane, kind[lane as usize], texel);
        }
    }
}

/// Programs that read binding 0 through the heap: `out[at + i] =
/// raw[out[i]].w[1]` over `n` slots, `out` the heap's slot `out_s`.
struct Reader {
    layout: vk::PipelineLayout,
    compute: vk::Pipeline,
    graphics: vk::Pipeline,
}

impl Reader {
    fn new(k: &Kit, heap: &Heap, samplers: &SamplerHeap) -> Reader {
        let d = &k.dev.device;
        let sets = [heap.set_layout, samplers.set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT)
            .size(12)];
        // SAFETY: valid create infos; destroyed by `destroy`.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .unwrap();
        let module = |words: &[u32]| {
            // SAFETY: SPIR-V from glslang (the source beside the words).
            unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            }
            .unwrap()
        };
        let (cm, vm, fm) = (module(READ_COMP), module(READ_VERT), module(READ_FRAG));
        // Not robust, as the title's heap-only programs (D3): the chain is
        // read by the create calls only, while `rob` is alive.
        let mut rob = crate::shader::pipeline::robustness(false);
        let rob_p = crate::shader::pipeline::robustness_p_next(&mut rob);
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(cm)
                    .name(c"main"),
            )
            .layout(layout)];
        ci[0].stage.p_next = rob_p;
        // SAFETY: valid create info.
        let compute = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| e)
            .unwrap()[0];
        let mut stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vm)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fm)
                .name(c"main"),
        ];
        for st in &mut stages {
            st.p_next = rob_p;
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let cbs = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let gci = [vk::GraphicsPipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cbs)
            .dynamic_state(&ds)
            .layout(layout)
            .push_next(&mut rendering)];
        // SAFETY: valid create info; no attachments (the fragment program
        // only stores).
        let graphics =
            unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &gci, None) }
                .map_err(|(_, e)| e)
                .unwrap()[0];
        // SAFETY: the pipelines hold what they need.
        unsafe {
            for m in [cm, vm, fm] {
                d.destroy_shader_module(m, None);
            }
        }
        Reader {
            layout,
            compute,
            graphics,
        }
    }

    /// Runs both programs over `n` slots listed at `out[0..n]`: compute's
    /// reads land at `out[1024..]`, graphics' at `out[2048..]`.
    fn run(&self, k: &Kit, heap: &Heap, samplers: &SamplerHeap, out_s: u32, n: u32) {
        let dev = &k.dev;
        let d = &dev.device;
        let c: Vec<u8> = [out_s, n, 1024]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let gfx: Vec<u8> = [out_s, n, 2048]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let stages = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT;
        dev.once(|cb| {
            // SAFETY: recording; every object is alive until the wait.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.compute);
            }
            heap.bind(
                dev,
                samplers,
                cb,
                self.layout,
                vk::PipelineBindPoint::COMPUTE,
            );
            // SAFETY: as above; the range is the layout's.
            unsafe {
                d.cmd_push_constants(cb, self.layout, stages, 0, &c);
                d.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
            }
            dev.barrier(cb);
            let area = vk::Rect2D::default().extent(vk::Extent2D {
                width: 1,
                height: 1,
            });
            // SAFETY: as above; no attachments, one pixel.
            unsafe {
                d.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1),
                );
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.graphics);
            }
            heap.bind(
                dev,
                samplers,
                cb,
                self.layout,
                vk::PipelineBindPoint::GRAPHICS,
            );
            // SAFETY: as above.
            unsafe {
                d.cmd_push_constants(cb, self.layout, stages, 0, &gfx);
                d.cmd_set_viewport(
                    cb,
                    0,
                    &[vk::Viewport::default()
                        .width(1.0)
                        .height(1.0)
                        .max_depth(1.0)],
                );
                d.cmd_set_scissor(cb, 0, &[area]);
                d.cmd_draw(cb, 3, 1, 0, 0);
                d.cmd_end_rendering(cb);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
    }

    fn destroy(self, k: &Kit) {
        let d = &k.dev.device;
        // SAFETY: idle (`once` waited).
        unsafe {
            d.destroy_pipeline(self.compute, None);
            d.destroy_pipeline(self.graphics, None);
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Fills `b` with `tag | word index` and returns it.
fn patterned(k: &Kit, bytes: u64, tag: u32) -> Buf {
    let b = k.dev.buffer(bytes, usage(), host()).unwrap();
    for (i, w) in b.words().iter_mut().enumerate() {
        *w = tag | i as u32;
    }
    b
}

/// The word a program reads at `w[1]` of a view at card address `card`.
fn word_at(a: &Buf, b: &Buf, card: u64) -> u32 {
    let at = card + 4;
    for buf in [a, b] {
        if at >= buf.address && at + 4 <= buf.address + buf.size {
            return buf.words()[((at - buf.address) / 4) as usize];
        }
    }
    panic!("{card:#x} is in neither buffer")
}

#[test]
fn vk_gpu_xlat_every_record_class_is_the_cpus_descriptor_bit_for_bit() {
    let Some(k) = Kit::for_test() else { return };
    for lazy in [true, false] {
        let Some(mut r) = Rig::new(k, lazy, if lazy { "lazy" } else { "eager" }) else {
            return;
        };
        let dev = &k.dev;
        let a = patterned(k, A_BYTES, 0xa000_0000);
        let b = patterned(k, B_BYTES, 0xb000_0000);

        // The address table: four homes, three arenas bound.
        let mut ranges = RangeTable::new();
        let home = |id, offset| Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(id),
            offset,
        };
        ranges.insert(Range::new(H1, A_BYTES), home(1, 0)).unwrap();
        ranges.insert(Range::new(H2, 64 << 10), home(2, 0)).unwrap();
        ranges
            .insert(Range::new(H2 + (64 << 10), 64 << 10), home(2, 64 << 10))
            .unwrap();
        ranges.insert(Range::new(H3, 64 << 10), home(3, 0)).unwrap();
        ranges
            .insert(Range::new(H4, 64 << 10), home(1, H4_OFFSET))
            .unwrap();
        let mut table = AddrTable::new(Arc::new(ranges));
        for (id, buf) in [(1, &a), (2, &b)] {
            table.add_arena(
                ArenaId(id),
                ArenaVk {
                    buffer: buf.buffer,
                    address: buf.address,
                    size: buf.size,
                },
            );
        }
        let w = r.g.core.writer();
        assert!(r.xg().set_arenas(table.seq(), &table, &|s| w.done(s)));
        drop(w);
        let arenas = r.xg().arena_snapshot();
        let want_arenas = vec![
            ArenaEntry {
                start: H1,
                end: H1 + A_BYTES,
                card: a.address,
                flags: 0,
                pad: 0,
            },
            ArenaEntry {
                start: H2,
                end: H2 + B_BYTES,
                card: b.address,
                flags: 0,
                pad: 0,
            },
            ArenaEntry {
                start: H3,
                end: H3 + (64 << 10),
                card: 0,
                flags: xl::A_UNBOUND,
                pad: 0,
            },
            ArenaEntry {
                start: H4,
                end: H4 + (64 << 10),
                card: a.address + H4_OFFSET,
                flags: 0,
                pad: 0,
            },
        ];
        assert_eq!(arenas, want_arenas, "the sections of arena 2 are one entry");

        // Shapes and dictionary entries (the pre-filter writes them).
        let shapes = vec![
            (3, 0x40, 512, 0),
            (4, 0x80, 1024, 16),
            (5, 0xf_ff00, 0x200, 4),
            (6, 0, OUT_BYTES, 0),
        ];
        for &(n, off, len, stride) in &shapes {
            assert!(r.xg().put_shape(n as usize, off, len, stride));
        }
        let dicts = vec![
            (5, 7, H2 + 0xfff0, 64, 4, false),
            (6, 2, H1 + 0x2000, 128, 0, true),
            (8, 4, H3 + 0x10, 16, 4, false),
        ];
        for &(i, generation, va, len, stride, c) in &dicts {
            r.xg()
                .put_dict(i, generation, &xl::DictEntry::plain(va, len, stride, c));
        }
        let m = Model {
            arenas,
            pk: r.g.packing(),
            null: r.heap.nulls[NullKind::Storage.index()],
            lazy,
            shapes,
            dict: dicts,
            vec4: r.xg().cbv_vec4(),
        };

        // The records of lanes 0..42.
        let mut recs = vec![[0u8; 32]; GROUP_SLOTS as usize];
        recs[0] = cbv(H1 + 0x100, 256);
        recs[1] = cbv(H1 + 0x104, 20); // misaligned
        recs[2] = cbv(H1 + 0x1_0000, 0x1_0000); // a long one (code 1 << 14)
        recs[3] = placed(H1 + 0x1000, 3); // raw
        recs[4] = placed(H1 + 0x2000, 4); // structured
        recs[5] = placed(H1, 5); // past its home's end: null, strides kept
        recs[6] = dict(5, 7); // across arena 2's two sections
        recs[7] = dict(6, 2); // a constant buffer view's entry
        recs[8] = dict(5, 9); // a generation the dictionary does not have
        recs[9] = dict(8, 4); // unbound: deferred
        recs[10] = cbv(0x50_0000_0000, 64); // homeless
        recs[11] = cbv(H3 + 0x20, 64); // unbound: deferred
        // 12, 13: zero records (12 held a buffer descriptor, 13 did not).
        recs[14] = rec([1, 2, 3]); // not ours: kept when lazy
        recs[15] = cbv(H4 + 0x40, 64); // an arena at an offset
        // 16: the CPU's (masked).
        recs[16] = cbv(H1 + 0x600, 64);
        recs[17] = cbv(H1 + 0x300, 0); // zero length: null
        for lane in 18..41 {
            recs[lane] = cbv(H1 + 0x400 * lane as u64, 64);
        }
        recs[41] = placed(H1 + OUT_AT, 6); // the programs' output
        const N: u32 = 42;
        let mut kind = vec![true; GROUP_SLOTS as usize];
        kind[13] = false;
        let slot = |lane: u32| GROUP * GROUP_SLOTS + lane;

        // What the CPU wrote before: 13, 14 and 16 hold a storage view of B.
        let cpu_desc = |len| BufferDesc::Storage {
            address: b.address,
            len,
            writable: false,
        };
        for lane in [13, 14, 16] {
            r.heap
                .write_buffer(dev, slot(lane), &cpu_desc(64), None)
                .unwrap();
            r.strides.set(slot(lane), 0, 0);
        }
        let mut b0_now: Vec<[u8; 16]> = (0..N).map(|l| r.b0(slot(l))).collect();
        let mut st_now: Vec<(u32, u64)> = (0..N).map(|l| r.strides.mapped_entry(slot(l))).collect();
        let mut kind_now = kind.clone();

        // ---- batch 1: every class, one lane the CPU's ----
        stage(&r, 0, N, &recs, &kind, &[16]);
        // The CPU writes its lane in the same batch (in place: the card
        // never had it).
        r.heap
            .write_buffer(dev, slot(16), &cpu_desc(128), None)
            .unwrap();
        let v1 = r.prelude(k);
        let stats = r.xg().take_stats();
        let mut want_stats = [0u64; xl::STATS_WORDS];
        want_stats[S_SCANNED] = u64::from(N);
        want_stats[S_MASKED] = 1;
        b0_now[16] = r.shadow(slot(16));
        assert_eq!(Some(b0_now[16]), r.heap.pack_storage(b.address, 128));
        for lane in 0..N {
            let l = lane as usize;
            let got = (r.b0(slot(lane)), r.strides.mapped_entry(slot(lane)));
            if lane == 16 {
                assert_eq!(got.0, b0_now[l], "lazy={lazy} lane 16: the CPU's write");
                continue;
            }
            let wnt = m.want(&recs[l], kind_now[l]);
            want_stats[wnt.cat] += 1;
            if let Some(x) = wnt.b0 {
                b0_now[l] = x;
            }
            if let Some(x) = wnt.st {
                st_now[l] = x;
            }
            kind_now[l] = wnt.kind;
            assert_eq!(
                got,
                (b0_now[l], st_now[l]),
                "lazy={lazy} lane {lane} ({:?}): binding 0 and strides",
                wnt
            );
        }
        assert_eq!(
            stats,
            want_stats,
            "lazy={lazy} batch 1 statistics {:?}",
            xl::STAT_NAMES
        );
        assert_eq!(want_stats[S_DEFER], 2);
        assert_eq!(want_stats[S_DICT_BAD], 1);
        assert_eq!(want_stats[S_FAIL], 3, "homeless, past the end, zero length");
        // Nothing deferred is handed back before its batch is done.
        assert!(r.x().take_deferred().is_empty());

        // ---- the CPU writes two card slots while batch 1 is pending ----
        let lit = cpu_desc(256);
        r.heap.write_buffer(dev, slot(0), &lit, None).unwrap();
        let lit_bytes = r.shadow(slot(0));
        assert_eq!(Some(lit_bytes), r.heap.pack_storage(b.address, 256));
        assert_eq!(
            r.b0(slot(0)),
            b0_now[0],
            "lazy={lazy}: a CPU write of a card slot waits behind the card's"
        );
        assert_ne!(lit_bytes, b0_now[0]);
        r.strides.set(slot(4), 8, 0x1234_5670);
        assert_eq!(r.strides.mapped_entry(slot(4)), st_now[4]);
        assert_eq!(r.strides.get(slot(4)), (8, 0x1234_5670), "the CPU's view");
        assert!(!r.x().gpu.get(slot(0)) && !r.x().gpu.get(slot(4)));
        r.finish(k, v1);

        // ---- batch 2: unchanged records skipped, changed ones rewritten,
        // the run merged with an earlier one of the batch ----
        recs[3] = cbv(H1 + 0x500, 32);
        recs[30] = placed(H1 + 0x3000, 4);
        stage(&r, 0, 20, &recs, &kind_now, &[0, 4, 16]);
        stage(&r, 10, N, &recs, &kind_now, &[16]);
        let v2 = r.prelude(k);
        let stats = r.xg().take_stats();
        let mut want_stats = [0u64; xl::STATS_WORDS];
        want_stats[S_SCANNED] = u64::from(N);
        want_stats[S_MASKED] = 3;
        want_stats[S_LIT] = 1;
        want_stats[S_STRIDE] = 1;
        b0_now[0] = lit_bytes;
        st_now[4] = (8, 0x1234_5670);
        for lane in 0..N {
            let l = lane as usize;
            let got = (r.b0(slot(lane)), r.strides.mapped_entry(slot(lane)));
            if ![0, 4, 16].contains(&lane) {
                // Changed, deferred (no words kept) and a bad generation
                // (none kept either) are translated again.
                let wnt = if [3, 30, 8, 9, 11].contains(&lane) {
                    m.want(&recs[l], kind_now[l])
                } else {
                    Want {
                        b0: None,
                        st: None,
                        kind: kind_now[l],
                        cat: S_UNCH,
                    }
                };
                want_stats[wnt.cat] += 1;
                if let Some(x) = wnt.b0 {
                    b0_now[l] = x;
                }
                if let Some(x) = wnt.st {
                    st_now[l] = x;
                }
                kind_now[l] = wnt.kind;
            }
            assert_eq!(
                got,
                (b0_now[l], st_now[l]),
                "lazy={lazy} batch 2 lane {lane}: binding 0 and strides"
            );
        }
        assert_eq!(
            stats,
            want_stats,
            "lazy={lazy} batch 2 statistics {:?}",
            xl::STAT_NAMES
        );
        assert_eq!(
            want_stats[S_DEFER], 2,
            "a deferred slot is translated again"
        );
        // Batch 1's deferred slots came back when batch 2 sealed (batch 1
        // done).
        let mut d = r.x().take_deferred();
        d.sort_unstable();
        d.dedup();
        assert_eq!(d, vec![slot(9), slot(11)], "lazy={lazy}: deferred slots");
        r.finish(k, v2);

        // ---- programs read what the card wrote, and store through it ----
        let read: Vec<u32> = (0..N)
            .filter(|&l| ![1, 5, 8, 9, 10, 11, 12, 13, 14, 17, 41].contains(&l))
            .collect();
        let out_s = slot(41);
        let out =
            &mut a.words()[(OUT_AT / 4) as usize..((OUT_AT + u64::from(OUT_BYTES)) / 4) as usize];
        out.fill(0);
        for (i, &l) in read.iter().enumerate() {
            out[i] = slot(l);
        }
        let reader = Reader::new(k, &r.heap, &r.samplers);
        reader.run(k, &r.heap, &r.samplers, out_s, read.len() as u32);
        let out = &a.words()[(OUT_AT / 4) as usize..((OUT_AT + u64::from(OUT_BYTES)) / 4) as usize];
        for (i, &l) in read.iter().enumerate() {
            let card = if l == 0 || l == 16 {
                b.address
            } else {
                let (va, len) = match l {
                    3 => (H1 + 0x500, 32),
                    4 => (H1 + 0x2000 + 0x80, 1024),
                    30 => (H1 + 0x3000 + 0x80, 1024),
                    6 => (H2 + 0xfff0, 64),
                    7 => (H1 + 0x2000, 128),
                    2 => (H1 + 0x1_0000, 0x1_0000),
                    15 => (H4 + 0x40, 64),
                    l => (H1 + 0x400 * u64::from(l), 64),
                };
                xl::model_resolve(&m.arenas, va, len).unwrap()
            };
            let want = word_at(&a, &b, card);
            assert_eq!(
                (out[1024 + i], out[2048 + i]),
                (want, want),
                "lazy={lazy} lane {l}: the compute and graphics reads"
            );
        }
        k.vvl_check().unwrap();
        reader.destroy(k);
        dev.free(&a);
        dev.free(&b);
        r.destroy(k);
    }
}

#[test]
fn vk_gpu_xlat_a_cpu_write_after_the_batch_landed_is_in_place() {
    // The card's batch done: the CPU's write of its slot (binding 0 and
    // strides) goes in place at once, no op; a slot claimed again after it
    // is the card's again.
    let Some(k) = Kit::for_test() else { return };
    let Some(mut r) = Rig::new(k, true, "inplace") else {
        return;
    };
    let dev = &k.dev;
    let a = patterned(k, A_BYTES, 0xa000_0000);
    let mut ranges = RangeTable::new();
    ranges
        .insert(
            Range::new(H1, A_BYTES),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap();
    let mut table = AddrTable::new(Arc::new(ranges));
    table.add_arena(
        ArenaId(1),
        ArenaVk {
            buffer: a.buffer,
            address: a.address,
            size: a.size,
        },
    );
    let w = r.g.core.writer();
    assert!(r.xg().set_arenas(table.seq(), &table, &|s| w.done(s)));
    drop(w);
    let pk = r.g.packing();
    let mut recs = vec![[0u8; 32]; GROUP_SLOTS as usize];
    recs[0] = cbv(H1 + 0x100, 256);
    let kind = vec![true; GROUP_SLOTS as usize];
    let slot = GROUP * GROUP_SLOTS;
    stage(&r, 0, 1, &recs, &kind, &[]);
    let v1 = r.prelude(k);
    assert_eq!(r.b0(slot), pk.pack(a.address + 0x100, 256).unwrap());
    r.finish(k, v1);
    let _ = r.xg().take_stats();
    // Done: in place.
    let d = BufferDesc::Storage {
        address: a.address + 0x200,
        len: 64,
        writable: false,
    };
    r.heap.write_buffer(dev, slot, &d, None).unwrap();
    assert_eq!(r.b0(slot), r.shadow(slot));
    assert_eq!(r.b0(slot), pk.pack(a.address + 0x200, 64).unwrap());
    r.strides.set(slot, 4, H1 + 0x200);
    assert_eq!(r.strides.mapped_entry(slot), (4, H1 + 0x200));
    // Claimed again with the same record: translated again (seeded), not
    // skipped as unchanged.
    stage(&r, 0, 1, &recs, &kind, &[]);
    let v2 = r.prelude(k);
    let s = r.xg().take_stats();
    assert_eq!((s[S_CBV], s[S_UNCH]), (1, 0));
    assert_eq!(r.b0(slot), pk.pack(a.address + 0x100, 256).unwrap());
    assert_eq!(r.strides.mapped_entry(slot), (0, 0));
    r.finish(k, v2);
    k.vvl_check().unwrap();
    dev.free(&a);
    r.destroy(k);
}

#[test]
fn vk_gpu_xlat_cpu_writes_ride_the_open_run_and_image_slots_are_handed_over() {
    // Fix 2: a card slot taken back by the CPU (a texture over it) while its
    // group has a run in the open batch: the CPU's binding 0 and strides
    // writes go into that run's lane (no LITERAL / STRIDE op, nothing in
    // place), land behind the card's pending write of an earlier batch, the
    // last one of the batch wins, and a second run of the group keeps them.
    // Fix 1b: a CPU slot holding an image handed to the card (seeded as
    // holding a descriptor) gets the buffer's descriptor, or the storage
    // null for a zero record.
    use crate::desc::gpu as core_counts;
    let Some(k) = Kit::for_test() else { return };
    let Some(mut r) = Rig::new(k, true, "lanes") else {
        return;
    };
    let dev = &k.dev;
    let a = patterned(k, A_BYTES, 0xa000_0000);
    let mut ranges = RangeTable::new();
    ranges
        .insert(
            Range::new(H1, A_BYTES),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap();
    let mut table = AddrTable::new(Arc::new(ranges));
    table.add_arena(
        ArenaId(1),
        ArenaVk {
            buffer: a.buffer,
            address: a.address,
            size: a.size,
        },
    );
    let w = r.g.core.writer();
    assert!(r.xg().set_arenas(table.seq(), &table, &|s| w.done(s)));
    drop(w);
    let pk = r.g.packing();
    let null = r.heap.nulls[NullKind::Storage.index()];
    let image_null = r.heap.nulls[NullKind::SampledImage.index()];
    let slot = |lane: u32| GROUP * GROUP_SLOTS + lane;
    let mut recs = vec![[0u8; 32]; GROUP_SLOTS as usize];
    recs[0] = cbv(H1 + 0x100, 256);
    recs[1] = cbv(H1 + 0x200, 64);
    let kind = vec![true; GROUP_SLOTS as usize];

    // ---- batch 1: lanes 0 and 1 the card's; not done yet ----
    stage(&r, 0, 2, &recs, &kind, &[]);
    let v1 = r.prelude(k);
    let card0 = pk.pack(a.address + 0x100, 256).unwrap();
    assert_eq!(r.b0(slot(0)), card0);
    let _ = r.xg().take_stats();
    let _ = core_counts::take_counts();

    // ---- batch 2: lane 0 taken back (a texture over it) ----
    stage(&r, 0, 2, &recs, &kind, &[0]);
    assert!(!r.x().gpu.get(slot(0)) && r.x().gpu.get(slot(1)));
    let buf = BufferDesc::Storage {
        address: a.address + 0x300,
        len: 64,
        writable: false,
    };
    r.heap.write_buffer(dev, slot(0), &buf, None).unwrap();
    r.strides.set(slot(0), 4, H1 + 0x300);
    // The image's write, last in the batch (its null stands in for it: an
    // image kind's bytes in binding 0), and the strides entry cleared.
    r.heap.write_null(slot(0), NullKind::SampledImage).unwrap();
    r.strides.clear(slot(0));
    let c = core_counts::take_counts();
    assert_eq!(
        (c[core_counts::C_X_LANE_B0], c[core_counts::C_X_LANE_ST]),
        (2, 2),
        "both writes of each part in the lane"
    );
    for (name, i) in [
        ("literal", core_counts::C_LITERAL),
        ("overflow", core_counts::C_OVERFLOW),
        ("force", core_counts::C_FORCE),
        ("x_stride_lit", core_counts::C_X_STRIDE_LIT),
        ("x_stride_force", core_counts::C_X_STRIDE_FORCE),
        ("x_stride_overflow", core_counts::C_X_STRIDE_OVERFLOW),
    ] {
        assert_eq!(c[i], 0, "no {name}");
    }
    assert_eq!(
        r.b0(slot(0)),
        card0,
        "nothing in place while the card's write is pending"
    );
    assert_eq!(r.shadow(slot(0)), image_null, "the CPU's view");
    assert_eq!(r.strides.get(slot(0)), (0, 0));
    // A second run of the group in the batch (lane 0 still the CPU's):
    // the lane's writes stay.
    stage(&r, 0, 2, &recs, &kind, &[0]);
    let v2 = r.prelude(k);
    let s = r.xg().take_stats();
    assert_eq!(
        (s[S_SCANNED], s[S_UNCH], s[S_LANE]),
        (2, 1, 1),
        "lane 0 from its lane, lane 1 unchanged {:?}",
        xl::STAT_NAMES
    );
    assert_eq!((s[S_LIT], s[S_STRIDE], s[S_MASKED]), (0, 0, 0));
    assert_eq!(r.b0(slot(0)), image_null);
    assert_eq!(r.strides.mapped_entry(slot(0)), (0, 0));
    assert_eq!(r.b0(slot(1)), pk.pack(a.address + 0x200, 64).unwrap());

    // ---- batch 3: lanes 2 and 3 hold images (the CPU's, in place), then
    // are handed to the card with a buffer view and a zero record ----
    for lane in [2, 3] {
        r.heap
            .write_null(slot(lane), NullKind::SampledImage)
            .unwrap();
        assert_eq!(r.b0(slot(lane)), image_null);
    }
    recs[2] = cbv(H1 + 0x400, 128);
    let _ = core_counts::take_counts();
    stage(&r, 2, 4, &recs, &kind, &[]);
    let v3 = r.prelude(k);
    let s = r.xg().take_stats();
    assert_eq!((s[S_CBV], s[S_NULL]), (1, 1));
    assert_eq!(r.b0(slot(2)), pk.pack(a.address + 0x400, 128).unwrap());
    assert_eq!(r.strides.mapped_entry(slot(2)), (0, 0));
    assert_eq!(r.b0(slot(3)), null);
    let c = core_counts::take_counts();
    assert_eq!(
        (c[core_counts::C_LITERAL], c[core_counts::C_X_STRIDE_LIT]),
        (0, 0)
    );

    // ---- done: a CPU write of the lane's slot is in place again ----
    for v in [v1, v2, v3] {
        r.finish(k, v);
    }
    r.heap.write_buffer(dev, slot(0), &buf, None).unwrap();
    assert_eq!(r.b0(slot(0)), pk.pack(a.address + 0x300, 64).unwrap());
    k.vvl_check().unwrap();
    dev.free(&a);
    r.destroy(k);
}

/// The address table of one home, H1, all of buffer `a`, made current.
fn one_arena(r: &Rig, a: &Buf) {
    let mut ranges = RangeTable::new();
    ranges
        .insert(
            Range::new(H1, A_BYTES),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap();
    let mut table = AddrTable::new(Arc::new(ranges));
    table.add_arena(
        ArenaId(1),
        ArenaVk {
            buffer: a.buffer,
            address: a.address,
            size: a.size,
        },
    );
    let w = r.g.core.writer();
    assert!(r.xg().set_arenas(table.seq(), &table, &|s| w.done(s)));
}

/// Sets this thread's H19 switches for the heap's CPU path (`cbv_vec4`'s
/// tests' own), back to the process's on drop.
struct H19(());

impl H19 {
    fn to(vec4: bool) -> H19 {
        crate::desc::cbv_vec4::TEST_SWITCHES.set(Some((true, vec4)));
        H19(())
    }
}

impl Drop for H19 {
    fn drop(&mut self) {
        crate::desc::cbv_vec4::TEST_SWITCHES.set(None);
    }
}

#[test]
fn vk_gpu_xlat_h19_cbv_rows_are_cbv_vec4s_cbv_range() {
    // H19 (`VICTORY_VK_HEAP_CBV_VEC4`): a heap constant buffer view the card
    // writes (a constant record or a dictionary one) is bound on 16 bytes and
    // whole rows exactly as `cbv_vec4::cbv_range` binds the CPU path's: bit
    // for bit the bytes the heap's own `write_buffer` makes; a storage view
    // off 16 bytes stays as given; with the switch off, as given.
    let Some(k) = Kit::for_test() else { return };
    for vec4 in [true, false] {
        let _h19 = H19::to(vec4);
        assert_eq!(crate::desc::cbv_vec4::heap_cbv_vec4(), vec4);
        let Some(mut r) = Rig::with(k, true, if vec4 { "vec4" } else { "novec4" }, vec4) else {
            return;
        };
        assert_eq!(r.xg().cbv_vec4(), vec4);
        let dev = &k.dev;
        let a = patterned(k, A_BYTES, 0xa000_0000);
        one_arena(&r, &a);
        let pk = r.g.packing();
        // (offset in H1, length): on rows, off 4/8/12 bytes, a length
        // inside a row, both, a long one.
        let cases: Vec<(u64, u32)> = vec![
            (0x100, 256),
            (0x104, 20),
            (0x108, 8),
            (0x10c, 4),
            (0x200, 20),
            (0x300, 4),
            (0x404, 256),
            (0x1_0000, 0x1_0000),
        ];
        let mut recs = vec![[0u8; 32]; GROUP_SLOTS as usize];
        for (l, &(off, len)) in cases.iter().enumerate() {
            recs[l] = cbv(H1 + off, len);
        }
        let nc = cases.len() as u32;
        r.xg()
            .put_dict(9, 3, &xl::DictEntry::plain(H1 + 0x504, 36, 0, true));
        recs[nc as usize] = dict(9, 3);
        r.xg()
            .put_dict(10, 3, &xl::DictEntry::plain(H1 + 0x604, 36, 4, false));
        recs[nc as usize + 1] = dict(10, 3);
        let kind = vec![true; GROUP_SLOTS as usize];
        stage(&r, 0, nc + 2, &recs, &kind, &[]);
        let v = r.prelude(k);
        let slot = |l: u32| GROUP * GROUP_SLOTS + l;
        let cpu_slot = 100;
        let mut all = cases.clone();
        all.push((0x504, 36));
        for (l, &(off, len)) in all.iter().enumerate() {
            let card = a.address + off;
            let (at, n) = if vec4 {
                crate::desc::cbv_vec4::on_rows(card, u64::from(len))
            } else {
                (card, u64::from(len))
            };
            let got = r.b0(slot(l as u32));
            assert_eq!(got, pk.pack(at, n).unwrap(), "vec4={vec4} lane {l}");
            assert!(
                !vec4 || (at % 16 == 0 && n % 16 == 0),
                "vec4={vec4} lane {l}: whole rows"
            );
            // The CPU path's bytes for the same view (`write_buffer`).
            r.heap
                .write_buffer(
                    dev,
                    cpu_slot,
                    &BufferDesc::Cbv {
                        address: card,
                        len: u64::from(len),
                    },
                    None,
                )
                .unwrap();
            assert_eq!(got, r.shadow(cpu_slot), "vec4={vec4} lane {l}: the CPU's");
            assert_eq!(r.strides.mapped_entry(slot(l as u32)), (0, 0));
        }
        assert_eq!(
            r.b0(slot(nc + 1)),
            pk.pack(a.address + 0x604, 36).unwrap(),
            "a storage view is bound as given"
        );
        assert_eq!(r.strides.mapped_entry(slot(nc + 1)), (4, H1 + 0x604));
        let s = r.xg().take_stats();
        assert_eq!((s[S_CBV], s[S_DICT], s[S_FAIL]), (u64::from(nc), 2, 0));
        r.finish(k, v);
        k.vvl_check().unwrap();
        dev.free(&a);
        r.destroy(k);
    }
}

// V3's statistics (`xlat::STAT_NAMES`).
const S_TEXEL: usize = 15;
const S_DNULL: usize = 16;
const S_TXNULL: usize = 17;
const S_TEXOP: usize = 18;
const S_MOVED: usize = 19;

#[test]
fn vk_gpu_xlat_typed_views_and_dictionary_nulls_are_the_cpus_with_binding_1() {
    // V3: a typed buffer view's dictionary entry (its texel descriptor packed
    // by the CPU) gets binding 0's storage descriptor, the strides entry and
    // binding 1's texel descriptor bit for bit as `vkGetDescriptorEXT` made
    // it; one packed for another card address is deferred; a null entry
    // (a typed view's null, a zero-length buffer view) is binding 0's null
    // and the CPU's strides entry. Binding 1 gets the texel null under any
    // other record once it held a texel descriptor (the card's or a seeded
    // CPU one), and is left alone otherwise. The CPU's own writes of
    // binding 1 of such a slot land behind the card's pending ones (a TEXEL
    // op), or in place once they passed.
    let Some(k) = Kit::for_test() else { return };
    let Some(mut r) = Rig::new(k, true, "texel") else {
        return;
    };
    let dev = &k.dev;
    if !r.xg().has_texel() {
        eprintln!("SKIPPED: the heap has no texel array the card can write");
        r.destroy(k);
        return;
    }
    let a = patterned(k, A_BYTES, 0xa000_0000);
    one_arena(&r, &a);
    let pk = r.g.packing();
    let null = r.heap.nulls[NullKind::Storage.index()];
    let tnull = r.heap.texel_null_bytes();
    let slot = |l: u32| GROUP * GROUP_SLOTS + l;
    macro_rules! b1 {
        ($l:expr) => {
            r.heap.texel_heap_bytes(slot($l)).unwrap()
        };
    }
    macro_rules! texel {
        ($off:expr, $len:expr, $f:expr, $wr:expr) => {
            r.heap
                .texel_desc_bytes(dev, a.address + $off, $len, $f, $wr)
                .unwrap()
        };
    }
    let t20 = texel!(0x1000, 256, vk::Format::R32_SFLOAT, false);
    let t21 = texel!(0x2000, 512, vk::Format::R8G8B8A8_UNORM, true);
    assert_ne!(t20, tnull);
    assert_ne!(t20, t21);
    let typed = |va_off: u64, len: u32, card_off: u64, bytes: [u8; 16]| xl::DictEntry {
        va: H1 + va_off,
        len,
        stride: 4,
        flags: xl::DF_TEXEL,
        card: a.address + card_off,
        bytes,
    };
    r.xg().put_dict(20, 1, &typed(0x1000, 256, 0x1000, t20));
    r.xg().put_dict(21, 1, &typed(0x2000, 512, 0x2000, t21));
    // Packed for another card address (its arena moved since).
    r.xg().put_dict(22, 1, &typed(0x3000, 64, 0x9000, t20));
    let n23 = r.heap.null_slot_bytes(NullKind::UniformTexel);
    r.xg().put_dict(
        23,
        1,
        &xl::DictEntry {
            flags: xl::DF_NULL,
            bytes: n23,
            ..Default::default()
        },
    );
    r.xg().put_dict(
        24,
        1,
        &xl::DictEntry {
            va: H1 + 0x4000,
            stride: 4,
            flags: xl::DF_NULL | xl::DF_STRIDES,
            bytes: null,
            ..Default::default()
        },
    );
    // Lanes 5 and 6: CPU slots whose binding 1 the CPU wrote a typed view's
    // descriptor into (handed over seeded so).
    let cpu_texel = |off: u64| BufferDesc::Texel {
        address: a.address + off,
        len: 64,
        format: vk::Format::R32_SFLOAT,
        writable: false,
    };
    for l in [5, 6] {
        r.heap
            .write_texel(dev, slot(l), Some(&cpu_texel(0x5000)))
            .unwrap();
        assert_eq!(b1!(l), texel!(0x5000, 64, vk::Format::R32_SFLOAT, false));
    }
    let mut recs = vec![[0u8; 32]; GROUP_SLOTS as usize];
    recs[0] = dict(20, 1);
    recs[1] = dict(21, 1);
    recs[2] = dict(22, 1);
    recs[3] = dict(23, 1);
    recs[4] = dict(24, 1);
    recs[5] = cbv(H1 + 0x100, 64);
    recs[6] = dict(21, 1);
    let kind = vec![true; GROUP_SLOTS as usize];

    // ---- batch 1 ----
    stage_tx(&r, 0, 7, &recs, &kind, &[], &[5, 6]);
    // (the pre-filter marks the slots whose binding 1 the card may write)
    for l in [0, 1, 2, 5, 6] {
        r.x().tx.set(slot(l));
    }
    let v1 = r.prelude(k);
    macro_rules! st {
        ($l:expr) => {
            r.strides.mapped_entry(slot($l))
        };
    }
    assert_eq!(
        (r.b0(slot(0)), st!(0), b1!(0)),
        (
            pk.pack(a.address + 0x1000, 256).unwrap(),
            (4, H1 + 0x1000),
            t20
        ),
        "a typed view"
    );
    assert_eq!(
        (r.b0(slot(1)), st!(1), b1!(1)),
        (
            pk.pack(a.address + 0x2000, 512).unwrap(),
            (4, H1 + 0x2000),
            t21
        ),
        "a writable typed view"
    );
    assert_eq!(
        (r.b0(slot(2)), st!(2), b1!(2)),
        (null, (4, H1 + 0x3000), tnull),
        "moved: deferred (the storage null, the strides entry)"
    );
    assert_eq!(
        (r.b0(slot(3)), st!(3), b1!(3)),
        (n23, (0, 0), tnull),
        "a null"
    );
    assert_eq!(
        (r.b0(slot(4)), st!(4), b1!(4)),
        (null, (4, H1 + 0x4000), tnull),
        "a zero-length view"
    );
    assert_eq!(
        (r.b0(slot(5)), st!(5), b1!(5)),
        (pk.pack(a.address + 0x100, 64).unwrap(), (0, 0), tnull),
        "a constant buffer view over a seeded texel descriptor: binding 1 nulled"
    );
    assert_eq!(b1!(6), t21, "a typed view over a seeded texel descriptor");
    let s = r.xg().take_stats();
    let mut want = [0u64; xl::STATS_WORDS];
    want[S_SCANNED] = 7;
    want[S_TEXEL] = 3;
    want[S_MOVED] = 1;
    want[S_DNULL] = 2;
    want[S_CBV] = 1;
    want[S_TXNULL] = 1;
    assert_eq!(s, want, "batch 1 statistics {:?}", xl::STAT_NAMES);
    r.finish(k, v1);

    // ---- batch 2: a typed view's slot gets a constant buffer view (binding
    // 1 nulled), an unchanged one is skipped, the moved one is deferred
    // again, a null's slot gets a typed view ----
    recs[0] = cbv(H1 + 0x700, 32);
    recs[3] = dict(20, 1);
    stage(&r, 0, 4, &recs, &kind, &[]);
    r.x().tx.set(slot(3));
    let v2 = r.prelude(k);
    assert_eq!(
        (r.b0(slot(0)), st!(0), b1!(0)),
        (pk.pack(a.address + 0x700, 32).unwrap(), (0, 0), tnull)
    );
    assert_eq!(b1!(1), t21, "unchanged");
    assert_eq!(
        (r.b0(slot(3)), st!(3), b1!(3)),
        (
            pk.pack(a.address + 0x1000, 256).unwrap(),
            (4, H1 + 0x1000),
            t20
        )
    );
    let s = r.xg().take_stats();
    let mut want = [0u64; xl::STATS_WORDS];
    want[S_SCANNED] = 4;
    want[S_CBV] = 1;
    want[S_TXNULL] = 1;
    want[S_UNCH] = 1;
    want[S_MOVED] = 1;
    want[S_TEXEL] = 1;
    assert_eq!(s, want, "batch 2 statistics {:?}", xl::STAT_NAMES);
    let d = r.x().take_deferred();
    assert!(d.contains(&slot(2)), "the moved one is the CPU's: {d:?}");

    // ---- batch 3: the CPU takes a typed view's slot back while batch 2 is
    // pending: binding 0 and binding 1 go behind it as ops ----
    let buf = BufferDesc::Storage {
        address: a.address + 0x6000,
        len: 64,
        writable: false,
    };
    r.heap.write_buffer(dev, slot(1), &buf, None).unwrap();
    r.heap.write_texel(dev, slot(1), None).unwrap();
    assert!(!r.x().tx.get(slot(1)) && !r.x().gpu.get(slot(1)));
    assert_eq!(b1!(1), t21, "the CPU's binding 1 waits behind the card's");
    let v3 = r.prelude(k);
    assert_eq!(
        (r.b0(slot(1)), b1!(1)),
        (pk.pack(a.address + 0x6000, 64).unwrap(), tnull)
    );
    let s = r.xg().take_stats();
    assert_eq!((s[S_LIT], s[S_TEXOP]), (1, 1), "{s:?}");
    r.finish(k, v2);
    r.finish(k, v3);

    // ---- batch 4: once the card's writes passed, in place at once ----
    r.heap
        .write_texel(dev, slot(3), Some(&cpu_texel(0x7000)))
        .unwrap();
    assert_eq!(b1!(3), texel!(0x7000, 64, vk::Format::R32_SFLOAT, false));
    assert!(!r.x().gpu.get(slot(3)), "taken back");
    // A card slot whose binding 1 the card never wrote: taken back, in place.
    r.heap
        .write_texel(dev, slot(4), Some(&cpu_texel(0x8000)))
        .unwrap();
    assert_eq!(b1!(4), texel!(0x8000, 64, vk::Format::R32_SFLOAT, false));
    assert_eq!(r.heap.texel_slot_bytes(slot(4)), Some(b1!(4)));
    k.vvl_check().unwrap();
    dev.free(&a);
    r.destroy(k);
}

const S_IMG: usize = 20;
const S_IMG_DEAD: usize = 21;
const S_IMG_NULL: usize = 22;
const S_IMG_OP: usize = 23;
const S_SWEEP_FIX: usize = 24;
const S_SWEEP_NULL: usize = 25;

#[test]
fn vk_cpu_xlat_v4_stat_indices_are_the_programs() {
    for (i, name) in [
        (S_IMG, "img"),
        (S_IMG_DEAD, "img_dead"),
        (S_IMG_NULL, "img_null"),
        (S_IMG_OP, "img_op"),
        (S_SWEEP_FIX, "sweep_fixed"),
        (S_SWEEP_NULL, "sweep_null"),
    ] {
        assert_eq!(xl::STAT_NAMES[i], name);
    }
}

#[test]
fn vk_gpu_xlat_v4_texture_views_image_nulls_and_the_sweep_write_binding_2() {
    // V4: a texture view's dictionary entry names the image table's entry:
    // binding 0 and binding 2 get its descriptor; an image null plan is
    // binding 0's null of its kind (binding 2's too where the card's image
    // was); binding 2 gets the image null under any other record once it
    // held an image. The table's changes land in the prelude: the sweep
    // re-points (a new version) or nulls (dead) the slots holding an older
    // version; a dead entry's new slot is the CPU's (deferred). The CPU
    // taking an image slot back drops it in queue order: its writes of
    // binding 0 and binding 2 land behind the card's (a LITERAL op, an IMG
    // op after the drop), in place once they passed.
    use xl::ImgOp;
    let Some(k) = Kit::for_test() else { return };
    let Some(mut r) = Rig::new(k, true, "img") else {
        return;
    };
    if !r.xg().has_img() {
        eprintln!("SKIPPED: the heap has no image array the card can write (or the switch is off)");
        r.destroy(k);
        return;
    }
    let a = patterned(k, A_BYTES, 0xa000_0000);
    one_arena(&r, &a);
    let pk = r.g.packing();
    let slot = |l: u32| GROUP * GROUP_SLOTS + l;
    r.xg().set_sweep_range(slot(0), slot(0) + GROUP_SLOTS);
    let stride = r.xg().b2_stride() as usize;
    let first = |v: [u8; 16]| {
        let mut o = [0u8; 16];
        o[..stride].copy_from_slice(&v[..stride]);
        o
    };
    macro_rules! b2 {
        ($l:expr) => {
            r.heap.image_heap_bytes(slot($l)).unwrap()
        };
    }
    let inull = r.heap.image_null_bytes();
    let snull = r.heap.nulls[NullKind::StorageImage.index()];
    let d = |base: u8| -> [u8; 16] { std::array::from_fn(|k| base + k as u8) };
    let (d1, d2, d3) = (d(0x10), d(0x40), d(0x70));
    for v in [d1, d2, d3] {
        assert!(first(v) != first(inull) && first(v) != first(snull));
    }
    // The invariant the pre-filter keeps: a slot handed over holds no image.
    for l in 0..8 {
        r.heap.clear_image_slot(slot(l));
    }
    r.x().push_img(
        ImgOp::Set {
            i: 30,
            ver: 1,
            live: true,
            bytes: d1,
        },
        false,
    );
    r.x().push_img(
        ImgOp::Set {
            i: 31,
            ver: 1,
            live: true,
            bytes: d2,
        },
        false,
    );
    let img_entry = xl::DictEntry {
        flags: xl::DF_IMG,
        ..Default::default()
    };
    r.xg().put_dict(30, 1, &img_entry);
    r.xg().put_dict(31, 1, &img_entry);
    let null_of = |bytes: [u8; 16]| xl::DictEntry {
        flags: xl::DF_NULL | xl::DF_IMG,
        bytes,
        ..Default::default()
    };
    r.xg().put_dict(32, 1, &null_of(inull));
    r.xg().put_dict(33, 1, &null_of(snull));
    let mut recs = vec![[0u8; 32]; GROUP_SLOTS as usize];
    recs[0] = dict(30, 1);
    recs[1] = dict(31, 1);
    recs[2] = dict(32, 1);
    recs[3] = dict(30, 1);
    recs[4] = dict(33, 1);
    let kind = vec![true; GROUP_SLOTS as usize];
    macro_rules! st {
        ($l:expr) => {
            r.strides.mapped_entry(slot($l))
        };
    }

    // ---- batch 1: texture views, image nulls ----
    stage(&r, 0, 5, &recs, &kind, &[]);
    give_img(&r, &[slot(0), slot(1), slot(3)]);
    let v1 = r.prelude(k);
    assert_eq!((r.b0(slot(0)), b2!(0), st!(0)), (d1, first(d1), (0, 0)));
    assert_eq!((r.b0(slot(1)), b2!(1)), (d2, first(d2)));
    assert_eq!((r.b0(slot(3)), b2!(3)), (d1, first(d1)));
    assert_eq!(
        (r.b0(slot(2)), b2!(2), st!(2)),
        (inull, first(inull), (0, 0)),
        "an image null"
    );
    assert_eq!(
        (r.b0(slot(4)), b2!(4)),
        (snull, first(inull)),
        "a storage image null over a slot holding no image: binding 2 left alone"
    );
    let s = r.xg().take_stats();
    assert_eq!((s[S_IMG], s[S_DNULL], s[S_IMG_NULL]), (3, 2, 0), "{s:?}");
    r.finish(k, v1);

    // ---- batch 2: records over image slots (binding 2 nulled, or the
    // storage null's), entry 30 re-pointed: the sweep rewrites slot 3 ----
    recs[0] = cbv(H1 + 0x100, 64);
    recs[1] = dict(33, 1);
    stage(&r, 0, 2, &recs, &kind, &[]);
    r.x().push_img(
        ImgOp::Set {
            i: 30,
            ver: 2,
            live: true,
            bytes: d3,
        },
        true,
    );
    let v2 = r.prelude(k);
    assert_eq!(
        (r.b0(slot(0)), b2!(0)),
        (pk.pack(a.address + 0x100, 64).unwrap(), first(inull)),
        "a constant buffer view over an image: binding 2 nulled"
    );
    assert_eq!(
        (r.b0(slot(1)), b2!(1)),
        (snull, first(snull)),
        "a storage image null over an image: binding 2 its null"
    );
    assert_eq!(
        (r.b0(slot(3)), b2!(3)),
        (d3, first(d3)),
        "re-pointed by the sweep"
    );
    let s = r.xg().take_stats();
    assert_eq!(
        (s[S_IMG_NULL], s[S_SWEEP_FIX], s[S_SWEEP_NULL]),
        (2, 1, 0),
        "{s:?}"
    );
    r.finish(k, v2);

    // ---- batch 3: entry 30 dies: the sweep writes the image nulls ----
    r.x().push_img(
        ImgOp::Set {
            i: 30,
            ver: 3,
            live: false,
            bytes: [0; 16],
        },
        true,
    );
    let v3 = r.prelude(k);
    assert_eq!((r.b0(slot(3)), b2!(3)), (inull, first(inull)));
    let s = r.xg().take_stats();
    assert_eq!((s[S_SWEEP_FIX], s[S_SWEEP_NULL]), (0, 1), "{s:?}");
    r.finish(k, v3);

    // ---- batch 4: a dead entry's record: the image nulls, the CPU's ----
    recs[5] = dict(30, 1);
    stage(&r, 5, 6, &recs, &kind, &[]);
    give_img(&r, &[slot(5)]);
    let v4 = r.prelude(k);
    assert_eq!((r.b0(slot(5)), b2!(5)), (inull, first(inull)));
    let s = r.xg().take_stats();
    assert_eq!(s[S_IMG_DEAD], 1, "{s:?}");
    r.finish(k, v4);

    // ---- batch 5 and 6: the CPU takes an image slot back while its batch
    // is pending: binding 0 behind the run, binding 2 behind the drop ----
    recs[6] = dict(31, 1);
    stage(&r, 6, 7, &recs, &kind, &[]);
    give_img(&r, &[slot(6)]);
    let v5 = r.prelude(k);
    // (batch 4's flags were collected when its region was let go of)
    assert!(r.x().take_deferred().contains(&slot(5)));
    assert_eq!((r.b0(slot(6)), b2!(6)), (d2, first(d2)));
    r.heap.write_null(slot(6), NullKind::StorageImage).unwrap();
    assert!(
        !r.x().img.get(slot(6)) && !r.x().gpu.get(slot(6)),
        "the CPU's"
    );
    assert_eq!(b2!(6), first(d2), "nothing in place yet");
    assert!(r.x().img_busy(slot(6), |s| r.g.core.done(s)));
    let v6 = r.prelude(k);
    assert_eq!((r.b0(slot(6)), b2!(6)), (snull, first(snull)));
    let s = r.xg().take_stats();
    assert_eq!(s[S_IMG_OP], 1, "{s:?}");
    r.finish(k, v5);
    r.finish(k, v6);
    // Passed: in place at once.
    r.heap.write_null(slot(6), NullKind::SampledImage).unwrap();
    assert_eq!((r.b0(slot(6)), b2!(6)), (inull, first(inull)));
    assert_eq!(
        r.heap.image_slot_bytes(slot(6)).map(first),
        Some(first(inull))
    );
    k.vvl_check().unwrap();
    k.dev.free(&a);
    r.destroy(k);
}

/// V4: the slots' images go to the card (the pre-filter's `give_img`).
fn give_img(r: &Rig, slots: &[u32]) {
    let w = r.g.core.writer();
    for &s in slots {
        w.give_img(s);
    }
}

#[test]
fn vk_gpu_xlat_falls_back_without_card_memory_or_the_switch() {
    // `Heap::enable_gpu_desc`: true Architecture A only with the heap in
    // card memory (and on unless `VICTORY_VK_GPU_DESC_XLAT=0`); otherwise
    // nothing of the card's writer is made and the CPU's writes are read as
    // before.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let b4 = crate::desc::gpu::requested();
    for force_ram in [true, false] {
        let mut heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let dir = cache_dir(if force_ram { "ram" } else { "vram" });
        let samplers = SamplerHeap::new(dev, 2048, &dir).unwrap();
        let strides = StridesTable::new(dev).unwrap();
        let vram = heap.vram;
        if force_ram {
            heap.vram = false;
        }
        let sem = timeline(dev);
        let on = heap
            .enable_gpu_desc(
                dev,
                [sem, vk::Semaphore::null(), vk::Semaphore::null()],
                Some(&strides),
            )
            .unwrap();
        // (12-16: and only on NVIDIA unless VICTORY_VK_GPU_DESC_ANY_VENDOR=1)
        let want = xl::requested()
            && ((!force_ram && vram) || xl::forced())
            && heap.fast_storage.is_some()
            && crate::submit::prep_wait_on()
            && (dev.props.vendor_id == crate::device::NVIDIA
                || std::env::var("VICTORY_VK_GPU_DESC_ANY_VENDOR").is_ok_and(|v| v.trim() == "1"));
        if !b4 {
            assert_eq!(
                on,
                want,
                "force_ram={force_ram} vram={vram} requested={}",
                xl::requested()
            );
            assert_eq!(heap.gpu.is_some(), want);
        }
        assert_eq!(heap.gpu_desc().is_some_and(|g| g.is_xlat()), want);
        eprintln!(
            "xlat fallback: requested={} force_ram={force_ram} vram={vram}: on={on}",
            xl::requested()
        );
        // The CPU path: a storage view read by the compute program.
        let a = patterned(k, 64 << 10, 0xc000_0000);
        let out_s = 700;
        heap.write_buffer(
            dev,
            out_s,
            &BufferDesc::Storage {
                address: a.address + OUT_AT / 16,
                len: OUT_BYTES as u64,
                writable: true,
            },
            None,
        )
        .unwrap();
        heap.write_buffer(
            dev,
            701,
            &BufferDesc::Storage {
                address: a.address + 0x100,
                len: 64,
                writable: false,
            },
            None,
        )
        .unwrap();
        let o = (OUT_AT / 16 / 4) as usize;
        a.words()[o] = 701;
        let reader = Reader::new(k, &heap, &samplers);
        reader.run(k, &heap, &samplers, out_s, 1);
        let want = a.words()[(0x100 + 4) / 4];
        assert_eq!(
            (a.words()[o + 1024], a.words()[o + 2048]),
            (want, want),
            "force_ram={force_ram}: the CPU's descriptors are read"
        );
        k.vvl_check().unwrap();
        reader.destroy(k);
        dev.free(&a);
        if force_ram {
            heap.vram = vram;
        }
        heap.destroy(dev);
        samplers.destroy(dev);
        strides.destroy(dev);
        // SAFETY: idle (every `once` waited).
        unsafe { dev.device.destroy_semaphore(sem, None) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// H25: a rig with one bound home (`H1`, buffer A) and shape 3, its
/// statistics direct (host-visible, H25) or copied (as before), the
/// override reset when the rig is made.
fn bench_rig(k: &Kit, direct: bool, tag: &str) -> Option<(Rig, Buf)> {
    xl::STATS_DIRECT_TEST.store(if direct { 1 } else { 2 }, Ordering::Relaxed);
    let r = Rig::new(k, false, tag);
    xl::STATS_DIRECT_TEST.store(0, Ordering::Relaxed);
    let r = r?;
    assert_eq!(r.xg().stats_direct(), direct);
    let a = patterned(k, A_BYTES, 0xa000_0000);
    let mut ranges = RangeTable::new();
    ranges
        .insert(
            Range::new(H1, A_BYTES),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap();
    let mut table = AddrTable::new(Arc::new(ranges));
    table.add_arena(
        ArenaId(1),
        ArenaVk {
            buffer: a.buffer,
            address: a.address,
            size: a.size,
        },
    );
    let w = r.g.core.writer();
    assert!(r.xg().set_arenas(table.seq(), &table, &|s| w.done(s)));
    drop(w);
    assert!(r.xg().put_shape(3, 0x40, 512, 0));
    Some((r, a))
}

/// H25: stages every lane of groups `first..first + n` with the card's
/// records of round `round` (even lanes a constant buffer view, odd ones a
/// placed view, all inside `H1`); a lane the card does not have yet is
/// claimed and seeded.
fn bench_stage(r: &Rig, first: u32, n: u32, round: u64) {
    let w = r.g.core.writer();
    for g in first..first + n {
        let mut run = w
            .stage(g, 0, GROUP_SLOTS)
            .expect("room in the staging ring");
        {
            let b = run.records();
            for lane in 0..GROUP_SLOTS {
                let i = u64::from(g * GROUP_SLOTS + lane);
                let off = (i * 256 + round * 16) % (A_BYTES - 0x1000);
                let rec = if lane % 2 == 0 {
                    cbv(H1 + off, 64)
                } else {
                    placed(H1 + off, 3)
                };
                let l = lane as usize;
                b[l * 32..l * 32 + 32].copy_from_slice(&rec);
            }
        }
        for lane in 0..GROUP_SLOTS {
            let slot = g * GROUP_SLOTS + lane;
            if !r.x().gpu.get(slot) {
                let texel = w.claim(slot);
                run.seed(lane, false, texel);
            }
        }
    }
}

/// H25: [`Rig::prelude`] between two timestamps; its card time in µs.
fn timed_prelude(k: &Kit, r: &mut Rig, pool: vk::QueryPool) -> (u64, f64) {
    let (v, t) = timed_prelude_split(k, r, pool, false);
    (v, t[0])
}

/// [`timed_prelude`]; with `split` also the time before the translate
/// dispatch, the dispatch and the time after it (µs).
fn timed_prelude_split(k: &Kit, r: &mut Rig, pool: vk::QueryPool, split: bool) -> (u64, [f64; 4]) {
    r.value += 1;
    let v = r.value;
    let g = r.g.clone();
    let d = &k.dev.device;
    // SAFETY: host reset of our pool's queries (no work uses them).
    unsafe { d.reset_query_pool(pool, 0, 4) };
    if split {
        *xl::H25_SPLIT_TEST.lock().unwrap() = Some(pool);
    }
    let mut wrote = false;
    k.dev
        .once(|cb| {
            // SAFETY: recording; the queries were reset above.
            unsafe { d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 0) };
            wrote = g.record(cb, 0, v);
            // SAFETY: as above.
            unsafe { d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 1) };
            k.dev.host_read_barrier(cb);
        })
        .unwrap();
    *xl::H25_SPLIT_TEST.lock().unwrap() = None;
    assert!(wrote, "batch {v} recorded nothing");
    let n = if split { 4 } else { 2 };
    let mut t = [0u64; 4];
    // SAFETY: written by the finished submission.
    unsafe {
        d.get_query_pool_results(
            pool,
            0,
            &mut t[..n],
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
    }
    .unwrap();
    let us = |a: u64, b: u64| {
        b.saturating_sub(a) as f64 * f64::from(k.dev.props.limits.timestamp_period) / 1e3
    };
    let total = us(t[0], t[1]);
    if split {
        (v, [total, us(t[0], t[2]), us(t[2], t[3]), us(t[3], t[1])])
    } else {
        (v, [total, 0.0, 0.0, 0.0])
    }
}

fn timestamp_pool(k: &Kit) -> vk::QueryPool {
    // SAFETY: valid create info; destroyed by the caller.
    unsafe {
        k.dev.device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(4),
            None,
        )
    }
    .unwrap()
}

#[test]
fn vk_gpu_xlat_h25_statistics_direct_and_copied_count_alike() {
    // H25 (`VICTORY_VK_XLAT_STATS_DIRECT`): the statistics read where the
    // card writes them (no copy, no barrier for it) are the copied ones:
    // a first batch translates every lane, a second finds them unchanged,
    // a third translates them again.
    let Some(k) = Kit::for_test() else { return };
    const FIRST: u32 = 8;
    const N: u32 = 6;
    let lanes = u64::from(N * GROUP_SLOTS);
    for direct in [true, false] {
        let Some((mut r, a)) = bench_rig(k, direct, if direct { "h25d" } else { "h25c" }) else {
            return;
        };
        let pool = timestamp_pool(k);
        let _ = r.xg().take_stats();
        for (round, unchanged) in [(0, false), (0, true), (1, false)] {
            bench_stage(&r, FIRST, N, round);
            let (v, us) = timed_prelude(k, &mut r, pool);
            let s = r.xg().take_stats();
            eprintln!("h25 stats direct={direct} round={round} unchanged={unchanged}: {us:.1} us");
            assert_eq!(s[S_SCANNED], lanes, "direct={direct} round {round}: {s:?}");
            if unchanged {
                assert_eq!(s[S_UNCH], lanes, "direct={direct}: {s:?}");
            } else {
                assert_eq!(
                    (s[S_CBV], s[S_PLACED], s[S_UNCH]),
                    (lanes / 2, lanes / 2, 0),
                    "direct={direct} round {round}: {s:?}"
                );
            }
            r.finish(k, v);
        }
        k.vvl_check().unwrap();
        // SAFETY: idle (every `once` waited).
        unsafe { k.dev.device.destroy_query_pool(pool, None) };
        k.dev.free(&a);
        r.destroy(k);
    }
}

#[test]
#[ignore = "bench: run by name on the card (t3-gpu-test.sh)"]
fn vk_gpu_xlat_h25_bench_prelude_card_time() {
    // H25: a prelude's card time (`GpuDesc::record`: its barriers, the
    // translate dispatch over `N` full runs, the statistics) with the
    // statistics direct and copied, alternating, for batches that
    // translate every lane and batches that find every lane unchanged.
    // In-game 4K (15aea1ee8): ~1,000-1,200 runs a frame in ~5-6 batches.
    // Both rigs live at once and take turns every round (the card's clocks
    // drift between short submissions: a rig after the other would compare
    // clock states, not preludes).
    let Some(k) = Kit::for_test() else { return };
    const FIRST: u32 = 16;
    let n: u32 = std::env::var("H25_BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(192);
    let rounds: u64 = std::env::var("H25_BENCH_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0], v[v.len() * 9 / 10])
    };
    // rig 0: the statistics copied (as before); rig 1: direct (H25).
    let mut rigs = Vec::new();
    for direct in [false, true] {
        match bench_rig(k, direct, if direct { "h25bd" } else { "h25bc" }) {
            Some(r) => rigs.push(r),
            None => {
                for (r, a) in rigs {
                    k.dev.free(&a);
                    r.destroy(k);
                }
                return;
            }
        }
    }
    let pool = timestamp_pool(k);
    // [rig][changed, unchanged]
    let mut t: Vec<[Vec<f64>; 2]> = (0..rigs.len()).map(|_| Default::default()).collect();
    // `H25_SPLIT=1`: [rig][changed, unchanged][before, dispatch, after].
    let split = std::env::var("H25_SPLIT").is_ok_and(|v| v == "1");
    let mut parts: Vec<[[Vec<f64>; 3]; 2]> = (0..rigs.len()).map(|_| Default::default()).collect();
    for round in 0..rounds {
        // Even rounds new records, odd rounds the same again; the rig that
        // goes first turns every two rounds.
        let mut order: Vec<usize> = (0..rigs.len()).collect();
        order.rotate_left((round / 2) as usize % rigs.len());
        for i in order {
            let (r, _) = &mut rigs[i];
            bench_stage(r, FIRST, n, round / 2);
            let (v, us) = timed_prelude_split(k, r, pool, split);
            if round >= 2 {
                let c = (round % 2) as usize;
                t[i][c].push(us[0]);
                for p in 0..3 {
                    parts[i][c][p].push(us[p + 1]);
                }
            }
            r.finish(k, v);
        }
    }
    if split {
        for (i, p) in parts.iter_mut().enumerate() {
            for (c, name) in ["translate-all", "unchanged"].iter().enumerate() {
                let m: Vec<f64> = p[c].iter_mut().map(|v| med(v).0).collect();
                eprintln!(
                    "h25 split rig={i} {name}: before dispatch {:.1} us, dispatch {:.1} us, after {:.1} us",
                    m[0], m[1], m[2]
                );
            }
        }
    }
    for (i, (r, _)) in rigs.iter().enumerate() {
        let s = r.xg().take_stats();
        assert!(s[S_UNCH] > 0 && s[S_CBV] > 0, "{s:?}");
        let (cm, cmin, c90) = med(&mut t[i][0]);
        let (sm, smin, s90) = med(&mut t[i][1]);
        eprintln!(
            "h25 bench rig={i} stats_direct={} runs={n} rounds={rounds}: translate-all median {cm:.1} us (min {cmin:.1}, p90 {c90:.1}); unchanged median {sm:.1} us (min {smin:.1}, p90 {s90:.1})",
            r.xg().stats_direct()
        );
    }
    // SAFETY: idle (every `once` waited).
    unsafe { k.dev.device.destroy_query_pool(pool, None) };
    for (r, a) in rigs {
        k.dev.free(&a);
        r.destroy(k);
    }
}

#[test]
fn vk_cpu_xlat_the_switch_is_on_unless_0_off_or_false() {
    for (v, on) in [
        (None, true),
        (Some("1"), true),
        (Some(""), true),
        (Some("0"), false),
        (Some(" off "), false),
        (Some("FALSE"), false),
        (Some("force"), true),
    ] {
        assert_eq!(xl::switch_on(v), on, "{v:?}");
    }
}

/// ```glsl
/// #version 460
/// #extension GL_EXT_nonuniform_qualifier : require
/// layout(local_size_x = 64) in;
/// layout(set = 0, binding = 0, std430) buffer Raw { uint w[]; } raw[];
/// layout(push_constant) uniform P { uint out_s; uint n; uint at; } p;
/// void main() {
///     uint i = gl_GlobalInvocationID.x;
///     if (i >= p.n) {
///         return;
///     }
///     uint s = raw[p.out_s].w[i];
///     raw[p.out_s].w[p.at + i] = raw[nonuniformEXT(s)].w[1];
/// }
/// ```
const READ_COMP: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000003a, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x000014b5, 0x00020011, 0x000014b6, 0x00020011, 0x000014bc, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000013, 0x00000023, 0x00060010, 0x00000004,
    0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001cc, 0x00080004,
    0x455f4c47, 0x6e5f5458, 0x6e756e6f, 0x726f6669, 0x75715f6d, 0x66696c61, 0x00726569, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00000069, 0x00080005, 0x0000000b,
    0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000011,
    0x00000050, 0x00050006, 0x00000011, 0x00000000, 0x5f74756f, 0x00000073, 0x00040006, 0x00000011,
    0x00000001, 0x0000006e, 0x00040006, 0x00000011, 0x00000002, 0x00007461, 0x00030005, 0x00000013,
    0x00000070, 0x00030005, 0x0000001e, 0x00000073, 0x00030005, 0x00000020, 0x00776152, 0x00040006,
    0x00000020, 0x00000000, 0x00000077, 0x00030005, 0x00000023, 0x00776172, 0x00040047, 0x0000000b,
    0x0000000b, 0x0000001c, 0x00030047, 0x00000011, 0x00000002, 0x00050048, 0x00000011, 0x00000000,
    0x00000023, 0x00000000, 0x00050048, 0x00000011, 0x00000001, 0x00000023, 0x00000004, 0x00050048,
    0x00000011, 0x00000002, 0x00000023, 0x00000008, 0x00040047, 0x0000001f, 0x00000006, 0x00000004,
    0x00030047, 0x00000020, 0x00000002, 0x00050048, 0x00000020, 0x00000000, 0x00000023, 0x00000000,
    0x00040047, 0x00000023, 0x00000021, 0x00000000, 0x00040047, 0x00000023, 0x00000022, 0x00000000,
    0x00030047, 0x00000033, 0x000014b4, 0x00030047, 0x00000034, 0x000014b4, 0x00030047, 0x00000035,
    0x000014b4, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
    0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040017, 0x00000009,
    0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d,
    0x00000001, 0x00000006, 0x0005001e, 0x00000011, 0x00000006, 0x00000006, 0x00000006, 0x00040020,
    0x00000012, 0x00000009, 0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x00000009, 0x00040015,
    0x00000014, 0x00000020, 0x00000001, 0x0004002b, 0x00000014, 0x00000015, 0x00000001, 0x00040020,
    0x00000016, 0x00000009, 0x00000006, 0x00020014, 0x00000019, 0x0003001d, 0x0000001f, 0x00000006,
    0x0003001e, 0x00000020, 0x0000001f, 0x0003001d, 0x00000021, 0x00000020, 0x00040020, 0x00000022,
    0x0000000c, 0x00000021, 0x0004003b, 0x00000022, 0x00000023, 0x0000000c, 0x0004002b, 0x00000014,
    0x00000024, 0x00000000, 0x00040020, 0x00000028, 0x0000000c, 0x00000006, 0x0004002b, 0x00000014,
    0x0000002d, 0x00000002, 0x0004002b, 0x00000006, 0x00000037, 0x00000040, 0x0004002b, 0x00000006,
    0x00000038, 0x00000001, 0x0006002c, 0x00000009, 0x00000039, 0x00000037, 0x00000038, 0x00000038,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b,
    0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000007, 0x0000001e, 0x00000007, 0x00050041,
    0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e,
    0x0003003e, 0x00000008, 0x0000000f, 0x0004003d, 0x00000006, 0x00000010, 0x00000008, 0x00050041,
    0x00000016, 0x00000017, 0x00000013, 0x00000015, 0x0004003d, 0x00000006, 0x00000018, 0x00000017,
    0x000500ae, 0x00000019, 0x0000001a, 0x00000010, 0x00000018, 0x000300f7, 0x0000001c, 0x00000000,
    0x000400fa, 0x0000001a, 0x0000001b, 0x0000001c, 0x000200f8, 0x0000001b, 0x000100fd, 0x000200f8,
    0x0000001c, 0x00050041, 0x00000016, 0x00000025, 0x00000013, 0x00000024, 0x0004003d, 0x00000006,
    0x00000026, 0x00000025, 0x0004003d, 0x00000006, 0x00000027, 0x00000008, 0x00070041, 0x00000028,
    0x00000029, 0x00000023, 0x00000026, 0x00000024, 0x00000027, 0x0004003d, 0x00000006, 0x0000002a,
    0x00000029, 0x0003003e, 0x0000001e, 0x0000002a, 0x00050041, 0x00000016, 0x0000002b, 0x00000013,
    0x00000024, 0x0004003d, 0x00000006, 0x0000002c, 0x0000002b, 0x00050041, 0x00000016, 0x0000002e,
    0x00000013, 0x0000002d, 0x0004003d, 0x00000006, 0x0000002f, 0x0000002e, 0x0004003d, 0x00000006,
    0x00000030, 0x00000008, 0x00050080, 0x00000006, 0x00000031, 0x0000002f, 0x00000030, 0x0004003d,
    0x00000006, 0x00000032, 0x0000001e, 0x00040053, 0x00000006, 0x00000033, 0x00000032, 0x00070041,
    0x00000028, 0x00000034, 0x00000023, 0x00000033, 0x00000024, 0x00000015, 0x0004003d, 0x00000006,
    0x00000035, 0x00000034, 0x00070041, 0x00000028, 0x00000036, 0x00000023, 0x0000002c, 0x00000024,
    0x00000031, 0x0003003e, 0x00000036, 0x00000035, 0x000100fd, 0x00010038,
];

/// ```glsl
/// #version 460
/// void main() {
///     vec2 v = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
///     gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
/// }
/// ```
const READ_VERT: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000002b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001d, 0x00030003,
    0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009,
    0x00000076, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00060005,
    0x0000001b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001b, 0x00000000,
    0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000001b, 0x00000001, 0x505f6c67, 0x746e696f,
    0x657a6953, 0x00000000, 0x00070006, 0x0000001b, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369,
    0x0065636e, 0x00070006, 0x0000001b, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e,
    0x00030005, 0x0000001d, 0x00000000, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00030047,
    0x0000001b, 0x00000002, 0x00050048, 0x0000001b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000001b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000001b, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000001b, 0x00000003, 0x0000000b, 0x00000004, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a,
    0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b,
    0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001, 0x0004002b, 0x0000000a,
    0x00000010, 0x00000002, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x00040015, 0x00000018,
    0x00000020, 0x00000000, 0x0004002b, 0x00000018, 0x00000019, 0x00000001, 0x0004001c, 0x0000001a,
    0x00000006, 0x00000019, 0x0006001e, 0x0000001b, 0x00000017, 0x00000006, 0x0000001a, 0x0000001a,
    0x00040020, 0x0000001c, 0x00000003, 0x0000001b, 0x0004003b, 0x0000001c, 0x0000001d, 0x00000003,
    0x0004002b, 0x0000000a, 0x0000001e, 0x00000000, 0x0004002b, 0x00000006, 0x00000020, 0x40000000,
    0x0004002b, 0x00000006, 0x00000022, 0x3f800000, 0x0004002b, 0x00000006, 0x00000025, 0x00000000,
    0x00040020, 0x00000029, 0x00000003, 0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d,
    0x0000000a, 0x0000000d, 0x0000000c, 0x000500c4, 0x0000000a, 0x0000000f, 0x0000000d, 0x0000000e,
    0x000500c7, 0x0000000a, 0x00000011, 0x0000000f, 0x00000010, 0x0004006f, 0x00000006, 0x00000012,
    0x00000011, 0x0004003d, 0x0000000a, 0x00000013, 0x0000000c, 0x000500c7, 0x0000000a, 0x00000014,
    0x00000013, 0x00000010, 0x0004006f, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007,
    0x00000016, 0x00000012, 0x00000015, 0x0003003e, 0x00000009, 0x00000016, 0x0004003d, 0x00000007,
    0x0000001f, 0x00000009, 0x0005008e, 0x00000007, 0x00000021, 0x0000001f, 0x00000020, 0x00050050,
    0x00000007, 0x00000023, 0x00000022, 0x00000022, 0x00050083, 0x00000007, 0x00000024, 0x00000021,
    0x00000023, 0x00050051, 0x00000006, 0x00000026, 0x00000024, 0x00000000, 0x00050051, 0x00000006,
    0x00000027, 0x00000024, 0x00000001, 0x00070050, 0x00000017, 0x00000028, 0x00000026, 0x00000027,
    0x00000025, 0x00000022, 0x00050041, 0x00000029, 0x0000002a, 0x0000001d, 0x0000001e, 0x0003003e,
    0x0000002a, 0x00000028, 0x000100fd, 0x00010038,
];

/// ```glsl
/// #version 460
/// #extension GL_EXT_nonuniform_qualifier : require
/// layout(set = 0, binding = 0, std430) buffer Raw { uint w[]; } raw[];
/// layout(push_constant) uniform P { uint out_s; uint n; uint at; } p;
/// void main() {
///     for (uint i = 0u; i < p.n; i++) {
///         uint s = raw[p.out_s].w[i];
///         raw[p.out_s].w[p.at + i] = raw[nonuniformEXT(s)].w[1];
///     }
/// }
/// ```
const READ_FRAG: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000035, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x000014b5, 0x00020011, 0x000014b6, 0x00020011, 0x000014bc, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004,
    0x00000004, 0x6e69616d, 0x00000000, 0x00000012, 0x0000001f, 0x00030010, 0x00000004, 0x00000007,
    0x00030003, 0x00000002, 0x000001cc, 0x00080004, 0x455f4c47, 0x6e5f5458, 0x6e756e6f, 0x726f6669,
    0x75715f6d, 0x66696c61, 0x00726569, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
    0x00000008, 0x00000069, 0x00030005, 0x00000010, 0x00000050, 0x00050006, 0x00000010, 0x00000000,
    0x5f74756f, 0x00000073, 0x00040006, 0x00000010, 0x00000001, 0x0000006e, 0x00040006, 0x00000010,
    0x00000002, 0x00007461, 0x00030005, 0x00000012, 0x00000070, 0x00030005, 0x0000001a, 0x00000073,
    0x00030005, 0x0000001c, 0x00776152, 0x00040006, 0x0000001c, 0x00000000, 0x00000077, 0x00030005,
    0x0000001f, 0x00776172, 0x00030047, 0x00000010, 0x00000002, 0x00050048, 0x00000010, 0x00000000,
    0x00000023, 0x00000000, 0x00050048, 0x00000010, 0x00000001, 0x00000023, 0x00000004, 0x00050048,
    0x00000010, 0x00000002, 0x00000023, 0x00000008, 0x00040047, 0x0000001b, 0x00000006, 0x00000004,
    0x00030047, 0x0000001c, 0x00000002, 0x00050048, 0x0000001c, 0x00000000, 0x00000023, 0x00000000,
    0x00040047, 0x0000001f, 0x00000021, 0x00000000, 0x00040047, 0x0000001f, 0x00000022, 0x00000000,
    0x00030047, 0x0000002f, 0x000014b4, 0x00030047, 0x00000030, 0x000014b4, 0x00030047, 0x00000031,
    0x000014b4, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
    0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x0004002b, 0x00000006,
    0x00000009, 0x00000000, 0x0005001e, 0x00000010, 0x00000006, 0x00000006, 0x00000006, 0x00040020,
    0x00000011, 0x00000009, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000009, 0x00040015,
    0x00000013, 0x00000020, 0x00000001, 0x0004002b, 0x00000013, 0x00000014, 0x00000001, 0x00040020,
    0x00000015, 0x00000009, 0x00000006, 0x00020014, 0x00000018, 0x0003001d, 0x0000001b, 0x00000006,
    0x0003001e, 0x0000001c, 0x0000001b, 0x0003001d, 0x0000001d, 0x0000001c, 0x00040020, 0x0000001e,
    0x0000000c, 0x0000001d, 0x0004003b, 0x0000001e, 0x0000001f, 0x0000000c, 0x0004002b, 0x00000013,
    0x00000020, 0x00000000, 0x00040020, 0x00000024, 0x0000000c, 0x00000006, 0x0004002b, 0x00000013,
    0x00000029, 0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000007, 0x0000001a,
    0x00000007, 0x0003003e, 0x00000008, 0x00000009, 0x000200f9, 0x0000000a, 0x000200f8, 0x0000000a,
    0x000400f6, 0x0000000c, 0x0000000d, 0x00000000, 0x000200f9, 0x0000000e, 0x000200f8, 0x0000000e,
    0x0004003d, 0x00000006, 0x0000000f, 0x00000008, 0x00050041, 0x00000015, 0x00000016, 0x00000012,
    0x00000014, 0x0004003d, 0x00000006, 0x00000017, 0x00000016, 0x000500b0, 0x00000018, 0x00000019,
    0x0000000f, 0x00000017, 0x000400fa, 0x00000019, 0x0000000b, 0x0000000c, 0x000200f8, 0x0000000b,
    0x00050041, 0x00000015, 0x00000021, 0x00000012, 0x00000020, 0x0004003d, 0x00000006, 0x00000022,
    0x00000021, 0x0004003d, 0x00000006, 0x00000023, 0x00000008, 0x00070041, 0x00000024, 0x00000025,
    0x0000001f, 0x00000022, 0x00000020, 0x00000023, 0x0004003d, 0x00000006, 0x00000026, 0x00000025,
    0x0003003e, 0x0000001a, 0x00000026, 0x00050041, 0x00000015, 0x00000027, 0x00000012, 0x00000020,
    0x0004003d, 0x00000006, 0x00000028, 0x00000027, 0x00050041, 0x00000015, 0x0000002a, 0x00000012,
    0x00000029, 0x0004003d, 0x00000006, 0x0000002b, 0x0000002a, 0x0004003d, 0x00000006, 0x0000002c,
    0x00000008, 0x00050080, 0x00000006, 0x0000002d, 0x0000002b, 0x0000002c, 0x0004003d, 0x00000006,
    0x0000002e, 0x0000001a, 0x00040053, 0x00000006, 0x0000002f, 0x0000002e, 0x00070041, 0x00000024,
    0x00000030, 0x0000001f, 0x0000002f, 0x00000020, 0x00000014, 0x0004003d, 0x00000006, 0x00000031,
    0x00000030, 0x00070041, 0x00000024, 0x00000032, 0x0000001f, 0x00000028, 0x00000020, 0x0000002d,
    0x0003003e, 0x00000032, 0x00000031, 0x000200f9, 0x0000000d, 0x000200f8, 0x0000000d, 0x0004003d,
    0x00000006, 0x00000033, 0x00000008, 0x00050080, 0x00000006, 0x00000034, 0x00000033, 0x00000014,
    0x0003003e, 0x00000008, 0x00000034, 0x000200f9, 0x0000000a, 0x000200f8, 0x0000000c, 0x000100fd,
    0x00010038,
];
