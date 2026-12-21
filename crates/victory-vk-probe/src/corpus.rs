//! V0.2, the driver half: every `.spv` made from our cached DXIL (by
//! dxil-spirv then, by the direct emitter now)
//! corpus, reflected (descriptor sets/bindings/types, stage) and created on
//! the card: compute shaders as compute pipelines, the other stages as
//! unlinked shader objects (VK_EXT_shader_object), all with descriptor-buffer
//! set layouts as the backend would use them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ash::vk;

use crate::ctx::{Ctx, words};
use crate::report;

#[derive(Debug, Default)]
pub struct Reflection {
    /// SPIR-V execution model.
    pub model: u32,
    /// (set, binding) -> (descriptor types seen, count; u32::MAX = runtime array).
    pub bindings: BTreeMap<(u32, u32), (BTreeSet<i32>, u32)>,
    pub push: bool,
}

const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_TYPE_ACCEL: u32 = 5341;
const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_BINDING: u32 = 33;
const DEC_SET: u32 = 34;

#[derive(Clone, Copy)]
enum Ty {
    Image {
        dim: u32,
        sampled: u32,
    },
    Sampler,
    SampledImage,
    Array {
        elem: u32,
        len: u32,
    },
    Runtime {
        elem: u32,
    },
    Struct,
    Pointer {
        #[allow(dead_code)]
        class: u32,
        pointee: u32,
    },
    Accel,
}

pub fn reflect(spv: &[u32]) -> Result<Reflection, String> {
    if spv.len() < 5 || spv[0] != 0x0723_0203 {
        return Err("not SPIR-V".into());
    }
    let mut types: BTreeMap<u32, Ty> = BTreeMap::new();
    let mut consts: BTreeMap<u32, u32> = BTreeMap::new();
    let mut set: BTreeMap<u32, u32> = BTreeMap::new();
    let mut binding: BTreeMap<u32, u32> = BTreeMap::new();
    let mut block: BTreeSet<u32> = BTreeSet::new();
    let mut buffer_block: BTreeSet<u32> = BTreeSet::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new(); // (pointer type, id, class)
    let mut r = Reflection::default();
    let mut i = 5;
    while i < spv.len() {
        let n = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xffff;
        if n == 0 || i + n > spv.len() {
            return Err("bad instruction length".into());
        }
        let a = &spv[i + 1..i + n];
        match op {
            OP_ENTRY_POINT => r.model = a[0],
            OP_TYPE_IMAGE => {
                types.insert(
                    a[0],
                    Ty::Image {
                        dim: a[2],
                        sampled: a[6],
                    },
                );
            }
            OP_TYPE_SAMPLER => {
                types.insert(a[0], Ty::Sampler);
            }
            OP_TYPE_SAMPLED_IMAGE => {
                types.insert(a[0], Ty::SampledImage);
            }
            OP_TYPE_ARRAY => {
                types.insert(
                    a[0],
                    Ty::Array {
                        elem: a[1],
                        len: a[2],
                    },
                );
            }
            OP_TYPE_RUNTIME_ARRAY => {
                types.insert(a[0], Ty::Runtime { elem: a[1] });
            }
            OP_TYPE_STRUCT => {
                types.insert(a[0], Ty::Struct);
            }
            OP_TYPE_POINTER => {
                types.insert(
                    a[0],
                    Ty::Pointer {
                        class: a[1],
                        pointee: a[2],
                    },
                );
            }
            OP_TYPE_ACCEL => {
                types.insert(a[0], Ty::Accel);
            }
            OP_CONSTANT if a.len() >= 3 => {
                consts.insert(a[1], a[2]);
            }
            OP_VARIABLE => vars.push((a[0], a[1], a[2])),
            OP_DECORATE if a.len() >= 2 => match a[1] {
                DEC_SET => {
                    set.insert(a[0], a[2]);
                }
                DEC_BINDING => {
                    binding.insert(a[0], a[2]);
                }
                DEC_BLOCK => {
                    block.insert(a[0]);
                }
                DEC_BUFFER_BLOCK => {
                    buffer_block.insert(a[0]);
                }
                _ => {}
            },
            _ => {}
        }
        i += n;
    }
    for (ptr, id, class) in vars {
        if class == 9 {
            r.push = true;
            continue;
        }
        let (Some(&s), Some(&b)) = (set.get(&id), binding.get(&id)) else {
            continue;
        };
        let Some(Ty::Pointer { pointee, .. }) = types.get(&ptr).copied() else {
            continue;
        };
        let mut t = pointee;
        let mut count = 1u32;
        loop {
            match types.get(&t).copied() {
                Some(Ty::Array { elem, len }) => {
                    count = count.saturating_mul(*consts.get(&len).unwrap_or(&1));
                    t = elem;
                }
                Some(Ty::Runtime { elem }) => {
                    count = u32::MAX;
                    t = elem;
                }
                _ => break,
            }
        }
        let ty = match types.get(&t).copied() {
            Some(Ty::Image { dim: 5, sampled: 2 }) => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            Some(Ty::Image { dim: 5, .. }) => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            Some(Ty::Image { sampled: 2, .. }) => vk::DescriptorType::STORAGE_IMAGE,
            Some(Ty::Image { .. }) => vk::DescriptorType::SAMPLED_IMAGE,
            Some(Ty::Sampler) => vk::DescriptorType::SAMPLER,
            Some(Ty::SampledImage) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Some(Ty::Accel) => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            Some(Ty::Struct) if class == 12 || buffer_block.contains(&t) => {
                vk::DescriptorType::STORAGE_BUFFER
            }
            Some(Ty::Struct) if block.contains(&t) => vk::DescriptorType::UNIFORM_BUFFER,
            _ => return Err(format!("variable {id}: unknown descriptor type")),
        };
        let e = r.bindings.entry((s, b)).or_default();
        e.0.insert(ty.as_raw());
        e.1 = e.1.max(count);
    }
    Ok(r)
}

fn stage_of(model: u32) -> Option<vk::ShaderStageFlags> {
    Some(match model {
        0 => vk::ShaderStageFlags::VERTEX,
        1 => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        2 => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        3 => vk::ShaderStageFlags::GEOMETRY,
        4 => vk::ShaderStageFlags::FRAGMENT,
        5 => vk::ShaderStageFlags::COMPUTE,
        5364 => vk::ShaderStageFlags::TASK_EXT,
        5365 => vk::ShaderStageFlags::MESH_EXT,
        _ => return None,
    })
}

/// Set layouts (descriptor-buffer kind) for a reflection; every set from 0
/// to the highest used one.
fn layouts(c: &Ctx, r: &Reflection) -> Result<Vec<vk::DescriptorSetLayout>, String> {
    let max_set = r.bindings.keys().map(|k| k.0 + 1).max().unwrap_or(0);
    let mut out = Vec::new();
    for s in 0..max_set {
        let mut lists_store: Vec<Vec<vk::DescriptorType>> = Vec::new();
        let mut bs = Vec::new();
        for (&(set, b), (tys, count)) in &r.bindings {
            if set != s {
                continue;
            }
            let tys: Vec<vk::DescriptorType> = tys
                .iter()
                .map(|&t| vk::DescriptorType::from_raw(t))
                .collect();
            let sampler = tys.contains(&vk::DescriptorType::SAMPLER);
            let count = if *count == u32::MAX {
                if sampler { 2048 } else { 1 << 16 }
            } else {
                *count
            };
            let ty = if tys.len() == 1 {
                lists_store.push(Vec::new());
                tys[0]
            } else {
                lists_store.push(tys.clone());
                vk::DescriptorType::MUTABLE_EXT
            };
            bs.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(ty)
                    .descriptor_count(count)
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
        }
        let lists: Vec<vk::MutableDescriptorTypeListEXT> = lists_store
            .iter()
            .map(|l| vk::MutableDescriptorTypeListEXT::default().descriptor_types(l))
            .collect();
        let mut m =
            vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
        let mut ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .bindings(&bs);
        if lists_store.iter().any(|l| !l.is_empty()) {
            ci = ci.push_next(&mut m);
        }
        // SAFETY: valid create info.
        out.push(
            unsafe { c.device.create_descriptor_set_layout(&ci, None) }
                .map_err(|e| format!("set layout {s}: {e}"))?,
        );
    }
    Ok(out)
}

pub struct Outcome {
    pub hash: String,
    pub stage: String,
    pub result: Result<f64, String>,
}

/// Creates one shader; returns milliseconds of creation.
pub fn create(c: &Ctx, spv: &[u8], push_size: u32) -> Result<(String, f64), String> {
    let w = words(spv);
    let r = reflect(&w)?;
    let stage = stage_of(r.model).ok_or_else(|| format!("model {}", r.model))?;
    let sets = layouts(c, &r)?;
    let push = [vk::PushConstantRange::default()
        .stage_flags(if stage == vk::ShaderStageFlags::COMPUTE {
            vk::ShaderStageFlags::COMPUTE
        } else {
            vk::ShaderStageFlags::ALL_GRAPHICS
                | vk::ShaderStageFlags::MESH_EXT
                | vk::ShaderStageFlags::TASK_EXT
        })
        .size(push_size)];
    let d = &c.device;
    let name = format!("{stage:?}");
    let result = if stage == vk::ShaderStageFlags::COMPUTE {
        // SAFETY: valid create info.
        let pl = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let r = (|| {
            let module = c.shader_module(spv)?;
            let ci = [vk::ComputePipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(module)
                        .name(c"main"),
                )
                .layout(pl)];
            // SAFETY: valid create info.
            let p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
            // SAFETY: done with the module.
            unsafe { d.destroy_shader_module(module, None) };
            let p = p.map_err(|(_, e)| format!("compute pipeline: {e}"))?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            // SAFETY: ours, never used.
            unsafe { d.destroy_pipeline(p[0], None) };
            Ok(ms)
        })();
        // SAFETY: ours.
        unsafe { d.destroy_pipeline_layout(pl, None) };
        r
    } else {
        let so = c.so.as_ref().ok_or("no VK_EXT_shader_object")?;
        let mut flags = vk::ShaderCreateFlagsEXT::empty();
        if stage == vk::ShaderStageFlags::MESH_EXT {
            flags |= vk::ShaderCreateFlagsEXT::NO_TASK_SHADER;
        }
        let next = match stage {
            s if s == vk::ShaderStageFlags::VERTEX || s == vk::ShaderStageFlags::MESH_EXT => {
                vk::ShaderStageFlags::FRAGMENT
            }
            _ => vk::ShaderStageFlags::empty(),
        };
        let ci = [vk::ShaderCreateInfoEXT::default()
            .flags(flags)
            .stage(stage)
            .next_stage(next)
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(spv)
            .name(c"main")
            .set_layouts(&sets)
            .push_constant_ranges(&push)];
        let t0 = Instant::now();
        // SAFETY: valid create info.
        match unsafe { so.create_shaders(&ci, None) } {
            Ok(s) => {
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                // SAFETY: ours, never used.
                unsafe { so.destroy_shader(s[0], None) };
                Ok(ms)
            }
            Err((_, e)) => Err(format!("shader object: {e}")),
        }
    };
    for s in sets {
        // SAFETY: ours.
        unsafe { d.destroy_descriptor_set_layout(s, None) };
    }
    result.map(|ms| (name, ms))
}

/// Every `.spv` in `dir` (optionally only the first `limit`), on `threads`.
pub fn run(c: &Ctx, dir: &Path, limit: usize, threads: usize) -> Vec<Outcome> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map(|r| r.filter_map(Result::ok).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|x| x == "spv"));
    files.sort();
    files.truncate(limit);
    let push_size = 256.min(c.props.limits.max_push_constants_size);
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                while let Some(p) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let hash = p
                        .file_stem()
                        .map_or(String::new(), |s| s.to_string_lossy().into_owned());
                    let r = std::fs::read(p)
                        .map_err(|e| e.to_string())
                        .and_then(|b| create(c, &b, push_size));
                    let o = match r {
                        Ok((stage, ms)) => Outcome {
                            hash,
                            stage,
                            result: Ok(ms),
                        },
                        Err(e) => Outcome {
                            hash,
                            stage: "?".into(),
                            result: Err(e),
                        },
                    };
                    out.lock().unwrap_or_else(|e| e.into_inner()).push(o);
                }
            });
        }
    });
    let out = out.into_inner().unwrap_or_else(|e| e.into_inner());
    report(
        "corpus.wall_s",
        format!("{:.1}", t0.elapsed().as_secs_f64()),
    );
    out
}
