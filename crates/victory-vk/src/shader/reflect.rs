//! SPIR-V reflection: execution model, descriptor (set, binding) -> types and
//! counts, push-constant use. Pure CPU (vk_cpu_ tests). From victory-vk-probe
//! (local/vk-probe c4de01ffb).

use std::collections::{BTreeMap, BTreeSet};

use ash::vk;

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

/// The Vulkan stage of a SPIR-V execution model.
pub fn stage_of(model: u32) -> Option<vk::ShaderStageFlags> {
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
