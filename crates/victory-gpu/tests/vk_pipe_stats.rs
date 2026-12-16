#![cfg(feature = "vk")]

use std::ffi::CStr;
use std::path::Path;

use ash::vk;
use victory_shader::emit_spirv::{SpirvLayout, SpirvRootViewKind, translate_spirv};
use victory_vk::desc::{Heap, SamplerHeap};
use victory_vk::device::{Device, Options};
use victory_vk::shader::pipeline::Layouts;

fn cstr(buf: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan guarantees null-terminated strings in fixed-size char arrays.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn inspect_private_vars(words: &[u32]) {
    use std::collections::{HashMap, HashSet};
    let mut i = 5;
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut ty_array: HashMap<u32, (u32, u32)> = HashMap::new(); // id -> (elem_ty, len_id)
    let mut ty_ptr: HashMap<u32, (u32, u32)> = HashMap::new(); // id -> (sc, pointee)
    let mut vars: Vec<(u32, u32, u32, Option<u32>)> = Vec::new(); // (id, ptr_ty, sc, init)
    let mut access_base: HashMap<u32, u32> = HashMap::new();
    let mut loads: HashMap<u32, usize> = HashMap::new();
    let mut stores: HashMap<u32, usize> = HashMap::new();
    let mut const_nulls: HashSet<u32> = HashSet::new();
    let mut undefs: HashSet<u32> = HashSet::new();
    let mut const_comps: HashSet<u32> = HashSet::new();

    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        let w = &words[i..i + wc];
        match op {
            43 if wc >= 4 => {
                // OpConstant
                const_u32.insert(w[2], w[3]);
            }
            44 if wc >= 3 => {
                // OpConstantComposite
                const_comps.insert(w[2]);
            }
            46 if wc >= 3 => {
                // OpConstantNull
                const_nulls.insert(w[2]);
            }
            1 if wc >= 3 => {
                // OpUndef
                undefs.insert(w[2]);
            }
            28 if wc >= 4 => {
                // OpTypeArray
                ty_array.insert(w[1], (w[2], w[3]));
            }
            32 if wc >= 4 => {
                // OpTypePointer
                ty_ptr.insert(w[1], (w[2], w[3]));
            }
            59 if wc >= 4 => {
                // OpVariable
                let sc = w[3];
                if sc == 6 || sc == 7 || sc == 4 {
                    let init = (wc >= 5).then(|| w[4]);
                    vars.push((w[2], w[1], sc, init));
                }
            }
            65 | 66 if wc >= 4 => {
                // OpAccessChain / OpInBoundsAccessChain
                let mut base = w[3];
                while let Some(&b) = access_base.get(&base) {
                    base = b;
                }
                access_base.insert(w[2], base);
            }
            61 if wc >= 4 => {
                // OpLoad
                let mut base = w[3];
                while let Some(&b) = access_base.get(&base) {
                    base = b;
                }
                *loads.entry(base).or_default() += 1;
            }
            62 if wc >= 3 => {
                // OpStore
                let mut base = w[1];
                while let Some(&b) = access_base.get(&base) {
                    base = b;
                }
                *stores.entry(base).or_default() += 1;
            }
            _ => {}
        }
        i += wc;
    }
    for (id, ptr_ty, sc, init) in vars {
        let sc_name = match sc {
            4 => "Workgroup",
            6 => "Private",
            7 => "Function",
            _ => "?",
        };
        let pointee = ty_ptr.get(&ptr_ty).map(|p| p.1).unwrap_or(0);
        let arr_info = if let Some(&(elem, len_id)) = ty_array.get(&pointee) {
            format!("arr(elem=%{elem}, len={:?})", const_u32.get(&len_id))
        } else {
            format!("ty=%{pointee}")
        };
        let init_kind = match init {
            None => "None".to_string(),
            Some(x) if const_nulls.contains(&x) => format!("ConstNull(%{x})"),
            Some(x) if undefs.contains(&x) => format!("Undef(%{x})"),
            Some(x) if const_comps.contains(&x) => format!("ConstComposite(%{x})"),
            Some(x) => format!("Const(%{x})"),
        };
        println!(
            "  var %{id} sc={sc_name} {arr_info} init={init_kind} loads={} stores={}",
            loads.get(&id).copied().unwrap_or(0),
            stores.get(&id).copied().unwrap_or(0),
        );
    }
}

#[test]
#[ignore]
fn dump_compute_pipeline_stats() {
    // SAFETY: single-threaded diagnostic test before Device::new.
    unsafe {
        std::env::set_var("VICTORY_VK_PIPE_STATS", "1");
    }
    let dev = Device::new(Options {
        heap: false,
        ..Default::default()
    })
    .expect("Device::new");
    let pe = dev
        .pipe_exec
        .as_ref()
        .expect("VK_KHR_pipeline_executable_properties not enabled/supported");

    let cache_dir = Path::new("F:/victory-cache/vk-direct-nobda/pipelines/vk");
    let containers_dir = Path::new("F:/victory-cache/vk-direct-nobda/pipelines/containers");

    let heap = Heap::new(&dev, 4096).expect("Heap::new");
    let samplers = SamplerHeap::new(&dev, 2048, cache_dir).expect("SamplerHeap::new");
    let layouts = Layouts::new(
        &dev,
        heap.set_layout,
        samplers.set_layout,
        heap.root_views.set_layout,
    );
    let pipe_layout = layouts.for_push_bytes(&dev.device, 256).expect("layout");

    // Standard compute SpirvLayout matching game defaults (CBV_SSBO=1, BDA_RECORDS=0).
    let mut root_views = vec![(254, SpirvRootViewKind::Srv), (255, SpirvRootViewKind::Srv)];
    for r in 0..16 {
        root_views.push((r, SpirvRootViewKind::Cbv));
        root_views.push((r, SpirvRootViewKind::Srv));
        root_views.push((r, SpirvRootViewKind::Uav));
    }
    let static_samplers: Vec<(u32, u32)> = (0..32).map(|r| (r, r)).collect();
    let layout = SpirvLayout {
        user_data_words: 32,
        root_views,
        push_base: 0,
        static_samplers,
        bounded: 0,
        bda_rooms: 0,
        image_binding: if victory_vk::desc::image_array() {
            victory_vk::desc::IMAGE_BINDING
        } else {
            0
        },
        texel_binding: if victory_vk::desc::texel_array() {
            victory_vk::desc::TEXEL_BINDING
        } else {
            0
        },
        cbv_ssbo: victory_vk::desc::cbv_ssbo(),
        root_cbv_a16: victory_vk::desc::root_cbv_a16(),
        cbv_vec4: victory_vk::desc::heap_cbv_vec4(),
        view_heap_limit: victory_vk::desc::NULL_VIEW_SLOT,
    };

    let targets: &[(&str, &str)] = &[
        (
            "982f3cccd5c04294",
            "CS_ReconstructRaymarchClassifiedNoAlpha (90x: 0.11->9.90ms)",
        ),
        (
            "d9978c76c746d809",
            "CS_ReconstructRaymarchClassifiedFull    (29x: 0.06->1.73ms)",
        ),
        (
            "fdd56d97a806bcca",
            "CS_Prop_BatchNoCull                     (>69x: <0.02->1.38ms)",
        ),
        (
            "84eafa50504bc9ef",
            "CS_Gather_Classified_16                 (>54x: <0.02->1.09ms)",
        ),
        (
            "c47e03e0e3946741",
            "CS_SolvePerVertConstraint               (14x: 0.03->0.42ms)",
        ),
        (
            "348e1e8c414c7eca",
            "CS_SkyMain                              (9.1x: 0.06->0.55ms)",
        ),
        (
            "be6ce5d849d51127",
            "CS_ShadowRenderTiledCascadesCB          (7.7x: 0.06->0.46ms)",
        ),
        (
            "4fb416369fc50b6e",
            "CS_BatchCullBatchCSMeshlets             (5.5x: 0.10->0.55ms)",
        ),
        (
            "f22a76fcb967ee59",
            "CS_ScreenProbes_TraceRays (CONTROL 0.9x: 0.55->0.49ms)",
        ),
        (
            "34fb51b8a0312e82",
            "CS_ScreenProbes_TempRes   (CONTROL 0.9x: 0.41->0.38ms)",
        ),
    ];

    for &(hash, label) in targets {
        let path = containers_dir.join(format!("{hash}.cdxil"));
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                println!("{hash} {label}: read err: {e}");
                continue;
            }
        };
        let (words, wave_size) = match translate_spirv(&bytes, &layout) {
            Ok(r) => r,
            Err(e) => {
                println!("{hash} {label}: translate_spirv err: {e}");
                continue;
            }
        };
        let smci = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { dev.device.create_shader_module(&smci, None) }.expect("module");
        let wave = wave_size.unwrap_or(0);
        let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(wave);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if wave != 0 {
            stage = stage.push_next(&mut req_sg);
        }
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(
                vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
                    | vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR,
            )
            .stage(stage)
            .layout(pipe_layout)];
        let pipe = match unsafe {
            dev.device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
        } {
            Ok(mut v) => v.remove(0),
            Err((_, e)) => {
                println!("{hash} {label}: create_compute_pipelines err: {e:?}");
                unsafe { dev.device.destroy_shader_module(module, None) };
                continue;
            }
        };

        let pi = vk::PipelineInfoKHR::default().pipeline(pipe);
        let props = unsafe { pe.get_pipeline_executable_properties(&pi) }.expect("exec props");
        println!(
            "\n=== {hash} | {label} (spv_words={}, wave={}) ===",
            words.len(),
            wave
        );
        inspect_private_vars(&words);
        for (ei, ep) in props.iter().enumerate() {
            println!(
                "  exec[{ei}]: {} (subgroup_size={})",
                cstr(&ep.name),
                ep.subgroup_size
            );
            let ei_info = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipe)
                .executable_index(ei as u32);
            let stats =
                unsafe { pe.get_pipeline_executable_statistics(&ei_info) }.expect("exec stats");
            for st in &stats {
                let name = cstr(&st.name);
                let val = unsafe {
                    match st.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                            format!("{}", st.value.b32 != 0)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                            format!("{}", st.value.i64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                            format!("{}", st.value.u64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                            format!("{:.3}", st.value.f64)
                        }
                        _ => "?".to_string(),
                    }
                };
                println!("    {name:36}: {val}");
            }
        }

        unsafe {
            dev.device.destroy_pipeline(pipe, None);
            dev.device.destroy_shader_module(module, None);
        }
    }
}

#[test]
#[ignore]
fn probe_nvidia_const_array_cutoff() {
    unsafe {
        std::env::set_var("VICTORY_VK_PIPE_STATS", "1");
    }
    let dev = Device::new(Options {
        heap: false,
        ..Default::default()
    })
    .expect("Device::new");
    let pe = dev.pipe_exec.as_ref().expect("pipe_exec");

    // Minimal compute shader with 1 or 2 Private/Function initialized float arrays read dynamically.
    let pl_ci = vk::PipelineLayoutCreateInfo::default();
    let pipe_layout = unsafe { dev.device.create_pipeline_layout(&pl_ci, None) }.unwrap();

    for &(sc, sc_name, lens) in &[
        (6u32, "Private", &[512u32][..]),
        (6, "Private", &[1024][..]),
        (6, "Private", &[2048][..]),
        (6, "Private", &[4096][..]),
        (6, "Private", &[4160][..]),
        (6, "Private", &[2080, 2080][..]),
        (6, "Private", &[1040, 1040, 1040, 1040][..]),
        (7, "Function", &[4160][..]),
        (7, "Function", &[2080, 2080][..]),
    ] {
        // Build a tiny valid SPIR-V 1.6 compute shader reading each array at gl_GlobalInvocationID.x
        let mut w = Vec::<u32>::new();
        let emit = |buf: &mut Vec<u32>, op: u16, ops: &[u32]| {
            buf.push((((ops.len() + 1) as u32) << 16) | (op as u32));
            buf.extend_from_slice(ops);
        };
        let mut next_id = 1u32;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };
        let id_void = alloc();
        let id_fn_ty = alloc();
        let id_u32 = alloc();
        let id_f32 = alloc();
        let id_v3u32 = alloc();
        let id_ptr_in_v3u32 = alloc();
        let id_gid = alloc();
        let id_main = alloc();
        let id_entry = alloc();
        let id_ptr_sc_f32 = alloc();
        let id_c0 = alloc();
        let id_c_mask = alloc();

        let mut types = Vec::new();
        let mut decos = Vec::new();
        let mut body = Vec::new();
        let mut fn_vars = Vec::new();
        let mut iface = vec![id_gid];

        emit(&mut types, 19, &[id_void]); // OpTypeVoid
        emit(&mut types, 33, &[id_fn_ty, id_void]); // OpTypeFunction
        emit(&mut types, 21, &[id_u32, 32, 0]); // OpTypeInt 32 0
        emit(&mut types, 22, &[id_f32, 32]); // OpTypeFloat 32
        emit(&mut types, 23, &[id_v3u32, id_u32, 3]); // OpTypeVector
        emit(&mut types, 32, &[id_ptr_in_v3u32, 1, id_v3u32]); // Input
        emit(&mut types, 32, &[id_ptr_sc_f32, sc, id_f32]);
        emit(&mut types, 43, &[id_u32, id_c0, 0]);
        emit(&mut types, 43, &[id_u32, id_c_mask, 511]);
        emit(&mut types, 59, &[id_ptr_in_v3u32, id_gid, 1]); // GlobalInvocationId
        emit(&mut decos, 71, &[id_gid, 11, 28]); // BuiltIn GlobalInvocationId

        // Load gid.x & 511
        let id_gid_val = alloc();
        let id_idx = alloc();
        emit(&mut body, 61, &[id_v3u32, id_gid_val, id_gid]);
        let id_gidx = alloc();
        emit(&mut body, 81, &[id_u32, id_gidx, id_gid_val, 0]);
        emit(&mut body, 199, &[id_u32, id_idx, id_gidx, id_c_mask]); // OpBitwiseAnd

        let mut acc = alloc();
        emit(&mut types, 43, &[id_f32, acc, 0]); // 0.0f

        for &len in lens {
            let id_len = alloc();
            let id_arr = alloc();
            let id_ptr_arr = alloc();
            let id_init = alloc();
            let id_var = alloc();
            emit(&mut types, 43, &[id_u32, id_len, len]);
            emit(&mut types, 28, &[id_arr, id_f32, id_len]);
            emit(&mut types, 32, &[id_ptr_arr, sc, id_arr]);
            // Non-trivial OpConstantComposite with distinct values so compiler can't fold to 0
            let mut elems = Vec::with_capacity(len as usize);
            for k in 0..len {
                let cid = alloc();
                emit(
                    &mut types,
                    43,
                    &[id_f32, cid, ((k as f32) * 0.125 + 1.0).to_bits()],
                );
                elems.push(cid);
            }
            let mut cc_ops = Vec::with_capacity(2 + elems.len());
            cc_ops.push(id_arr);
            cc_ops.push(id_init);
            cc_ops.extend_from_slice(&elems);
            emit(&mut types, 44, &cc_ops);
            if sc == 6 {
                emit(&mut types, 59, &[id_ptr_arr, id_var, sc, id_init]);
                iface.push(id_var);
            } else {
                emit(&mut fn_vars, 59, &[id_ptr_arr, id_var, sc, id_init]);
            }
            let id_ep = alloc();
            let id_lv = alloc();
            let id_add = alloc();
            emit(&mut body, 65, &[id_ptr_sc_f32, id_ep, id_var, id_idx]);
            emit(&mut body, 61, &[id_f32, id_lv, id_ep]);
            emit(&mut body, 129, &[id_f32, id_add, acc, id_lv]); // OpFAdd
            acc = id_add;
        }
        // Keep acc live? Store to nothing -> actually NVIDIA may DCE acc! Let's add a tiny SSBO output!
        // Instead, just add a 1-element SSBO at set 0 binding 0? No, pipe_layout has 0 sets!
        // Use OpStore into a Workgroup variable so acc isn't DCE'd!
        let id_ptr_wg = alloc();
        let id_wg = alloc();
        emit(&mut types, 32, &[id_ptr_wg, 4, id_f32]);
        emit(&mut types, 59, &[id_ptr_wg, id_wg, 4]);
        iface.push(id_wg);
        emit(&mut body, 62, &[id_wg, acc]);
        emit(&mut body, 253, &[]); // OpReturn

        // Assemble SPIR-V 1.6
        w.extend_from_slice(&[0x0723_0203, 0x0001_0600, 0, next_id, 0]);
        emit(&mut w, 17, &[1]); // OpCapability Shader
        emit(&mut w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        let mut ep_ops = vec![5, id_main, u32::from_le_bytes(*b"main"), 0];
        ep_ops.extend_from_slice(&iface);
        emit(&mut w, 15, &ep_ops); // OpEntryPoint GLCompute
        emit(&mut w, 16, &[id_main, 17, 64, 1, 1]); // LocalSize 64,1,1
        w.extend_from_slice(&decos);
        w.extend_from_slice(&types);
        emit(&mut w, 54, &[id_void, id_main, 0, id_fn_ty]);
        emit(&mut w, 248, &[id_entry]);
        w.extend_from_slice(&fn_vars);
        w.extend_from_slice(&body);
        emit(&mut w, 56, &[]);

        let smci = vk::ShaderModuleCreateInfo::default().code(&w);
        let module = unsafe { dev.device.create_shader_module(&smci, None) }.unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)
            .stage(stage)
            .layout(pipe_layout)];
        let pipe = unsafe {
            dev.device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
        }
        .unwrap()
        .remove(0);
        let ei = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipe)
            .executable_index(0);
        let stats = unsafe { pe.get_pipeline_executable_statistics(&ei) }.unwrap();
        let mut regs = 0u64;
        let mut lmem = 0u64;
        let mut bin = 0u64;
        for st in &stats {
            let n = cstr(&st.name);
            let v = unsafe { st.value.u64 };
            match n.as_str() {
                "Register Count" => regs = v,
                "Local Memory Size" => lmem = v.saturating_sub(0x10_0000_0000),
                "Binary Size" => bin = v,
                _ => {}
            }
        }
        println!("{sc_name:8} {lens:?}: regs={regs:3} lmem={lmem:6} B  bin={bin:6} B");
        unsafe {
            dev.device.destroy_pipeline(pipe, None);
            dev.device.destroy_shader_module(module, None);
        }
    }
    unsafe { dev.device.destroy_pipeline_layout(pipe_layout, None) };
}
