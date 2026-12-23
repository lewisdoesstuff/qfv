//! Console wave64 compute programs on a host of 32-lane waves, two console lanes per host
//! thread ([`lower::with_pairs`]): hand-assembled programs in groups of one to eight console
//! waves, lowered, validated by `dxil.dll` when present, and run on the host GPU when it
//! takes waves of 32, thread by thread against what the console gives.
//!
//! The programs are ours (the shapes the console compiler emits for HLSL wave operations and
//! a group prefix scan); none is a title's.

use super::test_host::{Dispatch, Root, TestHost as Host, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, ir};

const S_ENDPGM: u32 = 0xBF81_0000;
pub(super) const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// `buffer_store_dword v<data>, v15, s[8:11], 0 offen offset:<bytes>`.
pub(super) fn store(data: u32, bytes: u32) -> [u32; 2] {
    [0xE070_1000 | bytes, 0x8002_000F | data << 8]
}

/// `v_lshlrev_b32 v15, 4, v0`: four dwords per console thread for [`store`].
pub(super) const ROW: u32 = 0x341E_0084;

/// A wave64 compute program of `threads` threads (thread index in v0), root constants in
/// s0..s3, a raw UAV's descriptor in s[8:11], `lds` bytes of LDS, then `body`.
pub(super) fn native(body: &[u32], threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        S_WAITCNT_LGKM,
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | lds.div_ceil(512) << 15, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The ways `emit::pairs` has to lower a program two console lanes per host thread, the last
/// tried first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// Every instruction for both lanes.
    Both,
    /// The stretches that need no other lane one lane at a time (`lower::turns`).
    Turns,
    /// The same with the program's blocks cut for it.
    Cut,
}

impl Form {
    pub(super) const ALL: [Form; 3] = [Form::Both, Form::Turns, Form::Cut];
}

/// `native` lowered two console lanes per host thread for a host of 32-lane waves, as
/// `emit::pairs` does (a program without stretches as [`Form::Both`], one with nothing to cut
/// as [`Form::Turns`]).
pub(super) fn lower_paired(native: &NativeProgram, form: Form) -> Result<HostShader, ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let (plain, wide) = super::pairs_form(native, &p).expect("the paired form");
    let cuts: &[bool] = match form {
        Form::Both => &[],
        Form::Turns => &[false],
        Form::Cut => &[true, false],
    };
    let turns = cuts
        .iter()
        .find_map(|&cut| super::turns_form(native, &plain, &wide, cut));
    let s = turns.as_ref().unwrap_or(&plain);
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::with_pairs(|| {
        lower::lower(&lower::Parts {
            native,
            p: &s.p,
            st: &s.st,
            io: &s.io,
            res: &s.res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            geometry: None,
        })
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    assert_eq!(
        lowered.wave_size,
        Some(32),
        "paired programs ask for 32-lane waves"
    );
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: s.res.root_indexed_views.clone(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    })
}

/// [`lower_paired`], validated.
pub(super) fn paired_as(native: &NativeProgram, form: Form) -> Result<HostShader, ShaderError> {
    let shader = lower_paired(native, form)?;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Ok(shader)
}

/// [`lower_paired`] with the SPIR-V the direct emitter writes, and its wave size.
pub(super) fn paired_spirv(native: &NativeProgram, form: Form) -> (HostShader, Vec<u32>, u32) {
    use crate::emit_spirv::{SpirvLayout, SpirvRootViewKind};
    use victory_vk::shader::layout::RootViewKind;
    let host = lower_paired(native, form).expect("lower");
    let root = super::test_host::root_layout(&host);
    let layout = SpirvLayout {
        user_data_words: root.user_data_words,
        root_views: root
            .root_views
            .iter()
            .map(|&(r, k)| {
                let k = match k {
                    RootViewKind::Cbv => SpirvRootViewKind::Cbv,
                    RootViewKind::Srv => SpirvRootViewKind::Srv,
                    RootViewKind::Uav => SpirvRootViewKind::Uav,
                };
                (r, k)
            })
            .collect(),
        push_base: root.push_base,
        bounded: root.bounded,
        ..SpirvLayout::default()
    };
    let (_, out) = crate::emit_spirv::capture_for_test(&layout, || lower_paired(native, form));
    let (words, wave) = out.unwrap_or_else(|e| panic!("direct SPIR-V: {e}"));
    (host, words, wave.unwrap_or(0))
}

fn paired(native: &NativeProgram) -> Result<HostShader, ShaderError> {
    paired_as(native, Form::Both)
}

/// Runs `shader` as one group and returns its UAV of `dwords`, or none without a hardware
/// device of 32-lane waves.
pub(super) fn run(shader: &HostShader, dwords: u32) -> Option<Vec<u32>> {
    // (WARP refuses `WaveSize(32)`: hardware only)
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!(
                "the hardware device does not take this program (waves of 32?): {e}; not run"
            );
            return None;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out.into_iter().next().expect("the UAV"))
}

/// Ballots, lane numbers and lane reads across the console wave: thread t stores
/// (count of the wave's lanes with t % 4 == 0, the high word of that mask, its console lane
/// from `v_mbcnt`, lane 63's thread index from `v_readlane`).
#[test]
fn gpu_ballots_lane_numbers_and_lane_reads_are_the_consoles() {
    let mut body = vec![
        0x3602_0083, // v_and_b32 v1, 3, v0
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_026B, // v_mov_b32 v3, vcc_hi
        0xD765_0004,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v4, -1, 0
        0xD766_0004,
        0x0002_08C1, // v_mbcnt_hi_u32_b32 v4, -1, v4
        0xD760_0007,
        0x0001_7F00, // v_readlane_b32 s7, v0, 63
        0x7E0A_0207, // v_mov_b32 v5, s7
        ROW,
    ];
    for (k, v) in [2, 3, 4, 5].into_iter().enumerate() {
        body.extend_from_slice(&store(v, 4 * k as u32));
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (threads, form) in [64, 256, 512]
        .into_iter()
        .flat_map(|n| Form::ALL.map(|f| (n, f)))
    {
        let shader = paired_as(&native(&body, threads, 0), form).expect("lower");
        let Some(out) = run(&shader, 4 * threads) else {
            return;
        };
        for t in 0..threads {
            let got = &out[4 * t as usize..4 * t as usize + 4];
            assert_eq!(
                got,
                [16, 0x1111_1111, t & 63, (t & !63) + 63],
                "thread {t} of {threads}"
            );
        }
        eprintln!("ran on the device: {threads} threads, ballots and lane reads exact");
    }
}

/// `v_readfirstlane` where EXEC holds only upper-half lanes (40..63 of each wave): the
/// console's first lane of EXEC is lane 40, in the other half of the host thread's pair.
#[test]
fn gpu_the_first_lane_of_exec_may_be_in_the_upper_half() {
    let mut body = vec![
        0x3602_00BF, // v_and_b32 v1, 63, v0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7DA6_02A8, // v_cmpx_le_u32 exec, 40, v1
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E04_0206, // v_mov_b32 v2, s6
        ROW,
    ];
    body.extend_from_slice(&store(2, 0));
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (threads, form) in [64, 256]
        .into_iter()
        .flat_map(|n| Form::ALL.map(|f| (n, f)))
    {
        let shader = paired_as(&native(&body, threads, 0), form).expect("lower");
        let Some(out) = run(&shader, 4 * threads) else {
            return;
        };
        for t in 0..threads {
            assert_eq!(
                out[4 * t as usize],
                (t & !63) + 40,
                "thread {t} of {threads}"
            );
        }
        eprintln!("ran on the device: {threads} threads, first lane of EXEC exact");
    }
}

/// A lane mask in an SGPR pair whose dwords were written apart: lanes 32-63 take the high
/// dword as it is where the mask is used (upstream #2780/#2783: lowering looked for the
/// high dword beside the low one's write, and found none, or one written over since). Read
/// by `v_cndmask_b32`, and made EXEC by `s_and_saveexec_b64` (a mask the structure pass
/// holds as an opaque atom). The halves come from the root constants (all 0), so they are
/// not known when the program is lowered.
#[test]
fn gpu_a_mask_set_by_halves_tests_its_high_dword_in_lanes_32_to_63() {
    let apart = [
        0xBE8C_0300, // s_mov_b32 s12, s0 (0)
        0xBE8D_0700, // s_not_b32 s13, s0 (-1)
    ];
    let over = [
        0xBE8C_0400, // s_mov_b64 s[12:13], s[0:1] (0)
        0xBE8D_0700, // s_not_b32 s13, s0 (-1)
    ];
    // v_cndmask_b32 v1, 0, -1, s[12:13] (VOP3): -1 where the lane's bit is set.
    let select = [0xD501_0001, 0x0031_8280];
    let exec = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBE8E_240C, // s_and_saveexec_b64 s[14:15], s[12:13]
        0x7E02_02C1, // v_mov_b32 v1, -1
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (what, set) in [("written apart", apart), ("high dword written over", over)] {
        for (by, use_) in [("a select", &select[..]), ("EXEC", &exec[..])] {
            let mut body = set.to_vec();
            body.extend_from_slice(use_);
            body.push(ROW);
            body.extend_from_slice(&store(1, 0));
            let shader = paired(&native(&body, 64, 0)).expect("lower");
            let Some(out) = run(&shader, 4 * 64) else {
                return;
            };
            for t in 0..64u32 {
                let want = if t >= 32 { u32::MAX } else { 0 };
                assert_eq!(out[4 * t as usize], want, "{what}, by {by}: lane {t}");
            }
            eprintln!("ran on the device: a mask {what}, read by {by}: lanes 32-63 exact");
        }
    }
}

/// A small assembler: words with branch targets patched once the labels are known.
pub(super) struct Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
}

impl Asm {
    pub(super) fn new() -> Self {
        Self {
            words: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }
    pub(super) fn label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }
    pub(super) fn here(&mut self, l: usize) {
        self.labels[l] = Some(self.words.len());
    }
    pub(super) fn w(&mut self, words: &[u32]) {
        self.words.extend_from_slice(words);
    }
    /// A SOPP branch (`opcode` word with a zero offset) to `l`.
    pub(super) fn branch(&mut self, opcode: u32, l: usize) {
        self.fixups.push((self.words.len(), l));
        self.words.push(opcode);
    }
    pub(super) fn done(mut self) -> Vec<u32> {
        for (at, l) in self.fixups {
            let target = self.labels[l].expect("label placed") as i64;
            let delta = target - (at as i64 + 1);
            self.words[at] |= (delta as i16 as u16) as u32;
        }
        self.words
    }
}

/// The group prefix scan the console compiler makes of `WavePrefixSum` plus a group total
/// table (the shape of the structure builder's scan stages): within each 32 lanes by
/// swizzles and constant masks, the upper half adds lane 31's total (a constant mask
/// `0:-1`), lane 63 stores the wave's total to LDS, the group meets, and each wave's lanes
/// add up the totals of the waves before theirs in a loop that keeps the running sum in a
/// scalar (`v_readfirstlane` where only the remaining lanes run).
fn scan_program() -> Vec<u32> {
    let mut a = Asm::new();
    a.w(&[
        0x360A_0087, // v_and_b32 v5, 7, v0
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5            value = 1 + t % 8
        0x7E0C_0305, // v_mov_b32 v6, v5
    ]);
    // inclusive scan within each 32 lanes
    for (swizzle, mask) in [
        (30, 0xAAAA_AAAA),
        (60, 0xCCCC_CCCC),
        (120, 0xF0F0_F0F0),
        (240, 0xFF00_FF00),
        (480, 0xFFFF_0000),
    ] {
        a.w(&[
            0xBE80_03FF,
            mask, // s_mov_b32 s0, mask
            0xBE81_03FF,
            mask, // s_mov_b32 s1, mask
            0xD8D4_0000 | swizzle,
            0x0700_0006, // ds_swizzle_b32 v7, v6 offset:swizzle
            S_WAITCNT_LGKM,
            0xD501_0007,
            0x0002_0E80, // v_cndmask_b32 v7, 0, v7, s[0:1]
            0x4A0C_0D07, // v_add_nc_u32 v6, v7, v6
        ]);
    }
    a.w(&[
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_03C1, // s_mov_b32 s1, -1
        0xD760_0006,
        0x0001_3F06, // v_readlane_b32 s6, v6, 31
        0xD501_0008,
        0x0000_0C80, // v_cndmask_b32 v8, 0, s6, s[0:1]
        0x4A0C_0D08, // v_add_nc_u32 v6, v8, v6           inclusive scan in the wave
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0009,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v9, -1, v7     console lane
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0          wave index
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DA4_12BF, // v_cmpx_eq_u32 exec, 63, v9
        0x3410_0E82, // v_lshlrev_b32 v8, 2, v7
        0xD834_0000,
        0x0000_0608, // ds_write_b32 v8, v6
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
        0x7E10_0280, // v_mov_b32 v8, 0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DAA_0E80, // v_cmpx_ne_u32 exec, 0, v7
    ]);
    let (top, done) = (a.label(), a.label());
    a.branch(0xBF88_0000, done); // s_cbranch_execz done
    a.w(&[
        0xBE86_047E, // s_mov_b64 s[6:7], exec           lanes still adding
        0xBE92_0380, // s_mov_b32 s18, 0                  wave w
        0xBE93_0380, // s_mov_b32 s19, 0                  running sum
    ]);
    a.here(top);
    a.w(&[
        0x8F10_8212, // s_lshl_b32 s16, s18, 2
        0x8112_8112, // s_add_i32 s18, s18, 1
        0x7E10_0210, // v_mov_b32 v8, s16
        0xD8D8_0000,
        0x0800_0008, // ds_read_b32 v8, v8
        S_WAITCNT_LGKM,
        0x4A10_1013, // v_add_nc_u32 v8, s19, v8
        0x7E26_0508, // v_readfirstlane_b32 s19, v8
        0xBE90_047E, // s_mov_b64 s[16:17], exec
        0x7DA4_0E12, // v_cmpx_eq_u32 exec, s18, v7      lanes of wave s18 are done
        0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
        0x87FE_0610, // s_and_b64 exec, s[16:17], s[6:7]
    ]);
    a.branch(0xBF85_0000, top); // s_cbranch_scc1 top
    a.here(done);
    a.w(&[
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0x4A0C_0D08, // v_add_nc_u32 v6, v8, v6
        ROW,
    ]);
    a.w(&store(6, 0));
    a.done()
}

#[test]
fn gpu_a_group_prefix_scan_over_several_console_waves_is_exact() {
    let body = scan_program();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (threads, form) in [64, 256, 512]
        .into_iter()
        .flat_map(|n| Form::ALL.map(|f| (n, f)))
    {
        let native = native(&body, threads, 32);
        let shader = paired_as(&native, form).expect("lower");
        let Some(out) = run(&shader, 4 * threads) else {
            return;
        };
        let mut sum = 0;
        for t in 0..threads {
            sum += 1 + t % 8;
            assert_eq!(out[4 * t as usize], sum, "thread {t} of {threads}");
        }
        eprintln!("ran on the device: a prefix scan over {threads} threads, exact");
    }
}

/// A group barrier inside a branch the console waves of a group may take differently (here:
/// only waves whose s-constant says so... a lane branch, wave-wide in pairs): the host's
/// barrier would wait for waves that never come, so the paired form refuses the program.
#[test]
fn a_barrier_where_the_waves_of_a_group_may_part_is_refused() {
    let mut a = Asm::new();
    let skip = a.label();
    a.w(&[
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0          wave index
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DAA_0E80, // v_cmpx_ne_u32 exec, 0, v7         not wave 0
    ]);
    a.branch(0xBF88_0000, skip); // s_cbranch_execz skip
    a.w(&[0xBF8A_0000]); // s_barrier
    a.here(skip);
    a.w(&[0xBEFE_0400, ROW]); // s_mov_b64 exec, s[0:1]
    a.w(&store(7, 0));
    let body = a.done();
    // one console wave per group: no other wave to wait for
    assert!(paired(&native(&body, 64, 0)).is_ok());
    let r = paired(&native(&body, 128, 0));
    assert!(
        matches!(&r, Err(ShaderError::Unsupported { what, .. }) if what.contains("may part")),
        "{:?}",
        r.err()
    );
}
