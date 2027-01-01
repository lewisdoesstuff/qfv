use std::env;
use std::path::PathBuf;

const CORE_SOURCES: &[&str] = &[
    // src/ (decoder + shared)
    "src/opus.c",
    "src/opus_decoder.c",
    "src/extensions.c",
    // celt/ (decoder + shared)
    "celt/bands.c",
    "celt/celt.c",
    "celt/celt_decoder.c",
    "celt/cwrs.c",
    "celt/entcode.c",
    "celt/entdec.c",
    "celt/entenc.c",
    "celt/kiss_fft.c",
    "celt/laplace.c",
    "celt/mathops.c",
    "celt/mdct.c",
    "celt/modes.c",
    "celt/pitch.c",
    "celt/celt_lpc.c",
    "celt/quant_bands.c",
    "celt/rate.c",
    "celt/vq.c",
    // silk/ (decoder + shared)
    "silk/CNG.c",
    "silk/code_signs.c",
    "silk/init_decoder.c",
    "silk/decode_core.c",
    "silk/decode_frame.c",
    "silk/decode_parameters.c",
    "silk/decode_indices.c",
    "silk/decode_pulses.c",
    "silk/decoder_set_fs.c",
    "silk/dec_API.c",
    "silk/gain_quant.c",
    "silk/interpolate.c",
    "silk/NLSF_decode.c",
    "silk/PLC.c",
    "silk/shell_coder.c",
    "silk/tables_gain.c",
    "silk/tables_LTP.c",
    "silk/tables_NLSF_CB_NB_MB.c",
    "silk/tables_NLSF_CB_WB.c",
    "silk/tables_other.c",
    "silk/tables_pitch_lag.c",
    "silk/tables_pulses_per_block.c",
    "silk/process_NLSFs.c",
    "silk/stereo_MS_to_LR.c",
    "silk/biquad_alt.c",
    "silk/debug.c",
    "silk/decode_pitch.c",
    "silk/inner_prod_aligned.c",
    "silk/lin2log.c",
    "silk/log2lin.c",
    "silk/LPC_analysis_filter.c",
    "silk/LPC_fit.c",
    "silk/LPC_inv_pred_gain.c",
    "silk/NLSF_unpack.c",
    "silk/bwexpander.c",
    "silk/bwexpander_32.c",
    "silk/pitch_est_tables.c",
    "silk/table_LSF_cos.c",
    "silk/NLSF2A.c",
    "silk/NLSF_stabilize.c",
    "silk/resampler.c",
    "silk/resampler_down2_3.c",
    "silk/resampler_down2.c",
    "silk/resampler_private_AR2.c",
    "silk/resampler_private_down_FIR.c",
    "silk/resampler_private_IIR_FIR.c",
    "silk/resampler_private_up2_HQ.c",
    "silk/resampler_rom.c",
    "silk/sigm_Q15.c",
    "silk/sort.c",
    "silk/sum_sqr_shift.c",
    "silk/stereo_decode_pred.c",
    // silk/float/ (shared helpers)
    "silk/float/inner_product_FLP.c",
    "silk/float/scale_copy_vector_FLP.c",
    "silk/float/scale_vector_FLP.c",
    "silk/float/energy_FLP.c",
];

const X86_RTCD_SOURCES: &[&str] = &["celt/x86/x86cpu.c", "celt/x86/x86_celt_map.c"];
const X86_SSE_SOURCES: &[&str] = &["celt/x86/pitch_sse.c"];
const X86_SSE2_SOURCES: &[&str] = &["celt/x86/pitch_sse2.c", "celt/x86/vq_sse2.c"];
const X86_SSE41_SOURCES: &[&str] = &["celt/x86/celt_lpc_sse4_1.c", "celt/x86/pitch_sse4_1.c"];
const X86_AVX2_SOURCES: &[&str] = &["celt/x86/pitch_avx.c"];

fn base_build(root: &std::path::Path, target_arch: &str, is_msvc: bool) -> cc::Build {
    let mut build = cc::Build::new();
    build
        .include(root.join("include"))
        .include(root.join("celt"))
        .include(root.join("silk"))
        .include(root.join("silk/float"))
        .include(root.join("src"))
        .define("OPUS_BUILD", None)
        .define("USE_ALLOCA", None)
        .define("PACKAGE_VERSION", "\"1.5.2\"")
        .define("FLOATING_POINT", None)
        .warnings(false)
        .opt_level(3);

    if is_msvc {
        build.define("_CRT_SECURE_NO_WARNINGS", None);
        build.define("inline", "__inline");
        build.flag_if_supported("/clang:-O3");
        build.flag_if_supported("/clang:-fno-math-errno");
    } else {
        build.flag("-std=gnu99");
        build.flag("-fno-math-errno");
        build.define("HAVE_LRINTF", None);
        build.define("HAVE_LRINT", None);
    }

    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_avx2 = target_features.split(',').any(|f| f == "avx2");

    if target_arch == "x86_64" {
        build.define("OPUS_HAVE_RTCD", None);
        build.define("OPUS_X86_MAY_HAVE_SSE", None);
        build.define("OPUS_X86_MAY_HAVE_SSE2", None);
        build.define("OPUS_X86_MAY_HAVE_SSE4_1", None);
        build.define("OPUS_X86_MAY_HAVE_AVX2", None);
        // x86_64 baseline guarantees SSE and SSE2.
        build.define("OPUS_X86_PRESUME_SSE", None);
        build.define("OPUS_X86_PRESUME_SSE2", None);
        if has_avx2 {
            build.define("OPUS_X86_PRESUME_SSE4_1", None);
            build.define("OPUS_X86_PRESUME_AVX2", None);
            if is_msvc {
                build.flag("/arch:AVX2");
            } else {
                build.flag("-mavx2");
                build.flag("-mfma");
            }
        }
        if !is_msvc {
            build.define("CPU_INFO_BY_C", None);
        }
    }

    build
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest_dir.join("vendor/opus");
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_msvc = target_env == "msvc";

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=vendor/opus");

    let mut core = base_build(&root, &target_arch, is_msvc);
    for rel in CORE_SOURCES {
        core.file(root.join(rel));
    }
    if target_arch == "x86_64" {
        for rel in X86_RTCD_SOURCES {
            core.file(root.join(rel));
        }
        for rel in X86_SSE_SOURCES {
            core.file(root.join(rel));
        }
        for rel in X86_SSE2_SOURCES {
            core.file(root.join(rel));
        }
    }
    core.compile("victory_opus");

    if target_arch == "x86_64" {
        let mut sse41 = base_build(&root, &target_arch, is_msvc);
        for rel in X86_SSE41_SOURCES {
            sse41.file(root.join(rel));
        }
        if is_msvc {
            sse41.flag_if_supported("/clang:-msse4.1");
        } else {
            sse41.flag("-msse4.1");
        }
        sse41.compile("victory_opus_sse41");

        let mut avx2 = base_build(&root, &target_arch, is_msvc);
        for rel in X86_AVX2_SOURCES {
            avx2.file(root.join(rel));
        }
        if is_msvc {
            avx2.flag("/arch:AVX2");
        } else {
            avx2.flag("-mavx2");
            avx2.flag("-mfma");
        }
        avx2.compile("victory_opus_avx2");
    }
}
