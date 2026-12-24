//! Where the title's code is patched, and what is put there.

use super::*;

/// A function replaced whole: its name, image offset, the bytes its entry
/// must hold, and the replacement's address.
pub struct ReplaceSite {
    pub name: &'static str,
    pub rva: usize,
    pub entry: &'static [u8],
    pub hook: usize,
}

/// A direct call retargeted: its name, image offset, five bytes, the hook.
pub struct CallSite {
    pub name: &'static str,
    pub rva: usize,
    pub bytes: [u8; 5],
    pub hook: usize,
}

/// The sites to patch for the build of hash `blake3_hex` (LARP's
/// `install`, whose patching is victory-loader's `mips_tex_hooks::install`:
/// every entry compared before the first is written, all or none). None:
/// no table for the build.
pub fn sites(blake3_hex: &str) -> Option<(Vec<ReplaceSite>, Vec<CallSite>)> {
    let m = game::mips(blake3_hex)?;
    let mut replacements: Vec<(&'static str, &'static Function, usize)> = vec![
        (
            "tex_mip_residency_update_q",
            &m.residency_update,
            residency_update as *const () as usize,
        ),
        (
            "tex_mip_release_levels_q",
            &m.release_levels,
            release_levels as *const () as usize,
        ),
        (
            "tex_mip_release_ready_q",
            &m.release_ready,
            release_ready as *const () as usize,
        ),
        (
            "tex_mip_drop_ready_q",
            &m.drop_ready,
            drop_ready as *const () as usize,
        ),
        (
            "tex_mip_swap_in_levels",
            &m.swap_in,
            swap_in as *const () as usize,
        ),
        (
            "tex_mip_slot_free_memory_q",
            &m.slot_free_memory,
            slot_free_memory as *const () as usize,
        ),
        (
            "tex_get_gpu_address",
            &m.gpu_address,
            gpu_address as *const () as usize,
        ),
        (
            "desc_write_texture_srv",
            &m.write_view,
            write_view as *const () as usize,
        ),
        (
            "desc_rewrite_texture_srv_mip_range",
            &m.rewrite_view,
            rewrite_view as *const () as usize,
        ),
        (
            "tex_hashed_texture_readback_once_q",
            &m.readback_once,
            readback_once as *const () as usize,
        ),
        (
            "tex_init_loaded_q",
            &m.init_loaded,
            init_loaded as *const () as usize,
        ),
        ("tex_release", &m.release, release as *const () as usize),
        (
            "tex_bc_readback_sync_level0_q",
            &m.bc_level0,
            bc_level0 as *const () as usize,
        ),
        (
            "tex_wind_entry_level_readbacks_create_q",
            &m.wind_levels,
            wind_levels as *const () as usize,
        ),
        (
            "tex_rows_u32_read_from_memory_q",
            &m.rows_from_memory,
            rows_from_memory as *const () as usize,
        ),
    ];
    for ((name, hook), f) in FILLS.iter().zip(&m.fills) {
        replacements.push((*name, &f.function, *hook as *const () as usize));
    }
    let replaces = replacements
        .into_iter()
        .map(|(name, f, hook)| ReplaceSite {
            name,
            rva: f.rva,
            entry: f.entry,
            hook,
        })
        .collect();
    let calls = vec![
        CallSite {
            name: "tex_cpu_address_of_q",
            rva: m.ramp_address.rva,
            bytes: m.ramp_address.bytes,
            hook: ramp_address as *const () as usize,
        },
        CallSite {
            name: "tex_xg_layout_create_q",
            rva: m.ramp_layout.rva,
            bytes: m.ramp_layout.bytes,
            hook: ramp_layout as *const () as usize,
        },
    ];
    Some((replaces, calls))
}

/// Every site of [`sites()`] was patched in the image at `base`, before any
/// title code ran: the replacements find their table, and the layer's
/// worker starts.
pub fn installed(blake3_hex: &str, base: usize, tls_index: u32) {
    let Some(m) = game::mips(blake3_hex) else {
        return;
    };
    let _ = AT.set(At { m, base, tls_index });
    layer::start();
    layer::set_installed();
}
