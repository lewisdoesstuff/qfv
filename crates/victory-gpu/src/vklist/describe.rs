//! Diagnostic switches that name programs and say what their calls bind.

use super::*;

/// Texture ids in `VICTORY_VK_READERS_OF` (comma separated): every program
/// that names one in a table SRV or UAV is logged once (main 12-04: which
/// pass turns the skin black after the SSS prefilter).
pub(super) fn readers_of() -> &'static [u64] {
    static R: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        std::env::var("VICTORY_VK_READERS_OF")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

/// `VICTORY_VK_DESCRIBE_PROGRAMS=name,...` (main 12-04: GatherCopy takes
/// 32 ms a call on vk): the first 4 calls of each named program log every
/// resource the program uses: root views with their home class, table
/// views as recorded (texture id and size where one).
pub(super) fn describe_programs() -> &'static [String] {
    static P: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        std::env::var("VICTORY_VK_DESCRIBE_PROGRAMS")
            .map(|v| {
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    })
}

pub(super) fn describe_call(roots: &[Root], shader: &Shader, call: &str) {
    use std::fmt::Write;
    let Some(name) = shader.program_name() else {
        return;
    };
    if !describe_programs()
        .iter()
        .any(|w| name.contains(w.as_str()))
    {
        return;
    }
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, u32>>> =
        std::sync::OnceLock::new();
    {
        let mut m = SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let n = m.entry(name.clone()).or_default();
        *n += 1;
        if *n > 4 {
            return;
        }
    }
    let Some(t) = shader.translated() else { return };
    let mut out = roots_text(roots);
    for u in &t.used {
        let _ = write!(
            out,
            "
    use {:?} {:?} slot {} off {} reg {}",
            u.kind,
            u.root,
            u.slot,
            u.table_offset_dwords * 4,
            u.lower_bound
        );
        if u.root == RootType::Table
            && let Some(Root::Table(table)) = roots.get(usize::from(u.slot))
        {
            let at = table + u64::from(u.table_offset_dwords) * 4;
            let view = crate::descriptor::view(at);
            if let Some(tex) = view.as_ref().and_then(crate::vkdesc::texture_of) {
                let e = flip::extent_of(&tex);
                let _ = write!(
                    out,
                    " tex id {} {}x{} fmt {}",
                    tex.id(),
                    e.width,
                    e.height,
                    tex.texture().format.as_raw()
                );
            }
            let v = view
                .as_ref()
                .map(|v| format!("{v:?}").chars().take(220).collect::<String>());
            let _ = write!(out, " view {v:?}");
        }
    }
    tracing::info!(call, name, shader = %shader.hash, "vk: a described program's resources{out}");
}

pub(super) fn note_readers(roots: &[Root], shader: &Shader, call: &str) {
    let Some(t) = shader.translated() else {
        return;
    };
    static SEEN: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<(String, u64, u32)>>,
    > = std::sync::OnceLock::new();
    for u in t.used.iter().filter(|u| {
        matches!(
            u.kind,
            victory_shader::ResourceType::Srv | victory_shader::ResourceType::Uav
        ) && u.root == RootType::Table
    }) {
        let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
            continue;
        };
        let at = table + u64::from(u.table_offset_dwords) * 4;
        let Some(tex) = crate::descriptor::view(at)
            .as_ref()
            .and_then(crate::vkdesc::texture_of)
        else {
            continue;
        };
        let id = tex.id();
        if !readers_of().contains(&id) {
            continue;
        }
        let name = shader.program_name().unwrap_or_default();
        let fresh = SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((shader.hash.to_string(), id, u.table_offset_dwords));
        if fresh {
            tracing::info!(
                call,
                shader = %shader.hash,
                name,
                stage = ?shader.stage,
                kind = ?u.kind,
                slot = u.slot,
                offset_bytes = u.table_offset_dwords * 4,
                id,
                "vk: a reader of a watched texture"
            );
        }
    }
}

pub(super) fn note_uav_targets(roots: &[Root], shader: &Shader) {
    let Some(t) = shader.translated() else {
        return;
    };
    static NAMES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, String>>> =
        std::sync::OnceLock::new();
    let label = NAMES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(shader.hash.to_string())
        .or_insert_with(|| match shader.program_name() {
            Some(n) => format!("{}/{n}", shader.hash),
            None => shader.hash.to_string(),
        })
        .clone();
    let shader_hash = label.as_str();
    // Main 12-04, run 1271: TemporalResolve takes its early-out (radiance
    // 0) on vk; it reads a depth-like input and a 1/16 tile mask first.
    // For programs named in VICTORY_VK_CAPTURE_PROGRAMS, table SRVs are
    // logged (once per program and entry) and read back like UAV targets.
    if flip::capture_programs()
        .iter()
        .any(|w| shader_hash.contains(w.as_str()))
    {
        say_constants(roots, t, shader_hash);
        static SEEN: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashSet<(String, u8, u32, u32)>>,
        > = std::sync::OnceLock::new();
        for u in t.used.iter().filter(|u| {
            matches!(
                u.kind,
                victory_shader::ResourceType::Srv | victory_shader::ResourceType::Uav
            ) && u.root == RootType::Table
        }) {
            let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                continue;
            };
            let at = table + u64::from(u.table_offset_dwords) * 4;
            let view = crate::descriptor::view(at);
            let tex = view.as_ref().and_then(crate::vkdesc::texture_of);
            let (id, format, w, h) = tex.as_ref().map_or((0, 0, 0, 0), |t| {
                let e = flip::extent_of(t);
                (t.id(), t.texture().format.as_raw(), e.width, e.height)
            });
            let fresh = SEEN
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((
                    shader_hash.to_string(),
                    u.slot,
                    u.table_offset_dwords,
                    id as u32,
                ));
            if fresh {
                tracing::info!(
                    shader = shader_hash,
                    kind = ?u.kind,
                    slot = u.slot,
                    user_data = u.user_data,
                    offset_bytes = u.table_offset_dwords * 4,
                    lower_bound = u.lower_bound,
                    id,
                    vk_format = format,
                    width = w,
                    height = h,
                    view = ?view.as_ref().map(|v| format!("{v:?}").chars().take(160).collect::<String>()),
                    "vk: a named program's SRV or UAV"
                );
            }
            // SRVs are read back too with VICTORY_VK_CAPTURE_SRVS=1.
            static SRVS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if u.kind == victory_shader::ResourceType::Srv
                && *SRVS.get_or_init(|| {
                    std::env::var("VICTORY_VK_CAPTURE_SRVS").is_ok_and(|v| v == "1")
                })
                && let Some(t) = tex
            {
                flip::note_uav(Some(t.id()), shader_hash, "");
            }
        }
    }
    for u in t
        .used
        .iter()
        .filter(|u| u.kind == victory_shader::ResourceType::Uav && u.root == RootType::Table)
    {
        let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
            flip::note_uav(None, shader_hash, "no table");
            continue;
        };
        let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
        match view {
            None => flip::note_uav(None, shader_hash, "no record"),
            Some(v @ crate::descriptor::View::Unordered(..))
            | Some(v @ crate::descriptor::View::Placed(true, ..)) => {
                match crate::vkdesc::plan(&v, |r| {
                    crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
                }) {
                    crate::vkdesc::Plan::Texture { .. } => match crate::vkdesc::texture_of(&v) {
                        Some(tex) => flip::note_uav(Some(tex.id()), shader_hash, ""),
                        None => flip::note_uav(None, shader_hash, "texture not made"),
                    },
                    crate::vkdesc::Plan::Null(_) => flip::note_uav(None, shader_hash, "null"),
                    _ => {}
                }
            }
            Some(_) => flip::note_uav(None, shader_hash, "not a UAV record"),
        }
    }
}

/// Main 12-12 (the DLSS brightness flash: the depth-weighted histogram is
/// empty on some frames): for a program named in
/// `VICTORY_VK_CAPTURE_PROGRAMS`, each call's constant buffers as the title
/// left them when it recorded the call, in hex dwords (the first 96), with
/// the frame. Read with `ReadProcessMemory`, so a bad address logs a miss.
/// At most 40000 lines.
fn say_constants(roots: &[Root], t: &crate::pipeline::Translated, label: &str) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static LINES: AtomicU32 = AtomicU32::new(0);
    let frame = crate::frame::current();
    for u in t
        .used
        .iter()
        .filter(|u| u.kind == victory_shader::ResourceType::Cbv)
    {
        let (address, size) = match (u.root, roots.get(usize::from(u.slot))) {
            (RootType::Table, Some(Root::Table(table))) => {
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(crate::descriptor::View::Constant(a, s)) => (a, s),
                    other => {
                        tracing::info!(frame, shader = label, slot = u.slot, view = ?other.map(|v| format!("{v:?}").chars().take(80).collect::<String>()), "vk: a named program's CBV: not a constant view");
                        continue;
                    }
                }
            }
            (_, Some(Root::View(a))) => (*a, 0),
            _ => continue,
        };
        if LINES.fetch_add(1, Relaxed) >= 40_000 {
            return;
        }
        let want = if size == 0 {
            384
        } else {
            (size as usize).min(384)
        };
        let mut buf = vec![0u8; want];
        let mut got = 0usize;
        // SAFETY: a read of our own process into a local buffer; a bad
        // address fails the call.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as usize as *const std::ffi::c_void,
                buf.as_mut_ptr().cast(),
                buf.len(),
                &mut got,
            ) != 0
        };
        let mut words = String::new();
        for c in buf[..if ok { got } else { 0 }].chunks_exact(4) {
            let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let _ = std::fmt::Write::write_fmt(&mut words, format_args!(" {w:08x}"));
        }
        tracing::info!(
            frame,
            shader = label,
            slot = u.slot,
            root = ?u.root,
            offset_bytes = u.table_offset_dwords * 4,
            register = u.lower_bound,
            address = format_args!("{address:#x}"),
            size,
            read = ok,
            "vk: a named program's CBV:{words}"
        );
    }
}

/// `VICTORY_VK_KIND_CHECK=1` (main 12-03, runs 1226-1233: device faults
/// at low addresses no binding held, ~a quarter of our images' addresses:
/// a descriptor read as another kind, r1u): see [`kind_check`].
pub(super) fn kind_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KIND_CHECK").as_deref() == Ok("1"))
}

/// For each table entry a dispatch's program reads: the console reads a
/// 4-dword descriptor as a buffer and an 8-dword one as an image; whether
/// the record there plans the other (a texture read as a buffer, or a
/// buffer read as an image). Each (program, entry, what) logged once, the
/// first 256.
pub(super) fn kind_check(roots: &[Root], shader: &Shader) {
    use crate::vkdesc::Plan;
    let Some(t) = shader.translated() else {
        return;
    };
    static SEEN: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<(String, u32, u8, &'static str)>>,
    > = std::sync::OnceLock::new();
    for u in t.used.iter().filter(|u| {
        u.root == RootType::Table
            && matches!(
                u.kind,
                victory_shader::ResourceType::Uav | victory_shader::ResourceType::Srv
            )
    }) {
        let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
            continue;
        };
        let Some(v) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
            continue;
        };
        let plan = crate::vkdesc::plan(&v, |r| {
            crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
        });
        let what = match (u.dwords, &plan) {
            (4, Plan::Texture { .. }) => "texture read as a buffer",
            (8, Plan::Buffer { .. }) => "buffer read as an image",
            (8, Plan::Cbv { .. }) => "constants read as an image",
            _ => continue,
        };
        let key = (shader.hash.to_string(), u.table_offset_dwords, u.slot, what);
        let mut seen = SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 256 || !seen.insert(key) {
            continue;
        }
        drop(seen);
        tracing::warn!(
            shader = %shader.hash,
            program = shader.program_name().unwrap_or_default(),
            root = u.slot,
            offset_dwords = u.table_offset_dwords,
            kind = ?u.kind,
            dwords = u.dwords,
            view = ?v,
            what,
            "vk: a table entry read as another kind than its record"
        );
    }
}
