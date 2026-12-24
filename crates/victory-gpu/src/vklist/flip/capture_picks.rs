//! Which textures a capture takes besides the presented one: those named by
//! id, those named programs write, the most written UAVs.

use super::*;

/// `VICTORY_VK_UAV_TARGETS=1`: see `vklist::note_uav_targets`.
pub(crate) fn uav_targets_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_UAV_TARGETS").as_deref() == Ok("1"))
}

/// Per texture id: (dispatches naming it as a UAV, last frame, a shader).
/// Per (shader, why): UAV entries that resolved to no texture.
#[derive(Default)]
pub(super) struct Uavs {
    pub(super) by_id: std::collections::HashMap<u64, (u64, u64, String)>,
    missed: std::collections::HashMap<(String, &'static str), u64>,
}
pub(super) static UAVS: Mutex<Option<Uavs>> = Mutex::new(None);

pub(crate) fn note_uav(id: Option<u64>, shader: &str, why: &'static str) {
    let frame = crate::frame::current();
    let mut g = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    let u = g.get_or_insert_with(Default::default);
    match id {
        Some(id) => {
            let e = u.by_id.entry(id).or_insert((0, 0, shader.to_string()));
            e.0 += 1;
            e.1 = frame;
            // Every writer (a few), for the DLSS probe's exposure search.
            if !e.2.split('|').any(|s| s == shader) && e.2.len() < 400 {
                e.2.push('|');
                e.2.push_str(shader);
            }
        }
        None => *u.missed.entry((shader.to_string(), why)).or_insert(0) += 1,
    }
}

/// `VICTORY_VK_CAPTURE_PROGRAMS=a,b,..` (main 12-03, run 1226: the sky
/// LUTs are too small to be among the most-written): UAV targets of
/// programs whose name holds one of these are read back too.
pub(crate) fn capture_programs() -> &'static [String] {
    static P: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        std::env::var("VICTORY_VK_CAPTURE_PROGRAMS")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// The UAV-written textures of this frame (most dispatches first), logged,
/// and the misses so far: (those of [`capture_programs`], the rest).
pub(super) fn uav_picks(frame: u64) -> (Vec<u64>, Vec<u64>) {
    tracing::info!(
        frame,
        reads = crate::vkdesc::ALIAS_READS.load(Relaxed),
        "vk: R9G9B9E5 placed views read the written texture"
    );
    let g = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(u) = g.as_ref() else {
        return (Vec::new(), Vec::new());
    };
    let mut v: Vec<(u64, u64, String)> = u
        .by_id
        .iter()
        .filter(|(_, e)| e.1 + 1 >= frame)
        .map(|(id, e)| (*id, e.0, e.2.clone()))
        .collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    let mut m: Vec<((String, &'static str), u64)> =
        u.missed.iter().map(|(k, n)| (k.clone(), *n)).collect();
    drop(g);
    for (id, n, shader) in &v {
        let (format, w, h) = crate::vk_tex::global()
            .by_id(victory_mem::TextureId(*id as u32))
            .map_or((0, 0, 0), |t| {
                let e = extent_of(&t);
                (t.texture().format.as_raw(), e.width, e.height)
            });
        tracing::info!(frame, id, dispatches = n, shader = %shader, vk_format = format, width = w, height = h, "vk: a texture this frame wrote as a UAV");
    }
    m.sort_by_key(|e| std::cmp::Reverse(e.1));
    for ((shader, why), n) in m.iter().take(40) {
        tracing::info!(frame, shader = %shader, why, entries = n, "vk: a UAV table entry that named no texture");
    }
    let wanted = capture_programs();
    let (named, rest): (Vec<_>, Vec<_>) = v
        .into_iter()
        .partition(|e| wanted.iter().any(|w| e.2.contains(w.as_str())));
    (
        named.into_iter().map(|e| e.0).collect(),
        rest.into_iter().map(|e| e.0).collect(),
    )
}
