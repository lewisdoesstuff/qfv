//! `VICTORY_VK_MESH_YZ_AUDIT=1` (off by default): a one-run proof of which
//! mesh programs the title ever runs with indirect records `X > 0` and
//! `Y == 0` or `Z == 0` (the console ignores Y and Z; Vulkan runs X·Y·Z
//! groups, so such a record read in place runs nothing).
//!
//! Wave 38 (3b04e00da, `VICTORY_VK_MESH_DIRECT`) clamps only the pipelines
//! with an `ST_DS_…` stage (Y = Z = 1) and sends every other indirect mesh
//! call direct. With the audit on, **every** indirect `DispatchMesh` goes
//! through the clamp ([`super::values`]), tagged with its pipeline's shaders.
//! The clamp program counts such records into the call's slot of a
//! host-visible audit buffer (victory-vk `list::indirect`, module notes), the
//! arena reads the slots once the list has run, and [`on_hit`] logs each
//! pipeline once: its shaders, their names, whether it has an `ST_DS_…`
//! stage, and the first such record. The clamp makes Y = Z = 1 either way, so
//! the audit run's picture is that of the clamped path (295ac0f99).
//!
//! Off: no tag, no slot, no write by the clamp and no read back.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use victory_vk::list::indirect::{self, MeshYzHit};

use crate::pipeline::Shader;

/// `VICTORY_VK_MESH_YZ_AUDIT` (off unless set and not `0`).
#[inline]
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_MESH_YZ_AUDIT")
}

/// What a tag stands for: the pipeline's shaders as `stage:hash`, their
/// program names, and whether one is an `ST_DS_…` program.
struct Info {
    shaders: String,
    names: String,
    st_ds: bool,
    /// Calls with a hit so far (logged at the first, then at each power of 2).
    hits: u64,
    records: u64,
}

static TAGS: Mutex<Option<HashMap<u64, Info>>> = Mutex::new(None);

/// The tag of an indirect mesh call of a pipeline with `shaders` (the same
/// shaders, the same tag), registered for [`on_hit`]; the sink is set at
/// the first.
pub(crate) fn tag(shaders: &[Arc<Shader>]) -> u64 {
    let tag = tag_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())));
    let mut g = TAGS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(|| {
        indirect::set_mesh_yz_sink(on_hit);
        HashMap::new()
    });
    map.entry(tag).or_insert_with(|| Info {
        shaders: shaders
            .iter()
            .map(|s| format!("{}:{}", s.stage, s.hash))
            .collect::<Vec<_>>()
            .join(" "),
        names: shaders
            .iter()
            .filter_map(|s| program_name(&s.container))
            .collect::<Vec<_>>()
            .join(" "),
        st_ds: shaders.iter().any(|s| s.is_st_ds()),
        hits: 0,
        records: 0,
    });
    tag
}

/// A pipeline's tag from its `(stage, hash)`es, in order.
fn tag_of<'a>(stages: impl Iterator<Item = (&'a str, &'a str)>) -> u64 {
    let mut h = DefaultHasher::new();
    for (stage, hash) in stages {
        stage.hash(&mut h);
        hash.hash(&mut h);
    }
    h.finish()
}

/// The first program name in a shader container: an identifier of at least
/// 8 bytes starting `ST_DS_`, `MS_`, `AS_`, `CS_`, `PS_` or `VS_` (unlike
/// `Shader::program_name`, mesh and amplification names count).
fn program_name(c: &[u8]) -> Option<String> {
    const STARTS: [&[u8]; 6] = [b"ST_DS_", b"MS_", b"AS_", b"CS_", b"PS_", b"VS_"];
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    (0..c.len()).find_map(|i| {
        if i > 0 && ident(c[i - 1]) {
            return None;
        }
        STARTS.iter().find(|p| c[i..].starts_with(p))?;
        let n = c[i..]
            .iter()
            .position(|&b| !ident(b))
            .unwrap_or(c.len() - i);
        (n >= 8).then(|| String::from_utf8_lossy(&c[i..i + n]).into_owned())
    })
}

/// The sink (victory-vk calls it once a list with a hit has run): logged at
/// a pipeline's first hit and at each power of 2 of its hits.
fn on_hit(hit: MeshYzHit) {
    let mut g = TAGS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(info) = g.as_mut().and_then(|m| m.get_mut(&hit.tag)) else {
        tracing::warn!(?hit, "vk mesh_yz_audit: a hit of an unknown pipeline");
        return;
    };
    info.hits += 1;
    info.records += u64::from(hit.records);
    if info.hits.is_power_of_two() {
        tracing::warn!(
            shaders = %info.shaders,
            names = %info.names,
            is_st_ds = info.st_ds,
            calls = info.hits,
            records = info.records,
            x = hit.x,
            orig_y = hit.y,
            orig_z = hit.z,
            audited = indirect::AUDITED.load(Relaxed),
            audit_full = indirect::AUDIT_FULL.load(Relaxed),
            "vk mesh_yz_audit: DispatchMesh had X>0 with Y==0 or Z==0 \
             (VICTORY_VK_MESH_YZ_AUDIT; first call and each power of 2)"
        );
    }
}

/// `(audited calls, calls with a hit, pipelines with a hit, of them ST_DS)`.
pub(crate) fn totals() -> (u64, u64, usize, usize) {
    let g = TAGS.lock().unwrap_or_else(|e| e.into_inner());
    let (with, st_ds) = g.as_ref().map_or((0, 0), |m| {
        let hit: Vec<&Info> = m.values().filter(|i| i.hits > 0).collect();
        (hit.len(), hit.iter().filter(|i| i.st_ds).count())
    });
    (
        indirect::AUDITED.load(Relaxed),
        indirect::AUDIT_HITS.load(Relaxed),
        with,
        st_ds,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_mesh_audit_names_include_mesh_and_st_ds_programs() {
        assert_eq!(
            program_name(b"\0\0MS_TerrainChunk_main\0PS_Other_thing\0").as_deref(),
            Some("MS_TerrainChunk_main")
        );
        assert_eq!(
            program_name(b"xx ST_DS_TerrainTransform_9\0").as_deref(),
            Some("ST_DS_TerrainTransform_9")
        );
        assert_eq!(
            program_name(b"XMS_TerrainChunk\0PS_Shade_it").as_deref(),
            Some("PS_Shade_it"),
            "a prefix inside an identifier is no name"
        );
        assert_eq!(program_name(b"MS_short\0").as_deref(), Some("MS_short"));
        assert_eq!(program_name(b"MS_tiny\0"), None, "under 8 bytes");
        assert_eq!(program_name(b""), None);
    }

    #[test]
    fn vk_cpu_mesh_audit_tags_follow_the_shaders() {
        let a = tag_of([("ms", "b9ed861b00000000"), ("ps", "1111")].into_iter());
        let b = tag_of([("ms", "b9ed861b00000000"), ("ps", "1111")].into_iter());
        let c = tag_of([("ms", "b9ed861b00000000"), ("ps", "2222")].into_iter());
        let d = tag_of([("ps", "1111"), ("ms", "b9ed861b00000000")].into_iter());
        assert_eq!(a, b, "the same shaders, the same tag");
        assert_ne!(a, c);
        assert_ne!(a, d, "by stage order");
    }

    #[test]
    fn vk_cpu_mesh_audit_is_off_by_default() {
        if std::env::var_os("VICTORY_VK_MESH_YZ_AUDIT").is_none()
            && std::env::var_os("VICTORY_AB").is_none()
        {
            assert!(!on());
        }
    }
}
