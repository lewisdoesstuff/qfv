//! [`HostShader`] as bytes: the shader cache's entries (`victory-gpu`'s
//! `shader_cache`) and what the translator DLL hands back ([`crate::TRANSLATE`]).
//! A field added to [`HostShader`] must be added to [`encode`] and
//! [`decode`] too; entries of older encodings are ignored anyway (the cache
//! keys on [`MAGIC`]).

use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

/// The first bytes of every encoded shader (part of the shader cache's key).
pub const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
pub fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // Last, and only when there are any: entries without them read as before.
    // Two trailers in a fixed order: the first is written (empty) whenever
    // the second is, so a reader can tell them apart.
    if !s.record_srvs.is_empty() || !s.half_views.is_empty() {
        word(&mut out, s.record_srvs.len() as u32);
        out.extend(&s.record_srvs);
    }
    if !s.half_views.is_empty() {
        word(&mut out, s.half_views.len() as u32);
        for &(slot, dword) in &s.half_views {
            word(&mut out, u32::from(slot));
            word(&mut out, dword);
        }
    }
    out
}

/// The shader [`encode`] wrote; `None` for anything else (a damaged or
/// truncated entry, another encoding).
pub fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let record_srvs = if r.0.is_empty() {
        Vec::new()
    } else {
        r.list()?
    };
    // Optional trailer (`VICTORY_HALVES_AS_BITS`): absent when empty, so
    // entries made without it keep their bytes.
    let mut half_views = Vec::new();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        for _ in 0..n.min(4096) {
            half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
        }
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        record_srvs,
        half_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        }
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    #[test]
    fn table_buffers_read_by_record_round_trip() {
        let mut s = shader();
        s.record_srvs = vec![0, 2];
        let bytes = encode(&s);
        assert_eq!(decode(&bytes), Some(s));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
    }

    /// Half views (`VICTORY_HALVES_AS_BITS`) ride in a trailer after the
    /// record list's, which is then written even when empty (one word):
    /// entries with neither keep the pinned bytes.
    #[test]
    fn half_views_round_trip_in_their_trailer() {
        let mut halved = shader();
        halved.half_views = vec![(0, 8), (4, 0)];
        let bytes = encode(&halved);
        assert_eq!(bytes.len(), encode(&shader()).len() + 4 * 6);
        assert_eq!(decode(&bytes), Some(halved.clone()));
        assert_eq!(decode(&bytes[..bytes.len() - 4]), None);
        // Both trailers.
        halved.record_srvs = vec![0, 2];
        let bytes = encode(&halved);
        assert_eq!(decode(&bytes), Some(halved));
        assert_eq!(decode(&bytes[..bytes.len() - 4]), None);
    }

    /// The bytes are the shader cache's entries, which existing caches
    /// hold: the code moved here from `victory-gpu`'s `shader_cache`
    /// unchanged (hot-reload port), and this pins its output from then on.
    /// A deliberate change of the encoding changes [`MAGIC`] too.
    #[test]
    fn the_encoding_is_unchanged() {
        assert_eq!(blake3::hash(&encode(&shader())).to_hex().as_str(), PINNED);
    }

    const PINNED: &str = "565eb473222b6262b7119765bb0f86423060dbaa151466d23b15c4f6b2880eff";
}
