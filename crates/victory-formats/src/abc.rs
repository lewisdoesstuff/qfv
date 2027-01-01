//! Minimal ActionScript 3 ABC (v46.16) parser, encoder, and `SpriteAsset`
//! live-visibility sync patcher for Scaleform GFx `DoABC2` tags.
//!
//! Used by [`crate::gfx`] to inject a lightweight `_larpSync` handler into
//! `mx.core:SpriteAsset` (the base class of every `Main_Button_*` icon sprite
//! in `input_icons.gfx`), switching which of the 3 embedded variant child
//! sprites (`Xbox`, `PlayStation`, `Keys`) is visible on the fly via
//! `scaleform.gfx.Extensions.getEdgeAAMode(null)`.
//!
//! The ActionScript patcher and the three-variant combine are ported from "mythical - larp"
//! (radicle rad:z2tadPKSM3uTodtWFW6Fxwco7aksS, commit 2951139, GPL-3.0-or-later).

const ABC_MINOR: u16 = 16;
const ABC_MAJOR: u16 = 46;

const NS_PACKAGE: u8 = 0x16;

const MN_QNAME: u8 = 0x07;
const MN_QNAME_A: u8 = 0x0D;
const MN_RTQNAME: u8 = 0x0F;
const MN_RTQNAME_A: u8 = 0x10;
const MN_RTQNAME_L: u8 = 0x11;
const MN_RTQNAME_LA: u8 = 0x12;
const MN_MULTINAME: u8 = 0x09;
const MN_MULTINAME_A: u8 = 0x0E;
const MN_MULTINAME_L: u8 = 0x1B;
const MN_MULTINAME_LA: u8 = 0x1C;
const MN_TYPE_NAME: u8 = 0x1D;

const METHOD_HAS_OPTIONAL: u8 = 0x08;
const METHOD_HAS_PARAM_NAMES: u8 = 0x80;

const CLASS_PROTECTED_NS: u8 = 0x08;

const TRAIT_SLOT: u8 = 0;
const TRAIT_METHOD: u8 = 1;
const TRAIT_GETTER: u8 = 2;
const TRAIT_SETTER: u8 = 3;
const TRAIT_CLASS: u8 = 4;
const TRAIT_FUNCTION: u8 = 5;
const TRAIT_CONST: u8 = 6;
const TRAIT_ATTR_METADATA: u8 = 0x40;

// AVM2 opcodes used by the injected `_larpSync` and `SpriteAsset` constructor.
const OP_IFEQ: u8 = 0x13;
const OP_IFNE: u8 = 0x14;
const OP_PUSHNULL: u8 = 0x20;
const OP_PUSHBYTE: u8 = 0x24;
const OP_PUSHTRUE: u8 = 0x26;
const OP_PUSHFALSE: u8 = 0x27;
const OP_PUSHSTRING: u8 = 0x2C;
const OP_PUSHSCOPE: u8 = 0x30;
const OP_CALLPROPERTY: u8 = 0x46;
const OP_RETURNVOID: u8 = 0x47;
const OP_CONSTRUCTSUPER: u8 = 0x49;
const OP_CALLPROPVOID: u8 = 0x4F;
const OP_GETLEX: u8 = 0x60;
const OP_SETPROPERTY: u8 = 0x61;
const OP_GETPROPERTY: u8 = 0x66;
const OP_CONVERT_I: u8 = 0x73;
const OP_EQUALS: u8 = 0xAB;
const OP_ADD_I: u8 = 0xC5;
const OP_GETLOCAL_0: u8 = 0xD0;
const OP_GETLOCAL_2: u8 = 0xD2;
const OP_GETLOCAL_3: u8 = 0xD3;
const OP_SETLOCAL_2: u8 = 0xD6;
const OP_SETLOCAL_3: u8 = 0xD7;

/// Instance name assigned to child 0 (Xbox variant) of every combined icon sprite.
pub const VARIANT_MARKER_NAME: &str = "_lx";

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn u8(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn u16(&mut self) -> Option<u16> {
        let chunk: [u8; 2] = *self.bytes.get(self.pos..)?.first_chunk()?;
        self.pos += 2;
        Some(u16::from_le_bytes(chunk))
    }

    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    /// Reads an unsigned variable-length 30/32-bit integer (`u30`/`u32`).
    fn u30(&mut self) -> Option<u32> {
        let mut res = 0u32;
        for shift in (0..35).step_by(7) {
            let b = self.u8()?;
            res |= u32::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return Some(res);
            }
        }
        None
    }

    /// Reads raw bytes of one `s32`/`u32` varint verbatim (for lossless round-trip).
    fn raw_varint(&mut self) -> Option<Vec<u8>> {
        let start = self.pos;
        for _ in 0..5 {
            let b = self.u8()?;
            if b & 0x80 == 0 {
                return Some(self.bytes[start..self.pos].to_vec());
            }
        }
        None
    }
}

fn write_u30(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn write_s24_at(code: &mut [u8], pos: usize, offset: i32) {
    let raw = offset.cast_unsigned();
    code[pos] = (raw & 0xFF) as u8;
    code[pos + 1] = ((raw >> 8) & 0xFF) as u8;
    code[pos + 2] = ((raw >> 16) & 0xFF) as u8;
}

#[derive(Clone, Debug)]
struct Namespace {
    kind: u8,
    name: u32,
}

#[derive(Clone, Debug)]
enum Multiname {
    QName {
        kind: u8,
        ns: u32,
        name: u32,
    },
    RTQName {
        kind: u8,
        name: u32,
    },
    RTQNameL {
        kind: u8,
    },
    #[allow(clippy::enum_variant_names)]
    Multiname {
        kind: u8,
        name: u32,
        ns_set: u32,
    },
    MultinameL {
        kind: u8,
        ns_set: u32,
    },
    TypeName {
        base: u32,
        params: Vec<u32>,
    },
}

#[derive(Clone, Debug)]
struct MethodInfo {
    return_type: u32,
    param_types: Vec<u32>,
    name: u32,
    flags: u8,
    options: Vec<(u32, u8)>,
    param_names: Vec<u32>,
}

#[derive(Clone, Debug)]
struct MetadataInfo {
    name: u32,
    items: Vec<(u32, u32)>,
}

#[derive(Clone, Debug)]
enum TraitData {
    Slot {
        slot_id: u32,
        type_name: u32,
        vindex: u32,
        vkind: Option<u8>,
    },
    Method {
        disp_id: u32,
        method: u32,
    },
    Class {
        slot_id: u32,
        classi: u32,
    },
    Function {
        slot_id: u32,
        function: u32,
    },
}

#[derive(Clone, Debug)]
struct Trait {
    name: u32,
    kind_attr: u8,
    data: TraitData,
    metadata: Vec<u32>,
}

#[derive(Clone, Debug)]
struct InstanceInfo {
    name: u32,
    super_name: u32,
    flags: u8,
    protected_ns: Option<u32>,
    interfaces: Vec<u32>,
    iinit: u32,
    traits: Vec<Trait>,
}

#[derive(Clone, Debug)]
struct ClassInfo {
    cinit: u32,
    traits: Vec<Trait>,
}

#[derive(Clone, Debug)]
struct ScriptInfo {
    init: u32,
    traits: Vec<Trait>,
}

#[derive(Clone, Debug)]
struct ExceptionInfo {
    from: u32,
    to: u32,
    target: u32,
    exc_type: u32,
    var_name: u32,
}

#[derive(Clone, Debug)]
struct MethodBody {
    method: u32,
    max_stack: u32,
    local_count: u32,
    init_scope_depth: u32,
    max_scope_depth: u32,
    code: Vec<u8>,
    exceptions: Vec<ExceptionInfo>,
    traits: Vec<Trait>,
}

/// A parsed ActionScript 3 ABC bytecode block.
#[derive(Clone, Debug)]
pub struct Abc {
    minor: u16,
    major: u16,
    int_count: u32,
    ints: Vec<Vec<u8>>,
    uint_count: u32,
    uints: Vec<Vec<u8>>,
    double_count: u32,
    doubles: Vec<[u8; 8]>,
    string_count_zero: bool,
    strings: Vec<Vec<u8>>, // index 0 = implicit ""
    ns_count_zero: bool,
    namespaces: Vec<Namespace>, // index 0 = implicit any
    ns_set_count_zero: bool,
    ns_sets: Vec<Vec<u32>>, // index 0 = implicit empty
    mn_count_zero: bool,
    multinames: Vec<Option<Multiname>>, // index 0 = implicit any
    methods: Vec<MethodInfo>,
    metadata: Vec<MetadataInfo>,
    instances: Vec<InstanceInfo>,
    classes: Vec<ClassInfo>,
    scripts: Vec<ScriptInfo>,
    bodies: Vec<MethodBody>,
}

fn parse_traits(r: &mut Reader<'_>) -> Option<Vec<Trait>> {
    let count = r.u30()? as usize;
    let mut traits = Vec::with_capacity(count);
    for _ in 0..count {
        let name = r.u30()?;
        let kind_attr = r.u8()?;
        let kind = kind_attr & 0x0F;
        let data = match kind {
            TRAIT_SLOT | TRAIT_CONST => {
                let slot_id = r.u30()?;
                let type_name = r.u30()?;
                let vindex = r.u30()?;
                let vkind = if vindex != 0 { Some(r.u8()?) } else { None };
                TraitData::Slot {
                    slot_id,
                    type_name,
                    vindex,
                    vkind,
                }
            }
            TRAIT_METHOD | TRAIT_GETTER | TRAIT_SETTER => TraitData::Method {
                disp_id: r.u30()?,
                method: r.u30()?,
            },
            TRAIT_CLASS => TraitData::Class {
                slot_id: r.u30()?,
                classi: r.u30()?,
            },
            TRAIT_FUNCTION => TraitData::Function {
                slot_id: r.u30()?,
                function: r.u30()?,
            },
            _ => return None,
        };
        let mut metadata = Vec::new();
        if kind_attr & TRAIT_ATTR_METADATA != 0 {
            let mc = r.u30()? as usize;
            metadata.reserve(mc);
            for _ in 0..mc {
                metadata.push(r.u30()?);
            }
        }
        traits.push(Trait {
            name,
            kind_attr,
            data,
            metadata,
        });
    }
    Some(traits)
}

fn write_traits(out: &mut Vec<u8>, traits: &[Trait]) {
    write_u30(out, traits.len() as u32);
    for t in traits {
        write_u30(out, t.name);
        out.push(t.kind_attr);
        match &t.data {
            TraitData::Slot {
                slot_id,
                type_name,
                vindex,
                vkind,
            } => {
                write_u30(out, *slot_id);
                write_u30(out, *type_name);
                write_u30(out, *vindex);
                if let Some(k) = *vkind {
                    out.push(k);
                }
            }
            TraitData::Method { disp_id, method } => {
                write_u30(out, *disp_id);
                write_u30(out, *method);
            }
            TraitData::Class { slot_id, classi } => {
                write_u30(out, *slot_id);
                write_u30(out, *classi);
            }
            TraitData::Function { slot_id, function } => {
                write_u30(out, *slot_id);
                write_u30(out, *function);
            }
        }
        if t.kind_attr & TRAIT_ATTR_METADATA != 0 {
            write_u30(out, t.metadata.len() as u32);
            for &m in &t.metadata {
                write_u30(out, m);
            }
        }
    }
}

impl Abc {
    /// Parses an ABC v46.16 block, ensuring every byte is consumed.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader::new(bytes);
        let minor = r.u16()?;
        let major = r.u16()?;
        if major != ABC_MAJOR || minor != ABC_MINOR {
            return None;
        }

        let int_count = r.u30()?;
        let mut ints = Vec::with_capacity(int_count.saturating_sub(1) as usize);
        for _ in 0..int_count.saturating_sub(1) {
            ints.push(r.raw_varint()?);
        }

        let uint_count = r.u30()?;
        let mut uints = Vec::with_capacity(uint_count.saturating_sub(1) as usize);
        for _ in 0..uint_count.saturating_sub(1) {
            uints.push(r.raw_varint()?);
        }

        let double_count = r.u30()?;
        let mut doubles = Vec::with_capacity(double_count.saturating_sub(1) as usize);
        for _ in 0..double_count.saturating_sub(1) {
            let chunk: [u8; 8] = r.bytes(8)?.try_into().ok()?;
            doubles.push(chunk);
        }

        let sc = r.u30()?;
        let mut strings = vec![Vec::new()];
        for _ in 0..sc.saturating_sub(1) {
            let len = r.u30()? as usize;
            strings.push(r.bytes(len)?.to_vec());
        }

        let nc = r.u30()?;
        let mut namespaces = vec![Namespace { kind: 0, name: 0 }];
        for _ in 0..nc.saturating_sub(1) {
            let kind = r.u8()?;
            let name = r.u30()?;
            namespaces.push(Namespace { kind, name });
        }

        let nsc = r.u30()?;
        let mut ns_sets = vec![Vec::new()];
        for _ in 0..nsc.saturating_sub(1) {
            let count = r.u30()? as usize;
            let mut set = Vec::with_capacity(count);
            for _ in 0..count {
                set.push(r.u30()?);
            }
            ns_sets.push(set);
        }

        let mc = r.u30()?;
        let mut multinames = vec![None];
        for _ in 0..mc.saturating_sub(1) {
            let kind = r.u8()?;
            let mn = match kind {
                MN_QNAME | MN_QNAME_A => Multiname::QName {
                    kind,
                    ns: r.u30()?,
                    name: r.u30()?,
                },
                MN_RTQNAME | MN_RTQNAME_A => Multiname::RTQName {
                    kind,
                    name: r.u30()?,
                },
                MN_RTQNAME_L | MN_RTQNAME_LA => Multiname::RTQNameL { kind },
                MN_MULTINAME | MN_MULTINAME_A => Multiname::Multiname {
                    kind,
                    name: r.u30()?,
                    ns_set: r.u30()?,
                },
                MN_MULTINAME_L | MN_MULTINAME_LA => Multiname::MultinameL {
                    kind,
                    ns_set: r.u30()?,
                },
                MN_TYPE_NAME => {
                    let base = r.u30()?;
                    let pc = r.u30()? as usize;
                    let mut params = Vec::with_capacity(pc);
                    for _ in 0..pc {
                        params.push(r.u30()?);
                    }
                    Multiname::TypeName { base, params }
                }
                _ => return None,
            };
            multinames.push(Some(mn));
        }

        let meth_count = r.u30()? as usize;
        let mut methods = Vec::with_capacity(meth_count);
        for _ in 0..meth_count {
            let pc = r.u30()? as usize;
            let return_type = r.u30()?;
            let mut param_types = Vec::with_capacity(pc);
            for _ in 0..pc {
                param_types.push(r.u30()?);
            }
            let name = r.u30()?;
            let flags = r.u8()?;
            let mut options = Vec::new();
            if flags & METHOD_HAS_OPTIONAL != 0 {
                let oc = r.u30()? as usize;
                options.reserve(oc);
                for _ in 0..oc {
                    options.push((r.u30()?, r.u8()?));
                }
            }
            let mut param_names = Vec::new();
            if flags & METHOD_HAS_PARAM_NAMES != 0 {
                param_names.reserve(pc);
                for _ in 0..pc {
                    param_names.push(r.u30()?);
                }
            }
            methods.push(MethodInfo {
                return_type,
                param_types,
                name,
                flags,
                options,
                param_names,
            });
        }

        let meta_count = r.u30()? as usize;
        let mut metadata = Vec::with_capacity(meta_count);
        for _ in 0..meta_count {
            let name = r.u30()?;
            let ic = r.u30()? as usize;
            let mut items = Vec::with_capacity(ic);
            for _ in 0..ic {
                items.push((r.u30()?, r.u30()?));
            }
            metadata.push(MetadataInfo { name, items });
        }

        let class_count = r.u30()? as usize;
        let mut instances = Vec::with_capacity(class_count);
        for _ in 0..class_count {
            let name = r.u30()?;
            let super_name = r.u30()?;
            let flags = r.u8()?;
            let protected_ns = if flags & CLASS_PROTECTED_NS != 0 {
                Some(r.u30()?)
            } else {
                None
            };
            let ifc = r.u30()? as usize;
            let mut interfaces = Vec::with_capacity(ifc);
            for _ in 0..ifc {
                interfaces.push(r.u30()?);
            }
            let iinit = r.u30()?;
            let traits = parse_traits(&mut r)?;
            instances.push(InstanceInfo {
                name,
                super_name,
                flags,
                protected_ns,
                interfaces,
                iinit,
                traits,
            });
        }

        let mut classes = Vec::with_capacity(class_count);
        for _ in 0..class_count {
            let cinit = r.u30()?;
            let traits = parse_traits(&mut r)?;
            classes.push(ClassInfo { cinit, traits });
        }

        let script_count = r.u30()? as usize;
        let mut scripts = Vec::with_capacity(script_count);
        for _ in 0..script_count {
            let init = r.u30()?;
            let traits = parse_traits(&mut r)?;
            scripts.push(ScriptInfo { init, traits });
        }

        let body_count = r.u30()? as usize;
        let mut bodies = Vec::with_capacity(body_count);
        for _ in 0..body_count {
            let method = r.u30()?;
            let max_stack = r.u30()?;
            let local_count = r.u30()?;
            let init_scope_depth = r.u30()?;
            let max_scope_depth = r.u30()?;
            let code_len = r.u30()? as usize;
            let code = r.bytes(code_len)?.to_vec();
            let exc_count = r.u30()? as usize;
            let mut exceptions = Vec::with_capacity(exc_count);
            for _ in 0..exc_count {
                exceptions.push(ExceptionInfo {
                    from: r.u30()?,
                    to: r.u30()?,
                    target: r.u30()?,
                    exc_type: r.u30()?,
                    var_name: r.u30()?,
                });
            }
            let traits = parse_traits(&mut r)?;
            bodies.push(MethodBody {
                method,
                max_stack,
                local_count,
                init_scope_depth,
                max_scope_depth,
                code,
                exceptions,
                traits,
            });
        }

        if r.pos != bytes.len() {
            return None;
        }

        Some(Self {
            minor,
            major,
            int_count,
            ints,
            uint_count,
            uints,
            double_count,
            doubles,
            string_count_zero: sc == 0,
            strings,
            ns_count_zero: nc == 0,
            namespaces,
            ns_set_count_zero: nsc == 0,
            ns_sets,
            mn_count_zero: mc == 0,
            multinames,
            methods,
            metadata,
            instances,
            classes,
            scripts,
            bodies,
        })
    }

    /// Serializes the ABC block back to bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(self.minor.to_le_bytes());
        out.extend(self.major.to_le_bytes());

        write_u30(&mut out, self.int_count);
        for raw in &self.ints {
            out.extend(raw);
        }
        write_u30(&mut out, self.uint_count);
        for raw in &self.uints {
            out.extend(raw);
        }
        write_u30(&mut out, self.double_count);
        for d in &self.doubles {
            out.extend(d);
        }

        if self.string_count_zero && self.strings.len() == 1 {
            write_u30(&mut out, 0);
        } else {
            write_u30(&mut out, self.strings.len() as u32);
            for s in &self.strings[1..] {
                write_u30(&mut out, s.len() as u32);
                out.extend(s);
            }
        }

        if self.ns_count_zero && self.namespaces.len() == 1 {
            write_u30(&mut out, 0);
        } else {
            write_u30(&mut out, self.namespaces.len() as u32);
            for ns in &self.namespaces[1..] {
                out.push(ns.kind);
                write_u30(&mut out, ns.name);
            }
        }

        if self.ns_set_count_zero && self.ns_sets.len() == 1 {
            write_u30(&mut out, 0);
        } else {
            write_u30(&mut out, self.ns_sets.len() as u32);
            for set in &self.ns_sets[1..] {
                write_u30(&mut out, set.len() as u32);
                for &ns in set {
                    write_u30(&mut out, ns);
                }
            }
        }

        if self.mn_count_zero && self.multinames.len() == 1 {
            write_u30(&mut out, 0);
        } else {
            write_u30(&mut out, self.multinames.len() as u32);
            for mn in &self.multinames[1..] {
                let Some(mn) = mn else { continue };
                match mn {
                    Multiname::QName { kind, ns, name } => {
                        out.push(*kind);
                        write_u30(&mut out, *ns);
                        write_u30(&mut out, *name);
                    }
                    Multiname::RTQName { kind, name } => {
                        out.push(*kind);
                        write_u30(&mut out, *name);
                    }
                    Multiname::RTQNameL { kind } => {
                        out.push(*kind);
                    }
                    Multiname::Multiname { kind, name, ns_set } => {
                        out.push(*kind);
                        write_u30(&mut out, *name);
                        write_u30(&mut out, *ns_set);
                    }
                    Multiname::MultinameL { kind, ns_set } => {
                        out.push(*kind);
                        write_u30(&mut out, *ns_set);
                    }
                    Multiname::TypeName { base, params } => {
                        out.push(MN_TYPE_NAME);
                        write_u30(&mut out, *base);
                        write_u30(&mut out, params.len() as u32);
                        for &p in params {
                            write_u30(&mut out, p);
                        }
                    }
                }
            }
        }

        write_u30(&mut out, self.methods.len() as u32);
        for m in &self.methods {
            write_u30(&mut out, m.param_types.len() as u32);
            write_u30(&mut out, m.return_type);
            for &pt in &m.param_types {
                write_u30(&mut out, pt);
            }
            write_u30(&mut out, m.name);
            out.push(m.flags);
            if m.flags & METHOD_HAS_OPTIONAL != 0 {
                write_u30(&mut out, m.options.len() as u32);
                for &(val, kind) in &m.options {
                    write_u30(&mut out, val);
                    out.push(kind);
                }
            }
            if m.flags & METHOD_HAS_PARAM_NAMES != 0 {
                for &pn in &m.param_names {
                    write_u30(&mut out, pn);
                }
            }
        }

        write_u30(&mut out, self.metadata.len() as u32);
        for md in &self.metadata {
            write_u30(&mut out, md.name);
            write_u30(&mut out, md.items.len() as u32);
            for &(k, v) in &md.items {
                write_u30(&mut out, k);
                write_u30(&mut out, v);
            }
        }

        write_u30(&mut out, self.instances.len() as u32);
        for inst in &self.instances {
            write_u30(&mut out, inst.name);
            write_u30(&mut out, inst.super_name);
            out.push(inst.flags);
            if let Some(pns) = inst.protected_ns {
                write_u30(&mut out, pns);
            }
            write_u30(&mut out, inst.interfaces.len() as u32);
            for &ifc in &inst.interfaces {
                write_u30(&mut out, ifc);
            }
            write_u30(&mut out, inst.iinit);
            write_traits(&mut out, &inst.traits);
        }

        for cls in &self.classes {
            write_u30(&mut out, cls.cinit);
            write_traits(&mut out, &cls.traits);
        }

        write_u30(&mut out, self.scripts.len() as u32);
        for sc in &self.scripts {
            write_u30(&mut out, sc.init);
            write_traits(&mut out, &sc.traits);
        }

        write_u30(&mut out, self.bodies.len() as u32);
        for body in &self.bodies {
            write_u30(&mut out, body.method);
            write_u30(&mut out, body.max_stack);
            write_u30(&mut out, body.local_count);
            write_u30(&mut out, body.init_scope_depth);
            write_u30(&mut out, body.max_scope_depth);
            write_u30(&mut out, body.code.len() as u32);
            out.extend(&body.code);
            write_u30(&mut out, body.exceptions.len() as u32);
            for e in &body.exceptions {
                write_u30(&mut out, e.from);
                write_u30(&mut out, e.to);
                write_u30(&mut out, e.target);
                write_u30(&mut out, e.exc_type);
                write_u30(&mut out, e.var_name);
            }
            write_traits(&mut out, &body.traits);
        }

        out
    }

    fn string_at(&self, idx: u32) -> Option<&[u8]> {
        self.strings.get(idx as usize).map(Vec::as_slice)
    }

    fn intern_string(&mut self, value: &[u8]) -> u32 {
        if let Some(pos) = self
            .strings
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(i, s)| (s.as_slice() == value).then_some(i as u32))
        {
            return pos;
        }
        self.strings.push(value.to_vec());
        (self.strings.len() - 1) as u32
    }

    fn intern_package_ns(&mut self, pkg: &[u8]) -> u32 {
        let name = self.intern_string(pkg);
        if let Some(pos) = self
            .namespaces
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(i, ns)| (ns.kind == NS_PACKAGE && ns.name == name).then_some(i as u32))
        {
            return pos;
        }
        self.namespaces.push(Namespace {
            kind: NS_PACKAGE,
            name,
        });
        (self.namespaces.len() - 1) as u32
    }

    fn intern_qname(&mut self, ns: u32, name_bytes: &[u8]) -> u32 {
        let name = self.intern_string(name_bytes);
        if let Some(pos) = self
            .multinames
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(i, mn)| match mn {
                Some(Multiname::QName {
                    kind: MN_QNAME,
                    ns: m_ns,
                    name: m_name,
                }) if *m_ns == ns && *m_name == name => Some(i as u32),
                _ => None,
            })
        {
            return pos;
        }
        self.multinames.push(Some(Multiname::QName {
            kind: MN_QNAME,
            ns,
            name,
        }));
        (self.multinames.len() - 1) as u32
    }

    fn qname_matches(&self, mn_idx: u32, pkg: &[u8], name: &[u8]) -> bool {
        let Some(Some(Multiname::QName {
            ns, name: mn_name, ..
        })) = self.multinames.get(mn_idx as usize)
        else {
            return false;
        };
        let Some(ns_info) = self.namespaces.get(*ns as usize) else {
            return false;
        };
        self.string_at(ns_info.name) == Some(pkg) && self.string_at(*mn_name) == Some(name)
    }

    /// Patches every movie-unique subclass of `mx.core:SpriteAsset`
    /// (`platform_xbsx.input_icons:Main_Button_*`) in-place to drive live
    /// visibility switching between their `variants` children via
    /// `scaleform.gfx.Extensions.getEdgeAAMode(null)`.
    ///
    /// Patching the `Main_Button_*` subclasses rather than `mx.core:SpriteAsset`
    /// itself guarantees Scaleform's shared `ApplicationDomain` cannot shadow
    /// our code with an earlier movie's `mx.core:SpriteAsset` definition, and
    /// leaves unrelated `SpriteAsset` subclasses in other movies untouched.
    ///
    /// Returns `None` if no `SpriteAsset` subclasses exist or any constructor
    /// body does not match the expected stub.
    pub fn patch_sprite_asset(&mut self, variants: u8) -> Option<()> {
        const EXPECTED_SPRITE_ASSET_IINIT: &[u8] = &[0xD0, 0x30, 0xD0, 0x49, 0x00, 0x47];

        // Collect all subclasses of `mx.core:SpriteAsset` along with their iinit bodies.
        let mut targets: Vec<(usize, usize)> = Vec::new();
        for (inst_idx, inst) in self.instances.iter().enumerate() {
            if !self.qname_matches(inst.super_name, b"mx.core", b"SpriteAsset") {
                continue;
            }
            let iinit_body_idx = self.bodies.iter().position(|b| b.method == inst.iinit)?;
            if self.bodies[iinit_body_idx].code != EXPECTED_SPRITE_ASSET_IINIT
                || !self.bodies[iinit_body_idx].exceptions.is_empty()
            {
                return None;
            }
            targets.push((inst_idx, iinit_body_idx));
        }
        if targets.is_empty() {
            return None;
        }

        let ns_pub = self.intern_package_ns(b"");
        let ns_gfx = self.intern_package_ns(b"scaleform.gfx");

        let mn_void = self.intern_qname(ns_pub, b"void");
        let mn_int = self.intern_qname(ns_pub, b"int");
        let mn_object = self.intern_qname(ns_pub, b"Object");
        let mn_extensions = self.intern_qname(ns_gfx, b"Extensions");
        let mn_get_edge_aa = self.intern_qname(ns_pub, b"getEdgeAAMode");
        let mn_num_children = self.intern_qname(ns_pub, b"numChildren");
        let mn_get_child_by_name = self.intern_qname(ns_pub, b"getChildByName");
        let mn_get_child_at = self.intern_qname(ns_pub, b"getChildAt");
        let mn_visible = self.intern_qname(ns_pub, b"visible");
        let mn_add_event_listener = self.intern_qname(ns_pub, b"addEventListener");
        let mn_larp_sync = self.intern_qname(ns_pub, b"_larpSync");
        let mn_larp_last = self.intern_qname(ns_pub, b"_larpLast");

        let str_lx = self.intern_string(VARIANT_MARKER_NAME.as_bytes());
        let str_added = self.intern_string(b"addedToStage");
        let str_enter_frame = self.intern_string(b"enterFrame");

        // Build shared `_larpSync(e:Object):void` bytecode template:
        //   if (this.numChildren != variants) return;
        //   if (this.getChildByName("_lx") == null) return;
        //   var s:int = int(scaleform.gfx.Extensions.getEdgeAAMode(null));
        //   var key:int = s + 1;
        //   if (this._larpLast == key) return;
        //   this.getChildAt(i).visible = (s == i); for each i below variants
        //   this._larpLast = key;
        let mut sync_code = Vec::with_capacity(96);
        sync_code.push(OP_GETLOCAL_0);
        sync_code.push(OP_PUSHSCOPE);

        // if (this.numChildren != variants) return;
        sync_code.push(OP_GETLOCAL_0);
        sync_code.push(OP_GETPROPERTY);
        write_u30(&mut sync_code, mn_num_children);
        sync_code.push(OP_PUSHBYTE);
        sync_code.push(variants);
        sync_code.push(OP_IFNE);
        let br_count = sync_code.len();
        sync_code.extend([0, 0, 0]);

        // if (this.getChildByName("_lx") == null) return;
        sync_code.push(OP_GETLOCAL_0);
        sync_code.push(OP_PUSHSTRING);
        write_u30(&mut sync_code, str_lx);
        sync_code.push(OP_CALLPROPERTY);
        write_u30(&mut sync_code, mn_get_child_by_name);
        write_u30(&mut sync_code, 1);
        sync_code.push(OP_PUSHNULL);
        sync_code.push(OP_IFEQ);
        let br_marker = sync_code.len();
        sync_code.extend([0, 0, 0]);

        // s = int(Extensions.getEdgeAAMode(null))
        sync_code.push(OP_GETLEX);
        write_u30(&mut sync_code, mn_extensions);
        sync_code.push(OP_PUSHNULL);
        sync_code.push(OP_CALLPROPERTY);
        write_u30(&mut sync_code, mn_get_edge_aa);
        write_u30(&mut sync_code, 1);
        sync_code.push(OP_CONVERT_I);
        sync_code.push(OP_SETLOCAL_2);

        // key = s + 1
        sync_code.push(OP_GETLOCAL_2);
        sync_code.push(OP_PUSHBYTE);
        sync_code.push(1);
        sync_code.push(OP_ADD_I);
        sync_code.push(OP_SETLOCAL_3);

        // if (this._larpLast == key) return;
        sync_code.push(OP_GETLOCAL_0);
        sync_code.push(OP_GETPROPERTY);
        write_u30(&mut sync_code, mn_larp_last);
        sync_code.push(OP_GETLOCAL_3);
        sync_code.push(OP_IFEQ);
        let br_same = sync_code.len();
        sync_code.extend([0, 0, 0]);

        // this.getChildAt(i).visible = (s == i) for i in 0..variants
        for idx in 0..variants {
            sync_code.push(OP_GETLOCAL_0);
            sync_code.push(OP_PUSHBYTE);
            sync_code.push(idx);
            sync_code.push(OP_CALLPROPERTY);
            write_u30(&mut sync_code, mn_get_child_at);
            write_u30(&mut sync_code, 1);
            sync_code.push(OP_GETLOCAL_2);
            sync_code.push(OP_PUSHBYTE);
            sync_code.push(idx);
            sync_code.push(OP_EQUALS);
            sync_code.push(OP_SETPROPERTY);
            write_u30(&mut sync_code, mn_visible);
        }

        // this._larpLast = key;
        sync_code.push(OP_GETLOCAL_0);
        sync_code.push(OP_GETLOCAL_3);
        sync_code.push(OP_SETPROPERTY);
        write_u30(&mut sync_code, mn_larp_last);

        let ret_pos = sync_code.len();
        sync_code.push(OP_RETURNVOID);

        for br in [br_count, br_marker, br_same] {
            let offset = (ret_pos as i32) - ((br + 3) as i32);
            write_s24_at(&mut sync_code, br, offset);
        }

        // Shared `iinit` bytecode template:
        //   super();
        //   this._larpSync(null);
        //   this.addEventListener("addedToStage", this._larpSync, false, 0, true);
        //   this.addEventListener("enterFrame", this._larpSync, false, 0, true);
        let mut init_code = Vec::with_capacity(64);
        init_code.push(OP_GETLOCAL_0);
        init_code.push(OP_PUSHSCOPE);
        init_code.push(OP_GETLOCAL_0);
        init_code.push(OP_CONSTRUCTSUPER);
        write_u30(&mut init_code, 0);

        init_code.push(OP_GETLOCAL_0);
        init_code.push(OP_PUSHNULL);
        init_code.push(OP_CALLPROPVOID);
        write_u30(&mut init_code, mn_larp_sync);
        write_u30(&mut init_code, 1);

        for event_str in [str_added, str_enter_frame] {
            init_code.push(OP_GETLOCAL_0);
            init_code.push(OP_PUSHSTRING);
            write_u30(&mut init_code, event_str);
            init_code.push(OP_GETLOCAL_0);
            init_code.push(OP_GETPROPERTY);
            write_u30(&mut init_code, mn_larp_sync);
            init_code.push(OP_PUSHFALSE);
            init_code.push(OP_PUSHBYTE);
            init_code.push(0);
            init_code.push(OP_PUSHTRUE);
            init_code.push(OP_CALLPROPVOID);
            write_u30(&mut init_code, mn_add_event_listener);
            write_u30(&mut init_code, 5);
        }
        init_code.push(OP_RETURNVOID);

        for (inst_idx, iinit_body_idx) in targets {
            let init_scope = self.bodies[iinit_body_idx].init_scope_depth;
            let max_scope = self.bodies[iinit_body_idx].max_scope_depth;

            let sync_method_idx = self.methods.len() as u32;
            self.methods.push(MethodInfo {
                return_type: mn_void,
                param_types: vec![mn_object],
                name: 0,
                flags: 0,
                options: Vec::new(),
                param_names: Vec::new(),
            });

            self.instances[inst_idx].traits.push(Trait {
                name: mn_larp_last,
                kind_attr: TRAIT_SLOT,
                data: TraitData::Slot {
                    slot_id: 0,
                    type_name: mn_int,
                    vindex: 0,
                    vkind: None,
                },
                metadata: Vec::new(),
            });
            self.instances[inst_idx].traits.push(Trait {
                name: mn_larp_sync,
                kind_attr: TRAIT_METHOD,
                data: TraitData::Method {
                    disp_id: 0,
                    method: sync_method_idx,
                },
                metadata: Vec::new(),
            });

            self.bodies.push(MethodBody {
                method: sync_method_idx,
                max_stack: 4,
                local_count: 4,
                init_scope_depth: init_scope,
                max_scope_depth: max_scope.max(init_scope + 1),
                code: sync_code.clone(),
                exceptions: Vec::new(),
                traits: Vec::new(),
            });

            let body = &mut self.bodies[iinit_body_idx];
            body.max_stack = body.max_stack.max(7);
            body.code = init_code.clone();
        }

        Some(())
    }
}

/// Patches the body of a SWF `DoABC2` tag (`flags: u32, name: cstr, abc_bytes`)
/// so `mx.core:SpriteAsset` runs live variant visibility syncing.
#[must_use]
pub fn patch_do_abc2_body(tag_body: &[u8], variants: u8) -> Option<Vec<u8>> {
    // (The count and each index are pushed as signed bytes.)
    if tag_body.len() < 9 || variants > 127 {
        return None;
    }
    let nul = tag_body[4..].iter().position(|&b| b == 0)?;
    let abc_start = 4 + nul + 1;
    let mut abc = Abc::parse(&tag_body[abc_start..])?;
    abc.patch_sprite_asset(variants)?;
    let encoded = abc.encode();
    let mut out = Vec::with_capacity(abc_start + encoded.len());
    out.extend_from_slice(&tag_body[..abc_start]);
    out.extend_from_slice(&encoded);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_do_abc2(gfx: &[u8]) -> Option<&[u8]> {
        let field_bits = usize::from(*gfx.get(8)? >> 3);
        let mut at = 8 + (5 + 4 * field_bits).div_ceil(8) + 4;
        while at + 2 <= gfx.len() {
            let head = u16::from_le_bytes([gfx[at], gfx[at + 1]]);
            let code = head >> 6;
            let (body_start, len) = if head & 0x3F == 0x3F {
                let len = u32::from_le_bytes(gfx.get(at + 2..at + 6)?.try_into().ok()?) as usize;
                (at + 6, len)
            } else {
                (at + 2, usize::from(head & 0x3F))
            };
            let end = body_start + len;
            if code == 82 {
                return gfx.get(body_start..end);
            }
            if code == 0 {
                break;
            }
            at = end;
        }
        None
    }

    #[test]
    fn round_trip_and_patch_real_ps5_icons_if_present() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../data/dualsense-icons/platform_ps5.input_icons.gfx");
        let Ok(gfx) = std::fs::read(&path) else {
            return;
        };
        let tag_body = find_do_abc2(&gfx).expect("DoABC2 tag present");
        let nul = tag_body[4..].iter().position(|&b| b == 0).unwrap();
        let raw_abc = &tag_body[4 + nul + 1..];

        // 1. Unmodified round-trip must be byte-for-byte identical.
        let parsed = Abc::parse(raw_abc).expect("parse real ABC");
        assert_eq!(parsed.encode(), raw_abc);

        // 2. Patched DoABC2 must re-parse cleanly, leave `mx.core:SpriteAsset`
        // untouched, and attach both traits to all 38 `Main_Button_*` subclasses.
        let patched_body = patch_do_abc2_body(tag_body, 5).expect("patch Main_Button_* subclasses");
        let patched_abc = Abc::parse(&patched_body[4 + nul + 1..]).expect("reparse patched ABC");
        let sa = patched_abc
            .instances
            .iter()
            .find(|i| patched_abc.qname_matches(i.name, b"mx.core", b"SpriteAsset"))
            .expect("SpriteAsset still present");
        assert!(
            sa.traits.is_empty(),
            "shared mx.core:SpriteAsset must remain untouched"
        );
        let patched_buttons: Vec<_> = patched_abc
            .instances
            .iter()
            .filter(|i| patched_abc.qname_matches(i.super_name, b"mx.core", b"SpriteAsset"))
            .collect();
        assert_eq!(patched_buttons.len(), 38);
        assert!(patched_buttons.iter().all(|i| i.traits.len() == 2));
        assert_eq!(patched_abc.methods.len(), parsed.methods.len() + 38);
        assert_eq!(patched_abc.bodies.len(), parsed.bodies.len() + 38);
    }

    /// An icon class as the title's movie has it: `Main_Button_30`, a
    /// `mx.core:SpriteAsset` whose constructor only calls its parent's.
    fn one_icon_class() -> Abc {
        // Versions, then empty pools of ints, uints, doubles, strings,
        // namespaces, namespace sets and names, and no methods, metadata,
        // classes, scripts or bodies.
        let mut abc = Abc::parse(&[16, 0, 46, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            .expect("an empty script");
        let core = abc.intern_package_ns(b"mx.core");
        let icons = abc.intern_package_ns(b"platform_xbsx.input_icons");
        let super_name = abc.intern_qname(core, b"SpriteAsset");
        let name = abc.intern_qname(icons, b"Main_Button_30");
        for _ in 0..2 {
            abc.methods.push(MethodInfo {
                return_type: 0,
                param_types: Vec::new(),
                name: 0,
                flags: 0,
                options: Vec::new(),
                param_names: Vec::new(),
            });
        }
        abc.instances.push(InstanceInfo {
            name,
            super_name,
            flags: 0,
            protected_ns: None,
            interfaces: Vec::new(),
            iinit: 0,
            traits: Vec::new(),
        });
        abc.classes.push(ClassInfo {
            cinit: 1,
            traits: Vec::new(),
        });
        abc.bodies.push(MethodBody {
            method: 0,
            max_stack: 1,
            local_count: 1,
            init_scope_depth: 9,
            max_scope_depth: 10,
            code: vec![0xD0, 0x30, 0xD0, 0x49, 0x00, 0x47],
            exceptions: Vec::new(),
            traits: Vec::new(),
        });
        abc
    }

    /// Runs `_larpSync` on an icon with `children` when the title answers
    /// `style`: which children it shows (`None`: it returned without a look).
    fn shown(abc: &Abc, code: &[u8], children: u8, style: i32) -> Option<Vec<bool>> {
        #[derive(Clone, PartialEq, Debug)]
        enum V {
            Int(i32),
            Bool(bool),
            Null,
            This,
            Child(usize),
            Text(Vec<u8>),
            Extensions,
        }
        let name = |r: &mut Reader| {
            let Some(Some(Multiname::QName { name, .. })) =
                abc.multinames.get(r.u30().unwrap() as usize)
            else {
                panic!("not a plain name");
            };
            abc.string_at(*name).unwrap().to_vec()
        };
        let mut visible = vec![None; usize::from(children)];
        let (mut stack, mut locals) = (Vec::<V>::new(), vec![V::This, V::Null, V::Null, V::Null]);
        let mut last = 0;
        let mut r = Reader::new(code);
        loop {
            assert!(stack.len() <= 4, "max_stack");
            match r.u8().expect("ends with a return") {
                OP_GETLOCAL_0 => stack.push(locals[0].clone()),
                OP_GETLOCAL_2 => stack.push(locals[2].clone()),
                OP_GETLOCAL_3 => stack.push(locals[3].clone()),
                OP_SETLOCAL_2 => locals[2] = stack.pop().unwrap(),
                OP_SETLOCAL_3 => locals[3] = stack.pop().unwrap(),
                OP_PUSHSCOPE => assert_eq!(stack.pop(), Some(V::This)),
                OP_PUSHBYTE => stack.push(V::Int(i32::from(r.u8().unwrap() as i8))),
                OP_PUSHNULL => stack.push(V::Null),
                OP_PUSHSTRING => {
                    stack.push(V::Text(abc.string_at(r.u30().unwrap()).unwrap().to_vec()))
                }
                OP_GETLEX => {
                    assert_eq!(name(&mut r), b"Extensions");
                    stack.push(V::Extensions);
                }
                OP_CONVERT_I => assert!(matches!(stack.last(), Some(V::Int(_)))),
                OP_ADD_I => {
                    let (Some(V::Int(b)), Some(V::Int(a))) = (stack.pop(), stack.pop()) else {
                        panic!("not numbers")
                    };
                    stack.push(V::Int(a + b));
                }
                OP_EQUALS => {
                    let (b, a) = (stack.pop().unwrap(), stack.pop().unwrap());
                    stack.push(V::Bool(a == b));
                }
                OP_GETPROPERTY => {
                    assert_eq!(stack.pop(), Some(V::This));
                    stack.push(V::Int(match name(&mut r).as_slice() {
                        b"numChildren" => i32::from(children),
                        b"_larpLast" => last,
                        other => panic!("{}", String::from_utf8_lossy(other)),
                    }));
                }
                OP_SETPROPERTY => {
                    let (value, on) = (stack.pop().unwrap(), stack.pop().unwrap());
                    match (name(&mut r).as_slice(), on, value) {
                        (b"visible", V::Child(i), V::Bool(v)) => visible[i] = Some(v),
                        (b"_larpLast", V::This, V::Int(v)) => last = v,
                        other => panic!("{other:?}"),
                    }
                }
                OP_CALLPROPERTY => {
                    let called = name(&mut r);
                    assert_eq!(r.u30(), Some(1));
                    let (argument, on) = (stack.pop().unwrap(), stack.pop().unwrap());
                    stack.push(match (called.as_slice(), on, argument) {
                        (b"getChildByName", V::This, V::Text(t))
                            if t == VARIANT_MARKER_NAME.as_bytes() =>
                        {
                            V::Child(0)
                        }
                        (b"getChildAt", V::This, V::Int(i)) => {
                            V::Child(usize::try_from(i).unwrap())
                        }
                        (b"getEdgeAAMode", V::Extensions, V::Null) => V::Int(style),
                        other => panic!("{other:?}"),
                    });
                }
                op @ (OP_IFEQ | OP_IFNE) => {
                    let by = r.bytes(3).unwrap();
                    let by = i32::from_le_bytes([0, by[0], by[1], by[2]]) >> 8;
                    let equal = {
                        let b = stack.pop().unwrap();
                        stack.pop().unwrap() == b
                    };
                    if equal == (op == OP_IFEQ) {
                        r.pos = usize::try_from(i32::try_from(r.pos).unwrap() + by).unwrap();
                    }
                }
                OP_RETURNVOID => {
                    assert!(stack.is_empty());
                    assert_eq!(r.pos, code.len(), "every way out is the one return");
                    return visible.into_iter().collect();
                }
                op => panic!("opcode {op:#x}"),
            }
        }
    }

    #[test]
    fn the_injected_script_shows_one_child_for_each_style() {
        let mut tag = vec![1, 0, 0, 0, 0];
        tag.extend(one_icon_class().encode());
        for variants in [3, 5] {
            let patched = patch_do_abc2_body(&tag, variants).expect("patched");
            let abc = Abc::parse(&patched[5..]).expect("reads back");
            let sync = &abc
                .bodies
                .iter()
                .find(|b| b.method == 2)
                .expect("the injected method")
                .code;
            for style in 0..variants {
                let want: Vec<bool> = (0..variants).map(|i| i == style).collect();
                assert_eq!(
                    shown(&abc, sync, variants, i32::from(style)),
                    Some(want),
                    "{style} of {variants}"
                );
            }
            // Another movie's sprite, with other children, is left alone.
            assert_eq!(shown(&abc, sync, variants - 1, 0), None);
        }
        assert!(patch_do_abc2_body(&tag, 128).is_none());
    }
}
