//! One program emitted: the forms tried for it (as it is, waves of its own, two console lanes per
//! host thread, branches widened), and the lowering's result made a [`HostShader`].

use super::*;

/// A geometry program's state: its primitives from `PSV0`, its limits from
/// the stage data. Without `PSV0`, triangles in and triangle strips out.
fn geometry_state(
    c: &Container,
    native: &NativeProgram,
) -> Result<Option<shader::Geometry>, ShaderError> {
    let crate::native::StageIo::Gs(gs) = &native.io else {
        return Ok(None);
    };
    let psv = c
        .part(FourCC::PSV0)
        .map(|p| p.data)
        .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 16));
    let word = |k: usize| {
        psv.and_then(|d| crate::dxbc::u32_at(d, 4 + 4 * k).ok())
            .filter(|&v| v != 0)
    };
    let (input, topology) = (word(0).unwrap_or(3), word(1).unwrap_or(5));
    let what = if word(2).is_some_and(|streams| streams != 1) {
        Some("geometry output streams other than 0")
    } else if !matches!(input, 1 | 2 | 3 | 6 | 7) || !matches!(topology, 1 | 3 | 5) {
        Some("a geometry shader's primitive kind")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(ShaderError::Unsupported { offset: 0, what });
    }
    Ok(Some(shader::Geometry {
        input,
        topology,
        max_vertices: gs.max_vertices.max(1),
        instances: gs.invocations.max(1),
    }))
}

#[cfg(test)]
thread_local! {
    /// A test's `VICTORY_WAVE_PAIRS`, for its thread only.
    pub(super) static TEST_PAIRS: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
    // `VICTORY_WAVE_PAIRS=always`: two console lanes per host thread for every program that
    // can take it, before anything else (to check the form on programs that translate
    // otherwise); `=0`: never.
    let pairs_mode = std::env::var("VICTORY_WAVE_PAIRS").unwrap_or_default();
    #[cfg(test)]
    let pairs_mode = TEST_PAIRS.get().map_or(pairs_mode, str::to_owned);
    let pairs_on = pairs_mode != "0";
    if pairs_mode == "always" && pairs_fit(native) {
        let r = pairs(c, native, p, why);
        if let Ok((shader, _)) = r {
            return Ok(shader);
        }
    }
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32 {
        let report = |what: &str, r: &Result<(HostShader, Option<u32>), ShaderError>| {
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`lower::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!(
                        "WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}"
                    );
                }
                false
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        // (Not where that sends lanes into a loop they may never leave.)
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let was = st.traps();
                let st = structure::structure_stripped(&p).ok()?;
                if st.traps() > was {
                    if why {
                        eprintln!("WAVE64-RETRY a form refused: loops no lane outside EXEC leaves");
                    }
                    return None;
                }
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p))),
            ("without skips", form(ir::without_skips(p, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // T3.4 P1 (`VICTORY_WAVE_WATERFALL_LOCAL=1`): ties between halves that are all
        // scalarisation idioms (`lower/waterfall.rs`): each host wave on its own, before the
        // forms that add group barriers.
        if local_on && !exact_only && lower::waterfall::on() {
            match lower::waterfall::half_local(p, st) {
                Ok(found) => {
                    let local =
                        lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                    report(&format!("local waves (waterfall: {found})"), &local);
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
                Err((offset, what)) => {
                    if why {
                        eprintln!("WAVE64-RETRY waterfall: not half-local at {offset:#x}: {what}");
                    }
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`), for a console wave run as two host
        // waves: this form puts group barriers inside branches and loops, and runs 121-124
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`). The 32-lane programs' form below, which
        // has no barrier, stays on.
        let wide_on = std::env::var_os("VICTORY_WAVE_WIDE").is_some_and(|v| v == "1");
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                // First only the skips around the cross-lane code ([`sel_skips`]): the others
                // still branch around code no lane runs (`VICTORY_WAVE_SELECTIVE_SKIPS=0`
                // leaves them all out, as before).
                if deep_on && sel_skips::on() {
                    lower::take_needs();
                    if let Some((shader, _, _)) = sel_skips::emit(c, native, p, st.traps(), why) {
                        return Ok(shader);
                    }
                    lower::take_needs();
                }
                let deep = if deep_on {
                    form(ir::without_skips(p, true))
                } else {
                    None
                };
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    report("without skips, scalars followed", &again);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if wide_on {
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    if let Some(base) = bases.into_iter().flatten().next() {
                        let again = widen(c, native, base, !std::ptr::eq(base, p), why);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again.map(|(shader, _)| shader);
                        }
                    }
                }
                // Two console lanes per host thread: exact, no exchange between host waves,
                // any group of whole console waves (`lower::with_pairs`).
                if pairs_on && pairs_fit(native) {
                    let again = pairs(c, native, p, why);
                    report("two console lanes per host thread", &again);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    report(
                        &format!(
                            "local waves ({}), {name}",
                            if exact { "idiom" } else { "APPROXIMATE" }
                        ),
                        &local,
                    );
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                report(
                    if exact {
                        "local waves (idiom)"
                    } else {
                        "local waves (APPROXIMATE)"
                    },
                    &local,
                );
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local =
                            lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(
                            &format!("local waves (APPROXIMATE, any mask), {name}"),
                            &local,
                        );
                        if done(&local) {
                            return local.map(|(shader, _)| shader);
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
    }
    // A console wave64 program stopped on a lane mask or lane read that one host wave per
    // console wave makes exact.
    let original = match original {
        Err(ShaderError::Unsupported { what, offset })
            if pairs_on && pairs_fit(native) && lower::PAIR_CAUSES.contains(&what) =>
        {
            let again = pairs(c, native, p, why);
            if why {
                match &again {
                    Ok(_) => {
                        eprintln!("WAVE64-RETRY two console lanes per host thread ({what}): ok")
                    }
                    Err(e) => {
                        eprintln!("WAVE64-RETRY two console lanes per host thread ({what}): {e}")
                    }
                }
            }
            match again {
                Ok(r) => Ok(r),
                Err(_) => Err(ShaderError::Unsupported { offset, what }),
            }
        }
        other => other,
    };
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        // (also a wave32 program's mask with lanes elsewhere: its waves are the host's, so the
        // wave-wide branches need no barrier)
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && (what == lower::LANE_MASK
                    || what == lower::MASK_ELSEWHERE && !native.wave64)
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(
                c,
                native,
                p,
                false,
                std::env::var_os("VICTORY_WAVE_WHY").is_some(),
            );
            match again {
                Ok(_) => again,
                Err(_) => emit_program(c, native, p, st, io, res),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit_program(c, native, &p, &st, &io, &res).map(|(shader, _)| shader)
}

/// Whether `native` can run two console lanes per host thread ([`lower::with_pairs`]): a
/// console wave64 compute program in groups of whole console waves, on a host whose waves are
/// 32 lanes.
fn pairs_fit(native: &NativeProgram) -> bool {
    native.stage == HwStage::Cs
        && native.wave64
        && lower::host_max_wave() == 32
        && matches!(native.io, crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() % 64 == 0)
}

/// `p` lowered two console lanes per host thread ([`lower::with_pairs`]), every per-lane
/// branch taken wave-wide as the console takes it, but for the stretches run one lane at a time
/// ([`turns_form`]).
fn pairs(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let (plain, wide) = pairs_form(native, p)?;
    if why {
        eprintln!("WAVE64-PAIRS {} branches taken wave-wide", wide.len());
    }
    let emit =
        |s: &Shape| lower::with_pairs(|| emit_program(c, native, &s.p, &s.st, &s.io, &s.res));
    if lower::turns::on() {
        // First with the blocks cut around what needs all lanes in them.
        for cut in [true, false] {
            let Some(s) = turns_form(native, &plain, &wide, cut) else {
                continue;
            };
            lower::take_needs();
            match emit(&s) {
                Ok(r) => return Ok(r),
                Err(e) if why => {
                    let n = s.st.turns.len();
                    eprintln!("WAVE64-TURNS {n} (blocks cut: {cut}) refused: {e}");
                }
                Err(_) => {}
            }
        }
    }
    lower::take_needs();
    let r = emit(&plain);
    lower::take_needs();
    r
}

type Blocks = std::collections::HashSet<usize>;

/// A program with what its lowering asks for.
pub(super) struct Shape {
    pub(super) p: ir::Program,
    pub(super) st: structure::Structured,
    pub(super) io: io::Io,
    pub(super) res: resource::Resources,
}

/// `p` for [`pairs`] with every per-lane branch taken wave-wide, and those branches.
pub(super) fn pairs_form(
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<(Shape, Blocks), ShaderError> {
    let mut wide = Blocks::new();
    let st = lanes_part_only(p, &mut wide, |_| false)?;
    let shape = Shape {
        p: p.clone(),
        io: io::raise(p, native)?,
        res: resource::track(p, &native.layout, native.stage, Some(&st))?,
        st,
    };
    Ok((shape, wide))
}

/// The structure of `p` with every per-lane branch taken wave-wide but those `own` keeps the
/// lanes'; `wide`, the wave-wide ones, is added to (repeated until none is left: a wave-wide
/// branch can leave what follows it per-lane again).
fn lanes_part_only(
    p: &ir::Program,
    wide: &mut Blocks,
    own: impl Fn(usize) -> bool,
) -> Result<structure::Structured, ShaderError> {
    loop {
        let st = structure::structure_wide(p, wide, |_| false)?;
        let more: Vec<usize> = lower::lane_branches(&st)
            .into_iter()
            .filter(|b| !wide.contains(b) && !own(*b))
            .collect();
        if more.is_empty() {
            return Ok(st);
        }
        wide.extend(more);
    }
}

/// `plain` for [`pairs`] with the stretches that need no other lane run one console lane at a
/// time ([`lower::turns`]): their branches are each lane's own again, all others the wave's
/// (`wide`: those of the plain form). None where there are none. `cut`: with the program's blocks
/// cut for it ([`lower::turns::cut`]).
pub(super) fn turns_form(
    native: &NativeProgram,
    plain: &Shape,
    wide: &Blocks,
    cut: bool,
) -> Option<Shape> {
    let track = |p: &ir::Program, st: &structure::Structured| {
        resource::track(p, &native.layout, native.stage, Some(st)).ok()
    };
    let (p, wide, io, mut turns) = if cut {
        let p = lower::turns::cut(&plain.p, &plain.st, &plain.res.waterfall.reads)?;
        let mut wide = Blocks::new();
        let st = lanes_part_only(&p, &mut wide, |_| false).ok()?;
        let turns = lower::turns::find(&p, &st, &track(&p, &st)?.waterfall.reads);
        let io = io::raise(&p, native).ok()?;
        (p, wide, io, turns)
    } else {
        let turns = lower::turns::find(&plain.p, &plain.st, &plain.res.waterfall.reads);
        (plain.p.clone(), wide.clone(), plain.io.clone(), turns)
    };
    while !turns.is_empty() {
        let own = |b: usize| turns.iter().any(|t| t.leaves_from(b));
        let mut wide: Blocks = wide.iter().copied().filter(|&b| !own(b)).collect();
        let mut st = lanes_part_only(&p, &mut wide, own).ok()?;
        let res = track(&p, &st)?;
        let found = turns.len();
        lower::turns::keep(&p, &st, &res.waterfall.reads, &mut turns);
        if turns.len() == found {
            st.turns = turns;
            return Some(Shape { p, st, io, res });
        }
    }
    None
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come. `stripped`: `p` has skips left out, so a
/// wave without a lane in EXEC comes to loops the console kept it from; refused where it would
/// not leave one.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    stripped: bool,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let mut wide = std::collections::HashSet::new();
    let io = io::raise(p, native)?;
    loop {
        let st = structure::structure_wide(p, &wide, |_| stripped)?;
        if stripped && st.traps() > 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a loop a wave without a lane in EXEC does not leave",
            });
        }
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            if why {
                eprintln!(
                    "WAVE64-WIDE stopped with {} branches wave-wide: a branch around it cannot be",
                    wide.len()
                );
            }
            return r;
        }
        wide.extend(more);
    }
}

/// The translated program, and the wave size it requires of the host.
pub(super) fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // The console's own modes where its `PSV0` declares them: its compiler
    // packed only elements of one mode into a row (a nointerpolation float
    // next to an integer, a linear float next to a centroid one), and the
    // validator holds the host's rows to the same rule.
    if let Some(modes) = c.part(FourCC::PSV0).and_then(|p| console_modes(p.data)) {
        let list = if pixel { &modes[0] } else { &modes[1] };
        let interpolated = if pixel { &mut inputs } else { &mut outputs };
        for e in interpolated {
            if let Some(mode) = console_mode(list, e) {
                e.interp = mode;
            }
        }
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let geometry = geometry_state(c, native)?;
    // (as `lower` decides it, counted for a program that translates)
    let early = match &native.io {
        crate::native::StageIo::Ps {
            db_shader_control, ..
        } => early_depth_of(
            *db_shader_control,
            &outputs,
            lower::writes_uavs(p),
            EarlyDepthRule::now(),
        ),
        _ => EarlyDepth::NotAsked,
    };
    let l = lower::lower(&lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
        geometry,
    })?;
    let counted = match early {
        EarlyDepth::NotAsked => None,
        EarlyDepth::Given => Some(0),
        EarlyDepth::Off => Some(1),
        EarlyDepth::Exports => Some(2),
        EarlyDepth::Coverage => Some(3),
        EarlyDepth::Discards => Some(4),
    };
    if let Some(n) = counted {
        let route = usize::from(crate::emit_spirv::capturing());
        EARLY_DEPTH_COUNTS[route][n].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        record_srvs: Vec::new(),
        half_views: l.half_views,
    };
    if hw_rt() {
        LAST_RAY_QUERIES.set(RayQueries {
            tlas_srvs: l.tlas_srvs,
            ..l.ray_queries
        });
    }
    Ok((shader, wave_size))
}
