//! Tests: runs a finished compute module on one whole host wave of 32 lanes, which meet at
//! every wave operation and barrier, for a differential check of two translations of one
//! program: the console's 64 lanes run two to a host thread, with turns (`lower::turns`) and
//! without. With [`WHOLE_GROUP`], on all host waves of a thread group, which meet at its group
//! barriers: the console's 64 lanes as two host waves against two to a host thread.
//!
//! As in [`super::interp`], LLVM's own instructions are computed exactly and a `dx.op` call is a
//! function of its arguments and the run's seed. What differs:
//! - wave and quad operations are computed over the wave's lanes, which must all be at the same
//!   one: a lane that is elsewhere, or has left, ends the run ([`Ended::Parted`]), and so does a
//!   wave that waits at another group barrier than the rest;
//! - a whole group's threads have their own numbers, and a wave's lanes take shared memory in
//!   step, those furthest behind in the program first (as the card runs them: the console's
//!   lanes read there what others of their wave have written without a barrier);
//! - bit counts, minima, field extracts and the like are computed, so that a loop over the bits
//!   of a mask ends, and what memory reads give is mostly small numbers, so that other loops do;
//! - a read's result does not depend on what was written before it, and a lane's writes are
//!   compared as a set: the two forms run the halves' writes in different orders, which the
//!   console does not promise either.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};

use super::barriers::{SYNC_WAVE, SYNC_WAVE_PART};
use super::opt::Effect;
use super::{Bin, Cast, Const, Module, Op, Rmw, Term, TypeDef, V, pred};

const LANES: usize = 32;

/// See [`Wave::lanes_wait`].
#[derive(PartialEq, Eq)]
enum Wait {
    None,
    /// Those that are there: once no lane can run on, the ones furthest behind go.
    Part,
    All,
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ended {
    /// Every lane returned.
    Returned,
    /// A lane ran for longer than was asked for.
    Steps,
    /// Lanes met at different instructions, or some had left.
    Parted(String),
}

/// One run of one wave, or of a group's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WaveRun {
    /// Per lane: its writes (what, arguments), sorted.
    pub writes: Vec<Vec<(String, Vec<u64>)>>,
    /// Shared memory at the end.
    pub shared: BTreeMap<u64, u64>,
    pub ended: Ended,
}

thread_local! {
    /// Seeds to run each module `clean_up` finishes on (none: not run), and the instructions a
    /// lane may run.
    pub(crate) static SEEDS: RefCell<(Vec<u64>, u64)> = const { RefCell::new((Vec::new(), 0)) };
    /// The runs of the last module finished.
    pub(crate) static LAST: RefCell<Vec<WaveRun>> = const { RefCell::new(Vec::new()) };
    /// Whether a run is of all host waves of a thread group, not of one.
    pub(crate) static WHOLE_GROUP: Cell<bool> = const { Cell::new(false) };
    /// Whether the lanes of such a group's waves run one after the other all the same, as one
    /// wave's do ([`Wave::lanes_wait`]).
    pub(crate) static APART: Cell<bool> = const { Cell::new(false) };
}

/// Whether a group run two console lanes to a host thread (`pairs`) wrote what it writes with
/// each console wave as two host waves (`split`), and left the same in shared memory: the number
/// of writes and of dwords there, or what is apart. Host lane n of wave w holds console lanes n
/// and n + 32 of console wave w. (The split form has dwords of its own beside the program's, for
/// its exchanges.)
pub(crate) fn same_writes(pairs: &WaveRun, split: &WaveRun) -> Result<(usize, usize), String> {
    let (x, y) = (&pairs.ended, &split.ended);
    if *x != Ended::Returned || *y != Ended::Returned {
        return Err(format!("two lanes a thread {x:?}, two waves {y:?}"));
    }
    let of = |n: usize| split.writes.get(n).cloned().unwrap_or_default();
    let mut all = 0;
    for (l, got) in pairs.writes.iter().enumerate() {
        let low = l / LANES * 2 * LANES + l % LANES;
        let mut want = [of(low), of(low + LANES)].concat();
        want.sort_unstable();
        if let Some(k) = (0..got.len().max(want.len())).find(|&k| got.get(k) != want.get(k)) {
            let sum = |r: &WaveRun| r.writes.iter().map(Vec::len).sum::<usize>();
            return Err(format!(
                "lane {l}: {} writes against {} (in all lanes {} against {}), number {k} is {:?} \
                 against {:?}",
                got.len(),
                want.len(),
                sum(pairs),
                sum(split),
                got.get(k),
                want.get(k)
            ));
        }
        all += want.len();
    }
    let apart = |&(p, v): &(&u64, &u64)| split.shared.get(p) != Some(v);
    match pairs.shared.iter().filter(apart).count() {
        0 => Ok((all, pairs.shared.len())),
        n => Err(format!(
            "{n} of {} dwords of shared memory",
            pairs.shared.len()
        )),
    }
}

/// Called by `Shader::clean_up`: runs the module, whose groups have `threads`, on [`SEEDS`]
/// into [`LAST`].
pub(crate) fn capture(m: &Module, threads: Option<[u32; 3]>) {
    let (seeds, steps) = SEEDS.with(|s| s.borrow().clone());
    if seeds.is_empty() {
        return;
    }
    let group = threads.filter(|_| WHOLE_GROUP.get());
    let runs = seeds.iter().map(|&s| run(m, s, steps, group)).collect();
    LAST.with(|l| *l.borrow_mut() = runs);
}

fn mix(mut h: u64, x: u64) -> u64 {
    h ^= x
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

fn mix_str(h: u64, s: &str) -> u64 {
    s.bytes().fold(h, |h, b| mix(h, u64::from(b)))
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && bits > 0 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Int(u32),
    F32,
    F64,
    Other,
}

fn float_bits(x: f32) -> u64 {
    // (one NaN: which operand's a sum keeps is the host's choice)
    u64::from(if x.is_nan() { 0x7FC0_0000 } else { x.to_bits() })
}

/// An input: what a read, or anything else not computed here, gives for its hash `h`.
fn draw(k: Kind, h: u64) -> u64 {
    let r = (h >> 16) as u32;
    let word = match h & 7 {
        0 | 1 => r % 5,
        2 => 0,
        3 | 4 => (r as f32 / u32::MAX as f32).to_bits(),
        5 => (r as i32 as f32 / 1.0e8).to_bits(),
        6 => r,
        _ => 1.0f32.to_bits(),
    };
    match k {
        Kind::Int(1) => h & 1,
        Kind::Int(b) => u64::from(word) & mask(b),
        Kind::F32 => float_bits(f32::from_bits(word)),
        Kind::F64 => f64::from(f32::from_bits(word)).to_bits(),
        Kind::Other => h,
    }
}

fn min_max(x: f32, y: f32, max: bool) -> f32 {
    if x.is_nan() {
        y
    } else if y.is_nan() || x == y && (x.is_sign_positive() == max) {
        x
    } else if x == y {
        y
    } else if (x > y) == max {
        x
    } else {
        y
    }
}

/// The per-lane `dx.op` calls computed here: `a` are the arguments, the opcode first.
fn compute(name: &str, a: &[u64]) -> Option<u64> {
    let f = |i: usize| f32::from_bits(a[i] as u32);
    let u = |i: usize| a[i] as u32;
    let family = name.strip_prefix("dx.op.")?;
    Some(match (family, *a.first()?) {
        ("unary.f32", 6) => u64::from(u(1) & 0x7FFF_FFFF),
        ("unary.f32", 7) => float_bits(if f(1).is_nan() {
            0.0
        } else {
            f(1).clamp(0.0, 1.0) + 0.0
        }),
        ("unary.f32", 12) => float_bits(f(1).cos()),
        ("unary.f32", 13) => float_bits(f(1).sin()),
        ("unary.f32", 21) => float_bits(f(1).exp2()),
        ("unary.f32", 22) => float_bits(f(1) - f(1).floor()),
        ("unary.f32", 23) => float_bits(f(1).log2()),
        ("unary.f32", 24) => float_bits(f(1).sqrt()),
        ("unary.f32", 25) => float_bits(1.0 / f(1).sqrt()),
        ("unary.f32", 26) => float_bits(f(1).round_ties_even()),
        ("unary.f32", 27) => float_bits(f(1).floor()),
        ("unary.f32", 28) => float_bits(f(1).ceil()),
        ("unary.f32", 29) => float_bits(f(1).trunc()),
        ("isSpecialFloat.f32", 8) => u64::from(f(1).is_nan()),
        ("isSpecialFloat.f32", 9) => u64::from(f(1).is_infinite()),
        ("isSpecialFloat.f32", 10) => u64::from(f(1).is_finite()),
        ("unary.i32", 30) => u64::from(u(1).reverse_bits()),
        ("unaryBits.i32", 31) => u64::from(u(1).count_ones()),
        ("unaryBits.i32", 32) => match u(1) {
            0 => u64::from(u32::MAX),
            x => u64::from(x.trailing_zeros()),
        },
        // (counted from the top, as DXIL counts them)
        ("unaryBits.i32", 33) => match u(1) {
            0 => u64::from(u32::MAX),
            x => u64::from(x.leading_zeros()),
        },
        ("binary.f32", 35) => float_bits(min_max(f(1), f(2), true)),
        ("binary.f32", 36) => float_bits(min_max(f(1), f(2), false)),
        ("binary.i32", 37) => u64::from((u(1) as i32).max(u(2) as i32) as u32),
        ("binary.i32", 38) => u64::from((u(1) as i32).min(u(2) as i32) as u32),
        ("binary.i32", 39) => u64::from(u(1).max(u(2))),
        ("binary.i32", 40) => u64::from(u(1).min(u(2))),
        ("tertiary.f32", 46) => float_bits(f(1) * f(2) + f(3)),
        ("tertiary.f32", 47) => float_bits(f(1).mul_add(f(2), f(3))),
        ("tertiary.i32", 48 | 49) => u64::from(u(1).wrapping_mul(u(2)).wrapping_add(u(3))),
        ("tertiary.i32", 51 | 52) => {
            let (width, at, x) = (u(1) & 31, u(2) & 31, u(3));
            let field = (x >> at) & mask(width) as u32;
            u64::from(
                if a[0] == 51 && width > 0 && field >> (width - 1) & 1 != 0 {
                    field | !(mask(width) as u32)
                } else {
                    field
                },
            )
        }
        _ => return None,
    })
}

struct Lane {
    vals: Vec<u64>,
    block: usize,
    from: usize,
    at: usize,
    left: u64,
    /// Meetings so far.
    met: u64,
    /// Its next access of shared memory may go ahead.
    turn: bool,
    writes: Vec<(String, Vec<u64>)>,
}

/// Why a lane stopped.
#[derive(Clone, Debug, PartialEq)]
enum Stop {
    /// At this instruction, which all lanes take together, with its arguments.
    Meets(u32, Vec<u64>),
    /// Before an access of shared memory, or a wait of some lanes ([`Lane::turn`]).
    Shared,
    Returned,
    Steps,
}

struct Wave<'a> {
    m: &'a Module,
    seed: u64,
    effects: Vec<Effect>,
    shared: BTreeMap<u64, u64>,
    /// Results of several parts, by the number that stands for them.
    parts: HashMap<u64, [u64; 4]>,
    /// The threads of the group, where all its waves run.
    group: Option<[u32; 3]>,
    /// The lanes take shared memory in step.
    in_step: bool,
    /// Per block its place in the program (loops before what follows them).
    place: Vec<usize>,
}

/// Each block's place in the order a wave comes to them: a reverse postorder from the entry
/// with the blocks of a loop before what follows it.
fn places(m: &Module) -> Vec<usize> {
    let n = m.blocks.len();
    let ways = |b: usize| super::successors(m.blocks[b].term);
    let idom = m.idoms();
    let reached = |b: usize| idom[b] != usize::MAX;
    let dominates = |a: usize, mut b: usize| {
        while b != a && b != 0 {
            b = idom[b];
        }
        b == a
    };
    let mut preds = vec![Vec::new(); n];
    for b in (0..n).filter(|&b| reached(b)) {
        for &to in ways(b).iter() {
            preds[to].push(b);
        }
    }
    // the innermost loop of each block: the smallest that holds it
    let mut inner: Vec<Option<Vec<bool>>> = vec![None; n];
    for h in (0..n).filter(|&b| reached(b)) {
        let mut stack: Vec<usize> = preds[h].clone();
        stack.retain(|&b| dominates(h, b));
        if stack.is_empty() {
            continue;
        }
        let mut body = vec![false; n];
        body[h] = true;
        while let Some(b) = stack.pop() {
            if !std::mem::replace(&mut body[b], true) {
                stack.extend(&preds[b]);
            }
        }
        let size = |x: &[bool]| x.iter().filter(|&&x| x).count();
        for b in (0..n).filter(|&b| body[b]) {
            if inner[b].as_ref().is_none_or(|x| size(x) > size(&body)) {
                inner[b] = Some(body.clone());
            }
        }
    }
    let (mut place, mut left) = (vec![usize::MAX; n], n);
    let mut seen = vec![false; n];
    // (the ways out of a loop first: what is left last comes first)
    let order = |b: usize| {
        let mut to = ways(b).to_vec();
        to.sort_by_key(|&x| inner[b].as_ref().is_some_and(|l| l[x]));
        to
    };
    let mut stack = vec![(0, order(0))];
    seen[0] = true;
    while let Some((b, next)) = stack.last_mut() {
        if next.is_empty() {
            left -= 1;
            place[*b] = left;
            stack.pop();
        } else {
            let to = next.remove(0);
            if !std::mem::replace(&mut seen[to], true) {
                stack.push((to, order(to)));
            }
        }
    }
    place
}

/// Runs `m` with `seed` on one wave, or on all of a `group` with that many threads, each lane
/// for at most `steps` instructions.
pub(crate) fn run(m: &Module, seed: u64, steps: u64, group: Option<[u32; 3]>) -> WaveRun {
    let waves = group.map_or(1, |n| (n.iter().product::<u32>() as usize).div_ceil(LANES));
    let mut w = Wave {
        m,
        seed,
        effects: m.effects(),
        shared: BTreeMap::new(),
        parts: HashMap::new(),
        group,
        in_step: group.is_some() && !APART.get(),
        place: places(m),
    };
    let mut lanes: Vec<Lane> = (0..LANES * waves)
        .map(|_| Lane {
            vals: vec![0; m.insts.len()],
            block: 0,
            from: usize::MAX,
            at: 0,
            left: steps,
            met: 0,
            turn: false,
            writes: Vec::new(),
        })
        .collect();
    let ended = loop {
        // Each wave to its next group barrier or its end.
        let mut at = Vec::new();
        let stopped = lanes.chunks_mut(LANES).enumerate().find_map(|(k, wave)| {
            w.until_barrier(k * LANES, wave)
                .map(|barrier| at.push(barrier))
                .err()
        });
        if let Some(stopped) = stopped {
            break stopped;
        }
        let Some(i) = at[0] else {
            break match at.iter().position(Option::is_some) {
                None => Ended::Returned,
                Some(k) => Ended::Parted(format!("wave {k} waits for others that have left")),
            };
        };
        if let Some(k) = at.iter().position(|&x| x != Some(i)) {
            break Ended::Parted(format!("waves 0 and {k} wait at {i} and {:?}", at[k]));
        }
        for l in &mut lanes {
            l.vals[i as usize] = 0;
            l.met += 1;
            l.at += 1;
        }
    };
    if matches!(ended, Ended::Parted(_)) {
        return WaveRun {
            writes: Vec::new(),
            shared: BTreeMap::new(),
            ended,
        };
    }
    WaveRun {
        writes: lanes
            .into_iter()
            .map(|mut l| {
                l.writes.sort_unstable();
                l.writes
            })
            .collect(),
        shared: w.shared,
        ended,
    }
}

impl Wave<'_> {
    fn kind(&self, ty: super::Ty) -> Kind {
        match self.m.types[ty.0 as usize] {
            TypeDef::Int(b) => Kind::Int(b),
            TypeDef::Float => Kind::F32,
            TypeDef::Double => Kind::F64,
            _ => Kind::Other,
        }
    }

    fn name(&self, i: u32) -> &str {
        match &self.m.insts[i as usize].op {
            Op::Call(f, _) => &self.m.funcs[*f as usize].name,
            _ => "",
        }
    }

    // An aggregate by its parts' values, not their places in the constant table (which move
    // when a translation makes other constants first).
    fn konst(&self, c: u32) -> u64 {
        let (ty, k) = &self.m.consts[c as usize];
        match (k, self.kind(*ty)) {
            (Const::Int(x), Kind::Int(b)) => *x as u64 & mask(b),
            (Const::Int(x), _) => *x as u64,
            (Const::Float(bits), Kind::F64) => f64::from(f32::from_bits(*bits)).to_bits(),
            (Const::Float(bits), _) => u64::from(*bits),
            (Const::Undef, _) => 0,
            (Const::Aggregate(parts), _) => {
                parts.iter().fold(mix(0, 7), |h, &p| mix(h, self.konst(p)))
            }
        }
    }

    fn eval(&self, l: &Lane, v: V) -> u64 {
        match v {
            V::Inst(i) => l.vals[i as usize],
            V::Const(c) => self.konst(c),
            // (by name: two forms of a program do not make them in one order)
            V::Global(g) => mix_str(0x6106, &self.m.globals[g as usize].name),
            V::Func(f) => mix(0xf0, u64::from(f)),
        }
    }

    /// Runs a wave, whose lanes are the group's from `first`, until it waits at a group barrier
    /// (which one) or has returned (`None`).
    fn until_barrier(&mut self, first: usize, lanes: &mut [Lane]) -> Result<Option<u32>, Ended> {
        loop {
            let mut stops: Vec<Stop> = lanes
                .iter_mut()
                .enumerate()
                .map(|(n, l)| self.go(first + n, l))
                .collect();
            let at = |w: &Self, l: &Lane| (w.place[l.block], l.at);
            while let Some(next) = (0..lanes.len())
                .filter(|&n| stops[n] == Stop::Shared)
                .map(|n| at(self, &lanes[n]))
                .min()
            {
                for (n, l) in lanes.iter_mut().enumerate() {
                    if stops[n] == Stop::Shared && at(self, l) == next {
                        l.turn = true;
                        stops[n] = self.go(first + n, l);
                    }
                }
            }
            if stops.contains(&Stop::Steps) {
                return Err(Ended::Steps);
            }
            if stops.iter().all(|s| *s == Stop::Returned) {
                return Ok(None);
            }
            let Stop::Meets(i, _) = stops[0] else {
                let what = "lane 0 returned before the others";
                return Err(Ended::Parted(what.into()));
            };
            let mut args = Vec::new();
            for (n, s) in stops.into_iter().enumerate() {
                match s {
                    Stop::Meets(j, a) if j == i && lanes[n].met == lanes[0].met => args.push(a),
                    other => {
                        return Err(Ended::Parted(format!(
                            "lane 0 waits at instruction {i} ({}), lane {n}: {other:?}",
                            self.name(i)
                        )));
                    }
                }
            }
            if self.name(i).starts_with("dx.op.barrier") {
                if args[0][1] & SYNC_WAVE as u64 != SYNC_WAVE as u64 {
                    return Ok(Some(i));
                }
                for l in lanes.iter_mut() {
                    l.met += 1;
                    l.at += 1;
                }
                continue;
            }
            let results = self.meet(i, &args).map_err(Ended::Parted)?;
            for (l, r) in lanes.iter_mut().zip(results) {
                l.vals[i as usize] = r;
                l.met += 1;
                l.at += 1;
            }
        }
    }

    /// How lanes take a barrier of `mode` ([`super::barriers`]). In step, as a whole group's do,
    /// those of a wave have nothing to wait for. One wave alone runs lane after lane, each as far
    /// as nothing holds it: what one lane wrote to shared memory is there for another only behind
    /// a wait, which so has to be where the console's order needs it.
    fn lanes_wait(&self, mode: u64) -> Wait {
        match mode as i64 {
            SYNC_WAVE_PART if !self.in_step => Wait::Part,
            m if m & SYNC_WAVE == SYNC_WAVE && self.in_step => Wait::None,
            _ => Wait::All,
        }
    }

    /// Runs lane `n` until it returns or comes to an instruction all lanes take together.
    fn go(&mut self, n: usize, l: &mut Lane) -> Stop {
        let m = self.m;
        loop {
            let blk = &m.blocks[l.block];
            if l.at == 0 {
                let joined: Vec<(u32, u64)> = blk
                    .phis
                    .iter()
                    .map(|&p| {
                        let Op::Phi(inc) = &m.insts[p as usize].op else {
                            unreachable!()
                        };
                        let v = inc.iter().find(|x| x.1 == l.from);
                        (p, v.map_or(0, |x| self.eval(l, x.0)))
                    })
                    .collect();
                for (p, x) in joined {
                    l.vals[p as usize] = x;
                }
            }
            while let Some(&i) = blk.body.get(l.at) {
                if l.left == 0 {
                    return Stop::Steps;
                }
                let in_turn = match &m.insts[i as usize].op {
                    Op::Load(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        self.in_step
                    }
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.barrier" => {
                        self.lanes_wait(self.eval(l, args[1])) == Wait::Part
                    }
                    _ => false,
                };
                if in_turn && !std::mem::take(&mut l.turn) {
                    return Stop::Shared;
                }
                l.left -= 1;
                match self.step(n, l, i) {
                    Ok(r) => l.vals[i as usize] = r,
                    Err(args) => return Stop::Meets(i, args),
                }
                l.at += 1;
            }
            let to = match blk.term {
                Some(Term::Br(t)) => t,
                Some(Term::CondBr(c, t, f)) => {
                    if self.eval(l, c) & 1 != 0 {
                        t
                    } else {
                        f
                    }
                }
                _ => return Stop::Returned,
            };
            l.from = l.block;
            l.block = to;
            l.at = 0;
            // (an empty loop ends too)
            if l.left == 0 {
                return Stop::Steps;
            }
            l.left -= 1;
        }
    }

    /// Instruction `i` in lane `n`: its result, or the arguments it brings to a meeting.
    fn step(&mut self, n: usize, l: &mut Lane, i: u32) -> Result<u64, Vec<u64>> {
        let m = self.m;
        let inst = &m.insts[i as usize];
        let k = self.kind(inst.ty);
        Ok(match &inst.op {
            Op::Bin(op, x, y) => {
                let (x, y) = (self.eval(l, *x), self.eval(l, *y));
                match k {
                    Kind::Int(bits) => {
                        let sh = (y & 63) as u32;
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x.checked_div(y).unwrap_or(0),
                            Bin::SDiv => {
                                let (a, c) = (signed(bits, x), signed(bits, y));
                                if c == 0 { 0 } else { a.wrapping_div(c) as u64 }
                            }
                            Bin::URem => x.checked_rem(y).unwrap_or(0),
                            Bin::Shl => x.wrapping_shl(sh),
                            Bin::LShr => x.wrapping_shr(sh),
                            Bin::AShr => signed(bits, x).wrapping_shr(sh) as u64,
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                        };
                        r & mask(bits)
                    }
                    Kind::F32 => {
                        let (a, c) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                        float_bits(match op {
                            Bin::Add => a + c,
                            Bin::Sub => a - c,
                            Bin::Mul => a * c,
                            Bin::SDiv | Bin::UDiv => a / c,
                            _ => a % c,
                        })
                    }
                    Kind::F64 => {
                        let (a, c) = (f64::from_bits(x), f64::from_bits(y));
                        let r = match op {
                            Bin::Add => a + c,
                            Bin::Sub => a - c,
                            Bin::Mul => a * c,
                            Bin::SDiv | Bin::UDiv => a / c,
                            _ => a % c,
                        };
                        if r.is_nan() {
                            f64::NAN.to_bits()
                        } else {
                            r.to_bits()
                        }
                    }
                    Kind::Other => mix(mix(*op as u64, x), y),
                }
            }
            Op::Cmp(p, x, y) => {
                let of = self.kind(m.type_of(*x));
                let (x, y) = (self.eval(l, *x), self.eval(l, *y));
                u64::from(compare(*p, of, x, y))
            }
            Op::Select(c, t, f) => {
                if self.eval(l, *c) & 1 != 0 {
                    self.eval(l, *t)
                } else {
                    self.eval(l, *f)
                }
            }
            Op::Cast(op, x) => {
                let of = self.kind(m.type_of(*x));
                cast(*op, of, k, self.eval(l, *x))
            }
            Op::Extract(a, idx) => {
                let a = self.eval(l, *a);
                match self.parts.get(&a) {
                    Some(p) => p[*idx as usize],
                    None => draw(k, mix(a, u64::from(*idx))),
                }
            }
            Op::Call(f, args) => {
                let a: Vec<u64> = args.iter().map(|&v| self.eval(l, v)).collect();
                let name = &m.funcs[*f as usize].name;
                if name.starts_with("dx.op.waveGetLaneIndex") {
                    return Ok((n % LANES) as u64);
                }
                if name.starts_with("dx.op.flattenedThreadIdInGroup") {
                    return Ok(n as u64);
                }
                if let Some(threads) = self.group
                    && (name.starts_with("dx.op.threadId") || name.starts_with("dx.op.groupId"))
                {
                    let ([x, y, z], c) = (threads.map(u64::from), a[1]);
                    // (a group near the origin: its threads are inside the images)
                    let group = mix(mix(self.seed, 0x6709), c) % 4;
                    if name.starts_with("dx.op.groupId") {
                        return Ok(group);
                    }
                    let n = n as u64;
                    let own = [n % x, n / x % y, n / (x * y)][c as usize];
                    if name.starts_with("dx.op.threadIdInGroup") {
                        return Ok(own);
                    }
                    return Ok(group * [x, y, z][c as usize] + own);
                }
                let effect = self.effects[*f as usize];
                if name.starts_with("dx.op.barrier") && self.lanes_wait(a[1]) != Wait::All {
                    return Ok(0);
                }
                if effect == Effect::Lanes || name.starts_with("dx.op.barrier") {
                    return Err(a);
                }
                if let Some(x) = compute(name, &a) {
                    return Ok(x);
                }
                let mut h = mix_str(self.seed, name);
                for &x in &a {
                    h = mix(h, x);
                }
                if effect == Effect::Writes {
                    l.writes.push((name.clone(), a));
                }
                draw(k, h)
            }
            Op::Gep(_, p, idx) => {
                let mut h = mix(0x6e9, self.eval(l, *p));
                for &v in idx {
                    h = mix(h, self.eval(l, v));
                }
                h
            }
            Op::Load(p) => {
                let p = self.eval(l, *p);
                self.word(p)
            }
            Op::Store(p, v) => {
                let (p, v) = (self.eval(l, *p), self.eval(l, *v));
                self.shared.insert(p, v);
                0
            }
            Op::AtomicRmw(op, p, v) => {
                let (p, v) = (self.eval(l, *p), self.eval(l, *v));
                let old = self.word(p);
                let bits = if let Kind::Int(b) = k { b } else { 32 };
                let (so, sv) = (signed(bits, old), signed(bits, v));
                let new = match op {
                    Rmw::Xchg => v,
                    Rmw::Add => old.wrapping_add(v),
                    Rmw::Sub => old.wrapping_sub(v),
                    Rmw::And => old & v,
                    Rmw::Or => old | v,
                    Rmw::Xor => old ^ v,
                    Rmw::Max => so.max(sv) as u64,
                    Rmw::Min => so.min(sv) as u64,
                    Rmw::UMax => old.max(v),
                    Rmw::UMin => old.min(v),
                };
                self.shared.insert(p, new & mask(bits));
                old
            }
            Op::CmpXchg(p, e, new) => {
                let (p, e, new) = (self.eval(l, *p), self.eval(l, *e), self.eval(l, *new));
                let old = self.word(p);
                if old == e {
                    self.shared.insert(p, new);
                }
                self.several([old, u64::from(old == e), 0, 0])
            }
            Op::Phi(_) => l.vals[i as usize],
        })
    }

    /// A dword of shared memory.
    fn word(&self, p: u64) -> u64 {
        let first = || draw(Kind::Int(32), mix(mix(self.seed, 0x10ad), p));
        self.shared.get(&p).copied().unwrap_or_else(first)
    }

    fn several(&mut self, parts: [u64; 4]) -> u64 {
        let h = parts.iter().fold(0x05e7_e5a1_u64, |h, &p| mix(h, p));
        self.parts.insert(h, parts);
        h
    }

    /// Instruction `i`, a wave or quad operation, in all lanes of a wave: `a` their arguments,
    /// the opcode first.
    fn meet(&mut self, i: u32, a: &[Vec<u64>]) -> Result<Vec<u64>, String> {
        let k = self.kind(self.m.insts[i as usize].ty);
        let name = self.name(i).to_owned();
        let code = a[0][0];
        let all = |x: u64| vec![x; LANES];
        let truth = |a: &[Vec<u64>]| (0..LANES).map(|n| (a[n][1] & 1) << n).sum::<u64>();
        // (of a lane's own arguments, the way the operation is asked must be all lanes')
        let same = |j: usize| a.iter().all(|x| x[j] == a[0][j]);
        Ok(match code {
            113 => all(u64::from(truth(a) != 0)),
            114 => all(u64::from(truth(a) == u64::from(u32::MAX))),
            116 => {
                let bits = truth(a);
                all(self.several([bits, 0, 0, 0]))
            }
            117 => a.iter().map(|x| a[x[2] as usize % LANES][1]).collect(),
            118 => all(a[0][1]),
            119 | 120 if same(2) => {
                let xs = a.iter().map(|x| x[1]);
                all(xs
                    .reduce(|x, y| reduce(code, &a[0], k, x, y))
                    .expect("lanes"))
            }
            121 if same(2) => {
                let mut sum = 0;
                let mut out = Vec::new();
                for x in a {
                    out.push(sum);
                    sum = reduce(119, &a[0], k, sum, x[1]);
                }
                out
            }
            122 => (0..LANES)
                .map(|n| a[(n & !3) + (a[n][2] & 3) as usize][1])
                .collect(),
            _ => return Err(format!("an operation this does not know: {name} {code}")),
        })
    }
}

/// `x` and `y` reduced by a `waveActiveOp` (119) or `waveActiveBit` (120) asked as in `a`.
fn reduce(code: u64, a: &[u64], k: Kind, x: u64, y: u64) -> u64 {
    if code == 120 {
        return match a[2] {
            0 => x & y,
            1 => x | y,
            _ => x ^ y,
        };
    }
    let unsigned = a[3] != 0;
    match k {
        Kind::F32 => {
            let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
            float_bits(match a[2] {
                0 => x + y,
                1 => x * y,
                2 => min_max(x, y, false),
                _ => min_max(x, y, true),
            })
        }
        Kind::F64 => (f64::from_bits(x) + f64::from_bits(y)).to_bits(),
        _ => {
            let bits = if let Kind::Int(b) = k { b } else { 32 };
            let (sx, sy) = (signed(bits, x), signed(bits, y));
            let r = match a[2] {
                0 => x.wrapping_add(y),
                1 => x.wrapping_mul(y),
                2 if unsigned => x.min(y),
                2 => sx.min(sy) as u64,
                _ if unsigned => x.max(y),
                _ => sx.max(sy) as u64,
            };
            r & mask(bits)
        }
    }
}

fn compare(p: u8, of: Kind, x: u64, y: u64) -> bool {
    if let Kind::Int(bits) = of {
        let (sx, sy) = (signed(bits, x), signed(bits, y));
        return match p {
            pred::EQ => x == y,
            pred::NE => x != y,
            pred::IUGT => x > y,
            pred::IUGE => x >= y,
            pred::IULT => x < y,
            pred::IULE => x <= y,
            pred::SGT => sx > sy,
            pred::SGE => sx >= sy,
            pred::SLT => sx < sy,
            _ => sx <= sy,
        };
    }
    let number = |x: u64| {
        if of == Kind::F64 {
            f64::from_bits(x)
        } else {
            f64::from(f32::from_bits(x as u32))
        }
    };
    let (a, c) = (number(x), number(y));
    if a.is_nan() || c.is_nan() {
        p & 8 != 0
    } else {
        (p & 1 != 0 && a == c) || (p & 2 != 0 && a > c) || (p & 4 != 0 && a < c)
    }
}

fn cast(op: Cast, of: Kind, k: Kind, x: u64) -> u64 {
    let as_f64 = |x: u64| match of {
        Kind::F64 => f64::from_bits(x),
        _ => f64::from(f32::from_bits(x as u32)),
    };
    let to_float = |v: f64| match k {
        Kind::F64 => v.to_bits(),
        _ => float_bits(v as f32),
    };
    let from = if let Kind::Int(b) = of { b } else { 64 };
    let to = if let Kind::Int(b) = k { b } else { 64 };
    match op {
        Cast::Bitcast => x,
        Cast::Trunc => x & mask(to),
        Cast::ZExt => x & mask(from),
        Cast::SExt => signed(from, x) as u64 & mask(to),
        Cast::FpToUi => (as_f64(x) as u64).min(mask(to)),
        Cast::FpToSi => {
            (as_f64(x) as i64).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as u64 & mask(to)
        }
        Cast::UiToFp => to_float((x & mask(from)) as f64),
        Cast::SiToFp => to_float(signed(from, x) as f64),
    }
}
