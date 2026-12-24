//! The report: each role's time by function, and the stacks file.

use super::*;

// ---------------------------------------------------------------------
// The report.
// ---------------------------------------------------------------------

/// A function's time in a role, microseconds.
#[derive(Default, Clone, Copy)]
struct Row {
    /// In the function itself, and of that on a processor.
    pub(super) own: u64,
    pub(super) cpu: u64,
    /// In it and in what it called.
    pub(super) all: u64,
}

/// What a role's threads did.
#[derive(Default)]
struct RoleReport {
    pub(super) threads: Vec<usize>,
    pub(super) wall: u64,
    pub(super) cpu: u64,
    pub(super) waiting: u64,
    pub(super) funcs: FastMap<u32, Row>,
    /// By [`Kind`]: innermost frame's, the nearest frame's that is not the
    /// system's, and with what it called.
    pub(super) modules: [[u64; 3]; 6],
    /// (kind of wait, the function that waited, through whose code) to
    /// microseconds.
    pub(super) waits: HashMap<(&'static str, u32, Option<Kind>), u64>,
    pub(super) lines: FastMap<(u32, u32), u64>,
    /// Stacks as function indices, outermost first.
    pub(super) stacks: HashMap<Vec<u32>, u64>,
}

/// A written report, and its numbers for the tests.
pub(super) struct Report {
    pub(super) text: String,
    pub(super) folded: String,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) roles: Vec<RoleSummary>,
}

/// A role's numbers as the tests ask for them (microseconds).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct RoleSummary {
    pub(super) role: Role,
    pub(super) wall: u64,
    pub(super) waiting: u64,
    /// (name, own, with what it called), every function.
    pub(super) functions: Vec<(String, u64, u64)>,
    /// (kind, the function that waited, time).
    pub(super) waits: Vec<(String, String, u64)>,
}

/// The stacks written to the stacks file: those with this share of their
/// role's time or more; the rest go to one line per role.
const FOLD_LEAST: f64 = 0.00005;

/// The share of a role's time under which stacks are lumped together in
/// the stacks file: [`FOLD_LEAST`], or none with `VICTORY_PROFILE_FOLD_ALL=1`
/// (every stack written; the file grows several times over). Lumped, run
/// 367 put 35 % of the usual frames' recording samples in one line, so
/// sums of a function's time from the file came out low.
fn fold_least() -> f64 {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("VICTORY_PROFILE_FOLD_ALL").is_some_and(|v| v == "1")) {
        0.0
    } else {
        FOLD_LEAST
    }
}

impl Sampler {
    pub(super) fn report(&mut self) -> Report {
        let began = Instant::now();
        let inline = self.config.inline;
        let stood = (self.held_within(0.5), self.held_within(0.99));
        let symbols = self.symbols.get_or_insert_with(|| Symbols::new(inline));
        symbols.refresh();
        // Every node's address, named.
        let named: Vec<Vec<u32>> = self
            .threads
            .iter()
            .map(|t| {
                t.tree
                    .nodes
                    .iter()
                    .map(|n| symbols.resolve(n.address))
                    .collect()
            })
            .collect();
        let starts: Vec<u32> = self
            .threads
            .iter()
            .map(|t| symbols.resolve(t.start))
            .collect();
        let symbols = &*symbols;
        let mut roles: Vec<RoleReport> = Role::ALL.iter().map(|_| RoleReport::default()).collect();
        // Per thread: wall, on a processor, waiting (microseconds).
        let mut per_thread = vec![[0u64; 3]; self.threads.len()];
        // Per thread: own time by function, for the one it is mostly in.
        let mut mostly: Vec<FastMap<u32, u64>> = vec![FastMap::default(); self.threads.len()];
        let mut stamp = 0u32;
        let mut seen = vec![0u32; symbols.funcs.len()];
        let mut path: Vec<(u32, Option<Kind>)> = Vec::new();
        for (t, thread) in self.threads.iter().enumerate() {
            let role = &mut roles[thread.role as usize];
            role.threads.push(t);
            let nodes = &thread.tree.nodes;
            for (i, node) in nodes.iter().enumerate().skip(1) {
                if node.wall == 0 {
                    continue;
                }
                // The stack, innermost first, inlined calls as frames.
                path.clear();
                let mut at = i;
                while at != 0 {
                    let resolved = &symbols.resolved[named[t][at] as usize];
                    path.extend(resolved.funcs.iter().rev().map(|&f| (f, resolved.kind)));
                    at = nodes[at].parent as usize;
                }
                let (wall, cpu) = (node.wall, node.cpu);
                role.wall += wall;
                role.cpu += cpu;
                per_thread[t][0] += wall;
                per_thread[t][1] += cpu;
                *mostly[t].entry(path[0].0).or_default() += wall;
                let (leaf, leaf_kind) = path[0];
                let row = role.funcs.entry(leaf).or_default();
                row.own += wall;
                row.cpu += cpu;
                stamp += 1;
                let mut kinds = [false; 6];
                // Every thread starts in the system's code: those outermost
                // frames are not the system "with what it calls".
                let start = path
                    .iter()
                    .rposition(|p| p.1.is_some_and(|k| k != Kind::System));
                for (at, &(func, kind)) in path.iter().enumerate() {
                    if seen[func as usize] != stamp {
                        seen[func as usize] = stamp;
                        role.funcs.entry(func).or_default().all += wall;
                    }
                    if let Some(kind) = kind
                        && start.is_some_and(|start| at <= start)
                    {
                        kinds[kind as usize] = true;
                    }
                }
                for (kind, &on) in kinds.iter().enumerate() {
                    role.modules[kind][2] += if on { wall } else { 0 };
                }
                if let Some(kind) = leaf_kind {
                    role.modules[kind as usize][0] += wall;
                }
                // Whose time it is: the innermost frame that is not the
                // system's (a kernel call is its caller's).
                let owner = path
                    .iter()
                    .filter_map(|&(_, kind)| kind)
                    .find(|&kind| !matches!(kind, Kind::System | Kind::Other))
                    .or(leaf_kind);
                if let Some(kind) = owner {
                    role.modules[kind as usize][1] += wall;
                }
                let ours = |&(func, kind): &(u32, Option<Kind>)| {
                    kind == Some(Kind::Ours) && !symbols.funcs[func as usize].runtime
                };
                if symbols.funcs[leaf as usize].wait {
                    role.waiting += wall;
                    per_thread[t][2] += wall;
                    // The function of ours that waited (the title's, on a
                    // thread with none of ours), and what lies between.
                    let caller = path
                        .iter()
                        .position(ours)
                        .or_else(|| path.iter().position(|p| p.1 == Some(Kind::Title)));
                    let between = &path[..caller.unwrap_or(path.len())];
                    let names: Vec<&str> = between
                        .iter()
                        .map(|&(f, _)| &*symbols.funcs[f as usize].name)
                        .collect();
                    let through = between.iter().filter_map(|&(_, kind)| kind).find(|kind| {
                        matches!(
                            kind,
                            Kind::Driver | Kind::Direct3d | Kind::Title | Kind::Other
                        )
                    });
                    let caller = caller.map_or(u32::MAX, |at| path[at].0);
                    *role
                        .waits
                        .entry((wait_kind(&names), caller, through))
                        .or_default() += wall;
                }
                let resolved = &symbols.resolved[named[t][i] as usize];
                if let Some(line) = resolved.line {
                    *role.lines.entry((line, leaf)).or_default() += wall;
                }
                let stack: Vec<u32> = path.iter().rev().map(|&(f, _)| f).collect();
                *role.stacks.entry(stack).or_default() += wall;
            }
        }

        // Written out.
        let frames = self.presented;
        let seconds = self.wall as f64 / 1e6;
        // Microseconds to the unit of the tables.
        let (unit, per) = if frames > 0 {
            ("ms a frame", 1000.0 * frames as f64)
        } else {
            ("ms a second", 1000.0 * seconds.max(1e-9))
        };
        let ms = |us: u64| us as f64 / per;
        let share = |us: u64, of: u64| 100.0 * us as f64 / of.max(1) as f64;
        let name = |func: u32| match symbols.funcs.get(func as usize) {
            Some(func) => &*func.name,
            None => "[no function of ours or the title's]",
        };
        // For the tables: a long name's start and end (the stacks file has it whole).
        let short = |func: u32, most: usize| {
            let name = name(func);
            let chars = name.chars().count();
            if chars <= most {
                return name.to_owned();
            }
            let head: String = name.chars().take(most * 2 / 3).collect();
            let tail: String = name.chars().skip(chars - most / 3).collect();
            format!("{head}...{tail}")
        };
        let mut text = String::new();
        let mut folded = String::new();
        let mut summaries = Vec::new();
        let w = &mut text;
        let _ = writeln!(w, "VIctory profile, process {}", std::process::id());
        let _ = writeln!(
            w,
            "sampled {seconds:.1} s in {} looks ({} asked a second, {:.2} ms between looks, {} late); \
             {frames} frames presented meanwhile{}",
            self.ticks,
            self.config.hz,
            self.wall as f64 / 1000.0 / self.ticks.max(1) as f64,
            self.late,
            if frames > 0 {
                format!(
                    " ({:.1} ms a frame)",
                    self.wall as f64 / 1000.0 / frames as f64
                )
            } else {
                " (none: the tables are per second of sampling)".to_owned()
            },
        );
        let alive = self.threads.iter().filter(|t| t.alive).count();
        let _ = writeln!(
            w,
            "{} threads followed ({alive} still running); a thread looked at stood still under {:.0} us \
             half the times, under {:.0} us 99 in 100, {:.0} us at longest, {:.1} us on average, {} \
             times; {} call sites kept{}",
            self.threads.len(),
            stood.0,
            stood.1,
            self.held_longest as f64 / 1000.0,
            self.held_ns as f64 / 1000.0 / self.held.max(1) as f64,
            self.held,
            self.nodes,
            if self.nodes >= MOST_NODES {
                " (FULL: later new stacks are one line)"
            } else {
                ""
            },
        );
        if self.config.budget > 0.0 {
            let _ = writeln!(
                w,
                "a thread may stand still for looks {:.1} % of its time (VICTORY_PROFILE_BUDGET): one \
                 whose looks cost more is looked at every 2nd, 3rd... tick while it runs (\"every\" \
                 below); its samples stand for more time each, so the times stay right",
                100.0 * self.config.budget
            );
        }
        let (mine, since) = (own_cpu(), self.clock.elapsed());
        let _ = writeln!(
            w,
            "the sampler's thread used {:.1} % of one processor",
            100.0 * mine.as_secs_f64() / since.as_secs_f64().max(1e-9),
        );
        let _ = writeln!(
            w,
            "names of ours: {}",
            match (&symbols.dbghelp, &symbols.pdb) {
                (None, _) =>
                    "dbghelp.dll could not be used: every frame is module+offset".to_owned(),
                (Some(_), (true, pdb)) => format!("from {pdb}"),
                (Some(_), (false, _)) =>
                    "NO PDB FOUND for the executable: its frames are module+offset of each \
                     function's start (keep victory.pdb beside victory.exe)"
                        .to_owned(),
            }
        );
        let _ = writeln!(w);
        let _ = writeln!(
            w,
            "How to read. Every number is {unit} unless it is a %. A role's time is its threads' \
             together: five recording threads can make more than a frame."
        );
        let _ = writeln!(
            w,
            "  own      time with the function as the innermost frame; a call into the kernel \
             (ntdll!Nt..., win32u!Nt...) is the kernel working or waiting for that caller"
        );
        let _ = writeln!(w, "  with     own time plus everything the function called");
        let _ = writeln!(
            w,
            "  on cpu   share of the own time the thread was on a processor (its cycle counter): \
             low means it stood there blocked"
        );
        let _ = writeln!(
            w,
            "  waiting  samples whose innermost frame is one of the kernel's waits; under WAITS \
             they are given to the function of ours that waited"
        );
        let _ = writeln!(
            w,
            "  looks    times a thread was sampled; not susp: of those, the ones answered without \
             suspending it (it had not run since the look before); cut: stacks that did not reach \
             the thread's first frame; look us: what a suspension of it takes"
        );
        let _ = writeln!(
            w,
            "  title+0x1234 is the title's function starting at that offset; \
             nvwgf2umx.dll+0x1234 a driver function with no name; [frames not kept] marks stacks \
             deeper than {} frames or {} KB",
            self.config.depth,
            self.config.stack >> 10,
        );
        let _ = writeln!(w);
        let _ = writeln!(w, "THREADS");
        let _ = writeln!(
            w,
            "  {:<10} {:>7}  {:<30} {:>9} {:>8} {:>9} {:>9} {:>8} {:>7} {:>7} {:>5} {:>8}  mostly in (own time)",
            "role",
            "thread",
            "name, or where it started",
            unit,
            "on cpu %",
            "waiting %",
            "looks",
            "not susp",
            "failed",
            "cut",
            "every",
            "look us"
        );
        for role in Role::ALL {
            for &t in &roles[role as usize].threads {
                let thread = &self.threads[t];
                let [wall, cpu, waiting] = per_thread[t];
                let said = if thread.name.is_empty() {
                    let start = &symbols.resolved[starts[t] as usize];
                    format!("at {}", short(start.funcs[0], 27))
                } else {
                    thread.name.chars().take(30).collect::<String>()
                };
                let top = mostly[t].iter().max_by_key(|&(&func, &us)| (us, func));
                let top = top.map_or(String::new(), |(&func, &us)| {
                    format!("  {} ({:.0} %)", short(func, 70), share(us, wall))
                });
                let _ = writeln!(
                    w,
                    "  {:<10} {:>7}  {:<30} {:>9.1} {:>8.1} {:>9.1} {:>9} {:>8} {:>7} {:>7} {:>5} {:>8.1}{}{top}",
                    role.name(),
                    thread.id,
                    said,
                    ms(wall),
                    share(cpu, wall),
                    share(waiting, wall),
                    thread.looks,
                    thread.reused,
                    thread.missed,
                    thread.cut,
                    thread.every,
                    thread.cost / 1000.0,
                    if thread.alive { "" } else { "  (ended)" },
                );
            }
        }
        for role in Role::ALL {
            let r = &roles[role as usize];
            if r.wall == 0 {
                continue;
            }
            let _ = writeln!(w);
            let _ = writeln!(
                w,
                "=== {} ===  {} thread{}: {:.1} {unit}, on a processor {:.1} ({:.0} %), waiting {:.1} ({:.0} %)",
                role.says(),
                r.threads.len(),
                if r.threads.len() == 1 { "" } else { "s" },
                ms(r.wall),
                ms(r.cpu),
                share(r.cpu, r.wall),
                ms(r.waiting),
                share(r.waiting, r.wall),
            );
            let _ = writeln!(
                w,
                "  BY MODULE (own: the innermost frame's; for: system time given to the nearest \
                 caller that is ours, the driver's, Direct3D's or the title's; with: anywhere on \
                 the stack above the thread's start)"
            );
            let _ = writeln!(
                w,
                "    {:<18} {:>9} {:>6} {:>9} {:>6} {:>9} {:>6}",
                "", "own", "%", "for", "%", "with", "%"
            );
            for (kind, label) in KINDS.iter().enumerate() {
                let [own, owner, all] = r.modules[kind];
                let _ = writeln!(
                    w,
                    "    {:<18} {:>9.2} {:>6.1} {:>9.2} {:>6.1} {:>9.2} {:>6.1}",
                    label,
                    ms(own),
                    share(own, r.wall),
                    ms(owner),
                    share(owner, r.wall),
                    ms(all),
                    share(all, r.wall),
                );
            }
            let mut rows: Vec<(u32, Row)> = r.funcs.iter().map(|(&f, &row)| (f, row)).collect();
            let table = |w: &mut String, title: &str, rows: &[(u32, Row)]| {
                let _ = writeln!(w, "  {title}");
                let _ = writeln!(
                    w,
                    "    {:>9} {:>6} {:>9} {:>6} {:>7}  function",
                    "own", "%", "with", "%", "on cpu%"
                );
                for &(func, row) in rows.iter().take(40) {
                    let _ = writeln!(
                        w,
                        "    {:>9.2} {:>6.1} {:>9.2} {:>6.1} {:>7}  {}",
                        ms(row.own),
                        share(row.own, r.wall),
                        ms(row.all),
                        share(row.all, r.wall),
                        if row.own > 0 {
                            format!("{:.0}", share(row.cpu, row.own))
                        } else {
                            "-".into()
                        },
                        short(func, 150),
                    );
                }
            };
            rows.sort_by(|a, b| b.1.own.cmp(&a.1.own).then(a.0.cmp(&b.0)));
            let own = rows.iter().take_while(|row| row.1.own > 0).count();
            table(&mut *w, "FUNCTIONS BY OWN TIME (top 40)", &rows[..own]);
            // Every stack of a thread has its start-up frames: they say nothing.
            rows.retain(|&(func, _)| {
                let func = &symbols.funcs[func as usize];
                let start = ["!RtlUserThreadStart", "!BaseThreadInitThunk"];
                !func.runtime && !start.iter().any(|s| func.name.ends_with(s))
            });
            rows.sort_by(|a, b| b.1.all.cmp(&a.1.all).then(a.0.cmp(&b.0)));
            table(
                &mut *w,
                "FUNCTIONS WITH WHAT THEY CALL (top 40; without the thread's start and the language's runtime)",
                &rows,
            );
            let mut waits: Vec<_> = r.waits.iter().map(|(&key, &us)| (us, key)).collect();
            waits.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.1.cmp(&b.1.1)));
            if !waits.is_empty() {
                let _ = writeln!(
                    w,
                    "  WAITS ({:.1} {unit}, {:.0} % of the role), by the function that waited",
                    ms(r.waiting),
                    share(r.waiting, r.wall)
                );
                let _ = writeln!(
                    w,
                    "    {:>9} {:>6}  {:<24} {:<16} waited in",
                    "", "%", "kind", "inside"
                );
                for &(us, (kind, caller, through)) in waits.iter().take(30) {
                    let _ = writeln!(
                        w,
                        "    {:>9.2} {:>6.1}  {:<24} {:<16} {}",
                        ms(us),
                        share(us, r.wall),
                        kind,
                        through.map_or("-", |kind| KINDS[kind as usize]),
                        short(caller, 150),
                    );
                }
            }
            let mut lines: Vec<_> = r.lines.iter().map(|(&key, &us)| (us, key)).collect();
            lines.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            if !lines.is_empty() {
                let _ = writeln!(w, "  HOTTEST LINES OF OURS (own time)");
                for &(us, (line, func)) in lines.iter().take(25) {
                    let _ = writeln!(
                        w,
                        "    {:>9.2} {:>6.1}  {}  ({})",
                        ms(us),
                        share(us, r.wall),
                        symbols.lines[line as usize],
                        short(func, 100),
                    );
                }
            }
            let mut stacks: Vec<(&Vec<u32>, u64)> =
                r.stacks.iter().map(|(s, &us)| (s, us)).collect();
            stacks.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            let fold = |stack: &[u32]| {
                let mut line = String::from(role.name());
                for &func in stack {
                    line.push(';');
                    line.extend(name(func).chars().map(|c| match c {
                        ';' => ':',
                        ' ' => '_',
                        c => c,
                    }));
                }
                line
            };
            let _ = writeln!(
                w,
                "  STACKS (the 12 heaviest of {}, their innermost 10 frames, {unit}; all of them \
                 whole, in microseconds, in the .folded file)",
                stacks.len()
            );
            for &(stack, us) in stacks.iter().take(12) {
                let from = stack.len().saturating_sub(10);
                let _ = writeln!(
                    w,
                    "    {:>9.2} {:>6.1}  {}{}",
                    ms(us),
                    share(us, r.wall),
                    if from > 0 { "... " } else { "" },
                    stack[from..]
                        .iter()
                        .map(|&f| short(f, 60))
                        .collect::<Vec<_>>()
                        .join(" > "),
                );
            }
            let least = (fold_least() * r.wall as f64) as u64;
            let mut rest = 0;
            for &(stack, us) in &stacks {
                if us >= least {
                    let _ = writeln!(folded, "{} {us}", fold(stack));
                } else {
                    rest += us;
                }
            }
            if rest > 0 {
                let _ = writeln!(
                    folded,
                    "{};[stacks_under_{:.3}_%_each] {rest}",
                    role.name(),
                    100.0 * fold_least()
                );
            }
            summaries.push(RoleSummary {
                role,
                wall: r.wall,
                waiting: r.waiting,
                functions: r
                    .funcs
                    .iter()
                    .map(|(&f, row)| (name(f).to_owned(), row.own, row.all))
                    .collect(),
                waits: waits
                    .iter()
                    .map(|&(us, (kind, caller, _))| (kind.to_owned(), name(caller).to_owned(), us))
                    .collect(),
            });
        }
        let _ = writeln!(w);
        let _ = writeln!(
            w,
            "(this report took {:.0} ms to write; sampling stood still meanwhile)",
            began.elapsed().as_secs_f64() * 1000.0
        );
        Report {
            text,
            folded,
            roles: summaries,
        }
    }

    /// Writes the report and the stacks file, each whole or not at all (a
    /// process ended in the middle leaves the last ones).
    pub(super) fn write(&mut self) {
        self.write_to(self.config.out.clone());
        if self.config.long_us.is_some() {
            let mut long = self.config.out.clone().into_os_string();
            long.push("-long");
            self.swap_long();
            self.write_to(long.into());
            self.swap_long();
        }
        self.resync();
    }

    /// [`write`](Self::write)'s work for one report, at `out`.
    fn write_to(&mut self, out: PathBuf) {
        let report = self.report();
        let put = |file: PathBuf, text: &str| {
            let mut partial = file.clone().into_os_string();
            partial.push(".part");
            std::fs::write(&partial, text).and_then(|()| std::fs::rename(&partial, &file))
        };
        let mut stacks = out.clone().into_os_string();
        stacks.push(".folded");
        let written =
            put(out.clone(), &report.text).and_then(|()| put(stacks.into(), &report.folded));
        static SAID: AtomicBool = AtomicBool::new(false);
        match written {
            Ok(()) if !SAID.swap(true, Relaxed) => {
                tracing::info!(file = %out.display(), "profile written (and again as the run goes on; the stacks for a flame graph are beside it, .folded)");
            }
            Ok(()) => {}
            Err(e) => tracing::warn!(error = %e, file = %out.display(), "profile not written"),
        }
    }
}

/// The processor time the calling thread has used.
pub(super) fn own_cpu() -> Duration {
    use windows_sys::Win32::Foundation::FILETIME;
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own thread and four valid out pointers.
    unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    let ticks = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
    Duration::from_nanos((ticks(kernel) + ticks(user)) * 100)
}
