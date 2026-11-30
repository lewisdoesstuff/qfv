//! DXIL quality: what the translator makes of a fixed sample of shaders.
//! Per program the container's size and the module's shape (instructions,
//! blocks, phis, memory accesses, `dx.op` calls, from DXC's disassembly),
//! and with `--time-pipelines` how long the host driver takes to create a
//! pipeline from it, one at a time on the real device.
//!
//! The driver keeps a cache of compiled shaders keyed on the module, so
//! every timed creation gets a module it has never seen: the program is
//! translated again with a fresh salt in its `llvm.ident`
//! ([`emit::set_salt`]). (A salt in the container's `HASH` part alone does
//! not do it: the driver answered such repeats in 0.2 s instead of 4.9.)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use victory_shader::HwStage;
use victory_shader::emit::dxc::Dxc;
use victory_shader::emit::host::{self, Host};
use victory_shader::emit::{self, HostShader, validator::Validator};

use crate::shader::{MAX_FILE, sources};

pub struct Options {
    pub paths: Vec<PathBuf>,
    pub hashes: Option<PathBuf>,
    pub only: Option<PathBuf>,
    pub time_pipelines: bool,
    pub repeat: u32,
    pub validate: bool,
    pub dump: Option<PathBuf>,
    pub tsv: Option<PathBuf>,
    pub jobs: Option<usize>,
}

/// A container picked for the sample.
struct Picked {
    hash: String,
    label: String,
    /// What the hash list says about it (anything after the hash).
    note: String,
    bytes: Vec<u8>,
}

/// The module's shape, counted from its disassembly.
#[derive(Default, Clone)]
pub struct Shape {
    pub insts: usize,
    pub blocks: usize,
    pub phis: usize,
    pub calls: usize,
    pub selects: usize,
    pub cmps: usize,
    pub branches: usize,
    pub allocas: usize,
    /// Loads and stores of group-shared memory (address space 3).
    pub lds: usize,
    /// Loads and stores of other memory (private arrays, constant tables).
    pub mem: usize,
    pub ops: BTreeMap<String, usize>,
}

pub fn shape(text: &str) -> Shape {
    let mut s = Shape::default();
    let mut inside = false;
    for line in text.lines() {
        if line.starts_with("define ") {
            inside = true;
            s.blocks += 1;
            continue;
        }
        if !inside {
            continue;
        }
        if line.starts_with('}') {
            inside = false;
            continue;
        }
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("; <label>:")
            || (!line.starts_with(' ') && t.ends_with(':'))
            || (!line.starts_with(' ') && t.contains(":") && t.contains("; preds"))
        {
            s.blocks += 1;
            continue;
        }
        if t.starts_with(';') || !line.starts_with(' ') {
            continue;
        }
        s.insts += 1;
        let op = t.split_once(" = ").map_or(t, |(_, r)| r);
        let word = op.split(' ').next().unwrap_or("");
        match word {
            "phi" => s.phis += 1,
            "select" => s.selects += 1,
            "icmp" | "fcmp" => s.cmps += 1,
            "br" | "switch" => s.branches += 1,
            "alloca" => s.allocas += 1,
            "load" | "store" | "atomicrmw" | "cmpxchg" => {
                if op.contains("addrspace(3)") {
                    s.lds += 1;
                } else {
                    s.mem += 1;
                }
            }
            "call" | "tail" => {
                s.calls += 1;
                if let Some(i) = op.find("@dx.op.") {
                    let name = op[i + 7..].split(['.', '(']).next().unwrap_or("?");
                    *s.ops.entry(name.to_owned()).or_default() += 1;
                }
            }
            _ => {}
        }
    }
    s
}

struct Row {
    hash: String,
    bytes: Vec<u8>,
    label: String,
    note: String,
    stage: HwStage,
    translate_ms: f64,
    result: Result<(HostShader, Shape), String>,
    valid: Option<Result<(), String>>,
    compile_ms: Vec<f64>,
    compile_err: Option<String>,
}

fn read_hashes(file: &PathBuf) -> Result<HashMap<String, String>> {
    let text = std::fs::read_to_string(file)
        .map_err(|e| anyhow::anyhow!("--hashes {}: {e}", file.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (h, rest) = l.split_once(char::is_whitespace).unwrap_or((l, ""));
            (h.to_ascii_lowercase(), rest.trim().to_owned())
        })
        .collect())
}

fn read_only(file: &PathBuf) -> Result<HashSet<String>> {
    let text = std::fs::read_to_string(file)
        .map_err(|e| anyhow::anyhow!("--only {}: {e}", file.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let first = l.split(' ').next().unwrap_or("");
            first.rsplit(['/', '\\']).next().unwrap_or(first).to_owned()
        })
        .collect())
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

pub fn run(o: Options) -> Result<()> {
    if std::env::var_os("VICTORY_HOST_WAVE").is_none() {
        // This PC's waves (the game sets it from the device the same way).
        emit::set_host_max_wave(32);
    }
    let hashes = o.hashes.as_ref().map(read_hashes).transpose()?;
    let only = o.only.as_ref().map(read_only).transpose()?;
    if hashes.is_none() && only.is_none() {
        anyhow::bail!("give --hashes or --only (dxilq measures a sample, not the archive)");
    }
    let threads = o.jobs.unwrap_or(4).max(1);
    let paths = crate::default_paths(o.paths.clone())?;

    // 1. The sample's containers.
    let picked: Mutex<Vec<Picked>> = Mutex::new(Vec::new());
    let seen = Mutex::new(HashSet::new());
    let scan = Instant::now();
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            let file = entry.file_name().to_string_lossy().into_owned();
            let mut jobs = sources(&data);
            if let Some(only) = &only {
                jobs.retain(|s| {
                    only.contains(
                        &format!("{file}{}", s.label())
                            .split(' ')
                            .next()
                            .unwrap_or("")
                            .to_owned(),
                    )
                });
            }
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(bytes) = job.bytes() else { continue };
                            let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
                            let note = match &hashes {
                                Some(h) => match h.get(&hash) {
                                    Some(n) => n.clone(),
                                    None => continue,
                                },
                                None => String::new(),
                            };
                            if !seen.lock().unwrap().insert(hash.clone()) {
                                continue;
                            }
                            picked.lock().unwrap().push(Picked {
                                hash,
                                label: format!("{file}{}", job.label()),
                                note,
                                bytes: bytes.into_owned(),
                            });
                        }
                    });
                }
            });
        }
    }
    let mut picked = picked.into_inner().unwrap();
    picked.sort_by(|a, b| a.label.cmp(&b.label));
    eprintln!(
        "found        {} containers in {:.1} s",
        picked.len(),
        scan.elapsed().as_secs_f64()
    );
    if let Some(h) = &hashes {
        let found: HashSet<&str> = picked.iter().map(|p| p.hash.as_str()).collect();
        for missing in h.keys().filter(|k| !found.contains(k.as_str())) {
            eprintln!("not found    {missing}");
        }
    }

    // 2. Translate and measure, in parallel.
    let rows: Mutex<Vec<Row>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let dxc_path = Dxc::default_path();
    let dll = Validator::default_path();
    std::thread::scope(|s| {
        for _ in 0..threads.min(picked.len()) {
            s.spawn(|| {
                let mut dxc = Dxc::load(dxc_path.as_deref()).ok();
                let mut validator = o
                    .validate
                    .then(|| Validator::load(dll.as_deref()).ok())
                    .flatten();
                while let Some(p) = picked.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Some(dir) = &o.dump {
                        let _ = std::fs::create_dir_all(dir);
                        let _ = std::fs::write(dir.join(format!("{}.console", p.hash)), &p.bytes);
                    }
                    let start = Instant::now();
                    let shader = emit::translate(&p.bytes);
                    let translate_ms = start.elapsed().as_secs_f64() * 1e3;
                    let stage = shader.as_ref().map_or(HwStage::Cs, |s| s.stage);
                    let mut valid = None;
                    let result = shader.map_err(|e| e.to_string()).map(|mut sh| {
                        if let Some(v) = validator.as_mut() {
                            valid = Some(v.validate(&mut sh.dxil));
                        }
                        let text = dxc.as_mut().map(|d| d.disassemble(&sh.dxil));
                        if let Some(dir) = &o.dump {
                            let _ = std::fs::write(dir.join(format!("{}.dxil", p.hash)), &sh.dxil);
                        }
                        if let (Some(dir), Some(Ok(t))) = (&o.dump, &text) {
                            let _ = std::fs::create_dir_all(dir);
                            let _ = std::fs::write(dir.join(format!("{}.ll", p.hash)), t);
                        }
                        let shape = match text {
                            Some(Ok(t)) => shape(&t),
                            _ => Shape::default(),
                        };
                        (sh, shape)
                    });
                    rows.lock().unwrap().push(Row {
                        hash: p.hash.clone(),
                        bytes: p.bytes.clone(),
                        label: p.label.clone(),
                        note: p.note.clone(),
                        stage,
                        translate_ms,
                        result,
                        valid,
                        compile_ms: Vec::new(),
                        compile_err: None,
                    });
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.label.cmp(&b.label));

    // 3. Driver compile times, one pipeline at a time.
    if o.time_pipelines {
        let host = Host::new(false).map_err(anyhow::Error::msg)?;
        match host.driver_cache_off() {
            Ok(()) => eprintln!("driver cache off (ShaderCacheControl)"),
            Err(e) => eprintln!("driver cache stays on ({e}); salted modules defeat it"),
        }
        let ps_stub = host::stub_ps();
        let mut salt: u32 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u32)
            | 1;
        let n = rows.len();
        for (i, row) in rows.iter_mut().enumerate() {
            if row.result.is_err() {
                continue;
            }
            for _ in 0..o.repeat.max(1) {
                // The same translation with a salt in its module: bytes the driver has not seen.
                salt = salt.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                emit::set_salt(Some(salt));
                let sh = emit::translate(&row.bytes);
                emit::set_salt(None);
                let sh = match sh {
                    Ok(sh) => sh,
                    Err(e) => {
                        row.compile_err = Some(format!("salted translation: {e}"));
                        break;
                    }
                };
                let start = Instant::now();
                let made = match sh.stage {
                    HwStage::Cs => host.compute_pipeline(&sh).map(drop),
                    HwStage::Ms => host.mesh_pipeline(&sh, &ps_stub).map(drop),
                    HwStage::Ps => host::stub_vs(&sh)
                        .and_then(|vs| host.pipeline(&vs, &sh))
                        .map(drop),
                    _ => host.pipeline(&sh, &ps_stub).map(drop),
                };
                let ms = start.elapsed().as_secs_f64() * 1e3;
                match made {
                    Ok(()) => row.compile_ms.push(ms),
                    Err(e) => {
                        row.compile_err = Some(e);
                        break;
                    }
                }
            }
            eprintln!(
                "[{}/{}] {} {:?} {:?}",
                i + 1,
                n,
                row.hash,
                row.stage,
                row.compile_ms.iter().map(|m| m.round()).collect::<Vec<_>>()
            );
        }
    }

    // 4. Report.
    let mut out: Box<dyn std::io::Write> = match &o.tsv {
        Some(p) => Box::new(std::fs::File::create(p)?),
        None => Box::new(std::io::stdout()),
    };
    writeln!(
        out,
        "hash\tstage\tbytes\tinsts\tblocks\tphis\tcalls\tselects\tcmps\tbranches\tallocas\tlds\tmem\ttranslate_ms\tcompile_ms\tcompile_all\tvalid\tlabel\tnote\ttop_ops\troot_dwords\tk_views\tp_views"
    )?;
    let mut compile = Vec::new();
    let (mut bytes, mut insts, mut failed) = (0usize, 0usize, 0usize);
    for r in &rows {
        match &r.result {
            Ok((sh, s)) => {
                let first = r.compile_ms.first().copied();
                if let Some(m) = first {
                    compile.push(m);
                }
                bytes += sh.dxil.len();
                insts += s.insts;
                let mut ops: Vec<_> = s.ops.iter().collect();
                ops.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
                let ops: Vec<String> = ops
                    .iter()
                    .take(6)
                    .map(|(k, n)| format!("{k}:{n}"))
                    .collect();
                let (root_dwords, k_views, p_views) = root_cost(sh);
                writeln!(
                    out,
                    "{}	{:?}	{}	{}	{}	{}	{}	{}	{}	{}	{}	{}	{}	{:.1}	{}	{}	{}	{}	{}	{}	{}	{}	{}",
                    r.hash,
                    r.stage,
                    sh.dxil.len(),
                    s.insts,
                    s.blocks,
                    s.phis,
                    s.calls,
                    s.selects,
                    s.cmps,
                    s.branches,
                    s.allocas,
                    s.lds,
                    s.mem,
                    r.translate_ms,
                    first.map_or("-".into(), |m| format!("{m:.0}")),
                    r.compile_ms
                        .iter()
                        .map(|m| format!("{m:.0}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    match (&r.valid, &r.compile_err) {
                        (_, Some(e)) => format!("pipeline: {}", e.replace(['\t', '\n'], " ")),
                        (Some(Err(e)), _) => format!(
                            "invalid: {}",
                            e.replace(['\t', '\n'], " ")
                                .chars()
                                .take(800)
                                .collect::<String>()
                        ),
                        (Some(Ok(())), _) => "ok".into(),
                        (None, _) => "-".into(),
                    },
                    r.label,
                    r.note,
                    ops.join(" "),
                    root_dwords,
                    k_views,
                    p_views
                )?;
            }
            Err(e) => {
                failed += 1;
                writeln!(
                    out,
                    "{}\t{:?}\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t{:.1}\t-\t-\ttranslate: {e}\t{}\t{}\t",
                    r.hash, r.stage, r.translate_ms, r.label, r.note
                )?;
            }
        }
    }
    let worst = compile.iter().copied().fold(0.0, f64::max);
    let total: f64 = compile.iter().sum();
    let invalid = rows
        .iter()
        .filter(|r| matches!(r.valid, Some(Err(_))))
        .count();
    let refused = rows.iter().filter(|r| r.compile_err.is_some()).count();
    eprintln!(
        "summary      {} programs ({} failed to translate, {} invalid, {} refused): {} bytes, {} instructions; \
         compile median {:.0} ms, worst {:.0} ms, total {:.1} s over {}",
        rows.len(),
        failed,
        invalid,
        refused,
        bytes,
        insts,
        median(&mut compile.clone()),
        worst,
        total / 1e3,
        compile.len()
    );
    Ok(())
}

/// The root dwords the host's root signature gives this stage
/// (`HostShader::root_dwords`, the host's default of bounded title views), and
/// how many of its root CBVs and SRVs are `VICTORY_RECORD_ROOTS`' K and P views.
fn root_cost(sh: &HostShader) -> (u32, usize, usize) {
    use victory_shader::emit as e;
    let k = (sh.root_cbvs.iter())
        .filter(|&&s| (e::ROOT_CBV0..e::ROOT_CBV0 + 16).contains(&s))
        .count();
    let p = (sh.root_srvs.iter())
        .filter(|&&s| (e::ROOT_SRV0..e::ROOT_SRV0 + 16).contains(&s))
        .count();
    (sh.root_dwords(true), k, p)
}
