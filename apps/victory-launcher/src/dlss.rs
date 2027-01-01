//! DLSS Super Resolution: the choices (`VICTORY_DLSS_MODE`,
//! `VICTORY_DLSS_PRESET`), where the engine looks for NVIDIA's Streamline
//! files, and the one-click download of them.
//!
//! Nothing of NVIDIA's is shipped or built in: the download runs a
//! PowerShell script (Windows' own TLS, HTTP ranges, zip reader and
//! Authenticode check, so no crate is added) that takes only the seven DLLs
//! DLSS, Ray Reconstruction and Frame Generation need and their licence
//! files out of
//! NVIDIA's own GitHub release zip, in the manner of
//! `scripts/get-nvidia-sdks.ps1`.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// The Streamline release the engine is built against.
pub const STREAMLINE_VERSION: &str = "2.14.16";

/// What the engine loads from the SDK's `bin\x64`.
pub const REQUIRED_DLLS: [&str; 4] = [
    "sl.interposer.dll",
    "sl.common.dll",
    "sl.dlss.dll",
    "nvngx_dlss.dll",
];

/// DLSS Ray Reconstruction's two (`VICTORY_DLSS_RR=1`): fetched and
/// checked with the four, but optional: without them the engine runs
/// Super Resolution as before.
pub const RR_DLLS: [&str; 2] = ["sl.dlss_d.dll", "nvngx_dlssd.dll"];

/// DLSS Frame Generation's model (`VICTORY_DLSS_G`): the engine drives it
/// through NGX itself (no `sl.dlss_g.dll`). Fetched and checked with the
/// others, optional: without it frames are shown as the game makes them.
pub const FG_DLLS: [&str; 1] = ["nvngx_dlssg.dll"];

/// `VICTORY_DLSS_G`: frames shown per frame the game makes. Off by default;
/// 3x and 4x need an RTX 50 card (the engine uses the most the card has).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DlssFrameGen {
    #[default]
    #[serde(rename = "off")]
    Off,
    #[serde(rename = "2x", alias = "x2")]
    X2,
    #[serde(rename = "3x", alias = "x3")]
    X3,
    #[serde(rename = "4x", alias = "x4")]
    X4,
}

impl DlssFrameGen {
    pub const ALL: [DlssFrameGen; 4] = [
        DlssFrameGen::Off,
        DlssFrameGen::X2,
        DlssFrameGen::X3,
        DlssFrameGen::X4,
    ];
    /// `VICTORY_DLSS_G`'s value (`None`: left unset, off).
    pub fn env(self) -> Option<&'static str> {
        match self {
            DlssFrameGen::Off => None,
            DlssFrameGen::X2 => Some("2"),
            DlssFrameGen::X3 => Some("3"),
            DlssFrameGen::X4 => Some("4"),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            DlssFrameGen::Off => "Off",
            DlssFrameGen::X2 => "2x",
            DlssFrameGen::X3 => "3x (RTX 50)",
            DlssFrameGen::X4 => "4x (RTX 50)",
        }
    }
}

/// `VICTORY_DLSS_G_METER`: how Frame Generation paces generated and real
/// presents. CPU spacing is the default (smoother under `immediate`); Driver
/// opts into `VK_NV_present_metering`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DlssFgPacing {
    #[default]
    Cpu,
    Driver,
}

impl DlssFgPacing {
    pub const ALL: [DlssFgPacing; 2] = [DlssFgPacing::Cpu, DlssFgPacing::Driver];
    /// `VICTORY_DLSS_G_METER`'s value.
    pub fn env(self) -> &'static str {
        match self {
            DlssFgPacing::Cpu => "0",
            DlssFgPacing::Driver => "1",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            DlssFgPacing::Cpu => "CPU (Smooth)",
            DlssFgPacing::Driver => "Driver (Metering)",
        }
    }
}

/// `VICTORY_DLSS_MODE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DlssMode {
    Dlaa,
    #[default]
    Quality,
    Balanced,
    Performance,
    #[serde(alias = "ultraperformance")]
    UltraPerformance,
}

impl DlssMode {
    pub const ALL: [DlssMode; 5] = [
        DlssMode::Dlaa,
        DlssMode::Quality,
        DlssMode::Balanced,
        DlssMode::Performance,
        DlssMode::UltraPerformance,
    ];
    /// `VICTORY_DLSS_MODE`'s value.
    pub fn env(self) -> &'static str {
        match self {
            DlssMode::Dlaa => "dlaa",
            DlssMode::Quality => "quality",
            DlssMode::Balanced => "balanced",
            DlssMode::Performance => "performance",
            DlssMode::UltraPerformance => "ultraperformance",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            DlssMode::Dlaa => "DLAA (100%)",
            DlssMode::Quality => "Quality (67%)",
            DlssMode::Balanced => "Balanced (58%)",
            DlssMode::Performance => "Performance (50%)",
            DlssMode::UltraPerformance => "Ultra Performance (33%)",
        }
    }
    /// Short CPU/GPU/VRAM impact note shown under the DLSS mode selector.
    pub fn note(self) -> &'static str {
        match self {
            DlssMode::Dlaa => crate::app::DLAA_NOTE,
            DlssMode::Quality => {
                "67% internal scale. High GPU cost in vistas (~4 ms vs Perf), minor in CPU-bound city (~1 ms); ~0 extra VRAM."
            }
            DlssMode::Balanced => {
                "58% internal scale. Balanced sharpness and GPU cost with ~0 extra VRAM."
            }
            DlssMode::Performance => {
                "50% internal scale (1080p at 4K). Best GPU headroom on 16 GB cards and ideal base for 2x Frame Gen."
            }
            DlssMode::UltraPerformance => {
                "33% internal scale. Maximum GPU relief for lower-end RTX cards; softer fine detail."
            }
        }
    }
}

/// `VICTORY_DLSS_PRESET`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DlssPreset {
    Default,
    Auto,
    E,
    F,
    J,
    #[default]
    K,
    L,
    M,
}

impl DlssPreset {
    pub const ALL: [DlssPreset; 6] = [
        DlssPreset::Default,
        DlssPreset::Auto,
        DlssPreset::J,
        DlssPreset::K,
        DlssPreset::L,
        DlssPreset::M,
    ];
    /// `VICTORY_DLSS_PRESET`'s value.
    pub fn env(self) -> &'static str {
        match self {
            DlssPreset::Default => "default",
            DlssPreset::Auto => "auto",
            DlssPreset::E => "e",
            DlssPreset::F => "f",
            DlssPreset::J => "j",
            DlssPreset::K => "k",
            DlssPreset::L => "l",
            DlssPreset::M => "m",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            DlssPreset::Default => "Default",
            DlssPreset::Auto => "Auto",
            DlssPreset::E => "E",
            DlssPreset::F => "F",
            DlssPreset::J => "J",
            DlssPreset::K => "K",
            DlssPreset::L => "L",
            DlssPreset::M => "M",
        }
    }
}

/// `VICTORY_DLSS_RR_PRESET`: DLSS Ray Reconstruction model variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DlssRrPreset {
    #[default]
    Default,
    D,
    E,
    F,
}

impl DlssRrPreset {
    /// `VICTORY_DLSS_RR_PRESET`'s value (`None` for the engine default).
    pub fn env(self) -> Option<&'static str> {
        match self {
            DlssRrPreset::Default => None,
            DlssRrPreset::D => Some("d"),
            DlssRrPreset::E => Some("e"),
            DlssRrPreset::F => Some("f"),
        }
    }
}

/// The folders the engine looks in for the SDK, in its order: the
/// `VICTORY_STREAMLINE_DIR` given (the user's extra environment, else the
/// launcher's own), beside `victory.exe`, then the per-user folder, then
/// the developer's.
pub fn sdk_candidates(
    streamline_dir: Option<&str>,
    exe_dir: &Path,
    local_app_data: Option<&Path>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(d) = streamline_dir.map(str::trim).filter(|d| !d.is_empty()) {
        out.push(PathBuf::from(d));
    }
    out.push(exe_dir.join("nvidia-sdk").join(SDK_SUBDIR));
    if let Some(d) = local_app_data {
        out.push(install_dir_in(d));
    }
    out.push(PathBuf::from(r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64"));
    out
}

/// `Streamline\bin\x64` under a `nvidia-sdk` folder.
const SDK_SUBDIR: &str = r"Streamline\bin\x64";

/// The folder the download fills, under a `%LOCALAPPDATA%`; the files end
/// up in `Streamline\bin\x64` below it.
pub fn install_root_in(local_app_data: &Path) -> PathBuf {
    local_app_data.join("victory").join("nvidia-sdk")
}

/// Where the download puts the DLLs, under a `%LOCALAPPDATA%`.
pub fn install_dir_in(local_app_data: &Path) -> PathBuf {
    install_root_in(local_app_data).join(SDK_SUBDIR)
}

/// The download's folder on this PC (`%LOCALAPPDATA%\victory\nvidia-sdk`).
pub fn install_root() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(|d| install_root_in(Path::new(&d)))
}

/// Whether `dir` holds all four DLLs.
pub fn dir_has_sdk(dir: &Path) -> bool {
    REQUIRED_DLLS.iter().all(|f| dir.join(f).is_file())
}

/// Whether `dir` also holds Ray Reconstruction's two DLLs.
pub fn dir_has_rr(dir: &Path) -> bool {
    RR_DLLS.iter().all(|f| dir.join(f).is_file())
}

/// Whether `dir` also holds Frame Generation's model.
pub fn dir_has_fg(dir: &Path) -> bool {
    FG_DLLS.iter().all(|f| dir.join(f).is_file())
}

/// The first of `candidates` that holds the SDK.
pub fn find_sdk(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|d| dir_has_sdk(d)).cloned()
}

/// The `KEY=VALUE` of `key` in the user's extra environment, last one wins.
pub fn extra_env_value(extra_env: &str, key: &str) -> Option<String> {
    crate::launch::parse_overrides(extra_env)
        .0
        .into_iter()
        .rev()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v)
}

/// The SDK folder the engine would use now, with the extra environment and
/// the process environment taken in the engine's order.
pub fn locate_sdk(extra_env: &str, exe_dir: &Path) -> Option<PathBuf> {
    let from_env = extra_env_value(extra_env, "VICTORY_STREAMLINE_DIR").or_else(|| {
        std::env::var("VICTORY_STREAMLINE_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
    });
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    find_sdk(&sdk_candidates(
        from_env.as_deref(),
        exe_dir,
        local.as_deref(),
    ))
}

// ---- the download ----------------------------------------------------------

/// Where a download is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Running,
    Done,
    Failed(String),
}

/// What the window shows of a download; written by its thread.
#[derive(Clone, Debug, Default)]
pub struct Download {
    pub phase: Phase,
    /// The latest thing the script said.
    pub status: String,
}

pub type Shared = Arc<Mutex<Download>>;

/// The script's name beside the files it fetches.
const SCRIPT_NAME: &str = "get-nvidia-dlss.ps1";

/// Takes the six DLLs and the licence files out of NVIDIA's release zip.
/// Output lines for the window: `STATUS text`, `ERROR text`, `OK`.
///
/// It asks the server for the zip's directory and then for each wanted file
/// by its place (about 70 MB, not the 263 MB archive), falling back to the
/// whole zip if the server will not give parts. Each DLL must carry a valid
/// Authenticode signature from NVIDIA or it is deleted and the run fails:
/// they are loaded into the game's process.
pub const SCRIPT: &str = r#"param([Parameter(Mandatory = $true)][string]$To, [string]$Tag = 'v2.14.16')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
function Say([string]$t) { Write-Output "STATUS $t" }
$dlls = 'sl.interposer.dll', 'sl.common.dll', 'sl.dlss.dll', 'nvngx_dlss.dll', 'sl.dlss_d.dll', 'nvngx_dlssd.dll', 'nvngx_dlssg.dll'
$sl = Join-Path $To 'Streamline'
$bin = Join-Path $sl 'bin\x64'

function Get-Range([string]$Url, [long]$First, [long]$Last) {
    $q = [Net.HttpWebRequest]::Create($Url)
    $q.UserAgent = 'victory-launcher'
    $q.AddRange($First, $Last)
    $r = $q.GetResponse()
    try {
        if ([int]$r.StatusCode -ne 206) { throw 'the server does not give parts of the file' }
        $m = New-Object IO.MemoryStream
        $r.GetResponseStream().CopyTo($m)
        , $m.ToArray()
    } finally { $r.Close() }
}

function Get-FromZip([string]$Url, [string]$Want, [string]$Into) {
    $h = [Net.HttpWebRequest]::Create($Url); $h.Method = 'HEAD'; $h.UserAgent = 'victory-launcher'
    $r = $h.GetResponse(); $real = $r.ResponseUri.AbsoluteUri; $length = $r.ContentLength; $r.Close()
    $tailLen = [Math]::Min($length, 2MB)
    $tail = Get-Range $real ($length - $tailLen) ($length - 1)
    $end = -1
    for ($i = $tail.Length - 22; $i -ge 0; $i--) {
        if ($tail[$i] -eq 0x50 -and $tail[$i + 1] -eq 0x4b -and $tail[$i + 2] -eq 5 -and $tail[$i + 3] -eq 6) { $end = $i; break }
    }
    if ($end -lt 0) { throw 'no zip directory found' }
    $dirSize = [BitConverter]::ToUInt32($tail, $end + 12)
    $dirAt = [BitConverter]::ToUInt32($tail, $end + 16)
    if ($dirAt -eq [uint32]::MaxValue) { throw 'a zip64 archive' }
    $dir = if ($dirAt -ge $length - $tailLen) {
        $from = [int]($dirAt - ($length - $tailLen)); , $tail[$from..($from + $dirSize - 1)]
    } else { Get-Range $real $dirAt ($dirAt + $dirSize - 1) }
    $at = 0
    while ($at + 46 -le $dir.Length -and [BitConverter]::ToUInt32($dir, $at) -eq 0x02014b50) {
        $method = [BitConverter]::ToUInt16($dir, $at + 10)
        $packed = [BitConverter]::ToUInt32($dir, $at + 20)
        $size = [BitConverter]::ToUInt32($dir, $at + 24)
        $nameLen = [BitConverter]::ToUInt16($dir, $at + 28)
        $extraLen = [BitConverter]::ToUInt16($dir, $at + 30)
        $noteLen = [BitConverter]::ToUInt16($dir, $at + 32)
        $headerAt = [BitConverter]::ToUInt32($dir, $at + 42)
        $name = [Text.Encoding]::UTF8.GetString($dir, $at + 46, $nameLen)
        $at += 46 + $nameLen + $extraLen + $noteLen
        if ($name -notmatch $Want) { continue }
        $rel = ($name -replace '^.*?(?=(bin/x64/|license\.txt$))', '') -replace '/', '\'
        Say ("Downloading {0} ({1:N1} MB)..." -f (Split-Path $rel -Leaf), ($size / 1MB))
        $piece = Get-Range $real $headerAt ($headerAt + 30 + $nameLen + 2048 + $packed - 1)
        if ([BitConverter]::ToUInt32($piece, 0) -ne 0x04034b50) { throw "no file header for $name" }
        $dataAt = 30 + [BitConverter]::ToUInt16($piece, 26) + [BitConverter]::ToUInt16($piece, 28)
        if ($dataAt + $packed -gt $piece.Length) { throw "the header of $name is longer than expected" }
        $out = [IO.MemoryStream]::new()
        if ($method -eq 0) { $out.Write($piece, $dataAt, [int]$packed) }
        elseif ($method -eq 8) {
            $in = [IO.MemoryStream]::new($piece, $dataAt, [int]$packed)
            $z = [IO.Compression.DeflateStream]::new($in, [IO.Compression.CompressionMode]::Decompress)
            $z.CopyTo($out); $z.Close()
        } else { throw "$name is packed in a way this script does not know ($method)" }
        if ($out.Length -ne $size) { throw "$name came out $($out.Length) bytes long, not $size" }
        $to = Join-Path $Into $rel
        New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
        [IO.File]::WriteAllBytes($to, $out.ToArray())
    }
}

function Assert-NvidiaSigned {
    Say 'Verifying NVIDIA signatures...'
    $bad = @()
    foreach ($n in $dlls) {
        $f = Join-Path $bin $n
        if (-not (Test-Path $f)) { continue }
        $sig = Get-AuthenticodeSignature -FilePath $f
        $who = if ($sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { '' }
        if ($sig.Status -ne 'Valid' -or $who -notmatch 'NVIDIA') {
            $bad += "$n ($($sig.Status))"
            Remove-Item $f -Force -ErrorAction SilentlyContinue
        }
    }
    if ($bad) { throw "Not signed by NVIDIA, removed: $($bad -join '; ')" }
}

try {
    $url = "https://github.com/NVIDIA-RTX/Streamline/releases/download/$Tag/streamline-sdk-$Tag.zip"
    $missing = @($dlls | Where-Object { -not (Test-Path (Join-Path $bin $_)) })
    if ($missing) {
        Say 'Connecting to GitHub...'
        $names = ($dlls | ForEach-Object { [regex]::Escape($_) }) -join '|'
        $want = "(^|/)bin/x64/($names|[^/]*license[^/]*\.txt)$|^([^/]+/)?license\.txt$"
        try { Get-FromZip $url $want $sl }
        catch { Say "Range request failed; falling back to full archive..." }
        if (@($dlls | Where-Object { -not (Test-Path (Join-Path $bin $_)) })) {
            Say 'Downloading full SDK archive (263 MB)...'
            $zip = Join-Path $To "streamline-sdk-$Tag.zip"
            New-Item -ItemType Directory -Force $To | Out-Null
            Invoke-WebRequest -Uri $url -OutFile "$zip.part" -UseBasicParsing
            Move-Item "$zip.part" $zip -Force
            Say 'Unpacking...'
            $into = Join-Path $To 'streamline-unpacked'
            Expand-Archive -Path $zip -DestinationPath $into -Force
            $found = Get-ChildItem $into -Recurse -Filter 'sl.interposer.dll' |
                Where-Object { $_.FullName -match '\\bin\\x64\\sl\.interposer\.dll$' -and $_.FullName -notmatch '\\development\\' } |
                Select-Object -First 1
            if (-not $found) { throw 'The Streamline archive has no bin\x64\sl.interposer.dll.' }
            $top = Split-Path (Split-Path (Split-Path $found.FullName))
            New-Item -ItemType Directory -Force $bin | Out-Null
            Get-ChildItem (Join-Path $top 'bin\x64') -File |
                Where-Object { $dlls -contains $_.Name -or $_.Name -match 'license.*\.txt$' } |
                Copy-Item -Destination $bin -Force
            Copy-Item (Join-Path $top 'license.txt') $sl -Force -ErrorAction SilentlyContinue
            Remove-Item $into -Recurse -Force -ErrorAction SilentlyContinue
            Remove-Item $zip -Force -ErrorAction SilentlyContinue
        }
    }
    Assert-NvidiaSigned
    $still = @($dlls | Where-Object { -not (Test-Path (Join-Path $bin $_)) })
    if ($still) { throw "Missing expected DLLs: $($still -join ', ')" }
    Write-Output 'OK'
} catch {
    Write-Output "ERROR $($_.Exception.Message)"
    exit 1
}
"#;

/// A line the script printed, for the window.
#[derive(Debug, PartialEq, Eq)]
pub enum ScriptLine<'a> {
    Status(&'a str),
    Error(&'a str),
    Ok,
    Other,
}

pub fn parse_line(line: &str) -> ScriptLine<'_> {
    let line = line.trim();
    if let Some(t) = line.strip_prefix("STATUS ") {
        ScriptLine::Status(t.trim())
    } else if let Some(t) = line.strip_prefix("ERROR ") {
        ScriptLine::Error(t.trim())
    } else if line == "OK" {
        ScriptLine::Ok
    } else {
        ScriptLine::Other
    }
}

/// Starts the download into `to` (the folder that gets `Streamline\`),
/// reporting through `state`; `notify` is called after each change (to
/// repaint). Returns at once; `Err` if one is already running or the
/// script cannot be started.
pub fn start_download(
    state: &Shared,
    to: &Path,
    notify: Arc<dyn Fn() + Send + Sync>,
) -> Result<(), String> {
    {
        let mut d = state.lock().map_err(|e| e.to_string())?;
        if d.phase == Phase::Running {
            return Err("A download is already running.".into());
        }
        *d = Download {
            phase: Phase::Running,
            status: "Starting...".into(),
        };
    }
    let fail = |state: &Shared, msg: String| {
        if let Ok(mut d) = state.lock() {
            d.phase = Phase::Failed(msg.clone());
        }
        msg
    };
    if let Err(e) = std::fs::create_dir_all(to) {
        return Err(fail(state, format!("{}: {e}", to.display())));
    }
    let script = to.join(SCRIPT_NAME);
    if let Err(e) = std::fs::write(&script, SCRIPT) {
        return Err(fail(state, format!("{}: {e}", script.display())));
    }
    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
    ])
    .arg(&script)
    .arg("-To")
    .arg(to)
    .arg("-Tag")
    .arg(format!("v{STREAMLINE_VERSION}"))
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // No console window (`CREATE_NO_WINDOW`).
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(fail(state, format!("could not start PowerShell: {e}"))),
    };
    let stdout = child.stdout.take();
    let state = Arc::clone(state);
    std::thread::spawn(move || {
        let mut error = None;
        let mut ok = false;
        if let Some(out) = stdout {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                match parse_line(&line) {
                    ScriptLine::Status(t) => {
                        if let Ok(mut d) = state.lock() {
                            d.status = t.to_owned();
                        }
                        notify();
                    }
                    ScriptLine::Error(t) => error = Some(t.to_owned()),
                    ScriptLine::Ok => ok = true,
                    ScriptLine::Other => {}
                }
            }
        }
        let status = child.wait();
        let phase = match (ok, status) {
            (true, Ok(s)) if s.success() => Phase::Done,
            (_, Ok(s)) => Phase::Failed(error.unwrap_or_else(|| format!("download failed ({s})"))),
            (_, Err(e)) => Phase::Failed(error.unwrap_or_else(|| e.to_string())),
        };
        if let Ok(mut d) = state.lock() {
            d.status.clear();
            d.phase = phase;
        }
        notify();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(dir: &Path, names: &[&str]) {
        std::fs::create_dir_all(dir).unwrap();
        for n in names {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
    }

    #[test]
    fn sdk_needs_all_four_dlls() {
        let t = tempfile::tempdir().unwrap();
        let full = t.path().join("full");
        touch(&full, &REQUIRED_DLLS);
        assert!(dir_has_sdk(&full));
        let missing = t.path().join("missing");
        touch(&missing, &REQUIRED_DLLS[..3]);
        assert!(!dir_has_sdk(&missing));
        assert!(!dir_has_sdk(&t.path().join("nothing")));
        // The first folder that holds all of them wins; a partial one is passed over.
        assert_eq!(
            find_sdk(&[missing.clone(), full.clone()]),
            Some(full.clone())
        );
        assert_eq!(find_sdk(&[missing]), None);
        assert_eq!(find_sdk(&[]), None);
        // Ray Reconstruction's two are optional: the SDK is found without
        // them, and they are asked for apart.
        assert!(!dir_has_rr(&full));
        touch(&full, &RR_DLLS[..1]);
        assert!(!dir_has_rr(&full));
        touch(&full, &RR_DLLS);
        assert!(dir_has_rr(&full) && dir_has_sdk(&full));
        assert!(!dir_has_fg(&full));
        touch(&full, &FG_DLLS);
        assert!(dir_has_fg(&full));
    }

    #[test]
    fn candidates_follow_the_engines_order() {
        let c = sdk_candidates(
            Some(r" D:\sdk "),
            Path::new(r"C:\v"),
            Some(Path::new(r"C:\Users\me\AppData\Local")),
        );
        assert_eq!(c.len(), 4);
        assert_eq!(c[0], PathBuf::from(r"D:\sdk"));
        assert_eq!(
            c[1],
            Path::new(r"C:\v").join(r"nvidia-sdk\Streamline\bin\x64")
        );
        assert_eq!(
            c[2],
            Path::new(r"C:\Users\me\AppData\Local").join(r"victory\nvidia-sdk\Streamline\bin\x64")
        );
        assert_eq!(
            c[3],
            PathBuf::from(r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64")
        );
        // No override, no local app data: the two that are left.
        assert_eq!(sdk_candidates(Some("  "), Path::new("v"), None).len(), 2);
        assert_eq!(
            c[2],
            install_dir_in(Path::new(r"C:\Users\me\AppData\Local"))
        );
    }

    #[test]
    fn extra_environment_names_the_folder() {
        let text =
            "VICTORY_X=1\nVICTORY_STREAMLINE_DIR=D:\\a\nset victory_streamline_dir = D:\\b\n";
        assert_eq!(
            extra_env_value(text, "VICTORY_STREAMLINE_DIR").as_deref(),
            Some(r"D:\b")
        );
        assert_eq!(extra_env_value("", "VICTORY_STREAMLINE_DIR"), None);
    }

    #[test]
    fn the_script_names_the_release_and_checks_signatures() {
        for want in [
            "NVIDIA-RTX/Streamline/releases/download/$Tag/streamline-sdk-$Tag.zip",
            "Get-AuthenticodeSignature",
            "-ne 'Valid'",
            "-notmatch 'NVIDIA'",
        ] {
            assert!(SCRIPT.contains(want), "{want}");
        }
        for dll in REQUIRED_DLLS.iter().chain(&RR_DLLS).chain(&FG_DLLS) {
            assert!(SCRIPT.contains(dll), "{dll}");
        }
        // Frame generation's model only: the engine drives it through NGX,
        // so Streamline's frame generation plugin is not fetched.
        assert!(
            !SCRIPT.contains("sl.dlss_g"),
            "Streamline's frame generation plugin is not fetched"
        );
        // Every line that reaches the window is one the parser knows.
        assert_eq!(
            parse_line("STATUS Verifying..."),
            ScriptLine::Status("Verifying...")
        );
        assert_eq!(parse_line("ERROR boom"), ScriptLine::Error("boom"));
        assert_eq!(parse_line("OK\r"), ScriptLine::Ok);
        assert_eq!(parse_line("noise"), ScriptLine::Other);
    }

    #[test]
    fn mode_and_preset_values() {
        assert_eq!(DlssMode::default(), DlssMode::Quality);
        let modes: Vec<&str> = DlssMode::ALL.iter().map(|m| m.env()).collect();
        assert_eq!(
            modes,
            [
                "dlaa",
                "quality",
                "balanced",
                "performance",
                "ultraperformance"
            ]
        );
        let presets: Vec<&str> = DlssPreset::ALL.iter().map(|p| p.env()).collect();
        assert_eq!(presets, ["default", "auto", "j", "k", "l", "m"]);
    }

    #[test]
    fn a_second_download_is_refused_while_one_runs() {
        let state: Shared = Arc::new(Mutex::new(Download {
            phase: Phase::Running,
            status: "x".into(),
        }));
        let r = start_download(&state, Path::new("."), Arc::new(|| {}));
        assert!(r.is_err());
        assert_eq!(state.lock().unwrap().phase, Phase::Running);
    }
}
